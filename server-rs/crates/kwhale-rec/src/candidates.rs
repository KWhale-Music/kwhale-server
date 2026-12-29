//! Query-aware candidate generation (SQL + pgvector HNSW, per-artist capped).
//!
//! Includes Q4 fix #4: `model_version` filter on `reference_artists` joins & HNSW self-join.

use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Utc};
use kwhale_core::genres::genre_families;
use sqlx::{PgPool, Row as _};

use crate::audio_embed::{pad_to_column, vec_literal};
use crate::features::{RawDspRow, cosine, feature_vector, load_corpus_stats};
use crate::llm::QueryPlan;
use crate::profile::UserProfile;
use crate::queue::{AUDIO_EMBED_MODEL_VERSION, TEXT_EMBED_MODEL_VERSION};
use crate::scoring::Candidate;

const LOCAL_PRED: &str = r#"
    EXISTS (SELECT 1 FROM track_sources s
            WHERE s.track_id = t.id AND s.connector = 'local' AND s.available)
    AND NOT EXISTS (SELECT 1 FROM dislikes d WHERE d.user_id = $1 AND d.track_id = t.id)
    AND NOT EXISTS (SELECT 1 FROM track_quality q WHERE q.track_id = t.id AND q.error IS NOT NULL)
"#;

fn artist_affinity(artists: &[String], artist_map: &HashMap<String, f64>) -> Option<f64> {
    if artists.is_empty() || artist_map.is_empty() {
        return None;
    }
    artists
        .iter()
        .enumerate()
        .filter_map(|(idx, name)| {
            let key = name.trim().to_lowercase();
            artist_map
                .get(&key)
                .map(|&v| v * if idx == 0 { 1.0 } else { 0.7 })
        })
        .reduce(f64::max)
}

fn genre_affinity(families: &[String], genre_map: &HashMap<String, f64>) -> Option<f64> {
    families
        .iter()
        .filter_map(|f| genre_map.get(f).copied())
        .reduce(f64::max)
}

pub async fn hydrate(
    pool: &PgPool,
    user_id: i32,
    profile: &UserProfile,
    ids: &[i64],
    sem_sims: &HashMap<i64, f64>,
    ref_sims: &HashMap<i64, f64>,
) -> Result<Vec<Candidate>, sqlx::Error> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let stats = load_corpus_stats(pool).await.unwrap_or_default();
    let stats_ref = if stats.is_empty() { None } else { Some(&stats) };

    let rows = sqlx::query(
        r#"
        SELECT t.id,
               t.artists,
               t.artists[1] AS artist,
               t.album,
               t.year,
               t.genre,
               t.genres_norm,
               tf.bpm,
               tf.beat_confidence,
               tf.loudness_lufs,
               tf.dynamic_complexity,
               tf.danceability,
               tf.onset_rate,
               tf.spectral_centroid,
               tf.spectral_rolloff,
               tf.spectral_flux,
               tf.mfcc_mean,
               tf.energy,
               tf.valence,
               tf.dsp_extra,
               tf.subgenres,
               tf.moods,
               tf.textures,
               tf.scenes,
               tf.language,
               tf.vibe_summary,
               tf.acousticness,
               tf.instrumentalness,
               (tf.track_id IS NOT NULL) AS has_tf,
               COALESCE(st.plays, 0)::bigint       AS plays,
               COALESCE(st.completes, 0)::bigint   AS completes,
               COALESCE(st.skips, 0)::bigint       AS skips,
               COALESCE(st.skip_weight, 0)::float8 AS skip_weight,
               COALESCE(st.repeats, 0)::bigint     AS repeats,
               st.last_played,
               (f.track_id IS NOT NULL)            AS liked
        FROM tracks t
        LEFT JOIN track_features tf ON tf.track_id = t.id
        LEFT JOIN mv_user_track_stats st ON st.user_id = $1 AND st.track_id = t.id
        LEFT JOIN favorites f ON f.user_id = $1 AND f.track_id = t.id
        WHERE t.id = ANY($2)
        "#,
    )
    .bind(user_id)
    .bind(ids)
    .fetch_all(pool)
    .await?;

    let mut by_id: HashMap<i64, Candidate> = HashMap::with_capacity(rows.len());
    for row in &rows {
        let tid: i64 = row.try_get("id")?;
        let artists: Vec<String> = row
            .try_get::<Option<Vec<String>>, _>("artists")
            .ok()
            .flatten()
            .unwrap_or_default()
            .into_iter()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect();
        let artist: Option<String> = row
            .try_get::<Option<String>, _>("artist")
            .ok()
            .flatten()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .or_else(|| artists.first().cloned());
        let genre: Option<String> = row.try_get("genre").ok().flatten();
        let mut genres: Vec<String> = row
            .try_get::<Option<Vec<String>>, _>("genres_norm")
            .ok()
            .flatten()
            .unwrap_or_default();
        if genres.is_empty()
            && let Some(ref g) = genre
        {
            genres = genre_families(g).into_iter().map(str::to_owned).collect();
        }
        let vec = feature_vector(&RawDspRow::from_pg_row(row), stats_ref);
        let sim_audio = match (vec.as_deref(), profile.taste.taste.as_deref()) {
            (Some(v), Some(tv)) => cosine(v, tv),
            _ => None,
        };
        let skip_sim = match (vec.as_deref(), profile.taste.skip.as_deref()) {
            (Some(v), Some(sv)) => cosine(v, sv),
            _ => None,
        };
        let skips: i64 = row.try_get("skips").unwrap_or(0);
        let skip_weight: Option<f64> = row
            .try_get::<Option<f64>, _>("skip_weight")
            .ok()
            .flatten()
            .or(Some(skips as f64));

        by_id.insert(
            tid,
            Candidate {
                track_id: tid,
                artist,
                artist_affinity: artist_affinity(&artists, &profile.artists),
                genre_affinity: genre_affinity(&genres, &profile.genres),
                artists,
                album: row.try_get("album").ok().flatten(),
                year: row.try_get("year").ok().flatten(),
                genre,
                genres,
                vec,
                energy: row
                    .try_get::<Option<f32>, _>("energy")
                    .ok()
                    .flatten()
                    .map(f64::from),
                valence: row
                    .try_get::<Option<f32>, _>("valence")
                    .ok()
                    .flatten()
                    .map(f64::from),
                bpm: row
                    .try_get::<Option<f32>, _>("bpm")
                    .ok()
                    .flatten()
                    .map(f64::from),
                danceability: row
                    .try_get::<Option<f32>, _>("danceability")
                    .ok()
                    .flatten()
                    .map(f64::from),
                acousticness: row
                    .try_get::<Option<f32>, _>("acousticness")
                    .ok()
                    .flatten()
                    .map(f64::from),
                instrumentalness: row
                    .try_get::<Option<f32>, _>("instrumentalness")
                    .ok()
                    .flatten()
                    .map(f64::from),
                subgenres: row
                    .try_get::<Option<Vec<String>>, _>("subgenres")
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
                moods: row
                    .try_get::<Option<Vec<String>>, _>("moods")
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
                textures: row
                    .try_get::<Option<Vec<String>>, _>("textures")
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
                scenes: row
                    .try_get::<Option<Vec<String>>, _>("scenes")
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
                language: row.try_get("language").ok().flatten(),
                vibe_summary: row.try_get("vibe_summary").ok().flatten(),
                has_features: row.try_get("has_tf").unwrap_or(false),
                plays: row.try_get("plays").unwrap_or(0),
                completes: row.try_get("completes").unwrap_or(0),
                skips,
                skip_weight,
                repeats: row.try_get("repeats").unwrap_or(0),
                liked: row.try_get("liked").unwrap_or(false),
                last_played: row.try_get("last_played").ok().flatten(),
                cooc: None,
                sim_audio,
                sim_text: None,
                skip_sim,
                sem_query_sim: sem_sims.get(&tid).copied(),
                mood_pack_sim: None,
                ref_sim: ref_sims.get(&tid).copied(),
            },
        );
    }

    let mut out = Vec::with_capacity(ids.len());
    for &tid in ids {
        if let Some(c) = by_id.remove(&tid) {
            out.push(c);
        }
    }
    Ok(out)
}

async fn audio_vec_neighbors(
    pool: &PgPool,
    user_id: i32,
    vec: &[f32],
    limit: i64,
    exclude_genres: &[String],
) -> Vec<i64> {
    let Ok(padded) = pad_to_column(vec.to_vec()) else {
        return Vec::new();
    };
    let lit = vec_literal(&padded);
    let sql = format!(
        r#"
        SELECT e.track_id AS id
        FROM track_emb_audio e
        JOIN tracks t ON t.id = e.track_id
        WHERE e.model_version = $2
          AND {LOCAL_PRED}
          AND (cardinality($4::text[]) = 0 OR NOT (t.genres_norm && $4::text[]))
        ORDER BY e.vec <=> CAST($3 AS vector)
        LIMIT $5
        "#
    );
    sqlx::query_scalar::<_, i64>(kwhale_db::sqlx::AssertSqlSafe(sql))
        .bind(user_id)
        .bind(AUDIO_EMBED_MODEL_VERSION)
        .bind(&lit)
        .bind(exclude_genres)
        .bind(limit)
        .fetch_all(pool)
        .await
        .unwrap_or_default()
}

async fn text_vec_neighbors(
    pool: &PgPool,
    user_id: i32,
    vec: &[f32],
    limit: i64,
    exclude_genres: &[String],
) -> HashMap<i64, f64> {
    let lit = vec_literal(vec);
    let sql = format!(
        r#"
        SELECT e.track_id AS id, (1.0 - (e.vec <=> CAST($3 AS vector)))::float8 AS sim
        FROM track_emb_text e
        JOIN tracks t ON t.id = e.track_id
        WHERE e.model_version = $2
          AND {LOCAL_PRED}
          AND (cardinality($4::text[]) = 0 OR NOT (t.genres_norm && $4::text[]))
        ORDER BY e.vec <=> CAST($3 AS vector)
        LIMIT $5
        "#
    );
    let rows = sqlx::query(kwhale_db::sqlx::AssertSqlSafe(sql))
        .bind(user_id)
        .bind(TEXT_EMBED_MODEL_VERSION)
        .bind(&lit)
        .bind(exclude_genres)
        .bind(limit)
        .fetch_all(pool)
        .await
        .unwrap_or_default();
    let mut out = HashMap::new();
    for r in rows {
        if let (Ok(id), Ok(sim)) = (r.try_get::<i64, _>("id"), r.try_get::<f64, _>("sim")) {
            out.insert(id, sim);
        }
    }
    out
}

pub async fn cooc_neighbours_with_weight(
    pool: &PgPool,
    user_id: i32,
    seeds: &[i64],
    limit: i64,
) -> HashMap<i64, f64> {
    if seeds.is_empty() {
        return HashMap::new();
    }
    let sql = format!(
        r#"
        SELECT q.id, SUM(q.w)::float8 AS w
        FROM (
            SELECT c.track_b AS id, c.weight AS w
            FROM mv_item_cooccurrence c
            WHERE c.track_a = ANY($2)
            UNION ALL
            SELECT c.track_a AS id, c.weight AS w
            FROM mv_item_cooccurrence c
            WHERE c.track_b = ANY($2)
        ) q
        JOIN tracks t ON t.id = q.id
        WHERE {LOCAL_PRED} AND NOT (t.id = ANY($2))
        GROUP BY q.id
        ORDER BY w DESC
        LIMIT $3
        "#
    );
    let rows = sqlx::query(kwhale_db::sqlx::AssertSqlSafe(sql))
        .bind(user_id)
        .bind(seeds)
        .bind(limit)
        .fetch_all(pool)
        .await
        .unwrap_or_default();
    let mut out = HashMap::new();
    let mut max_w = 0.0_f64;
    for r in rows {
        if let (Ok(id), Ok(w)) = (r.try_get::<i64, _>("id"), r.try_get::<f64, _>("w")) {
            if w > max_w {
                max_w = w;
            }
            out.insert(id, w);
        }
    }
    if max_w > 0.0 {
        for v in out.values_mut() {
            *v = (*v / max_w).clamp(0.0, 1.0);
        }
    }
    out
}

fn push_unique_ids(
    dst: &mut Vec<i64>,
    seen: &mut HashSet<i64>,
    items: impl IntoIterator<Item = i64>,
) {
    for id in items {
        if seen.insert(id) {
            dst.push(id);
        }
    }
}

pub async fn collect(
    pool: &PgPool,
    user_id: i32,
    profile: &UserProfile,
    limit: usize,
) -> Result<Vec<Candidate>, sqlx::Error> {
    let mut ids = Vec::new();
    let mut seen = HashSet::new();

    let cooc = cooc_neighbours_with_weight(pool, user_id, &profile.seeds, 140).await;
    let mut cooc_sorted: Vec<(i64, f64)> = cooc.iter().map(|(&k, &w)| (k, w)).collect();
    cooc_sorted.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    push_unique_ids(&mut ids, &mut seen, cooc_sorted.into_iter().map(|(k, _)| k));

    if let Some(ref tv) = profile.taste.taste {
        let ann = audio_vec_neighbors(pool, user_id, tv, 180, &[]).await;
        push_unique_ids(&mut ids, &mut seen, ann);
    }

    let mut text_sims = HashMap::new();
    if let Some(ref txt_v) = profile.taste.text_taste {
        text_sims = text_vec_neighbors(pool, user_id, txt_v, 140, &[]).await;
        let mut ts_sorted: Vec<(i64, f64)> = text_sims.iter().map(|(&k, &w)| (k, w)).collect();
        ts_sorted.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        push_unique_ids(&mut ids, &mut seen, ts_sorted.into_iter().map(|(k, _)| k));
    }

    let mut top_artists: Vec<(&String, &f64)> = profile.artists.iter().collect();
    top_artists.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
    let art_names: Vec<String> = top_artists
        .into_iter()
        .take(20)
        .map(|(k, _)| k.clone())
        .collect();
    if !art_names.is_empty() {
        let sql = format!(
            r#"
            SELECT t.id
            FROM tracks t
            WHERE {LOCAL_PRED}
              AND EXISTS (
                  SELECT 1 FROM unnest(t.artists) AS a(name)
                  WHERE lower(a.name) = ANY($2)
              )
            ORDER BY t.id DESC
            LIMIT 120
            "#
        );
        let art_ids = sqlx::query_scalar::<_, i64>(kwhale_db::sqlx::AssertSqlSafe(sql))
            .bind(user_id)
            .bind(&art_names)
            .fetch_all(pool)
            .await
            .unwrap_or_default();
        push_unique_ids(&mut ids, &mut seen, art_ids);
    }

    if ids.len() < limit {
        let sql = format!(
            r#"
            SELECT t.id
            FROM tracks t
            WHERE {LOCAL_PRED}
            ORDER BY t.id DESC
            LIMIT $2
            "#
        );
        let fallback = sqlx::query_scalar::<_, i64>(kwhale_db::sqlx::AssertSqlSafe(sql))
            .bind(user_id)
            .bind((limit as i64).max(200))
            .fetch_all(pool)
            .await
            .unwrap_or_default();
        push_unique_ids(&mut ids, &mut seen, fallback);
    }

    ids.truncate(limit);
    let mut cands = hydrate(
        pool,
        user_id,
        profile,
        &ids,
        &HashMap::new(),
        &HashMap::new(),
    )
    .await?;
    for c in &mut cands {
        if let Some(&cw) = cooc.get(&c.track_id) {
            c.cooc = Some(cw);
        }
        if let Some(&ts) = text_sims.get(&c.track_id) {
            c.sim_text = Some(ts);
        }
    }
    Ok(cands)
}

pub async fn collect_for_request(
    pool: &PgPool,
    user_id: i32,
    profile: &UserProfile,
    plan: &QueryPlan,
    query_vec: Option<&[f32]>,
    limit: usize,
) -> Result<Vec<Candidate>, sqlx::Error> {
    let mut ids = Vec::new();
    let mut seen = HashSet::new();
    let mut sem_sims = HashMap::new();
    let mut ref_sims = HashMap::new();
    let exc_genres = &plan.exclude_genres;

    // 1. Semantic query vector neighbors
    if let Some(qv) = query_vec {
        sem_sims = text_vec_neighbors(pool, user_id, qv, 220, exc_genres).await;
        push_unique_ids(&mut ids, &mut seen, sem_sims.keys().copied());
    }

    // 2. Structured genre/mood/texture/scene/language SQL recall
    let sql_tags = format!(
        r#"
        SELECT t.id
        FROM tracks t
        LEFT JOIN track_features tf ON tf.track_id = t.id
        WHERE {LOCAL_PRED}
          AND (cardinality($2::text[]) = 0 OR NOT (t.genres_norm && $2::text[]))
          AND (
              (cardinality($3::text[]) > 0 AND t.genres_norm && $3::text[])
              OR (cardinality($4::text[]) > 0 AND tf.subgenres && $4::text[])
              OR (cardinality($5::text[]) > 0 AND tf.moods && $5::text[])
              OR (cardinality($6::text[]) > 0 AND tf.textures && $6::text[])
              OR (cardinality($7::text[]) > 0 AND tf.scenes && $7::text[])
              OR ($8::text IS NOT NULL AND lower(tf.language) = lower($8::text))
          )
        ORDER BY t.id DESC
        LIMIT 260
        "#
    );
    let tag_ids = sqlx::query_scalar::<_, i64>(kwhale_db::sqlx::AssertSqlSafe(sql_tags))
        .bind(user_id)
        .bind(exc_genres)
        .bind(&plan.include_genres)
        .bind(&plan.target_subgenres)
        .bind(&plan.target_moods)
        .bind(&plan.target_textures)
        .bind(&plan.target_scenes)
        .bind(plan.target_language.as_deref())
        .fetch_all(pool)
        .await
        .unwrap_or_default();
    push_unique_ids(&mut ids, &mut seen, tag_ids);

    // 3. Reference artists ("как Nujabes / Скриптонит") -> artist tracks + HNSW neighbors
    // Q4 FIX #4: enforce `model_version` on both LEFT JOINs and the HNSW self-join!
    if !plan.reference_artists.is_empty() {
        let sql_refs = format!(
            r#"
            SELECT t.id
            FROM tracks t
            LEFT JOIN track_emb_audio ta
              ON ta.track_id = t.id AND ta.model_version = $4
            LEFT JOIN track_emb_text te
              ON te.track_id = t.id AND te.model_version = $5
            WHERE {LOCAL_PRED}
              AND (cardinality($2::text[]) = 0 OR NOT (t.genres_norm && $2::text[]))
              AND EXISTS (
                  SELECT 1 FROM unnest(t.artists) AS an(name)
                  WHERE EXISTS (
                      SELECT 1 FROM unnest($3::text[]) AS rn(rname)
                      WHERE public.artist_matches(an.name, rn.rname)
                  )
              )
            LIMIT 40
            "#
        );
        let ref_ids = sqlx::query_scalar::<_, i64>(kwhale_db::sqlx::AssertSqlSafe(sql_refs))
            .bind(user_id)
            .bind(exc_genres)
            .bind(&plan.reference_artists)
            .bind(AUDIO_EMBED_MODEL_VERSION)
            .bind(TEXT_EMBED_MODEL_VERSION)
            .fetch_all(pool)
            .await
            .unwrap_or_default();
        for &rid in &ref_ids {
            ref_sims.insert(rid, 1.0);
        }
        push_unique_ids(&mut ids, &mut seen, ref_ids.iter().copied());

        if !ref_ids.is_empty() {
            let seed_refs: Vec<i64> = ref_ids.iter().copied().take(10).collect();
            let sql_nn = format!(
                r#"
                SELECT e2.track_id AS id, MAX(1.0 - (e2.vec <=> e1.vec))::float8 AS sim
                FROM track_emb_audio e1
                JOIN track_emb_audio e2
                  ON e2.track_id <> e1.track_id AND e2.model_version = $4
                JOIN tracks t ON t.id = e2.track_id
                WHERE e1.track_id = ANY($3)
                  AND e1.model_version = $4
                  AND {LOCAL_PRED}
                  AND (cardinality($2::text[]) = 0 OR NOT (t.genres_norm && $2::text[]))
                GROUP BY e2.track_id
                ORDER BY sim DESC
                LIMIT 100
                "#
            );
            let nn_rows = sqlx::query(kwhale_db::sqlx::AssertSqlSafe(sql_nn))
                .bind(user_id)
                .bind(exc_genres)
                .bind(&seed_refs)
                .bind(AUDIO_EMBED_MODEL_VERSION)
                .fetch_all(pool)
                .await
                .unwrap_or_default();
            for nr in nn_rows {
                if let Ok(nid) = nr.try_get::<i64, _>("id") {
                    let sim: f64 = nr.try_get("sim").unwrap_or(0.0);
                    let entry = ref_sims.entry(nid).or_insert(0.0);
                    if sim > *entry {
                        *entry = sim;
                    }
                    push_unique_ids(&mut ids, &mut seen, [nid]);
                }
            }
        }
    }

    // 4. Fallback pool so small libraries always return relevant local candidates
    if ids.len() < limit {
        let sql_fb = format!(
            r#"
            SELECT t.id
            FROM tracks t
            WHERE {LOCAL_PRED}
              AND (cardinality($2::text[]) = 0 OR NOT (t.genres_norm && $2::text[]))
            ORDER BY t.id DESC
            LIMIT $3
            "#
        );
        let fb = sqlx::query_scalar::<_, i64>(kwhale_db::sqlx::AssertSqlSafe(sql_fb))
            .bind(user_id)
            .bind(exc_genres)
            .bind(limit as i64)
            .fetch_all(pool)
            .await
            .unwrap_or_default();
        push_unique_ids(&mut ids, &mut seen, fb);
    }

    ids.truncate(limit);
    hydrate(pool, user_id, profile, &ids, &sem_sims, &ref_sims).await
}

pub async fn audio_neighbours(pool: &PgPool, user_id: i32, track_id: i64, limit: i64) -> Vec<i64> {
    let vec_text: Option<String> = sqlx::query_scalar(
        "SELECT vec::text FROM track_emb_audio WHERE track_id = $1 AND model_version = $2",
    )
    .bind(track_id)
    .bind(AUDIO_EMBED_MODEL_VERSION)
    .fetch_optional(pool)
    .await
    .ok()
    .flatten();

    if let Some(lit) = vec_text {
        let sql = format!(
            r#"
            SELECT e.track_id AS id
            FROM track_emb_audio e
            JOIN tracks t ON t.id = e.track_id
            WHERE e.track_id <> $2 AND e.model_version = $3 AND {LOCAL_PRED}
            ORDER BY e.vec <=> CAST($4 AS vector)
            LIMIT $5
            "#
        );
        let rows = sqlx::query_scalar::<_, i64>(kwhale_db::sqlx::AssertSqlSafe(sql))
            .bind(user_id)
            .bind(track_id)
            .bind(AUDIO_EMBED_MODEL_VERSION)
            .bind(&lit)
            .bind(limit)
            .fetch_all(pool)
            .await
            .unwrap_or_default();
        if !rows.is_empty() {
            return rows;
        }
    }

    Vec::new()
}

pub async fn text_neighbours_with_sim(
    pool: &PgPool,
    user_id: i32,
    track_id: i64,
    limit: i64,
) -> HashMap<i64, f64> {
    let vec_text: Option<String> = sqlx::query_scalar(
        "SELECT vec::text FROM track_emb_text WHERE track_id = $1 AND model_version = $2",
    )
    .bind(track_id)
    .bind(TEXT_EMBED_MODEL_VERSION)
    .fetch_optional(pool)
    .await
    .ok()
    .flatten();

    let Some(lit) = vec_text else {
        return HashMap::new();
    };
    let sql = format!(
        r#"
        SELECT e.track_id AS id, (1.0 - (e.vec <=> CAST($4 AS vector)))::float8 AS sim
        FROM track_emb_text e
        JOIN tracks t ON t.id = e.track_id
        WHERE e.track_id <> $2 AND e.model_version = $3 AND {LOCAL_PRED}
        ORDER BY e.vec <=> CAST($4 AS vector)
        LIMIT $5
        "#
    );
    let rows = sqlx::query(kwhale_db::sqlx::AssertSqlSafe(sql))
        .bind(user_id)
        .bind(track_id)
        .bind(TEXT_EMBED_MODEL_VERSION)
        .bind(&lit)
        .bind(limit)
        .fetch_all(pool)
        .await
        .unwrap_or_default();
    let mut out = HashMap::new();
    for r in rows {
        if let (Ok(id), Ok(sim)) = (r.try_get::<i64, _>("id"), r.try_get::<f64, _>("sim")) {
            out.insert(id, sim);
        }
    }
    out
}

pub async fn same_artist_or_genre(
    pool: &PgPool,
    user_id: i32,
    track_id: i64,
    limit: i64,
) -> Vec<i64> {
    let sql = format!(
        r#"
        SELECT t.id
        FROM tracks t
        JOIN tracks seed ON seed.id = $2
        WHERE t.id <> $2 AND {LOCAL_PRED}
          AND (
              (seed.genres_norm <> '{{}}' AND t.genres_norm && seed.genres_norm)
              OR lower(COALESCE(t.genre, '')) = lower(COALESCE(seed.genre, ''))
              OR EXISTS (
                  SELECT 1 FROM unnest(seed.artists) AS sa(name)
                  WHERE EXISTS (
                      SELECT 1 FROM unnest(t.artists) AS ta(name)
                      WHERE public.artist_matches(ta.name, sa.name)
                  )
              )
          )
        ORDER BY t.id DESC
        LIMIT $3
        "#
    );
    sqlx::query_scalar::<_, i64>(kwhale_db::sqlx::AssertSqlSafe(sql))
        .bind(user_id)
        .bind(track_id)
        .bind(limit)
        .fetch_all(pool)
        .await
        .unwrap_or_default()
}

pub fn within_days(last_played: Option<DateTime<Utc>>, days: i64) -> bool {
    let Some(ts) = last_played else {
        return false;
    };
    (Utc::now() - ts).num_seconds() < days * 86_400
}
