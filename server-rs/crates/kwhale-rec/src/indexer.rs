//! Rust feature indexer worker (`tags`, `audio`, `text`; DSP runs in Python `kwhale-dsp`).

use std::time::Duration;

use kwhale_core::config::Settings;
use serde_json::{Value, json};
use sqlx::{PgPool, Row as _};
use tokio::sync::watch;

use crate::audio_embed::{embed_dsp_zscore, pad_to_column, vec_literal};
use crate::features::{RawDspRow, load_corpus_stats};
use crate::queue::{
    AUDIO_EMBED_MODEL_VERSION, DSP_MODEL_VERSION, LYRICS_SYNC_MODEL_VERSION, TAGS_MODEL_VERSION,
    TEXT_EMBED_MODEL_VERSION,
};
use crate::tagger::{TaggerInput, TrackTags, build_tags_json, tag_batch};

pub async fn enqueue_all(pool: &PgPool) -> Result<(u64, u64, u64, u64), sqlx::Error> {
    // 1. Missing DSP jobs (picked up by Python `kwhale-dsp` sidecar)
    let dsp = sqlx::query(
        r#"
        INSERT INTO index_jobs (track_id, kind, model_version)
        SELECT t.id, 'dsp', $1
        FROM tracks t
        WHERE EXISTS (
            SELECT 1 FROM track_sources s
            WHERE s.track_id = t.id AND s.connector = 'local' AND s.available
        )
          AND NOT EXISTS (
            SELECT 1 FROM track_features tf
            WHERE tf.track_id = t.id AND tf.extractor_version = $1
          )
        ON CONFLICT (track_id, kind, model_version) DO NOTHING
        "#,
    )
    .bind(DSP_MODEL_VERSION)
    .execute(pool)
    .await?
    .rows_affected();

    // 2. Missing semantic tags jobs
    let tags = sqlx::query(
        r#"
        INSERT INTO index_jobs (track_id, kind, model_version)
        SELECT t.id, 'tags', $1
        FROM tracks t
        WHERE EXISTS (
            SELECT 1 FROM track_sources s
            WHERE s.track_id = t.id AND s.connector = 'local' AND s.available
        )
          AND NOT EXISTS (
            SELECT 1 FROM track_features tf
            WHERE tf.track_id = t.id AND tf.tags_version = $1
          )
        ON CONFLICT (track_id, kind, model_version) DO NOTHING
        "#,
    )
    .bind(TAGS_MODEL_VERSION)
    .execute(pool)
    .await?
    .rows_affected();

    // 3. Missing audio embeddings (for local available tracks that already have DSP features)
    let audio = sqlx::query(
        r#"
        INSERT INTO index_jobs (track_id, kind, model_version)
        SELECT tf.track_id, 'audio', $1
        FROM track_features tf
        WHERE EXISTS (
            SELECT 1 FROM track_sources s
            WHERE s.track_id = tf.track_id AND s.connector = 'local' AND s.available
        )
          AND NOT EXISTS (
            SELECT 1 FROM track_emb_audio e
            WHERE e.track_id = tf.track_id AND e.model_version = $1
        )
        ON CONFLICT (track_id, kind, model_version) DO NOTHING
        "#,
    )
    .bind(AUDIO_EMBED_MODEL_VERSION)
    .execute(pool)
    .await?
    .rows_affected();

    // 4. Missing text embeddings
    let text = sqlx::query(
        r#"
        INSERT INTO index_jobs (track_id, kind, model_version)
        SELECT t.id, 'text', $1
        FROM tracks t
        WHERE EXISTS (
            SELECT 1 FROM track_sources s
            WHERE s.track_id = t.id AND s.connector = 'local' AND s.available
        )
          AND NOT EXISTS (
            SELECT 1 FROM track_emb_text e
            WHERE e.track_id = t.id AND e.model_version = $1
        )
        ON CONFLICT (track_id, kind, model_version) DO NOTHING
        "#,
    )
    .bind(TEXT_EMBED_MODEL_VERSION)
    .execute(pool)
    .await?
    .rows_affected();

    Ok((dsp, tags, audio, text))
}

pub async fn reset_stale_running(pool: &PgPool, max_age_minutes: i32) -> Result<u64, sqlx::Error> {
    Ok(sqlx::query(
        r#"
        UPDATE index_jobs
        SET status = 'pending', updated_at = NOW()
        WHERE status = 'running'
          AND kind IN ('tags', 'audio', 'text', 'lyrics_sync')
          AND updated_at < NOW() - make_interval(mins => $1)
        "#,
    )
    .bind(max_age_minutes.max(1))
    .execute(pool)
    .await?
    .rows_affected())
}

pub async fn requeue_failed(pool: &PgPool) -> Result<u64, sqlx::Error> {
    Ok(sqlx::query(
        r#"
        UPDATE index_jobs
        SET status = 'pending', attempts = 0, last_error = NULL, updated_at = NOW()
        WHERE status = 'failed' AND attempts < 5
        "#,
    )
    .execute(pool)
    .await?
    .rows_affected())
}

pub async fn requeue_audio_all(pool: &PgPool) -> Result<u64, sqlx::Error> {
    Ok(sqlx::query(
        r#"
        UPDATE index_jobs
        SET status = 'pending', attempts = 0, last_error = NULL, updated_at = NOW()
        WHERE kind = 'audio' AND model_version = $1
        "#,
    )
    .bind(AUDIO_EMBED_MODEL_VERSION)
    .execute(pool)
    .await?
    .rows_affected())
}

pub async fn requeue_tags_all(pool: &PgPool) -> Result<u64, sqlx::Error> {
    Ok(sqlx::query(
        r#"
        UPDATE index_jobs
        SET status = 'pending', attempts = 0, last_error = NULL, updated_at = NOW()
        WHERE kind = 'tags' AND model_version = $1
        "#,
    )
    .bind(TAGS_MODEL_VERSION)
    .execute(pool)
    .await?
    .rows_affected())
}

async fn mark_job(pool: &PgPool, job_id: i64, status: &str, error: Option<&str>, terminal: bool) {
    let _ = sqlx::query(
        r#"
        UPDATE index_jobs
        SET status = $2,
            last_error = $3,
            attempts = CASE
                WHEN $2 <> 'failed' THEN attempts
                WHEN $4 THEN 5
                ELSE attempts + 1
            END,
            updated_at = NOW()
        WHERE id = $1
        "#,
    )
    .bind(job_id)
    .bind(status)
    .bind(error)
    .bind(terminal)
    .execute(pool)
    .await;
}

async fn store_tags(pool: &PgPool, track_id: i64, tagged: &TrackTags) -> Result<(), sqlx::Error> {
    let tags_json = build_tags_json(tagged);
    sqlx::query(
        r#"
        INSERT INTO track_features (
            track_id, tags, subgenres, moods, textures, scenes, language, era,
            vibe_summary, semantic_energy, semantic_valence, acousticness,
            instrumentalness, tags_source, tags_version, tags_indexed_at
        ) VALUES (
            $1, $2, $3, $4, $5, $6, $7, $8,
            $9, $10, $11, $12,
            $13, $14, $15, NOW()
        )
        ON CONFLICT (track_id) DO UPDATE SET
            tags = EXCLUDED.tags,
            subgenres = EXCLUDED.subgenres,
            moods = EXCLUDED.moods,
            textures = EXCLUDED.textures,
            scenes = EXCLUDED.scenes,
            language = COALESCE(EXCLUDED.language, track_features.language),
            era = COALESCE(EXCLUDED.era, track_features.era),
            vibe_summary = COALESCE(EXCLUDED.vibe_summary, track_features.vibe_summary),
            semantic_energy = COALESCE(EXCLUDED.semantic_energy, track_features.semantic_energy),
            semantic_valence = COALESCE(EXCLUDED.semantic_valence, track_features.semantic_valence),
            acousticness = COALESCE(EXCLUDED.acousticness, track_features.acousticness),
            instrumentalness = COALESCE(EXCLUDED.instrumentalness, track_features.instrumentalness),
            energy = CASE
                WHEN EXCLUDED.semantic_energy IS NOT NULL AND track_features.energy IS NOT NULL
                    THEN ROUND((0.55 * EXCLUDED.semantic_energy + 0.45 * COALESCE(
                        CASE WHEN (track_features.dsp_extra->>'dsp_energy') ~ '^-?\d+(\.\d+)?$'
                             THEN (track_features.dsp_extra->>'dsp_energy')::real
                        END,
                        track_features.energy
                    ))::numeric, 4)::real
                ELSE COALESCE(EXCLUDED.semantic_energy, track_features.energy)
            END,
            valence = CASE
                WHEN EXCLUDED.semantic_valence IS NOT NULL AND track_features.valence IS NOT NULL
                    THEN ROUND((0.68 * EXCLUDED.semantic_valence + 0.32 * COALESCE(
                        CASE WHEN (track_features.dsp_extra->>'dsp_valence') ~ '^-?\d+(\.\d+)?$'
                             THEN (track_features.dsp_extra->>'dsp_valence')::real
                        END,
                        track_features.valence
                    ))::numeric, 4)::real
                ELSE COALESCE(EXCLUDED.semantic_valence, track_features.valence)
            END,
            tags_source = EXCLUDED.tags_source,
            tags_version = EXCLUDED.tags_version,
            tags_indexed_at = NOW()
        "#,
    )
    .bind(track_id)
    .bind(tags_json)
    .bind(&tagged.subgenres)
    .bind(&tagged.moods)
    .bind(&tagged.textures)
    .bind(&tagged.scenes)
    .bind(tagged.language.as_deref())
    .bind(tagged.era.as_deref())
    .bind(&tagged.vibe_summary)
    .bind(tagged.semantic_energy)
    .bind(tagged.semantic_valence)
    .bind(tagged.acousticness)
    .bind(tagged.instrumentalness)
    .bind(&tagged.tags_source)
    .bind(TAGS_MODEL_VERSION)
    .execute(pool)
    .await?;
    Ok(())
}

pub async fn drain_tags(
    pool: &PgPool,
    settings: &Settings,
    http: &reqwest::Client,
    batch_size: i64,
) -> Result<usize, sqlx::Error> {
    let jobs = sqlx::query(
        r#"
        UPDATE index_jobs
        SET status = 'running', updated_at = NOW()
        WHERE id IN (
            SELECT j.id FROM index_jobs j
            WHERE j.status = 'pending' AND j.kind = 'tags' AND j.model_version = $1
            ORDER BY EXISTS (
                SELECT 1 FROM track_features tf
                WHERE tf.track_id = j.track_id AND tf.extractor_version IS NOT NULL
            ) DESC, j.id
            LIMIT $2
            FOR UPDATE OF j SKIP LOCKED
        )
        RETURNING id, track_id
        "#,
    )
    .bind(TAGS_MODEL_VERSION)
    .bind(batch_size)
    .fetch_all(pool)
    .await?;
    if jobs.is_empty() {
        return Ok(0);
    }

    let track_ids: Vec<i64> = jobs
        .iter()
        .filter_map(|r| r.try_get("track_id").ok())
        .collect();
    let rows = sqlx::query(
        r#"
        SELECT t.id, t.title, t.artists, t.album, t.year, t.genre,
               tf.lyrics, tf.bpm, tf.energy, tf.valence, tf.danceability
        FROM tracks t
        LEFT JOIN track_features tf ON tf.track_id = t.id
        WHERE t.id = ANY($1)
        "#,
    )
    .bind(&track_ids)
    .fetch_all(pool)
    .await?;

    let inputs: Vec<TaggerInput> = rows
        .into_iter()
        .filter_map(|r| {
            Some(TaggerInput {
                track_id: r.try_get("id").ok()?,
                title: r.try_get("title").unwrap_or_default(),
                artists: r
                    .try_get::<Option<Vec<String>>, _>("artists")
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
                album: r.try_get("album").ok().flatten(),
                year: r.try_get("year").ok().flatten(),
                genre: r.try_get("genre").ok().flatten(),
                lyrics: r.try_get("lyrics").ok().flatten(),
                bpm: r.try_get("bpm").ok().flatten(),
                energy: r.try_get("energy").ok().flatten(),
                valence: r.try_get("valence").ok().flatten(),
                danceability: r.try_get("danceability").ok().flatten(),
            })
        })
        .collect();

    let tagged = tag_batch(settings, http, &inputs).await;
    let mut done = 0usize;
    for job in jobs {
        let jid: i64 = job.try_get("id")?;
        let tid: i64 = job.try_get("track_id")?;
        if let Some((_, t)) = tagged.iter().find(|(id, _)| *id == tid) {
            match store_tags(pool, tid, t).await {
                Ok(()) => {
                    mark_job(pool, jid, "done", None, false).await;
                    let _ = crate::queue::enqueue_track(pool, tid, &["text"], true).await;
                    done += 1;
                }
                Err(e) => mark_job(pool, jid, "failed", Some(&e.to_string()), false).await,
            }
        } else {
            mark_job(pool, jid, "failed", Some("track missing"), true).await;
        }
    }
    Ok(done)
}

pub async fn drain_audio(pool: &PgPool, batch_size: i64) -> Result<usize, sqlx::Error> {
    let jobs = sqlx::query(
        r#"
        UPDATE index_jobs
        SET status = 'running', updated_at = NOW()
        WHERE id IN (
            SELECT id FROM index_jobs
            WHERE status = 'pending' AND kind = 'audio' AND model_version = $1
            ORDER BY id
            LIMIT $2
            FOR UPDATE SKIP LOCKED
        )
        RETURNING id, track_id
        "#,
    )
    .bind(AUDIO_EMBED_MODEL_VERSION)
    .bind(batch_size)
    .fetch_all(pool)
    .await?;
    if jobs.is_empty() {
        return Ok(0);
    }

    let stats = load_corpus_stats(pool).await.unwrap_or_default();
    let stats_ref = if stats.is_empty() { None } else { Some(&stats) };
    let mut done = 0usize;
    for job in jobs {
        let jid: i64 = job.try_get("id")?;
        let tid: i64 = job.try_get("track_id")?;
        let feat_row = sqlx::query(
            r#"
            SELECT loudness_lufs, dynamic_complexity, bpm, beat_confidence, danceability,
                   onset_rate, spectral_centroid, spectral_rolloff, spectral_flux,
                   energy, valence, mfcc_mean, dsp_extra
            FROM track_features
            WHERE track_id = $1
            "#,
        )
        .bind(tid)
        .fetch_optional(pool)
        .await?;
        let Some(fr) = feat_row else {
            mark_job(pool, jid, "failed", Some("no DSP features"), false).await;
            continue;
        };
        let Some(vec) = embed_dsp_zscore(&RawDspRow::from_pg_row(&fr), stats_ref) else {
            mark_job(pool, jid, "failed", Some("sparse DSP features"), false).await;
            continue;
        };
        let padded = match pad_to_column(vec) {
            Ok(p) => p,
            Err(e) => {
                mark_job(pool, jid, "failed", Some(&e), true).await;
                continue;
            }
        };
        let lit = vec_literal(&padded);
        let res = sqlx::query(
            r#"
            INSERT INTO track_emb_audio (track_id, model_version, vec, indexed_at)
            VALUES ($1, $2, CAST($3 AS vector), NOW())
            ON CONFLICT (track_id) DO UPDATE SET
                model_version = EXCLUDED.model_version,
                vec = EXCLUDED.vec,
                indexed_at = NOW()
            "#,
        )
        .bind(tid)
        .bind(AUDIO_EMBED_MODEL_VERSION)
        .bind(&lit)
        .execute(pool)
        .await;
        match res {
            Ok(_) => {
                mark_job(pool, jid, "done", None, false).await;
                done += 1;
            }
            Err(e) => mark_job(pool, jid, "failed", Some(&e.to_string()), false).await,
        }
    }
    Ok(done)
}

async fn build_text_input(pool: &PgPool, track_id: i64) -> Option<String> {
    let r = sqlx::query(
        r#"
        SELECT t.title, t.artists, t.album, t.genre, t.year,
               tf.bpm, tf.energy, tf.valence,
               tf.subgenres, tf.moods, tf.textures, tf.scenes,
               tf.language, tf.era, tf.vibe_summary, tf.lyrics
        FROM tracks t
        LEFT JOIN track_features tf ON tf.track_id = t.id
        WHERE t.id = $1
        "#,
    )
    .bind(track_id)
    .fetch_optional(pool)
    .await
    .ok()??;
    let mut parts = Vec::new();
    let title: String = r.try_get("title").unwrap_or_default();
    if !title.trim().is_empty() {
        parts.push(format!("Трек: {}", title.trim()));
    }
    let artists: Vec<String> = r
        .try_get::<Option<Vec<String>>, _>("artists")
        .ok()
        .flatten()
        .unwrap_or_default();
    if !artists.is_empty() {
        parts.push(format!("Исполнитель: {}", artists.join(", ")));
    }
    if let Some(alb) = r.try_get::<Option<String>, _>("album").ok().flatten() {
        parts.push(format!("Альбом: {alb}"));
    }
    if let Some(yr) = r.try_get::<Option<i32>, _>("year").ok().flatten() {
        parts.push(format!("Год: {yr}"));
    }
    if let Some(g) = r.try_get::<Option<String>, _>("genre").ok().flatten() {
        parts.push(format!("Жанр: {g}"));
    }
    for (col, label) in [
        ("subgenres", "Поджанры"),
        ("moods", "Настроение"),
        ("textures", "Звучание и инструменты"),
        ("scenes", "Сцены"),
    ] {
        let vals: Vec<String> = r
            .try_get::<Option<Vec<String>>, _>(col)
            .ok()
            .flatten()
            .unwrap_or_default();
        if !vals.is_empty() {
            parts.push(format!("{label}: {}", vals.join(", ")));
        }
    }
    if let Some(vs) = r
        .try_get::<Option<String>, _>("vibe_summary")
        .ok()
        .flatten()
    {
        parts.push(format!("Описание: {vs}"));
    }
    if let Some(lyr) = r.try_get::<Option<String>, _>("lyrics").ok().flatten() {
        parts.push(format!("Текст: {lyr}"));
    }
    (!parts.is_empty()).then(|| parts.join(" | "))
}

pub async fn drain_text(
    pool: &PgPool,
    settings: &Settings,
    http: &reqwest::Client,
    batch_size: i64,
) -> Result<usize, sqlx::Error> {
    let url = settings.giga_embeddings_url.trim();
    if url.is_empty() {
        return Ok(0);
    }
    let jobs = sqlx::query(
        r#"
        UPDATE index_jobs
        SET status = 'running', updated_at = NOW()
        WHERE id IN (
            SELECT id FROM index_jobs
            WHERE status = 'pending' AND kind = 'text' AND model_version = $1
            ORDER BY id
            LIMIT $2
            FOR UPDATE SKIP LOCKED
        )
        RETURNING id, track_id
        "#,
    )
    .bind(TEXT_EMBED_MODEL_VERSION)
    .bind(batch_size)
    .fetch_all(pool)
    .await?;
    if jobs.is_empty() {
        return Ok(0);
    }

    let mut pairs = Vec::new();
    for job in jobs {
        let jid: i64 = job.try_get("id")?;
        let tid: i64 = job.try_get("track_id")?;
        match build_text_input(pool, tid).await {
            Some(txt) => pairs.push((jid, tid, txt)),
            None => mark_job(pool, jid, "failed", Some("no text input"), true).await,
        }
    }
    if pairs.is_empty() {
        return Ok(0);
    }

    let texts: Vec<&str> = pairs.iter().map(|(_, _, s)| s.as_str()).collect();
    let timeout = Duration::from_secs_f64(settings.giga_embeddings_timeout.max(30.0));
    let resp = http
        .post(url)
        .timeout(timeout)
        .json(&json!({ "input": texts }))
        .send()
        .await;
    let Ok(r) = resp else {
        for (jid, _, _) in &pairs {
            let _ = sqlx::query(
                "UPDATE index_jobs SET attempts = attempts + 1, status = CASE WHEN attempts + 1 >= 5 THEN 'failed' ELSE 'pending' END, last_error = 'embeddings unreachable', updated_at = NOW() WHERE id = $1",
            )
            .bind(*jid)
            .execute(pool)
            .await;
        }
        return Ok(0);
    };
    if !r.status().is_success() {
        let code = r.status();
        let err = format!("embeddings HTTP {code}");
        let permanent = code.is_client_error() && code.as_u16() != 429;
        for (jid, _, _) in &pairs {
            if permanent {
                mark_job(pool, *jid, "failed", Some(&err), false).await;
            } else {
                let _ = sqlx::query(
                    "UPDATE index_jobs SET attempts = attempts + 1, status = CASE WHEN attempts + 1 >= 5 THEN 'failed' ELSE 'pending' END, last_error = $2, updated_at = NOW() WHERE id = $1",
                )
                .bind(*jid)
                .bind(&err)
                .execute(pool)
                .await;
            }
        }
        return Ok(0);
    }
    let Ok(body) = r.json::<Value>().await else {
        for (jid, _, _) in &pairs {
            mark_job(pool, *jid, "failed", Some("invalid embeddings JSON"), false).await;
        }
        return Ok(0);
    };
    let items = body
        .get("data")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if items.len() != pairs.len() {
        tracing::warn!(
            expected = pairs.len(),
            got = items.len(),
            "embeddings response length mismatch; failing batch to avoid misalignment"
        );
        for (jid, _, _) in &pairs {
            mark_job(
                pool,
                *jid,
                "failed",
                Some("embedding batch length mismatch"),
                false,
            )
            .await;
        }
        return Ok(0);
    }
    let mut by_idx: std::collections::HashMap<usize, Value> = std::collections::HashMap::new();
    for (pos, it) in items.into_iter().enumerate() {
        let idx = it
            .get("index")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(pos);
        if idx >= pairs.len() || by_idx.insert(idx, it).is_some() {
            tracing::warn!(
                idx,
                expected = pairs.len(),
                "embeddings index out of bounds or duplicate"
            );
            for (jid, _, _) in &pairs {
                mark_job(
                    pool,
                    *jid,
                    "failed",
                    Some("embedding batch index mismatch"),
                    false,
                )
                .await;
            }
            return Ok(0);
        }
    }

    let mut done = 0usize;
    for (idx, (jid, tid, _)) in pairs.into_iter().enumerate() {
        let Some(item) = by_idx.remove(&idx) else {
            mark_job(pool, jid, "failed", Some("missing embedding index"), false).await;
            continue;
        };
        let vec: Vec<f32> = item
            .get("embedding")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_f64().map(|f| f as f32))
                    .collect()
            })
            .unwrap_or_default();
        if vec.is_empty() {
            mark_job(pool, jid, "failed", Some("empty embedding"), false).await;
            continue;
        }
        let lit = vec_literal(&vec);
        let res = sqlx::query(
            r#"
            INSERT INTO track_emb_text (track_id, model_version, vec, indexed_at)
            VALUES ($1, $2, CAST($3 AS vector), NOW())
            ON CONFLICT (track_id) DO UPDATE SET
                model_version = EXCLUDED.model_version,
                vec = EXCLUDED.vec,
                indexed_at = NOW()
            "#,
        )
        .bind(tid)
        .bind(TEXT_EMBED_MODEL_VERSION)
        .bind(&lit)
        .execute(pool)
        .await;
        match res {
            Ok(_) => {
                mark_job(pool, jid, "done", None, false).await;
                done += 1;
            }
            Err(e) => mark_job(pool, jid, "failed", Some(&e.to_string()), false).await,
        }
    }
    Ok(done)
}

pub async fn enqueue_lyrics_sync(pool: &PgPool) -> Result<u64, sqlx::Error> {
    Ok(sqlx::query(
        r#"
        INSERT INTO index_jobs (track_id, kind, model_version)
        SELECT tf.track_id, 'lyrics_sync', $1
        FROM track_features tf
        WHERE tf.lyrics IS NOT NULL
          AND length(trim(tf.lyrics)) > 0
          AND tf.lyrics_lrc IS NULL
          AND tf.lyrics_lrc_source IS NULL
          AND EXISTS (
            SELECT 1 FROM track_sources s
            WHERE s.track_id = tf.track_id
              AND s.connector = 'local'
              AND s.available
              AND s.file_path IS NOT NULL
          )
        ON CONFLICT (track_id, kind, model_version) DO NOTHING
        "#,
    )
    .bind(LYRICS_SYNC_MODEL_VERSION)
    .execute(pool)
    .await?
    .rows_affected())
}

async fn drain_lyrics_sync(
    pool: &PgPool,
    settings: &Settings,
    models: &std::sync::Arc<tinyasr::Models>,
    limit: i64,
) -> Result<usize, sqlx::Error> {
    let jobs = sqlx::query(
        r#"
        UPDATE index_jobs
        SET status = 'running', updated_at = NOW()
        WHERE id IN (
            SELECT j.id FROM index_jobs j
            WHERE j.status = 'pending' AND j.kind = 'lyrics_sync' AND j.model_version = $1
            ORDER BY j.id
            LIMIT $2
            FOR UPDATE OF j SKIP LOCKED
        )
        RETURNING id, track_id
        "#,
    )
    .bind(LYRICS_SYNC_MODEL_VERSION)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    if jobs.is_empty() {
        return Ok(0);
    }

    let mut processed = 0usize;
    for job in jobs {
        let job_id: i64 = job.try_get("id")?;
        let track_id: i64 = job.try_get("track_id")?;
        let row = sqlx::query(
            r#"
            SELECT tf.lyrics,
                   tf.lyrics_lrc,
                   (
                       SELECT s.file_path FROM track_sources s
                       WHERE s.track_id = $1
                         AND s.connector = 'local'
                         AND s.available
                         AND s.file_path IS NOT NULL
                       ORDER BY s.id DESC
                       LIMIT 1
                   ) AS file_path
            FROM track_features tf
            WHERE tf.track_id = $1
            "#,
        )
        .bind(track_id)
        .fetch_optional(pool)
        .await?;

        let Some(r) = row else {
            mark_job(
                pool,
                job_id,
                "failed",
                Some("missing lyrics or local file"),
                true,
            )
            .await;
            continue;
        };
        let existing_lrc: Option<String> = r.try_get("lyrics_lrc").ok().flatten();
        if existing_lrc
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            mark_job(pool, job_id, "done", None, false).await;
            processed += 1;
            continue;
        }
        let plain: Option<String> = r.try_get("lyrics").ok().flatten();
        let file_path: Option<String> = r.try_get("file_path").ok().flatten();
        let (Some(plain_lyrics), Some(path_str)) = (
            plain.filter(|s| !s.trim().is_empty()),
            file_path.filter(|s| !s.trim().is_empty()),
        ) else {
            mark_job(
                pool,
                job_id,
                "failed",
                Some("missing lyrics or local file"),
                true,
            )
            .await;
            continue;
        };

        let models_c = std::sync::Arc::clone(models);
        let path_buf = std::path::PathBuf::from(path_str);
        let beam = settings.lyrics_sync_beam;
        let res = tokio::task::spawn_blocking(move || {
            crate::lyrics_sync::sync_audio_file(&models_c, &path_buf, &plain_lyrics, beam)
        })
        .await;

        match res {
            Ok(Ok(Some(outcome))) => {
                let _ = sqlx::query(
                    "UPDATE track_features SET lyrics_lrc = $2, lyrics_lrc_source = 'tinyasr' WHERE track_id = $1 AND lyrics_lrc IS NULL",
                )
                .bind(track_id)
                .bind(&outcome.lrc)
                .execute(pool)
                .await;
                let _ = sqlx::query(
                    "UPDATE tracks SET has_lyrics = TRUE WHERE id = $1 AND NOT has_lyrics",
                )
                .bind(track_id)
                .execute(pool)
                .await;
                mark_job(pool, job_id, "done", None, false).await;
                tracing::info!(
                    track_id,
                    anchored = outcome.anchored_lines,
                    total = outcome.total_lines,
                    word_recall = outcome.word_recall,
                    langs = ?outcome.langs,
                    "lyrics_sync succeeded"
                );
                processed += 1;
            }
            Ok(Ok(None)) => {
                let _ = sqlx::query(
                    "UPDATE track_features SET lyrics_lrc_source = 'tinyasr_failed' WHERE track_id = $1 AND lyrics_lrc IS NULL",
                )
                .bind(track_id)
                .execute(pool)
                .await;
                mark_job(
                    pool,
                    job_id,
                    "done",
                    Some("rejected by confidence gate"),
                    false,
                )
                .await;
                tracing::info!(track_id, "lyrics_sync rejected by confidence gate");
                processed += 1;
            }
            Ok(Err(err)) => {
                mark_job(pool, job_id, "failed", Some(&err), false).await;
                tracing::warn!(track_id, error = %err, "lyrics_sync failed");
            }
            Err(join_err) => {
                let msg = format!("lyrics_sync task join error: {join_err}");
                mark_job(pool, job_id, "failed", Some(&msg), false).await;
                tracing::warn!(track_id, error = %msg, "lyrics_sync task panicked");
            }
        }
    }
    Ok(processed)
}

/// Long-running Rust indexer loop (`tags`, `audio`, `text`, optional `lyrics_sync`).
pub async fn run_worker(pool: PgPool, settings: Settings, mut shutdown: watch::Receiver<bool>) {
    let http = reqwest::Client::new();
    let tinyasr_models = match crate::lyrics_sync::load_models(&settings) {
        Ok(m) => m,
        Err(e) => {
            tracing::warn!(error = %e, "failed to load TinyASR models; lyrics_sync disabled");
            None
        }
    };
    let _ = reset_stale_running(&pool, 10).await;
    let _ = enqueue_all(&pool).await;
    if tinyasr_models.is_some() {
        let _ = enqueue_lyrics_sync(&pool).await;
    }
    tracing::info!(
        lyrics_sync = tinyasr_models.is_some(),
        "kwhale-server indexer started (tags/audio/text; DSP runs in kwhale-dsp)"
    );

    let mut ticks: u64 = 0;
    loop {
        if *shutdown.borrow() {
            break;
        }
        let t = drain_tags(&pool, &settings, &http, 12).await.unwrap_or(0);
        let a = drain_audio(&pool, 32).await.unwrap_or(0);
        let x = drain_text(&pool, &settings, &http, 24).await.unwrap_or(0);
        let l = match tinyasr_models.as_ref() {
            Some(models) => drain_lyrics_sync(&pool, &settings, models, 2)
                .await
                .unwrap_or(0),
            None => 0,
        };

        ticks += 1;
        if ticks.is_multiple_of(30) {
            let _ = enqueue_all(&pool).await;
            if tinyasr_models.is_some() {
                let _ = enqueue_lyrics_sync(&pool).await;
            }
            let _ = reset_stale_running(&pool, 10).await;
        }

        let sleep_dur = if t + a + x + l > 0 {
            Duration::from_millis(250)
        } else {
            Duration::from_secs(5)
        };
        tokio::select! {
            _ = tokio::time::sleep(sleep_dur) => {},
            _ = shutdown.changed() => break,
        }
    }
    tracing::info!("kwhale-server indexer stopped gracefully");
}
