//! User taste profile loaded from materialized views, favorites, onboarding, and recent events.

use std::collections::HashMap;

use chrono::{DateTime, Duration, Timelike, Utc};
use kwhale_core::genres::genre_families;
use sqlx::{PgPool, Row as _};

use crate::audio_embed::parse_vec_text;
use crate::features::{RawDspRow, feature_vector, load_corpus_stats};
use crate::queue::TEXT_EMBED_MODEL_VERSION;

#[derive(Debug, Clone, Default)]
pub struct UserContext {
    pub energy: Option<f64>,
    pub valence: Option<f64>,
    pub bpm: Option<f64>,
    pub local_hour: u32,
}

#[derive(Debug, Clone, Default)]
pub struct TasteVectors {
    pub taste: Option<Vec<f32>>,
    pub recent: Option<Vec<f32>>,
    pub skip: Option<Vec<f32>>,
    pub text_taste: Option<Vec<f32>>,
    pub moods: HashMap<String, Vec<f32>>,
}

#[derive(Debug, Clone, Default)]
pub struct UserProfile {
    pub artists: HashMap<String, f64>,
    pub genres: HashMap<String, f64>,
    pub context: UserContext,
    pub seeds: Vec<i64>,
    pub taste: TasteVectors,
    pub history_days: f64,
}

#[derive(Debug, Clone)]
struct TrackInteraction {
    artists: Vec<String>,
    genre: Option<String>,
    genres_norm: Vec<String>,
    plays: f64,
    completes: f64,
    repeats: f64,
    skip_weight: f64,
    last_played: Option<DateTime<Utc>>,
    liked: bool,
    liked_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Default)]
struct OnboardingData {
    genres: Vec<String>,
    artists: Vec<String>,
}

fn days_since(dt: Option<DateTime<Utc>>, now: DateTime<Utc>) -> f64 {
    match dt {
        Some(ts) => ((now - ts).num_milliseconds() as f64 / 86_400_000.0).max(0.0),
        None => 30.0,
    }
}

fn saturate(raw_by_key: HashMap<String, f64>, half_point: f64) -> HashMap<String, f64> {
    let mut peak = half_point;
    for &v in raw_by_key.values() {
        if v > peak {
            peak = v;
        }
    }
    let mut out = HashMap::new();
    for (k, v) in raw_by_key {
        if v <= 0.0 {
            continue;
        }
        let abs_conf = v / (v + half_point);
        let rel_conf = v / peak;
        let val = ((0.55 * rel_conf + 0.45 * abs_conf) * 10_000.0).round() / 10_000.0;
        out.insert(k, val.min(1.0));
    }
    out
}

async fn load_interactions(
    pool: &PgPool,
    user_id: i32,
) -> Result<Vec<TrackInteraction>, sqlx::Error> {
    let rows = sqlx::query(
        r#"
        SELECT COALESCE(s.track_id, f.track_id) AS track_id,
               t.artists,
               t.genre,
               t.genres_norm,
               COALESCE(s.plays, 0)::float8       AS plays,
               COALESCE(s.completes, 0)::float8   AS completes,
               COALESCE(s.skips, 0)::float8       AS skips,
               COALESCE(s.skip_weight, 0)::float8 AS skip_weight,
               COALESCE(s.repeats, 0)::float8     AS repeats,
               s.last_played,
               (f.track_id IS NOT NULL)           AS liked,
               f.created_at                       AS liked_at
        FROM mv_user_track_stats s
        FULL OUTER JOIN favorites f
          ON f.user_id = s.user_id AND f.track_id = s.track_id
        JOIN tracks t ON t.id = COALESCE(s.track_id, f.track_id)
        WHERE COALESCE(s.user_id, f.user_id) = $1
        "#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await?;

    Ok(rows
        .into_iter()
        .map(|r| {
            let skips: f64 = r.try_get("skips").unwrap_or(0.0);
            let skip_weight: f64 = r
                .try_get::<Option<f64>, _>("skip_weight")
                .ok()
                .flatten()
                .unwrap_or(skips);
            TrackInteraction {
                artists: r
                    .try_get::<Option<Vec<String>>, _>("artists")
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
                genre: r.try_get("genre").ok().flatten(),
                genres_norm: r
                    .try_get::<Option<Vec<String>>, _>("genres_norm")
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
                plays: r.try_get("plays").unwrap_or(0.0),
                completes: r.try_get("completes").unwrap_or(0.0),
                repeats: r.try_get("repeats").unwrap_or(0.0),
                skip_weight,
                last_played: r.try_get("last_played").ok().flatten(),
                liked: r.try_get("liked").unwrap_or(false),
                liked_at: r.try_get("liked_at").ok().flatten(),
            }
        })
        .collect())
}

async fn load_onboarding(pool: &PgPool, user_id: i32) -> OnboardingData {
    let row =
        sqlx::query("SELECT genres, artists, artist_ids FROM user_onboarding WHERE user_id = $1")
            .bind(user_id)
            .fetch_optional(pool)
            .await
            .ok()
            .flatten();
    let Some(r) = row else {
        return OnboardingData::default();
    };
    let genres: Vec<String> = r
        .try_get::<Option<Vec<String>>, _>("genres")
        .ok()
        .flatten()
        .unwrap_or_default();
    let mut names: Vec<String> = r
        .try_get::<Option<Vec<String>>, _>("artists")
        .ok()
        .flatten()
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let raw_ids: Vec<i64> = r
        .try_get::<Option<Vec<String>>, _>("artist_ids")
        .ok()
        .flatten()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|s| s.trim().parse::<i64>().ok())
        .collect();
    if !raw_ids.is_empty()
        && let Ok(ar_rows) = sqlx::query("SELECT name FROM artists WHERE id = ANY($1)")
            .bind(&raw_ids)
            .fetch_all(pool)
            .await
    {
        for ar in ar_rows {
            if let Ok(nm) = ar.try_get::<String, _>("name") {
                let low = nm.trim().to_lowercase();
                if !low.is_empty() && !names.contains(&low) {
                    names.push(low);
                }
            }
        }
    }
    OnboardingData {
        genres,
        artists: names,
    }
}

fn compute_artist_affinity(
    interactions: &[TrackInteraction],
    onboarding: &OnboardingData,
) -> HashMap<String, f64> {
    let now = Utc::now();
    let mut by_artist: HashMap<String, Vec<f64>> = HashMap::new();

    for row in interactions {
        let artists: Vec<String> = row
            .artists
            .iter()
            .map(|a| a.trim().to_lowercase())
            .filter(|a| !a.is_empty())
            .collect();
        if artists.is_empty() {
            continue;
        }
        let days = days_since(row.last_played.or(row.liked_at), now);
        let decay = (-days / 90.0).exp();
        let like_decay = if row.liked {
            (-days_since(row.liked_at, now) / 365.0).exp()
        } else {
            0.0
        };
        let pos =
            3.0 * like_decay + (1.8 * row.completes + 1.0 * row.repeats + 0.35 * row.plays) * decay;
        let neg = 0.7 * row.skip_weight * decay;
        let net = (pos - neg).max(-1.5);
        if net == 0.0 {
            continue;
        }
        for (idx, name) in artists.into_iter().enumerate() {
            let factor = if idx == 0 { 1.0 } else { 0.5 };
            by_artist.entry(name).or_default().push(net * factor);
        }
    }

    let mut raw = HashMap::new();
    for (name, mut scores) in by_artist {
        scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let agg: f64 = scores
            .iter()
            .take(25)
            .enumerate()
            .map(|(idx, &val)| val / (1.0 + 0.18 * idx as f64))
            .sum();
        if agg > 0.0 {
            raw.insert(name, agg);
        }
    }

    if raw.len() < 5 {
        for name in &onboarding.artists {
            raw.entry(name.clone()).or_insert(2.5);
        }
    }
    saturate(raw, 5.0)
}

fn compute_genre_affinity(
    interactions: &[TrackInteraction],
    onboarding: &OnboardingData,
) -> HashMap<String, f64> {
    let now = Utc::now();
    let mut by_family: HashMap<String, Vec<f64>> = HashMap::new();

    for row in interactions {
        let families: Vec<String> = if !row.genres_norm.is_empty() {
            row.genres_norm.clone()
        } else if let Some(ref g) = row.genre {
            genre_families(g).into_iter().map(str::to_owned).collect()
        } else {
            Vec::new()
        };
        if families.is_empty() {
            continue;
        }
        let days = days_since(row.last_played.or(row.liked_at), now);
        let decay = (-days / 90.0).exp();
        let like_decay = if row.liked {
            (-days_since(row.liked_at, now) / 365.0).exp()
        } else {
            0.0
        };
        let weight = 3.0 * like_decay
            + (1.8 * row.completes + 1.0 * row.repeats + 0.35 * row.plays) * decay
            - 0.5 * row.skip_weight * decay;
        if weight <= 0.0 {
            continue;
        }
        for fam in families {
            by_family.entry(fam).or_default().push(weight);
        }
    }

    let mut raw = HashMap::new();
    for (fam, mut scores) in by_family {
        scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let agg: f64 = scores
            .iter()
            .take(40)
            .enumerate()
            .map(|(idx, &val)| val / (1.0 + 0.08 * idx as f64))
            .sum();
        if agg > 0.0 {
            raw.insert(fam, agg);
        }
    }

    if raw.len() < 3 {
        for raw_g in &onboarding.genres {
            for fam in genre_families(raw_g) {
                raw.entry(fam.to_owned()).or_insert(3.0);
            }
        }
    }
    saturate(raw, 8.0)
}

pub async fn load_genre_affinity(
    pool: &PgPool,
    user_id: i32,
) -> Result<HashMap<String, f64>, sqlx::Error> {
    let interactions = load_interactions(pool, user_id).await?;
    let onboarding = load_onboarding(pool, user_id).await;
    Ok(compute_genre_affinity(&interactions, &onboarding))
}

pub async fn load_context(pool: &PgPool, user_id: i32) -> UserContext {
    let tz_offset: i64 = sqlx::query_scalar(
        r#"
        SELECT (payload->>'timezoneOffsetMinutes')::int::bigint
        FROM events
        WHERE user_id = $1
          AND (payload->>'timezoneOffsetMinutes') ~ '^-?\d+$'
        ORDER BY COALESCE(occurred_at, received_at) DESC
        LIMIT 1
        "#,
    )
    .bind(user_id)
    .fetch_optional(pool)
    .await
    .ok()
    .flatten()
    .unwrap_or(180);

    let local_hour = (Utc::now() + Duration::minutes(tz_offset)).hour();
    let hourly = sqlx::query(
        r#"
        SELECT AVG(tf.energy)::float8 AS energy,
               AVG(tf.valence)::float8 AS valence,
               AVG(tf.bpm)::float8 AS bpm
        FROM events e
        JOIN track_features tf ON tf.track_id = e.track_id
        WHERE e.user_id = $1
          AND e.type IN ('play', 'complete', 'repeat')
          AND tf.energy IS NOT NULL
          AND EXTRACT(
              HOUR FROM (
                  COALESCE(e.occurred_at, e.received_at)
                  + make_interval(mins => COALESCE(
                      CASE WHEN (e.payload->>'timezoneOffsetMinutes') ~ '^-?\d+$'
                           THEN (e.payload->>'timezoneOffsetMinutes')::int
                           ELSE $3 END,
                      $3
                  ))
              )
          )::int = $2
        "#,
    )
    .bind(user_id)
    .bind(local_hour as i32)
    .bind(tz_offset as i32)
    .fetch_optional(pool)
    .await
    .ok()
    .flatten();

    let recent = sqlx::query(
        r#"
        SELECT tf.energy::float8 AS energy,
               tf.valence::float8 AS valence,
               tf.bpm::float8 AS bpm
        FROM events e
        JOIN track_features tf ON tf.track_id = e.track_id
        WHERE e.user_id = $1
          AND e.type IN ('play', 'complete', 'repeat')
          AND tf.energy IS NOT NULL
          AND NOT EXISTS (
              SELECT 1 FROM events sk
              WHERE sk.user_id = e.user_id
                AND sk.track_id = e.track_id
                AND sk.playback_id IS NOT NULL
                AND sk.playback_id = e.playback_id
                AND sk.type = 'skip'
                AND (sk.payload->>'listenedMs') ~ '^\d+$'
                AND (sk.payload->>'listenedMs')::bigint < 25000
          )
        ORDER BY COALESCE(e.occurred_at, e.received_at) DESC
        LIMIT 3
        "#,
    )
    .bind(user_id)
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    let blend = |col: &str| -> Option<f64> {
        let mut total_w = 0.0_f64;
        let mut acc = 0.0_f64;
        if let Some(ref hr) = hourly
            && let Some(hv) = hr.try_get::<Option<f64>, _>(col).ok().flatten()
        {
            acc += 0.55 * hv;
            total_w += 0.55;
        }
        let rvals: Vec<f64> = recent
            .iter()
            .filter_map(|r| r.try_get::<Option<f64>, _>(col).ok().flatten())
            .collect();
        if !rvals.is_empty() {
            let mean = rvals.iter().sum::<f64>() / rvals.len() as f64;
            acc += 0.45 * mean;
            total_w += 0.45;
        }
        (total_w > 0.0).then_some(acc / total_w)
    };

    UserContext {
        energy: blend("energy"),
        valence: blend("valence"),
        bpm: blend("bpm"),
        local_hour,
    }
}

pub async fn load_seed_ids(pool: &PgPool, user_id: i32, limit: i64) -> Vec<i64> {
    sqlx::query_scalar::<_, i64>(
        r#"
        SELECT track_id
        FROM (
            SELECT track_id, 3.0::float8 AS score
            FROM favorites
            WHERE user_id = $1
            UNION ALL
            SELECT track_id, (2.0 * completes + 1.5 * repeats + 0.3 * plays - skip_weight)::float8 AS score
            FROM mv_user_track_stats
            WHERE user_id = $1 AND (completes >= 1 OR repeats >= 1 OR plays >= 2)
        ) q
        GROUP BY track_id
        HAVING MAX(score) > 0
        ORDER BY MAX(score) DESC, track_id DESC
        LIMIT $2
        "#,
    )
    .bind(user_id)
    .bind(limit)
    .fetch_all(pool)
    .await
    .unwrap_or_default()
}

fn weighted_mean(parts: &[(f64, Vec<f32>)]) -> Option<Vec<f32>> {
    let total: f64 = parts.iter().map(|(w, _)| *w).sum();
    if total <= 0.0 || parts.is_empty() {
        return None;
    }
    let dims = parts[0].1.len();
    if dims == 0 {
        return None;
    }
    let mut out = vec![0.0_f64; dims];
    for (w, vec) in parts {
        if vec.len() != dims {
            continue;
        }
        for (o, &v) in out.iter_mut().zip(vec.iter()) {
            *o += w * f64::from(v);
        }
    }
    let norm = out.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm <= 1e-9 {
        Some(out.into_iter().map(|v| (v / total) as f32).collect())
    } else {
        Some(
            out.into_iter()
                .map(|v| (((v / norm) * 1e6).round() / 1e6) as f32)
                .collect(),
        )
    }
}

pub async fn load_taste_vectors(pool: &PgPool, user_id: i32) -> TasteVectors {
    let stats = load_corpus_stats(pool).await.unwrap_or_default();
    let stats_ref = if stats.is_empty() { None } else { Some(&stats) };

    let rows = sqlx::query(
        r#"
        SELECT tf.loudness_lufs, tf.dynamic_complexity, tf.bpm, tf.beat_confidence,
               tf.danceability, tf.onset_rate, tf.spectral_centroid, tf.spectral_rolloff,
               tf.spectral_flux, tf.energy, tf.valence, tf.mfcc_mean, tf.dsp_extra,
               COALESCE(st.plays, 0)::float8       AS plays,
               COALESCE(st.completes, 0)::float8   AS completes,
               COALESCE(st.skips, 0)::float8       AS skips,
               COALESCE(st.skip_weight, 0)::float8 AS skip_weight,
               COALESCE(st.repeats, 0)::float8     AS repeats,
               st.last_played,
               (f.track_id IS NOT NULL)            AS liked,
               f.created_at                        AS liked_at,
               te.vec::text                        AS text_vec
        FROM track_features tf
        LEFT JOIN mv_user_track_stats st
          ON st.track_id = tf.track_id AND st.user_id = $1
        LEFT JOIN favorites f
          ON f.track_id = tf.track_id AND f.user_id = $1
        LEFT JOIN track_emb_text te
          ON te.track_id = tf.track_id
         AND te.model_version = $2
        WHERE st.track_id IS NOT NULL OR f.track_id IS NOT NULL
        "#,
    )
    .bind(user_id)
    .bind(TEXT_EMBED_MODEL_VERSION)
    .fetch_all(pool)
    .await
    .unwrap_or_default();

    let now = Utc::now();
    type TextPart = (bool, Option<DateTime<Utc>>, f64, Vec<f32>);
    let mut taste_parts = Vec::new();
    let mut text_parts: Vec<TextPart> = Vec::new();
    let mut skip_parts = Vec::new();
    let mut recent_rows: Vec<(DateTime<Utc>, Vec<f32>)> = Vec::new();

    for row in &rows {
        let liked: bool = row.try_get("liked").unwrap_or(false);
        let plays: f64 = row.try_get("plays").unwrap_or(0.0);
        let completes: f64 = row.try_get("completes").unwrap_or(0.0);
        let repeats: f64 = row.try_get("repeats").unwrap_or(0.0);
        let skips: f64 = row.try_get("skips").unwrap_or(0.0);
        let skip_weight: f64 = row
            .try_get::<Option<f64>, _>("skip_weight")
            .ok()
            .flatten()
            .unwrap_or(skips);
        let last_played: Option<DateTime<Utc>> = row.try_get("last_played").ok().flatten();
        let liked_at: Option<DateTime<Utc>> = row.try_get("liked_at").ok().flatten();
        let ts = last_played.or(liked_at);
        let days = days_since(ts, now);
        let decay = (-days / 120.0).exp();
        let weight = (if liked { 3.0 } else { 0.0 })
            + (1.8 * completes + 1.0 * repeats + 0.35 * plays) * decay
            - 0.6 * skip_weight * decay;

        if let Some(vec) = feature_vector(&RawDspRow::from_pg_row(row), stats_ref) {
            if weight > 0.0 {
                taste_parts.push((weight, vec.clone()));
                if let Some(t) = ts {
                    recent_rows.push((t, vec.clone()));
                }
            }
            if skip_weight >= 1.4 && completes == 0.0 && !liked {
                skip_parts.push((skip_weight, vec));
            }
        }

        if (liked || completes > 0.0 || plays >= 2.0)
            && weight > 0.5
            && let Some(raw_tv) = row.try_get::<Option<String>, _>("text_vec").ok().flatten()
            && let Some(tvec) = parse_vec_text(&raw_tv)
            && !tvec.is_empty()
        {
            text_parts.push((liked, ts, weight, tvec));
        }
    }

    text_parts.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
    });
    let text_weighted: Vec<(f64, Vec<f32>)> = text_parts
        .into_iter()
        .take(100)
        .map(|(_, _, w, v)| (w, v))
        .collect();

    recent_rows.sort_by_key(|pair| std::cmp::Reverse(pair.0));
    let recent_parts: Vec<(f64, Vec<f32>)> = recent_rows
        .into_iter()
        .take(40)
        .enumerate()
        .map(|(i, (_, v))| (1.0 / (1.0 + 0.05 * i as f64), v))
        .collect();

    let mood_rows = sqlx::query(
        "SELECT preset, audio_centroid FROM user_mood_profiles WHERE user_id = $1 AND pos_count >= 2",
    )
    .bind(user_id)
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    let mut moods = HashMap::new();
    for mr in mood_rows {
        if let (Ok(preset), Some(vec)) = (
            mr.try_get::<String, _>("preset"),
            mr.try_get::<Option<Vec<f32>>, _>("audio_centroid")
                .ok()
                .flatten(),
        ) {
            moods.insert(preset, vec);
        }
    }

    TasteVectors {
        taste: weighted_mean(&taste_parts),
        recent: weighted_mean(&recent_parts),
        skip: weighted_mean(&skip_parts),
        text_taste: weighted_mean(&text_weighted),
        moods,
    }
}

fn history_span_days(interactions: &[TrackInteraction]) -> f64 {
    if interactions.is_empty() {
        return 60.0;
    }
    let now = Utc::now();
    let mut max_days = 0.0_f64;
    for row in interactions {
        if let Some(ts) = row.last_played {
            max_days = max_days.max(days_since(Some(ts), now));
        }
        if let Some(ts) = row.liked_at {
            max_days = max_days.max(days_since(Some(ts), now));
        }
    }
    if max_days > 0.0 { max_days } else { 60.0 }
}

pub async fn load_profile(pool: &PgPool, user_id: i32) -> UserProfile {
    let interactions = load_interactions(pool, user_id).await.unwrap_or_default();
    let onboarding = load_onboarding(pool, user_id).await;
    let artists = compute_artist_affinity(&interactions, &onboarding);
    let genres = compute_genre_affinity(&interactions, &onboarding);
    let history_days = history_span_days(&interactions);
    let context = load_context(pool, user_id).await;
    let seeds = load_seed_ids(pool, user_id, 50).await;
    let taste = load_taste_vectors(pool, user_id).await;
    UserProfile {
        artists,
        genres,
        context,
        seeds,
        taste,
        history_days,
    }
}
