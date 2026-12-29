//! Materialized views, mood profiles & scoring calibration refresh.

use std::collections::HashMap;

use serde_json::{Value, json};
use sqlx::{PgPool, Row as _};

use crate::features::{RawDspRow, feature_vector, recompute_corpus_stats};

const VIEWS: &[&str] = &[
    "mv_user_track_stats",
    "mv_user_artist_stats",
    "mv_item_cooccurrence",
];

fn preset_for_local_hour(hour: i32) -> &'static str {
    match hour {
        6..=10 => "morning",
        11..=16 => "focus",
        17..=20 => "evening_chill",
        21..=22 => "party",
        _ => "night",
    }
}

pub async fn refresh_mood_profiles(pool: &PgPool) -> Result<usize, sqlx::Error> {
    let stats = recompute_corpus_stats(pool, 25).await.unwrap_or_default();
    let stats_ref = if stats.is_empty() { None } else { Some(&stats) };

    let rows = sqlx::query(
        r#"
        SELECT e.user_id,
               e.type,
               e.payload->>'mixId' AS mix_id,
               EXTRACT(HOUR FROM COALESCE(e.occurred_at, e.received_at))::int AS hr,
               tf.loudness_lufs, tf.dynamic_complexity, tf.bpm, tf.beat_confidence,
               tf.danceability, tf.onset_rate, tf.spectral_centroid, tf.spectral_rolloff,
               tf.spectral_flux, tf.energy, tf.valence, tf.mfcc_mean, tf.dsp_extra
        FROM events e
        JOIN track_features tf ON tf.track_id = e.track_id
        WHERE e.track_id IS NOT NULL
          AND e.type IN ('play', 'complete', 'repeat', 'skip', 'like', 'dislike')
          AND COALESCE(e.occurred_at, e.received_at) > NOW() - INTERVAL '90 days'
        ORDER BY COALESCE(e.occurred_at, e.received_at) DESC
        LIMIT 20000
        "#,
    )
    .fetch_all(pool)
    .await?;

    struct Bucket {
        pos: Vec<Vec<f32>>,
        neg: usize,
    }
    let mut buckets: HashMap<(i32, &'static str), Bucket> = HashMap::new();
    for r in &rows {
        let uid: i32 = r.try_get("user_id")?;
        let hr: i32 = r.try_get("hr").unwrap_or(12);
        let ev: String = r.try_get("type").unwrap_or_default();
        let mix_id: Option<String> = r.try_get("mix_id").ok().flatten();
        let preset = match mix_id.as_deref() {
            Some("mood:morning") => "morning",
            Some("mood:focus") => "focus",
            Some("mood:evening_chill") => "evening_chill",
            Some("mood:party") => "party",
            Some("mood:night") => "night",
            Some("mood:drive") => "drive",
            _ => preset_for_local_hour(hr),
        };
        let entry = buckets.entry((uid, preset)).or_insert_with(|| Bucket {
            pos: Vec::new(),
            neg: 0,
        });
        if ev == "skip" || ev == "dislike" {
            entry.neg += 1;
        } else if let Some(v) = feature_vector(&RawDspRow::from_pg_row(r), stats_ref) {
            entry.pos.push(v);
        }
    }

    let mut updated = 0usize;
    for ((uid, preset), b) in buckets {
        if b.pos.is_empty() {
            continue;
        }
        let dims = b.pos[0].len();
        let mut acc = vec![0.0_f64; dims];
        for v in &b.pos {
            if v.len() == dims {
                for (o, &x) in acc.iter_mut().zip(v.iter()) {
                    *o += f64::from(x);
                }
            }
        }
        let n = b.pos.len() as f64;
        let centroid: Vec<f32> = acc.into_iter().map(|s| (s / n) as f32).collect();
        sqlx::query(
            r#"
            INSERT INTO user_mood_profiles (user_id, preset, audio_centroid, pos_count, neg_count, updated_at)
            VALUES ($1, $2, $3, $4, $5, NOW())
            ON CONFLICT (user_id, preset) DO UPDATE SET
                audio_centroid = EXCLUDED.audio_centroid,
                pos_count = EXCLUDED.pos_count,
                neg_count = EXCLUDED.neg_count,
                updated_at = NOW()
            "#,
        )
        .bind(uid)
        .bind(preset)
        .bind(&centroid)
        .bind(b.pos.len() as i32)
        .bind(b.neg as i32)
        .execute(pool)
        .await?;
        updated += 1;
    }
    Ok(updated)
}

pub async fn calibrate_scoring_profiles(
    pool: &PgPool,
    min_signals: i64,
) -> Result<usize, sqlx::Error> {
    let counts = sqlx::query(
        r#"
        SELECT type, COUNT(*)::bigint AS n
        FROM events
        WHERE type IN ('complete', 'skip', 'like', 'repeat')
          AND COALESCE(occurred_at, received_at) > NOW() - INTERVAL '30 days'
        GROUP BY type
        "#,
    )
    .fetch_all(pool)
    .await?;
    let mut total = 0i64;
    let mut skips = 0i64;
    for r in counts {
        let t: String = r.try_get("type").unwrap_or_default();
        let n: i64 = r.try_get("n").unwrap_or(0);
        total += n;
        if t == "skip" {
            skips += n;
        }
    }
    if total < min_signals {
        return Ok(0);
    }
    let skip_rate = skips as f64 / total as f64;
    let target_exp = (0.12 + 0.25 * skip_rate).clamp(0.10, 0.35);
    let rows = sqlx::query("SELECT label, params FROM scoring_profiles")
        .fetch_all(pool)
        .await?;
    let mut updated = 0usize;
    for r in rows {
        let label: String = r.try_get("label")?;
        let mut params: Value = r.try_get("params").unwrap_or_else(|_| json!({}));
        if let Some(obj) = params.as_object_mut() {
            obj.insert(
                "exploration".to_owned(),
                json!((target_exp * 1000.0).round() / 1000.0),
            );
        }
        let res = sqlx::query(
            r#"
            UPDATE scoring_profiles
            SET params = $2, version = version + 1, updated_at = NOW()
            WHERE label = $1 AND params IS DISTINCT FROM $2
            "#,
        )
        .bind(&label)
        .bind(params)
        .execute(pool)
        .await?;
        updated += res.rows_affected() as usize;
    }
    Ok(updated)
}

pub async fn refresh_stats(pool: &PgPool) -> Result<(), sqlx::Error> {
    for &view in VIEWS {
        let conc_sql = format!("REFRESH MATERIALIZED VIEW CONCURRENTLY {view}");
        if sqlx::query(kwhale_db::sqlx::AssertSqlSafe(conc_sql))
            .execute(pool)
            .await
            .is_err()
        {
            let plain_sql = format!("REFRESH MATERIALIZED VIEW {view}");
            sqlx::query(kwhale_db::sqlx::AssertSqlSafe(plain_sql))
                .execute(pool)
                .await?;
        }
    }
    let _ = refresh_mood_profiles(pool).await;
    let _ = calibrate_scoring_profiles(pool, 30).await;
    Ok(())
}
