//! Nightly Soulseek `quality_scan` scheduler (02:00–07:00 MSK by default).
//!
//! Native Rust port of `app/services/replacement/night.py`.

use chrono::{DateTime, FixedOffset, TimeDelta, Timelike as _, Utc};
use kwhale_core::config::Settings;
use serde::{Deserialize, Serialize};
use sqlx::PgPool;

pub const NIGHT_QUEUE_PRIORITY: i32 = 50;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NightEnqueueResult {
    pub enqueued: usize,
    pub reason: String,
    pub created_tonight: usize,
    pub limit: usize,
    pub shadow: bool,
}

fn local_dt(now: DateTime<Utc>, utc_offset_hours: f64) -> DateTime<FixedOffset> {
    let offset_secs = (utc_offset_hours * 3_600.0).round() as i32;
    let tz =
        FixedOffset::east_opt(offset_secs).unwrap_or_else(|| FixedOffset::east_opt(0).unwrap());
    now.with_timezone(&tz)
}

pub fn is_night_window(
    now: DateTime<Utc>,
    start_hour: u32,
    end_hour: u32,
    utc_offset_hours: f64,
) -> bool {
    let sh = start_hour % 24;
    let eh = end_hour % 24;
    if sh == eh {
        return false;
    }
    let hour = local_dt(now, utc_offset_hours).hour();
    if sh < eh {
        sh <= hour && hour < eh
    } else {
        hour >= sh || hour < eh
    }
}

pub fn current_night_start_utc(
    now: DateTime<Utc>,
    start_hour: u32,
    utc_offset_hours: f64,
) -> DateTime<Utc> {
    let sh = start_hour % 24;
    let lt = local_dt(now, utc_offset_hours);
    let mut start_local = lt
        .date_naive()
        .and_hms_opt(sh, 0, 0)
        .and_then(|n| n.and_local_timezone(*lt.offset()).single())
        .unwrap_or(lt);
    while start_local > lt {
        start_local -= TimeDelta::days(1);
    }
    start_local.with_timezone(&Utc)
}

pub async fn user_queue_active_count(pool: &PgPool) -> Result<i64, sqlx::Error> {
    sqlx::query_scalar::<_, i64>(
        "SELECT COUNT(*)::bigint FROM replacement_jobs \
         WHERE kind <> 'quality_scan' \
           AND state IN ('queued','collecting','downloading','gating','ml_processing','deciding','quality_check','applying')",
    )
    .fetch_one(pool)
    .await
}

pub async fn enqueue_nightly_quality_jobs(
    pool: &PgPool,
    settings: &Settings,
    now: Option<DateTime<Utc>>,
    shadow: Option<bool>,
) -> Result<NightEnqueueResult, sqlx::Error> {
    let now_dt = now.unwrap_or_else(Utc::now);
    let limit = settings.replacement_quality_night_limit.max(1);
    let shadow_flag = shadow.unwrap_or(settings.replacement_mode != "prod");

    if !settings.replacement_night_enabled {
        return Ok(NightEnqueueResult {
            enqueued: 0,
            reason: "disabled".to_owned(),
            created_tonight: 0,
            limit,
            shadow: shadow_flag,
        });
    }
    if !is_night_window(
        now_dt,
        settings.replacement_night_start_hour,
        settings.replacement_night_end_hour,
        settings.replacement_night_utc_offset_hours,
    ) {
        return Ok(NightEnqueueResult {
            enqueued: 0,
            reason: "outside_window".to_owned(),
            created_tonight: 0,
            limit,
            shadow: shadow_flag,
        });
    }

    let user_active = user_queue_active_count(pool).await?;
    if user_active > 0 {
        return Ok(NightEnqueueResult {
            enqueued: 0,
            reason: "user_queue_busy".to_owned(),
            created_tonight: 0,
            limit,
            shadow: shadow_flag,
        });
    }

    let win_start = current_night_start_utc(
        now_dt,
        settings.replacement_night_start_hour,
        settings.replacement_night_utc_offset_hours,
    );
    let created_tonight: i64 = sqlx::query_scalar(
        "SELECT COUNT(*)::bigint FROM replacement_jobs WHERE kind = 'quality_scan' AND created_at >= $1",
    )
    .bind(win_start)
    .fetch_one(pool)
    .await?;

    let remaining = limit as i64 - created_tonight;
    if remaining <= 0 {
        return Ok(NightEnqueueResult {
            enqueued: 0,
            reason: "nightly_limit_reached".to_owned(),
            created_tonight: created_tonight.max(0) as usize,
            limit,
            shadow: shadow_flag,
        });
    }

    let ids: Vec<i64> = sqlx::query_scalar(
        r#"
        WITH cand AS (
            SELECT q.track_id
            FROM track_quality q
            JOIN tracks t ON t.id = q.track_id
            WHERE q.tier < 6
              AND q.error IS NULL
              AND q.file_path IS NOT NULL AND q.file_path <> ''
              AND t.title !~* '\m(slowed|speed\s*up|sped\s*up|nightcore|8d|rmx|remix|instrumental|karaoke)\M'
              AND lower(t.title) NOT LIKE '%инструментал%'
              AND lower(t.title) NOT LIKE '%караоке%'
              AND EXISTS (
                  SELECT 1 FROM track_sources ts
                  WHERE ts.track_id = q.track_id
                    AND ts.connector = 'local' AND ts.available = TRUE
              )
              AND NOT EXISTS (
                  SELECT 1 FROM replacement_jobs j
                  WHERE j.track_id = q.track_id
                    AND j.state IN ('queued','collecting','downloading','gating','ml_processing','deciding','quality_check','applying','review')
              )
              AND NOT EXISTS (
                  SELECT 1 FROM replacement_jobs j
                  WHERE j.track_id = q.track_id AND j.kind = 'quality_scan'
                    AND (
                        (j.state IN ('not_found', 'applied')
                         AND COALESCE(j.finished_at, j.created_at) >= NOW() - INTERVAL '30 days')
                        OR (j.state = 'failed'
                            AND COALESCE(j.finished_at, j.created_at) >= NOW() - INTERVAL '1 days')
                    )
              )
            ORDER BY
              CASE WHEN q.tier <= 0 THEN 99 ELSE q.tier END ASC,
              q.bitrate_kbps ASC NULLS LAST,
              q.measured_at DESC,
              q.track_id ASC
            LIMIT $1
        ), ins AS (
            INSERT INTO replacement_jobs (track_id, kind, priority, run_after, shadow, metrics, created_at)
            SELECT track_id, 'quality_scan', $2, NOW(), $3, '{"night": true}'::jsonb, $4
            FROM cand
            RETURNING id
        )
        SELECT id FROM ins
        "#,
    )
    .bind(remaining)
    .bind(NIGHT_QUEUE_PRIORITY)
    .bind(shadow_flag)
    .bind(now_dt)
    .fetch_all(pool)
    .await?;

    let n_enq = ids.len();
    if n_enq > 0 {
        tracing::info!(
            enqueued = n_enq,
            shadow = shadow_flag,
            tonight = created_tonight as usize + n_enq,
            limit,
            "nightly quality_scan enqueued"
        );
    }
    Ok(NightEnqueueResult {
        enqueued: n_enq,
        reason: if n_enq > 0 {
            "enqueued"
        } else {
            "no_eligible_tracks"
        }
        .to_owned(),
        created_tonight: created_tonight.max(0) as usize + n_enq,
        limit,
        shadow: shadow_flag,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone as _;

    #[test]
    fn night_window_math_msk() {
        let dt = |y, m, d, h, min| Utc.with_ymd_and_hms(y, m, d, h, min, 0).unwrap();
        // 2026-12-22 23:00 UTC == 2026-12-23 02:00 MSK
        assert!(is_night_window(dt(2026, 12, 22, 23, 0), 2, 7, 3.0));
        assert!(!is_night_window(dt(2026, 12, 22, 22, 59), 2, 7, 3.0));
        assert!(!is_night_window(dt(2026, 12, 23, 4, 0), 2, 7, 3.0));
        assert!(is_night_window(dt(2026, 12, 23, 3, 59), 2, 7, 3.0));
        assert!(is_night_window(dt(2026, 12, 22, 23, 30), 2, 7, 3.0));
        // 22:00-00:00 MSK wrap-around
        assert!(is_night_window(dt(2026, 12, 22, 19, 30), 22, 0, 3.0));
        assert!(is_night_window(dt(2026, 12, 22, 20, 59), 22, 0, 3.0));
        assert!(!is_night_window(dt(2026, 12, 22, 21, 0), 22, 0, 3.0));
        assert!(!is_night_window(dt(2026, 12, 22, 18, 59), 22, 0, 3.0));
        let ws = current_night_start_utc(dt(2026, 12, 23, 1, 0), 2, 3.0);
        assert_eq!(ws, dt(2026, 12, 22, 23, 0));
    }
}
