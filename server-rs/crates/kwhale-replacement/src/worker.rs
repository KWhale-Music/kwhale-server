//! Standalone replacement worker loop (`max_concurrent=1`).
//!
//! Native Rust port of `app/replacement_worker.py`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use kwhale_connectors::ConnectorRegistry;
use kwhale_core::config::Settings;
use serde_json::Value;
use sqlx::{PgPool, Row as _};
use tokio::sync::watch;

use crate::connectors_v3::{SoulseekAdapter, normalize_slskd_api_base};
use crate::engine_v3::{ClaimedJob, process_job_v3};
use crate::night;
use crate::soulseek_client::reconcile_transfers;

pub async fn set_status(pool: &PgPool, name: &str, status: &str, message: &str) {
    let end = message.floor_char_boundary(500);
    if let Err(err) = sqlx::query(
        r#"
        INSERT INTO service_status (name, status, message, updated_at)
        VALUES ($1, $2, $3, NOW())
        ON CONFLICT (name) DO UPDATE
        SET status = EXCLUDED.status, message = EXCLUDED.message, updated_at = NOW()
        "#,
    )
    .bind(name)
    .bind(status)
    .bind(&message[..end])
    .execute(pool)
    .await
    {
        tracing::warn!(service = name, error = %err, "service_status update failed");
    }
}

/// Return interrupted non-`applying` jobs back to `queued` (safe: single worker process).
pub async fn recover_interrupted_jobs(
    pool: &PgPool,
    max_idle_minutes: Option<i32>,
) -> Result<usize, sqlx::Error> {
    let ids: Vec<i64> = if let Some(mins) = max_idle_minutes {
        sqlx::query_scalar(
            r#"
            UPDATE replacement_jobs
            SET state = 'queued', run_after = NOW(), started_at = NULL, updated_at = NOW(),
                error = NULL,
                metrics = jsonb_set(
                    COALESCE(metrics, '{}'::jsonb),
                    '{recovery}',
                    jsonb_build_object('prev_state', state, 'recovered_at', NOW()::text),
                    true
                )
            WHERE state IN ('collecting','downloading','gating','ml_processing','deciding','quality_check')
              AND updated_at < NOW() - make_interval(mins => $1)
            RETURNING id
            "#,
        )
        .bind(mins)
        .fetch_all(pool)
        .await?
    } else {
        sqlx::query_scalar(
            r#"
            UPDATE replacement_jobs
            SET state = 'queued', run_after = NOW(), started_at = NULL, updated_at = NOW(),
                error = NULL,
                metrics = jsonb_set(
                    COALESCE(metrics, '{}'::jsonb),
                    '{recovery}',
                    jsonb_build_object('prev_state', state, 'recovered_at', NOW()::text),
                    true
                )
            WHERE state IN ('collecting','downloading','gating','ml_processing','deciding','quality_check')
            RETURNING id
            "#,
        )
        .fetch_all(pool)
        .await?
    };

    if !ids.is_empty() {
        let sample: Vec<i64> = ids.iter().take(15).copied().collect();
        tracing::warn!(
            count = ids.len(),
            ?sample,
            "recovered interrupted replacement jobs to queued"
        );
    }
    Ok(ids.len())
}

fn row_to_claimed(r: sqlx::postgres::PgRow) -> ClaimedJob {
    ClaimedJob {
        id: r.try_get("id").unwrap_or(0),
        track_id: r.try_get("track_id").unwrap_or(0),
        kind: r.try_get("kind").unwrap_or_default(),
        state: r.try_get("state").unwrap_or_default(),
        batch_no: r.try_get("batch_no").unwrap_or(0),
        shadow: r.try_get("shadow").unwrap_or(true),
        applied_candidate_id: r.try_get("applied_candidate_id").ok().flatten(),
        metrics: r
            .try_get::<sqlx::types::Json<Value>, _>("metrics")
            .map(|j| j.0)
            .unwrap_or_else(|_| Value::Object(serde_json::Map::new())),
    }
}

/// Claim next eligible replacement job (`applying` always preempts night window).
pub async fn claim_next_job(
    pool: &PgPool,
    allow_queued: bool,
    allow_quality_scan: bool,
) -> Result<Option<ClaimedJob>, sqlx::Error> {
    if let Some(row) = sqlx::query(
        r#"
        SELECT id, track_id, kind, state, batch_no, shadow, applied_candidate_id, metrics
        FROM replacement_jobs
        WHERE state = 'applying'
        ORDER BY updated_at ASC, id ASC
        LIMIT 1
        "#,
    )
    .fetch_optional(pool)
    .await?
    {
        return Ok(Some(row_to_claimed(row)));
    }

    if !allow_queued {
        return Ok(None);
    }

    let row = sqlx::query(
        r#"
        SELECT id, track_id, kind, state, batch_no, shadow, applied_candidate_id, metrics
        FROM replacement_jobs
        WHERE state = 'queued' AND run_after <= NOW()
          AND ($1::boolean OR kind <> 'quality_scan')
        ORDER BY priority ASC, run_after ASC, id ASC
        LIMIT 1
        "#,
    )
    .bind(allow_quality_scan)
    .fetch_optional(pool)
    .await?;

    Ok(row.map(row_to_claimed))
}

pub async fn run_worker(
    pool: PgPool,
    settings: Settings,
    registry: Arc<ConnectorRegistry>,
    mut stop_rx: watch::Receiver<bool>,
) {
    tracing::info!(
        mode = %settings.replacement_mode,
        night = settings.replacement_night_enabled,
        slskd_configured = !settings.slskd_url.is_empty(),
        "starting replacement v3 worker"
    );

    if let Err(err) = recover_interrupted_jobs(&pool, None).await {
        tracing::warn!(error = %err, "startup recovery failed");
    }

    let api_base = normalize_slskd_api_base(&settings.slskd_url);
    if !api_base.is_empty() {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_default();
        reconcile_transfers(&api_base, &settings.slskd_api_key, &http).await;
    }

    let soul_adapter = Arc::new(SoulseekAdapter::from_settings(&settings));
    if soul_adapter.configured() {
        let _ = soul_adapter.supervisor_tick_full(Some(&pool)).await;
    }
    set_status(
        &pool,
        "replacement_worker",
        "ok",
        &format!("started mode={} engine=v3", settings.replacement_mode),
    )
    .await;

    // Background 15 s Soulseek watchdog task.
    let wd_pool = pool.clone();
    let wd_soul = Arc::clone(&soul_adapter);
    let wd_settings = settings.clone();
    let mut wd_stop = stop_rx.clone();
    let wd_handle = tokio::spawn(async move {
        loop {
            if *wd_stop.borrow() {
                break;
            }
            let sup = wd_soul.supervisor_tick_full(Some(&wd_pool)).await;
            let h_status = sup
                .pointer("/health/status")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            let heals = wd_soul.heal_counters().await;
            set_status(
                &wd_pool,
                "replacement_worker",
                "ok",
                &format!(
                    "mode={} engine=v3 soulseek={} heals=({}/{}/{}) night={} window={:02}-{:02}UTC+{}",
                    wd_settings.replacement_mode,
                    h_status,
                    heals.put_server,
                    heals.hard_restart,
                    heals.failed_heals,
                    wd_settings.replacement_night_enabled,
                    wd_settings.replacement_night_start_hour,
                    wd_settings.replacement_night_end_hour,
                    wd_settings.replacement_night_utc_offset_hours,
                ),
            )
            .await;

            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(15)) => {}
                _ = wd_stop.changed() => {
                    if *wd_stop.borrow() {
                        break;
                    }
                }
            }
        }
    });

    let mut last_night_check: Option<Instant> = None;
    let mut last_reap_check = Instant::now();
    let poll_dur = Duration::from_secs_f64(settings.replacement_poll_sec.max(0.5));

    loop {
        if *stop_rx.borrow() {
            break;
        }
        if last_night_check.is_none_or(|t| t.elapsed() >= Duration::from_secs(60)) {
            last_night_check = Some(Instant::now());
            match night::enqueue_nightly_quality_jobs(&pool, &settings, None, None).await {
                Ok(res) => {
                    set_status(
                        &pool,
                        "quality_scan",
                        "ok",
                        &format!(
                            "reason={} enqueued={} tonight={}/{}",
                            res.reason, res.enqueued, res.created_tonight, res.limit
                        ),
                    )
                    .await;
                }
                Err(err) => {
                    tracing::warn!(error = %err, "night quality_scan tick failed");
                    set_status(&pool, "quality_scan", "error", &err.to_string()).await;
                }
            }
        }
        if last_reap_check.elapsed() >= Duration::from_secs(600) {
            last_reap_check = Instant::now();
            let _ = recover_interrupted_jobs(&pool, Some(90)).await;
        }

        let night_on = settings.replacement_night_enabled;
        let in_window = if night_on {
            night::is_night_window(
                Utc::now(),
                settings.replacement_night_start_hour,
                settings.replacement_night_end_hour,
                settings.replacement_night_utc_offset_hours,
            )
        } else {
            false
        };
        let allow_queued = if night_on { in_window } else { true };
        let allow_qs = if night_on { in_window } else { false };

        match claim_next_job(&pool, allow_queued, allow_qs).await {
            Ok(Some(job)) => {
                let was_applying = job.state == "applying";
                tracing::info!(
                    job_id = job.id,
                    track_id = job.track_id,
                    kind = %job.kind,
                    state = %job.state,
                    shadow = job.shadow,
                    "processing replacement job"
                );
                process_job_v3(
                    &pool,
                    &settings,
                    Arc::clone(&registry),
                    &job,
                    Some(Arc::clone(&soul_adapter)),
                )
                .await;
                if was_applying {
                    // Prevent hot-looping if applying keeps failing transiently.
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
                continue;
            }
            Ok(None) => {}
            Err(err) => {
                tracing::error!(error = %err, "claim_next_job failed");
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        }

        tokio::select! {
            _ = tokio::time::sleep(poll_dur) => {}
            _ = stop_rx.changed() => {
                if *stop_rx.borrow() {
                    break;
                }
            }
        }
    }

    let _ = wd_handle.await;
    set_status(&pool, "replacement_worker", "stopped", "graceful shutdown").await;
}
