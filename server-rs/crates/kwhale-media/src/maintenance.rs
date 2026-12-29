//! Periodic background maintenance task (cache expiry, stream cache LRU, reconcile, GC).

use std::time::{Duration, Instant};

use kwhale_core::config::Settings;
use sqlx::PgPool;
use tokio::sync::watch;

use crate::downloader::reconcile_missing;
use crate::gc::{purge_search_cache, run_gc};
use crate::stream::evict_stream_cache;

pub fn spawn_background(
    pool: PgPool,
    settings: Settings,
    mut shutdown: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut last_gc = Instant::now() - Duration::from_secs(82_800); // Run first GC ~1h after start.
        let mut last_reconcile = Instant::now();
        let tick_interval = Duration::from_secs(1800);
        let reconcile_interval = Duration::from_secs(21_600);
        let gc_interval = Duration::from_secs(86_400);

        loop {
            tokio::select! {
                _ = tokio::time::sleep(tick_interval) => {
                    if let Err(e) = purge_search_cache(&pool).await {
                        tracing::warn!(error = %e, "periodic search_cache purge failed");
                    }
                    let (ev, _) = evict_stream_cache(&settings);
                    if ev > 0 {
                        tracing::info!(evicted = ev, "stream cache evicted");
                    }
                    if settings.downloader_enabled && last_reconcile.elapsed() >= reconcile_interval {
                        match reconcile_missing(&pool, 500).await {
                            Ok((c, q)) if q > 0 => tracing::info!(candidates = c, queued = q, "reconcile_missing queued tracks"),
                            Ok(_) => {}
                            Err(e) => tracing::warn!(error = %e, "reconcile_missing failed"),
                        }
                        last_reconcile = Instant::now();
                    }
                    if last_gc.elapsed() >= gc_interval {
                        match run_gc(&pool, &settings).await {
                            Ok(st) => tracing::info!(?st, "daily GC completed"),
                            Err(e) => tracing::warn!(error = %e, "daily GC failed"),
                        }
                        last_gc = Instant::now();
                    }
                }
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
            }
        }
    })
}
