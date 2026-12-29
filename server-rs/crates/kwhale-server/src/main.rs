use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use kwhale_api::state::AppState;
use kwhale_connectors::external::load_external_connectors;
use kwhale_connectors::httpcore::HttpCore;
use kwhale_connectors::{ConnectorContext, ConnectorRegistry};
use kwhale_core::config::Settings;
use tokio::sync::watch;

mod shadow_tee;

#[derive(Debug, Parser)]
#[command(
    name = "kwhale-server",
    version,
    about = "KWhale v3 Rust server multi-role runner"
)]
struct Cli {
    #[command(subcommand)]
    command: Role,
}

#[derive(Debug, Subcommand)]
enum Role {
    /// Run the HTTP API server (`/v1`, `/admin`, `/share`, `/share/embed`).
    Api,
    /// Run the background download queue worker.
    Downloader,
    /// Run the indexer worker (`tags`, `audio`, `text`; DSP runs in `kwhale-dsp`).
    Indexer,
    /// Run the replacement v3 worker.
    Replacement,
    /// Apply database schema migrations and bootstrap seed data.
    Migrate,
    /// Run an async read-only traffic mirror proxy in front of Python primary.
    ShadowTee {
        #[arg(long, default_value = "0.0.0.0:8000")]
        listen: String,
        #[arg(long, default_value = "http://kwhale-api-1:8000")]
        primary: String,
        #[arg(long, default_value = "http://api:8000")]
        shadow: String,
        #[arg(long, default_value = "127.0.0.1:8001")]
        stats_listen: String,
        #[arg(long)]
        log_path: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        max_inflight: usize,
        #[arg(long, default_value_t = 8000)]
        shadow_timeout_ms: u64,
    },
    /// Run one isolated GigaAM encode batch via `libtranscribe.so`.
    GigaamEncode {
        #[arg(long)]
        manifest: String,
    },
    /// Run library repair utilities (`--merge-isrc`, `--enrich-metadata`, `--dry-run`).
    Repair {
        #[arg(long)]
        merge_isrc: bool,
        #[arg(long)]
        enrich_metadata: bool,
        #[arg(long)]
        dry_run: bool,
    },
    /// Manage WebM Opus transcode libraries.
    Transcode {
        #[arg(long)]
        backfill: bool,
        #[arg(long, default_value_t = 2)]
        workers: usize,
    },
    /// Run audio quality inspection/scan utilities.
    Quality {
        #[arg(long, default_value_t = 500)]
        limit: i64,
    },
    /// Run offline recommendation evaluation benchmarks.
    EvalRec {
        #[arg(long)]
        user: Option<i32>,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long)]
        benchmark: bool,
        #[arg(long, default_value_t = 30)]
        days: i32,
    },
}

async fn build_registry(ctx: &ConnectorContext) -> ConnectorRegistry {
    let mut registry = ConnectorRegistry::new();
    #[cfg(feature = "local-connectors")]
    kwhale_connectors_local::register_all(&mut registry, ctx);

    let ext_dir = std::env::var("CONNECTORS_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| ctx.settings.data_dir.join("connectors.d"));
    let ext_client = ctx.httpcore.client("providers").await;
    let loaded = load_external_connectors(&ext_dir, &mut registry, ext_client);
    if !loaded.is_empty() {
        tracing::info!(dir = %ext_dir.display(), external = ?loaded, "loaded drop-in connectors");
    }
    registry
}

async fn wait_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    // Run isolated GigaAM encoder strictly single-threaded before starting Tokio
    // so `TRANSCRIBE_DUMP_DIR` / `TRANSCRIBE_ENCODE_ONLY` env setup has no threads racing.
    if let Role::GigaamEncode { manifest } = cli.command {
        kwhale_replacement::gigaam_ffi::run_encode_manifest(&PathBuf::from(manifest))?;
        return Ok(());
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async_main(cli))
}

async fn async_main(cli: Cli) -> Result<()> {
    let settings = Settings::from_env()?;
    let httpcore = HttpCore::new(&settings);

    match cli.command {
        Role::Api => {
            settings.validate_security()?;

            let pool = kwhale_db::connect_pool(
                &settings.database_url,
                settings.db_pool_size + settings.db_max_overflow,
                settings.db_statement_timeout_ms,
            )
            .await?;
            kwhale_db::apply_schema(&pool).await?;
            if let Err(err) = httpcore.load_proxy_settings(&pool).await {
                tracing::warn!(error = %err, "failed to load proxy_settings from DB");
            }
            kwhale_api::routes::auth::ensure_seed_user(&pool, &settings).await?;
            if let Err(err) = kwhale_rec::scoring::seed_profiles(&pool).await {
                tracing::warn!(error = %err, "failed to seed default scoring_profiles");
            }

            let httpcore_arc = Arc::new(httpcore);
            let ctx = ConnectorContext::new(
                Some(pool.clone()),
                Arc::new(settings.clone()),
                Arc::clone(&httpcore_arc),
            );
            let registry = build_registry(&ctx).await;

            let host = std::env::var("KWHALE_HOST").unwrap_or_else(|_| "0.0.0.0".to_owned());
            let port: u16 = std::env::var("KWHALE_PORT")
                .or_else(|_| std::env::var("PORT"))
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(8000);

            let (tx, rx) = watch::channel(false);
            let maint_handle =
                kwhale_media::maintenance::spawn_background(pool.clone(), settings.clone(), rx);

            tracing::info!(
                connectors = ?registry.names(),
                music_dir = %settings.music_dir.display(),
                "starting kwhale-server api"
            );

            let state = AppState::with_httpcore(pool, settings, httpcore_arc, registry);
            let res = kwhale_api::serve(state, &host, port).await;
            let _ = tx.send(true);
            let _ = maint_handle.await;
            res?;
            Ok(())
        }
        Role::Downloader => {
            let pool = kwhale_db::connect_pool(
                &settings.database_url,
                settings.db_pool_size,
                settings.db_statement_timeout_ms,
            )
            .await?;
            kwhale_db::apply_schema(&pool).await?;
            if let Err(err) = httpcore.load_proxy_settings(&pool).await {
                tracing::warn!(error = %err, "failed to load proxy_settings from DB");
            }

            let httpcore_arc = Arc::new(httpcore.clone());
            let ctx =
                ConnectorContext::new(Some(pool.clone()), Arc::new(settings.clone()), httpcore_arc);
            let registry = build_registry(&ctx).await;

            let (tx, rx) = watch::channel(false);
            let mut worker = tokio::spawn(kwhale_media::downloader::run_worker(
                pool.clone(),
                settings,
                Arc::new(registry),
                httpcore,
                rx,
            ));
            let worker_err = tokio::select! {
                _ = wait_shutdown_signal() => {
                    let _ = tx.send(true);
                    worker.await.err().map(|e| format!("downloader worker panicked: {e}"))
                }
                res = &mut worker => {
                    Some(match res {
                        Ok(()) => "downloader worker exited unexpectedly".to_owned(),
                        Err(e) => format!("downloader worker panicked: {e}"),
                    })
                }
            };
            pool.close().await;
            if let Some(msg) = worker_err {
                bail!("{msg}");
            }
            Ok(())
        }
        Role::Repair {
            merge_isrc,
            enrich_metadata,
            dry_run,
        } => {
            let pool = kwhale_db::connect_pool(
                &settings.database_url,
                4,
                settings.db_statement_timeout_ms,
            )
            .await?;
            kwhale_db::apply_schema(&pool).await?;
            let do_merge = merge_isrc || (!merge_isrc && !enrich_metadata);
            let do_enrich = enrich_metadata || (!merge_isrc && !enrich_metadata);
            let report =
                kwhale_media::repair::run_repair(&pool, do_merge, do_enrich, dry_run).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            pool.close().await;
            Ok(())
        }
        Role::Transcode { backfill, workers } => {
            if !backfill {
                bail!("pass --backfill to transcode missing WebM Opus profiles");
            }
            let pool = kwhale_db::connect_pool(
                &settings.database_url,
                4,
                settings.db_statement_timeout_ms,
            )
            .await?;
            let done =
                kwhale_media::transcode::backfill_transcodes(&pool, &settings, workers).await?;
            tracing::info!(transcoded = done, "transcode backfill finished");
            pool.close().await;
            Ok(())
        }
        Role::Quality { limit } => {
            let pool = kwhale_db::connect_pool(
                &settings.database_url,
                4,
                settings.db_statement_timeout_ms,
            )
            .await?;
            let (ok, err) = kwhale_media::quality::scan_all(&pool, limit).await?;
            println!("{{\"scanned_ok\":{ok},\"errors\":{err}}}");
            pool.close().await;
            Ok(())
        }
        Role::Indexer => {
            let pool = kwhale_db::connect_pool(
                &settings.database_url,
                settings.db_pool_size,
                settings.db_statement_timeout_ms,
            )
            .await?;
            kwhale_db::apply_schema(&pool).await?;
            let (tx, rx) = watch::channel(false);
            let mut worker =
                tokio::spawn(kwhale_rec::indexer::run_worker(pool.clone(), settings, rx));
            let worker_err = tokio::select! {
                _ = wait_shutdown_signal() => {
                    let _ = tx.send(true);
                    worker.await.err().map(|e| format!("indexer worker panicked: {e}"))
                }
                res = &mut worker => {
                    Some(match res {
                        Ok(()) => "indexer worker exited unexpectedly".to_owned(),
                        Err(e) => format!("indexer worker panicked: {e}"),
                    })
                }
            };
            pool.close().await;
            if let Some(msg) = worker_err {
                bail!("{msg}");
            }
            Ok(())
        }
        Role::EvalRec {
            user,
            prompt,
            benchmark,
            days,
        } => {
            let pool = kwhale_db::connect_pool(
                &settings.database_url,
                4,
                settings.db_statement_timeout_ms,
            )
            .await?;
            let report = kwhale_rec::eval_rec::run_cli(
                &pool,
                &settings,
                user,
                prompt.as_deref(),
                benchmark,
                days,
            )
            .await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            pool.close().await;
            Ok(())
        }
        Role::Replacement => {
            let pool = kwhale_db::connect_pool(
                &settings.database_url,
                settings.db_pool_size,
                settings.db_statement_timeout_ms,
            )
            .await?;
            kwhale_db::apply_schema(&pool).await?;
            if let Err(err) = httpcore.load_proxy_settings(&pool).await {
                tracing::warn!(error = %err, "failed to load proxy_settings from DB");
            }

            let httpcore_arc = Arc::new(httpcore);
            let ctx =
                ConnectorContext::new(Some(pool.clone()), Arc::new(settings.clone()), httpcore_arc);
            let registry = build_registry(&ctx).await;

            let (tx, rx) = watch::channel(false);
            let mut worker = tokio::spawn(kwhale_replacement::worker::run_worker(
                pool.clone(),
                settings,
                Arc::new(registry),
                rx,
            ));
            let worker_err = tokio::select! {
                _ = wait_shutdown_signal() => {
                    let _ = tx.send(true);
                    worker.await.err().map(|e| format!("replacement worker panicked: {e}"))
                }
                res = &mut worker => {
                    Some(match res {
                        Ok(()) => "replacement worker exited unexpectedly".to_owned(),
                        Err(e) => format!("replacement worker panicked: {e}"),
                    })
                }
            };
            pool.close().await;
            if let Some(msg) = worker_err {
                bail!("{msg}");
            }
            Ok(())
        }
        Role::Migrate => {
            let pool = kwhale_db::connect_pool(
                &settings.database_url,
                4,
                settings.db_statement_timeout_ms,
            )
            .await?;
            kwhale_db::apply_schema(&pool).await?;
            if !settings.seed_password.is_empty() {
                kwhale_api::routes::auth::ensure_seed_user(&pool, &settings).await?;
            }
            if let Err(err) = kwhale_rec::scoring::seed_profiles(&pool).await {
                tracing::warn!(error = %err, "failed to seed default scoring_profiles");
            }
            println!("{{\"status\":\"ok\",\"action\":\"migrate\"}}");
            pool.close().await;
            Ok(())
        }
        Role::ShadowTee {
            listen,
            primary,
            shadow,
            stats_listen,
            log_path,
            max_inflight,
            shadow_timeout_ms,
        } => {
            let (tx, rx) = watch::channel(false);
            let cfg = shadow_tee::ShadowTeeConfig {
                listen,
                primary_url: primary,
                shadow_url: shadow,
                stats_listen,
                log_path,
                max_inflight,
                shadow_timeout_ms,
            };
            let task = tokio::spawn(shadow_tee::run(cfg, rx));
            wait_shutdown_signal().await;
            let _ = tx.send(true);
            task.await??;
            Ok(())
        }
        Role::GigaamEncode { .. } => {
            // Handled single-threaded in `main()` before creating the Tokio runtime.
            Ok(())
        }
    }
}
