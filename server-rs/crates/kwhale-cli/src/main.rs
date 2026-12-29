use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use kwhale_cli::adopt::{AdoptOptions, cmd_adopt};
use kwhale_cli::compose::{
    cmd_down, cmd_health, cmd_logs, cmd_migrate, cmd_restart, cmd_status, cmd_uninstall, cmd_up,
};
use kwhale_cli::doctor::cmd_doctor;
use kwhale_cli::dr::{RestoreOptions, cmd_backup, cmd_restore};
use kwhale_cli::extras::{cmd_agent, cmd_apk, cmd_desktop, cmd_env};
use kwhale_cli::init::{InitOptions, cmd_init};
use kwhale_cli::models::{
    FetchOptions, cmd_models_fetch, cmd_models_list, cmd_models_path, cmd_models_prune,
    cmd_models_verify,
};
use kwhale_cli::render::{ApplyOptions, cmd_apply, cmd_render};
use kwhale_cli::slskd_share::cmd_sync_slskd_share;
use kwhale_cli::updater::{UpdateOptions, cmd_update_versioned};

#[derive(Debug, Parser)]
#[command(
    name = "kwhale",
    version,
    about = "KWhale v3 L2 deployment and operations CLI"
)]
struct Cli {
    /// Project directory containing `kwhale.toml` / `.env` (defaults to current directory).
    #[arg(long, global = true, default_value = ".")]
    dir: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Create `kwhale.toml` (0600) and external integration snippets.
    Init {
        #[arg(long)]
        non_interactive: bool,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        access_mode: Option<String>,
        #[arg(long)]
        public_url: Option<String>,
        #[arg(long)]
        admin_username: Option<String>,
        #[arg(long)]
        admin_email: Option<String>,
        #[arg(long)]
        admin_password: Option<String>,
        #[arg(long)]
        replacement: Option<bool>,
        #[arg(long)]
        embeddings_url: Option<String>,
        #[arg(long)]
        proxy_default: Option<String>,
        #[arg(long)]
        deepseek_api_key: Option<String>,
        #[arg(long)]
        stack: Option<String>,
    },
    /// Non-destructively import an existing `.env` / `data/` installation into `kwhale.toml`.
    Adopt {
        #[arg(long)]
        env: Option<PathBuf>,
        #[arg(long)]
        slskd_config: Option<PathBuf>,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        dry_run: bool,
    },
    /// Idempotently apply `kwhale.toml` (dirs, `.env` 0600, compose, `slskd.yml`, systemd timers).
    Apply {
        #[arg(long)]
        dry_run: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        skip_runtime_install: bool,
        #[arg(long)]
        install_systemd: bool,
        #[arg(long)]
        systemd_dir: Option<PathBuf>,
    },
    /// Render configuration artifacts without installing packages or touching services.
    Render {
        #[arg(long)]
        dry_run: bool,
    },
    /// Validate host environment, config, Postgres/pgvector, models, and external HTTP endpoints.
    Doctor {
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        json: bool,
    },
    /// Start the KWhale stack.
    Up {
        #[arg(long)]
        no_build: bool,
        #[arg(long)]
        no_wait: bool,
        #[arg(long = "profile")]
        profiles: Vec<String>,
    },
    /// Stop the KWhale stack (preserves `pgdata` volume).
    Down,
    /// Restart the KWhale stack.
    Restart {
        #[arg(long)]
        no_wait: bool,
    },
    /// Show container and health status.
    Status,
    /// Stream or print logs for a service (default: `api`).
    Logs {
        #[arg(default_value = "api")]
        service: String,
        #[arg(long, default_value_t = 200)]
        tail: u32,
        #[arg(short = 'f', long)]
        follow: bool,
    },
    /// Check `/v1/health`.
    Health,
    /// Apply database schema migrations.
    Migrate,
    /// Create and verify a PostgreSQL custom-format backup (>= 1 MiB + TOC check).
    Backup { path: Option<String> },
    /// Restore a dump safely via staging database `kwhale_restore` and atomic swap.
    Restore {
        dump: String,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        skip_safety_backup: bool,
        #[arg(long)]
        skip_health_wait: bool,
    },
    /// Check or apply SemVer updates for KWhale server (GHCR / git tags) and Android APK.
    Update {
        /// Only check for newer releases without downloading or applying.
        #[arg(long)]
        check: bool,
        /// Target component to update (`all`, `server`, or `apk`).
        #[arg(long, default_value = "all")]
        only: String,
        /// Override release channel (`stable` or `beta`).
        #[arg(long)]
        channel: Option<String>,
        /// Override server update mode (`image` or `source`).
        #[arg(long)]
        mode: Option<String>,
        /// Pin/rollback server to an explicit release tag (e.g. `v3.0.0-beta.1`).
        #[arg(long)]
        version: Option<String>,
        #[arg(long)]
        no_backup: bool,
        #[arg(long)]
        no_build: bool,
        #[arg(short = 'y', long)]
        yes: bool,
    },
    /// Remove KWhale services (preserves data unless `--purge-data` is explicitly passed).
    Uninstall {
        #[arg(long)]
        purge_data: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        systemd_dir: Option<PathBuf>,
    },
    /// Manage GigaAM / replacement model artifacts and hardware profiles.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// Sync hardlinked FLAC showcase for slskd.
    SyncSlskdShare {
        #[arg(long)]
        music_dir: Option<PathBuf>,
        #[arg(long)]
        share_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 200)]
        limit: usize,
        #[arg(long)]
        no_db: bool,
        #[arg(long)]
        dry_run: bool,
    },
    /// Print Android APK release info.
    Apk,
    /// Print Desktop Flatpak release info.
    #[command(alias = "flatpak")]
    Desktop,
    /// Print agent layer info.
    Agent,
    /// Create `.env` from `.env.example` (mode 0600, if absent).
    Env,
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    List,
    Fetch {
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        from_dir: Option<PathBuf>,
        #[arg(long)]
        offline: bool,
    },
    Verify,
    Path,
    Prune,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let dir = cli.dir.as_path();

    match cli.command {
        Command::Init {
            non_interactive,
            force,
            access_mode,
            public_url,
            admin_username,
            admin_email,
            admin_password,
            replacement,
            embeddings_url,
            proxy_default,
            deepseek_api_key,
            stack,
        } => cmd_init(
            dir,
            &InitOptions {
                non_interactive,
                force,
                access_mode,
                public_url,
                admin_email,
                admin_username,
                admin_password,
                replacement,
                embeddings_url,
                proxy_default,
                deepseek_api_key,
                stack,
            },
        ),
        Command::Adopt {
            env,
            slskd_config,
            force,
            dry_run,
        } => cmd_adopt(
            dir,
            &AdoptOptions {
                env_path: env,
                slskd_config_path: slskd_config,
                force,
                dry_run,
            },
        ),
        Command::Apply {
            dry_run,
            yes,
            skip_runtime_install,
            install_systemd,
            systemd_dir,
        } => cmd_apply(
            dir,
            &ApplyOptions {
                dry_run,
                yes,
                skip_runtime_install,
                install_systemd,
                systemd_dir,
            },
        ),
        Command::Render { dry_run } => cmd_render(dir, dry_run),
        Command::Doctor { offline, json } => cmd_doctor(dir, offline, json).await,
        Command::Up {
            no_build,
            no_wait,
            profiles,
        } => cmd_up(dir, no_build, no_wait, &profiles).await,
        Command::Down => cmd_down(dir),
        Command::Restart { no_wait } => cmd_restart(dir, no_wait).await,
        Command::Status => cmd_status(dir).await,
        Command::Logs {
            service,
            tail,
            follow,
        } => cmd_logs(dir, &service, tail, follow),
        Command::Health => cmd_health(dir).await,
        Command::Migrate => cmd_migrate(dir),
        Command::Backup { path } => cmd_backup(dir, path.as_deref()).map(|_| ()),
        Command::Restore {
            dump,
            yes,
            skip_safety_backup,
            skip_health_wait,
        } => {
            cmd_restore(
                dir,
                &dump,
                &RestoreOptions {
                    yes,
                    skip_safety_backup,
                    skip_health_wait,
                },
            )
            .await
        }
        Command::Update {
            check,
            only,
            channel,
            mode,
            version,
            no_backup,
            no_build,
            yes,
        } => {
            cmd_update_versioned(
                dir,
                &UpdateOptions {
                    check_only: check,
                    only,
                    channel_override: channel,
                    mode_override: mode,
                    version_pin: version,
                    no_backup,
                    no_build,
                    yes,
                },
            )
            .await
        }
        Command::Uninstall {
            purge_data,
            yes,
            systemd_dir,
        } => cmd_uninstall(dir, purge_data, yes, systemd_dir.as_deref()),
        Command::Models { action } => match action {
            ModelsAction::List => cmd_models_list(dir),
            ModelsAction::Fetch {
                model,
                from_dir,
                offline,
            } => {
                cmd_models_fetch(
                    dir,
                    &FetchOptions {
                        model_id: model,
                        from_dir,
                        offline,
                    },
                )
                .await
            }
            ModelsAction::Verify => cmd_models_verify(dir),
            ModelsAction::Path => cmd_models_path(dir),
            ModelsAction::Prune => cmd_models_prune(dir),
        },
        Command::SyncSlskdShare {
            music_dir,
            share_dir,
            limit,
            no_db,
            dry_run,
        } => cmd_sync_slskd_share(
            dir,
            music_dir.as_deref(),
            share_dir.as_deref(),
            limit,
            no_db,
            dry_run,
        ),
        Command::Apk => cmd_apk(dir),
        Command::Desktop => cmd_desktop(dir),
        Command::Agent => {
            cmd_agent();
            Ok(())
        }
        Command::Env => cmd_env(dir),
    }
}
