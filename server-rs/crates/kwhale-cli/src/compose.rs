//! Container compose detection and lifecycle commands (`up/down/restart/status/logs/health/migrate/update/uninstall`).

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::config::{DEFAULT_CONFIG_FILE, KwhaleConfig};

/// Resolved compose command invocation (supports `KWHALE_COMPOSE_BIN` for isolated tests).
#[derive(Debug, Clone)]
pub struct ComposeCmd {
    pub program: String,
    pub prefix_args: Vec<String>,
    pub project_dir: PathBuf,
    pub compose_file: Option<PathBuf>,
}

impl ComposeCmd {
    /// Detect docker compose / podman-compose / docker-compose / podman compose.
    pub fn detect(project_dir: &Path, cfg: Option<&KwhaleConfig>) -> Result<Self> {
        let compose_file = cfg
            .map(|c| project_dir.join(&c.project.compose_file))
            .filter(|p| p.is_file())
            .or_else(|| {
                let generated = project_dir.join("docker-compose.generated.yml");
                if generated.is_file() {
                    Some(generated)
                } else {
                    let rust = project_dir.join("server-rs/docker-compose.rust.yml");
                    if rust.is_file() {
                        Some(rust)
                    } else {
                        let base = project_dir.join("docker-compose.yml");
                        base.is_file().then_some(base)
                    }
                }
            });

        if let Ok(override_bin) = std::env::var("KWHALE_COMPOSE_BIN")
            && !override_bin.trim().is_empty()
        {
            return Ok(Self {
                program: override_bin.trim().to_owned(),
                prefix_args: Vec::new(),
                project_dir: project_dir.to_path_buf(),
                compose_file,
            });
        }

        let preferred = cfg
            .map(|c| c.runtime.container_engine.as_str())
            .unwrap_or("auto");

        let candidates: Vec<(&str, Vec<&str>)> = match preferred {
            "podman" => vec![
                ("podman-compose", vec![]),
                ("podman", vec!["compose"]),
                ("docker", vec!["compose"]),
                ("docker-compose", vec![]),
            ],
            _ => vec![
                ("docker", vec!["compose"]),
                ("podman-compose", vec![]),
                ("docker-compose", vec![]),
                ("podman", vec!["compose"]),
            ],
        };

        for (prog, prefix) in candidates {
            let ok = Command::new(prog)
                .args(&prefix)
                .arg("version")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return Ok(Self {
                    program: prog.to_owned(),
                    prefix_args: prefix.into_iter().map(str::to_owned).collect(),
                    project_dir: project_dir.to_path_buf(),
                    compose_file,
                });
            }
        }
        bail!(
            "no container compose runtime found (install Docker Compose v2 or Podman + podman-compose)"
        )
    }

    pub fn command(&self) -> Command {
        let mut cmd = Command::new(&self.program);
        cmd.current_dir(&self.project_dir);
        cmd.args(&self.prefix_args);
        if let Some(file) = &self.compose_file {
            cmd.arg("-f").arg(file);
        }
        cmd
    }

    pub fn run_checked(&self, args: &[&str]) -> Result<()> {
        let status = self
            .command()
            .args(args)
            .status()
            .with_context(|| format!("failed to invoke {} {:?}", self.program, args))?;
        if !status.success() {
            bail!("compose command failed ({}): {:?}", status, args);
        }
        Ok(())
    }

    pub fn capture(&self, args: &[&str]) -> Result<Output> {
        self.command()
            .args(args)
            .output()
            .with_context(|| format!("failed to invoke {} {:?}", self.program, args))
    }

    pub fn exec_postgres_with_stdin(&self, script: &str, input: &[u8]) -> Result<Output> {
        let mut child = self
            .command()
            .args(["exec", "-T", "postgres", "sh", "-c", script])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("failed to spawn postgres exec")?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(input)?;
        }
        child
            .wait_with_output()
            .context("failed to wait for postgres exec")
    }
}

pub fn load_optional_cfg(project_dir: &Path) -> Option<KwhaleConfig> {
    KwhaleConfig::load(&project_dir.join(DEFAULT_CONFIG_FILE)).ok()
}

pub fn api_base_url(cfg: Option<&KwhaleConfig>) -> String {
    cfg.map(KwhaleConfig::local_api_base_url)
        .unwrap_or_else(|| "http://127.0.0.1:19002".to_owned())
}

pub async fn check_health_http(base_url: &str) -> Result<String> {
    let url = format!("{}/v1/health", base_url.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()?;
    let resp = client.get(&url).send().await?;
    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("HTTP {status} from {url}: {body}");
    }
    Ok(body.trim().to_owned())
}

pub async fn wait_healthy(base_url: &str, timeout_secs: u64) -> Result<()> {
    let start = Instant::now();
    let deadline = Duration::from_secs(timeout_secs);
    loop {
        if check_health_http(base_url).await.is_ok() {
            println!("API healthy at {base_url}/v1/health");
            return Ok(());
        }
        if start.elapsed() >= deadline {
            bail!("API did not become healthy within {timeout_secs}s at {base_url}/v1/health");
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

pub async fn cmd_up(
    project_dir: &Path,
    no_build: bool,
    no_wait: bool,
    extra_profiles: &[String],
) -> Result<()> {
    let cfg = load_optional_cfg(project_dir);
    let compose = ComposeCmd::detect(project_dir, cfg.as_ref())?;
    if !project_dir.join(".env").is_file() {
        bail!(
            "missing .env in {} — run `kwhale init && kwhale apply` first",
            project_dir.display()
        );
    }
    let mut cmd = compose.command();
    let mut profiles: Vec<String> = extra_profiles.to_vec();
    if cfg.as_ref().is_some_and(|c| c.replacement.enabled)
        && !profiles.iter().any(|p| p == "replacement")
    {
        profiles.push("replacement".to_owned());
    }
    for p in &profiles {
        cmd.arg("--profile").arg(p);
    }
    cmd.args(["up", "-d"]);
    if !no_build {
        cmd.arg("--build");
    }
    let status = cmd.status().context("failed to run compose up")?;
    if !status.success() {
        bail!("compose up failed ({status})");
    }
    if !no_wait {
        wait_healthy(&api_base_url(cfg.as_ref()), 60).await?;
    }
    Ok(())
}

/// Stop stack without EVER passing `-v` / `--volumes`.
pub fn cmd_down(project_dir: &Path) -> Result<()> {
    let cfg = load_optional_cfg(project_dir);
    let compose = ComposeCmd::detect(project_dir, cfg.as_ref())?;
    compose.run_checked(&["down"])?;
    println!("Stopped KWhale stack (pgdata volume preserved).");
    Ok(())
}

pub async fn cmd_restart(project_dir: &Path, no_wait: bool) -> Result<()> {
    let cfg = load_optional_cfg(project_dir);
    let compose = ComposeCmd::detect(project_dir, cfg.as_ref())?;
    compose.run_checked(&["restart"])?;
    if !no_wait {
        wait_healthy(&api_base_url(cfg.as_ref()), 60).await?;
    }
    Ok(())
}

pub async fn cmd_status(project_dir: &Path) -> Result<()> {
    let cfg = load_optional_cfg(project_dir);
    let compose = ComposeCmd::detect(project_dir, cfg.as_ref())?;
    let _ = compose.run_checked(&["ps"]);
    let base = api_base_url(cfg.as_ref());
    match check_health_http(&base).await {
        Ok(body) => println!("Health ({base}): {body}"),
        Err(_) => println!("Health ({base}): {{\"status\":\"down\"}}"),
    }
    Ok(())
}

pub fn cmd_logs(project_dir: &Path, service: &str, tail: u32, follow: bool) -> Result<()> {
    let cfg = load_optional_cfg(project_dir);
    let compose = ComposeCmd::detect(project_dir, cfg.as_ref())?;
    let tail_str = tail.to_string();
    let mut args = vec!["logs", "--tail", tail_str.as_str()];
    if follow {
        args.push("-f");
    }
    args.push(service);
    compose.run_checked(&args)
}

pub async fn cmd_health(project_dir: &Path) -> Result<()> {
    let cfg = load_optional_cfg(project_dir);
    let base = api_base_url(cfg.as_ref());
    let body = check_health_http(&base).await?;
    println!("{body}");
    Ok(())
}

pub fn cmd_migrate(project_dir: &Path) -> Result<()> {
    let cfg = load_optional_cfg(project_dir);
    let compose = ComposeCmd::detect(project_dir, cfg.as_ref())?;
    let is_python = cfg.as_ref().is_some_and(|c| c.project.stack == "python");
    if is_python {
        compose.run_checked(&[
            "exec",
            "-T",
            "api",
            "python",
            "-c",
            "import asyncio; from app.db import init_db; asyncio.run(init_db())",
        ])
    } else {
        let exec_res = compose.run_checked(&["exec", "-T", "api", "kwhale-server", "migrate"]);
        if exec_res.is_ok() {
            return Ok(());
        }
        compose.run_checked(&["run", "--rm", "api", "kwhale-server", "migrate"])
    }
}

pub async fn cmd_update(project_dir: &Path, no_backup: bool, no_build: bool) -> Result<()> {
    if !no_backup {
        crate::dr::cmd_backup(project_dir, None)?;
    }
    cmd_up(project_dir, no_build, false, &[]).await
}

fn confirm(prompt: &str, yes: bool) -> Result<bool> {
    if yes {
        return Ok(true);
    }
    print!("{prompt} [y/N]: ");
    io::stdout().flush()?;
    let mut buf = String::new();
    io::stdin().read_line(&mut buf)?;
    Ok(matches!(
        buf.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}

/// Remove stack services; preserves `data/`, `backups/`, and volumes unless `--purge-data`.
pub fn cmd_uninstall(
    project_dir: &Path,
    purge_data: bool,
    yes: bool,
    systemd_dir: Option<&Path>,
) -> Result<()> {
    let cfg = load_optional_cfg(project_dir);
    if purge_data
        && !confirm(
            "PERMANENTLY delete KWhale volumes, data/, and backups/?",
            yes,
        )?
    {
        println!("Aborted.");
        return Ok(());
    }

    if let Some(sys_dir) = systemd_dir {
        for name in [
            "kwhale-backup",
            "kwhale-health",
            "kwhale-update",
            "kwhale-sync-slskd-share",
        ] {
            let _ = fs::remove_file(sys_dir.join(format!("{name}.timer")));
            let _ = fs::remove_file(sys_dir.join(format!("{name}.service")));
        }
    }

    let compose = ComposeCmd::detect(project_dir, cfg.as_ref())?;
    if purge_data {
        let proj_root = fs::canonicalize(project_dir).unwrap_or_else(|_| project_dir.to_path_buf());
        let data_dir = project_dir.join(
            cfg.as_ref()
                .map(|c| c.project.data_dir.as_str())
                .unwrap_or("./data"),
        );
        let backups_dir = project_dir.join(
            cfg.as_ref()
                .map(|c| c.project.backups_dir.as_str())
                .unwrap_or("./backups"),
        );
        for target in [&data_dir, &backups_dir] {
            if target.exists() {
                let canon = fs::canonicalize(target)?;
                if !canon.starts_with(&proj_root) || canon == proj_root {
                    bail!(
                        "refusing to delete '{}' outside project root '{}'",
                        canon.display(),
                        proj_root.display()
                    );
                }
            }
        }
        compose.run_checked(&["down", "-v"])?;
        if data_dir.exists() {
            fs::remove_dir_all(&data_dir)?;
        }
        if backups_dir.exists() {
            fs::remove_dir_all(&backups_dir)?;
        }
        println!("Uninstalled KWhale and purged data/backups/volumes.");
    } else {
        compose.run_checked(&["down"])?;
        println!("Uninstalled KWhale services (data/, backups/, and pgdata volume preserved).");
    }
    Ok(())
}
