//! Hard Disaster Recovery invariants for PostgreSQL `backup` and `restore` (ADR-005).
//!
//! - `backup`: writes to `.tmp`, verifies size >= 1 MiB, verifies `pg_restore -l` TOC contains
//!   `TABLE DATA` for `tracks`, `users`, `playlists`, `favorites`, then atomically renames.
//! - `restore`: NEVER runs `pg_restore --clean` over the live DB; restores into staging DB
//!   `kwhale_restore` with `search_path` rewrite (`''` -> `'public, pg_catalog'`) and
//!   `ON_ERROR_STOP=1`, takes a safety backup, swaps via `ALTER DATABASE ... RENAME`, restarts
//!   the stack, and reconnects the reverse-proxy container if configured.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use chrono::Local;

use crate::compose::{ComposeCmd, api_base_url, load_optional_cfg, wait_healthy};

pub const MIN_BACKUP_BYTES: u64 = 1_048_576;
pub const REQUIRED_TOC_TABLES: [&str; 4] = ["tracks", "users", "playlists", "favorites"];

/// RAII cleanup guard deleting a temp backup file unless explicitly disarmed after rename.
struct TempGuard {
    path: Option<PathBuf>,
}

impl TempGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        if let Some(p) = &self.path {
            let _ = fs::remove_file(p);
        }
    }
}

/// Verify `pg_restore -l` output contains `TABLE DATA` entries for all critical tables.
pub fn verify_dump_toc(toc: &str) -> Result<()> {
    for tbl in REQUIRED_TOC_TABLES {
        let found = toc.lines().any(|line| {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            tokens
                .windows(4)
                .any(|w| w[0] == "TABLE" && w[1] == "DATA" && w[2] == "public" && w[3] == tbl)
        });
        if !found {
            bail!("backup TOC verification failed: missing TABLE DATA public.{tbl}");
        }
    }
    Ok(())
}

/// Rewrite `pg_dump`'s empty `search_path` so `public.*` extensions/functions resolve on restore.
pub fn rewrite_search_path(line: &str) -> String {
    line.replace(
        "SELECT pg_catalog.set_config('search_path', '', false);",
        "SELECT pg_catalog.set_config('search_path', 'public, pg_catalog', false);",
    )
}

fn resolve_backup_target(
    project_dir: &Path,
    cfg: Option<&crate::config::KwhaleConfig>,
    target: Option<&str>,
) -> Result<PathBuf> {
    let ts = Local::now().format("%Y%m%d-%H%M%S");
    let out = match target {
        None => {
            let rel = cfg
                .map(|c| c.project.backups_dir.as_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("backups");
            let dir = project_dir.join(rel);
            fs::create_dir_all(&dir)?;
            dir.join(format!("kwhale-{ts}.dump"))
        }
        Some(raw) => {
            let p = PathBuf::from(raw);
            if p.is_dir() {
                p.join(format!("kwhale-{ts}.dump"))
            } else {
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                p
            }
        }
    };
    Ok(out)
}

/// Run verified `pg_dump -Fc` backup with size and TOC checks before atomic rename.
pub fn cmd_backup(project_dir: &Path, target: Option<&str>) -> Result<PathBuf> {
    let cfg = load_optional_cfg(project_dir);
    let compose = ComposeCmd::detect(project_dir, cfg.as_ref())?;
    let out = resolve_backup_target(project_dir, cfg.as_ref(), target)?;
    let tmp = out.with_file_name(format!(
        "{}.tmp.{}",
        out.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id()
    ));
    let mut guard = TempGuard::new(tmp.clone());

    let ready = compose.exec_postgres_with_stdin(
        "pg_isready -U \"${POSTGRES_USER:-kwhale}\" -d \"${POSTGRES_DB:-kwhale}\"",
        &[],
    )?;
    if !ready.status.success() {
        bail!("postgres container is not ready");
    }

    let mut oo = fs::OpenOptions::new();
    oo.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        oo.mode(0o600);
    }
    let mut tmp_file = oo
        .open(&tmp)
        .with_context(|| format!("failed to create temp backup {}", tmp.display()))?;
    let mut child = compose
        .command()
        .args([
            "exec",
            "-T",
            "postgres",
            "sh",
            "-c",
            "pg_dump -U \"${POSTGRES_USER:-kwhale}\" -d \"${POSTGRES_DB:-kwhale}\" -Fc",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn pg_dump")?;
    if let Some(mut stdout) = child.stdout.take() {
        io::copy(&mut stdout, &mut tmp_file)?;
    }
    tmp_file.sync_all()?;
    drop(tmp_file);
    let output = child.wait_with_output()?;
    if !output.status.success() {
        bail!(
            "pg_dump failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let size = fs::metadata(&tmp)?.len();
    if size < MIN_BACKUP_BYTES {
        bail!("backup dump too small ({size} bytes < {MIN_BACKUP_BYTES} bytes); aborting");
    }

    let toc = read_dump_toc(&compose, &tmp)?;
    verify_dump_toc(&toc)?;

    fs::rename(&tmp, &out)
        .with_context(|| format!("failed to rename {} -> {}", tmp.display(), out.display()))?;
    guard.disarm();
    println!("Verified backup created: {} ({size} bytes)", out.display());
    Ok(out)
}

fn read_dump_toc(compose: &ComposeCmd, dump_path: &Path) -> Result<String> {
    let mut child = compose
        .command()
        .args(["exec", "-T", "postgres", "pg_restore", "-l"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn pg_restore -l")?;
    if let Some(mut stdin) = child.stdin.take() {
        let mut reader = open_dump_reader(dump_path)?;
        io::copy(&mut reader, &mut stdin)?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        bail!(
            "pg_restore -l failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

enum DumpReader {
    Plain(File),
    Gzip(std::process::Child),
}

impl Read for DumpReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            DumpReader::Plain(f) => f.read(buf),
            DumpReader::Gzip(child) => child
                .stdout
                .as_mut()
                .ok_or_else(|| io::Error::other("missing gzip stdout"))?
                .read(buf),
        }
    }
}

fn open_dump_reader(dump_path: &Path) -> Result<DumpReader> {
    if dump_path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
    {
        let child = Command::new("gzip")
            .arg("-dc")
            .arg(dump_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("failed to spawn gzip -dc for {}", dump_path.display()))?;
        Ok(DumpReader::Gzip(child))
    } else {
        Ok(DumpReader::Plain(File::open(dump_path).with_context(
            || format!("failed to open dump {}", dump_path.display()),
        )?))
    }
}

#[derive(Debug, Clone, Default)]
pub struct RestoreOptions {
    pub yes: bool,
    pub skip_safety_backup: bool,
    pub skip_health_wait: bool,
}

fn confirm_restore(dump: &Path, yes: bool) -> Result<bool> {
    if yes {
        return Ok(true);
    }
    println!("Safe restore via staging DB 'kwhale_restore' (atomic swap)");
    println!("  Dump: {}", dump.display());
    print!("Continue? [y/N]: ");
    io::stdout().flush()?;
    let mut ans = String::new();
    io::stdin().read_line(&mut ans)?;
    Ok(matches!(
        ans.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}

/// Safe restore via staging database `kwhale_restore`, `search_path` fix, and atomic rename.
pub async fn cmd_restore(project_dir: &Path, dump_arg: &str, opts: &RestoreOptions) -> Result<()> {
    let dump_path = PathBuf::from(dump_arg);
    if !dump_path.is_file() {
        bail!("dump file not found: {}", dump_path.display());
    }
    let cfg = load_optional_cfg(project_dir);
    let compose = ComposeCmd::detect(project_dir, cfg.as_ref())?;

    let ready = compose.exec_postgres_with_stdin(
        "pg_isready -U \"${POSTGRES_USER:-kwhale}\" -d postgres",
        &[],
    )?;
    if !ready.status.success() {
        bail!("postgres container is not running");
    }

    let toc = read_dump_toc(&compose, &dump_path)?;
    verify_dump_toc(&toc)?;

    if !confirm_restore(&dump_path, opts.yes)? {
        println!("Cancelled.");
        return Ok(());
    }

    if !opts.skip_safety_backup {
        let has_tracks = compose.exec_postgres_with_stdin(
            "psql -U \"${POSTGRES_USER:-kwhale}\" -d \"${POSTGRES_DB:-kwhale}\" -tAc \"SELECT to_regclass('public.tracks') IS NOT NULL\"",
            &[],
        )?;
        if String::from_utf8_lossy(&has_tracks.stdout).trim() == "t" {
            let ts = Local::now().format("%Y%m%d-%H%M%S");
            let bdir = cfg
                .as_ref()
                .map(|c| c.project.backups_dir.as_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("backups");
            let safety = project_dir
                .join(bdir)
                .join(format!("pre-restore-{ts}.dump"));
            cmd_backup(project_dir, Some(&safety.to_string_lossy())).context(
                "safety backup failed; aborting restore (pass --skip-safety-backup to override)",
            )?;
        }
    }

    // Stop only services that actually exist/run in the active compose stack.
    let ps_out = compose.command().args(["ps", "--services"]).output();
    if let Ok(out) = ps_out
        && out.status.success()
    {
        let to_stop: Vec<String> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|s| matches!(*s, "api" | "indexer" | "downloader" | "dsp" | "replacement"))
            .map(str::to_owned)
            .collect();
        if !to_stop.is_empty() {
            let mut args = vec!["stop"];
            args.extend(to_stop.iter().map(String::as_str));
            compose.run_checked(&args)?;
        }
    }

    let prep = compose.exec_postgres_with_stdin(
        "set -eu; USR=\"${POSTGRES_USER:-kwhale}\"; psql -U \"$USR\" -d postgres -v ON_ERROR_STOP=1 -c \"DROP DATABASE IF EXISTS kwhale_restore;\" -c \"CREATE DATABASE kwhale_restore OWNER \\\"$USR\\\";\"",
        &[],
    )?;
    if !prep.status.success() {
        bail!(
            "failed to prepare kwhale_restore: {}",
            String::from_utf8_lossy(&prep.stderr)
        );
    }

    // Stream dump -> pg_restore -f - -> rewrite_search_path -> psql ON_ERROR_STOP=1
    let mut pg_restore = compose
        .command()
        .args(["exec", "-T", "postgres", "pg_restore", "-f", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn pg_restore -f -")?;
    let mut psql = compose
        .command()
        .args([
            "exec",
            "-T",
            "postgres",
            "sh",
            "-c",
            "psql -v ON_ERROR_STOP=1 -q -U \"${POSTGRES_USER:-kwhale}\" -d kwhale_restore",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn psql for kwhale_restore")?;

    let mut dump_stdin = pg_restore
        .stdin
        .take()
        .context("missing pg_restore stdin")?;
    let mut dump_reader = open_dump_reader(&dump_path)?;
    let writer_thread = std::thread::spawn(move || -> io::Result<()> {
        io::copy(&mut dump_reader, &mut dump_stdin)?;
        drop(dump_stdin);
        if let DumpReader::Gzip(mut gz) = dump_reader {
            let st = gz.wait()?;
            if !st.success() {
                return Err(io::Error::other(format!("gzip exited with {st}")));
            }
        }
        Ok(())
    });

    let mut pr_stderr_pipe = pg_restore.stderr.take();
    let pr_err_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = pr_stderr_pipe.take() {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });
    let mut pq_stderr_pipe = psql.stderr.take();
    let pq_err_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = pq_stderr_pipe.take() {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });

    let restore_stdout = pg_restore
        .stdout
        .take()
        .context("missing pg_restore stdout")?;
    let mut psql_stdin = psql.stdin.take().context("missing psql stdin")?;
    let mut buf_reader = BufReader::new(restore_stdout);
    let mut line = String::new();
    while buf_reader.read_line(&mut line)? > 0 {
        let fixed = rewrite_search_path(&line);
        psql_stdin.write_all(fixed.as_bytes())?;
        line.clear();
    }
    drop(psql_stdin);

    writer_thread
        .join()
        .map_err(|_| anyhow::anyhow!("dump writer thread panicked"))??;

    let pr_status = pg_restore.wait()?;
    let pq_status = psql.wait()?;
    let pr_stderr = pr_err_thread.join().unwrap_or_default();
    let pq_stderr = pq_err_thread.join().unwrap_or_default();
    if !pr_status.success() {
        bail!(
            "pg_restore -f - failed: {}",
            String::from_utf8_lossy(&pr_stderr)
        );
    }
    if !pq_status.success() {
        bail!(
            "psql restore into kwhale_restore failed: {}",
            String::from_utf8_lossy(&pq_stderr)
        );
    }

    let counts = compose.exec_postgres_with_stdin(
        "psql -U \"${POSTGRES_USER:-kwhale}\" -d kwhale_restore -v ON_ERROR_STOP=1 -c \"SELECT (SELECT count(*) FROM users) users, (SELECT count(*) FROM tracks) tracks, (SELECT count(*) FROM playlists) playlists, (SELECT count(*) FROM favorites) favorites, (SELECT count(*) FROM source_accounts) accounts;\"",
        &[],
    )?;
    if !counts.status.success() {
        bail!(
            "restored DB sanity count check failed: {}",
            String::from_utf8_lossy(&counts.stderr)
        );
    }
    print!("{}", String::from_utf8_lossy(&counts.stdout));

    let prev = format!("kwhale_prev_{}", Local::now().format("%Y%m%d_%H%M%S"));
    let swap_script = format!(
        "set -eu; DB=\"${{POSTGRES_DB:-kwhale}}\"; USR=\"${{POSTGRES_USER:-kwhale}}\"; \
         psql -U \"$USR\" -d postgres -v ON_ERROR_STOP=1 -c \"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname IN ('${{DB}}', 'kwhale_restore') AND pid <> pg_backend_pid();\" >/dev/null; \
         EXISTS=\"$(psql -U \"$USR\" -d postgres -tAc \"SELECT 1 FROM pg_database WHERE datname='${{DB}}'\")\"; \
         if [ \"$EXISTS\" = \"1\" ]; then psql -U \"$USR\" -d postgres -v ON_ERROR_STOP=1 -c \"ALTER DATABASE \\\"${{DB}}\\\" RENAME TO \\\"{prev}\\\";\"; fi; \
         psql -U \"$USR\" -d postgres -v ON_ERROR_STOP=1 -c \"ALTER DATABASE kwhale_restore RENAME TO \\\"${{DB}}\\\";\""
    );
    let swap = compose.exec_postgres_with_stdin(&swap_script, &[])?;
    if !swap.status.success() {
        bail!(
            "atomic DB rename swap failed: {}",
            String::from_utf8_lossy(&swap.stderr)
        );
    }

    if cfg.as_ref().is_some_and(|c| c.replacement.enabled) {
        compose.run_checked(&["--profile", "replacement", "up", "-d"])?;
    } else {
        compose.run_checked(&["up", "-d"])?;
    }

    let engine = cfg
        .as_ref()
        .map(|c| c.runtime.container_engine.as_str())
        .filter(|s| matches!(*s, "docker" | "podman"))
        .unwrap_or("docker");
    let proxy_ctr = cfg
        .as_ref()
        .map(|c| c.access.reverse_proxy_container.as_str())
        .unwrap_or("caddy");
    let net_name = format!(
        "{}_default",
        cfg.as_ref()
            .map(|c| c.project.name.as_str())
            .unwrap_or("kwhale")
    );
    if !proxy_ctr.is_empty()
        && let Ok(insp) = Command::new(engine)
            .args([
                "inspect",
                proxy_ctr,
                "--format",
                "{{json .NetworkSettings.Networks}}",
            ])
            .output()
        && insp.status.success()
        && !String::from_utf8_lossy(&insp.stdout).contains(&format!("\"{net_name}\""))
    {
        let _ = Command::new(engine)
            .args(["network", "connect", &net_name, proxy_ctr])
            .status();
    }

    if !opts.skip_health_wait {
        wait_healthy(&api_base_url(cfg.as_ref()), 60).await?;
    }
    println!("Restore completed. Previous database retained as '{prev}'.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toc_verification_accepts_complete_and_rejects_missing_table() {
        let valid = "\
1234; 0 100 TABLE DATA public tracks kwhale
1235; 0 101 TABLE DATA public users kwhale
1236; 0 102 TABLE DATA public playlists kwhale
1237; 0 103 TABLE DATA public favorites kwhale
";
        assert!(verify_dump_toc(valid).is_ok());

        let missing = "\
1234; 0 100 TABLE DATA public tracks kwhale
1235; 0 101 TABLE DATA public users kwhale
1236; 0 102 TABLE DATA public playlists kwhale
";
        assert!(verify_dump_toc(missing).is_err());
    }

    #[test]
    fn rewrites_empty_search_path() {
        let src = "SELECT pg_catalog.set_config('search_path', '', false);";
        let dst = rewrite_search_path(src);
        assert_eq!(
            dst,
            "SELECT pg_catalog.set_config('search_path', 'public, pg_catalog', false);"
        );
    }
}
