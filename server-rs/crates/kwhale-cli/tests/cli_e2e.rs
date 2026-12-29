use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use kwhale_cli::config::{CustomModelSpec, KwhaleConfig, ModelsConfig, file_mode};
use kwhale_cli::models::{FetchOptions, fetch_model, prune_models, sha256_file};
use kwhale_cli::slskd_share::sync_share;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

static COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "kwhale-cli-test-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn kwhale_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kwhale")
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex::encode(h.finalize())
}

#[test]
fn init_apply_dry_run_and_render_idempotency() {
    let tmp = TempDir::new("init-render");
    let dir = tmp.path();

    let init = Command::new(kwhale_bin())
        .args([
            "--dir",
            dir.to_str().unwrap(),
            "init",
            "--non-interactive",
            "--access-mode",
            "domain",
            "--public-url",
            "https://music.example.com",
            "--admin-email",
            "admin@example.com",
            "--replacement",
            "true",
            "--embeddings-url",
            "http://127.0.0.1:8096/v1/embeddings",
            "--proxy-default",
            "socks5h://127.0.0.1:2080",
        ])
        .output()
        .expect("run kwhale init");
    assert!(
        init.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&init.stderr)
    );

    let toml_path = dir.join("kwhale.toml");
    assert!(toml_path.is_file());
    assert_eq!(file_mode(&toml_path), Some(0o600));
    let cfg = KwhaleConfig::load(&toml_path).unwrap();
    cfg.validate().unwrap();
    assert_eq!(cfg.access.mode, "domain");
    assert_eq!(cfg.access.public_url, "https://music.example.com");
    assert!(cfg.replacement.enabled);

    // apply --dry-run must NOT create .env or docker-compose.generated.yml
    let dry = Command::new(kwhale_bin())
        .args([
            "--dir",
            dir.to_str().unwrap(),
            "apply",
            "--dry-run",
            "--skip-runtime-install",
            "--install-systemd",
        ])
        .output()
        .expect("run apply --dry-run");
    assert!(
        dry.status.success(),
        "apply --dry-run failed: {}",
        String::from_utf8_lossy(&dry.stderr)
    );
    assert!(!dir.join(".env").exists());
    assert!(!dir.join("docker-compose.generated.yml").exists());

    // First render
    let r1 = Command::new(kwhale_bin())
        .args(["--dir", dir.to_str().unwrap(), "render"])
        .output()
        .expect("run render 1");
    assert!(
        r1.status.success(),
        "render 1 failed: {}",
        String::from_utf8_lossy(&r1.stderr)
    );

    let env_path = dir.join(".env");
    let compose_path = dir.join("docker-compose.generated.yml");
    let slskd_path = dir.join("data/slskd/config/slskd.yml");
    assert_eq!(file_mode(&env_path), Some(0o600));
    assert_eq!(file_mode(&slskd_path), Some(0o600));

    let env_1 = fs::read_to_string(&env_path).unwrap();
    let compose_1 = fs::read_to_string(&compose_path).unwrap();
    let slskd_1 = fs::read_to_string(&slskd_path).unwrap();

    // External snippets & 8 systemd unit/timer files exist
    for rel in [
        "generated/external/README.md",
        "generated/external/Caddyfile.snippet",
        "generated/external/embeddings.md",
        "generated/external/proxy.md",
        "generated/systemd/kwhale-backup.service",
        "generated/systemd/kwhale-backup.timer",
        "generated/systemd/kwhale-health.service",
        "generated/systemd/kwhale-health.timer",
        "generated/systemd/kwhale-update.service",
        "generated/systemd/kwhale-update.timer",
        "generated/systemd/kwhale-sync-slskd-share.service",
        "generated/systemd/kwhale-sync-slskd-share.timer",
    ] {
        assert!(dir.join(rel).is_file(), "missing rendered file {rel}");
    }

    // Strict L2 boundary: compose must NOT deploy Caddy, embeddings, or sing-box
    assert!(!compose_1.contains("\n  caddy:\n"));
    assert!(!compose_1.contains("\n  embeddings:\n"));
    assert!(!compose_1.contains("\n  singbox:\n"));
    assert!(compose_1.contains("slskd:"));
    assert!(compose_1.contains("replacement:"));

    // Second render is byte-identical
    let r2 = Command::new(kwhale_bin())
        .args(["--dir", dir.to_str().unwrap(), "render"])
        .output()
        .expect("run render 2");
    assert!(r2.status.success());
    assert_eq!(env_1, fs::read_to_string(&env_path).unwrap());
    assert_eq!(compose_1, fs::read_to_string(&compose_path).unwrap());
    assert_eq!(slskd_1, fs::read_to_string(&slskd_path).unwrap());
}

#[test]
fn adopt_is_lossless_and_keeps_0600_mode() {
    let tmp = TempDir::new("adopt");
    let dir = tmp.path();

    let jwt = "a".repeat(64);
    let enc = "b".repeat(64);
    let env_src = format!(
        "JWT_SECRET={jwt}\n\
ACCOUNTS_ENC_KEY={enc}\n\
POSTGRES_PASSWORD=pg-secret-keep\n\
SEED_PASSWORD=admin-secret-keep\n\
PROXY_ENABLED=true\n\
SOURCE_PROXY_DEEZER=socks5h://127.0.0.1:2080\n\
SOURCE_PROXY_TIDAL=socks5h://127.0.0.1:2080\n\
COMPOSE_PROFILES=replacement\n\
CUSTOM_OPERATOR_FLAG=42\n"
    );
    fs::write(dir.join(".env"), &env_src).unwrap();
    fs::create_dir_all(dir.join("data/slskd/config")).unwrap();
    fs::write(
        dir.join("data/slskd/config/slskd.yml"),
        "web:\n  authentication:\n    username: slskops\n    password: slskpass\n",
    )
    .unwrap();

    let adopt = Command::new(kwhale_bin())
        .args(["--dir", dir.to_str().unwrap(), "adopt"])
        .output()
        .expect("run adopt");
    assert!(
        adopt.status.success(),
        "adopt failed: {}",
        String::from_utf8_lossy(&adopt.stderr)
    );
    assert_eq!(file_mode(&dir.join("kwhale.toml")), Some(0o600));

    let render = Command::new(kwhale_bin())
        .args(["--dir", dir.to_str().unwrap(), "render"])
        .output()
        .expect("run render after adopt");
    assert!(
        render.status.success(),
        "render failed: {}",
        String::from_utf8_lossy(&render.stderr)
    );
    assert_eq!(file_mode(&dir.join(".env")), Some(0o600));
    let rendered = fs::read_to_string(dir.join(".env")).unwrap();
    assert!(rendered.contains(&format!("JWT_SECRET={jwt}")));
    assert!(rendered.contains(&format!("ACCOUNTS_ENC_KEY={enc}")));
    assert!(rendered.contains("POSTGRES_PASSWORD=pg-secret-keep"));
    assert!(rendered.contains("SEED_PASSWORD=admin-secret-keep"));
    assert!(rendered.contains("SOURCE_PROXY_DEEZER=socks5h://127.0.0.1:2080"));
    assert!(rendered.contains("SOURCE_PROXY_TIDAL=socks5h://127.0.0.1:2080"));
    assert!(rendered.contains("COMPOSE_PROFILES=replacement"));
    assert!(rendered.contains("CUSTOM_OPERATOR_FLAG=42"));
    assert!(rendered.contains("SLSKD_WEB_USERNAME=slskops"));
    assert!(rendered.contains("SLSKD_WEB_PASSWORD=slskpass"));
}

#[tokio::test]
async fn models_fetch_supports_range_resume_sha256_reject_offline_and_prune() {
    let tmp = TempDir::new("models");
    let models_dir = tmp.path().join("models");
    fs::create_dir_all(&models_dir).unwrap();

    let payload: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
    let expected_hash = sha256_hex(&payload);
    let payload_clone = payload.clone();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let saw_range = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw_range_srv = std::sync::Arc::clone(&saw_range);

    let server = tokio::spawn(async move {
        for _ in 0..3 {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let data = payload_clone.clone();
            let flag = std::sync::Arc::clone(&saw_range_srv);
            tokio::spawn(async move {
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let range_start = req.lines().find_map(|line| {
                    let lower = line.to_ascii_lowercase();
                    lower
                        .strip_prefix("range: bytes=")
                        .and_then(|r| r.split('-').next())
                        .and_then(|s| s.trim().parse::<usize>().ok())
                });
                if let Some(start) = range_start {
                    flag.store(true, Ordering::Relaxed);
                    let slice = &data[start.min(data.len())..];
                    let hdr = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
                        slice.len(),
                        start,
                        data.len() - 1,
                        data.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes()).await;
                    let _ = stream.write_all(slice).await;
                } else {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        data.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes()).await;
                    let _ = stream.write_all(&data).await;
                }
            });
        }
    });

    // 1. Resumable Range download
    let spec = kwhale_cli::models::ModelSpec {
        id: "test-f16".into(),
        filename: "test-model-F16.gguf".into(),
        quant: "f16".into(),
        url: format!("http://{addr}/test-model-F16.gguf"),
        sha256: Some(expected_hash.clone()),
        approx_size_mb: 1,
    };
    let part_path = models_dir.join("test-model-F16.gguf.part");
    fs::write(&part_path, &payload[..1024]).unwrap();

    let cfg = ModelsConfig {
        custom: vec![CustomModelSpec {
            id: spec.id.clone(),
            filename: spec.filename.clone(),
            quant: spec.quant.clone(),
            url: spec.url.clone(),
            sha256: spec.sha256.clone(),
            approx_size_mb: 1,
        }],
        ..ModelsConfig::default()
    };
    let installed = fetch_model(&models_dir, &cfg, &spec, &FetchOptions::default())
        .await
        .expect("range resume fetch");
    assert!(saw_range.load(Ordering::Relaxed));
    assert_eq!(sha256_file(&installed).unwrap(), expected_hash);
    assert!(!part_path.exists());

    // 2. Corrupt SHA-256 rejection
    let bad_spec = kwhale_cli::models::ModelSpec {
        id: "bad-f16".into(),
        filename: "bad-model-F16.gguf".into(),
        quant: "f16".into(),
        url: format!("http://{addr}/bad-model-F16.gguf"),
        sha256: Some("0".repeat(64)),
        approx_size_mb: 1,
    };
    let bad_res = fetch_model(&models_dir, &cfg, &bad_spec, &FetchOptions::default()).await;
    assert!(bad_res.is_err());
    assert!(!models_dir.join("bad-model-F16.gguf").exists());
    assert!(!models_dir.join("bad-model-F16.gguf.part").exists());

    // 3. --from-dir + --offline
    let src_dir = tmp.path().join("offline-src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(src_dir.join("offline-model.gguf"), &payload).unwrap();
    let off_spec = kwhale_cli::models::ModelSpec {
        id: "off-f16".into(),
        filename: "offline-model.gguf".into(),
        quant: "f16".into(),
        url: "http://127.0.0.1:1/never-called".into(),
        sha256: Some(expected_hash.clone()),
        approx_size_mb: 1,
    };
    let off_out = fetch_model(
        &models_dir,
        &cfg,
        &off_spec,
        &FetchOptions {
            model_id: None,
            from_dir: Some(src_dir),
            offline: true,
        },
    )
    .await
    .expect("offline from-dir install");
    assert_eq!(sha256_file(&off_out).unwrap(), expected_hash);

    // 4. Prune deletes orphan .part and unused .gguf, keeps active file
    fs::write(models_dir.join("orphan.gguf.part"), b"partial").unwrap();
    let removed = prune_models(&models_dir, "test-model-F16.gguf").unwrap();
    assert_eq!(removed.len(), 2);
    assert!(models_dir.join("test-model-F16.gguf").is_file());
    assert!(!models_dir.join("offline-model.gguf").exists());
    assert!(!models_dir.join("orphan.gguf.part").exists());

    server.abort();
}

fn write_fake_compose(script_path: &Path, log_path: &Path, mode: &str) {
    let body = format!(
        r#"#!/usr/bin/env bash
set -euo pipefail
LOG="{log}"
MODE="{mode}"
printf '%s\n' "$*" >> "$LOG"
FULL="$*"

# Always allow pg_isready
if [[ "$FULL" == *"pg_isready"* ]]; then
  exit 0
fi

# pg_dump output controlled by MODE
if [[ "$FULL" == *"pg_dump"* ]]; then
  if [[ "$MODE" == "small" ]]; then
    printf 'tiny-dump'
  else
    python3 -c 'import sys; sys.stdout.buffer.write(b"X" * 1050000)'
  fi
  exit 0
fi

# pg_restore -l TOC controlled by MODE
if [[ "$FULL" == *"pg_restore -l"* ]]; then
  cat >/dev/null || true
  if [[ "$MODE" == "missing_toc" ]]; then
    printf '1; 0 1 TABLE DATA public tracks kwhale\n2; 0 2 TABLE DATA public users kwhale\n3; 0 3 TABLE DATA public playlists kwhale\n'
  else
    printf '1; 0 1 TABLE DATA public tracks kwhale\n2; 0 2 TABLE DATA public users kwhale\n3; 0 3 TABLE DATA public playlists kwhale\n4; 0 4 TABLE DATA public favorites kwhale\n'
  fi
  exit 0
fi

# pg_restore -f - emits empty search_path line to verify Rust rewriting
if [[ "$FULL" == *"pg_restore -f -"* ]]; then
  cat >/dev/null || true
  printf "SELECT pg_catalog.set_config('search_path', '', false);\n"
  exit 0
fi

# psql calls
if [[ "$FULL" == *"to_regclass"* ]]; then
  printf 't\n'
  exit 0
fi
if [[ "$FULL" == *"kwhale_restore"* && "$FULL" == *"psql -v ON_ERROR_STOP=1 -q"* ]]; then
  cat >> "${{LOG}}.sql"
  exit 0
fi
if [[ "$FULL" == *"SELECT (SELECT count(*)"* ]]; then
  printf '1|2|3|4|5\n'
  exit 0
fi
if [[ "$FULL" == *"pg_database"* ]]; then
  printf '1\n'
  exit 0
fi

exit 0
"#,
        log = log_path.display(),
        mode = mode
    );
    let mut f = fs::File::create(script_path).unwrap();
    f.write_all(body.as_bytes()).unwrap();
    fs::set_permissions(script_path, fs::Permissions::from_mode(0o755)).unwrap();
}

#[test]
fn dr_backup_restore_down_and_uninstall_invariants() {
    let tmp = TempDir::new("dr");
    let dir = tmp.path();
    fs::create_dir_all(dir.join("data")).unwrap();
    fs::write(dir.join("data/keep.txt"), "precious").unwrap();
    fs::create_dir_all(dir.join("backups")).unwrap();
    let log_path = dir.join("compose.log");

    // 1. down never passes -v
    let fake_ok = dir.join("fake_ok.sh");
    write_fake_compose(&fake_ok, &log_path, "ok");
    let down = Command::new(kwhale_bin())
        .env("KWHALE_COMPOSE_BIN", &fake_ok)
        .args(["--dir", dir.to_str().unwrap(), "down"])
        .output()
        .unwrap();
    assert!(down.status.success());
    let down_log = fs::read_to_string(&log_path).unwrap();
    assert!(down_log.contains("down"));
    assert!(!down_log.contains("-v"));
    assert!(!down_log.contains("--volumes"));

    // 2. uninstall without --purge-data preserves data/ and backups/
    let un = Command::new(kwhale_bin())
        .env("KWHALE_COMPOSE_BIN", &fake_ok)
        .args(["--dir", dir.to_str().unwrap(), "uninstall", "--yes"])
        .output()
        .unwrap();
    assert!(un.status.success());
    assert!(dir.join("data/keep.txt").is_file());
    assert!(dir.join("backups").is_dir());

    // 3. backup rejects < 1 MiB and cleans .tmp
    let fake_small = dir.join("fake_small.sh");
    write_fake_compose(&fake_small, &log_path, "small");
    let small_out = dir.join("backups/small.dump");
    let b_small = Command::new(kwhale_bin())
        .env("KWHALE_COMPOSE_BIN", &fake_small)
        .args([
            "--dir",
            dir.to_str().unwrap(),
            "backup",
            small_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!b_small.status.success());
    assert!(!small_out.exists());
    let leftovers: Vec<_> = fs::read_dir(dir.join("backups"))
        .unwrap()
        .flatten()
        .collect();
    assert!(leftovers.is_empty(), "temp backup file leaked");

    // 4. backup rejects missing TOC table and cleans .tmp
    let fake_toc = dir.join("fake_toc.sh");
    write_fake_compose(&fake_toc, &log_path, "missing_toc");
    let toc_out = dir.join("backups/missing.dump");
    let b_toc = Command::new(kwhale_bin())
        .env("KWHALE_COMPOSE_BIN", &fake_toc)
        .args([
            "--dir",
            dir.to_str().unwrap(),
            "backup",
            toc_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!b_toc.status.success());
    assert!(!toc_out.exists());

    // 5. valid backup succeeds (>= 1 MiB + all 4 tables)
    let ok_out = dir.join("backups/valid.dump");
    let b_ok = Command::new(kwhale_bin())
        .env("KWHALE_COMPOSE_BIN", &fake_ok)
        .args([
            "--dir",
            dir.to_str().unwrap(),
            "backup",
            ok_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        b_ok.status.success(),
        "valid backup failed: {}",
        String::from_utf8_lossy(&b_ok.stderr)
    );
    assert!(fs::metadata(&ok_out).unwrap().len() >= 1_048_576);

    // 6. restore uses staging kwhale_restore + search_path rewrite + ALTER DATABASE RENAME, never --clean
    let _ = fs::remove_file(&log_path);
    let rest = Command::new(kwhale_bin())
        .env("KWHALE_COMPOSE_BIN", &fake_ok)
        .args([
            "--dir",
            dir.to_str().unwrap(),
            "restore",
            ok_out.to_str().unwrap(),
            "--yes",
            "--skip-health-wait",
        ])
        .output()
        .unwrap();
    assert!(
        rest.status.success(),
        "restore failed: {}",
        String::from_utf8_lossy(&rest.stderr)
    );
    let rest_log = fs::read_to_string(&log_path).unwrap();
    assert!(!rest_log.contains("--clean"));
    assert!(rest_log.contains("kwhale_restore"));
    assert!(rest_log.contains("ON_ERROR_STOP=1"));
    assert!(rest_log.contains("ALTER DATABASE"));
    assert!(rest_log.contains("RENAME TO"));
    let captured_sql = fs::read_to_string(dir.join("compose.log.sql")).unwrap();
    assert!(captured_sql.contains("'public, pg_catalog'"));
}

#[test]
fn sync_slskd_share_hardlinks_excludes_and_is_idempotent() {
    let tmp = TempDir::new("share");
    let music = tmp.path().join("music");
    let share = tmp.path().join("share");
    fs::create_dir_all(music.join("Artist/Album")).unwrap();
    fs::create_dir_all(music.join("_incoming")).unwrap();
    fs::create_dir_all(music.join("_orphaned")).unwrap();
    fs::write(music.join("Artist/Album/track1.flac"), b"flac-data").unwrap();
    fs::write(music.join("Artist/Album/track2.mp3"), b"mp3-data").unwrap();
    fs::write(music.join("_incoming/temp.flac"), b"skip-me").unwrap();
    fs::write(music.join("_orphaned/old.flac"), b"skip-me-2").unwrap();

    let dry = sync_share(tmp.path(), &music, &share, 50, false, true).unwrap();
    assert_eq!(dry.selected, 1);
    assert_eq!(dry.linked, 1);
    assert!(!share.join("Artist/Album/track1.flac").exists());

    let s1 = sync_share(tmp.path(), &music, &share, 50, false, false).unwrap();
    assert_eq!(s1.selected, 1);
    assert_eq!(s1.linked, 1);
    assert_eq!(s1.existing, 0);
    assert!(share.join("Artist/Album/track1.flac").is_file());
    assert!(!share.join("Artist/Album/track2.mp3").exists());
    assert!(!share.join("_incoming/temp.flac").exists());

    use std::os::unix::fs::MetadataExt;
    assert_eq!(
        fs::metadata(music.join("Artist/Album/track1.flac"))
            .unwrap()
            .ino(),
        fs::metadata(share.join("Artist/Album/track1.flac"))
            .unwrap()
            .ino()
    );

    let s2 = sync_share(tmp.path(), &music, &share, 50, false, false).unwrap();
    assert_eq!(s2.linked, 0);
    assert_eq!(s2.existing, 1);
}

#[tokio::test]
async fn doctor_json_checks_endpoints_offline_and_redacts_secrets() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = listener.accept().await else {
                break;
            };
            let mut buf = [0u8; 1024];
            let _ = s.read(&mut buf).await;
            let body = r#"{"status":"ok"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes()).await;
        }
    });

    let tmp = TempDir::new("doctor");
    let dir = tmp.path();
    let mut cfg = KwhaleConfig::new_with_generated_secrets();
    cfg.project.api_port = addr.port();
    cfg.external.giga_embeddings_url = format!("http://{addr}/v1/embeddings");
    cfg.proxies.enabled = true;
    cfg.proxies.default = "socks5h://secretuser:supersecretpass@127.0.0.1:1".into();
    cfg.save_0600(&dir.join("kwhale.toml")).unwrap();

    // Offline mode skips network probes & passes
    let off = tokio::process::Command::new(kwhale_bin())
        .args([
            "--dir",
            dir.to_str().unwrap(),
            "doctor",
            "--offline",
            "--json",
        ])
        .output()
        .await
        .unwrap();
    let off_txt = String::from_utf8_lossy(&off.stdout);
    assert!(!off_txt.contains("supersecretpass"));
    assert!(!off_txt.contains("secretuser"));
    let off_json: serde_json::Value = serde_json::from_str(&off_txt).unwrap();
    assert!(
        off_json
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["name"] == "api_health" && c["status"] == "warn")
    );

    // Online mode reports pass on loopback health/embeddings and fail on unreachable proxy (redacted!)
    let on = tokio::process::Command::new(kwhale_bin())
        .args(["--dir", dir.to_str().unwrap(), "doctor", "--json"])
        .output()
        .await
        .unwrap();
    assert!(!on.status.success());
    let on_txt = String::from_utf8_lossy(&on.stdout);
    assert!(!on_txt.contains("supersecretpass"));
    assert!(!on_txt.contains("secretuser"));
    let on_json: serde_json::Value = serde_json::from_str(&on_txt).unwrap();
    let checks = on_json.as_array().unwrap();
    assert!(
        checks
            .iter()
            .any(|c| c["name"] == "api_health" && c["status"] == "pass")
    );
    assert!(
        checks
            .iter()
            .any(|c| c["name"] == "external_embeddings" && c["status"] == "pass")
    );
    assert!(
        checks
            .iter()
            .any(|c| c["name"] == "proxy_default" && c["status"] == "fail")
    );

    srv.abort();
}
