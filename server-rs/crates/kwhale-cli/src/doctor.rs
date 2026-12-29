//! `kwhale doctor [--offline] [--json]` host, config, runtime, model, and external endpoint checks.

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::compose::{ComposeCmd, api_base_url, check_health_http};
use crate::config::{DEFAULT_CONFIG_FILE, KwhaleConfig, file_mode, redact_url};
use crate::models::{detect_hardware, select_profile};
use crate::render::OsReleaseInfo;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckResult {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
    pub hint: Option<String>,
}

fn check(
    name: &str,
    status: CheckStatus,
    detail: impl Into<String>,
    hint: Option<&str>,
) -> CheckResult {
    CheckResult {
        name: name.to_owned(),
        status,
        detail: detail.into(),
        hint: hint.map(str::to_owned),
    }
}

async fn probe_http(name: &str, url: &str, accept_any_http: bool, offline: bool) -> CheckResult {
    let safe = redact_url(url);
    if offline {
        return check(
            name,
            CheckStatus::Warn,
            format!("skipped (--offline): {safe}"),
            None,
        );
    }
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            return check(
                name,
                CheckStatus::Fail,
                format!("client error for {safe}: {e}"),
                None,
            );
        }
    };
    match client.get(url).send().await {
        Ok(resp) if accept_any_http || resp.status().is_success() => check(
            name,
            CheckStatus::Pass,
            format!("HTTP {} at {safe}", resp.status().as_u16()),
            None,
        ),
        Ok(resp) => check(
            name,
            CheckStatus::Warn,
            format!("HTTP {} at {safe}", resp.status().as_u16()),
            Some("verify external service health and URL"),
        ),
        Err(err) => check(
            name,
            CheckStatus::Fail,
            format!("unreachable {safe}: {}", err.without_url()),
            Some("start the external service or update kwhale.toml"),
        ),
    }
}

async fn probe_proxy(name: &str, raw_url: &str, offline: bool) -> CheckResult {
    let safe = redact_url(raw_url);
    if offline {
        return check(
            name,
            CheckStatus::Warn,
            format!("skipped (--offline): {safe}"),
            None,
        );
    }
    let proxy = match reqwest::Proxy::all(raw_url) {
        Ok(p) => p,
        Err(err) => {
            return check(
                name,
                CheckStatus::Fail,
                format!("invalid proxy {safe}: {err}"),
                None,
            );
        }
    };
    let parsed = match url::Url::parse(raw_url) {
        Ok(u) => u,
        Err(err) => {
            return check(
                name,
                CheckStatus::Fail,
                format!("invalid proxy URL {safe}: {err}"),
                None,
            );
        }
    };
    let Some(host) = parsed.host_str() else {
        return check(
            name,
            CheckStatus::Fail,
            format!("proxy URL missing host: {safe}"),
            None,
        );
    };
    let port = parsed.port_or_known_default().unwrap_or(1080);
    let _ = proxy;
    match tokio::time::timeout(
        Duration::from_secs(2),
        tokio::net::TcpStream::connect((host, port)),
    )
    .await
    {
        Ok(Ok(_)) => check(
            name,
            CheckStatus::Pass,
            format!("TCP reachable {safe}"),
            None,
        ),
        Ok(Err(e)) => check(
            name,
            CheckStatus::Fail,
            format!("TCP connect failed for {safe}: {e}"),
            Some("ensure your proxy daemon is running and listening"),
        ),
        Err(_) => check(
            name,
            CheckStatus::Fail,
            format!("TCP connect timed out for {safe}"),
            Some("check firewall or proxy container network"),
        ),
    }
}

/// Execute all diagnostic checks and return structured results.
pub async fn run_checks(project_dir: &Path, offline: bool) -> Vec<CheckResult> {
    let mut results = Vec::new();

    // 1. OS & systemd
    let os = OsReleaseInfo::detect();
    let os_status = if os.is_supported_l2() {
        CheckStatus::Pass
    } else {
        CheckStatus::Warn
    };
    results.push(check(
        "os",
        os_status,
        format!(
            "{} {} (supported L2 host: {})",
            os.id,
            os.version_id,
            os.is_supported_l2()
        ),
        if os.is_supported_l2() {
            None
        } else {
            Some("primary tested L2 targets are Ubuntu 22.04/24.04 and Debian 12")
        },
    ));

    // 2. kwhale.toml & permissions
    let cfg_path = project_dir.join(DEFAULT_CONFIG_FILE);
    let cfg = if cfg_path.is_file() {
        let mode = file_mode(&cfg_path);
        match KwhaleConfig::load(&cfg_path).and_then(|c| c.validate().map(|_| c)) {
            Ok(c) => {
                if let Some(m) = mode
                    && m != 0o600
                {
                    results.push(check(
                        "kwhale_toml",
                        CheckStatus::Warn,
                        format!("valid config, insecure mode {m:o} (expected 0600)"),
                        Some("run chmod 0600 kwhale.toml"),
                    ));
                } else {
                    results.push(check(
                        "kwhale_toml",
                        CheckStatus::Pass,
                        format!("valid config at {}", cfg_path.display()),
                        None,
                    ));
                }
                Some(c)
            }
            Err(err) => {
                results.push(check(
                    "kwhale_toml",
                    CheckStatus::Fail,
                    err.to_string(),
                    None,
                ));
                None
            }
        }
    } else {
        results.push(check(
            "kwhale_toml",
            CheckStatus::Fail,
            format!("missing {}", cfg_path.display()),
            Some("run `kwhale init` or `kwhale adopt`"),
        ));
        None
    };

    // 3. .env & permissions
    let env_path = project_dir.join(".env");
    if env_path.is_file() {
        let mode = file_mode(&env_path);
        if let Some(m) = mode
            && m != 0o600
        {
            results.push(check(
                "env_file",
                CheckStatus::Warn,
                format!("present, insecure mode {m:o} (expected 0600)"),
                Some("run chmod 0600 .env"),
            ));
        } else {
            results.push(check(
                "env_file",
                CheckStatus::Pass,
                "present with mode 0600",
                None,
            ));
        }
    } else {
        results.push(check(
            "env_file",
            CheckStatus::Warn,
            format!("missing {}", env_path.display()),
            Some("run `kwhale apply`"),
        ));
    }

    // 4. Container runtime
    let compose = ComposeCmd::detect(project_dir, cfg.as_ref());
    match &compose {
        Ok(c) => results.push(check(
            "container_runtime",
            CheckStatus::Pass,
            format!("{} {}", c.program, c.prefix_args.join(" "))
                .trim()
                .to_owned(),
            None,
        )),
        Err(err) => results.push(check(
            "container_runtime",
            CheckStatus::Fail,
            err.to_string(),
            Some("install Docker Compose v2 or Podman + podman-compose"),
        )),
    }

    // 5. Hardware & models
    let hw = detect_hardware();
    let models_cfg = cfg.as_ref().map(|c| c.models.clone()).unwrap_or_default();
    let sel = select_profile(&hw, &models_cfg);
    results.push(check(
        "hardware",
        CheckStatus::Pass,
        format!(
            "profile={} quant={} kernel={}.{} gpu={} avx_vnni={} ram={}MiB",
            sel.profile,
            sel.quant,
            hw.kernel_major,
            hw.kernel_minor,
            hw.has_dri_render,
            hw.has_avx_vnni,
            hw.total_ram_mb
        ),
        None,
    ));

    if cfg.as_ref().is_some_and(|c| c.replacement.enabled) {
        let model_path = project_dir.join(&models_cfg.dir).join(&sel.model.filename);
        if model_path.is_file() {
            results.push(check(
                "model_file",
                CheckStatus::Pass,
                format!("present: {}", model_path.display()),
                None,
            ));
        } else {
            results.push(check(
                "model_file",
                CheckStatus::Warn,
                format!("missing: {}", model_path.display()),
                Some("run `kwhale models fetch`"),
            ));
        }
    }

    // 6. API health
    let api_base = api_base_url(cfg.as_ref());
    if offline {
        results.push(check(
            "api_health",
            CheckStatus::Warn,
            format!("skipped (--offline): {api_base}"),
            None,
        ));
    } else {
        match check_health_http(&api_base).await {
            Ok(body) => results.push(check("api_health", CheckStatus::Pass, body, None)),
            Err(err) => results.push(check(
                "api_health",
                CheckStatus::Fail,
                err.to_string(),
                Some("run `kwhale up` or inspect `kwhale logs api`"),
            )),
        }
    }

    // 7. Postgres + pgvector (only when compose runtime is available and not --offline)
    if let Ok(c) = &compose {
        if offline {
            results.push(check(
                "postgres_pgvector",
                CheckStatus::Warn,
                "skipped (--offline)",
                None,
            ));
        } else {
            match c.exec_postgres_with_stdin(
                "psql -U \"${POSTGRES_USER:-kwhale}\" -d \"${POSTGRES_DB:-kwhale}\" -tAc \"SELECT extversion FROM pg_extension WHERE extname='vector';\"",
                &[],
            ) {
                Ok(out) if out.status.success() => {
                    let ver = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                    if ver.is_empty() {
                        results.push(check(
                            "postgres_pgvector",
                            CheckStatus::Fail,
                            "pgvector extension not installed",
                            Some("run `kwhale migrate`"),
                        ));
                    } else {
                        results.push(check(
                            "postgres_pgvector",
                            CheckStatus::Pass,
                            format!("pgvector {ver}"),
                            None,
                        ));
                    }
                }
                Ok(out) => results.push(check(
                    "postgres_pgvector",
                    CheckStatus::Fail,
                    String::from_utf8_lossy(&out.stderr).trim().to_owned(),
                    Some("start postgres via `kwhale up`"),
                )),
                Err(err) => results.push(check("postgres_pgvector", CheckStatus::Fail, err.to_string(), None)),
            }
        }
    }

    // 8. External user-managed HTTP/API endpoints
    if let Some(c) = &cfg {
        if c.access.mode == "domain" && !c.access.public_url.trim().is_empty() {
            results
                .push(probe_http("external_public_url", &c.access.public_url, true, offline).await);
            let proxy_ctr = c.access.reverse_proxy_container.trim();
            if !proxy_ctr.is_empty() && !offline {
                let engine = if matches!(c.runtime.container_engine.as_str(), "docker" | "podman") {
                    c.runtime.container_engine.as_str()
                } else {
                    "docker"
                };
                let net = format!("{}_default", c.project.name);
                if let Ok(insp) = Command::new(engine)
                    .args([
                        "inspect",
                        proxy_ctr,
                        "--format",
                        "{{json .NetworkSettings.Networks}}",
                    ])
                    .output()
                    && insp.status.success()
                {
                    let attached =
                        String::from_utf8_lossy(&insp.stdout).contains(&format!("\"{net}\""));
                    results.push(check(
                        "reverse_proxy_network",
                        if attached {
                            CheckStatus::Pass
                        } else {
                            CheckStatus::Warn
                        },
                        if attached {
                            format!("{proxy_ctr} attached to {net}")
                        } else {
                            format!("{proxy_ctr} NOT attached to {net}")
                        },
                        if attached {
                            None
                        } else {
                            Some("run `docker network connect <project>_default caddy`")
                        },
                    ));
                }
            }
        }
        if !c.external.giga_embeddings_url.trim().is_empty() {
            results.push(
                probe_http(
                    "external_embeddings",
                    &c.external.giga_embeddings_url,
                    true,
                    offline,
                )
                .await,
            );
        }
        if !c.external.deepseek_api_key.trim().is_empty()
            && !c.external.deepseek_base_url.trim().is_empty()
        {
            results.push(
                probe_http(
                    "external_deepseek",
                    &c.external.deepseek_base_url,
                    true,
                    offline,
                )
                .await,
            );
        }
        if c.proxies.enabled
            && !c.proxies.default.trim().is_empty()
            && c.proxies.default != "direct"
        {
            results.push(probe_proxy("proxy_default", &c.proxies.default, offline).await);
        }
        for (i, u) in c.external.proxy_health_urls.iter().enumerate() {
            if !u.trim().is_empty() {
                results.push(probe_http(&format!("proxy_health_{i}"), u, true, offline).await);
            }
        }
        if c.replacement.enabled {
            let slsk_app = format!("{}/application", c.effective_slskd_url());
            results.push(probe_http("slskd", &slsk_app, true, offline).await);
        }
    }

    results
}

pub async fn cmd_doctor(project_dir: &Path, offline: bool, json_output: bool) -> Result<()> {
    let results = run_checks(project_dir, offline).await;
    let failed = results
        .iter()
        .filter(|r| r.status == CheckStatus::Fail)
        .count();
    if json_output {
        println!("{}", serde_json::to_string_pretty(&results)?);
    } else {
        for r in &results {
            let icon = match r.status {
                CheckStatus::Pass => "PASS",
                CheckStatus::Warn => "WARN",
                CheckStatus::Fail => "FAIL",
            };
            println!("[{icon}] {:<24} {}", r.name, r.detail);
            if let Some(hint) = &r.hint {
                println!("       hint: {hint}");
            }
        }
    }
    if failed > 0 {
        bail!("doctor reported {failed} failed check(s)");
    }
    Ok(())
}
