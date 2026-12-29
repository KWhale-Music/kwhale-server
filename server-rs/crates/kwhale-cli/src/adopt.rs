//! `kwhale adopt` — non-destructively import an existing `.env` / `data/` installation
//! into `kwhale.toml` without overwriting secrets or touching existing data files.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::config::{
    DEFAULT_CONFIG_FILE, KwhaleConfig, generate_hex_secret, is_placeholder_secret, parse_dotenv,
};

#[derive(Debug, Clone, Default)]
pub struct AdoptOptions {
    pub env_path: Option<PathBuf>,
    pub slskd_config_path: Option<PathBuf>,
    pub force: bool,
    pub dry_run: bool,
}

fn parse_bool(val: &str) -> bool {
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Extract `web.authentication.{username,password}` from an existing `slskd.yml`.
pub fn parse_slskd_auth_yaml(raw: &str) -> (Option<String>, Option<String>) {
    let mut in_web = false;
    let mut auth_indent: Option<usize> = None;
    let mut user = None;
    let mut pass = None;

    for line in raw.lines() {
        let stripped = line.trim();
        if stripped.is_empty() || stripped.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start_matches(' ').len();
        let Some((k, v)) = stripped.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim().trim_matches('\'').trim_matches('"').to_owned();
        if indent == 0 {
            in_web = key == "web";
            auth_indent = None;
            continue;
        }
        if !in_web {
            continue;
        }
        if let Some(ai) = auth_indent {
            if indent <= ai {
                auth_indent = None;
            } else {
                if key == "username" && !val.is_empty() {
                    user = Some(val);
                } else if key == "password" && !val.is_empty() {
                    pass = Some(val);
                }
                continue;
            }
        }
        if key == "authentication" {
            auth_indent = Some(indent);
        }
    }
    (user, pass)
}

/// Build a `KwhaleConfig` from parsed `.env` entries and optional `slskd.yml`.
pub fn adopt_from_env(
    env_map: &BTreeMap<String, String>,
    slskd_yaml: Option<&str>,
) -> KwhaleConfig {
    let mut cfg = KwhaleConfig::default();

    for (k, v) in env_map {
        if let Some(src) = k.strip_prefix("SOURCE_PROXY_") {
            if src == "DEFAULT" {
                cfg.proxies.default = v.clone();
            } else if !src.is_empty() {
                cfg.proxies
                    .per_source
                    .insert(src.to_ascii_lowercase(), v.clone());
            }
            continue;
        }

        match k.as_str() {
            "POSTGRES_PASSWORD" => cfg.secrets.postgres_password = v.clone(),
            "POSTGRES_USER" => cfg.database.user = v.clone(),
            "POSTGRES_DB" => cfg.database.name = v.clone(),
            "DB_POOL_SIZE" => {
                if let Ok(n) = v.parse() {
                    cfg.database.pool_size = n;
                }
            }
            "DB_MAX_OVERFLOW" => {
                if let Ok(n) = v.parse() {
                    cfg.database.max_overflow = n;
                }
            }
            "INDEXER_DB_POOL_SIZE" => {
                if let Ok(n) = v.parse() {
                    cfg.database.indexer_pool_size = n;
                }
            }
            "DOWNLOADER_DB_POOL_SIZE" => {
                if let Ok(n) = v.parse() {
                    cfg.database.downloader_pool_size = n;
                }
            }
            "JWT_SECRET" => cfg.secrets.jwt_secret = v.clone(),
            "ACCOUNTS_ENC_KEY" => cfg.secrets.accounts_enc_key = v.clone(),
            "STRICT_SECRETS" => cfg.secrets.strict_secrets = parse_bool(v),
            "APP_ENV" => {
                if v.eq_ignore_ascii_case("production") {
                    cfg.secrets.strict_secrets = true;
                }
            }
            "SEED_USERNAME" => cfg.admin.username = v.clone(),
            "SEED_PASSWORD" => cfg.admin.password = v.clone(),
            "SEED_EMAIL" => cfg.admin.email = v.clone(),
            "SEED_DISPLAY_NAME" => cfg.admin.display_name = v.clone(),
            "CORS_ORIGINS" => cfg.access.cors_origins = v.clone(),
            "EMBED_EDGE_BASE_URL" | "EDGE_WARM_BASE_URL" => {
                if !v.is_empty() {
                    cfg.access.embed_edge_base_url = v.clone();
                }
            }
            "PUBLIC_URL" => {
                if !v.is_empty() {
                    cfg.access.public_url = v.clone();
                    cfg.access.mode = if v.starts_with("https://") {
                        "domain".to_owned()
                    } else {
                        "localhost".to_owned()
                    };
                }
            }
            "EPHEMERAL_TTL_DAYS" => {
                if let Ok(n) = v.parse() {
                    cfg.library.ephemeral_ttl_days = n;
                }
            }
            "UNLIKE_GRACE_DAYS" => {
                if let Ok(n) = v.parse() {
                    cfg.library.unlike_grace_days = n;
                }
            }
            "EVENTS_RETENTION_DAYS" => {
                if let Ok(n) = v.parse() {
                    cfg.library.events_retention_days = n;
                }
            }
            "STREAM_CACHE_MAX_MB" => {
                if let Ok(n) = v.parse() {
                    cfg.library.stream_cache_max_mb = n;
                }
            }
            "STREAM_CACHE_TTL_HOURS" => {
                if let Ok(n) = v.parse() {
                    cfg.library.stream_cache_ttl_hours = n;
                }
            }
            "SHARE_LINK_TTL_DAYS" => {
                if let Ok(n) = v.parse() {
                    cfg.library.share_link_ttl_days = n;
                }
            }
            "DROPBOX_STABLE_SECONDS" => {
                if let Ok(n) = v.parse() {
                    cfg.library.dropbox_stable_seconds = n;
                }
            }
            "ICM_PARTNER_KEY" => cfg.sources.icm_partner_key = v.clone(),
            "ICM_BASE_URL" => cfg.sources.icm_base_url = v.clone(),
            "ICM_REGION" => cfg.sources.icm_region = v.clone(),
            "ICM_FALLBACK_REGION" => cfg.sources.icm_fallback_region = v.clone(),
            "ICM_QUALITY" => cfg.sources.icm_quality = v.clone(),
            "ICM_KEEPALIVE_HOURS" => {
                if let Ok(n) = v.parse() {
                    cfg.sources.icm_keepalive_hours = n;
                }
            }
            "YANDEX_MUSIC_TOKEN" => cfg.sources.yandex_music_token = v.clone(),
            "SOUNDCLOUD_CLIENT_ID" => cfg.sources.soundcloud_client_id = v.clone(),
            "MUSICAPI_CLIENT_ID" => cfg.sources.musicapi_client_id = v.clone(),
            "ACOUSTID_CLIENT" => cfg.sources.acoustid_client = v.clone(),
            "CONNECTORS_DIR" => cfg.sources.connectors_dir = v.clone(),
            "KWHALE_DISABLED_CONNECTORS" => {
                cfg.sources.disabled = v
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
            }
            "PROXY_ENABLED" => cfg.proxies.enabled = parse_bool(v),
            "VPN_PROXY" => cfg.proxies.vpn_proxy = v.clone(),
            "SHAZAM_PROXY" => cfg.proxies.shazam_proxy = v.clone(),
            "GIGA_EMBEDDINGS_URL" => cfg.external.giga_embeddings_url = v.clone(),
            "GIGA_EMBEDDINGS_TIMEOUT" => {
                if let Ok(n) = v.parse() {
                    cfg.external.giga_embeddings_timeout = n;
                }
            }
            "DEEPSEEK_API_KEY" => cfg.external.deepseek_api_key = v.clone(),
            "DEEPSEEK_BASE_URL" => cfg.external.deepseek_base_url = v.clone(),
            "DEEPSEEK_MODEL" => cfg.external.deepseek_model = v.clone(),
            "DEEPSEEK_TIMEOUT" => {
                if let Ok(n) = v.parse() {
                    cfg.external.deepseek_timeout = n;
                }
            }
            "COMPOSE_PROFILES" => {
                if v.split(',').any(|p| p.trim() == "replacement") {
                    cfg.replacement.enabled = true;
                } else if !v.trim().is_empty() {
                    cfg.extra_env.insert(k.clone(), v.clone());
                }
            }
            "SLSKD_API_KEY" => cfg.secrets.slskd_api_key = v.clone(),
            "SLSKD_WEB_USERNAME" => cfg.secrets.slskd_web_username = v.clone(),
            "SLSKD_WEB_PASSWORD" => cfg.secrets.slskd_web_password = v.clone(),
            "SLSKD_URL" => {
                let lower = v.to_ascii_lowercase();
                let is_managed = lower.contains("://slskd:")
                    || lower.starts_with("http://127.0.0.1:5030")
                    || lower.starts_with("http://localhost:5030");
                if !is_managed && !v.trim().is_empty() {
                    cfg.external.external_slskd_url = v.clone();
                    cfg.replacement.manage_slskd = false;
                } else if is_managed {
                    cfg.replacement.manage_slskd = true;
                }
            }
            "REPLACEMENT_MODE" => cfg.replacement.mode = v.to_ascii_lowercase(),
            "REPLACEMENT_NIGHT_ENABLED" => cfg.replacement.night_enabled = parse_bool(v),
            "REPLACEMENT_NIGHT_START_HOUR" => {
                if let Ok(n) = v.parse() {
                    cfg.replacement.night_start_hour = n;
                }
            }
            "REPLACEMENT_NIGHT_END_HOUR" => {
                if let Ok(n) = v.parse() {
                    cfg.replacement.night_end_hour = n;
                }
            }
            "REPLACEMENT_NIGHT_UTC_OFFSET_HOURS" => {
                if let Ok(n) = v.parse() {
                    cfg.replacement.night_utc_offset_hours = n;
                }
            }
            "REPLACEMENT_QUALITY_NIGHT_LIMIT" => {
                if let Ok(n) = v.parse() {
                    cfg.replacement.quality_night_limit = n;
                }
            }
            "REPLACEMENT_MIN_HOST_AVAIL_MB" => {
                if let Ok(n) = v.parse() {
                    cfg.replacement.min_host_avail_mb = n;
                }
            }
            "REPLACEMENT_MIN_CGROUP_RAM_MB" => {
                if let Ok(n) = v.parse() {
                    cfg.replacement.min_cgroup_ram_mb = n;
                }
            }
            "GIGAAM_THREADS" => {
                if let Ok(n) = v.parse() {
                    cfg.replacement.gigaam_threads = n;
                }
            }
            "GIGAAM_BATCH_SIZE" => {
                if let Ok(n) = v.parse() {
                    cfg.replacement.gigaam_batch_size = n;
                }
            }
            "TCPP_IMAGE" => cfg.replacement.tcpp_image = v.clone(),
            "TCPP_DEVICE_INDEX" => {
                if let Ok(n) = v.parse() {
                    cfg.replacement.tcpp_device_index = n;
                }
            }
            "TCPP_MODELS_HOST_DIR" => cfg.models.dir = v.clone(),
            "REPLACEMENT_MEM_LIMIT" => cfg.runtime.replacement_mem_limit = v.clone(),
            "REPLACEMENT_MEMSWAP_LIMIT" => cfg.runtime.replacement_memswap_limit = v.clone(),
            "REPLACEMENT_CPUS" => cfg.runtime.replacement_cpus = v.clone(),
            "PIP_PROXY" => cfg.runtime.pip_proxy = v.clone(),
            "BUN_ALL_PROXY" => cfg.runtime.bun_all_proxy = v.clone(),
            "LOCAL_CONNECTORS" => cfg.project.local_connectors = parse_bool(v),
            "RUST_API_PORT" => {
                if let Ok(n) = v.parse() {
                    cfg.project.api_port = n;
                }
            }
            "RUST_POSTGRES_PORT" => {
                if let Ok(n) = v.parse() {
                    cfg.project.postgres_port = n;
                }
            }
            _ => {
                cfg.extra_env.insert(k.clone(), v.clone());
            }
        }
    }

    if let Some(raw_yaml) = slskd_yaml {
        let (u, p) = parse_slskd_auth_yaml(raw_yaml);
        let env_has_u = env_map
            .get("SLSKD_WEB_USERNAME")
            .is_some_and(|s| !is_placeholder_secret(s));
        let env_has_p = env_map
            .get("SLSKD_WEB_PASSWORD")
            .is_some_and(|s| !is_placeholder_secret(s));
        if !env_has_u && let Some(u) = u {
            cfg.secrets.slskd_web_username = u;
        }
        if !env_has_p && let Some(p) = p {
            cfg.secrets.slskd_web_password = p;
        }
    }

    // Preserve every existing secret verbatim; fill ONLY missing/placeholder secrets.
    if is_placeholder_secret(&cfg.secrets.jwt_secret) {
        cfg.secrets.jwt_secret = generate_hex_secret(32);
    }
    if is_placeholder_secret(&cfg.secrets.accounts_enc_key) {
        cfg.secrets.accounts_enc_key = generate_hex_secret(32);
    }
    if is_placeholder_secret(&cfg.secrets.postgres_password) {
        cfg.secrets.postgres_password = generate_hex_secret(16);
    }
    if is_placeholder_secret(&cfg.admin.password) {
        cfg.admin.password = generate_hex_secret(16);
    }
    if is_placeholder_secret(&cfg.secrets.slskd_api_key) {
        cfg.secrets.slskd_api_key = generate_hex_secret(24);
    }
    if is_placeholder_secret(&cfg.secrets.slskd_web_password) {
        cfg.secrets.slskd_web_password = generate_hex_secret(16);
    }

    if cfg.access.public_url.is_empty() {
        cfg.access.public_url = cfg.local_api_base_url();
    }

    cfg
}

/// Run `kwhale adopt` in `project_dir`. Never modifies `.env` or `data/`.
pub fn cmd_adopt(project_dir: &Path, opts: &AdoptOptions) -> Result<()> {
    let out_path = project_dir.join(DEFAULT_CONFIG_FILE);
    if out_path.exists() && !opts.force && !opts.dry_run {
        bail!(
            "{} already exists (pass --force to overwrite)",
            out_path.display()
        );
    }

    let env_path = opts
        .env_path
        .clone()
        .unwrap_or_else(|| project_dir.join(".env"));
    let env_raw = fs::read_to_string(&env_path)
        .with_context(|| format!("failed to read existing .env at {}", env_path.display()))?;
    let env_map = parse_dotenv(&env_raw);

    let slskd_path = opts
        .slskd_config_path
        .clone()
        .unwrap_or_else(|| project_dir.join("data/slskd/config/slskd.yml"));
    let slskd_yaml = fs::read_to_string(&slskd_path).ok();

    let cfg = adopt_from_env(&env_map, slskd_yaml.as_deref());
    let imported_keys = env_map.len();
    let extra_keys = cfg.extra_env.len();

    if opts.dry_run {
        println!(
            "[dry-run] Would write {} (mode 0600) importing {} .env keys ({} preserved in [extra_env]).",
            out_path.display(),
            imported_keys,
            extra_keys
        );
        println!(
            "[dry-run] replacement.enabled={} proxies.per_source={} existing_slskd_yml={}",
            cfg.replacement.enabled,
            cfg.proxies.per_source.len(),
            slskd_yaml.is_some()
        );
        return Ok(());
    }

    cfg.save_0600(&out_path)?;
    println!(
        "Adopted {} key(s) from {} into {} (mode 0600; {} custom key(s) preserved in [extra_env]).",
        imported_keys,
        env_path.display(),
        out_path.display(),
        extra_keys
    );
    println!("Original .env and data/ were NOT modified.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adopt_preserves_secrets_proxies_and_extra_keys() {
        let env_raw = "\
JWT_SECRET=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
ACCOUNTS_ENC_KEY=fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210
POSTGRES_PASSWORD=keep-pg-pass
SEED_PASSWORD=keep-admin-pass
PROXY_ENABLED=true
SOURCE_PROXY_DEEZER=socks5h://127.0.0.1:2080
SOURCE_PROXY_TIDAL=socks5h://127.0.0.1:2080
COMPOSE_PROFILES=replacement
CUSTOM_OPERATOR_FLAG=42
";
        let slskd = "\
web:
  authentication:
    username: ops
    password: slskd-web-secret
";
        let map = parse_dotenv(env_raw);
        let cfg = adopt_from_env(&map, Some(slskd));
        assert_eq!(
            cfg.secrets.jwt_secret,
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        );
        assert_eq!(cfg.secrets.postgres_password, "keep-pg-pass");
        assert_eq!(cfg.admin.password, "keep-admin-pass");
        assert!(cfg.replacement.enabled);
        assert_eq!(
            cfg.proxies.per_source.get("deezer").map(String::as_str),
            Some("socks5h://127.0.0.1:2080")
        );
        assert_eq!(cfg.secrets.slskd_web_username, "ops");
        assert_eq!(cfg.secrets.slskd_web_password, "slskd-web-secret");
        assert_eq!(
            cfg.extra_env
                .get("CUSTOM_OPERATOR_FLAG")
                .map(String::as_str),
            Some("42")
        );
    }
}
