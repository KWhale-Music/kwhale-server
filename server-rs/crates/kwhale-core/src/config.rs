//! Runtime configuration loaded from environment variables (and optional `.env`).
//!
//! Mirrors all active settings in `server/app/config.py`, omitting the 6 confirmed dead fields.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use regex::Regex;
use std::sync::LazyLock;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("security validation failed: {0}")]
    InsecureConfig(String),
    #[error("invalid numeric env var {name}={value}: {reason}")]
    InvalidNumber {
        name: String,
        value: String,
        reason: String,
    },
}

/// Complete active runtime configuration for KWhale v3.
#[derive(Debug, Clone)]
pub struct Settings {
    pub database_url: String,
    pub db_pool_size: u32,
    pub db_max_overflow: u32,
    pub db_statement_timeout_ms: u64,
    pub downloader_enabled: bool,

    pub jwt_secret: String,
    pub jwt_access_minutes: i64,
    pub refresh_token_days: i64,

    pub seed_username: String,
    pub seed_password: String,
    pub seed_email: String,
    pub seed_display_name: String,

    pub cors_origins: Vec<String>,
    pub strict_secrets: bool,
    pub app_env: String,

    pub music_dir: PathBuf,
    pub data_dir: PathBuf,
    pub webui_dir: Option<PathBuf>,
    pub ephemeral_ttl_days: i64,
    pub unlike_grace_days: i64,

    pub indexer_audio_workers: usize,
    pub indexer_audio_batch: usize,

    pub icm_partner_key: String,
    pub icm_base_url: String,
    pub icm_partner_user_id: String,
    pub icm_region: String,
    pub icm_fallback_region: String,
    pub icm_quality: String,
    pub icm_keepalive_hours: u64,

    pub yandex_token: String,

    pub deepseek_api_key: String,
    pub deepseek_base_url: String,
    pub deepseek_model: String,
    pub deepseek_timeout: f64,

    pub giga_embeddings_url: String,
    pub giga_embeddings_timeout: f64,

    pub musicapi_client_id: String,

    pub proxy_enabled: bool,
    pub source_proxy_default: String,
    pub vpn_proxy: String,
    pub accounts_enc_key: String,
    pub source_proxies: BTreeMap<String, String>,

    pub acoustid_client: String,
    pub shazam_proxy: String,
    pub dropbox_stable_seconds: u64,

    pub search_cache_ttl_hours: i64,
    pub image_cache_ttl_days: i64,
    pub artist_sync_ttl_days: i64,
    pub stream_chunk_size: usize,
    pub stream_cache_max_mb: u64,
    pub stream_cache_ttl_hours: f64,
    pub events_retention_days: i64,
    pub share_link_ttl_days: i64,

    pub embed_edge_base_url: String,
    pub embed_warm_concurrency: usize,

    pub uncensored_staging_dir: PathBuf,
    pub replacement_cache_dir: PathBuf,
    pub slskd_url: String,
    pub slskd_api_key: String,
    pub slskd_downloads_dir: PathBuf,
    pub slsk_config_path: String,

    pub replacement_mode: String,
    pub replacement_night_enabled: bool,
    pub replacement_night_start_hour: u32,
    pub replacement_night_end_hour: u32,
    pub replacement_night_utc_offset_hours: f64,
    pub replacement_quality_night_limit: usize,
    pub replacement_debounce_sec: u64,
    pub replacement_poll_sec: f64,

    pub slsk_search_interval_s: f64,
    pub slsk_search_timeout_s: f64,
    pub slsk_peer_start_timeout_s: f64,
    pub slsk_peer_stall_timeout_s: f64,
    pub slsk_peer_total_timeout_s: f64,
    pub slsk_download_peers_max: usize,
    pub slsk_heal_grace_s: f64,
    pub slsk_heal_hard_after_s: f64,

    pub gigaam_model_dir: PathBuf,
    pub tcpp_lib_dir: PathBuf,
    pub tcpp_model_path: String,
    pub tcpp_device_index: i32,
    pub gigaam_threads: usize,
    pub gigaam_batch_size: usize,
    pub gigaam_min_bg_cos: f64,
    pub gigaam_min_bass_corr: f64,
    pub gigaam_quality_min_bg_cos: f64,
    pub gigaam_emb_ttl_hours: f64,

    pub replacement_pool_size: usize,
    pub replacement_download_budget: usize,
    pub replacement_soulseek_max_wait_s: f64,
    pub replacement_wrong_version_dur_tol_s: f64,
    pub replacement_quality_dur_tol_s: f64,

    pub lyrics_sync_enabled: bool,
    pub tinyasr_model_path: PathBuf,
    pub tinyasr_vad_path: PathBuf,
    pub lyrics_sync_threads: usize,
    pub lyrics_sync_beam: usize,
}

impl Settings {
    /// Load settings from process environment (after reading optional `.env` for unset keys).
    pub fn from_env() -> Result<Self, ConfigError> {
        let dotenv_path = Path::new(".env");
        let dotenv_map = load_dotenv_file(dotenv_path);
        Self::from_lookup(
            |k| env::var(k).ok().or_else(|| dotenv_map.get(k).cloned()),
            &dotenv_map,
        )
    }

    /// Build settings from a custom lookup closure (useful for isolated tests).
    pub fn from_lookup<F>(
        lookup: F,
        extra_env: &BTreeMap<String, String>,
    ) -> Result<Self, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let get = |k: &str, default: &str| -> String {
            lookup(k)
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| default.to_owned())
        };
        let get_opt =
            |k: &str| -> String { lookup(k).map(|v| v.trim().to_owned()).unwrap_or_default() };
        let get_bool = |k: &str, default: bool| -> bool {
            match lookup(k) {
                Some(v) => matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                ),
                None => default,
            }
        };
        let get_i64 = |k: &str, default: i64| -> i64 {
            lookup(k)
                .and_then(|v| v.trim().parse::<i64>().ok())
                .unwrap_or(default)
        };
        let get_u64 = |k: &str, default: u64| -> u64 {
            lookup(k)
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        let get_f64 = |k: &str, default: f64| -> Result<f64, ConfigError> {
            match lookup(k) {
                None => Ok(default),
                Some(v) if v.trim().is_empty() => Ok(default),
                Some(v) => v
                    .trim()
                    .parse::<f64>()
                    .map_err(|e| ConfigError::InvalidNumber {
                        name: k.to_owned(),
                        value: v,
                        reason: e.to_string(),
                    }),
            }
        };

        let music_dir = PathBuf::from(get("MUSIC_DIR", "./data/music"));
        let default_data_parent = music_dir
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("./data"));
        let data_dir = lookup("DATA_DIR")
            .filter(|v| !v.trim().is_empty())
            .map(|v| PathBuf::from(v.trim()))
            .unwrap_or_else(|| default_data_parent.clone());
        let webui_dir = lookup("WEBUI_DIR")
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let replacement_cache_dir = PathBuf::from(get(
            "REPLACEMENT_CACHE_DIR",
            &default_data_parent
                .join("replacement-cache")
                .to_string_lossy(),
        ));

        let app_env = get_opt("APP_ENV").to_ascii_lowercase();
        let strict_secrets = get_bool("STRICT_SECRETS", false) || app_env == "production";

        let mut source_proxies = BTreeMap::new();
        // Populate from extra_env first, then let real process env override.
        for (k, v) in extra_env {
            insert_source_proxy(&mut source_proxies, k, v);
        }
        for (k, v) in env::vars() {
            insert_source_proxy(&mut source_proxies, &k, &v);
        }

        let embed_edge_base_url = {
            let primary = get_opt("EMBED_EDGE_BASE_URL");
            let chosen = if primary.is_empty() {
                get_opt("EDGE_WARM_BASE_URL")
            } else {
                primary
            };
            chosen.trim_end_matches('/').to_owned()
        };

        let cors_raw = get("CORS_ORIGINS", "*");
        let cors_origins = cors_raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();

        Ok(Self {
            database_url: normalize_database_url(&get(
                "DATABASE_URL",
                "postgresql://kwhale:kwhale_v3_pg@127.0.0.1:5433/kwhale",
            )),
            db_pool_size: get_u64("DB_POOL_SIZE", 20) as u32,
            db_max_overflow: get_u64("DB_MAX_OVERFLOW", 10) as u32,
            db_statement_timeout_ms: get_u64("DB_STATEMENT_TIMEOUT_MS", 15_000),
            downloader_enabled: get_bool("DOWNLOADER_ENABLED", true),

            jwt_secret: get("JWT_SECRET", "dev-secret-change-me"),
            jwt_access_minutes: get_i64("JWT_ACCESS_MINUTES", 15),
            refresh_token_days: get_i64("REFRESH_TOKEN_DAYS", 30),

            seed_username: get("SEED_USERNAME", "admin"),
            seed_password: get_opt("SEED_PASSWORD"),
            seed_email: get("SEED_EMAIL", "admin@local"),
            seed_display_name: get("SEED_DISPLAY_NAME", "admin"),

            cors_origins,
            strict_secrets,
            app_env,

            music_dir,
            data_dir,
            webui_dir,
            ephemeral_ttl_days: get_i64("EPHEMERAL_TTL_DAYS", 14),
            unlike_grace_days: get_i64("UNLIKE_GRACE_DAYS", 14),

            indexer_audio_workers: get_u64("INDEXER_AUDIO_WORKERS", 2).max(1) as usize,
            indexer_audio_batch: get_u64("INDEXER_AUDIO_BATCH", 100).max(1) as usize,

            icm_partner_key: get_opt("ICM_PARTNER_KEY"),
            icm_base_url: get("ICM_BASE_URL", "https://byicloud.online")
                .trim_end_matches('/')
                .to_owned(),
            icm_partner_user_id: get_opt("ICM_PARTNER_USER_ID"),
            icm_region: get("ICM_REGION", "us"),
            icm_fallback_region: get("ICM_FALLBACK_REGION", "ru"),
            icm_quality: get("ICM_QUALITY", "256K"),
            icm_keepalive_hours: get_u64("ICM_KEEPALIVE_HOURS", 24),

            yandex_token: get_opt("YANDEX_MUSIC_TOKEN"),

            deepseek_api_key: get_opt("DEEPSEEK_API_KEY"),
            deepseek_base_url: get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
                .trim_end_matches('/')
                .to_owned(),
            deepseek_model: get("DEEPSEEK_MODEL", "deepseek-chat"),
            deepseek_timeout: get_f64("DEEPSEEK_TIMEOUT", 25.0)?,

            giga_embeddings_url: get(
                "GIGA_EMBEDDINGS_URL",
                "http://embeddings:8096/v1/embeddings",
            ),
            giga_embeddings_timeout: get_f64("GIGA_EMBEDDINGS_TIMEOUT", 30.0)?,

            musicapi_client_id: get_opt("MUSICAPI_CLIENT_ID"),

            proxy_enabled: get_bool("PROXY_ENABLED", true),
            source_proxy_default: get_opt("SOURCE_PROXY_DEFAULT"),
            vpn_proxy: get_opt("VPN_PROXY"),
            accounts_enc_key: get_opt("ACCOUNTS_ENC_KEY"),
            source_proxies,

            acoustid_client: get("ACOUSTID_CLIENT", "v8pQ6oyB"),
            shazam_proxy: get_opt("SHAZAM_PROXY"),
            dropbox_stable_seconds: get_u64("DROPBOX_STABLE_SECONDS", 30),

            search_cache_ttl_hours: get_i64("SEARCH_CACHE_TTL_HOURS", 6),
            image_cache_ttl_days: get_i64("IMAGE_CACHE_TTL_DAYS", 14),
            artist_sync_ttl_days: get_i64("ARTIST_SYNC_TTL_DAYS", 2),
            stream_chunk_size: get_u64("STREAM_CHUNK_SIZE", 64 * 1024).max(1024) as usize,
            stream_cache_max_mb: get_u64("STREAM_CACHE_MAX_MB", 200),
            stream_cache_ttl_hours: get_f64("STREAM_CACHE_TTL_HOURS", 2.0)?,
            events_retention_days: get_i64("EVENTS_RETENTION_DAYS", 180),
            share_link_ttl_days: get_i64("SHARE_LINK_TTL_DAYS", 7),

            embed_edge_base_url,
            embed_warm_concurrency: get_u64("EMBED_WARM_CONCURRENCY", 2).max(1) as usize,

            uncensored_staging_dir: PathBuf::from(get(
                "UNCENSORED_STAGING_DIR",
                &default_data_parent.join("uncensored").to_string_lossy(),
            )),
            slskd_url: get_opt("SLSKD_URL").trim_end_matches('/').to_owned(),
            slskd_api_key: get_opt("SLSKD_API_KEY"),
            slskd_downloads_dir: PathBuf::from(get(
                "SLSKD_DOWNLOADS_DIR",
                &default_data_parent
                    .join("slskd")
                    .join("downloads")
                    .to_string_lossy(),
            )),
            slsk_config_path: get("SLSKD_CONFIG_PATH", "/etc/slskd/slskd.yml"),

            replacement_mode: get("REPLACEMENT_MODE", "shadow").to_ascii_lowercase(),
            replacement_night_enabled: get_bool("REPLACEMENT_NIGHT_ENABLED", false),
            replacement_night_start_hour: get_u64("REPLACEMENT_NIGHT_START_HOUR", 2) as u32,
            replacement_night_end_hour: get_u64("REPLACEMENT_NIGHT_END_HOUR", 7) as u32,
            replacement_night_utc_offset_hours: get_f64("REPLACEMENT_NIGHT_UTC_OFFSET_HOURS", 3.0)?,
            replacement_quality_night_limit: get_u64("REPLACEMENT_QUALITY_NIGHT_LIMIT", 40).max(1)
                as usize,
            replacement_debounce_sec: get_u64("REPLACEMENT_DEBOUNCE_SEC", 300),
            replacement_poll_sec: get_f64("REPLACEMENT_POLL_SEC", 10.0)?.max(1.0),

            slsk_search_interval_s: get_f64("SLSK_SEARCH_INTERVAL_S", 3.0)?,
            slsk_search_timeout_s: get_f64("SLSK_SEARCH_TIMEOUT_S", 14.0)?,
            slsk_peer_start_timeout_s: get_f64("SLSK_PEER_START_TIMEOUT_S", 15.0)?,
            slsk_peer_stall_timeout_s: get_f64("SLSK_PEER_STALL_TIMEOUT_S", 25.0)?,
            slsk_peer_total_timeout_s: get_f64("SLSK_PEER_TOTAL_TIMEOUT_S", 120.0)?,
            slsk_download_peers_max: get_u64("SLSK_DOWNLOAD_PEERS_MAX", 5).max(1) as usize,
            slsk_heal_grace_s: get_f64("SLSK_HEAL_GRACE_S", 30.0)?,
            slsk_heal_hard_after_s: get_f64("SLSK_HEAL_HARD_AFTER_S", 120.0)?,

            gigaam_model_dir: PathBuf::from(get(
                "GIGAAM_MODEL_DIR",
                &replacement_cache_dir
                    .join("models")
                    .join("gigaam")
                    .to_string_lossy(),
            )),
            replacement_cache_dir,
            tcpp_lib_dir: PathBuf::from(get("TCPP_LIB_DIR", "/opt/tcpp")),
            tcpp_model_path: get(
                "TCPP_MODEL_PATH",
                "/data/tcpp/gigaam-multilingual-v2-e2e-rnnt-F16.gguf",
            ),
            tcpp_device_index: get_i64("TCPP_DEVICE_INDEX", 0) as i32,
            gigaam_threads: get_u64("GIGAAM_THREADS", 3).max(1) as usize,
            gigaam_batch_size: get_u64("GIGAAM_BATCH_SIZE", 4).max(1) as usize,
            gigaam_min_bg_cos: get_f64("GIGAAM_MIN_BG_COS", 0.85)?,
            gigaam_min_bass_corr: get_f64("GIGAAM_MIN_BASS_CORR", 0.75)?,
            gigaam_quality_min_bg_cos: get_f64("GIGAAM_QUALITY_MIN_BG_COS", 0.90)?,
            gigaam_emb_ttl_hours: get_f64("GIGAAM_EMB_TTL_HOURS", 24.0)?,

            replacement_pool_size: get_u64("REPLACEMENT_POOL_SIZE", 120).max(10) as usize,
            replacement_download_budget: get_u64("REPLACEMENT_DOWNLOAD_BUDGET", 30).max(3) as usize,
            replacement_soulseek_max_wait_s: get_f64("REPLACEMENT_SOULSEEK_MAX_WAIT_S", 1800.0)?,
            replacement_wrong_version_dur_tol_s: get_f64("REPLACEMENT_WV_DUR_TOL_S", 4.0)?,
            replacement_quality_dur_tol_s: get_f64("REPLACEMENT_Q_DUR_TOL_S", 2.0)?,

            lyrics_sync_enabled: get_bool("LYRICS_SYNC_ENABLED", false),
            tinyasr_model_path: PathBuf::from(get(
                "TINYASR_MODEL_PATH",
                "/data/tinyasr/en-ru-uk.tzf",
            )),
            tinyasr_vad_path: PathBuf::from(get(
                "TINYASR_VAD_PATH",
                "/data/tinyasr/silero_vad.onnx",
            )),
            lyrics_sync_threads: (get_u64("LYRICS_SYNC_THREADS", 2) as usize).clamp(1, 4),
            lyrics_sync_beam: (get_u64("LYRICS_SYNC_BEAM", 4) as usize).clamp(1, 8),
        })
    }

    /// Fail fast in production / strict mode when JWT or encryption secrets are missing/default.
    pub fn validate_security(&self) -> Result<(), ConfigError> {
        let weak_jwt = self.jwt_secret.is_empty() || self.jwt_secret == "dev-secret-change-me";
        let weak_enc = self.accounts_enc_key.is_empty();
        if self.strict_secrets {
            if weak_jwt {
                return Err(ConfigError::InsecureConfig(
                    "JWT_SECRET is missing or uses the dev default".into(),
                ));
            }
            if weak_enc {
                return Err(ConfigError::InsecureConfig(
                    "ACCOUNTS_ENC_KEY must be set when STRICT_SECRETS=1 or APP_ENV=production"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    /// Key material for `secrets` AES-GCM encryption (`ACCOUNTS_ENC_KEY`, dev fallback `JWT_SECRET`).
    pub fn enc_key_material(&self) -> &str {
        if self.accounts_enc_key.is_empty() {
            &self.jwt_secret
        } else {
            &self.accounts_enc_key
        }
    }
}

fn insert_source_proxy(map: &mut BTreeMap<String, String>, key: &str, val: &str) {
    const PREFIX: &str = "SOURCE_PROXY_";
    if let Some(rest) = key.strip_prefix(PREFIX)
        && rest != "DEFAULT"
        && !rest.is_empty()
    {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            map.insert(rest.to_ascii_lowercase(), trimmed.to_owned());
        }
    }
}

/// Convert SQLAlchemy `postgresql+asyncpg://...` URLs to `postgresql://...` for `sqlx`.
pub fn normalize_database_url(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("postgresql+asyncpg://") {
        format!("postgresql://{rest}")
    } else if let Some(rest) = raw.strip_prefix("postgres+asyncpg://") {
        format!("postgres://{rest}")
    } else {
        raw.to_owned()
    }
}

/// Parse a `.env` file matching Python `_load_dotenv()` (ignores comments/blanks, trims whitespace).
pub fn load_dotenv_file(path: &Path) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let Ok(content) = fs::read_to_string(path) else {
        return map;
    };
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim();
            if !key.is_empty() {
                map.insert(key.to_owned(), v.trim().to_owned());
            }
        }
    }
    map
}

static SENSITIVE_QUERY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)([?&](?:access_token|sig|exp|token|key|apikey|api_key|auth|signature|x-amz-signature|x-amz-credential)=)[^&#]*")
        .expect("valid sensitive query regex")
});

static USERINFO_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(^[a-z][a-z0-9+.\-]*://)[^/@\s]+@").expect("valid userinfo regex")
});

/// Redact credentials (userinfo) and secret query parameters from URLs before logging.
pub fn safe_url(raw: &str) -> String {
    let no_creds = USERINFO_RE.replace(raw, "${1}[REDACTED]@");
    SENSITIVE_QUERY_RE
        .replace_all(&no_creds, "${1}[REDACTED]")
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_asyncpg_database_url() {
        assert_eq!(
            normalize_database_url("postgresql+asyncpg://u:p@host:5432/kwhale_test"),
            "postgresql://u:p@host:5432/kwhale_test"
        );
        assert_eq!(
            normalize_database_url("postgresql://u:p@host:5432/kwhale_test"),
            "postgresql://u:p@host:5432/kwhale_test"
        );
    }

    #[test]
    fn redacts_sensitive_query_parameters() {
        let raw = "https://cdn.example/track?access_token=abc&sig=deadbeef&exp=999&fmt=mp3";
        assert_eq!(
            safe_url(raw),
            "https://cdn.example/track?access_token=[REDACTED]&sig=[REDACTED]&exp=[REDACTED]&fmt=mp3"
        );
    }

    #[test]
    fn strict_secrets_fails_fast_on_defaults() {
        let empty = BTreeMap::new();
        let mut cfg = Settings::from_lookup(
            |k| match k {
                "APP_ENV" => Some("production".into()),
                _ => None,
            },
            &empty,
        )
        .unwrap();
        assert!(cfg.validate_security().is_err());

        cfg.jwt_secret = "real-jwt-secret".into();
        assert!(cfg.validate_security().is_err());

        cfg.accounts_enc_key = "real-enc-key".into();
        assert!(cfg.validate_security().is_ok());
    }
}
