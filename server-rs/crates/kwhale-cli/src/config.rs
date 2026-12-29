//! Declarative `kwhale.toml` schema, secret generation, `.env` parsing, and validation.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, bail};
use rand::RngCore;
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use url::Url;

pub const DEFAULT_CONFIG_FILE: &str = "kwhale.toml";

/// Declarative single source of truth for KWhale v3 deployment and operations.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct KwhaleConfig {
    pub project: ProjectConfig,
    pub access: AccessConfig,
    pub admin: AdminConfig,
    pub secrets: SecretsConfig,
    pub database: DatabaseConfig,
    pub runtime: RuntimeConfig,
    pub library: LibraryConfig,
    pub sources: SourcesConfig,
    pub proxies: ProxiesConfig,
    pub external: ExternalConfig,
    pub replacement: ReplacementConfig,
    pub models: ModelsConfig,
    pub systemd: SystemdConfig,
    pub updates: UpdatesConfig,
    pub extra_env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ProjectConfig {
    pub name: String,
    pub stack: String,
    pub bind_host: String,
    pub api_port: u16,
    pub postgres_port: u16,
    pub compose_file: String,
    pub data_dir: String,
    pub backups_dir: String,
    pub local_connectors: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AccessConfig {
    pub mode: String,
    pub public_url: String,
    pub cors_origins: String,
    pub embed_edge_base_url: String,
    pub reverse_proxy_container: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AdminConfig {
    pub username: String,
    pub email: String,
    pub display_name: String,
    pub password: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SecretsConfig {
    pub jwt_secret: String,
    pub accounts_enc_key: String,
    pub postgres_password: String,
    pub slskd_api_key: String,
    pub slskd_web_username: String,
    pub slskd_web_password: String,
    pub strict_secrets: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct DatabaseConfig {
    pub user: String,
    pub name: String,
    pub pg_image: String,
    pub pool_size: u32,
    pub max_overflow: u32,
    pub indexer_pool_size: u32,
    pub downloader_pool_size: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct RuntimeConfig {
    pub container_engine: String,
    pub api_mem_limit: String,
    pub downloader_mem_limit: String,
    pub dsp_mem_limit: String,
    pub indexer_mem_limit: String,
    pub slskd_mem_limit: String,
    pub replacement_mem_limit: String,
    pub replacement_memswap_limit: String,
    pub replacement_cpus: String,
    pub pip_proxy: String,
    pub bun_all_proxy: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LibraryConfig {
    pub ephemeral_ttl_days: i64,
    pub unlike_grace_days: i64,
    pub events_retention_days: i64,
    pub stream_cache_max_mb: u64,
    pub stream_cache_ttl_hours: f64,
    pub share_link_ttl_days: i64,
    pub dropbox_stable_seconds: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SourcesConfig {
    pub icm_partner_key: String,
    pub icm_base_url: String,
    pub icm_region: String,
    pub icm_fallback_region: String,
    pub icm_quality: String,
    pub icm_keepalive_hours: u64,
    pub yandex_music_token: String,
    pub soundcloud_client_id: String,
    pub musicapi_client_id: String,
    pub acoustid_client: String,
    pub disabled: Vec<String>,
    pub connectors_dir: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ProxiesConfig {
    pub enabled: bool,
    pub default: String,
    pub vpn_proxy: String,
    pub shazam_proxy: String,
    pub per_source: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ExternalConfig {
    pub giga_embeddings_url: String,
    pub giga_embeddings_timeout: f64,
    pub deepseek_api_key: String,
    pub deepseek_base_url: String,
    pub deepseek_model: String,
    pub deepseek_timeout: f64,
    pub external_slskd_url: String,
    pub proxy_health_urls: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ReplacementConfig {
    pub enabled: bool,
    pub mode: String,
    pub manage_slskd: bool,
    pub slsk_username: String,
    pub slsk_password: String,
    pub slsk_listen_port: u16,
    pub slsk_http_port: u16,
    pub night_enabled: bool,
    pub night_start_hour: u32,
    pub night_end_hour: u32,
    pub night_utc_offset_hours: f64,
    pub quality_night_limit: usize,
    pub min_host_avail_mb: u64,
    pub min_cgroup_ram_mb: u64,
    pub gigaam_threads: usize,
    pub gigaam_batch_size: usize,
    pub tcpp_image: String,
    pub tcpp_device_index: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ModelsConfig {
    pub dir: String,
    pub profile: String,
    pub quant: String,
    pub mirror_url: String,
    pub offline: bool,
    pub selected_model: String,
    pub custom: Vec<CustomModelSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CustomModelSpec {
    pub id: String,
    pub filename: String,
    pub quant: String,
    pub url: String,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub approx_size_mb: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SystemdConfig {
    pub enabled: bool,
    pub backup_schedule: String,
    pub health_schedule: String,
    pub update_schedule: String,
    pub sync_slskd_share_schedule: String,
    pub backup_retention_days: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct UpdatesConfig {
    pub enabled: bool,
    /// `"image"` pulls prebuilt GHCR images; `"source"` checks out git tags and builds locally.
    pub mode: String,
    /// `"stable"` ignores prereleases; `"beta"` includes prereleases (`vX.Y.Z-beta.N`).
    pub channel: String,
    pub server_repo: String,
    pub image_registry: String,
    pub image_tag: String,
    pub apk_repo: String,
    pub apk_enabled: bool,
    pub apk_channel: String,
    pub github_token_env: String,
}

impl Default for ProjectConfig {
    fn default() -> Self {
        Self {
            name: "kwhale".to_owned(),
            stack: "rust".to_owned(),
            bind_host: "127.0.0.1".to_owned(),
            api_port: 19002,
            postgres_port: 5434,
            compose_file: "docker-compose.generated.yml".to_owned(),
            data_dir: "./data".to_owned(),
            backups_dir: "./backups".to_owned(),
            local_connectors: false,
        }
    }
}

impl Default for AccessConfig {
    fn default() -> Self {
        Self {
            mode: "localhost".to_owned(),
            public_url: "http://127.0.0.1:19002".to_owned(),
            cors_origins: "*".to_owned(),
            embed_edge_base_url: String::new(),
            reverse_proxy_container: "caddy".to_owned(),
        }
    }
}

impl Default for AdminConfig {
    fn default() -> Self {
        Self {
            username: "admin".to_owned(),
            email: "admin@example.com".to_owned(),
            display_name: "admin".to_owned(),
            password: String::new(),
        }
    }
}

impl Default for SecretsConfig {
    fn default() -> Self {
        Self {
            jwt_secret: String::new(),
            accounts_enc_key: String::new(),
            postgres_password: String::new(),
            slskd_api_key: String::new(),
            slskd_web_username: "admin".to_owned(),
            slskd_web_password: String::new(),
            strict_secrets: true,
        }
    }
}

impl Default for DatabaseConfig {
    fn default() -> Self {
        Self {
            user: "kwhale".to_owned(),
            name: "kwhale".to_owned(),
            pg_image: "pgvector/pgvector:pg16".to_owned(),
            pool_size: 20,
            max_overflow: 10,
            indexer_pool_size: 3,
            downloader_pool_size: 3,
        }
    }
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            container_engine: "auto".to_owned(),
            api_mem_limit: "2g".to_owned(),
            downloader_mem_limit: "1g".to_owned(),
            dsp_mem_limit: "1g".to_owned(),
            indexer_mem_limit: "512m".to_owned(),
            slskd_mem_limit: "512m".to_owned(),
            replacement_mem_limit: "2000m".to_owned(),
            replacement_memswap_limit: "2500m".to_owned(),
            replacement_cpus: "3.0".to_owned(),
            pip_proxy: String::new(),
            bun_all_proxy: String::new(),
        }
    }
}

impl Default for LibraryConfig {
    fn default() -> Self {
        Self {
            ephemeral_ttl_days: 14,
            unlike_grace_days: 14,
            events_retention_days: 180,
            stream_cache_max_mb: 200,
            stream_cache_ttl_hours: 2.0,
            share_link_ttl_days: 7,
            dropbox_stable_seconds: 30,
        }
    }
}

impl Default for SourcesConfig {
    fn default() -> Self {
        Self {
            icm_partner_key: String::new(),
            icm_base_url: "https://byicloud.online".to_owned(),
            icm_region: "us".to_owned(),
            icm_fallback_region: "ru".to_owned(),
            icm_quality: "256K".to_owned(),
            icm_keepalive_hours: 24,
            yandex_music_token: String::new(),
            soundcloud_client_id: String::new(),
            musicapi_client_id: String::new(),
            acoustid_client: "v8pQ6oyB".to_owned(),
            disabled: Vec::new(),
            connectors_dir: "./data/connectors.d".to_owned(),
        }
    }
}

impl Default for ExternalConfig {
    fn default() -> Self {
        Self {
            giga_embeddings_url: String::new(),
            giga_embeddings_timeout: 30.0,
            deepseek_api_key: String::new(),
            deepseek_base_url: "https://api.deepseek.com".to_owned(),
            deepseek_model: "deepseek-chat".to_owned(),
            deepseek_timeout: 45.0,
            external_slskd_url: String::new(),
            proxy_health_urls: Vec::new(),
        }
    }
}

impl Default for ReplacementConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: "shadow".to_owned(),
            manage_slskd: true,
            slsk_username: String::new(),
            slsk_password: String::new(),
            slsk_listen_port: 2234,
            slsk_http_port: 5030,
            night_enabled: true,
            night_start_hour: 22,
            night_end_hour: 0,
            night_utc_offset_hours: 3.0,
            quality_night_limit: 40,
            min_host_avail_mb: 1500,
            min_cgroup_ram_mb: 1200,
            gigaam_threads: 3,
            gigaam_batch_size: 4,
            tcpp_image: "tcpp_empty".to_owned(),
            tcpp_device_index: 0,
        }
    }
}

impl Default for ModelsConfig {
    fn default() -> Self {
        Self {
            dir: "./data/replacement-cache/models/tcpp".to_owned(),
            profile: "auto".to_owned(),
            quant: "auto".to_owned(),
            mirror_url: String::new(),
            offline: false,
            selected_model: String::new(),
            custom: Vec::new(),
        }
    }
}

impl Default for SystemdConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            backup_schedule: "*-*-* 03:30:00".to_owned(),
            health_schedule: "*:0/5".to_owned(),
            update_schedule: "hourly".to_owned(),
            sync_slskd_share_schedule: "*-*-* 04:15:00".to_owned(),
            backup_retention_days: 14,
        }
    }
}

impl Default for UpdatesConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: "image".to_owned(),
            channel: "stable".to_owned(),
            server_repo: "KWhale-Music/kwhale-server".to_owned(),
            image_registry: "ghcr.io/kwhale-music".to_owned(),
            image_tag: "latest".to_owned(),
            apk_repo: "KWhale-Music/kwhale-android".to_owned(),
            apk_enabled: true,
            apk_channel: "stable".to_owned(),
            github_token_env: "GITHUB_TOKEN".to_owned(),
        }
    }
}

/// Generate a cryptographically secure lowercase hex string containing `byte_len` random bytes.
pub fn generate_hex_secret(byte_len: usize) -> String {
    let mut buf = vec![0u8; byte_len];
    OsRng.fill_bytes(&mut buf);
    hex::encode(buf)
}

/// Check whether a secret value is empty or an unreplaced template placeholder.
pub fn is_placeholder_secret(val: &str) -> bool {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    lower == "change_me"
        || lower == "dev-secret-change-me"
        || lower.starts_with("generate_random_")
        || lower == "changeme"
        || lower == "replace_me"
}

impl KwhaleConfig {
    /// Create a default config populated with fresh cryptographic secrets.
    pub fn new_with_generated_secrets() -> Self {
        let mut cfg = Self::default();
        cfg.admin.password = generate_hex_secret(16);
        cfg.secrets.jwt_secret = generate_hex_secret(32);
        cfg.secrets.accounts_enc_key = generate_hex_secret(32);
        cfg.secrets.postgres_password = generate_hex_secret(16);
        cfg.secrets.slskd_api_key = generate_hex_secret(24);
        cfg.secrets.slskd_web_password = generate_hex_secret(16);
        cfg
    }

    /// Load and validate `kwhale.toml` from `path`.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config file {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML in {}", path.display()))?;
        Ok(cfg)
    }

    /// Serialize to pretty TOML and write atomically with mode `0600`.
    pub fn save_0600(&self, path: &Path) -> Result<()> {
        let body = toml::to_string_pretty(self).context("failed to serialize kwhale.toml")?;
        write_file_atomic(path, &body, true)
    }

    /// Validate all structural, enum, port, URL, and secret invariants.
    pub fn validate(&self) -> Result<()> {
        if self.project.name.trim().is_empty() {
            bail!("project.name must not be empty");
        }
        if !matches!(self.project.stack.as_str(), "rust" | "python") {
            bail!(
                "invalid project.stack='{}' (expected 'rust' or 'python')",
                self.project.stack
            );
        }
        if self.project.api_port == 0 {
            bail!("project.api_port must be in 1..=65535");
        }
        if self.project.postgres_port == 0 {
            bail!("project.postgres_port must be in 1..=65535");
        }

        if !matches!(self.access.mode.as_str(), "localhost" | "domain") {
            bail!(
                "invalid access.mode='{}' (expected 'localhost' or 'domain')",
                self.access.mode
            );
        }
        if !self.access.public_url.trim().is_empty() {
            validate_http_url("access.public_url", &self.access.public_url)?;
        }
        if self.access.mode == "domain" && self.access.public_url.trim().is_empty() {
            bail!("access.public_url is required when access.mode='domain'");
        }
        if !self.access.embed_edge_base_url.trim().is_empty() {
            validate_http_url(
                "access.embed_edge_base_url",
                &self.access.embed_edge_base_url,
            )?;
        }

        if !matches!(
            self.runtime.container_engine.as_str(),
            "auto" | "docker" | "podman"
        ) {
            bail!(
                "invalid runtime.container_engine='{}' (expected 'auto', 'docker', or 'podman')",
                self.runtime.container_engine
            );
        }

        if !matches!(self.replacement.mode.as_str(), "shadow" | "prod") {
            bail!(
                "invalid replacement.mode='{}' (expected 'shadow' or 'prod')",
                self.replacement.mode
            );
        }
        if self.replacement.night_start_hour >= 24 {
            bail!("replacement.night_start_hour must be in 0..=23");
        }
        if self.replacement.night_end_hour >= 24 {
            bail!("replacement.night_end_hour must be in 0..=23");
        }

        if !matches!(
            self.models.profile.as_str(),
            "auto" | "vulkan-legacy-mesa22" | "vulkan-modern" | "cpu-avx-vnni" | "cpu-fp32"
        ) {
            bail!(
                "invalid models.profile='{}' (expected auto|vulkan-legacy-mesa22|vulkan-modern|cpu-avx-vnni|cpu-fp32)",
                self.models.profile
            );
        }
        if !matches!(self.models.quant.as_str(), "auto" | "f16" | "q8_0") {
            bail!(
                "invalid models.quant='{}' (expected auto|f16|q8_0)",
                self.models.quant
            );
        }
        if !self.models.mirror_url.trim().is_empty() {
            validate_http_url("models.mirror_url", &self.models.mirror_url)?;
        }

        if !self.external.giga_embeddings_url.trim().is_empty() {
            validate_http_url(
                "external.giga_embeddings_url",
                &self.external.giga_embeddings_url,
            )?;
        }
        if !self.external.deepseek_base_url.trim().is_empty() {
            validate_http_url(
                "external.deepseek_base_url",
                &self.external.deepseek_base_url,
            )?;
        }
        if !self.external.external_slskd_url.trim().is_empty() {
            validate_http_url(
                "external.external_slskd_url",
                &self.external.external_slskd_url,
            )?;
        }
        for (i, u) in self.external.proxy_health_urls.iter().enumerate() {
            if !u.trim().is_empty() {
                validate_http_url(&format!("external.proxy_health_urls[{i}]"), u)?;
            }
        }
        if !self.proxies.default.trim().is_empty() && self.proxies.default.trim() != "direct" {
            validate_proxy_url("proxies.default", &self.proxies.default)?;
        }
        if !self.proxies.vpn_proxy.trim().is_empty() && self.proxies.vpn_proxy.trim() != "direct" {
            validate_proxy_url("proxies.vpn_proxy", &self.proxies.vpn_proxy)?;
        }
        if !self.proxies.shazam_proxy.trim().is_empty()
            && self.proxies.shazam_proxy.trim() != "direct"
        {
            validate_proxy_url("proxies.shazam_proxy", &self.proxies.shazam_proxy)?;
        }
        for (src, val) in &self.proxies.per_source {
            let trimmed = val.trim();
            if !trimmed.is_empty() && trimmed != "direct" {
                validate_proxy_url(&format!("proxies.per_source.{src}"), trimmed)?;
            }
        }

        if !matches!(self.updates.mode.as_str(), "image" | "source") {
            bail!(
                "invalid updates.mode='{}' (expected 'image' or 'source')",
                self.updates.mode
            );
        }
        if !matches!(self.updates.channel.as_str(), "stable" | "beta") {
            bail!(
                "invalid updates.channel='{}' (expected 'stable' or 'beta')",
                self.updates.channel
            );
        }
        if !matches!(self.updates.apk_channel.as_str(), "stable" | "beta") {
            bail!(
                "invalid updates.apk_channel='{}' (expected 'stable' or 'beta')",
                self.updates.apk_channel
            );
        }
        validate_repo_slug("updates.server_repo", &self.updates.server_repo)?;
        validate_repo_slug("updates.apk_repo", &self.updates.apk_repo)?;

        // Secret invariants
        if is_placeholder_secret(&self.secrets.jwt_secret) {
            bail!("secrets.jwt_secret is missing or uses a placeholder");
        }
        if self.secrets.jwt_secret.len() < 32 {
            bail!("secrets.jwt_secret must be at least 32 characters");
        }
        if is_placeholder_secret(&self.secrets.accounts_enc_key) {
            bail!("secrets.accounts_enc_key is missing or uses a placeholder");
        }
        if self.secrets.accounts_enc_key.len() < 32 {
            bail!("secrets.accounts_enc_key must be at least 32 characters");
        }
        if is_placeholder_secret(&self.secrets.postgres_password) {
            bail!("secrets.postgres_password is missing or uses a placeholder");
        }
        if is_placeholder_secret(&self.admin.password) {
            bail!("admin.password is missing or uses a placeholder");
        }
        if self.replacement.enabled
            && self.replacement.manage_slskd
            && self.external.external_slskd_url.trim().is_empty()
            && is_placeholder_secret(&self.secrets.slskd_api_key)
        {
            bail!(
                "secrets.slskd_api_key is required when replacement with managed slskd is enabled"
            );
        }

        Ok(())
    }

    /// Resolve effective API health base URL (`http://127.0.0.1:<port>` when bind host is wildcard).
    pub fn local_api_base_url(&self) -> String {
        let host = match self.project.bind_host.trim() {
            "" | "0.0.0.0" | "::" => "127.0.0.1",
            other => other,
        };
        format!("http://{host}:{}", self.project.api_port)
    }

    /// Resolve effective `slskd` API base URL (external if set, else localhost managed port).
    pub fn effective_slskd_url(&self) -> String {
        let ext = self.external.external_slskd_url.trim();
        if !ext.is_empty() {
            return ext.trim_end_matches('/').to_owned();
        }
        format!(
            "http://127.0.0.1:{}/api/v0",
            self.replacement.slsk_http_port
        )
    }

    /// Whether managed `slskd` should be included in the generated compose file.
    pub fn manages_slskd_container(&self) -> bool {
        self.replacement.enabled
            && self.replacement.manage_slskd
            && self.external.external_slskd_url.trim().is_empty()
    }
}

fn validate_repo_slug(field: &str, raw: &str) -> Result<()> {
    let trimmed = raw.trim();
    let Some((owner, repo)) = trimmed.split_once('/') else {
        bail!("invalid {field}='{raw}' (expected 'owner/repo')");
    };
    if owner.is_empty()
        || repo.is_empty()
        || repo.contains('/')
        || owner.contains(char::is_whitespace)
        || repo.contains(char::is_whitespace)
    {
        bail!("invalid {field}='{raw}' (expected 'owner/repo')");
    }
    Ok(())
}

fn validate_http_url(field: &str, raw: &str) -> Result<()> {
    let parsed = Url::parse(raw).with_context(|| format!("invalid URL in {field}"))?;
    match parsed.scheme() {
        "http" | "https" => Ok(()),
        other => bail!("unsupported URL scheme '{other}' in {field} (expected http or https)"),
    }
}

fn validate_proxy_url(field: &str, raw: &str) -> Result<()> {
    let parsed = Url::parse(raw).with_context(|| format!("invalid proxy URL in {field}"))?;
    match parsed.scheme() {
        "http" | "https" | "socks5" | "socks5h" | "socks4" => Ok(()),
        other => bail!(
            "unsupported proxy scheme '{other}' in {field} (expected http/https/socks5/socks5h/socks4)"
        ),
    }
}

/// Redact userinfo and sensitive query params from URLs for safe terminal/JSON output.
pub fn redact_url(raw: &str) -> String {
    let Ok(mut parsed) = Url::parse(raw) else {
        return raw.to_owned();
    };
    if !parsed.username().is_empty() {
        let _ = parsed.set_username("***");
    }
    if parsed.password().is_some() {
        let _ = parsed.set_password(Some("***"));
    }
    if let Some(q) = parsed.query() {
        let redacted: Vec<String> = q
            .split('&')
            .map(|pair| {
                if let Some((k, _)) = pair.split_once('=') {
                    let lk = k.to_ascii_lowercase();
                    if matches!(
                        lk.as_str(),
                        "token" | "key" | "api_key" | "apikey" | "access_token" | "sig" | "auth"
                    ) {
                        format!("{k}=[REDACTED]")
                    } else {
                        pair.to_owned()
                    }
                } else {
                    pair.to_owned()
                }
            })
            .collect();
        parsed.set_query(Some(&redacted.join("&")));
    }
    parsed.into()
}

/// Parse a `.env` file preserving order and stripping comments, optional `export `, and outer quotes.
pub fn parse_dotenv(content: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in content.lines() {
        let mut trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("export ") {
            trimmed = rest.trim();
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() {
            continue;
        }
        let val = v.trim();
        let unquoted = if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
            || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
        {
            &val[1..val.len() - 1]
        } else {
            val
        };
        map.insert(key.to_owned(), unquoted.to_owned());
    }
    map
}

/// Atomically write `content` to `path` via a sibling temp file, enforcing `0600` when `secret` is true.
pub fn write_file_atomic(path: &Path, content: &str, secret: bool) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_owned());
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));

    let write_res = (|| -> Result<()> {
        let mut opts = OpenOptions::new();
        opts.create(true).truncate(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(if secret { 0o600 } else { 0o644 });
        }
        let mut file = opts
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = if secret { 0o600 } else { 0o644 };
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(mode))?;
        }
        file.write_all(content.as_bytes())
            .with_context(|| format!("failed to write {}", tmp_path.display()))?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)
            .with_context(|| format!("failed to rename temp file to {}", path.display()))?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Return Unix permission mode bits (lower 12 bits) for a file, if available.
pub fn file_mode(path: &Path) -> Option<u32> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .ok()
            .map(|m| m.permissions().mode() & 0o777)
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_config_validates_and_roundtrips_toml() {
        let cfg = KwhaleConfig::new_with_generated_secrets();
        cfg.validate().expect("generated config must validate");
        assert!(cfg.secrets.jwt_secret.len() >= 64);
        assert!(cfg.secrets.accounts_enc_key.len() >= 64);

        let serialized = toml::to_string_pretty(&cfg).unwrap();
        let parsed: KwhaleConfig = toml::from_str(&serialized).unwrap();
        assert_eq!(cfg, parsed);
    }

    #[test]
    fn rejects_placeholder_and_short_secrets() {
        let mut cfg = KwhaleConfig::new_with_generated_secrets();
        cfg.secrets.jwt_secret = "change_me".into();
        assert!(cfg.validate().is_err());

        cfg.secrets.jwt_secret = "short".into();
        assert!(cfg.validate().is_err());

        cfg.secrets.jwt_secret = generate_hex_secret(32);
        cfg.models.profile = "bogus".into();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn redacts_proxy_credentials_and_query_tokens() {
        assert_eq!(
            redact_url("socks5h://user:secret@proxy.example:2080?token=abc&keep=1"),
            "socks5h://***:***@proxy.example:2080?token=[REDACTED]&keep=1"
        );
    }

    #[test]
    fn parses_dotenv_with_exports_quotes_and_comments() {
        let raw = "\
# comment
export JWT_SECRET=\"abc123\"
EMPTY=
SINGLE='hello world'
PLAIN = 42
";
        let map = parse_dotenv(raw);
        assert_eq!(map.get("JWT_SECRET").map(String::as_str), Some("abc123"));
        assert_eq!(map.get("EMPTY").map(String::as_str), Some(""));
        assert_eq!(map.get("SINGLE").map(String::as_str), Some("hello world"));
        assert_eq!(map.get("PLAIN").map(String::as_str), Some("42"));
    }
}
