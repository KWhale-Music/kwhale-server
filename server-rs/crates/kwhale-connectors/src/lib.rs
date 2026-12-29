//! Public connector contract, registry, and `connectors.d/` drop-in manifest definitions.

pub mod dash;
pub mod external;
pub mod httpcore;
pub mod providers;
pub mod source_accounts;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use kwhale_core::config::Settings;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::PgPool;
use thiserror::Error;

/// Quality tier constants matching `server/app/connectors/base.py`.
pub const TIER_LOCAL: i32 = 100;
pub const TIER_HIRES_FLAC: i32 = 95;
pub const TIER_FLAC: i32 = 85;
pub const TIER_MP3_320: i32 = 65;
pub const TIER_MP3_128: i32 = 50;
pub const TIER_AAC_128: i32 = 40;

#[derive(Debug, Error)]
pub enum ConnectorError {
    #[error("connector '{connector}' failed: {message}")]
    Upstream { connector: String, message: String },
    #[error("connector '{0}' is unavailable")]
    Unavailable(String),
    #[error("invalid connector manifest: {0}")]
    InvalidManifest(String),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrackMeta {
    pub connector: String,
    pub external_id: String,
    pub title: String,
    pub artists: Vec<String>,
    pub album: Option<String>,
    pub year: Option<i32>,
    pub duration_sec: Option<i32>,
    pub isrc: Option<String>,
    pub cover_url: Option<String>,
    pub track_number: Option<i32>,
    pub track_total: Option<i32>,
    pub disc_number: Option<i32>,
    pub disc_total: Option<i32>,
    pub genre: Option<String>,
    pub explicit: Option<bool>,
    pub quality_tier: i32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AlbumMeta {
    pub connector: String,
    pub external_id: String,
    pub title: String,
    pub artist_name: String,
    pub year: Option<i32>,
    pub track_count: Option<i32>,
    pub cover_url: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ArtistMeta {
    pub connector: String,
    pub external_id: String,
    pub name: String,
    pub cover_url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamInfo {
    pub url: String,
    pub mime: String,
    pub ext: Option<String>,
    pub bitrate_kbps: Option<i32>,
    pub transform: Option<String>,
    pub headers: BTreeMap<String, String>,
    pub segment_urls: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LyricsResult {
    pub lyrics: Option<String>,
    pub lrc: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AccountState {
    pub ok: bool,
    pub status: String,
    pub message: Option<String>,
    pub profile: Value,
    pub payload_updates: Value,
}

impl AccountState {
    pub fn err(status: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            ok: false,
            status: status.into(),
            message: Some(message.into()),
            profile: Value::Object(serde_json::Map::new()),
            payload_updates: Value::Object(serde_json::Map::new()),
        }
    }

    pub fn connected(profile: Value, payload_updates: Value) -> Self {
        Self {
            ok: true,
            status: source_accounts::S_CONNECTED.to_owned(),
            message: None,
            profile,
            payload_updates,
        }
    }
}

/// Stateful on-the-fly byte-stream decoder (e.g. Deezer `BF_CBC_STRIPE`).
pub trait StreamDecoder: Send {
    fn process(&mut self, chunk: &[u8]) -> Vec<u8>;
    fn finish(&mut self) -> Vec<u8> {
        Vec::new()
    }
}

/// Runtime dependencies injected into every compiled-in connector factory.
#[derive(Clone)]
pub struct ConnectorContext {
    pub pool: Option<PgPool>,
    pub settings: Arc<Settings>,
    pub httpcore: Arc<httpcore::HttpCore>,
}

impl ConnectorContext {
    pub fn new(
        pool: Option<PgPool>,
        settings: Arc<Settings>,
        httpcore: Arc<httpcore::HttpCore>,
    ) -> Self {
        Self {
            pool,
            settings,
            httpcore,
        }
    }

    pub fn without_db(settings: Arc<Settings>, httpcore: Arc<httpcore::HttpCore>) -> Self {
        Self::new(None, settings, httpcore)
    }

    pub async fn get_payload(&self, connector: &str) -> serde_json::Map<String, Value> {
        let Some(pool) = &self.pool else {
            return serde_json::Map::new();
        };
        source_accounts::get_payload(pool, &self.settings, connector)
            .await
            .ok()
            .flatten()
            .unwrap_or_default()
    }

    pub async fn update_payload(&self, connector: &str, updates: serde_json::Map<String, Value>) {
        let Some(pool) = &self.pool else {
            return;
        };
        if let Err(e) =
            source_accounts::update_payload(pool, &self.settings, connector, &updates).await
        {
            tracing::warn!(%connector, error = %e, "failed updating connector payload");
        }
    }

    pub async fn cache_get(&self, key: &str) -> Option<Value> {
        let pool = self.pool.as_ref()?;
        sqlx::query_scalar::<_, sqlx::types::Json<Value>>(
            "SELECT result_json FROM search_cache WHERE cache_key = $1 AND expires_at > NOW()",
        )
        .bind(key)
        .fetch_optional(pool)
        .await
        .ok()
        .flatten()
        .map(|j| j.0)
    }

    pub async fn cache_put(&self, key: &str, connector: &str, value: &Value, ttl_hours: i32) {
        let Some(pool) = &self.pool else {
            return;
        };
        let _ = sqlx::query(
            r#"
            INSERT INTO search_cache (cache_key, connector, result_json, expires_at)
            VALUES ($1, $2, $3, NOW() + make_interval(hours => $4))
            ON CONFLICT (cache_key) DO UPDATE
            SET connector = EXCLUDED.connector,
                result_json = EXCLUDED.result_json,
                expires_at = EXCLUDED.expires_at
            "#,
        )
        .bind(key)
        .bind(connector)
        .bind(sqlx::types::Json(value))
        .bind(ttl_hours.max(1))
        .execute(pool)
        .await;
    }
}

/// Core trait implemented by compiled-in adapters and `connectors.d/` drop-in bridges.
#[async_trait]
pub trait Connector: Send + Sync {
    fn name(&self) -> &str;

    async fn is_available(&self) -> bool {
        true
    }

    async fn search(&self, _query: &str, _limit: usize) -> Result<Vec<TrackMeta>, ConnectorError> {
        Ok(Vec::new())
    }

    async fn search_albums(
        &self,
        _query: &str,
        _limit: usize,
    ) -> Result<Vec<AlbumMeta>, ConnectorError> {
        Ok(Vec::new())
    }

    async fn search_artists(
        &self,
        _query: &str,
        _limit: usize,
    ) -> Result<Vec<ArtistMeta>, ConnectorError> {
        Ok(Vec::new())
    }

    async fn album_tracks(&self, _external_id: &str) -> Result<Vec<TrackMeta>, ConnectorError> {
        Ok(Vec::new())
    }

    async fn artist_albums(&self, _external_id: &str) -> Result<Vec<AlbumMeta>, ConnectorError> {
        Ok(Vec::new())
    }

    async fn artist_top_tracks(
        &self,
        _external_id: &str,
    ) -> Result<Vec<TrackMeta>, ConnectorError> {
        Ok(Vec::new())
    }

    async fn artist_all_tracks(
        &self,
        external_id: &str,
        limit: usize,
    ) -> Result<Vec<TrackMeta>, ConnectorError> {
        let mut items = self.artist_top_tracks(external_id).await?;
        items.truncate(limit);
        Ok(items)
    }

    async fn artist_all_albums(
        &self,
        external_id: &str,
        limit: usize,
    ) -> Result<Vec<AlbumMeta>, ConnectorError> {
        let mut items = self.artist_albums(external_id).await?;
        items.truncate(limit);
        Ok(items)
    }

    async fn resolve_stream(
        &self,
        _external_id: &str,
        _compat: bool,
    ) -> Result<Option<StreamInfo>, ConnectorError> {
        Ok(None)
    }

    async fn download(
        &self,
        _external_id: &str,
        _dest_dir: &Path,
    ) -> Result<Option<(PathBuf, String)>, ConnectorError> {
        Ok(None)
    }

    fn needs_assembly(&self, _info: &StreamInfo) -> bool {
        false
    }

    async fn assemble_stream(
        &self,
        _info: &StreamInfo,
        _dest: &Path,
    ) -> Result<(), ConnectorError> {
        Err(ConnectorError::Upstream {
            connector: self.name().to_owned(),
            message: "assemble_stream not implemented".into(),
        })
    }

    fn stream_decoder(
        &self,
        _info: &StreamInfo,
        _abs_offset: u64,
    ) -> Option<Box<dyn StreamDecoder>> {
        None
    }

    async fn fetch_lyrics(
        &self,
        _external_id: &str,
    ) -> Result<Option<LyricsResult>, ConnectorError> {
        Ok(None)
    }

    async fn keepalive(&self) -> Result<bool, ConnectorError> {
        Ok(true)
    }

    async fn connect(&self, _payload: Value) -> Result<AccountState, ConnectorError> {
        Ok(AccountState::default())
    }

    async fn check_account(&self) -> Result<AccountState, ConnectorError> {
        Ok(AccountState::default())
    }
}

/// Self-registration record submitted by built-in or private connector modules.
pub struct ConnectorFactory {
    pub name: &'static str,
    pub build: fn(&ConnectorContext) -> Arc<dyn Connector>,
}

inventory::collect!(ConnectorFactory);

/// Transport mode for runtime drop-in connectors placed under `connectors.d/*.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalTransport {
    StdioJsonRpc,
    HttpJson,
}

/// Manifest schema for runtime drop-in connectors loaded from `connectors.d/*.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalConnectorManifest {
    pub name: String,
    pub transport: ExternalTransport,
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub endpoint: Option<String>,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default)]
    pub override_builtin: bool,
}

fn default_timeout_secs() -> u64 {
    12
}

impl ExternalConnectorManifest {
    pub fn from_toml(src: &str) -> Result<Self, ConnectorError> {
        let manifest: Self =
            toml::from_str(src).map_err(|e| ConnectorError::InvalidManifest(e.to_string()))?;
        if manifest.name.trim().is_empty() {
            return Err(ConnectorError::InvalidManifest(
                "name must be non-empty".into(),
            ));
        }
        match manifest.transport {
            ExternalTransport::StdioJsonRpc if manifest.command.is_empty() => {
                return Err(ConnectorError::InvalidManifest(
                    "stdio_json_rpc requires non-empty command".into(),
                ));
            }
            ExternalTransport::HttpJson
                if manifest.endpoint.as_deref().unwrap_or("").is_empty() =>
            {
                return Err(ConnectorError::InvalidManifest(
                    "http_json requires non-empty endpoint".into(),
                ));
            }
            _ => {}
        }
        Ok(manifest)
    }
}

/// Runtime registry supporting compiled-in adapters, drop-in overrides, and runtime disabling.
#[derive(Default)]
pub struct ConnectorRegistry {
    connectors: BTreeMap<String, Arc<dyn Connector>>,
    disabled: BTreeSet<String>,
}

impl ConnectorRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a connector if the name is not already occupied.
    pub fn register(&mut self, connector: Arc<dyn Connector>) {
        let key = connector.name().to_ascii_lowercase();
        self.connectors.entry(key).or_insert(connector);
    }

    /// Register or replace an existing connector by name (used by `connectors.d/` overrides).
    pub fn override_connector(&mut self, connector: Arc<dyn Connector>) {
        let key = connector.name().to_ascii_lowercase();
        self.connectors.insert(key, connector);
    }

    pub fn disable(&mut self, name: &str) {
        self.disabled.insert(name.to_ascii_lowercase());
    }

    pub fn enable(&mut self, name: &str) {
        self.disabled.remove(&name.to_ascii_lowercase());
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Connector>> {
        let key = name.to_ascii_lowercase();
        if self.disabled.contains(&key) {
            return None;
        }
        self.connectors.get(&key).cloned()
    }

    pub fn active(&self) -> Vec<Arc<dyn Connector>> {
        self.connectors
            .iter()
            .filter(|(k, _)| !self.disabled.contains(*k))
            .map(|(_, c)| Arc::clone(c))
            .collect()
    }

    pub fn names(&self) -> Vec<String> {
        self.connectors.keys().cloned().collect()
    }

    pub fn load_inventory(&mut self, ctx: &ConnectorContext) {
        for factory in inventory::iter::<ConnectorFactory> {
            self.register((factory.build)(ctx));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubConnector {
        id: &'static str,
        label: &'static str,
    }

    #[async_trait]
    impl Connector for StubConnector {
        fn name(&self) -> &str {
            self.id
        }

        async fn search(
            &self,
            _query: &str,
            _limit: usize,
        ) -> Result<Vec<TrackMeta>, ConnectorError> {
            Ok(vec![TrackMeta {
                connector: self.id.to_owned(),
                external_id: self.label.to_owned(),
                title: "Test".to_owned(),
                ..TrackMeta::default()
            }])
        }
    }

    #[tokio::test]
    async fn registry_supports_register_override_and_disable() {
        let mut reg = ConnectorRegistry::new();
        reg.register(Arc::new(StubConnector {
            id: "demo",
            label: "builtin",
        }));
        assert_eq!(reg.names(), vec!["demo"]);
        assert_eq!(
            reg.get("demo").unwrap().search("x", 1).await.unwrap()[0].external_id,
            "builtin"
        );

        reg.override_connector(Arc::new(StubConnector {
            id: "demo",
            label: "dropin",
        }));
        assert_eq!(
            reg.get("demo").unwrap().search("x", 1).await.unwrap()[0].external_id,
            "dropin"
        );

        reg.disable("demo");
        assert!(reg.get("demo").is_none());
        assert!(reg.active().is_empty());

        reg.enable("demo");
        assert_eq!(reg.active().len(), 1);
    }

    #[test]
    fn external_manifest_validates_required_fields() {
        let ok = r#"
name = "custom"
transport = "stdio_json_rpc"
command = ["python3", "custom.py"]
enabled = true
override_builtin = true
"#;
        let parsed = ExternalConnectorManifest::from_toml(ok).unwrap();
        assert_eq!(parsed.name, "custom");
        assert_eq!(parsed.timeout_secs, 12);
        assert!(parsed.override_builtin);

        let bad = r#"
name = "broken"
transport = "http_json"
"#;
        assert!(ExternalConnectorManifest::from_toml(bad).is_err());
    }
}
