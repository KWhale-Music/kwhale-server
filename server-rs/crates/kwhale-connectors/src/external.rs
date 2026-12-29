//! Runtime drop-in connector loader for `connectors.d/*.toml` (Q3/Q8).
//!
//! Supports `stdio_json_rpc` (executable script/binary speaking one-line JSON-RPC)
//! and `http_json` (POST JSON to a local endpoint). Can add new connectors or
//! override built-ins by `name` with a simple server restart (no recompilation).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::process::Command;

use crate::{
    AccountState, AlbumMeta, ArtistMeta, Connector, ConnectorError, ConnectorRegistry,
    ExternalConnectorManifest, ExternalTransport, StreamInfo, TrackMeta,
};

const MAX_STDIO_LINE_BYTES: u64 = 4 * 1024 * 1024;

fn validate_endpoint_url(raw: &str) -> Result<(), ConnectorError> {
    let parsed = url::Url::parse(raw).map_err(|e| {
        ConnectorError::InvalidManifest(format!("invalid endpoint URL '{raw}': {e}"))
    })?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(ConnectorError::InvalidManifest(format!(
            "unsupported endpoint scheme '{}'",
            parsed.scheme()
        )));
    }
    let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
    if host.is_empty() || host == "169.254.169.254" || host == "metadata.google.internal" {
        return Err(ConnectorError::InvalidManifest(format!(
            "blocked endpoint host '{host}'"
        )));
    }
    Ok(())
}

pub struct ExternalConnector {
    manifest: ExternalConnectorManifest,
    base_dir: PathBuf,
    http: reqwest::Client,
    proxy: Option<String>,
}

impl ExternalConnector {
    pub fn new(
        manifest: ExternalConnectorManifest,
        base_dir: PathBuf,
        http: reqwest::Client,
    ) -> Self {
        Self::new_with_proxy(manifest, base_dir, http, None)
    }

    pub fn new_with_proxy(
        mut manifest: ExternalConnectorManifest,
        base_dir: PathBuf,
        http: reqwest::Client,
        proxy: Option<String>,
    ) -> Self {
        manifest.name = manifest.name.trim().to_ascii_lowercase();
        Self {
            manifest,
            base_dir,
            http,
            proxy,
        }
    }

    async fn call<T: DeserializeOwned>(
        &self,
        method: &str,
        params: Value,
    ) -> Result<T, ConnectorError> {
        let timeout = Duration::from_secs(self.manifest.timeout_secs.max(1));
        let raw_result = match self.manifest.transport {
            ExternalTransport::StdioJsonRpc => self.call_stdio(method, params, timeout).await?,
            ExternalTransport::HttpJson => self.call_http(method, params, timeout).await?,
        };
        serde_json::from_value(raw_result).map_err(|e| ConnectorError::Upstream {
            connector: self.manifest.name.clone(),
            message: format!("invalid JSON result for '{method}': {e}"),
        })
    }

    async fn call_stdio(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, ConnectorError> {
        let (prog, args) = self
            .manifest
            .command
            .split_first()
            .ok_or_else(|| ConnectorError::InvalidManifest("empty command".into()))?;
        let mut cmd = Command::new(prog);
        cmd.args(args)
            .current_dir(&self.base_dir)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        for key in ["PATH", "HOME", "LANG", "LC_ALL", "TZ"] {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }
        if let Some(px) = self.proxy.as_deref().filter(|s| !s.is_empty()) {
            cmd.env("HTTP_PROXY", px)
                .env("HTTPS_PROXY", px)
                .env("ALL_PROXY", px);
        }
        let mut child = cmd.spawn().map_err(|e| ConnectorError::Upstream {
            connector: self.manifest.name.clone(),
            message: format!("failed to spawn '{prog}': {e}"),
        })?;

        let req_id: u64 = 1;
        let req_line = format!(
            "{}\n",
            serde_json::to_string(&json!({
                "id": req_id,
                "method": method,
                "params": params,
            }))
            .unwrap()
        );

        let fut = async {
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(req_line.as_bytes()).await.map_err(|e| {
                    ConnectorError::Upstream {
                        connector: self.manifest.name.clone(),
                        message: format!("stdin write failed: {e}"),
                    }
                })?;
                stdin.shutdown().await.ok();
            }
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| ConnectorError::Upstream {
                    connector: self.manifest.name.clone(),
                    message: "missing stdout pipe".into(),
                })?;
            let mut reader = BufReader::new(stdout.take(MAX_STDIO_LINE_BYTES + 1));
            let mut line = String::new();
            let read_n =
                reader
                    .read_line(&mut line)
                    .await
                    .map_err(|e| ConnectorError::Upstream {
                        connector: self.manifest.name.clone(),
                        message: format!("stdout read failed: {e}"),
                    })?;
            if read_n as u64 > MAX_STDIO_LINE_BYTES {
                let _ = child.start_kill();
                return Err(ConnectorError::Upstream {
                    connector: self.manifest.name.clone(),
                    message: "stdio response exceeded 4 MiB limit".into(),
                });
            }
            let _ = child.wait().await;
            Ok::<String, ConnectorError>(line)
        };

        let line = tokio::time::timeout(timeout, fut).await.map_err(|_| {
            let _ = child.start_kill();
            ConnectorError::Upstream {
                connector: self.manifest.name.clone(),
                message: format!("stdio call '{method}' timed out"),
            }
        })??;

        let resp: Value =
            serde_json::from_str(line.trim()).map_err(|e| ConnectorError::Upstream {
                connector: self.manifest.name.clone(),
                message: format!("invalid JSON-RPC line: {e}"),
            })?;
        if let Some(resp_id) = resp.get("id")
            && resp_id.as_u64() != Some(req_id)
        {
            return Err(ConnectorError::Upstream {
                connector: self.manifest.name.clone(),
                message: format!("mismatched JSON-RPC id: expected {req_id}, got {resp_id}"),
            });
        }
        if let Some(err) = resp.get("error").filter(|v| !v.is_null()) {
            return Err(ConnectorError::Upstream {
                connector: self.manifest.name.clone(),
                message: err.to_string(),
            });
        }
        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
    }

    async fn call_http(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, ConnectorError> {
        let endpoint = self
            .manifest
            .endpoint
            .as_deref()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ConnectorError::InvalidManifest("missing endpoint".into()))?;
        validate_endpoint_url(endpoint)?;
        let resp = self
            .http
            .post(endpoint)
            .timeout(timeout)
            .json(&json!({ "method": method, "params": params }))
            .send()
            .await
            .map_err(|e| ConnectorError::Upstream {
                connector: self.manifest.name.clone(),
                message: format!("http call '{method}' failed: {e}"),
            })?;
        if !resp.status().is_success() {
            return Err(ConnectorError::Upstream {
                connector: self.manifest.name.clone(),
                message: format!("http status {}", resp.status()),
            });
        }
        let body: Value = resp.json().await.map_err(|e| ConnectorError::Upstream {
            connector: self.manifest.name.clone(),
            message: format!("invalid JSON body: {e}"),
        })?;
        if let Some(err) = body.get("error").filter(|v| !v.is_null()) {
            return Err(ConnectorError::Upstream {
                connector: self.manifest.name.clone(),
                message: err.to_string(),
            });
        }
        Ok(body.get("result").cloned().unwrap_or(body))
    }
}

#[async_trait]
impl Connector for ExternalConnector {
    fn name(&self) -> &str {
        &self.manifest.name
    }

    async fn is_available(&self) -> bool {
        self.manifest.enabled
    }

    async fn search(&self, query: &str, limit: usize) -> Result<Vec<TrackMeta>, ConnectorError> {
        self.call("search", json!({ "query": query, "limit": limit }))
            .await
    }

    async fn search_albums(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<AlbumMeta>, ConnectorError> {
        self.call("search_albums", json!({ "query": query, "limit": limit }))
            .await
    }

    async fn search_artists(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<ArtistMeta>, ConnectorError> {
        self.call("search_artists", json!({ "query": query, "limit": limit }))
            .await
    }

    async fn album_tracks(&self, external_id: &str) -> Result<Vec<TrackMeta>, ConnectorError> {
        self.call("album_tracks", json!({ "external_id": external_id }))
            .await
    }

    async fn artist_albums(&self, external_id: &str) -> Result<Vec<AlbumMeta>, ConnectorError> {
        self.call("artist_albums", json!({ "external_id": external_id }))
            .await
    }

    async fn artist_top_tracks(&self, external_id: &str) -> Result<Vec<TrackMeta>, ConnectorError> {
        self.call("artist_top_tracks", json!({ "external_id": external_id }))
            .await
    }

    async fn resolve_stream(
        &self,
        external_id: &str,
        compat: bool,
    ) -> Result<Option<StreamInfo>, ConnectorError> {
        self.call(
            "resolve_stream",
            json!({ "external_id": external_id, "compat": compat }),
        )
        .await
    }

    async fn download(
        &self,
        external_id: &str,
        dest_dir: &Path,
    ) -> Result<Option<(PathBuf, String)>, ConnectorError> {
        self.call(
            "download",
            json!({ "external_id": external_id, "dest": dest_dir }),
        )
        .await
    }

    async fn connect(&self, payload: Value) -> Result<AccountState, ConnectorError> {
        self.call("connect", payload).await
    }

    async fn check_account(&self) -> Result<AccountState, ConnectorError> {
        self.call("check_account", json!({})).await
    }
}

/// Scan `dir/*.toml`, loading enabled external connectors and optionally overriding built-ins.
pub fn load_external_connectors(
    dir: &Path,
    registry: &mut ConnectorRegistry,
    http: reqwest::Client,
) -> Vec<String> {
    let mut loaded = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return loaded;
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "toml"))
        .collect();
    paths.sort();

    for path in paths {
        let Ok(raw) = fs::read_to_string(&path) else {
            tracing::warn!(path = %path.display(), "failed to read external connector manifest");
            continue;
        };
        let manifest = match ExternalConnectorManifest::from_toml(&raw) {
            Ok(m) => m,
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "invalid external connector manifest");
                continue;
            }
        };
        if !manifest.enabled {
            tracing::info!(name = %manifest.name, "skipping disabled external connector");
            continue;
        }
        if manifest.transport == ExternalTransport::HttpJson
            && let Some(ep) = manifest.endpoint.as_deref()
            && let Err(e) = validate_endpoint_url(ep)
        {
            tracing::warn!(path = %path.display(), error = %e, "skipping external connector with unsafe endpoint");
            continue;
        }
        let name = manifest.name.trim().to_ascii_lowercase();
        let override_builtin = manifest.override_builtin;
        if !override_builtin && registry.get(&name).is_some() {
            tracing::warn!(name = %name, path = %path.display(), "skipping colliding external connector (override_builtin=false)");
            continue;
        }
        let conn = Arc::new(ExternalConnector::new(
            manifest,
            dir.to_path_buf(),
            http.clone(),
        ));
        if override_builtin {
            registry.override_connector(conn);
        } else {
            registry.register(conn);
        }
        if !loaded.contains(&name) {
            loaded.push(name);
        }
    }
    loaded
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt as _;

    struct BuiltinStub;

    #[async_trait]
    impl Connector for BuiltinStub {
        fn name(&self) -> &str {
            "myext"
        }

        async fn search(&self, _q: &str, _l: usize) -> Result<Vec<TrackMeta>, ConnectorError> {
            Ok(vec![TrackMeta {
                connector: "myext".to_owned(),
                external_id: "builtin-1".to_owned(),
                title: "Builtin".to_owned(),
                ..Default::default()
            }])
        }
    }

    #[tokio::test]
    async fn hot_add_and_override_via_stdio_json_rpc() {
        let dir = std::env::temp_dir().join(format!("kwhale-ext-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let script = dir.join("plug.sh");
        fs::write(
            &script,
            "#!/bin/sh\nread _line\necho '{\"id\":1,\"result\":[{\"connector\":\"myext\",\"external_id\":\"dropin-42\",\"title\":\"Dropin Song\",\"artists\":[\"Ext\"],\"quality_tier\":65}]}'\n",
        )
        .unwrap();
        let mut perms = fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script, perms).unwrap();

        let manifest_path = dir.join("01-myext.toml");
        fs::write(
            &manifest_path,
            format!(
                "name = \"myext\"\ntransport = \"stdio_json_rpc\"\ncommand = [\"{}\"]\nenabled = true\noverride_builtin = true\n",
                script.display()
            ),
        )
        .unwrap();

        let mut reg = ConnectorRegistry::new();
        reg.register(Arc::new(BuiltinStub));
        assert_eq!(
            reg.get("myext").unwrap().search("q", 5).await.unwrap()[0].external_id,
            "builtin-1"
        );

        let loaded = load_external_connectors(&dir, &mut reg, reqwest::Client::new());
        assert_eq!(loaded, vec!["myext"]);

        let hits = reg.get("myext").unwrap().search("q", 5).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].external_id, "dropin-42");
        assert_eq!(hits[0].title, "Dropin Song");

        let _ = fs::remove_dir_all(&dir);
    }
}
