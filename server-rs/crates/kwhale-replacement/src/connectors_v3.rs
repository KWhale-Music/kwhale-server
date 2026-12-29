//! Strict source adapters for the deterministic replacement pipeline (v3).
//!
//! Native Rust port of `app/services/replacement/connectors_v3.py`.
//! Contract rules:
//! - connectors never decide censorship or filter by bitrate/version heuristics;
//! - `search` never turns infrastructure failure into `status="ok", items=[]`;
//! - `health` and `download` return structured statuses with machine-readable reasons;
//! - Soulseek uses a process-wide search lock and actively heals `slskd` (reconnect
//!   via `PUT /server`, hard restart via session JWT).

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use chrono::Utc;
use kwhale_connectors::ConnectorRegistry;
use kwhale_core::config::Settings;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha1::{Digest as _, Sha1};
use sqlx::PgPool;
use tokio::sync::Mutex;

use crate::media_utils::{ffprobe_info, sha256_file};
use crate::soulseek_client::locate_local_file;

pub const AUDIO_EXTS: &[&str] = &[
    "flac", "mp3", "m4a", "aac", "wav", "ogg", "opus", "alac", "aiff", "wma", "ape",
];

const TERMINAL_TRANSFER_TOKENS: &[&str] = &[
    "Errored",
    "Cancelled",
    "Failed",
    "TimedOut",
    "Rejected",
    "Aborted",
];

pub fn is_audio_ext_no_dot(ext: &str) -> bool {
    let low = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    AUDIO_EXTS.contains(&low.as_str())
}

/// Normalize `SLSKD_URL` to end with `/api/v0` when non-empty.
pub fn normalize_slskd_api_base(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with("/api/v0") {
        trimmed.to_owned()
    } else {
        format!("{trimmed}/api/v0")
    }
}

fn quote_path_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push_str(&format!("{b:02X}"));
        }
    }
    out
}

pub fn peer_sort_key(p: &Value) -> (u8, i64, i64) {
    let free = if p.get("has_free_upload_slot").and_then(Value::as_bool) == Some(true) {
        0
    } else {
        1
    };
    let ql = p
        .get("queue_length")
        .and_then(|v| v.as_f64())
        .filter(|&v| v >= 0.0)
        .map(|v| v as i64)
        .unwrap_or(999_999);
    let sp = p.get("upload_speed").and_then(Value::as_f64).unwrap_or(0.0) as i64;
    (free, ql, -sp)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SourceHealth {
    pub status: String,
    pub logged_in: bool,
    pub reason: String,
    pub latency_ms: u64,
    #[serde(default)]
    pub detail: Value,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SearchOutcome {
    pub status: String,
    #[serde(default)]
    pub items: Vec<Value>,
    pub raw_count: usize,
    pub complete: bool,
    pub error: Option<String>,
    pub elapsed_s: f64,
}

impl SearchOutcome {
    pub fn summary_json(&self) -> Value {
        json!({
            "status": self.status,
            "returned_items": self.items.len(),
            "raw_count": self.raw_count,
            "complete": self.complete,
            "error": self.error,
            "elapsed_s": (self.elapsed_s * 1000.0).round() / 1000.0,
        })
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DownloadOutcome {
    pub status: String,
    pub path: Option<String>,
    pub sha256: Option<String>,
    pub size_bytes: u64,
    pub duration_sec: Option<f64>,
    pub bitrate_kbps: Option<i32>,
    pub codec: Option<String>,
    pub ext: Option<String>,
    pub error: Option<String>,
    pub tried_peers: usize,
    pub elapsed_s: f64,
}

impl DownloadOutcome {
    pub fn to_json(&self) -> Value {
        let mut v = serde_json::to_value(self).unwrap_or_else(|_| json!({}));
        if let Some(obj) = v.as_object_mut() {
            obj.insert(
                "elapsed_s".to_owned(),
                json!((self.elapsed_s * 1000.0).round() / 1000.0),
            );
        }
        v
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HealCounters {
    pub put_server: u64,
    pub hard_restart: u64,
    pub failed_heals: u64,
}

#[async_trait]
pub trait SourceAdapter: Send + Sync {
    fn name(&self) -> &str;
    fn kind(&self) -> &str;
    async fn health(&self) -> SourceHealth;
    async fn search(&self, query: &str, limit: usize) -> SearchOutcome;
    async fn download(&self, cand: &Value, dest_dir: &Path, budget_s: f64) -> DownloadOutcome;
    async fn supervisor_tick(&self, _pool: Option<&PgPool>) -> Option<Value> {
        None
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Injectable HTTP transport & peer fetcher (enables 100% sandboxed unit tests)
// ══════════════════════════════════════════════════════════════════════════════

#[async_trait]
pub trait SlskHttp: Send + Sync {
    async fn request(
        &self,
        method: &str,
        url: &str,
        headers: &[(String, String)],
        json_body: Option<&Value>,
        timeout: Duration,
    ) -> Result<(u16, Option<Value>), String>;
}

#[derive(Clone)]
pub struct ReqwestSlskHttp(pub reqwest::Client);

#[async_trait]
impl SlskHttp for ReqwestSlskHttp {
    async fn request(
        &self,
        method: &str,
        url: &str,
        headers: &[(String, String)],
        json_body: Option<&Value>,
        timeout: Duration,
    ) -> Result<(u16, Option<Value>), String> {
        let m = reqwest::Method::from_bytes(method.as_bytes()).map_err(|e| e.to_string())?;
        let mut req = self.0.request(m, url).timeout(timeout);
        for (k, v) in headers {
            req = req.header(k.as_str(), v.as_str());
        }
        if let Some(body) = json_body {
            req = req.json(body);
        }
        let resp = req.send().await.map_err(|e| format!("transport:{e}"))?;
        let status = resp.status().as_u16();
        let bytes = resp.bytes().await.unwrap_or_default();
        if bytes.is_empty() {
            return Ok((status, None));
        }
        let data = serde_json::from_slice::<Value>(&bytes).unwrap_or_else(|_| {
            let text = String::from_utf8_lossy(&bytes);
            let end = text.floor_char_boundary(300);
            Value::String(text[..end].to_owned())
        });
        Ok((status, Some(data)))
    }
}

#[async_trait]
pub trait PeerFetcher: Send + Sync {
    async fn try_peer(
        &self,
        peer: &Value,
        size: u64,
        budget_s: f64,
    ) -> (Option<PathBuf>, String, String);
}

// ══════════════════════════════════════════════════════════════════════════════
// slskd.yml credential reader
// ══════════════════════════════════════════════════════════════════════════════

pub fn parse_slsk_web_creds(config_path: &str) -> (Option<String>, Option<String>) {
    let env_u = std::env::var("SLSKD_WEB_USERNAME")
        .ok()
        .filter(|s| !s.is_empty());
    let env_p = std::env::var("SLSKD_WEB_PASSWORD")
        .ok()
        .filter(|s| !s.is_empty());
    if env_u.is_some() && env_p.is_some() {
        return (env_u, env_p);
    }
    if config_path.is_empty() {
        return (env_u, env_p);
    }
    let Ok(raw) = std::fs::read_to_string(config_path) else {
        return (env_u, env_p);
    };

    let mut in_web = false;
    let mut auth_indent: Option<usize> = None;
    let mut file_u: Option<String> = None;
    let mut file_p: Option<String> = None;

    for line in raw.lines() {
        let stripped = line.trim();
        if stripped.is_empty() || stripped.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start_matches(' ').len();
        let mut parts = stripped.splitn(2, ':');
        let key = parts.next().unwrap_or("").trim();
        let val = parts
            .next()
            .unwrap_or("")
            .trim()
            .trim_matches('\'')
            .trim_matches('"')
            .to_owned();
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
                    file_u = Some(val);
                } else if key == "password" && !val.is_empty() {
                    file_p = Some(val);
                }
                continue;
            }
        }
        if key == "authentication" {
            auth_indent = Some(indent);
        }
    }
    (env_u.or(file_u), env_p.or(file_p))
}

// ══════════════════════════════════════════════════════════════════════════════
// SoulseekAdapter
// ══════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone)]
pub struct SoulseekConfig {
    pub base_url: String,
    pub api_key: String,
    pub downloads_dir: PathBuf,
    pub config_path: String,
    pub min_search_interval_s: f64,
    pub search_timeout_s: f64,
    pub peer_start_timeout_s: f64,
    pub peer_stall_timeout_s: f64,
    pub peer_total_timeout_s: f64,
    pub download_peers_max: usize,
    pub heal_grace_s: f64,
    pub heal_hard_after_s: f64,
}

impl SoulseekConfig {
    pub fn from_settings(s: &Settings) -> Self {
        Self {
            base_url: normalize_slskd_api_base(&s.slskd_url),
            api_key: s.slskd_api_key.clone(),
            downloads_dir: s.slskd_downloads_dir.clone(),
            config_path: s.slsk_config_path.clone(),
            min_search_interval_s: s.slsk_search_interval_s,
            search_timeout_s: s.slsk_search_timeout_s,
            peer_start_timeout_s: s.slsk_peer_start_timeout_s,
            peer_stall_timeout_s: s.slsk_peer_stall_timeout_s,
            peer_total_timeout_s: s.slsk_peer_total_timeout_s,
            download_peers_max: s.slsk_download_peers_max.max(1),
            heal_grace_s: s.slsk_heal_grace_s,
            heal_hard_after_s: s.slsk_heal_hard_after_s,
        }
    }
}

struct SoulseekState {
    events: VecDeque<Value>,
    heal_counters: HealCounters,
    unhealthy_since: Option<Instant>,
    last_put_server: Option<Instant>,
    last_hard_restart: Option<Instant>,
    last_clear_completed: Option<Instant>,
    health_cache: Option<(Instant, SourceHealth)>,
}

impl Default for SoulseekState {
    fn default() -> Self {
        Self {
            events: VecDeque::with_capacity(200),
            heal_counters: HealCounters::default(),
            unhealthy_since: None,
            last_put_server: None,
            last_hard_restart: None,
            last_clear_completed: None,
            health_cache: None,
        }
    }
}

fn global_search_lock() -> &'static Mutex<Option<Instant>> {
    static LOCK: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(None))
}

pub struct SoulseekAdapter {
    pub cfg: SoulseekConfig,
    http: Arc<dyn SlskHttp>,
    peer_fetcher: Option<Arc<dyn PeerFetcher>>,
    state: Arc<Mutex<SoulseekState>>,
    heal_lock: Arc<Mutex<()>>,
}

impl SoulseekAdapter {
    pub fn from_settings(settings: &Settings) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_default();
        Self::with_http(
            SoulseekConfig::from_settings(settings),
            Arc::new(ReqwestSlskHttp(client)),
        )
    }

    pub fn with_http(mut cfg: SoulseekConfig, http: Arc<dyn SlskHttp>) -> Self {
        cfg.base_url = cfg.base_url.trim().trim_end_matches('/').to_owned();
        Self {
            cfg,
            http,
            peer_fetcher: None,
            state: Arc::new(Mutex::new(SoulseekState::default())),
            heal_lock: Arc::new(Mutex::new(())),
        }
    }

    pub fn with_peer_fetcher(mut self, fetcher: Arc<dyn PeerFetcher>) -> Self {
        self.peer_fetcher = Some(fetcher);
        self
    }

    pub fn configured(&self) -> bool {
        !self.cfg.base_url.is_empty()
    }

    pub async fn heal_counters(&self) -> HealCounters {
        self.state.lock().await.heal_counters.clone()
    }

    #[cfg(test)]
    async fn set_unhealthy_age(&self, age: Duration) {
        let mut st = self.state.lock().await;
        st.unhealthy_since = Instant::now().checked_sub(age);
        st.last_put_server = Some(Instant::now());
    }

    async fn record_event(&self, action: &str, detail: &str) {
        let mut st = self.state.lock().await;
        if st.events.len() >= 200 {
            st.events.pop_front();
        }
        let end = detail.floor_char_boundary(300);
        st.events.push_back(json!({
            "at": Utc::now().to_rfc3339(),
            "action": action,
            "detail": &detail[..end],
        }));
    }

    fn base_headers(&self, extra: &[(String, String)]) -> Vec<(String, String)> {
        let mut h = Vec::with_capacity(extra.len() + 1);
        if !self.cfg.api_key.is_empty() {
            h.push(("X-API-Key".to_owned(), self.cfg.api_key.clone()));
        }
        h.extend(extra.iter().cloned());
        h
    }

    async fn req(
        &self,
        method: &str,
        path: &str,
        json_body: Option<&Value>,
        timeout: Duration,
        extra_headers: &[(String, String)],
    ) -> Result<(u16, Option<Value>), String> {
        let url = format!("{}{path}", self.cfg.base_url);
        let headers = self.base_headers(extra_headers);
        self.http
            .request(method, &url, &headers, json_body, timeout)
            .await
    }

    async fn server_state(&self) -> (bool, Value, u64) {
        let t0 = Instant::now();
        let (code, data) = match self
            .req("GET", "/server", None, Duration::from_secs(10), &[])
            .await
        {
            Ok(v) => v,
            Err(e) => {
                return (
                    false,
                    json!({ "error": e }),
                    t0.elapsed().as_millis() as u64,
                );
            }
        };
        let lat = t0.elapsed().as_millis() as u64;
        if code == 403 || code == 404 {
            if let Ok((200, Some(Value::Object(map)))) = self
                .req("GET", "/application", None, Duration::from_secs(10), &[])
                .await
            {
                let srv = map.get("server").cloned().unwrap_or_else(|| json!({}));
                return (true, srv, lat);
            }
            return (false, json!({ "http_status": code }), lat);
        }
        if code >= 400 {
            return (false, json!({ "http_status": code }), lat);
        }
        match data {
            Some(v @ Value::Object(_)) => (true, v, lat),
            _ => (false, json!({ "http_status": code }), lat),
        }
    }

    pub async fn health_checked(&self, use_cache: bool) -> SourceHealth {
        if !self.configured() {
            return SourceHealth {
                status: "disabled".to_owned(),
                reason: "SLSKD_URL not configured".to_owned(),
                ..SourceHealth::default()
            };
        }
        if use_cache
            && let Some((ts, cached)) = &self.state.lock().await.health_cache
            && ts.elapsed() < Duration::from_secs(5)
        {
            return cached.clone();
        }
        let (ok, srv, lat) = self.server_state().await;
        let h = if !ok {
            let reason = srv
                .get("error")
                .or_else(|| srv.get("http_status"))
                .map(|v| v.to_string())
                .unwrap_or_default();
            SourceHealth {
                status: "unreachable".to_owned(),
                logged_in: false,
                reason,
                latency_ms: lat,
                detail: Value::Null,
            }
        } else {
            let logged = srv
                .get("isLoggedIn")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let connected = srv
                .get("isConnected")
                .and_then(Value::as_bool)
                .unwrap_or(logged);
            let transitioning = srv
                .get("isTransitioning")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let st_str = srv.get("state").and_then(Value::as_str).unwrap_or("");
            if logged && connected && !transitioning {
                SourceHealth {
                    status: "ok".to_owned(),
                    logged_in: true,
                    reason: String::new(),
                    latency_ms: lat,
                    detail: json!({ "state": st_str }),
                }
            } else {
                let reason = format!(
                    "state={}",
                    if st_str.is_empty() { "unknown" } else { st_str }
                );
                SourceHealth {
                    status: "offline".to_owned(),
                    logged_in: logged,
                    reason,
                    latency_ms: lat,
                    detail: json!({
                        "isTransitioning": transitioning,
                        "isConnected": connected,
                        "state": st_str,
                    }),
                }
            }
        };
        self.state.lock().await.health_cache = Some((Instant::now(), h.clone()));
        h
    }

    async fn put_server_reconnect(&self) -> (bool, String) {
        let code = match self
            .req("PUT", "/server", None, Duration::from_secs(15), &[])
            .await
        {
            Ok((c, _)) => c,
            Err(e) => return (false, e),
        };
        if (200..300).contains(&code) {
            return (true, format!("http_{code}"));
        }
        if code == 403 {
            let (u_opt, p_opt) = parse_slsk_web_creds(&self.cfg.config_path);
            if let (Some(u), Some(pwd)) = (u_opt, p_opt) {
                let body = json!({ "username": u, "password": pwd });
                match self
                    .req(
                        "POST",
                        "/session",
                        Some(&body),
                        Duration::from_secs(15),
                        &[],
                    )
                    .await
                {
                    Ok((200, Some(Value::Object(map)))) => {
                        if let Some(tok) = map.get("token").and_then(Value::as_str) {
                            let hdr = vec![("Authorization".to_owned(), format!("Bearer {tok}"))];
                            return match self
                                .req("PUT", "/server", None, Duration::from_secs(15), &hdr)
                                .await
                            {
                                Ok((c2, _)) if (200..300).contains(&c2) => {
                                    (true, format!("jwt_http_{c2}"))
                                }
                                Ok((c2, _)) => (false, format!("jwt_http_{c2}")),
                                Err(e) => (false, format!("jwt_exc:{e}")),
                            };
                        }
                    }
                    Ok((sc, _)) => return (false, format!("session_http_{sc}")),
                    Err(e) => return (false, format!("jwt_exc:{e}")),
                }
            }
        }
        (false, format!("http_{code}"))
    }

    async fn hard_restart(&self) -> (bool, String) {
        let (Some(u), Some(pwd)) = parse_slsk_web_creds(&self.cfg.config_path) else {
            return (false, "slsk_web_credentials_missing".to_owned());
        };
        let body = json!({ "username": u, "password": pwd });
        let (code, data) = match self
            .req(
                "POST",
                "/session",
                Some(&body),
                Duration::from_secs(15),
                &[],
            )
            .await
        {
            Ok(v) => v,
            Err(e) => return (false, format!("session_exc:{e}")),
        };
        let Some(token) = data
            .as_ref()
            .and_then(|d| d.get("token"))
            .and_then(Value::as_str)
            .filter(|_| code == 200)
        else {
            return (false, format!("session_http_{code}"));
        };
        let hdr = vec![("Authorization".to_owned(), format!("Bearer {token}"))];
        match self
            .req(
                "DELETE",
                "/application",
                None,
                Duration::from_secs(15),
                &hdr,
            )
            .await
        {
            Ok((200 | 202 | 204, _)) => (true, "delete_application_shutdown".to_owned()),
            Ok((c2, _)) => match self
                .req("PUT", "/application", None, Duration::from_secs(15), &hdr)
                .await
            {
                Ok((c3, _)) if (200..300).contains(&c3) => {
                    (true, "put_application_restart".to_owned())
                }
                Ok((c3, _)) => (false, format!("restart_http_{c2}_{c3}")),
                Err(e) => (false, format!("restart_exc:{e}")),
            },
            Err(e) => (false, format!("restart_exc:{e}")),
        }
    }

    pub async fn supervisor_tick_full(&self, pool: Option<&PgPool>) -> Value {
        let h = self.health_checked(false).await;
        let now = Instant::now();
        let (st_status, st_msg, down_s, action_taken) = {
            let mut st = self.state.lock().await;
            if h.status == "ok" {
                st.unhealthy_since = None;
                ("ok", format!("logged in ({} ms)", h.latency_ms), 0.0, None)
            } else {
                let since = *st.unhealthy_since.get_or_insert(now);
                let down = since.elapsed().as_secs_f64();
                let s_lvl = if down >= self.cfg.heal_hard_after_s {
                    "error"
                } else {
                    "warn"
                };
                let msg = format!("soulseek {}: {} ({down:.0}s)", h.status, h.reason);
                drop(st);

                let act = {
                    let _g = self.heal_lock.lock().await;
                    let (can_put, can_hard) = {
                        let st_locked = self.state.lock().await;
                        let cp = down >= self.cfg.heal_grace_s
                            && st_locked
                                .last_put_server
                                .is_none_or(|t| t.elapsed() >= Duration::from_secs(45));
                        let ch = down >= self.cfg.heal_hard_after_s
                            && st_locked
                                .last_hard_restart
                                .is_none_or(|t| t.elapsed() >= Duration::from_secs(240));
                        (cp, ch)
                    };
                    if can_put {
                        let (ok, detail) = self.put_server_reconnect().await;
                        let mut st2 = self.state.lock().await;
                        st2.last_put_server = Some(Instant::now());
                        if ok {
                            st2.heal_counters.put_server += 1;
                        } else {
                            st2.heal_counters.failed_heals += 1;
                        }
                        drop(st2);
                        let a = format!(
                            "put_server_reconnect:{}:{detail}",
                            if ok { "ok" } else { "fail" }
                        );
                        self.record_event("reconnect", &a).await;
                        Some(a)
                    } else if can_hard {
                        let (ok, detail) = self.hard_restart().await;
                        let mut st2 = self.state.lock().await;
                        st2.last_hard_restart = Some(Instant::now());
                        st2.last_put_server = Some(Instant::now());
                        if ok {
                            st2.heal_counters.hard_restart += 1;
                        } else {
                            st2.heal_counters.failed_heals += 1;
                        }
                        st2.health_cache = None;
                        drop(st2);
                        let a = format!("hard_restart:{}:{detail}", if ok { "ok" } else { "fail" });
                        self.record_event("hard_restart", &a).await;
                        Some(a)
                    } else {
                        None
                    }
                };
                return self
                    .finish_supervisor_tick(pool, h, s_lvl, &msg, down, act)
                    .await;
            }
        };
        self.finish_supervisor_tick(pool, h, st_status, &st_msg, down_s, action_taken)
            .await
    }

    async fn finish_supervisor_tick(
        &self,
        pool: Option<&PgPool>,
        h: SourceHealth,
        st_status: &str,
        st_msg: &str,
        down_s: f64,
        action_taken: Option<String>,
    ) -> Value {
        let should_clear = {
            let mut st = self.state.lock().await;
            if st
                .last_clear_completed
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(600))
            {
                st.last_clear_completed = Some(Instant::now());
                true
            } else {
                false
            }
        };
        if should_clear {
            let _ = self
                .req(
                    "DELETE",
                    "/transfers/downloads/all/completed",
                    None,
                    Duration::from_secs(10),
                    &[],
                )
                .await;
        }
        if let Some(p) = pool {
            let end = st_msg.floor_char_boundary(500);
            let _ = sqlx::query(
                r#"
                INSERT INTO service_status (name, status, message, updated_at)
                VALUES ('slskd', $1, $2, NOW())
                ON CONFLICT (name) DO UPDATE
                SET status = EXCLUDED.status, message = EXCLUDED.message, updated_at = NOW()
                "#,
            )
            .bind(st_status)
            .bind(&st_msg[..end])
            .execute(p)
            .await;
        }
        let counters = self.heal_counters().await;
        json!({
            "health": h,
            "unhealthy_for_s": (down_s * 10.0).round() / 10.0,
            "action_taken": action_taken,
            "heal_counters": counters,
        })
    }

    pub async fn heal_now(&self, force_hard: bool) -> Value {
        let _g = self.heal_lock.lock().await;
        let h = self.health_checked(false).await;
        if h.status == "ok" && !force_hard {
            return json!({ "healed": true, "already_healthy": true, "health": h });
        }
        let (ok, detail) = if force_hard {
            self.hard_restart().await
        } else {
            self.put_server_reconnect().await
        };
        {
            let mut st = self.state.lock().await;
            let now = Instant::now();
            st.last_put_server = Some(now);
            if force_hard {
                st.last_hard_restart = Some(now);
            }
        }
        self.record_event(
            if force_hard {
                "manual_heal_hard"
            } else {
                "manual_heal"
            },
            &format!("{ok}:{detail}"),
        )
        .await;
        {
            let mut st = self.state.lock().await;
            if force_hard && ok {
                st.heal_counters.hard_restart += 1;
            } else if ok {
                st.heal_counters.put_server += 1;
            } else {
                st.heal_counters.failed_heals += 1;
            }
            st.health_cache = None;
        }
        json!({
            "healed": ok,
            "method": if force_hard { "hard_restart" } else { "put_server" },
            "detail": detail,
        })
    }

    fn map_http_status(code: u16) -> &'static str {
        match code {
            401 | 403 => "auth_error",
            429 => "rate_limited",
            409 | 502 | 503 | 504 => "offline",
            _ => "error",
        }
    }

    fn flatten_responses(resp_data: Option<&Value>, query: &str) -> Vec<Value> {
        let Some(Value::Array(entries)) = resp_data else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries {
            let Some(username) = entry
                .get("username")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let has_free = entry
                .get("hasFreeUploadSlot")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let queue_len = entry.get("queueLength").cloned().unwrap_or(Value::Null);
            let upload_speed = entry.get("uploadSpeed").cloned().unwrap_or(Value::Null);
            let Some(files) = entry.get("files").and_then(Value::as_array) else {
                continue;
            };
            for f in files {
                if f.get("isLocked").and_then(Value::as_bool) == Some(true) {
                    continue;
                }
                let Some(fname) = f
                    .get("filename")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let mut ext = f
                    .get("extension")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim_start_matches('.')
                    .to_ascii_lowercase();
                if ext.is_empty() {
                    let norm = fname.replace('\\', "/");
                    ext = Path::new(&norm)
                        .extension()
                        .and_then(|e| e.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                }
                if !is_audio_ext_no_dot(&ext) {
                    continue;
                }
                out.push(json!({
                    "source": "soulseek",
                    "username": username,
                    "filename": fname,
                    "size": f.get("size").and_then(Value::as_u64).unwrap_or(0),
                    "length_sec": f.get("length").cloned().unwrap_or(Value::Null),
                    "bitrate_kbps": f.get("bitRate").cloned().unwrap_or(Value::Null),
                    "ext": ext,
                    "has_free_upload_slot": has_free,
                    "queue_length": queue_len,
                    "upload_speed": upload_speed,
                    "query": query,
                }));
            }
        }
        out
    }

    fn collect_transfers<'a>(obj: &'a Value, out: &mut Vec<&'a Value>) {
        match obj {
            Value::Object(map) => {
                if map.contains_key("filename") && map.contains_key("state") {
                    out.push(obj);
                }
                for v in map.values() {
                    Self::collect_transfers(v, out);
                }
            }
            Value::Array(arr) => {
                for x in arr {
                    Self::collect_transfers(x, out);
                }
            }
            _ => {}
        }
    }

    async fn cancel_transfer(&self, username: &str, transfer_id: &str, remove: bool) {
        let enc_u = quote_path_segment(username);
        let enc_id = quote_path_segment(transfer_id);
        let rm = if remove { "true" } else { "false" };
        let _ = self
            .req(
                "DELETE",
                &format!("/transfers/downloads/{enc_u}/{enc_id}?remove={rm}"),
                None,
                Duration::from_secs(10),
                &[],
            )
            .await;
    }

    async fn try_peer_real(
        &self,
        peer: &Value,
        size: u64,
        budget_s: f64,
    ) -> (Option<PathBuf>, String, String) {
        let t0 = Instant::now();
        let username = peer.get("username").and_then(Value::as_str).unwrap_or("");
        let filename = peer.get("filename").and_then(Value::as_str).unwrap_or("");
        if username.is_empty() || filename.is_empty() {
            return (
                None,
                "bad_peer_ref".to_owned(),
                "empty username/filename".to_owned(),
            );
        }
        let enc_u = quote_path_segment(username);
        let mut tid: Option<String> = None;

        for attempt in 0..3 {
            let body = json!([{ "filename": filename, "size": size }]);
            let (code, data) = match self
                .req(
                    "POST",
                    &format!("/transfers/downloads/{enc_u}"),
                    Some(&body),
                    Duration::from_secs(30),
                    &[],
                )
                .await
            {
                Ok(v) => v,
                Err(e) => {
                    let end = e.floor_char_boundary(160);
                    return (
                        None,
                        "enqueue_transport_error".to_owned(),
                        e[..end].to_owned(),
                    );
                }
            };
            if code == 429 && attempt < 2 {
                tokio::time::sleep(Duration::from_secs(4 * (attempt + 1))).await;
                continue;
            }
            if code >= 400 {
                let st = Self::map_http_status(code);
                return (None, format!("enqueue_{st}"), format!("http_{code}"));
            }
            if let Some(d) = &data {
                let enq = d
                    .get("enqueued")
                    .or_else(|| d.get("Enqueued"))
                    .and_then(Value::as_array);
                if let Some(first) = enq.and_then(|a| a.first()) {
                    tid = first
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned);
                }
            }
            if tid.is_none()
                && let Ok((200, Some(d2))) = self
                    .req(
                        "GET",
                        &format!("/transfers/downloads/{enc_u}"),
                        None,
                        Duration::from_secs(15),
                        &[],
                    )
                    .await
            {
                let mut found = Vec::new();
                Self::collect_transfers(&d2, &mut found);
                let norm_f = filename.replace('\\', "/");
                let base_low = norm_f.rsplit('/').next().unwrap_or("").to_lowercase();
                for x in found.into_iter().rev() {
                    let xf = x
                        .get("filename")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .replace('\\', "/");
                    let xbase = xf.rsplit('/').next().unwrap_or("").to_lowercase();
                    let st = x.get("state").and_then(Value::as_str).unwrap_or("");
                    if xbase == base_low && !st.contains("Succeeded") {
                        tid = x
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned);
                        if tid.is_some() {
                            break;
                        }
                    }
                }
            }
            break;
        }

        let start_timeout = self
            .cfg
            .peer_start_timeout_s
            .min((budget_s * 0.35).max(4.0));
        let stall_timeout = self.cfg.peer_stall_timeout_s;
        let total_timeout = self.cfg.peer_total_timeout_s.min(budget_s.max(20.0));
        let mut last_bytes: i64 = -1;
        let mut last_progress = Instant::now();
        let mut start_confirmed = false;

        while t0.elapsed().as_secs_f64() < total_timeout {
            tokio::time::sleep(Duration::from_secs(2)).await;
            let mut state_str = String::new();
            let mut bytes_done: i64 = 0;
            if let Some(id_str) = tid.as_deref() {
                let enc_id = quote_path_segment(id_str);
                if let Ok((200, Some(tr))) = self
                    .req(
                        "GET",
                        &format!("/transfers/downloads/{enc_u}/{enc_id}"),
                        None,
                        Duration::from_secs(10),
                        &[],
                    )
                    .await
                {
                    state_str = tr
                        .get("state")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    bytes_done = tr
                        .get("bytesTransferred")
                        .and_then(Value::as_i64)
                        .unwrap_or(0);
                }
            } else if let Ok((_, Some(all_tr))) = self
                .req(
                    "GET",
                    "/transfers/downloads",
                    None,
                    Duration::from_secs(15),
                    &[],
                )
                .await
            {
                let mut found = Vec::new();
                Self::collect_transfers(&all_tr, &mut found);
                for x in found {
                    if x.get("username").and_then(Value::as_str) == Some(username)
                        && x.get("filename").and_then(Value::as_str) == Some(filename)
                    {
                        state_str = x
                            .get("state")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        bytes_done = x
                            .get("bytesTransferred")
                            .and_then(Value::as_i64)
                            .unwrap_or(0);
                        if tid.is_none() {
                            tid = x
                                .get("id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(ToOwned::to_owned);
                        }
                    }
                }
            }

            if state_str.contains("Succeeded") {
                if let Some(local) = locate_local_file(
                    username,
                    filename,
                    (size > 0).then_some(size),
                    &self.cfg.downloads_dir,
                ) && local.is_file()
                    && std::fs::metadata(&local).is_ok_and(|m| m.len() > 0)
                {
                    return (Some(local), "ok".to_owned(), "succeeded".to_owned());
                }
                return (None, "file_missing_after_success".to_owned(), state_str);
            }
            if TERMINAL_TRANSFER_TOKENS
                .iter()
                .any(|tok| state_str.contains(tok))
            {
                if let Some(id_str) = tid.as_deref() {
                    self.cancel_transfer(username, id_str, true).await;
                }
                return (None, "peer_terminal_state".to_owned(), state_str);
            }

            if bytes_done > 0 {
                start_confirmed = true;
                if bytes_done != last_bytes {
                    last_bytes = bytes_done;
                    last_progress = Instant::now();
                } else if last_progress.elapsed().as_secs_f64()
                    > stall_timeout.min((budget_s * 0.4).max(6.0))
                {
                    if let Some(id_str) = tid.as_deref() {
                        self.cancel_transfer(username, id_str, false).await;
                    }
                    return (
                        None,
                        "stall_timeout".to_owned(),
                        format!("no_progress_{}s", last_progress.elapsed().as_secs()),
                    );
                }
            } else if !start_confirmed && t0.elapsed().as_secs_f64() > start_timeout {
                if let Some(id_str) = tid.as_deref() {
                    self.cancel_transfer(username, id_str, false).await;
                }
                return (
                    None,
                    "start_timeout".to_owned(),
                    format!("no_bytes_{}s", t0.elapsed().as_secs()),
                );
            }
        }

        if let Some(id_str) = tid.as_deref() {
            self.cancel_transfer(username, id_str, false).await;
        }
        (
            None,
            "peer_budget_timeout".to_owned(),
            format!("budget_{}s", t0.elapsed().as_secs()),
        )
    }

    async fn wait_rate_slot(&self) {
        let mut last = global_search_lock().lock().await;
        if let Some(prev) = *last
            && self.cfg.min_search_interval_s > 0.0
        {
            let target = Duration::from_secs_f64(self.cfg.min_search_interval_s);
            let elapsed = prev.elapsed();
            if elapsed < target {
                tokio::time::sleep(target - elapsed).await;
            }
        }
        *last = Some(Instant::now());
    }
}

#[async_trait]
impl SourceAdapter for SoulseekAdapter {
    fn name(&self) -> &str {
        "soulseek"
    }

    fn kind(&self) -> &str {
        "p2p"
    }

    async fn health(&self) -> SourceHealth {
        self.health_checked(false).await
    }

    async fn supervisor_tick(&self, pool: Option<&PgPool>) -> Option<Value> {
        Some(self.supervisor_tick_full(pool).await)
    }

    async fn search(&self, query: &str, limit: usize) -> SearchOutcome {
        let t0 = Instant::now();
        let re_ws = Regex::new(r"\s+").unwrap();
        let q = re_ws.replace_all(query.trim(), " ").into_owned();
        if q.is_empty() {
            return SearchOutcome {
                status: "error".to_owned(),
                error: Some("empty_query".to_owned()),
                ..SearchOutcome::default()
            };
        }

        let h = self.health_checked(false).await;
        if h.status != "ok" {
            if h.status == "offline" {
                let _ = self.heal_now(false).await;
            }
            return SearchOutcome {
                status: "offline".to_owned(),
                error: Some(format!("health:{}:{}", h.status, h.reason)),
                elapsed_s: t0.elapsed().as_secs_f64(),
                ..SearchOutcome::default()
            };
        }

        let mut sid: Option<String> = None;
        for attempt in 0..3 {
            self.wait_rate_slot().await;
            let body = json!({ "searchText": q });
            let (code, data) = match self
                .req(
                    "POST",
                    "/searches",
                    Some(&body),
                    Duration::from_secs(25),
                    &[],
                )
                .await
            {
                Ok(v) => v,
                Err(e) => {
                    let st = if e.starts_with("transport:") {
                        "unreachable"
                    } else {
                        "error"
                    };
                    return SearchOutcome {
                        status: st.to_owned(),
                        error: Some(format!("post_transport:{e}")),
                        elapsed_s: t0.elapsed().as_secs_f64(),
                        ..SearchOutcome::default()
                    };
                }
            };
            if code == 429 {
                if attempt < 2 {
                    tokio::time::sleep(Duration::from_secs(6 * (attempt + 1))).await;
                    continue;
                }
                return SearchOutcome {
                    status: "rate_limited".to_owned(),
                    error: Some("rate_limited_429".to_owned()),
                    elapsed_s: t0.elapsed().as_secs_f64(),
                    ..SearchOutcome::default()
                };
            }
            if code >= 400 {
                let st = Self::map_http_status(code);
                if st == "offline" {
                    self.record_event(
                        "search_http_offline",
                        &format!("HTTP {code} on POST /searches -> reconnect"),
                    )
                    .await;
                    let _ = self.heal_now(false).await;
                }
                return SearchOutcome {
                    status: st.to_owned(),
                    error: Some(format!("post_http_{code}")),
                    elapsed_s: t0.elapsed().as_secs_f64(),
                    ..SearchOutcome::default()
                };
            }
            sid = data
                .as_ref()
                .and_then(|d| d.get("id"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            break;
        }

        let Some(search_id) = sid else {
            return SearchOutcome {
                status: "error".to_owned(),
                error: Some("no_search_id".to_owned()),
                elapsed_s: t0.elapsed().as_secs_f64(),
                ..SearchOutcome::default()
            };
        };

        let deadline = t0 + Duration::from_secs_f64(self.cfg.search_timeout_s.max(2.0));
        let mut complete = false;
        let result = async {
            while Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(1500)).await;
                let Ok((code, st_data)) = self
                    .req(
                        "GET",
                        &format!("/searches/{search_id}"),
                        None,
                        Duration::from_secs(10),
                        &[],
                    )
                    .await
                else {
                    continue;
                };
                if code == 404 {
                    break;
                }
                if code == 409 {
                    self.record_event("search_poll_409", "slskd returned 409 while polling search")
                        .await;
                    return SearchOutcome {
                        status: "offline".to_owned(),
                        error: Some("poll_http_409".to_owned()),
                        elapsed_s: t0.elapsed().as_secs_f64(),
                        ..SearchOutcome::default()
                    };
                }
                if let Some(d) = &st_data {
                    let st_str = d.get("state").and_then(Value::as_str).unwrap_or("");
                    if d.get("isComplete").and_then(Value::as_bool) == Some(true)
                        || st_str.contains("Completed")
                    {
                        complete = true;
                        break;
                    }
                }
            }

            let (code, resp_data) = match self
                .req(
                    "GET",
                    &format!("/searches/{search_id}/responses"),
                    None,
                    Duration::from_secs(20),
                    &[],
                )
                .await
            {
                Ok(v) => v,
                Err(e) => {
                    return SearchOutcome {
                        status: "error".to_owned(),
                        error: Some(format!("resp_transport:{e}")),
                        elapsed_s: t0.elapsed().as_secs_f64(),
                        ..SearchOutcome::default()
                    };
                }
            };
            if code == 404 && !complete {
                return SearchOutcome {
                    status: "error".to_owned(),
                    error: Some("search_404_incomplete".to_owned()),
                    elapsed_s: t0.elapsed().as_secs_f64(),
                    ..SearchOutcome::default()
                };
            }
            if code >= 400 {
                let st = Self::map_http_status(code);
                if st == "offline" {
                    let _ = self.heal_now(false).await;
                }
                return SearchOutcome {
                    status: st.to_owned(),
                    error: Some(format!("responses_http_{code}")),
                    elapsed_s: t0.elapsed().as_secs_f64(),
                    ..SearchOutcome::default()
                };
            }

            let mut all_items = Self::flatten_responses(resp_data.as_ref(), &q);
            let raw_count = all_items.len();
            all_items.truncate(limit);
            SearchOutcome {
                status: "ok".to_owned(),
                items: all_items,
                raw_count,
                complete,
                error: None,
                elapsed_s: t0.elapsed().as_secs_f64(),
            }
        }
        .await;

        let _ = self
            .req(
                "DELETE",
                &format!("/searches/{search_id}"),
                None,
                Duration::from_secs(8),
                &[],
            )
            .await;

        result
    }

    async fn download(&self, cand: &Value, dest_dir: &Path, budget_s: f64) -> DownloadOutcome {
        let t0 = Instant::now();
        let origin = cand.get("origin").cloned().unwrap_or_else(|| json!({}));
        let primary = json!({
            "username": origin.get("username").cloned().unwrap_or(Value::Null),
            "filename": origin.get("filename").cloned().unwrap_or(Value::Null),
            "size": origin.get("size").cloned().unwrap_or(json!(0)),
            "has_free_upload_slot": origin.get("has_free_upload_slot").cloned().unwrap_or(json!(false)),
            "queue_length": origin.get("queue_length").cloned().unwrap_or(Value::Null),
            "upload_speed": origin.get("upload_speed").cloned().unwrap_or(Value::Null),
        });
        let mut peers = vec![primary];
        if let Some(fbs) = cand.get("fallback_peers").and_then(Value::as_array) {
            peers.extend(fbs.iter().cloned());
        }
        peers.sort_by_key(peer_sort_key);
        peers.truncate(self.cfg.download_peers_max.max(1));
        let _ = std::fs::create_dir_all(dest_dir);

        let mut last_err = "no_peers".to_owned();
        let mut tried = 0usize;
        for peer in peers {
            let remaining = budget_s - t0.elapsed().as_secs_f64();
            if remaining < 15.0 {
                break;
            }
            tried += 1;
            let size = peer.get("size").and_then(Value::as_u64).unwrap_or(0);
            let (local_opt, st, detail) = match &self.peer_fetcher {
                Some(f) => f.try_peer(&peer, size, remaining).await,
                None => self.try_peer_real(&peer, size, remaining).await,
            };
            let Some(local) = local_opt else {
                last_err = format!("{st}:{detail}");
                continue;
            };
            let ext = local
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| format!(".{}", s.to_ascii_lowercase()))
                .unwrap_or_else(|| {
                    let e = cand.get("ext").and_then(Value::as_str).unwrap_or("flac");
                    format!(".{}", e.trim_start_matches('.'))
                });
            let u = peer.get("username").and_then(Value::as_str).unwrap_or("");
            let fn_s = peer.get("filename").and_then(Value::as_str).unwrap_or("");
            let key = hex::encode(Sha1::digest(format!("{u}::{fn_s}").as_bytes()))[..12].to_owned();
            let target = dest_dir.join(format!("slsk_{key}{ext}"));
            let part = dest_dir.join(format!(".slsk_{key}{ext}.{}.part", std::process::id()));

            let copy_src = local.clone();
            let copy_part = part.clone();
            let copy_res =
                tokio::task::spawn_blocking(move || std::fs::copy(&copy_src, &copy_part))
                    .await
                    .map_err(|e| e.to_string())
                    .and_then(|r| r.map_err(|e| e.to_string()));
            if let Err(e) =
                copy_res.and_then(|_| std::fs::rename(&part, &target).map_err(|e| e.to_string()))
            {
                let _ = std::fs::remove_file(&part);
                last_err = format!("copy_failed:{e}");
                continue;
            }

            let probe_target = target.clone();
            let probe = tokio::task::spawn_blocking(move || ffprobe_info(&probe_target, 25))
                .await
                .unwrap_or_default();
            if !probe.ok {
                let _ = std::fs::remove_file(&target);
                last_err = format!(
                    "probe_failed:{}",
                    probe.error.unwrap_or_else(|| "unknown".to_owned())
                );
                continue;
            }
            let sha_target = target.clone();
            let sha = tokio::task::spawn_blocking(move || sha256_file(&sha_target))
                .await
                .ok()
                .and_then(Result::ok);
            let size_bytes = std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
            return DownloadOutcome {
                status: "ok".to_owned(),
                path: Some(target.to_string_lossy().into_owned()),
                sha256: sha,
                size_bytes,
                duration_sec: probe.duration_sec,
                bitrate_kbps: probe.bitrate_kbps,
                codec: probe.codec,
                ext: Some(ext.trim_start_matches('.').to_owned()),
                error: None,
                tried_peers: tried,
                elapsed_s: t0.elapsed().as_secs_f64(),
            };
        }
        let end = last_err.floor_char_boundary(300);
        DownloadOutcome {
            status: "failed".to_owned(),
            error: Some(last_err[..end].to_owned()),
            tried_peers: tried,
            elapsed_s: t0.elapsed().as_secs_f64(),
            ..DownloadOutcome::default()
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Streaming connectors (VK, SoundCloud) via ConnectorRegistry
// ══════════════════════════════════════════════════════════════════════════════

fn classify_conn_error(msg: &str) -> &'static str {
    let low = msg.to_lowercase();
    if low.contains("429") || low.contains("rate limit") || low.contains("too many") {
        return "rate_limited";
    }
    if low.contains("401") || low.contains("403") || low.contains("auth") || low.contains("token") {
        return "auth_error";
    }
    if low.contains("timeout") || low.contains("timed out") {
        return "timeout";
    }
    "error"
}

pub struct ConnectorStreamAdapter {
    connector_name: String,
    registry: Arc<ConnectorRegistry>,
    pool: Option<PgPool>,
    sem: Arc<tokio::sync::Semaphore>,
    health_cache: Mutex<Option<(Instant, SourceHealth)>>,
    enabled_cache: Mutex<Option<(Instant, BTreeMap<String, bool>)>>,
}

impl ConnectorStreamAdapter {
    pub fn new(
        connector_name: impl Into<String>,
        registry: Arc<ConnectorRegistry>,
        pool: Option<PgPool>,
        max_parallel: usize,
    ) -> Self {
        Self {
            connector_name: connector_name.into(),
            registry,
            pool,
            sem: Arc::new(tokio::sync::Semaphore::new(max_parallel.max(1))),
            health_cache: Mutex::new(None),
            enabled_cache: Mutex::new(None),
        }
    }

    async fn is_enabled_in_db(&self) -> bool {
        if self.connector_name != "vk" {
            return true;
        }
        let Some(pool) = &self.pool else {
            return true;
        };
        if let Some((ts, map)) = &*self.enabled_cache.lock().await
            && ts.elapsed() < Duration::from_secs(30)
            && let Some(&enabled) = map.get(&self.connector_name)
        {
            return enabled;
        }
        if let Ok(Ok(set)) = tokio::time::timeout(
            Duration::from_secs(8),
            kwhale_connectors::source_accounts::enabled_connectors(pool),
        )
        .await
        {
            let enabled = set.is_empty() || set.contains(&self.connector_name);
            let mut m = BTreeMap::new();
            m.insert(self.connector_name.clone(), enabled);
            *self.enabled_cache.lock().await = Some((Instant::now(), m));
            return enabled;
        }
        true
    }
}

#[async_trait]
impl SourceAdapter for ConnectorStreamAdapter {
    fn name(&self) -> &str {
        &self.connector_name
    }

    fn kind(&self) -> &str {
        "http_stream"
    }

    async fn health(&self) -> SourceHealth {
        if let Some((ts, cached)) = &*self.health_cache.lock().await
            && ts.elapsed() < Duration::from_secs(30)
        {
            return cached.clone();
        }
        let Some(conn) = self.registry.get(&self.connector_name) else {
            let h = SourceHealth {
                status: "disabled".to_owned(),
                reason: "connector not registered".to_owned(),
                ..SourceHealth::default()
            };
            *self.health_cache.lock().await = Some((Instant::now(), h.clone()));
            return h;
        };
        if !self.is_enabled_in_db().await {
            let h = SourceHealth {
                status: "disabled".to_owned(),
                reason: "disabled_in_source_accounts".to_owned(),
                ..SourceHealth::default()
            };
            *self.health_cache.lock().await = Some((Instant::now(), h.clone()));
            return h;
        }
        let t0 = Instant::now();
        let h = match tokio::time::timeout(Duration::from_secs(10), conn.is_available()).await {
            Ok(avail) => SourceHealth {
                status: if avail { "ok" } else { "offline" }.to_owned(),
                logged_in: avail,
                reason: if avail {
                    String::new()
                } else {
                    "is_available=false".to_owned()
                },
                latency_ms: t0.elapsed().as_millis() as u64,
                detail: Value::Null,
            },
            Err(_) => SourceHealth {
                status: "timeout".to_owned(),
                logged_in: false,
                reason: "is_available timeout".to_owned(),
                latency_ms: t0.elapsed().as_millis() as u64,
                detail: Value::Null,
            },
        };
        *self.health_cache.lock().await = Some((Instant::now(), h.clone()));
        h
    }

    async fn search(&self, query: &str, limit: usize) -> SearchOutcome {
        let t0 = Instant::now();
        let q = query.split_whitespace().collect::<Vec<_>>().join(" ");
        if q.is_empty() {
            return SearchOutcome {
                status: "error".to_owned(),
                error: Some("empty_query".to_owned()),
                ..SearchOutcome::default()
            };
        }
        let h = self.health().await;
        if h.status != "ok" {
            let st_out = if h.status == "disabled" {
                "offline".to_owned()
            } else {
                h.status.clone()
            };
            return SearchOutcome {
                status: st_out,
                error: Some(format!("health:{}:{}", h.status, h.reason)),
                elapsed_s: t0.elapsed().as_secs_f64(),
                ..SearchOutcome::default()
            };
        }
        let Some(conn) = self.registry.get(&self.connector_name) else {
            return SearchOutcome {
                status: "offline".to_owned(),
                error: Some("connector_missing".to_owned()),
                elapsed_s: t0.elapsed().as_secs_f64(),
                ..SearchOutcome::default()
            };
        };
        let metas =
            match tokio::time::timeout(Duration::from_secs(20), conn.search(&q, limit)).await {
                Ok(Ok(list)) => list,
                Ok(Err(e)) => {
                    let msg = e.to_string();
                    let end = msg.floor_char_boundary(200);
                    return SearchOutcome {
                        status: classify_conn_error(&msg).to_owned(),
                        error: Some(msg[..end].to_owned()),
                        elapsed_s: t0.elapsed().as_secs_f64(),
                        ..SearchOutcome::default()
                    };
                }
                Err(_) => {
                    return SearchOutcome {
                        status: "timeout".to_owned(),
                        error: Some("search_timeout".to_owned()),
                        elapsed_s: t0.elapsed().as_secs_f64(),
                        ..SearchOutcome::default()
                    };
                }
            };
        let ext_default = if self.connector_name == "soundcloud" {
            "m4a"
        } else {
            "mp3"
        };
        let items: Vec<Value> = metas
            .into_iter()
            .map(|m| {
                json!({
                    "source": self.connector_name,
                    "external_ref": m.external_id,
                    "title": m.title,
                    "artists": m.artists,
                    "duration_sec": m.duration_sec.unwrap_or(0) as f64,
                    "bitrate_kbps": Value::Null,
                    "ext": ext_default,
                    "quality_tier": m.quality_tier,
                    "origin": {
                        "connector": self.connector_name,
                        "external_id": m.external_id,
                        "connector_title": m.title,
                        "isrc": m.isrc,
                        "album": m.album,
                        "query": q,
                    },
                })
            })
            .collect();
        let raw_count = items.len();
        SearchOutcome {
            status: "ok".to_owned(),
            items,
            raw_count,
            complete: true,
            error: None,
            elapsed_s: t0.elapsed().as_secs_f64(),
        }
    }

    async fn download(&self, cand: &Value, dest_dir: &Path, budget_s: f64) -> DownloadOutcome {
        let t0 = Instant::now();
        let Some(conn) = self.registry.get(&self.connector_name) else {
            return DownloadOutcome {
                status: "failed".to_owned(),
                error: Some(format!("connector_missing:{}", self.connector_name)),
                ..DownloadOutcome::default()
            };
        };
        let origin = cand.get("origin").unwrap_or(&Value::Null);
        let ext_id = origin
            .get("external_id")
            .and_then(Value::as_str)
            .or_else(|| cand.get("external_ref").and_then(Value::as_str))
            .unwrap_or("")
            .to_owned();
        if ext_id.is_empty() {
            return DownloadOutcome {
                status: "failed".to_owned(),
                error: Some("missing_external_id".to_owned()),
                ..DownloadOutcome::default()
            };
        }
        let _ = std::fs::create_dir_all(dest_dir);
        let sub_key = hex::encode(Sha1::digest(ext_id.as_bytes()))[..10].to_owned();
        let subdir = dest_dir.join(format!("dl_{sub_key}"));
        let _ = std::fs::create_dir_all(&subdir);

        let Ok(_permit) = self.sem.acquire().await else {
            return DownloadOutcome {
                status: "failed".to_owned(),
                error: Some("semaphore_closed".to_owned()),
                ..DownloadOutcome::default()
            };
        };
        let remaining = budget_s - t0.elapsed().as_secs_f64();
        if remaining <= 0.0 {
            return DownloadOutcome {
                status: "failed".to_owned(),
                error: Some("queue_budget_expired".to_owned()),
                elapsed_s: t0.elapsed().as_secs_f64(),
                ..DownloadOutcome::default()
            };
        }

        let got = match tokio::time::timeout(
            Duration::from_secs_f64(remaining.max(15.0)),
            conn.download(&ext_id, &subdir),
        )
        .await
        {
            Ok(Ok(Some((p, _mime)))) => p,
            Ok(Ok(None)) => {
                return DownloadOutcome {
                    status: "failed".to_owned(),
                    error: Some("download_returned_none".to_owned()),
                    elapsed_s: t0.elapsed().as_secs_f64(),
                    ..DownloadOutcome::default()
                };
            }
            Ok(Err(e)) => {
                let st = classify_conn_error(&e.to_string());
                return DownloadOutcome {
                    status: "failed".to_owned(),
                    error: Some(format!("download_{st}")),
                    elapsed_s: t0.elapsed().as_secs_f64(),
                    ..DownloadOutcome::default()
                };
            }
            Err(_) => {
                return DownloadOutcome {
                    status: "failed".to_owned(),
                    error: Some("download_timeout".to_owned()),
                    elapsed_s: t0.elapsed().as_secs_f64(),
                    ..DownloadOutcome::default()
                };
            }
        };

        if !got.is_file() || std::fs::metadata(&got).is_ok_and(|m| m.len() == 0) {
            return DownloadOutcome {
                status: "failed".to_owned(),
                error: Some("empty_downloaded_file".to_owned()),
                elapsed_s: t0.elapsed().as_secs_f64(),
                ..DownloadOutcome::default()
            };
        }
        let ext = got
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| format!(".{}", s.to_ascii_lowercase()))
            .unwrap_or_else(|| ".mp3".to_owned());
        let key = hex::encode(Sha1::digest(
            format!("{}::{ext_id}", self.connector_name).as_bytes(),
        ))[..12]
            .to_owned();
        let target = dest_dir.join(format!("{}_{key}{ext}", self.connector_name));
        let part = dest_dir.join(format!(
            ".{}_{key}{ext}.{}.part",
            self.connector_name,
            std::process::id()
        ));
        let src_c = got.clone();
        let part_c = part.clone();
        let res = tokio::task::spawn_blocking(move || std::fs::copy(&src_c, &part_c))
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r.map_err(|e| e.to_string()))
            .and_then(|_| std::fs::rename(&part, &target).map_err(|e| e.to_string()));
        if let Err(e) = res {
            let _ = std::fs::remove_file(&part);
            return DownloadOutcome {
                status: "failed".to_owned(),
                error: Some(format!("stage_copy:{e}")),
                elapsed_s: t0.elapsed().as_secs_f64(),
                ..DownloadOutcome::default()
            };
        }

        let pt = target.clone();
        let probe = tokio::task::spawn_blocking(move || ffprobe_info(&pt, 25))
            .await
            .unwrap_or_default();
        if !probe.ok {
            let _ = std::fs::remove_file(&target);
            return DownloadOutcome {
                status: "failed".to_owned(),
                error: Some(format!(
                    "probe_failed:{}",
                    probe.error.unwrap_or_else(|| "unknown".to_owned())
                )),
                elapsed_s: t0.elapsed().as_secs_f64(),
                ..DownloadOutcome::default()
            };
        }
        let st_p = target.clone();
        let sha = tokio::task::spawn_blocking(move || sha256_file(&st_p))
            .await
            .ok()
            .and_then(Result::ok);
        let size_bytes = std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
        DownloadOutcome {
            status: "ok".to_owned(),
            path: Some(target.to_string_lossy().into_owned()),
            sha256: sha,
            size_bytes,
            duration_sec: probe.duration_sec,
            bitrate_kbps: probe.bitrate_kbps,
            codec: probe.codec,
            ext: Some(ext.trim_start_matches('.').to_owned()),
            error: None,
            tried_peers: 1,
            elapsed_s: t0.elapsed().as_secs_f64(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;

    type HandlerFn = dyn Fn(&str, &str, &[(String, String)], Option<&Value>) -> (u16, Option<Value>)
        + Send
        + Sync;

    struct MockHttp(Box<HandlerFn>);

    #[async_trait]
    impl SlskHttp for MockHttp {
        async fn request(
            &self,
            method: &str,
            url: &str,
            headers: &[(String, String)],
            json_body: Option<&Value>,
            _timeout: Duration,
        ) -> Result<(u16, Option<Value>), String> {
            let path = url.split("/api/v0").nth(1).unwrap_or(url);
            Ok((self.0)(method, path, headers, json_body))
        }
    }

    fn test_cfg(config_path: &str, downloads_dir: PathBuf) -> SoulseekConfig {
        SoulseekConfig {
            base_url: "http://slsk-test:5030/api/v0".to_owned(),
            api_key: "test".to_owned(),
            downloads_dir,
            config_path: config_path.to_owned(),
            min_search_interval_s: 0.0,
            search_timeout_s: 2.0,
            peer_start_timeout_s: 5.0,
            peer_stall_timeout_s: 5.0,
            peer_total_timeout_s: 10.0,
            download_peers_max: 4,
            heal_grace_s: 10.0,
            heal_hard_after_s: 30.0,
        }
    }

    #[tokio::test]
    async fn soulseek_offline_search_returns_offline_and_triggers_reconnect() {
        let calls: Arc<StdMutex<Vec<(String, String)>>> = Arc::new(StdMutex::new(Vec::new()));
        let calls_c = Arc::clone(&calls);
        let http = Arc::new(MockHttp(Box::new(move |m, p, _, _| {
            calls_c.lock().unwrap().push((m.to_owned(), p.to_owned()));
            if m == "GET" && p.ends_with("/server") {
                return (
                    200,
                    Some(json!({
                        "isLoggedIn": false,
                        "isConnected": false,
                        "isTransitioning": true,
                        "state": "Disconnecting"
                    })),
                );
            }
            if m == "PUT" && p.ends_with("/server") {
                return (205, None);
            }
            (500, Some(json!({ "error": "unexpected" })))
        })));
        let a = SoulseekAdapter::with_http(test_cfg("", PathBuf::from("/tmp")), http);
        let res = a.search("artist song", 50).await;
        assert_eq!(res.status, "offline");
        assert!(res.items.is_empty());
        assert!(
            calls
                .lock()
                .unwrap()
                .iter()
                .any(|(m, p)| m == "PUT" && p.ends_with("/server"))
        );
    }

    #[tokio::test]
    async fn soulseek_health_falls_back_to_application_on_403() {
        let http = Arc::new(MockHttp(Box::new(|_, p, _, _| {
            if p.ends_with("/server") {
                return (403, None);
            }
            if p.ends_with("/application") {
                return (
                    200,
                    Some(json!({
                        "server": {
                            "isLoggedIn": true,
                            "isConnected": true,
                            "isTransitioning": false,
                            "state": "Connected, LoggedIn"
                        }
                    })),
                );
            }
            (404, None)
        })));
        let a = SoulseekAdapter::with_http(test_cfg("", PathBuf::from("/tmp")), http);
        let h = a.health().await;
        assert_eq!(h.status, "ok");
        assert!(h.logged_in);
    }

    #[tokio::test]
    async fn soulseek_409_on_search_is_offline_not_empty_ok() {
        let http = Arc::new(MockHttp(Box::new(|m, p, _, _| {
            if m == "GET" && p.ends_with("/server") {
                return (
                    200,
                    Some(json!({
                        "isLoggedIn": true,
                        "isConnected": true,
                        "isTransitioning": false,
                        "state": "Connected, LoggedIn"
                    })),
                );
            }
            if m == "POST" && p.ends_with("/searches") {
                return (409, Some(Value::String("not logged in".to_owned())));
            }
            if m == "PUT" && p.ends_with("/server") {
                return (200, None);
            }
            (200, Some(json!([])))
        })));
        let a = SoulseekAdapter::with_http(test_cfg("", PathBuf::from("/tmp")), http);
        let res = a.search("some query", 50).await;
        assert_eq!(res.status, "offline");
        assert_eq!(res.error.as_deref(), Some("post_http_409"));
    }

    #[tokio::test]
    async fn soulseek_supervisor_hard_restart_uses_session_jwt() {
        let tmp =
            std::env::temp_dir().join(format!("kwhale_slsk_yml_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&tmp).unwrap();
        let yml = tmp.join("slskd.yml");
        std::fs::write(
            &yml,
            "web:\n  port: 5030\n  authentication:\n    username: admin\n    password: 's3cr3t pass'\n",
        )
        .unwrap();

        let seen_auth: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
        let seen_auth_c = Arc::clone(&seen_auth);
        let http = Arc::new(MockHttp(Box::new(move |m, p, headers, body| {
            if m == "GET" && p.ends_with("/server") {
                return (
                    200,
                    Some(json!({
                        "isLoggedIn": false,
                        "isConnected": false,
                        "isTransitioning": true,
                        "state": "Disconnected"
                    })),
                );
            }
            if m == "POST" && p.ends_with("/session") {
                let b = body.expect("session body");
                assert_eq!(b.get("username").and_then(Value::as_str), Some("admin"));
                assert_eq!(
                    b.get("password").and_then(Value::as_str),
                    Some("s3cr3t pass")
                );
                return (200, Some(json!({ "token": "jwt-abc" })));
            }
            if m == "DELETE" && p.ends_with("/application") {
                if let Some((_, v)) = headers.iter().find(|(k, _)| k == "Authorization") {
                    seen_auth_c.lock().unwrap().push(v.clone());
                }
                return (204, None);
            }
            if m == "PUT" && p.ends_with("/server") {
                return (200, None);
            }
            (204, None)
        })));
        let a = SoulseekAdapter::with_http(test_cfg(yml.to_str().unwrap(), tmp.clone()), http);
        a.set_unhealthy_age(Duration::from_secs(120)).await;
        let res = a.supervisor_tick_full(None).await;
        let act = res
            .get("action_taken")
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(act.starts_with("hard_restart:ok"), "{res}");
        assert_eq!(
            *seen_auth.lock().unwrap(),
            vec!["Bearer jwt-abc".to_owned()]
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn soulseek_download_failover_to_next_peer() {
        let tmp = std::env::temp_dir().join(format!(
            "kwhale_slsk_failover_{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let wav_path = tmp.join("dl.wav");
        // Write 25 s 16 kHz mono PCM16 sine wave
        let sr = 16_000u32;
        let n = sr as usize * 25;
        let data_len = (n * 2) as u32;
        let mut buf = Vec::with_capacity(44 + data_len as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_len).to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16_u32.to_le_bytes());
        buf.extend_from_slice(&1_u16.to_le_bytes());
        buf.extend_from_slice(&1_u16.to_le_bytes());
        buf.extend_from_slice(&sr.to_le_bytes());
        buf.extend_from_slice(&(sr * 2).to_le_bytes());
        buf.extend_from_slice(&2_u16.to_le_bytes());
        buf.extend_from_slice(&16_u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_len.to_le_bytes());
        for i in 0..n {
            let s = (0.2
                * (2.0 * std::f64::consts::PI * 220.0 * i as f64 / sr as f64).sin()
                * 32767.0) as i16;
            buf.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(&wav_path, &buf).unwrap();
        let file_sz = buf.len() as u64;

        struct MockFetcher {
            wav: PathBuf,
            tried: Arc<StdMutex<Vec<String>>>,
        }
        #[async_trait]
        impl PeerFetcher for MockFetcher {
            async fn try_peer(
                &self,
                peer: &Value,
                _size: u64,
                _budget_s: f64,
            ) -> (Option<PathBuf>, String, String) {
                let u = peer
                    .get("username")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                self.tried.lock().unwrap().push(u.clone());
                if u == "peer_dead" {
                    (None, "start_timeout".to_owned(), "no_bytes_15s".to_owned())
                } else {
                    (
                        Some(self.wav.clone()),
                        "ok".to_owned(),
                        "succeeded".to_owned(),
                    )
                }
            }
        }

        let tried = Arc::new(StdMutex::new(Vec::new()));
        let http = Arc::new(MockHttp(Box::new(|_, _, _, _| (200, None))));
        let a = SoulseekAdapter::with_http(test_cfg("", tmp.clone()), http).with_peer_fetcher(
            Arc::new(MockFetcher {
                wav: wav_path.clone(),
                tried: Arc::clone(&tried),
            }),
        );
        let cand = json!({
            "source": "soulseek",
            "ext": "wav",
            "origin": {
                "username": "peer_dead",
                "filename": "Folder\\Song.wav",
                "size": file_sz,
                "has_free_upload_slot": true,
                "queue_length": 0
            },
            "fallback_peers": [{
                "username": "peer_alive",
                "filename": "Folder\\Song.wav",
                "size": file_sz,
                "has_free_upload_slot": true,
                "queue_length": 3
            }]
        });
        let out = a.download(&cand, &tmp.join("staged"), 60.0).await;
        assert_eq!(out.status, "ok", "{out:?}");
        assert!(out.sha256.is_some());
        assert!(out.duration_sec.is_some_and(|d| d > 24.0 && d < 26.0));
        let seen = tried.lock().unwrap().clone();
        assert!(seen.contains(&"peer_dead".to_owned()));
        assert!(seen.contains(&"peer_alive".to_owned()));
        assert!(Path::new(out.path.as_deref().unwrap()).is_file());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
