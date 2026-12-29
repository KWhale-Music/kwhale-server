//! Streaming HTTP primary pass-through with bounded async read-only shadow mirroring.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::header::{HeaderName, HeaderValue, RANGE};
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use chrono::Utc;
use kwhale_core::config::safe_url;
use serde::Serialize;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;

const MAX_RECENT_MISMATCHES: usize = 50;
const SHADOW_STREAM_RANGE: &str = "bytes=0-65535";

#[derive(Debug, Clone)]
pub struct ShadowTeeConfig {
    pub listen: String,
    pub primary_url: String,
    pub shadow_url: String,
    pub stats_listen: String,
    pub log_path: Option<PathBuf>,
    pub max_inflight: usize,
    pub shadow_timeout_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct DiffEntry {
    ts: String,
    method: String,
    path: String,
    primary_status: u16,
    shadow_status: Option<u16>,
    primary_ms: u64,
    shadow_ms: u64,
    error: Option<String>,
}

struct Metrics {
    started_at: String,
    total_primary: AtomicU64,
    health_counter: AtomicU64,
    mirrored_eligible: AtomicU64,
    mirrored_ok: AtomicU64,
    status_mismatch: AtomicU64,
    shadow_5xx: AtomicU64,
    shadow_err: AtomicU64,
    dropped_saturated: AtomicU64,
    primary_ms_sum: AtomicU64,
    primary_ms_cnt: AtomicU64,
    shadow_ms_sum: AtomicU64,
    shadow_ms_cnt: AtomicU64,
    recent_mismatches: Mutex<VecDeque<DiffEntry>>,
}

impl Metrics {
    fn new() -> Self {
        Self {
            started_at: Utc::now().to_rfc3339(),
            total_primary: AtomicU64::new(0),
            health_counter: AtomicU64::new(0),
            mirrored_eligible: AtomicU64::new(0),
            mirrored_ok: AtomicU64::new(0),
            status_mismatch: AtomicU64::new(0),
            shadow_5xx: AtomicU64::new(0),
            shadow_err: AtomicU64::new(0),
            dropped_saturated: AtomicU64::new(0),
            primary_ms_sum: AtomicU64::new(0),
            primary_ms_cnt: AtomicU64::new(0),
            shadow_ms_sum: AtomicU64::new(0),
            shadow_ms_cnt: AtomicU64::new(0),
            recent_mismatches: Mutex::new(VecDeque::with_capacity(MAX_RECENT_MISMATCHES)),
        }
    }

    fn record_mismatch(&self, entry: DiffEntry) {
        if let Ok(mut q) = self.recent_mismatches.lock() {
            if q.len() >= MAX_RECENT_MISMATCHES {
                q.pop_front();
            }
            q.push_back(entry);
        }
    }

    fn snapshot(&self) -> serde_json::Value {
        let p_cnt = self.primary_ms_cnt.load(Ordering::Relaxed);
        let s_cnt = self.shadow_ms_cnt.load(Ordering::Relaxed);
        let avg_primary_ms = if p_cnt > 0 {
            self.primary_ms_sum.load(Ordering::Relaxed) as f64 / p_cnt as f64
        } else {
            0.0
        };
        let avg_shadow_ms = if s_cnt > 0 {
            self.shadow_ms_sum.load(Ordering::Relaxed) as f64 / s_cnt as f64
        } else {
            0.0
        };
        let recent: Vec<DiffEntry> = self
            .recent_mismatches
            .lock()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default();
        serde_json::json!({
            "startedAt": self.started_at,
            "totalPrimary": self.total_primary.load(Ordering::Relaxed),
            "mirroredEligible": self.mirrored_eligible.load(Ordering::Relaxed),
            "mirroredOk": self.mirrored_ok.load(Ordering::Relaxed),
            "statusMismatch": self.status_mismatch.load(Ordering::Relaxed),
            "shadow5xx": self.shadow_5xx.load(Ordering::Relaxed),
            "shadowErr": self.shadow_err.load(Ordering::Relaxed),
            "droppedSaturated": self.dropped_saturated.load(Ordering::Relaxed),
            "avgPrimaryMs": (avg_primary_ms * 100.0).round() / 100.0,
            "avgShadowMs": (avg_shadow_ms * 100.0).round() / 100.0,
            "recentMismatches": recent,
        })
    }
}

#[derive(Clone)]
struct TeeState {
    primary_base: String,
    shadow_base: String,
    primary_client: reqwest::Client,
    shadow_client: reqwest::Client,
    sem: Arc<Semaphore>,
    metrics: Arc<Metrics>,
    log_file: Arc<Mutex<Option<File>>>,
}

impl TeeState {
    fn new(cfg: &ShadowTeeConfig) -> Result<Self> {
        let primary_client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_gzip()
            .no_deflate()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .context("build primary reqwest client")?;
        let shadow_client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_gzip()
            .no_deflate()
            .connect_timeout(Duration::from_millis(500))
            .timeout(Duration::from_millis(cfg.shadow_timeout_ms.max(500)))
            .build()
            .context("build shadow reqwest client")?;

        let log_file = if let Some(path) = &cfg.log_path {
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let mut oo = OpenOptions::new();
            oo.create(true).append(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                oo.mode(0o600);
            }
            let f = oo
                .open(path)
                .with_context(|| format!("open shadow diff log {}", path.display()))?;
            Some(f)
        } else {
            None
        };

        Ok(Self {
            primary_base: cfg.primary_url.trim_end_matches('/').to_owned(),
            shadow_base: cfg.shadow_url.trim_end_matches('/').to_owned(),
            primary_client,
            shadow_client,
            sem: Arc::new(Semaphore::new(cfg.max_inflight.max(1))),
            metrics: Arc::new(Metrics::new()),
            log_file: Arc::new(Mutex::new(log_file)),
        })
    }

    fn write_log(&self, entry: &DiffEntry) {
        if let Ok(mut guard) = self.log_file.lock()
            && let Some(file) = guard.as_mut()
            && let Ok(line) = serde_json::to_string(entry)
        {
            let _ = writeln!(file, "{line}");
            let _ = file.flush();
        }
    }
}

fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name,
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
    )
}

fn copy_request_headers(src: &HeaderMap, drop_host: bool) -> reqwest::header::HeaderMap {
    let mut dst = reqwest::header::HeaderMap::new();
    for (name, val) in src {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop(&lower) || (drop_host && lower == "host") {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (
            reqwest::header::HeaderName::from_bytes(name.as_str().as_bytes()),
            reqwest::header::HeaderValue::from_bytes(val.as_bytes()),
        ) {
            dst.append(hn, hv);
        }
    }
    dst
}

fn copy_response_headers(src: &reqwest::header::HeaderMap) -> HeaderMap {
    let mut dst = HeaderMap::new();
    for (name, val) in src {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop(&lower) {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(val.as_bytes()),
        ) {
            dst.append(hn, hv);
        }
    }
    dst
}

fn should_mirror_health(path: &str, counter: &AtomicU64) -> bool {
    if matches!(path, "/v1/health" | "/share/health" | "/healthz") {
        let n = counter.fetch_add(1, Ordering::Relaxed);
        return n.is_multiple_of(50);
    }
    true
}

fn is_track_stream_path(path: &str) -> bool {
    let mut parts = path.split('/').filter(|s| !s.is_empty());
    matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some("v1"), Some("tracks"), Some(_), Some("stream"))
    )
}

fn cap_shadow_range_if_needed(path: &str, headers: &mut reqwest::header::HeaderMap) {
    if !is_track_stream_path(path) {
        return;
    }
    let needs_cap = match headers.get(RANGE).and_then(|v| v.to_str().ok()) {
        None => true,
        Some(raw) => {
            if let Some(spec) = raw.strip_prefix("bytes=")
                && let Some((start_s, end_s)) = spec.split_once('-')
                && let (Ok(start), Ok(end)) = (start_s.parse::<u64>(), end_s.parse::<u64>())
            {
                end.saturating_sub(start) > 131_072
            } else {
                true
            }
        }
    };
    if needs_cap {
        headers.insert(RANGE, HeaderValue::from_static(SHADOW_STREAM_RANGE));
    }
}

async fn proxy_handler(State(state): State<TeeState>, req: Request<Body>) -> Response {
    let (parts, body) = req.into_parts();
    let method = parts.method;
    let path_only = parts.uri.path().to_owned();
    let path_and_query = parts
        .uri
        .path_and_query()
        .map(|pq| pq.as_str().to_owned())
        .unwrap_or_else(|| path_only.clone());

    state.metrics.total_primary.fetch_add(1, Ordering::Relaxed);

    let mirror_eligible = matches!(method, Method::GET | Method::HEAD)
        && should_mirror_health(&path_only, &state.metrics.health_counter);

    let shadow_headers = if mirror_eligible {
        let mut h = copy_request_headers(&parts.headers, true);
        cap_shadow_range_if_needed(&path_only, &mut h);
        Some(h)
    } else {
        None
    };

    let primary_headers = copy_request_headers(&parts.headers, false);
    let primary_target = format!("{}{}", state.primary_base, path_and_query);
    let primary_method =
        reqwest::Method::from_bytes(method.as_str().as_bytes()).unwrap_or(reqwest::Method::GET);

    let started = Instant::now();
    let primary_resp = state
        .primary_client
        .request(primary_method, &primary_target)
        .headers(primary_headers)
        .body(reqwest::Body::wrap_stream(body.into_data_stream()))
        .send()
        .await;
    let primary_ms = started.elapsed().as_millis() as u64;
    state
        .metrics
        .primary_ms_sum
        .fetch_add(primary_ms, Ordering::Relaxed);
    state.metrics.primary_ms_cnt.fetch_add(1, Ordering::Relaxed);

    let Ok(upstream) = primary_resp else {
        let err = primary_resp.unwrap_err().without_url();
        tracing::warn!(error = %err, path = %safe_url(&path_and_query), "shadow-tee primary upstream error");
        return (StatusCode::BAD_GATEWAY, "primary upstream unavailable").into_response();
    };

    let primary_status = upstream.status().as_u16();

    if let Some(s_headers) = shadow_headers {
        state
            .metrics
            .mirrored_eligible
            .fetch_add(1, Ordering::Relaxed);
        match Arc::clone(&state.sem).try_acquire_owned() {
            Ok(permit) => {
                let s_state = state.clone();
                let s_method = method.clone();
                let s_pq = path_and_query.clone();
                tokio::spawn(async move {
                    let _permit = permit;
                    let s_target = format!("{}{}", s_state.shadow_base, s_pq);
                    let req_method = reqwest::Method::from_bytes(s_method.as_str().as_bytes())
                        .unwrap_or(reqwest::Method::GET);
                    let s_started = Instant::now();
                    let res = s_state
                        .shadow_client
                        .request(req_method, &s_target)
                        .headers(s_headers)
                        .send()
                        .await;
                    let shadow_ms = s_started.elapsed().as_millis() as u64;
                    s_state
                        .metrics
                        .shadow_ms_sum
                        .fetch_add(shadow_ms, Ordering::Relaxed);
                    s_state
                        .metrics
                        .shadow_ms_cnt
                        .fetch_add(1, Ordering::Relaxed);

                    let redacted = safe_url(&s_pq);
                    match res {
                        Ok(sr) => {
                            let s_status = sr.status().as_u16();
                            if s_status >= 500 {
                                s_state.metrics.shadow_5xx.fetch_add(1, Ordering::Relaxed);
                            }
                            if s_status == primary_status {
                                s_state.metrics.mirrored_ok.fetch_add(1, Ordering::Relaxed);
                            } else {
                                s_state
                                    .metrics
                                    .status_mismatch
                                    .fetch_add(1, Ordering::Relaxed);
                                let entry = DiffEntry {
                                    ts: Utc::now().to_rfc3339(),
                                    method: s_method.to_string(),
                                    path: redacted,
                                    primary_status,
                                    shadow_status: Some(s_status),
                                    primary_ms,
                                    shadow_ms,
                                    error: None,
                                };
                                s_state.write_log(&entry);
                                s_state.metrics.record_mismatch(entry);
                            }
                        }
                        Err(err) => {
                            let clean_err = err.without_url().to_string();
                            s_state.metrics.shadow_err.fetch_add(1, Ordering::Relaxed);
                            let entry = DiffEntry {
                                ts: Utc::now().to_rfc3339(),
                                method: s_method.to_string(),
                                path: redacted,
                                primary_status,
                                shadow_status: None,
                                primary_ms,
                                shadow_ms,
                                error: Some(clean_err),
                            };
                            s_state.write_log(&entry);
                            s_state.metrics.record_mismatch(entry);
                        }
                    }
                });
            }
            Err(_) => {
                state
                    .metrics
                    .dropped_saturated
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    let status = StatusCode::from_u16(primary_status).unwrap_or(StatusCode::BAD_GATEWAY);
    let resp_headers = copy_response_headers(upstream.headers());
    let mut resp = Response::builder()
        .status(status)
        .body(Body::from_stream(upstream.bytes_stream()))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    *resp.headers_mut() = resp_headers;
    resp
}

async fn stats_handler(State(state): State<TeeState>) -> impl IntoResponse {
    axum::Json(state.metrics.snapshot())
}

pub async fn run(
    cfg: ShadowTeeConfig,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) -> Result<()> {
    let state = TeeState::new(&cfg)?;
    let proxy_app = Router::new()
        .fallback(proxy_handler)
        .with_state(state.clone());
    let stats_app = Router::new()
        .route("/stats", get(stats_handler))
        .route("/health", get(|| async { "ok" }))
        .with_state(state);

    let proxy_listener = TcpListener::bind(&cfg.listen)
        .await
        .with_context(|| format!("bind shadow-tee listen {}", cfg.listen))?;
    let stats_listener = TcpListener::bind(&cfg.stats_listen)
        .await
        .with_context(|| format!("bind shadow-tee stats {}", cfg.stats_listen))?;

    tracing::info!(
        listen = %cfg.listen,
        stats = %cfg.stats_listen,
        primary = %cfg.primary_url,
        shadow = %cfg.shadow_url,
        max_inflight = cfg.max_inflight,
        "starting kwhale-server shadow-tee"
    );

    let mut rx1 = shutdown.clone();
    let p_srv = axum::serve(proxy_listener, proxy_app).with_graceful_shutdown(async move {
        let _ = rx1.changed().await;
    });
    let s_srv = axum::serve(stats_listener, stats_app).with_graceful_shutdown(async move {
        let _ = shutdown.changed().await;
    });

    let (r1, r2) = tokio::join!(p_srv, s_srv);
    r1?;
    r2?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use std::time::{SystemTime, UNIX_EPOCH};

    async fn spawn_router(app: Router) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn forwards_primary_mirrors_safe_gets_caps_range_and_redacts_logs() {
        let shadow_posts = Arc::new(AtomicU64::new(0));
        let shadow_range = Arc::new(Mutex::new(String::new()));
        let sp = Arc::clone(&shadow_posts);
        let sr = Arc::clone(&shadow_range);

        let primary_url = spawn_router(
            Router::new()
                .route("/ok", get(|| async { (StatusCode::OK, "primary-ok") }))
                .route("/diff", get(|| async { (StatusCode::OK, "primary-200") }))
                .route(
                    "/v1/tracks/42/stream",
                    get(|| async { (StatusCode::PARTIAL_CONTENT, "audio-chunk") }),
                )
                .route(
                    "/mutate",
                    post(|| async { (StatusCode::CREATED, "mutated") }),
                ),
        )
        .await;

        let shadow_url = spawn_router(
            Router::new()
                .route("/ok", get(|| async { (StatusCode::OK, "shadow-ok") }))
                .route(
                    "/diff",
                    get(|| async { (StatusCode::INTERNAL_SERVER_ERROR, "boom") }),
                )
                .route(
                    "/v1/tracks/42/stream",
                    get(move |headers: HeaderMap| {
                        let sr = Arc::clone(&sr);
                        async move {
                            if let Some(v) = headers.get(RANGE).and_then(|v| v.to_str().ok()) {
                                *sr.lock().unwrap() = v.to_owned();
                            }
                            (StatusCode::PARTIAL_CONTENT, "shadow-chunk")
                        }
                    }),
                )
                .route(
                    "/mutate",
                    post(move || {
                        let sp = Arc::clone(&sp);
                        async move {
                            sp.fetch_add(1, Ordering::Relaxed);
                            StatusCode::CREATED
                        }
                    }),
                ),
        )
        .await;

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let log_path = std::env::temp_dir().join(format!("kwhale-tee-test-{nanos}.jsonl"));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tee_addr = listener.local_addr().unwrap();
        let cfg = ShadowTeeConfig {
            listen: tee_addr.to_string(),
            primary_url,
            shadow_url,
            stats_listen: "127.0.0.1:0".to_owned(),
            log_path: Some(log_path.clone()),
            max_inflight: 4,
            shadow_timeout_ms: 2000,
        };
        let state = TeeState::new(&cfg).unwrap();
        let tee_app = Router::new()
            .fallback(proxy_handler)
            .with_state(state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(listener, tee_app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{tee_addr}");

        // Matching GET
        let r_ok = client
            .get(format!("{base}/ok"))
            .header("authorization", "Bearer super-secret-jwt")
            .send()
            .await
            .unwrap();
        assert_eq!(r_ok.status(), StatusCode::OK);
        assert_eq!(r_ok.text().await.unwrap(), "primary-ok");

        // Mismatching GET with sensitive query param
        let r_diff = client
            .get(format!("{base}/diff?token=secret123&foo=bar"))
            .send()
            .await
            .unwrap();
        assert_eq!(r_diff.status(), StatusCode::OK);
        assert_eq!(r_diff.text().await.unwrap(), "primary-200");

        // Stream GET without Range -> shadow must receive capped Range
        let r_stream = client
            .get(format!("{base}/v1/tracks/42/stream"))
            .send()
            .await
            .unwrap();
        assert_eq!(r_stream.status(), StatusCode::PARTIAL_CONTENT);

        // POST must NEVER be mirrored
        let r_post = client.post(format!("{base}/mutate")).send().await.unwrap();
        assert_eq!(r_post.status(), StatusCode::CREATED);

        // Wait briefly for async shadow tasks
        tokio::time::sleep(Duration::from_millis(200)).await;

        assert_eq!(shadow_posts.load(Ordering::Relaxed), 0);
        assert_eq!(*shadow_range.lock().unwrap(), SHADOW_STREAM_RANGE);

        let snap = state.metrics.snapshot();
        assert_eq!(snap["totalPrimary"], 4);
        assert_eq!(snap["mirroredEligible"], 3);
        assert_eq!(snap["mirroredOk"], 2);
        assert_eq!(snap["statusMismatch"], 1);
        assert_eq!(snap["shadow5xx"], 1);

        let log_text = fs::read_to_string(&log_path).unwrap();
        assert!(log_text.contains("token=[REDACTED]"));
        assert!(!log_text.contains("secret123"));
        assert!(!log_text.contains("super-secret-jwt"));
        let _ = fs::remove_file(&log_path);
    }

    #[tokio::test]
    async fn primary_succeeds_when_shadow_is_down() {
        let primary_url = spawn_router(Router::new().route("/ok", get(|| async { "alive" }))).await;
        // Pick an unused closed port
        let tmp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = tmp.local_addr().unwrap().port();
        drop(tmp);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tee_addr = listener.local_addr().unwrap();
        let cfg = ShadowTeeConfig {
            listen: tee_addr.to_string(),
            primary_url,
            shadow_url: format!("http://127.0.0.1:{closed_port}"),
            stats_listen: "127.0.0.1:0".to_owned(),
            log_path: None,
            max_inflight: 2,
            shadow_timeout_ms: 800,
        };
        let state = TeeState::new(&cfg).unwrap();
        let tee_app = Router::new()
            .fallback(proxy_handler)
            .with_state(state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(listener, tee_app).await;
        });

        let r = reqwest::get(format!("http://{tee_addr}/ok")).await.unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        assert_eq!(r.text().await.unwrap(), "alive");
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(state.metrics.shadow_err.load(Ordering::Relaxed), 1);
    }
}
