//! Pooled HTTP clients with per-connector proxy routing and DB-backed overrides.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use kwhale_core::config::{Settings, safe_url};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::{PgPool, Row as _};
use tokio::sync::RwLock;

pub const CHROME_UA: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProxyConfig {
    pub enabled: bool,
    pub default_proxy: String,
    pub overrides: BTreeMap<String, String>,
}

impl ProxyConfig {
    pub fn from_settings(settings: &Settings) -> Self {
        let default_proxy = if !settings.source_proxy_default.is_empty() {
            settings.source_proxy_default.clone()
        } else {
            settings.vpn_proxy.clone()
        };
        let mut overrides = settings.source_proxies.clone();
        if !settings.shazam_proxy.is_empty() {
            overrides
                .entry("shazam".to_owned())
                .or_insert_with(|| settings.shazam_proxy.clone());
        }
        Self {
            enabled: settings.proxy_enabled,
            default_proxy,
            overrides,
        }
    }
}

const MAX_HOST_BUCKETS: usize = 256;

#[derive(Debug, Clone)]
struct TokenBucket {
    tokens: f64,
    last: tokio::time::Instant,
    rate: f64,
    capacity: f64,
}

fn host_rate_limit(host: &str) -> (f64, f64) {
    let h = host.to_ascii_lowercase();
    if h.contains("api.vk.ru") || h.contains("api.vk.com") {
        (1.0, 5.0)
    } else if h.contains("itunes.apple.com") {
        (0.55, 15.0)
    } else if h.contains("musixmatch") {
        (0.5, 10.0)
    } else if h.contains("deezer") || h.contains("tidal") || h.contains("zvuk") {
        (5.0, 30.0)
    } else {
        (6.0, 12.0)
    }
}

fn is_disabled_proxy_sentinel(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "direct" | "none" | "off" | "false" | "0"
    )
}

/// Shared HTTP client pool with dynamic proxy routing (rustls + SOCKS5).
#[derive(Clone)]
pub struct HttpCore {
    config: Arc<RwLock<ProxyConfig>>,
    clients: Arc<RwLock<HashMap<String, reqwest::Client>>>,
    host_throttles: Arc<tokio::sync::Mutex<HashMap<String, TokenBucket>>>,
}

impl HttpCore {
    pub fn new(settings: &Settings) -> Self {
        Self {
            config: Arc::new(RwLock::new(ProxyConfig::from_settings(settings))),
            clients: Arc::new(RwLock::new(HashMap::new())),
            host_throttles: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
        }
    }

    /// Enforce per-host token-bucket throttling matching Python rate limits.
    pub async fn throttle(&self, host: &str) {
        let key = host.to_ascii_lowercase();
        let wait_dur = {
            let mut map = self.host_throttles.lock().await;
            let now = tokio::time::Instant::now();
            if map.len() >= MAX_HOST_BUCKETS && !map.contains_key(&key) {
                map.retain(|_, b| now.duration_since(b.last) < Duration::from_secs(300));
                if map.len() >= MAX_HOST_BUCKETS
                    && let Some(oldest_key) = map
                        .iter()
                        .min_by_key(|(_, b)| b.last)
                        .map(|(k, _)| k.clone())
                {
                    map.remove(&oldest_key);
                }
            }
            let (rate, cap) = host_rate_limit(&key);
            let bucket = map.entry(key).or_insert(TokenBucket {
                tokens: cap,
                last: now,
                rate,
                capacity: cap,
            });
            let elapsed = now.duration_since(bucket.last).as_secs_f64();
            bucket.tokens = (bucket.tokens + elapsed * bucket.rate).min(bucket.capacity);
            bucket.last = now;
            if bucket.tokens >= 1.0 {
                bucket.tokens -= 1.0;
                None
            } else {
                let deficit = 1.0 - bucket.tokens;
                bucket.tokens = 0.0;
                Some(Duration::from_secs_f64(deficit / bucket.rate))
            }
        };
        if let Some(dur) = wait_dur {
            tokio::time::sleep(dur).await;
        }
    }

    pub async fn load_proxy_settings(&self, pool: &PgPool) -> Result<(), sqlx::Error> {
        let row = sqlx::query(
            "SELECT enabled, default_proxy, overrides FROM proxy_settings WHERE id = 1",
        )
        .fetch_optional(pool)
        .await?;
        let Some(r) = row else {
            return Ok(());
        };
        let enabled: bool = r.try_get("enabled").unwrap_or(true);
        let default_proxy: String = r
            .try_get::<Option<String>, _>("default_proxy")
            .ok()
            .flatten()
            .unwrap_or_default();
        let raw_ov: Option<sqlx::types::Json<Value>> = r.try_get("overrides").ok().flatten();
        let mut overrides = BTreeMap::new();
        if let Some(sqlx::types::Json(Value::Object(map))) = raw_ov {
            for (k, v) in map {
                if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    overrides.insert(k.to_ascii_lowercase(), s.to_owned());
                }
            }
        }
        let mut cfg = self.config.write().await;
        cfg.enabled = enabled;
        cfg.default_proxy = default_proxy.trim().to_owned();
        cfg.overrides = overrides;
        self.clients.write().await.clear();
        Ok(())
    }

    pub async fn get_proxy_settings(&self) -> ProxyConfig {
        self.config.read().await.clone()
    }

    pub async fn update_proxy_settings(
        &self,
        pool: &PgPool,
        enabled: bool,
        default_proxy: String,
        overrides: BTreeMap<String, String>,
    ) -> Result<ProxyConfig, sqlx::Error> {
        let clean_default = default_proxy.trim().to_owned();
        let clean_ov: BTreeMap<String, String> = overrides
            .into_iter()
            .filter_map(|(k, v)| {
                let ck = k.trim().to_ascii_lowercase();
                let cv = v.trim().to_owned();
                (!ck.is_empty() && !cv.is_empty()).then_some((ck, cv))
            })
            .collect();
        let json_ov =
            serde_json::to_value(&clean_ov).unwrap_or_else(|_| Value::Object(Default::default()));

        sqlx::query(
            r#"
            INSERT INTO proxy_settings (id, enabled, default_proxy, overrides, updated_at)
            VALUES (1, $1, $2, $3, NOW())
            ON CONFLICT (id) DO UPDATE
            SET enabled = EXCLUDED.enabled,
                default_proxy = EXCLUDED.default_proxy,
                overrides = EXCLUDED.overrides,
                updated_at = NOW()
            "#,
        )
        .bind(enabled)
        .bind(&clean_default)
        .bind(sqlx::types::Json(json_ov))
        .execute(pool)
        .await?;

        let new_cfg = ProxyConfig {
            enabled,
            default_proxy: clean_default,
            overrides: clean_ov,
        };
        *self.config.write().await = new_cfg.clone();
        self.clients.write().await.clear();
        Ok(new_cfg)
    }

    pub async fn proxy_for(&self, bucket: &str) -> Option<String> {
        let cfg = self.config.read().await;
        if !cfg.enabled {
            return None;
        }
        let key = bucket.to_ascii_lowercase();
        if let Some(ov) = cfg.overrides.get(&key) {
            return if is_disabled_proxy_sentinel(ov) {
                None
            } else {
                Some(ov.clone())
            };
        }
        if matches!(key.as_str(), "yandex" | "vk" | "zvuk" | "icm" | "local") {
            return None;
        }
        (!cfg.default_proxy.is_empty()).then(|| cfg.default_proxy.clone())
    }

    /// Return `(has_alternate, alt_proxy)` for retrying transient upstream errors.
    pub async fn fallback_proxy_for(&self, bucket: &str) -> (bool, Option<String>) {
        let cfg = self.config.read().await;
        if !cfg.enabled || cfg.default_proxy.is_empty() {
            return (false, None);
        }
        drop(cfg);
        let current = self.proxy_for(bucket).await;
        if current.is_some() {
            (true, None)
        } else {
            let def = self.config.read().await.default_proxy.clone();
            (true, (!def.is_empty()).then_some(def))
        }
    }

    pub async fn client(&self, bucket: &str) -> reqwest::Client {
        let px = self.proxy_for(bucket).await;
        self.client_with_proxy(px.as_deref()).await
    }

    pub async fn client_with_proxy(&self, proxy: Option<&str>) -> reqwest::Client {
        let key = proxy.unwrap_or("direct").to_owned();
        if let Some(existing) = self.clients.read().await.get(&key).cloned() {
            return existing;
        }
        let mut builder = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(Duration::from_secs(30))
            .user_agent(CHROME_UA)
            .pool_max_idle_per_host(16)
            .pool_idle_timeout(Duration::from_secs(30));
        if let Some(px_url) = proxy.filter(|s| !s.is_empty()) {
            match reqwest::Proxy::all(px_url) {
                Ok(p) => builder = builder.proxy(p),
                Err(e) => {
                    tracing::warn!(proxy = %safe_url(px_url), error = %e, "invalid proxy URL; falling back to direct");
                }
            }
        }
        let client = builder.build().unwrap_or_else(|_| reqwest::Client::new());
        self.clients.write().await.insert(key, client.clone());
        client
    }
}

/// Map an upstream cover/media URL to its connector routing bucket.
pub fn connector_for_url(raw_url: &str) -> &'static str {
    let lower = raw_url.to_ascii_lowercase();
    if lower.contains("dzcdn.net") || lower.contains("deezer.com") {
        "deezer"
    } else if lower.contains("yandex.")
        || lower.contains("avatars.yandex.net")
        || lower.contains("yastatic.net")
    {
        "yandex"
    } else if lower.contains("vkuserphoto")
        || lower.contains("userapi.com")
        || lower.contains("vk.com")
        || lower.contains("vk.ru")
    {
        "vk"
    } else if lower.contains("itunes.apple.com") {
        "itunes"
    } else if lower.contains("mzstatic.com")
        || lower.contains("apple.com")
        || lower.contains("byicloud")
    {
        "icm"
    } else if lower.contains("qobuz.com") {
        "qobuz"
    } else if lower.contains("tidal.com") || lower.contains("wimpmusic") {
        "tidal"
    } else if lower.contains("sndcdn.com") || lower.contains("soundcloud.com") {
        "soundcloud"
    } else if lower.contains("youtube.com")
        || lower.contains("youtu.be")
        || lower.contains("googleusercontent.com")
        || lower.contains("ggpht.com")
        || lower.contains("ytimg.com")
        || lower.contains("googlevideo.com")
    {
        "ytmusic"
    } else if lower.contains("zvuk.com") {
        "zvuk"
    } else {
        "providers"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_urls_to_expected_connector_buckets() {
        assert_eq!(
            connector_for_url("https://e-cdns-images.dzcdn.net/images/cover/abc/500x500.jpg"),
            "deezer"
        );
        assert_eq!(
            connector_for_url("https://avatars.yandex.net/get-music-content/1/m"),
            "yandex"
        );
        assert_eq!(
            connector_for_url("https://sun9-1.userapi.com/impg/foo.jpg"),
            "vk"
        );
        assert_eq!(
            connector_for_url("https://is1-ssl.mzstatic.com/image/thumb/x.jpg"),
            "icm"
        );
        assert_eq!(
            connector_for_url("https://i.ytimg.com/vi/abc/maxresdefault.jpg"),
            "ytmusic"
        );
        assert_eq!(
            connector_for_url("https://example.org/cover.png"),
            "providers"
        );
        assert_eq!(
            connector_for_url("https://www.youtube.com/watch?v=abc"),
            "ytmusic"
        );
        assert_eq!(
            connector_for_url("https://itunes.apple.com/search?term=test"),
            "itunes"
        );
    }
}
