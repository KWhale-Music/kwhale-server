//! Two-wave singleflight search service with DB `search_cache`, circuit breaker, and Q9 upsert.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use kwhale_connectors::source_accounts::enabled_connectors_with_settings;
use kwhale_connectors::{AlbumMeta, ArtistMeta, Connector, ConnectorRegistry, TrackMeta};
use kwhale_core::config::Settings;
use kwhale_media::upsert::{upsert_albums, upsert_artists, upsert_track_metas};
use serde_json::Value;
use sha2::{Digest as _, Sha256};
use sqlx::{PgPool, Row as _};
use tokio::sync::{Mutex as AsyncMutex, Semaphore};

const CONNECTOR_TIMEOUT: Duration = Duration::from_millis(5500);
const FIRST_WAVE_TIMEOUT: Duration = Duration::from_millis(1500);
const WAIT_ALL_TIMEOUT: Duration = Duration::from_millis(6000);
const CB_THRESHOLD: u32 = 3;
const CB_COOLDOWN: Duration = Duration::from_secs(60);
const RESULT_CACHE_MAX: usize = 200;
const FULL_RESULT_TTL: Duration = Duration::from_secs(600);
const PARTIAL_RESULT_TTL: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Default)]
pub struct SearchOutcome {
    pub track_ids: Vec<i64>,
    pub album_ids: Vec<i64>,
    pub artist_ids: Vec<i64>,
    pub partial: bool,
}

type CbStateMap = Arc<Mutex<HashMap<String, (u32, Option<Instant>)>>>;
type InflightMap =
    Arc<AsyncMutex<HashMap<String, tokio::sync::watch::Sender<Option<SearchOutcome>>>>>;

struct InflightGuard {
    map: InflightMap,
    key: String,
    tx: tokio::sync::watch::Sender<Option<SearchOutcome>>,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.map.try_lock() {
            guard.remove(&self.key);
        } else {
            let map = self.map.clone();
            let key = std::mem::take(&mut self.key);
            if let Ok(h) = tokio::runtime::Handle::try_current() {
                h.spawn(async move {
                    map.lock().await.remove(&key);
                });
            }
        }
    }
}

#[derive(Clone)]
pub struct SearchService {
    cb_state: CbStateMap,
    sems: Arc<Mutex<HashMap<String, Arc<Semaphore>>>>,
    result_cache: Arc<Mutex<lru::LruCache<String, (Instant, SearchOutcome)>>>,
    inflight: InflightMap,
    persist_lock: Arc<AsyncMutex<()>>,
}

impl Default for SearchService {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchService {
    pub fn new() -> Self {
        let cap = NonZeroUsize::new(RESULT_CACHE_MAX).expect("non-zero");
        Self {
            cb_state: Arc::new(Mutex::new(HashMap::new())),
            sems: Arc::new(Mutex::new(HashMap::new())),
            result_cache: Arc::new(Mutex::new(lru::LruCache::new(cap))),
            inflight: Arc::new(AsyncMutex::new(HashMap::new())),
            persist_lock: Arc::new(AsyncMutex::new(())),
        }
    }

    fn is_cb_open(&self, name: &str) -> bool {
        let mut map = self.cb_state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, Some(until))) = map.get(name) {
            if Instant::now() < *until {
                return true;
            }
            map.remove(name);
        }
        false
    }

    fn record_cb_ok(&self, name: &str) {
        self.cb_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(name);
    }

    fn record_cb_fail(&self, name: &str) {
        let mut map = self.cb_state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(name.to_owned()).or_insert((0, None));
        entry.0 += 1;
        if entry.0 >= CB_THRESHOLD {
            entry.1 = Some(Instant::now() + CB_COOLDOWN);
            tracing::warn!(connector = %name, fails = entry.0, "search circuit opened for 60s");
        }
    }

    fn connector_sem(&self, name: &str) -> Arc<Semaphore> {
        let mut map = self.sems.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(name.to_owned())
            .or_insert_with(|| Arc::new(Semaphore::new(3)))
            .clone()
    }

    fn escape_like(s: &str) -> String {
        s.replace('\\', "\\\\")
            .replace('%', "\\%")
            .replace('_', "\\_")
    }

    pub async fn search_local_track_ids(
        &self,
        pool: &PgPool,
        query: &str,
        limit: i64,
        local_only_source: bool,
    ) -> Result<Vec<i64>, sqlx::Error> {
        let pattern = format!("%{}%", Self::escape_like(query.trim()));
        let sql = if local_only_source {
            r#"
            SELECT t.id FROM tracks t
            WHERE EXISTS (SELECT 1 FROM track_sources s WHERE s.track_id = t.id AND s.connector = 'local' AND s.available)
              AND (t.title ILIKE $1 ESCAPE '\' OR t.artists_text ILIKE $1 ESCAPE '\')
            ORDER BY t.last_seen_at DESC NULLS LAST, t.id DESC
            LIMIT $2
            "#
        } else {
            r#"
            SELECT t.id FROM tracks t
            WHERE t.title ILIKE $1 ESCAPE '\' OR t.artists_text ILIKE $1 ESCAPE '\' OR COALESCE(t.album, '') ILIKE $1 ESCAPE '\'
            ORDER BY EXISTS (SELECT 1 FROM track_sources s WHERE s.track_id = t.id AND s.connector = 'local' AND s.available) DESC,
                     t.last_seen_at DESC NULLS LAST, t.id DESC
            LIMIT $2
            "#
        };
        let rows = sqlx::query(sql)
            .bind(&pattern)
            .bind(limit.clamp(1, 100))
            .fetch_all(pool)
            .await?;
        Ok(rows
            .into_iter()
            .filter_map(|r| r.try_get("id").ok())
            .collect())
    }

    pub async fn search_local_album_ids(
        &self,
        pool: &PgPool,
        query: &str,
        limit: i64,
    ) -> Result<Vec<i64>, sqlx::Error> {
        let pattern = format!("%{}%", Self::escape_like(query.trim()));
        let rows = sqlx::query(
            r#"
            SELECT a.id FROM albums a
            JOIN artists ar ON ar.id = a.artist_id
            WHERE a.title ILIKE $1 ESCAPE '\' OR ar.name ILIKE $1 ESCAPE '\'
            ORDER BY EXISTS (SELECT 1 FROM favorite_albums fa WHERE fa.album_id = a.id) DESC,
                     a.year DESC NULLS LAST, a.id DESC
            LIMIT $2
            "#,
        )
        .bind(&pattern)
        .bind(limit.clamp(1, 100))
        .fetch_all(pool)
        .await?;
        Ok(rows
            .into_iter()
            .filter_map(|r| r.try_get("id").ok())
            .collect())
    }

    pub async fn search_local_artist_ids(
        &self,
        pool: &PgPool,
        query: &str,
        limit: i64,
    ) -> Result<Vec<i64>, sqlx::Error> {
        let pattern = format!("%{}%", Self::escape_like(query.trim()));
        let rows = sqlx::query(
            r#"
            SELECT ar.id FROM artists ar
            WHERE ar.name ILIKE $1 ESCAPE '\'
            ORDER BY EXISTS (SELECT 1 FROM favorite_artists fa WHERE fa.artist_id = ar.id) DESC,
                     ar.id DESC
            LIMIT $2
            "#,
        )
        .bind(&pattern)
        .bind(limit.clamp(1, 100))
        .fetch_all(pool)
        .await?;
        Ok(rows
            .into_iter()
            .filter_map(|r| r.try_get("id").ok())
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn search_remote(
        &self,
        pool: &PgPool,
        settings: &Settings,
        registry: &ConnectorRegistry,
        query: &str,
        limit: usize,
        wait_all: bool,
        section: &str,
    ) -> SearchOutcome {
        let clean_q = query.trim().to_owned();
        if clean_q.is_empty() {
            return SearchOutcome::default();
        }
        let cache_key = format!("{}|{limit}|{section}|{wait_all}", clean_q.to_lowercase());
        {
            let mut rc = self.result_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((exp, outcome)) = rc.get(&cache_key)
                && *exp > Instant::now()
            {
                return outcome.clone();
            }
        }

        // Singleflight: coalesce concurrent identical searches onto one fan-out + upsert.
        let mut inflight_rx = None;
        let inflight_guard = {
            let mut inf = self.inflight.lock().await;
            if let Some(tx) = inf.get(&cache_key) {
                inflight_rx = Some(tx.subscribe());
                None
            } else {
                let (tx, _rx) = tokio::sync::watch::channel(None);
                inf.insert(cache_key.clone(), tx.clone());
                Some(InflightGuard {
                    map: self.inflight.clone(),
                    key: cache_key.clone(),
                    tx,
                })
            }
        };
        if let Some(mut rx) = inflight_rx {
            loop {
                if let Some(done) = rx.borrow().clone() {
                    return done;
                }
                if rx.changed().await.is_err() {
                    break;
                }
            }
            let mut rc = self.result_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((exp, outcome)) = rc.get(&cache_key)
                && *exp > Instant::now()
            {
                return outcome.clone();
            }
            return SearchOutcome {
                partial: true,
                ..Default::default()
            };
        }

        let extra_names: Vec<String> = registry.names();
        let enabled = enabled_connectors_with_settings(pool, Some(settings), &extra_names)
            .await
            .unwrap_or_default();
        let active: Vec<Arc<dyn Connector>> = registry
            .active()
            .into_iter()
            .filter(|c| enabled.contains(c.name()))
            .collect();
        if active.is_empty() {
            return SearchOutcome::default();
        }

        let want_tracks = matches!(section, "all" | "tracks");
        let want_albums = matches!(section, "all" | "albums");
        let want_artists = matches!(section, "all" | "artists");

        let wave_timeout = if wait_all {
            WAIT_ALL_TIMEOUT
        } else {
            FIRST_WAVE_TIMEOUT
        };

        let mut join_set = tokio::task::JoinSet::new();
        for conn in active {
            let name = conn.name().to_owned();
            if self.is_cb_open(&name) {
                continue;
            }
            let sem = self.connector_sem(&name);
            let pool_c = pool.clone();
            let q_c = clean_q.clone();
            let ttl_h = settings.search_cache_ttl_hours as i32;
            let svc = self.clone();
            join_set.spawn(async move {
                if !conn.is_available().await {
                    return (Vec::new(), Vec::new(), Vec::new());
                }
                let mut tracks = Vec::new();
                let mut albums = Vec::new();
                let mut artists = Vec::new();
                if want_tracks {
                    tracks = svc
                        .fetch_cached_tracks(&pool_c, &*conn, &q_c, limit, ttl_h, &sem)
                        .await;
                }
                if want_albums {
                    albums = conn.search_albums(&q_c, limit).await.unwrap_or_default();
                }
                if want_artists {
                    artists = conn.search_artists(&q_c, limit).await.unwrap_or_default();
                }
                (tracks, albums, artists)
            });
        }

        let mut all_tracks: Vec<TrackMeta> = Vec::new();
        let mut all_albums: Vec<AlbumMeta> = Vec::new();
        let mut all_artists: Vec<ArtistMeta> = Vec::new();
        let mut partial = false;

        let deadline = tokio::time::Instant::now() + wave_timeout;
        while !join_set.is_empty() {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            if rem.is_zero() {
                partial = true;
                join_set.abort_all();
                break;
            }
            match tokio::time::timeout(rem, join_set.join_next()).await {
                Ok(Some(Ok((t, al, ar)))) => {
                    all_tracks.extend(t);
                    all_albums.extend(al);
                    all_artists.extend(ar);
                }
                Ok(Some(Err(_))) => {}
                Ok(None) => break,
                Err(_) => {
                    partial = true;
                    join_set.abort_all();
                    break;
                }
            }
        }

        let mut outcome = SearchOutcome {
            partial,
            ..Default::default()
        };

        if !all_tracks.is_empty() || !all_albums.is_empty() || !all_artists.is_empty() {
            let _guard = self.persist_lock.lock().await;
            if !all_tracks.is_empty()
                && let Ok(ids) = upsert_track_metas(pool, all_tracks).await
            {
                outcome.track_ids = dedup_i64(ids);
            }
            if !all_albums.is_empty()
                && let Ok(ids) = upsert_albums(pool, all_albums).await
            {
                outcome.album_ids = dedup_i64(ids);
            }
            if !all_artists.is_empty()
                && let Ok(ids) = upsert_artists(pool, all_artists).await
            {
                outcome.artist_ids = dedup_i64(ids);
            }
        }

        let ttl = if outcome.partial {
            PARTIAL_RESULT_TTL
        } else {
            FULL_RESULT_TTL
        };
        self.result_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(cache_key, (Instant::now() + ttl, outcome.clone()));
        if let Some(guard) = inflight_guard {
            let _ = guard.tx.send(Some(outcome.clone()));
        }

        outcome
    }

    async fn fetch_cached_tracks(
        &self,
        pool: &PgPool,
        conn: &dyn Connector,
        query: &str,
        limit: usize,
        ttl_hours: i32,
        sem: &Semaphore,
    ) -> Vec<TrackMeta> {
        let cname = conn.name();
        let mut h = Sha256::new();
        h.update(format!("{cname}::{query}::{limit}").as_bytes());
        let key = hex::encode(h.finalize());

        if let Ok(Some(r)) = sqlx::query(
            "SELECT result_json FROM search_cache WHERE cache_key = $1 AND expires_at > NOW()",
        )
        .bind(&key)
        .fetch_optional(pool)
        .await
            && let Ok(Some(sqlx::types::Json(val))) =
                r.try_get::<Option<sqlx::types::Json<Value>>, _>("result_json")
            && let Ok(metas) = serde_json::from_value::<Vec<TrackMeta>>(val)
        {
            return metas;
        }

        let Ok(_permit) = sem.acquire().await else {
            return Vec::new();
        };
        match tokio::time::timeout(CONNECTOR_TIMEOUT, conn.search(query, limit)).await {
            Ok(Ok(metas)) => {
                self.record_cb_ok(cname);
                if !metas.is_empty()
                    && let Ok(val) = serde_json::to_value(&metas)
                {
                    let _ = sqlx::query(
                        r#"
                        INSERT INTO search_cache (cache_key, connector, result_json, expires_at)
                        VALUES ($1, $2, $3, NOW() + make_interval(hours => $4))
                        ON CONFLICT (cache_key) DO UPDATE
                        SET result_json = EXCLUDED.result_json, expires_at = EXCLUDED.expires_at
                        "#,
                    )
                    .bind(&key)
                    .bind(cname)
                    .bind(sqlx::types::Json(val))
                    .bind(ttl_hours.max(1))
                    .execute(pool)
                    .await;
                }
                metas
            }
            _ => {
                self.record_cb_fail(cname);
                Vec::new()
            }
        }
    }
}

fn dedup_i64(input: Vec<i64>) -> Vec<i64> {
    let mut seen = HashSet::new();
    input.into_iter().filter(|id| seen.insert(*id)).collect()
}
