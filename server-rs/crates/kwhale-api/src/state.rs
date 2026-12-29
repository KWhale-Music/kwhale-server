//! Shared application state for the HTTP API server.

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use kwhale_connectors::ConnectorRegistry;
use kwhale_connectors::httpcore::HttpCore;
use kwhale_core::auth::BruteForceThrottle;
use kwhale_core::config::Settings;
use kwhale_media::images::ImageService;
use kwhale_media::share_card::ShareCardService;
use kwhale_media::stream::StreamService;
use kwhale_media::transcode::TranscodeManager;
use kwhale_rec::mixes::RecEngine;
use lru::LruCache;
use sqlx::postgres::PgRow;
use sqlx::{PgPool, Row as _};

use crate::search_service::SearchService;

const USER_CACHE_TTL: Duration = Duration::from_secs(30);
const USER_CACHE_MAX: usize = 512;

/// Subset of `users` table row held in auth cache and request extractors.
#[derive(Debug, Clone)]
pub struct UserRow {
    pub id: i32,
    pub username: String,
    pub email: Option<String>,
    pub display_name: Option<String>,
    pub password_hash: String,
    pub role: String,
    pub created_at: Option<DateTime<Utc>>,
}

impl<'r> sqlx::FromRow<'r, PgRow> for UserRow {
    fn from_row(row: &'r PgRow) -> Result<Self, sqlx::Error> {
        Ok(Self {
            id: row.try_get("id")?,
            username: row.try_get("username")?,
            email: row.try_get("email")?,
            display_name: row.try_get("display_name")?,
            password_hash: row.try_get("password_hash")?,
            role: row.try_get("role")?,
            created_at: row.try_get("created_at")?,
        })
    }
}

#[derive(Clone)]
pub struct AppState {
    pub pool: PgPool,
    pub settings: Arc<Settings>,
    pub throttle: Arc<Mutex<BruteForceThrottle>>,
    pub user_cache: Arc<Mutex<LruCache<i32, (Instant, UserRow)>>>,
    pub images: Arc<ImageService>,
    pub share_cards: Arc<ShareCardService>,
    pub http: reqwest::Client,
    pub httpcore: Arc<HttpCore>,
    pub registry: Arc<ConnectorRegistry>,
    pub transcode: Arc<TranscodeManager>,
    pub stream: Arc<StreamService>,
    pub search: Arc<SearchService>,
    pub rec: Arc<RecEngine>,
}

impl AppState {
    pub fn new(pool: PgPool, settings: Settings, registry: ConnectorRegistry) -> Self {
        let httpcore = Arc::new(HttpCore::new(&settings));
        Self::with_httpcore(pool, settings, httpcore, registry)
    }

    pub fn with_httpcore(
        pool: PgPool,
        settings: Settings,
        httpcore: Arc<HttpCore>,
        registry: ConnectorRegistry,
    ) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(20))
            .build()
            .expect("reqwest rustls client");
        let images = Arc::new(ImageService::new(pool.clone(), http.clone()));
        let cap = NonZeroUsize::new(USER_CACHE_MAX).expect("non-zero");
        Self {
            pool,
            settings: Arc::new(settings),
            throttle: Arc::new(Mutex::new(BruteForceThrottle::new())),
            user_cache: Arc::new(Mutex::new(LruCache::new(cap))),
            images,
            share_cards: Arc::new(ShareCardService::new()),
            http,
            httpcore,
            registry: Arc::new(registry),
            transcode: Arc::new(TranscodeManager::new()),
            stream: Arc::new(StreamService::new()),
            search: Arc::new(SearchService::new()),
            rec: Arc::new(RecEngine::new()),
        }
    }

    pub fn get_cached_user(&self, user_id: i32) -> Option<UserRow> {
        let mut guard = self.user_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((exp, row)) = guard.get(&user_id) {
            if *exp > Instant::now() {
                return Some(row.clone());
            }
            guard.pop(&user_id);
        }
        None
    }

    pub fn put_cached_user(&self, row: UserRow) {
        let mut guard = self.user_cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.put(row.id, (Instant::now() + USER_CACHE_TTL, row));
    }

    pub fn invalidate_user_cache(&self, user_id: i32) {
        let mut guard = self.user_cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.pop(&user_id);
    }
}
