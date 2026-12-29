//! Admin-issued playable embed widgets (Yandex-style iframe cards with Edge+Home warming).

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use chrono::{DateTime, Utc};
use futures_util::StreamExt as _;
use kwhale_core::auth::sign_media_path;
use kwhale_core::config::Settings;
use kwhale_media::downloader;
use kwhale_media::images::{ImageService, PLACEHOLDER_ID, image_id_for_url};
use regex::Regex;
use serde_json::{Value, json};
use sqlx::{PgPool, Row as _};
use tokio::sync::Semaphore;
use url::Url;

use crate::share_service::{self, ShareEntity};

const ALBUM_TRACK_CAP: i64 = 80;
const ARTIST_TRACK_CAP: i64 = 25;

fn origin_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(?:https?://)?(?:\*\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*(?::\d{1,5})?$")
            .expect("valid regex")
    })
}

fn origin_split_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\s,;]+").expect("valid regex"))
}

#[derive(Debug)]
pub enum EmbedError {
    NotFound,
    Inactive,
    Validation(String),
    Conflict(String),
    Internal(String),
}

#[derive(Debug, Clone)]
pub struct EmbedTrackItem {
    pub id: i64,
    pub title: String,
    pub artists: String,
    pub duration_sec: Option<i32>,
    pub image_id: String,
    pub local_ready: bool,
    pub edge_warmed: bool,
    pub edge_error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct EmbedWidgetRecord {
    pub id: String,
    pub kind: String,
    pub entity_id: i64,
    pub title: String,
    pub subtitle: Option<String>,
    pub image_id: String,
    pub theme: String,
    pub layout: String,
    pub allowed_origins: Vec<String>,
    pub edge_base_url: Option<String>,
    pub active: bool,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub tracks: Vec<EmbedTrackItem>,
}

fn is_valid_kind(k: &str) -> bool {
    matches!(k, "track" | "album" | "artist")
}

fn is_valid_theme(t: &str) -> bool {
    matches!(t, "auto" | "dark" | "light")
}

fn is_valid_layout(l: &str) -> bool {
    matches!(l, "auto" | "compact" | "full")
}

fn normalize_single_origin(raw: &str) -> Result<String, EmbedError> {
    let val = raw.trim().trim_end_matches('/').to_ascii_lowercase();
    if val.is_empty() {
        return Ok(String::new());
    }
    if matches!(val.as_str(), "*" | "null" | "'none'" | "'self'") {
        return Err(EmbedError::Validation(format!(
            "Недопустимый origin: {raw}"
        )));
    }
    if val.contains("://") {
        let parsed = Url::parse(&val)
            .map_err(|_| EmbedError::Validation(format!("Некорректный origin: {raw}")))?;
        if !matches!(parsed.scheme(), "http" | "https")
            || (!parsed.path().is_empty() && parsed.path() != "/")
            || parsed.query().is_some()
            || parsed.fragment().is_some()
        {
            return Err(EmbedError::Validation(format!(
                "Укажите только схему и хост (без пути): {raw}"
            )));
        }
    }
    if !origin_re().is_match(&val) {
        return Err(EmbedError::Validation(format!(
            "Некорректный домен/origin для iframe: {raw}"
        )));
    }
    if let Some((_, port_s)) = val.rsplit('/').next().unwrap_or(&val).rsplit_once(':')
        && port_s.bytes().all(|b| b.is_ascii_digit())
    {
        let port = port_s.parse::<u32>().unwrap_or(0);
        if !(1..=65535).contains(&port) {
            return Err(EmbedError::Validation(format!("Некорректный порт: {raw}")));
        }
    }
    Ok(val)
}

pub fn normalize_allowed_origins(raw: &[String]) -> Result<Vec<String>, EmbedError> {
    let mut cleaned = Vec::new();
    let mut seen = BTreeSet::new();
    for entry in raw {
        for part in origin_split_re().split(entry.trim()) {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if p == "*" {
                return Ok(Vec::new());
            }
            let norm = normalize_single_origin(p)?;
            if !norm.is_empty() && seen.insert(norm.clone()) {
                cleaned.push(norm);
                if cleaned.len() >= 50 {
                    return Ok(cleaned);
                }
            }
        }
    }
    Ok(cleaned)
}

pub fn frame_ancestors_csp(allowed_origins: &[String]) -> String {
    if allowed_origins.is_empty() {
        "frame-ancestors *".to_owned()
    } else {
        format!("frame-ancestors 'self' {}", allowed_origins.join(" "))
    }
}

pub fn normalize_edge_base_url(raw: Option<&str>) -> Result<Option<String>, EmbedError> {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let val = val.trim_end_matches('/');
    let parsed = Url::parse(val)
        .map_err(|_| EmbedError::Validation(format!("Некорректный URL Edge-сервера: {raw:?}")))?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err(EmbedError::Validation(format!(
            "Некорректный URL Edge-сервера: {val}"
        )));
    }
    let host = parsed.host_str().unwrap_or("");
    let auth_host = match parsed.port() {
        Some(p) => format!("{host}:{p}"),
        None => host.to_owned(),
    };
    Ok(Some(format!("{}://{auth_host}", parsed.scheme())))
}

pub fn effective_edge_base_url(settings: &Settings, widget_edge_url: Option<&str>) -> String {
    widget_edge_url
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(settings.embed_edge_base_url.as_str())
        .trim()
        .trim_end_matches('/')
        .to_owned()
}

async fn allocate_widget_id(pool: &PgPool) -> Result<String, EmbedError> {
    for _ in 0..12 {
        let cand = share_service::new_share_id();
        let exists: Option<i32> = sqlx::query_scalar("SELECT 1 FROM embed_widgets WHERE id = $1")
            .bind(&cand)
            .fetch_optional(pool)
            .await
            .map_err(|e| EmbedError::Internal(e.to_string()))?;
        if exists.is_none() {
            return Ok(cand);
        }
    }
    Err(EmbedError::Internal(
        "failed to allocate embed widget id".to_owned(),
    ))
}

async fn resolve_entity_tracks(
    pool: &PgPool,
    images: &ImageService,
    kind: &str,
    entity_id: i64,
) -> Result<(ShareEntity, Vec<i64>), EmbedError> {
    let entity = share_service::load_entity(pool, images, kind, entity_id)
        .await
        .map_err(|e| EmbedError::Internal(e.to_string()))?
        .ok_or(EmbedError::NotFound)?;

    if kind == "track" {
        return Ok((entity, vec![entity_id]));
    }

    let tids: Vec<i64> = if kind == "album" {
        crate::routes::catalog::album_track_ids(pool, entity_id)
            .await
            .map_err(|e| EmbedError::Internal(e.to_string()))?
            .map(|(_meta, ids)| ids.into_iter().take(ALBUM_TRACK_CAP as usize).collect())
            .unwrap_or_default()
    } else {
        crate::routes::catalog::db_artist_track_ids(
            pool,
            entity_id,
            &entity.title,
            ARTIST_TRACK_CAP,
            0,
        )
        .await
        .map_err(|e| EmbedError::Internal(e.to_string()))?
        .0
    };

    if tids.is_empty() {
        let msg = if kind == "album" {
            "У альбома нет доступных треков для виджета"
        } else {
            "У исполнителя нет доступных треков для виджета"
        };
        return Err(EmbedError::Validation(msg.to_owned()));
    }
    Ok((entity, tids))
}

async fn pin_and_enqueue_tracks(
    pool: &PgPool,
    widget_id: &str,
    track_ids: &[i64],
) -> Result<(), EmbedError> {
    for (pos, &tid) in track_ids.iter().enumerate() {
        sqlx::query(
            r#"
            INSERT INTO embed_widget_tracks (widget_id, track_id, position)
            VALUES ($1, $2, $3)
            ON CONFLICT (widget_id, track_id) DO UPDATE SET position = EXCLUDED.position
            "#,
        )
        .bind(widget_id)
        .bind(tid)
        .bind(pos as i32)
        .execute(pool)
        .await
        .map_err(|e| EmbedError::Internal(e.to_string()))?;
    }
    if !track_ids.is_empty() {
        let _ = sqlx::query(
            r#"
            UPDATE track_sources
            SET pending_delete_since = NULL
            WHERE connector = 'local'
              AND pending_delete_since IS NOT NULL
              AND track_id = ANY($1)
            "#,
        )
        .bind(track_ids)
        .execute(pool)
        .await;
        for &tid in track_ids {
            let _ =
                downloader::enqueue(pool, tid, Some("embed"), None, false, None, None, true).await;
        }
    }
    Ok(())
}

async fn warm_url_on_edge(client: &reqwest::Client, url: &str) -> Result<(), String> {
    let resp = client.get(url).send().await.map_err(|e| e.to_string())?;
    if !matches!(resp.status().as_u16(), 200 | 206) {
        return Err(format!("HTTP {}", resp.status()));
    }
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        chunk.map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub fn schedule_widget_warm(pool: PgPool, settings: Arc<Settings>, widget_id: String, force: bool) {
    tokio::spawn(async move {
        let row = sqlx::query(
            "SELECT id, active, image_id, edge_base_url FROM embed_widgets WHERE id = $1",
        )
        .bind(&widget_id)
        .fetch_optional(&pool)
        .await
        .ok()
        .flatten();
        let Some(r) = row else { return };
        if !r.try_get::<bool, _>("active").unwrap_or(false) {
            return;
        }
        let edge_col: Option<String> = r.try_get("edge_base_url").ok().flatten();
        let base_url = effective_edge_base_url(&settings, edge_col.as_deref());
        if base_url.is_empty() {
            return;
        }

        let track_rows = sqlx::query(
            r#"
            SELECT DISTINCT ewt.track_id, ewt.position, ewt.edge_warmed_at,
                   EXISTS (
                       SELECT 1 FROM track_sources ts
                       WHERE ts.track_id = ewt.track_id AND ts.connector = 'local' AND ts.available = TRUE
                   ) AS local_ready
            FROM embed_widget_tracks ewt
            WHERE ewt.widget_id = $1
            ORDER BY ewt.position
            "#,
        )
        .bind(&widget_id)
        .fetch_all(&pool)
        .await
        .unwrap_or_default();

        let ready_ids: Vec<i64> = track_rows
            .into_iter()
            .filter_map(|tr| {
                let local_ready: bool = tr.try_get("local_ready").unwrap_or(false);
                let warmed: Option<DateTime<Utc>> = tr.try_get("edge_warmed_at").ok().flatten();
                if local_ready && (force || warmed.is_none()) {
                    tr.try_get("track_id").ok()
                } else {
                    None
                }
            })
            .collect();

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_default();

        let img_id: Option<String> = r.try_get("image_id").ok().flatten();
        let mut cover_ids = Vec::new();
        if let Some(id) = img_id.filter(|s| !s.is_empty() && s != PLACEHOLDER_ID) {
            cover_ids.push(id);
        }
        let cover_rows = sqlx::query_scalar::<_, String>(
            r#"
            SELECT DISTINCT t.cover_url
            FROM embed_widget_tracks ewt
            JOIN tracks t ON t.id = ewt.track_id
            WHERE ewt.widget_id = $1 AND COALESCE(t.cover_url, '') <> ''
            "#,
        )
        .bind(&widget_id)
        .fetch_all(&pool)
        .await
        .unwrap_or_default();
        for cu in cover_rows {
            let iid = image_id_for_url(Some(&cu));
            if iid != PLACEHOLDER_ID && !cover_ids.contains(&iid) {
                cover_ids.push(iid);
            }
        }
        for iid in cover_ids {
            let _ = warm_url_on_edge(&client, &format!("{base_url}/v1/images/{iid}?size=md")).await;
        }

        let sem = Arc::new(Semaphore::new(settings.embed_warm_concurrency.max(1)));
        let mut handles = Vec::new();
        for tid in ready_ids {
            let sem_c = Arc::clone(&sem);
            let client_c = client.clone();
            let pool_c = pool.clone();
            let wid_c = widget_id.clone();
            let base_c = base_url.clone();
            let secret = settings.jwt_secret.clone();
            handles.push(tokio::spawn(async move {
                let Ok(_permit) = sem_c.acquire().await else {
                    return;
                };
                let path = format!("/v1/tracks/{tid}/stream");
                let (exp, sig) = sign_media_path(&secret, &path, 3600, Utc::now().timestamp());
                let url = format!("{base_c}{path}?exp={exp}&sig={sig}");
                match warm_url_on_edge(&client_c, &url).await {
                    Ok(()) => {
                        let _ = sqlx::query(
                            "UPDATE embed_widget_tracks SET edge_warmed_at = NOW(), edge_warm_error = NULL WHERE widget_id = $1 AND track_id = $2",
                        )
                        .bind(&wid_c)
                        .bind(tid)
                        .execute(&pool_c)
                        .await;
                    }
                    Err(e) => {
                        let short: String = e.chars().take(280).collect();
                        let _ = sqlx::query(
                            "UPDATE embed_widget_tracks SET edge_warm_error = $3 WHERE widget_id = $1 AND track_id = $2",
                        )
                        .bind(&wid_c)
                        .bind(tid)
                        .bind(&short)
                        .execute(&pool_c)
                        .await;
                    }
                }
            }));
        }
        for h in handles {
            let _ = h.await;
        }
    });
}

async fn cache_stats_map(pool: &PgPool, widget_ids: &[String]) -> HashMap<String, Value> {
    let mut out = HashMap::new();
    if widget_ids.is_empty() {
        return out;
    }
    let rows = sqlx::query(
        r#"
        SELECT ewt.widget_id,
               COUNT(*) AS total,
               COUNT(*) FILTER (WHERE EXISTS (
                   SELECT 1 FROM track_sources ts
                   WHERE ts.track_id = ewt.track_id AND ts.connector = 'local' AND ts.available = TRUE
               )) AS home_ready,
               COUNT(*) FILTER (WHERE dj.status IN ('pending', 'running')) AS home_pending,
               COUNT(*) FILTER (WHERE dj.status = 'failed' AND NOT EXISTS (
                   SELECT 1 FROM track_sources ts
                   WHERE ts.track_id = ewt.track_id AND ts.connector = 'local' AND ts.available = TRUE
               )) AS home_failed,
               COUNT(*) FILTER (WHERE ewt.edge_warmed_at IS NOT NULL) AS edge_warmed,
               COUNT(*) FILTER (WHERE ewt.edge_warm_error IS NOT NULL AND ewt.edge_warmed_at IS NULL) AS edge_failed
        FROM embed_widget_tracks ewt
        LEFT JOIN download_jobs dj ON dj.track_id = ewt.track_id
        WHERE ewt.widget_id = ANY($1)
        GROUP BY ewt.widget_id
        "#,
    )
    .bind(widget_ids)
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    for r in rows {
        let wid: String = r.try_get("widget_id").unwrap_or_default();
        out.insert(
            wid,
            json!({
                "total": r.try_get::<i64, _>("total").unwrap_or(0),
                "homeReady": r.try_get::<i64, _>("home_ready").unwrap_or(0),
                "homePending": r.try_get::<i64, _>("home_pending").unwrap_or(0),
                "homeFailed": r.try_get::<i64, _>("home_failed").unwrap_or(0),
                "edgeWarmed": r.try_get::<i64, _>("edge_warmed").unwrap_or(0),
                "edgeFailed": r.try_get::<i64, _>("edge_failed").unwrap_or(0),
            }),
        );
    }
    out
}

fn serialize_admin_row(
    settings: &Settings,
    r: &sqlx::postgres::PgRow,
    stats: Option<&Value>,
) -> Value {
    let wid: String = r.try_get("id").unwrap_or_default();
    let entity_id: i64 = r.try_get("entity_id").unwrap_or(0);
    let edge_col: Option<String> = r.try_get("edge_base_url").ok().flatten();
    let created_at: Option<DateTime<Utc>> = r.try_get("created_at").ok().flatten();
    let updated_at: Option<DateTime<Utc>> = r.try_get("updated_at").ok().flatten();
    let allowed: Vec<String> = r
        .try_get::<Option<Vec<String>>, _>("allowed_origins")
        .ok()
        .flatten()
        .unwrap_or_default();
    json!({
        "id": wid,
        "kind": r.try_get::<String, _>("kind").unwrap_or_default(),
        "entityId": entity_id.to_string(),
        "title": r.try_get::<String, _>("title").unwrap_or_default(),
        "subtitle": r.try_get::<Option<String>, _>("subtitle").ok().flatten(),
        "imageId": r.try_get::<Option<String>, _>("image_id").ok().flatten().unwrap_or_else(|| PLACEHOLDER_ID.to_owned()),
        "theme": r.try_get::<Option<String>, _>("theme").ok().flatten().unwrap_or_else(|| "auto".to_owned()),
        "layout": r.try_get::<Option<String>, _>("layout").ok().flatten().unwrap_or_else(|| "auto".to_owned()),
        "allowedOrigins": allowed,
        "edgeBaseUrl": edge_col.clone().unwrap_or_default(),
        "effectiveEdgeBaseUrl": effective_edge_base_url(settings, edge_col.as_deref()),
        "active": r.try_get::<bool, _>("active").unwrap_or(true),
        "createdBy": r.try_get::<Option<String>, _>("created_by_name").ok().flatten(),
        "createdAt": created_at.map(|d| d.to_rfc3339()),
        "updatedAt": updated_at.map(|d| d.to_rfc3339()),
        "cache": stats.cloned().unwrap_or_else(|| json!({
            "total": 0, "homeReady": 0, "homePending": 0,
            "homeFailed": 0, "edgeWarmed": 0, "edgeFailed": 0,
        })),
        "embedPath": format!("/share/embed/{wid}"),
    })
}

pub async fn search_entities_for_embed(
    pool: &PgPool,
    images: &ImageService,
    kind: &str,
    query: &str,
    limit: i64,
) -> Result<Vec<Value>, EmbedError> {
    if !is_valid_kind(kind) {
        return Err(EmbedError::Validation(
            "kind must be track, album, or artist".to_owned(),
        ));
    }
    let q = query.trim();
    let exact_id = q.parse::<i64>().ok();
    let lim = limit.clamp(1, 50);
    let like = format!("%{q}%");

    let mut out = Vec::new();
    match kind {
        "track" => {
            let rows = sqlx::query(
                r#"
                SELECT id, title, artists, album, cover_url
                FROM tracks
                WHERE ($1::bigint IS NOT NULL AND id = $1)
                   OR ($2 = '' OR title ILIKE $3 OR array_to_string(artists, ' ') ILIKE $3)
                ORDER BY id DESC
                LIMIT $4
                "#,
            )
            .bind(exact_id)
            .bind(q)
            .bind(&like)
            .bind(lim)
            .fetch_all(pool)
            .await
            .map_err(|e| EmbedError::Internal(e.to_string()))?;
            for r in rows {
                let id: i64 = r.try_get("id").unwrap_or(0);
                let artists: Vec<String> = r
                    .try_get::<Option<Vec<String>>, _>("artists")
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                let cover_url: Option<String> = r.try_get("cover_url").ok().flatten();
                let image_id = images
                    .image_ref(cover_url.as_deref())
                    .await
                    .unwrap_or_else(|_| PLACEHOLDER_ID.to_owned());
                out.push(json!({
                    "id": id.to_string(),
                    "kind": "track",
                    "title": r.try_get::<String, _>("title").unwrap_or_default(),
                    "subtitle": artists.join(", "),
                    "meta": r.try_get::<Option<String>, _>("album").ok().flatten(),
                    "imageId": image_id,
                }));
            }
        }
        "album" => {
            let rows = sqlx::query(
                r#"
                SELECT a.id, a.title, ar.name AS artist_name, a.year, a.cover_url
                FROM albums a
                JOIN artists ar ON ar.id = a.artist_id
                WHERE ($1::bigint IS NOT NULL AND a.id = $1)
                   OR ($2 = '' OR a.title ILIKE $3 OR ar.name ILIKE $3)
                ORDER BY a.id DESC
                LIMIT $4
                "#,
            )
            .bind(exact_id)
            .bind(q)
            .bind(&like)
            .bind(lim)
            .fetch_all(pool)
            .await
            .map_err(|e| EmbedError::Internal(e.to_string()))?;
            for r in rows {
                let id: i64 = r.try_get("id").unwrap_or(0);
                let cover_url: Option<String> = r.try_get("cover_url").ok().flatten();
                let image_id = images
                    .image_ref(cover_url.as_deref())
                    .await
                    .unwrap_or_else(|_| PLACEHOLDER_ID.to_owned());
                out.push(json!({
                    "id": id.to_string(),
                    "kind": "album",
                    "title": r.try_get::<String, _>("title").unwrap_or_default(),
                    "subtitle": r.try_get::<String, _>("artist_name").unwrap_or_default(),
                    "meta": r.try_get::<Option<i32>, _>("year").ok().flatten().map(|y| y.to_string()),
                    "imageId": image_id,
                }));
            }
        }
        _ => {
            let rows = sqlx::query(
                r#"
                SELECT id, name, genre, cover_url
                FROM artists
                WHERE ($1::bigint IS NOT NULL AND id = $1)
                   OR ($2 = '' OR name ILIKE $3)
                ORDER BY id DESC
                LIMIT $4
                "#,
            )
            .bind(exact_id)
            .bind(q)
            .bind(&like)
            .bind(lim)
            .fetch_all(pool)
            .await
            .map_err(|e| EmbedError::Internal(e.to_string()))?;
            for r in rows {
                let id: i64 = r.try_get("id").unwrap_or(0);
                let cover_url: Option<String> = r.try_get("cover_url").ok().flatten();
                let image_id = images
                    .image_ref(cover_url.as_deref())
                    .await
                    .unwrap_or_else(|_| PLACEHOLDER_ID.to_owned());
                out.push(json!({
                    "id": id.to_string(),
                    "kind": "artist",
                    "title": r.try_get::<String, _>("name").unwrap_or_default(),
                    "subtitle": "Исполнитель",
                    "meta": r.try_get::<Option<String>, _>("genre").ok().flatten(),
                    "imageId": image_id,
                }));
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub async fn create_widget(
    pool: &PgPool,
    images: &ImageService,
    settings: &Arc<Settings>,
    kind: &str,
    entity_id: i64,
    admin_user_id: Option<i32>,
    title_override: Option<&str>,
    theme: &str,
    layout: &str,
    allowed_origins: &[String],
    edge_base_url: Option<&str>,
) -> Result<Value, EmbedError> {
    if !is_valid_kind(kind) {
        return Err(EmbedError::Validation(
            "kind должен быть track, album или artist".to_owned(),
        ));
    }
    if !is_valid_theme(theme) {
        return Err(EmbedError::Validation(
            "theme должен быть auto, dark или light".to_owned(),
        ));
    }
    if !is_valid_layout(layout) {
        return Err(EmbedError::Validation(
            "layout должен быть auto, compact или full".to_owned(),
        ));
    }
    let origins = normalize_allowed_origins(allowed_origins)?;
    let norm_edge = normalize_edge_base_url(edge_base_url)?;
    let (entity, track_ids) = resolve_entity_tracks(pool, images, kind, entity_id).await?;
    let wid = allocate_widget_id(pool).await?;
    let final_title = title_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&entity.title);

    sqlx::query(
        r#"
        INSERT INTO embed_widgets
            (id, kind, entity_id, title, subtitle, image_id, theme, layout,
             allowed_origins, edge_base_url, active, created_by, created_at, updated_at)
        VALUES
            ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, TRUE, $11, NOW(), NOW())
        "#,
    )
    .bind(&wid)
    .bind(kind)
    .bind(entity_id)
    .bind(final_title)
    .bind(&entity.subtitle)
    .bind(&entity.image_id)
    .bind(theme)
    .bind(layout)
    .bind(&origins)
    .bind(&norm_edge)
    .bind(admin_user_id)
    .execute(pool)
    .await
    .map_err(|e| EmbedError::Internal(e.to_string()))?;

    pin_and_enqueue_tracks(pool, &wid, &track_ids).await?;
    schedule_widget_warm(pool.clone(), Arc::clone(settings), wid.clone(), true);
    get_widget_admin(pool, settings, &wid).await
}

pub async fn list_widgets_admin(
    pool: &PgPool,
    settings: &Settings,
) -> Result<Vec<Value>, EmbedError> {
    let rows = sqlx::query(
        r#"
        SELECT ew.*, u.username AS created_by_name
        FROM embed_widgets ew
        LEFT JOIN users u ON u.id = ew.created_by
        ORDER BY ew.created_at DESC
        LIMIT 200
        "#,
    )
    .fetch_all(pool)
    .await
    .map_err(|e| EmbedError::Internal(e.to_string()))?;
    let ids: Vec<String> = rows.iter().filter_map(|r| r.try_get("id").ok()).collect();
    let stats = cache_stats_map(pool, &ids).await;
    Ok(rows
        .iter()
        .map(|r| {
            let wid: String = r.try_get("id").unwrap_or_default();
            serialize_admin_row(settings, r, stats.get(&wid))
        })
        .collect())
}

pub async fn get_widget_admin(
    pool: &PgPool,
    settings: &Settings,
    widget_id: &str,
) -> Result<Value, EmbedError> {
    if !share_service::is_valid_share_id(widget_id) {
        return Err(EmbedError::NotFound);
    }
    let row = sqlx::query(
        r#"
        SELECT ew.*, u.username AS created_by_name
        FROM embed_widgets ew
        LEFT JOIN users u ON u.id = ew.created_by
        WHERE ew.id = $1
        "#,
    )
    .bind(widget_id)
    .fetch_optional(pool)
    .await
    .map_err(|e| EmbedError::Internal(e.to_string()))?
    .ok_or(EmbedError::NotFound)?;
    let ids = vec![widget_id.to_owned()];
    let stats = cache_stats_map(pool, &ids).await;
    Ok(serialize_admin_row(settings, &row, stats.get(widget_id)))
}

#[allow(clippy::too_many_arguments)]
pub async fn update_widget(
    pool: &PgPool,
    settings: &Arc<Settings>,
    widget_id: &str,
    title: Option<&str>,
    theme: Option<&str>,
    layout: Option<&str>,
    allowed_origins: Option<&[String]>,
    edge_base_url: Option<Option<&str>>,
    active: Option<bool>,
) -> Result<Value, EmbedError> {
    let existing = sqlx::query("SELECT * FROM embed_widgets WHERE id = $1")
        .bind(widget_id)
        .fetch_optional(pool)
        .await
        .map_err(|e| EmbedError::Internal(e.to_string()))?
        .ok_or(EmbedError::NotFound)?;

    let ex_title: String = existing.try_get("title").unwrap_or_default();
    let new_title = title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&ex_title);
    let ex_theme: String = existing
        .try_get("theme")
        .unwrap_or_else(|_| "auto".to_owned());
    let new_theme = theme.unwrap_or(&ex_theme);
    if !is_valid_theme(new_theme) {
        return Err(EmbedError::Validation(
            "theme должен быть auto, dark или light".to_owned(),
        ));
    }
    let ex_layout: String = existing
        .try_get("layout")
        .unwrap_or_else(|_| "auto".to_owned());
    let new_layout = layout.unwrap_or(&ex_layout);
    if !is_valid_layout(new_layout) {
        return Err(EmbedError::Validation(
            "layout должен быть auto, compact или full".to_owned(),
        ));
    }
    let ex_origins: Vec<String> = existing
        .try_get::<Option<Vec<String>>, _>("allowed_origins")
        .ok()
        .flatten()
        .unwrap_or_default();
    let new_origins = match allowed_origins {
        Some(list) => normalize_allowed_origins(list)?,
        None => ex_origins,
    };
    let ex_edge: Option<String> = existing.try_get("edge_base_url").ok().flatten();
    let new_edge = match edge_base_url {
        Some(inner) => normalize_edge_base_url(inner)?,
        None => ex_edge.clone(),
    };
    let ex_active: bool = existing.try_get("active").unwrap_or(true);
    let new_active = active.unwrap_or(ex_active);

    sqlx::query(
        r#"
        UPDATE embed_widgets
        SET title = $2, theme = $3, layout = $4,
            allowed_origins = $5, edge_base_url = $6,
            active = $7, updated_at = NOW()
        WHERE id = $1
        "#,
    )
    .bind(widget_id)
    .bind(new_title)
    .bind(new_theme)
    .bind(new_layout)
    .bind(&new_origins)
    .bind(&new_edge)
    .bind(new_active)
    .execute(pool)
    .await
    .map_err(|e| EmbedError::Internal(e.to_string()))?;

    if new_active && (!ex_active || (edge_base_url.is_some() && new_edge != ex_edge)) {
        let tids: Vec<i64> = sqlx::query_scalar(
            "SELECT track_id FROM embed_widget_tracks WHERE widget_id = $1 ORDER BY position",
        )
        .bind(widget_id)
        .fetch_all(pool)
        .await
        .unwrap_or_default();
        pin_and_enqueue_tracks(pool, widget_id, &tids).await?;
        schedule_widget_warm(
            pool.clone(),
            Arc::clone(settings),
            widget_id.to_owned(),
            false,
        );
    }
    get_widget_admin(pool, settings, widget_id).await
}

pub async fn trigger_widget_warm(
    pool: &PgPool,
    images: &ImageService,
    settings: &Arc<Settings>,
    widget_id: &str,
    force: bool,
) -> Result<Value, EmbedError> {
    let row = sqlx::query("SELECT id, kind, entity_id, active FROM embed_widgets WHERE id = $1")
        .bind(widget_id)
        .fetch_optional(pool)
        .await
        .map_err(|e| EmbedError::Internal(e.to_string()))?
        .ok_or(EmbedError::NotFound)?;
    if !row.try_get::<bool, _>("active").unwrap_or(false) {
        return Err(EmbedError::Conflict(
            "Нельзя прогревать отключённую интеграцию".to_owned(),
        ));
    }
    let kind: String = row.try_get("kind").unwrap_or_default();
    let entity_id: i64 = row.try_get("entity_id").unwrap_or(0);
    let fresh_tids = resolve_entity_tracks(pool, images, &kind, entity_id)
        .await
        .map(|(_, t)| t)
        .unwrap_or_default();
    if !fresh_tids.is_empty() {
        pin_and_enqueue_tracks(pool, widget_id, &fresh_tids).await?;
    } else {
        let tids: Vec<i64> = sqlx::query_scalar(
            "SELECT track_id FROM embed_widget_tracks WHERE widget_id = $1 ORDER BY position",
        )
        .bind(widget_id)
        .fetch_all(pool)
        .await
        .unwrap_or_default();
        pin_and_enqueue_tracks(pool, widget_id, &tids).await?;
    }
    schedule_widget_warm(
        pool.clone(),
        Arc::clone(settings),
        widget_id.to_owned(),
        force,
    );
    get_widget_admin(pool, settings, widget_id).await
}

pub async fn delete_widget(pool: &PgPool, widget_id: &str) -> Result<bool, EmbedError> {
    let res = sqlx::query("DELETE FROM embed_widgets WHERE id = $1")
        .bind(widget_id)
        .execute(pool)
        .await
        .map_err(|e| EmbedError::Internal(e.to_string()))?;
    Ok(res.rows_affected() > 0)
}

pub async fn get_public_widget(
    pool: &PgPool,
    images: &ImageService,
    widget_id: &str,
) -> Result<EmbedWidgetRecord, EmbedError> {
    if !share_service::is_valid_share_id(widget_id) {
        return Err(EmbedError::NotFound);
    }
    let row = sqlx::query("SELECT * FROM embed_widgets WHERE id = $1")
        .bind(widget_id)
        .fetch_optional(pool)
        .await
        .map_err(|e| EmbedError::Internal(e.to_string()))?
        .ok_or(EmbedError::NotFound)?;
    if !row.try_get::<bool, _>("active").unwrap_or(false) {
        return Err(EmbedError::Inactive);
    }

    let fallback_img = row
        .try_get::<Option<String>, _>("image_id")
        .ok()
        .flatten()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| PLACEHOLDER_ID.to_owned());

    let track_rows = sqlx::query(
        r#"
        SELECT ewt.track_id, ewt.position, ewt.edge_warmed_at, ewt.edge_warm_error,
               t.title, t.artists, t.duration_sec, t.cover_url,
               EXISTS (
                   SELECT 1 FROM track_sources ts
                   WHERE ts.track_id = t.id AND ts.connector = 'local' AND ts.available = TRUE
               ) AS local_ready
        FROM embed_widget_tracks ewt
        JOIN tracks t ON t.id = ewt.track_id
        WHERE ewt.widget_id = $1
        ORDER BY ewt.position
        "#,
    )
    .bind(widget_id)
    .fetch_all(pool)
    .await
    .map_err(|e| EmbedError::Internal(e.to_string()))?;

    let urls: Vec<Option<String>> = track_rows
        .iter()
        .map(|tr| tr.try_get::<Option<String>, _>("cover_url").ok().flatten())
        .collect();
    let url_refs: Vec<Option<&str>> = urls.iter().map(|o| o.as_deref()).collect();
    let refs = images.image_refs_batch(&url_refs).await.unwrap_or_default();

    let mut tracks = Vec::with_capacity(track_rows.len());
    for (tr, cu) in track_rows.iter().zip(urls.iter()) {
        let artists: Vec<String> = tr
            .try_get::<Option<Vec<String>>, _>("artists")
            .ok()
            .flatten()
            .unwrap_or_default();
        let img = cu
            .as_deref()
            .and_then(|u| refs.get(u))
            .cloned()
            .unwrap_or_else(|| fallback_img.clone());
        let warmed: Option<DateTime<Utc>> = tr.try_get("edge_warmed_at").ok().flatten();
        tracks.push(EmbedTrackItem {
            id: tr.try_get("track_id").unwrap_or(0),
            title: tr.try_get("title").unwrap_or_default(),
            artists: artists
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(", "),
            duration_sec: tr.try_get("duration_sec").ok().flatten(),
            image_id: img,
            local_ready: tr.try_get("local_ready").unwrap_or(false),
            edge_warmed: warmed.is_some(),
            edge_error: tr.try_get("edge_warm_error").ok().flatten(),
        });
    }

    Ok(EmbedWidgetRecord {
        id: row.try_get("id").unwrap_or_default(),
        kind: row.try_get("kind").unwrap_or_default(),
        entity_id: row.try_get("entity_id").unwrap_or(0),
        title: row.try_get("title").unwrap_or_default(),
        subtitle: row.try_get("subtitle").ok().flatten(),
        image_id: fallback_img,
        theme: row
            .try_get::<Option<String>, _>("theme")
            .ok()
            .flatten()
            .unwrap_or_else(|| "auto".to_owned()),
        layout: row
            .try_get::<Option<String>, _>("layout")
            .ok()
            .flatten()
            .unwrap_or_else(|| "auto".to_owned()),
        allowed_origins: row
            .try_get::<Option<Vec<String>>, _>("allowed_origins")
            .ok()
            .flatten()
            .unwrap_or_default(),
        edge_base_url: row.try_get("edge_base_url").ok().flatten(),
        active: true,
        created_at: row.try_get("created_at").unwrap_or_else(|_| Utc::now()),
        updated_at: row.try_get("updated_at").unwrap_or_else(|_| Utc::now()),
        tracks,
    })
}

pub async fn get_fresh_track_stream(
    pool: &PgPool,
    settings: &Settings,
    widget_id: &str,
    track_id: i64,
) -> Result<Value, EmbedError> {
    let row = sqlx::query(
        r#"
        SELECT ew.active
        FROM embed_widgets ew
        JOIN embed_widget_tracks ewt ON ewt.widget_id = ew.id
        WHERE ew.id = $1 AND ewt.track_id = $2
        "#,
    )
    .bind(widget_id)
    .bind(track_id)
    .fetch_optional(pool)
    .await
    .map_err(|e| EmbedError::Internal(e.to_string()))?
    .ok_or(EmbedError::NotFound)?;
    if !row.try_get::<bool, _>("active").unwrap_or(false) {
        return Err(EmbedError::Inactive);
    }
    let path = format!("/v1/tracks/{track_id}/stream");
    let (exp, sig) = sign_media_path(&settings.jwt_secret, &path, 3600, Utc::now().timestamp());
    Ok(json!({
        "streamUrl": format!("{path}?exp={exp}&sig={sig}"),
        "expiresAt": exp,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_origins_csp_and_edge_url() {
        let got = normalize_allowed_origins(&[
            "https://Blog.Example.ORG/, example.com:8443".to_owned(),
            "https://blog.example.org".to_owned(),
        ])
        .unwrap();
        assert_eq!(got, vec!["https://blog.example.org", "example.com:8443"]);
        assert_eq!(
            frame_ancestors_csp(&got),
            "frame-ancestors 'self' https://blog.example.org example.com:8443"
        );
        assert_eq!(frame_ancestors_csp(&[]), "frame-ancestors *");
        assert!(normalize_allowed_origins(&["https://a.com/path".to_owned()]).is_err());
        assert_eq!(
            normalize_edge_base_url(Some("https://edge.example.org:8443/foo/bar")).unwrap(),
            Some("https://edge.example.org:8443".to_owned())
        );
    }
}
