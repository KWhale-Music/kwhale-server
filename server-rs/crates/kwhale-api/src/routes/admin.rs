//! Complete Admin Web UI (`/admin`), `/admin/api/*`, and `/ext/sources/{name}/connect` routes.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path as StdPath, PathBuf};
use std::sync::{LazyLock, Mutex};

use axum::Json;
use axum::body::Body;
use axum::extract::{Multipart, Path, State};
use axum::http::HeaderMap;
use axum::http::StatusCode;
use axum::http::header::{
    CACHE_CONTROL, CONTENT_DISPOSITION, CONTENT_TYPE, ETAG, HeaderValue, IF_NONE_MATCH,
};
use axum::response::{Html, IntoResponse, Response};
use chrono::{DateTime, Utc};
use kwhale_connectors::source_accounts::{
    S_CONNECTED, admin_view, disconnect, find_spec, priority_rows, save_account, set_enabled,
    set_metadata_order, set_profile, update_payload,
};
use kwhale_core::auth::hash_password;
use kwhale_media::downloader;
use kwhale_media::library::music_dir;
use kwhale_media::quality::{probe_file, upsert_track_quality};
use kwhale_rec::llm::{LlmOverrides, llm_status};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use sqlx::{PgPool, Row as _};
use tokio::fs;

use crate::assets;
use crate::error::{ApiError, AppJson, AppQuery};
use crate::extractors::AdminUser;
use crate::state::AppState;

// ── Admin UI (`/admin`) ──────────────────────────────────────────────────────

pub async fn admin_page(State(state): State<AppState>, headers: HeaderMap) -> Response {
    match assets::admin_html_with_dir(state.settings.webui_dir.as_deref()) {
        Some(html) => {
            let digest = hex::encode(Sha256::digest(html.as_bytes()));
            let etag_hdr = format!("\"{}\"", &digest[..16]);
            let inm = headers.get(IF_NONE_MATCH).and_then(|v| v.to_str().ok());
            if crate::routes::images::etag_matches(inm, &etag_hdr) {
                let mut resp = Response::builder()
                    .status(StatusCode::NOT_MODIFIED)
                    .body(Body::empty())
                    .unwrap();
                resp.headers_mut()
                    .insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
                if let Ok(hv) = HeaderValue::from_str(&etag_hdr) {
                    resp.headers_mut().insert(ETAG, hv);
                }
                return resp;
            }
            let mut resp = (StatusCode::OK, Html(html)).into_response();
            resp.headers_mut()
                .insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            if let Ok(hv) = HeaderValue::from_str(&etag_hdr) {
                resp.headers_mut().insert(ETAG, hv);
            }
            resp
        }
        None => (StatusCode::NOT_FOUND, "admin.html not bundled").into_response(),
    }
}

// ── Sources & VK helper extension ────────────────────────────────────────────

#[derive(Debug, Default, Deserialize)]
pub struct ConnectRequest {
    #[serde(default)]
    pub fields: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
pub struct EnabledRequest {
    pub enabled: bool,
}

#[derive(Debug, Deserialize)]
pub struct PriorityRequest {
    pub order: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProxySettingsRequest {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub default_proxy: String,
    #[serde(default)]
    pub overrides: BTreeMap<String, String>,
}

fn default_true() -> bool {
    true
}

pub async fn list_sources(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Result<Json<Value>, ApiError> {
    let items = admin_view(&state.pool, &state.settings).await?;
    Ok(Json(json!({ "items": items })))
}

fn vk_extension_response(
    webui_dir: Option<&StdPath>,
    is_xpi: bool,
    media_type: &'static str,
    filename: &'static str,
) -> Response {
    match assets::build_vk_extension_archive_with_dir(webui_dir, is_xpi) {
        Ok(bytes) => {
            let mut resp = Response::builder()
                .status(StatusCode::OK)
                .body(Body::from(bytes))
                .unwrap();
            resp.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static(media_type));
            let cd = format!("attachment; filename=\"{filename}\"");
            if let Ok(hv) = HeaderValue::from_str(&cd) {
                resp.headers_mut().insert(CONTENT_DISPOSITION, hv);
            }
            resp
        }
        Err(msg) => ApiError::not_found(msg).into_response(),
    }
}

pub async fn download_vk_extension(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Response {
    vk_extension_response(
        state.settings.webui_dir.as_deref(),
        false,
        "application/zip",
        "kwhale-vk-sync.zip",
    )
}

pub async fn download_vk_extension_xpi(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Response {
    vk_extension_response(
        state.settings.webui_dir.as_deref(),
        true,
        "application/x-xpinstall",
        "kwhale-vk-sync-firefox.xpi",
    )
}

pub async fn connect_source(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(name): Path<String>,
    AppJson(body): AppJson<ConnectRequest>,
) -> Result<Json<Value>, ApiError> {
    let Some(spec) = find_spec(&name) else {
        return Err(ApiError::not_found(format!("unknown source {name}")));
    };
    if spec.auth == "env" {
        return Err(ApiError::bad_request(format!(
            "{name} is configured through .env"
        )));
    }
    let mut fields = Map::new();
    for (k, v) in body.fields {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            fields.insert(k, Value::String(trimmed.to_owned()));
        }
    }
    let has_req = spec.fields.is_empty()
        || spec.fields.iter().any(|f| fields.contains_key(*f))
        || (!spec.alt_fields.is_empty() && spec.alt_fields.iter().any(|f| fields.contains_key(*f)));
    if !has_req {
        return Err(ApiError::new(
            422,
            "validation_failed",
            format!("missing fields: {}", spec.fields.join("/")),
        ));
    }
    if spec.fields.is_empty()
        && !spec.optional_fields.is_empty()
        && fields.is_empty()
        && spec.env_keys.is_empty()
    {
        return Err(ApiError::new(
            422,
            "validation_failed",
            format!("missing fields: {}", spec.optional_fields.join("/")),
        ));
    }

    let Some(conn) = state.registry.get(&name) else {
        return Err(ApiError::new(
            501,
            "not_implemented",
            format!("connector {name} is not loaded"),
        ));
    };
    let acc_state = if fields.is_empty() && !spec.env_keys.is_empty() {
        conn.check_account()
            .await
            .map_err(|e| ApiError::new(422, "validation_failed", e.to_string()))?
    } else {
        conn.connect(Value::Object(fields.clone()))
            .await
            .map_err(|e| ApiError::new(422, "validation_failed", e.to_string()))?
    };
    if !acc_state.ok {
        return Err(ApiError::new(
            422,
            "validation_failed",
            acc_state
                .message
                .unwrap_or_else(|| "connect failed".to_owned()),
        ));
    }
    let mut payload = fields;
    if let Value::Object(updates) = acc_state.payload_updates {
        for (k, v) in updates {
            payload.insert(k, v);
        }
    }
    save_account(
        &state.pool,
        &state.settings,
        &name,
        &Value::Object(payload),
        &acc_state.profile,
        &acc_state.status,
    )
    .await
    .map_err(ApiError::internal)?;
    Ok(Json(json!({
        "ok": true,
        "status": acc_state.status,
        "profile": acc_state.profile,
    })))
}

pub async fn check_source(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(name): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let Some(conn) = state.registry.get(&name) else {
        return Err(ApiError::not_found(format!("unknown source {name}")));
    };
    let acc_state = match conn.check_account().await {
        Ok(st) if !st.status.is_empty() => st,
        Ok(_) => {
            let avail = conn.is_available().await;
            let status = if avail { S_CONNECTED } else { "disconnected" };
            let msg = if avail {
                "работает без учётной записи"
            } else {
                "источник не настроен"
            };
            return Ok(Json(json!({
                "ok": avail,
                "status": status,
                "profile": {},
                "message": msg,
            })));
        }
        Err(e) => return Err(ApiError::internal(e.to_string())),
    };
    if let Value::Object(ref updates) = acc_state.payload_updates
        && !updates.is_empty()
    {
        let _ = update_payload(&state.pool, &state.settings, &name, updates).await;
    }
    let _ = set_profile(&state.pool, &name, &acc_state.profile, &acc_state.status).await;
    Ok(Json(json!({
        "ok": acc_state.ok,
        "status": acc_state.status,
        "profile": acc_state.profile,
        "message": acc_state.message,
    })))
}

pub async fn set_source_enabled(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(name): Path<String>,
    AppJson(body): AppJson<EnabledRequest>,
) -> Result<Json<Value>, ApiError> {
    if find_spec(&name).is_none() {
        return Err(ApiError::not_found(format!("unknown source {name}")));
    }
    set_enabled(&state.pool, &name, body.enabled).await?;
    Ok(Json(json!({
        "ok": true,
        "name": name,
        "enabled": body.enabled,
    })))
}

pub async fn disconnect_source(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(name): Path<String>,
) -> Result<Json<Value>, ApiError> {
    if find_spec(&name).is_none() {
        return Err(ApiError::not_found(format!("unknown source {name}")));
    }
    disconnect(&state.pool, &name).await?;
    Ok(Json(json!({ "ok": true, "name": name })))
}

// ── Metadata priority & proxy settings ───────────────────────────────────────

pub async fn get_metadata_priority(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Result<Json<Value>, ApiError> {
    Ok(Json(json!({ "items": priority_rows(&state.pool).await? })))
}

pub async fn set_metadata_priority(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    AppJson(body): AppJson<PriorityRequest>,
) -> Result<Json<Value>, ApiError> {
    let order = set_metadata_order(&state.pool, &body.order)
        .await
        .map_err(ApiError::bad_request)?;
    let items: Vec<Value> = order
        .into_iter()
        .enumerate()
        .map(|(i, c)| json!({ "connector": c, "priority": (i + 1) * 10 }))
        .collect();
    Ok(Json(json!({ "items": items })))
}

pub async fn get_proxy(State(state): State<AppState>, AdminUser(_admin): AdminUser) -> Json<Value> {
    let cfg = state.httpcore.get_proxy_settings().await;
    Json(serde_json::to_value(cfg).unwrap_or_else(|_| json!({})))
}

pub async fn update_proxy(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    AppJson(body): AppJson<ProxySettingsRequest>,
) -> Result<Json<Value>, ApiError> {
    let cfg = state
        .httpcore
        .update_proxy_settings(
            &state.pool,
            body.enabled,
            body.default_proxy,
            body.overrides,
        )
        .await?;
    Ok(Json(
        serde_json::to_value(cfg).unwrap_or_else(|_| json!({})),
    ))
}

// ── Admin user management ────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdminUserUpdateRequest {
    pub role: Option<String>,
    pub email: Option<String>,
    pub display_name: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdminPasswordResetRequest {
    pub new_password: String,
}

const MAX_REPLACE_UPLOAD_BYTES: u64 = 300 * 1024 * 1024;

async fn stream_replace_upload(
    mut multipart: Multipart,
    dest_dir: &StdPath,
    prefix: &str,
) -> Result<(PathBuf, String, u64), ApiError> {
    use tokio::io::AsyncWriteExt as _;

    fs::create_dir_all(dest_dir)
        .await
        .map_err(|e| ApiError::internal(e.to_string()))?;
    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request(format!("multipart error: {e}")))?
    {
        if field.name() != Some("file") {
            continue;
        }
        let fname = field.file_name().unwrap_or("replace.bin").to_owned();
        let ext = StdPath::new(&fname)
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .filter(|s| {
                matches!(
                    s.as_str(),
                    "flac" | "mp3" | "m4a" | "ogg" | "opus" | "wav" | "aac" | "mp4"
                )
            })
            .unwrap_or_else(|| "bin".to_owned());
        let mime = match ext.as_str() {
            "flac" => "audio/flac",
            "mp3" => "audio/mpeg",
            "m4a" | "mp4" => "audio/mp4",
            "aac" => "audio/aac",
            "ogg" => "audio/ogg",
            "opus" => "audio/opus",
            "wav" => "audio/wav",
            _ => "application/octet-stream",
        }
        .to_owned();
        let tmp = dest_dir.join(format!(
            "{prefix}-{}-{}.{ext}",
            Utc::now().timestamp_millis(),
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        ));
        let mut f = fs::File::create(&tmp)
            .await
            .map_err(|e| ApiError::internal(e.to_string()))?;
        let mut total = 0u64;
        while let Some(chunk) = field
            .chunk()
            .await
            .map_err(|e| ApiError::bad_request(format!("upload read failed: {e}")))?
        {
            total += chunk.len() as u64;
            if total > MAX_REPLACE_UPLOAD_BYTES {
                let _ = fs::remove_file(&tmp).await;
                return Err(ApiError::new(
                    413,
                    "payload_too_large",
                    "uploaded audio exceeds 300 MiB limit",
                ));
            }
            if let Err(e) = f.write_all(&chunk).await {
                let _ = fs::remove_file(&tmp).await;
                return Err(ApiError::internal(e.to_string()));
            }
        }
        if let Err(e) = f.flush().await {
            let _ = fs::remove_file(&tmp).await;
            return Err(ApiError::internal(e.to_string()));
        }
        if total == 0 {
            let _ = fs::remove_file(&tmp).await;
            return Err(ApiError::bad_request("uploaded file is empty"));
        }
        return Ok((tmp, mime, total));
    }
    Err(ApiError::bad_request("file is required"))
}

fn escape_like(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

pub async fn update_user(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(user_id): Path<i32>,
    AppJson(body): AppJson<AdminUserUpdateRequest>,
) -> Result<Json<Value>, ApiError> {
    if let Some(ref role) = body.role
        && !matches!(role.as_str(), "user" | "admin")
    {
        return Err(ApiError::bad_request("role must be user or admin"));
    }
    let email_norm = body.email.as_deref().map(|s| s.trim().to_lowercase());
    if let Some(ref em) = email_norm {
        let Some((local, domain)) = em.split_once('@') else {
            return Err(ApiError::bad_request("invalid email"));
        };
        if local.is_empty() || !domain.contains('.') || em.contains(' ') {
            return Err(ApiError::bad_request("invalid email"));
        }
    }
    let disp_norm = if let Some(ref raw) = body.display_name {
        let trimmed = raw.trim();
        let len = trimmed.chars().count();
        if !(1..=80).contains(&len) {
            return Err(ApiError::bad_request("displayName must be 1..=80 chars"));
        }
        Some(trimmed.to_owned())
    } else {
        None
    };

    let mut tx = state.pool.begin().await?;
    if body.role.as_deref() == Some("user") {
        let cur_role: Option<String> =
            sqlx::query_scalar("SELECT role FROM users WHERE id = $1 FOR UPDATE")
                .bind(user_id)
                .fetch_optional(&mut *tx)
                .await?;
        let Some(cur_role) = cur_role else {
            return Err(ApiError::not_found("User not found"));
        };
        if cur_role == "admin" {
            let admin_count: i64 =
                sqlx::query_scalar("SELECT COUNT(*)::bigint FROM users WHERE role = 'admin'")
                    .fetch_one(&mut *tx)
                    .await?;
            if admin_count <= 1 {
                return Err(ApiError::conflict("cannot demote the last admin user"));
            }
        }
    }

    let row = sqlx::query(
        r#"
        UPDATE users
        SET role = COALESCE($2, role),
            email = COALESCE($3, email),
            display_name = COALESCE($4, display_name)
        WHERE id = $1
        RETURNING id, username, email, display_name, role
        "#,
    )
    .bind(user_id)
    .bind(body.role.as_deref())
    .bind(email_norm.as_deref())
    .bind(disp_norm.as_deref())
    .fetch_optional(&mut *tx)
    .await
    .map_err(|e| {
        if let Some(dbe) = e.as_database_error()
            && dbe.code().as_deref() == Some("23505")
        {
            return ApiError::conflict("email already in use");
        }
        ApiError::internal(e.to_string())
    })?
    .ok_or_else(|| ApiError::not_found("User not found"))?;
    tx.commit().await?;

    state.invalidate_user_cache(user_id);
    let id: i32 = row.try_get("id")?;
    let username: String = row.try_get("username").unwrap_or_default();
    let display_name: Option<String> = row.try_get("display_name").ok().flatten();
    Ok(Json(json!({
        "ok": true,
        "id": id.to_string(),
        "email": row.try_get::<Option<String>, _>("email").ok().flatten(),
        "displayName": display_name.unwrap_or(username),
        "role": row.try_get::<String, _>("role").unwrap_or_else(|_| "user".to_owned()),
    })))
}

pub async fn reset_user_password(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(user_id): Path<i32>,
    AppJson(body): AppJson<AdminPasswordResetRequest>,
) -> Result<Json<Value>, ApiError> {
    let pw = body.new_password.trim().to_owned();
    let pw_len = pw.chars().count();
    if !(8..=128).contains(&pw_len) {
        return Err(ApiError::bad_request("newPassword must be 8..=128 chars"));
    }
    let hashed = tokio::task::spawn_blocking(move || hash_password(&pw))
        .await
        .map_err(|e| ApiError::internal(e.to_string()))?
        .map_err(|e| ApiError::internal(e.to_string()))?;
    let res = sqlx::query("UPDATE users SET password_hash = $2 WHERE id = $1")
        .bind(user_id)
        .bind(&hashed)
        .execute(&state.pool)
        .await?;
    if res.rows_affected() == 0 {
        return Err(ApiError::not_found("User not found"));
    }
    sqlx::query(
        "UPDATE refresh_tokens SET revoked_at = NOW() WHERE user_id = $1 AND revoked_at IS NULL",
    )
    .bind(user_id)
    .execute(&state.pool)
    .await?;
    state.invalidate_user_cache(user_id);
    Ok(Json(json!({
        "ok": true,
        "id": user_id.to_string(),
        "sessionsRevoked": true,
    })))
}

pub async fn revoke_user_sessions(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(user_id): Path<i32>,
) -> Result<Json<Value>, ApiError> {
    let exists: Option<i32> = sqlx::query_scalar("SELECT id FROM users WHERE id = $1")
        .bind(user_id)
        .fetch_optional(&state.pool)
        .await?;
    if exists.is_none() {
        return Err(ApiError::not_found("User not found"));
    }
    let res = sqlx::query(
        "UPDATE refresh_tokens SET revoked_at = NOW() WHERE user_id = $1 AND revoked_at IS NULL",
    )
    .bind(user_id)
    .execute(&state.pool)
    .await?;
    state.invalidate_user_cache(user_id);
    Ok(Json(json!({
        "ok": true,
        "id": user_id.to_string(),
        "revoked": res.rows_affected(),
    })))
}

// ── Service status ───────────────────────────────────────────────────────────

async fn service_status(pool: &PgPool, name: &str) -> Option<Value> {
    let row =
        sqlx::query("SELECT name, status, message, updated_at FROM service_status WHERE name = $1")
            .bind(name)
            .fetch_optional(pool)
            .await
            .ok()
            .flatten()?;
    let updated: Option<DateTime<Utc>> = row.try_get("updated_at").ok().flatten();
    Some(json!({
        "name": row.try_get::<String, _>("name").unwrap_or_default(),
        "status": row.try_get::<String, _>("status").unwrap_or_default(),
        "message": row.try_get::<Option<String>, _>("message").ok().flatten(),
        "updatedAt": updated.map(|d| d.to_rfc3339()),
    }))
}

pub async fn status(State(state): State<AppState>, AdminUser(_admin): AdminUser) -> Json<Value> {
    Json(json!({
        "icmKeepalive": service_status(&state.pool, "icm_keepalive").await,
        "llm": llm_status(&state.settings),
    }))
}

// ── Library audio quality ────────────────────────────────────────────────────

#[derive(Debug, Default, Clone)]
struct ScanSnapshot {
    running: bool,
    scanned: usize,
    errors: usize,
    started_at: Option<String>,
    finished_at: Option<String>,
}

static SCAN_STATE: LazyLock<Mutex<ScanSnapshot>> =
    LazyLock::new(|| Mutex::new(ScanSnapshot::default()));

fn scan_snapshot_json() -> Value {
    let s = SCAN_STATE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    json!({
        "running": s.running,
        "scanned": s.scanned,
        "errors": s.errors,
        "startedAt": s.started_at,
        "finishedAt": s.finished_at,
    })
}

#[derive(Debug, Deserialize)]
pub struct DaysQuery {
    #[serde(default = "default_30")]
    pub days: i32,
}

fn default_30() -> i32 {
    30
}

#[derive(Debug, Deserialize)]
pub struct QualityTracksQuery {
    #[serde(default = "default_30")]
    pub days: i32,
    #[serde(default = "default_50")]
    pub limit: i64,
    #[serde(default)]
    pub offset: i64,
    pub tier: Option<i16>,
    pub q: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::extractors::deserialize_lenient_bool"
    )]
    pub only_errors: bool,
    #[serde(
        default,
        deserialize_with = "crate::extractors::deserialize_lenient_bool"
    )]
    pub only_suspect: bool,
    #[serde(default)]
    pub sort: String,
}

fn default_50() -> i64 {
    50
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QualityIdsRequest {
    #[serde(default)]
    pub track_ids: Vec<i64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QualityRedownloadRequest {
    #[serde(default)]
    pub track_ids: Vec<i64>,
    pub connector: Option<String>,
    pub external_id: Option<String>,
    #[serde(default = "default_true")]
    pub allow_fallback: bool,
    #[serde(default)]
    pub reset_unavailable: bool,
}

#[derive(Debug, Deserialize)]
pub struct QualityBatchLimitRequest {
    #[serde(default = "default_500")]
    pub limit: i64,
}

fn default_500() -> i64 {
    500
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QualityScanRequest {
    pub track_ids: Option<Vec<i64>>,
    #[serde(default)]
    pub all: bool,
    #[serde(default)]
    pub force: bool,
    pub limit: Option<i64>,
}

fn unique_ids_500(ids: &[i64]) -> Vec<i64> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &id in ids {
        if seen.insert(id) {
            out.push(id);
            if out.len() >= 500 {
                break;
            }
        }
    }
    out
}

fn shape_quality_stats(
    row: &sqlx::postgres::PgRow,
    with_bytes: bool,
    with_estimated: bool,
) -> Value {
    let tracks = row.try_get::<i64, _>("tracks").unwrap_or(0);
    let measured = row.try_get::<i64, _>("measured").unwrap_or(0);
    let unknown = (tracks - measured).max(0);
    let lossless = row.try_get::<i64, _>("lossless").unwrap_or(0);
    let lossless_share = if measured > 0 {
        ((lossless as f64 / measured as f64) * 1000.0).round() / 1000.0
    } else {
        0.0
    };
    let avg_lossy = row
        .try_get::<Option<f64>, _>("avg_lossy")
        .ok()
        .flatten()
        .map(|v| (v * 10.0).round() / 10.0);

    let mut obj = Map::new();
    obj.insert("tracks".to_owned(), json!(tracks));
    obj.insert("measured".to_owned(), json!(measured));
    obj.insert("unknown".to_owned(), json!(unknown));
    obj.insert("lossless".to_owned(), json!(lossless));
    obj.insert("losslessShare".to_owned(), json!(lossless_share));
    obj.insert("avgLossyBitrateKbps".to_owned(), json!(avg_lossy));
    obj.insert(
        "below192".to_owned(),
        json!(row.try_get::<i64, _>("below_192").unwrap_or(0)),
    );
    obj.insert(
        "distribution".to_owned(),
        json!({
            "lossless": row.try_get::<i64, _>("d_lossless").unwrap_or(0),
            "gte320": row.try_get::<i64, _>("d_gte320").unwrap_or(0),
            "b256": row.try_get::<i64, _>("d_b256").unwrap_or(0),
            "b192": row.try_get::<i64, _>("d_b192").unwrap_or(0),
            "b128": row.try_get::<i64, _>("d_b128").unwrap_or(0),
            "low128": row.try_get::<i64, _>("d_low128").unwrap_or(0),
            "unknown": row.try_get::<i64, _>("d_unknown").unwrap_or(0),
        }),
    );
    if with_bytes {
        obj.insert(
            "bytes".to_owned(),
            json!(row.try_get::<i64, _>("bytes").unwrap_or(0)),
        );
    }
    if with_estimated {
        obj.insert("estimated".to_owned(), json!(unknown));
    }
    Value::Object(obj)
}

pub async fn quality_overview(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    AppQuery(q): AppQuery<DaysQuery>,
) -> Result<Json<Value>, ApiError> {
    let days = q.days.clamp(0, 3650);
    // days=0 means "all time" in the UI; make_interval(days => 0) would mean "now".
    let window_days = if days > 0 { days } else { 36500 };

    let library_row = sqlx::query(
        r#"
        WITH local AS (
            SELECT DISTINCT ON (track_id) id, track_id, updated_at
            FROM track_sources
            WHERE connector = 'local' AND file_path IS NOT NULL AND available
            ORDER BY track_id, permanent DESC, updated_at DESC NULLS LAST
        )
        SELECT
            COUNT(*)::bigint AS tracks,
            COUNT(q.track_id) FILTER (WHERE q.error IS NULL AND q.tier > 0)::bigint AS measured,
            COUNT(*) FILTER (WHERE q.tier = 6 AND q.error IS NULL)::bigint AS lossless,
            (AVG(q.bitrate_kbps) FILTER (WHERE q.tier BETWEEN 1 AND 5 AND q.error IS NULL))::double precision AS avg_lossy,
            COUNT(*) FILTER (WHERE q.tier IN (1, 2) AND q.error IS NULL)::bigint AS below_192,
            COALESCE(SUM(q.bytes), 0)::bigint AS bytes,
            COUNT(*) FILTER (WHERE q.tier = 6 AND q.error IS NULL)::bigint AS d_lossless,
            COUNT(*) FILTER (WHERE q.tier = 5 AND q.error IS NULL)::bigint AS d_gte320,
            COUNT(*) FILTER (WHERE q.tier = 4 AND q.error IS NULL)::bigint AS d_b256,
            COUNT(*) FILTER (WHERE q.tier = 3 AND q.error IS NULL)::bigint AS d_b192,
            COUNT(*) FILTER (WHERE q.tier = 2 AND q.error IS NULL)::bigint AS d_b128,
            COUNT(*) FILTER (WHERE q.tier = 1 AND q.error IS NULL)::bigint AS d_low128,
            COUNT(*) FILTER (WHERE q.track_id IS NULL OR q.error IS NOT NULL OR q.tier = 0)::bigint AS d_unknown
        FROM local l
        LEFT JOIN track_quality q ON q.track_id = l.track_id
        "#,
    )
    .fetch_one(&state.pool)
    .await?;

    let downloaded_row = sqlx::query(
        r#"
        WITH local AS (
            SELECT DISTINCT ON (track_id) id, track_id, updated_at
            FROM track_sources
            WHERE connector = 'local' AND file_path IS NOT NULL AND available
            ORDER BY track_id, permanent DESC, updated_at DESC NULLS LAST
        )
        SELECT
            COUNT(*)::bigint AS tracks,
            COUNT(q.track_id) FILTER (WHERE q.error IS NULL AND q.tier > 0)::bigint AS measured,
            COUNT(*) FILTER (WHERE q.tier = 6 AND q.error IS NULL)::bigint AS lossless,
            (AVG(q.bitrate_kbps) FILTER (WHERE q.tier BETWEEN 1 AND 5 AND q.error IS NULL))::double precision AS avg_lossy,
            COUNT(*) FILTER (WHERE q.tier IN (1, 2) AND q.error IS NULL)::bigint AS below_192,
            COALESCE(SUM(q.bytes), 0)::bigint AS bytes,
            COUNT(*) FILTER (WHERE q.tier = 6 AND q.error IS NULL)::bigint AS d_lossless,
            COUNT(*) FILTER (WHERE q.tier = 5 AND q.error IS NULL)::bigint AS d_gte320,
            COUNT(*) FILTER (WHERE q.tier = 4 AND q.error IS NULL)::bigint AS d_b256,
            COUNT(*) FILTER (WHERE q.tier = 3 AND q.error IS NULL)::bigint AS d_b192,
            COUNT(*) FILTER (WHERE q.tier = 2 AND q.error IS NULL)::bigint AS d_b128,
            COUNT(*) FILTER (WHERE q.tier = 1 AND q.error IS NULL)::bigint AS d_low128,
            COUNT(*) FILTER (WHERE q.track_id IS NULL OR q.error IS NOT NULL OR q.tier = 0)::bigint AS d_unknown
        FROM local l
        LEFT JOIN track_quality q ON q.track_id = l.track_id
        WHERE l.updated_at >= NOW() - make_interval(days => $1)
        "#,
    )
    .bind(window_days)
    .fetch_one(&state.pool)
    .await?;

    let played_row = sqlx::query(
        r#"
        WITH played AS (
            SELECT DISTINCT track_id
            FROM events
            WHERE type = 'play' AND track_id IS NOT NULL
              AND COALESCE(occurred_at, received_at) >= NOW() - make_interval(days => $1)
        )
        SELECT
            COUNT(*)::bigint AS tracks,
            COUNT(q.track_id) FILTER (WHERE q.error IS NULL AND q.tier > 0)::bigint AS measured,
            COUNT(*) FILTER (WHERE q.tier = 6 AND q.error IS NULL)::bigint AS lossless,
            (AVG(q.bitrate_kbps) FILTER (WHERE q.tier BETWEEN 1 AND 5 AND q.error IS NULL))::double precision AS avg_lossy,
            COUNT(*) FILTER (WHERE q.tier IN (1, 2) AND q.error IS NULL)::bigint AS below_192,
            COUNT(*) FILTER (WHERE q.tier = 6 AND q.error IS NULL)::bigint AS d_lossless,
            COUNT(*) FILTER (WHERE q.tier = 5 AND q.error IS NULL)::bigint AS d_gte320,
            COUNT(*) FILTER (WHERE q.tier = 4 AND q.error IS NULL)::bigint AS d_b256,
            COUNT(*) FILTER (WHERE q.tier = 3 AND q.error IS NULL)::bigint AS d_b192,
            COUNT(*) FILTER (WHERE q.tier = 2 AND q.error IS NULL)::bigint AS d_b128,
            COUNT(*) FILTER (WHERE q.tier = 1 AND q.error IS NULL)::bigint AS d_low128,
            COUNT(*) FILTER (WHERE q.track_id IS NULL OR q.error IS NOT NULL OR q.tier = 0)::bigint AS d_unknown
        FROM played p
        LEFT JOIN track_quality q ON q.track_id = p.track_id
        "#,
    )
    .bind(window_days)
    .fetch_one(&state.pool)
    .await?;

    let pinned_row = sqlx::query(
        r#"
        WITH local AS (
            SELECT DISTINCT ON (track_id) id, track_id, updated_at
            FROM track_sources
            WHERE connector = 'local' AND file_path IS NOT NULL AND available
            ORDER BY track_id, permanent DESC, updated_at DESC NULLS LAST
        ), pinned AS (
            SELECT track_id FROM favorites
            UNION
            SELECT track_id FROM playlist_tracks
            UNION
            SELECT track_id FROM embed_widget_tracks
        )
        SELECT
            (SELECT COUNT(*)::bigint FROM pinned p LEFT JOIN local l ON l.track_id = p.track_id WHERE l.track_id IS NULL) AS missing,
            (SELECT COUNT(*)::bigint FROM download_jobs WHERE status = 'failed') AS failed,
            (SELECT COUNT(*)::bigint FROM download_jobs WHERE status IN ('pending', 'running')) AS pending
        "#,
    )
    .fetch_one(&state.pool)
    .await?;

    Ok(Json(json!({
        "days": days,
        "library": shape_quality_stats(&library_row, true, false),
        "downloaded": shape_quality_stats(&downloaded_row, true, false),
        "played": shape_quality_stats(&played_row, false, true),
        "missingCount": pinned_row.try_get::<i64, _>("missing").unwrap_or(0),
        "failedCount": pinned_row.try_get::<i64, _>("failed").unwrap_or(0),
        "pendingCount": pinned_row.try_get::<i64, _>("pending").unwrap_or(0),
        "generatedAt": chrono::Utc::now().to_rfc3339(),
    })))
}

pub async fn quality_tracks(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    AppQuery(q): AppQuery<QualityTracksQuery>,
) -> Result<Json<Value>, ApiError> {
    let lim = q.limit.clamp(1, 200);
    let offset = q.offset.max(0);
    let days = q.days.clamp(0, 3650);
    let needle = q.q.as_deref().map(str::trim).unwrap_or("");
    let pattern = if needle.is_empty() {
        None
    } else {
        Some(format!("%{}%", escape_like(needle)))
    };
    let order_sql = match q.sort.as_str() {
        "bitrate_desc" => "q.bitrate_kbps DESC NULLS LAST, t.id DESC",
        "bitrate_asc" => "q.bitrate_kbps ASC NULLS FIRST, t.id DESC",
        "tier_desc" => "q.tier DESC NULLS LAST, t.id DESC",
        "bytes_desc" => "q.bytes DESC NULLS LAST, t.id DESC",
        "plays_desc" => "plays DESC, t.id DESC",
        _ => "COALESCE(q.tier, 0) ASC, t.id DESC",
    };

    let total: i64 = sqlx::query_scalar(
        r#"
        SELECT COUNT(*)::bigint
        FROM tracks t
        JOIN track_sources s
          ON s.track_id = t.id AND s.connector = 'local' AND s.available
        LEFT JOIN track_quality q ON q.track_id = t.id
        WHERE ($1 = 0 OR q.measured_at IS NULL OR q.measured_at > NOW() - make_interval(days => $1))
          AND ($2::smallint IS NULL OR q.tier = $2)
          AND ($3::text IS NULL OR t.title ILIKE $3 ESCAPE '\' OR t.artists_text ILIKE $3 ESCAPE '\' OR COALESCE(t.album, '') ILIKE $3 ESCAPE '\')
          AND (NOT $4 OR q.error IS NOT NULL)
          AND (NOT $5 OR (q.lossless AND COALESCE(q.tier, 0) < 6))
        "#,
    )
    .bind(days)
    .bind(q.tier)
    .bind(pattern.as_deref())
    .bind(q.only_errors)
    .bind(q.only_suspect)
    .fetch_one(&state.pool)
    .await?;

    let sql = format!(
        r#"
        SELECT t.id, t.title, t.artists, t.album,
               s.updated_at AS downloaded_at,
               COALESCE(s.permanent, FALSE) AS permanent,
               (SELECT COUNT(*)::int FROM track_sources ls WHERE ls.track_id = t.id AND ls.connector = 'local' AND ls.available) AS local_count,
               (SELECT COUNT(*)::bigint FROM events e WHERE e.track_id = t.id AND e.type = 'play_start') AS plays,
               (SELECT MAX(rs.quality_tier) FROM track_sources rs WHERE rs.track_id = t.id AND rs.connector <> 'local' AND rs.available) AS best_remote_tier,
               (SELECT array_agg(DISTINCT rs.connector) FROM track_sources rs WHERE rs.track_id = t.id AND rs.connector <> 'local' AND rs.available) AS remote_sources,
               (SELECT status FROM download_jobs dj WHERE dj.track_id = t.id LIMIT 1) AS job_status,
               q.codec, q.bitrate_kbps, q.sample_rate, q.bit_depth,
               q.channels, q.lossless, q.tier, q.bytes, q.duration_sec,
               q.measured_at, q.error
        FROM tracks t
        JOIN track_sources s
          ON s.track_id = t.id AND s.connector = 'local' AND s.available
        LEFT JOIN track_quality q ON q.track_id = t.id
        WHERE ($1 = 0 OR q.measured_at IS NULL OR q.measured_at > NOW() - make_interval(days => $1))
          AND ($2::smallint IS NULL OR q.tier = $2)
          AND ($3::text IS NULL OR t.title ILIKE $3 ESCAPE '\' OR t.artists_text ILIKE $3 ESCAPE '\' OR COALESCE(t.album, '') ILIKE $3 ESCAPE '\')
          AND (NOT $4 OR q.error IS NOT NULL)
          AND (NOT $5 OR (q.lossless AND COALESCE(q.tier, 0) < 6))
        ORDER BY {order_sql}
        LIMIT $6 OFFSET $7
        "#
    );
    let rows = sqlx::query(kwhale_db::sqlx::AssertSqlSafe(sql))
        .bind(days)
        .bind(q.tier)
        .bind(pattern.as_deref())
        .bind(q.only_errors)
        .bind(q.only_suspect)
        .bind(lim)
        .bind(offset)
        .fetch_all(&state.pool)
        .await?;

    let items: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            let tid: i64 = r.try_get("id").unwrap_or_default();
            let measured: Option<DateTime<Utc>> = r.try_get("measured_at").ok().flatten();
            let dl_at: Option<DateTime<Utc>> = r.try_get("downloaded_at").ok().flatten();
            let tier: i16 = r.try_get::<Option<i16>, _>("tier").ok().flatten().unwrap_or(0);
            let best_remote: Option<i32> = r.try_get::<Option<i32>, _>("best_remote_tier").ok().flatten();
            let can_upgrade = best_remote.is_some_and(|bt| bt > i32::from(tier));
            let codec: Option<String> = r.try_get("codec").ok().flatten();
            let bitrate: Option<i32> = r.try_get("bitrate_kbps").ok().flatten();
            let sample_rate: Option<i32> = r.try_get("sample_rate").ok().flatten();
            let bit_depth: Option<i32> = r.try_get("bit_depth").ok().flatten();
            let channels: Option<i32> = r.try_get("channels").ok().flatten();
            let lossless: bool = r.try_get::<Option<bool>, _>("lossless").ok().flatten().unwrap_or(false);
            let bytes: Option<i64> = r.try_get("bytes").ok().flatten();
            let duration_sec: Option<f32> = r.try_get("duration_sec").ok().flatten();
            let error: Option<String> = r.try_get("error").ok().flatten();
            let quality_obj = json!({
                "codec": codec,
                "bitrateKbps": bitrate,
                "sampleRate": sample_rate,
                "bitDepth": bit_depth,
                "channels": channels,
                "lossless": lossless,
                "tier": tier,
                "bytes": bytes,
                "durationSec": duration_sec,
                "measuredAt": measured.map(|d| d.to_rfc3339()),
                "error": error,
            });
            json!({
                "id": tid.to_string(),
                "title": r.try_get::<String, _>("title").unwrap_or_default(),
                "artists": r.try_get::<Option<Vec<String>>, _>("artists").ok().flatten().unwrap_or_default(),
                "album": r.try_get::<Option<String>, _>("album").ok().flatten(),
                "hasLocal": true,
                "permanent": r.try_get::<bool, _>("permanent").unwrap_or(false),
                "localCount": r.try_get::<i32, _>("local_count").unwrap_or(1),
                "downloadedAt": dl_at.map(|d| d.to_rfc3339()),
                "plays": r.try_get::<i64, _>("plays").unwrap_or(0),
                "best": best_remote,
                "sources": r.try_get::<Option<Vec<String>>, _>("remote_sources").ok().flatten().unwrap_or_default(),
                "canUpgrade": can_upgrade,
                "job": r.try_get::<Option<String>, _>("job_status").ok().flatten(),
                "quality": quality_obj,
                "codec": codec,
                "bitrateKbps": bitrate,
                "sampleRate": sample_rate,
                "bitDepth": bit_depth,
                "channels": channels,
                "lossless": lossless,
                "tier": tier,
                "bytes": bytes,
                "durationSec": duration_sec,
                "measuredAt": measured.map(|d| d.to_rfc3339()),
                "error": error,
            })
        })
        .collect();
    Ok(Json(
        json!({ "items": items, "total": total, "limit": lim, "offset": offset }),
    ))
}

pub async fn quality_scan_status(AdminUser(_admin): AdminUser) -> Json<Value> {
    Json(scan_snapshot_json())
}

pub async fn quality_rescan(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    body: axum::body::Bytes,
) -> Result<Json<Value>, ApiError> {
    let req: QualityScanRequest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        QualityScanRequest::default()
    } else {
        serde_json::from_slice(&body)
            .map_err(|e| ApiError::bad_request(format!("invalid JSON: {e}")))?
    };

    if let Some(ref ids) = req.track_ids
        && !ids.is_empty()
    {
        let ids = unique_ids_500(ids);
        let rows = sqlx::query(
            r#"
            SELECT id, track_id, file_path
            FROM track_sources
            WHERE connector = 'local' AND available AND file_path IS NOT NULL
              AND track_id = ANY($1)
            "#,
        )
        .bind(&ids)
        .fetch_all(&state.pool)
        .await?;
        let mut ok_n = 0usize;
        let mut err_n = 0usize;
        for r in rows {
            let sid: i64 = r.try_get("id")?;
            let tid: i64 = r.try_get("track_id")?;
            let fp: String = r.try_get("file_path")?;
            let path = PathBuf::from(fp);
            match tokio::task::spawn_blocking(move || probe_file(&path)).await {
                Ok(Ok(q)) => {
                    if upsert_track_quality(&state.pool, tid, sid, &q)
                        .await
                        .is_ok()
                    {
                        ok_n += 1;
                    } else {
                        err_n += 1;
                    }
                }
                _ => err_n += 1,
            }
        }
        return Ok(Json(json!({
            "mode": "selected",
            "scanned": ok_n,
            "errors": err_n,
        })));
    }

    let limit = if req.all {
        50_000
    } else {
        req.limit.unwrap_or(500).clamp(1, 5000)
    };
    let force_scan = req.force;
    let already_running = {
        let mut guard = SCAN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if guard.running {
            true
        } else {
            guard.running = true;
            guard.scanned = 0;
            guard.errors = 0;
            guard.started_at = Some(Utc::now().to_rfc3339());
            guard.finished_at = None;
            false
        }
    };
    if !already_running {
        let pool = state.pool.clone();
        tokio::spawn(async move {
            let res = kwhale_media::quality::scan_all_with_options(&pool, limit, force_scan).await;
            let mut guard = SCAN_STATE.lock().unwrap_or_else(|e| e.into_inner());
            if let Ok((ok_n, err_n)) = res {
                guard.scanned = ok_n;
                guard.errors = err_n;
            }
            guard.running = false;
            guard.finished_at = Some(Utc::now().to_rfc3339());
        });
    }
    let mut out = scan_snapshot_json();
    if let Some(obj) = out.as_object_mut() {
        obj.insert("mode".to_owned(), json!("all"));
        obj.insert("started".to_owned(), json!(!already_running));
    }
    Ok(Json(out))
}

pub async fn quality_redownload(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    AppJson(body): AppJson<QualityRedownloadRequest>,
) -> Result<Json<Value>, ApiError> {
    let ids = unique_ids_500(&body.track_ids);
    let mut queued = 0usize;
    for tid in ids {
        if body.reset_unavailable {
            let _ = sqlx::query(
                "UPDATE track_sources SET available = TRUE WHERE track_id = $1 AND connector <> 'local'",
            )
            .bind(tid)
            .execute(&state.pool)
            .await;
        }
        if matches!(
            downloader::enqueue(
                &state.pool,
                tid,
                None,
                None,
                true,
                body.connector.as_deref(),
                body.external_id.as_deref(),
                body.allow_fallback,
            )
            .await,
            Ok(Some(_))
        ) {
            queued += 1;
        }
    }
    Ok(Json(json!({ "ok": true, "queued": queued })))
}

pub async fn quality_reconcile(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    body: axum::body::Bytes,
) -> Result<Json<Value>, ApiError> {
    let limit = if body.iter().all(|b| b.is_ascii_whitespace()) {
        500
    } else {
        serde_json::from_slice::<QualityBatchLimitRequest>(&body)
            .map_err(|e| ApiError::bad_request(format!("invalid JSON: {e}")))?
            .limit
            .clamp(1, 1000)
    };
    let rows = sqlx::query(
        r#"
        SELECT id, track_id, file_path
        FROM track_sources
        WHERE connector = 'local' AND available
        ORDER BY track_id
        LIMIT $1
        "#,
    )
    .bind(limit)
    .fetch_all(&state.pool)
    .await?;
    let mut missing = 0usize;
    let mut queued = 0usize;
    for r in rows {
        let sid: i64 = r.try_get("id")?;
        let tid: i64 = r.try_get("track_id")?;
        let fp: Option<String> = r.try_get("file_path").ok().flatten();
        let exists = fp.as_deref().is_some_and(|p| StdPath::new(p).is_file());
        if !exists {
            missing += 1;
            let _ = sqlx::query("UPDATE track_sources SET available = FALSE WHERE id = $1")
                .bind(sid)
                .execute(&state.pool)
                .await;
            if matches!(
                downloader::enqueue(&state.pool, tid, None, None, true, None, None, true).await,
                Ok(Some(_))
            ) {
                queued += 1;
            }
        }
    }
    Ok(Json(json!({ "missing": missing, "queued": queued })))
}

pub async fn quality_auto_upgrade(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    body: axum::body::Bytes,
) -> Result<Json<Value>, ApiError> {
    let limit = if body.iter().all(|b| b.is_ascii_whitespace()) {
        200
    } else {
        serde_json::from_slice::<QualityBatchLimitRequest>(&body)
            .map_err(|e| ApiError::bad_request(format!("invalid JSON: {e}")))?
            .limit
            .clamp(1, 2000)
    };
    let tids: Vec<i64> = sqlx::query_scalar(
        r#"
        SELECT q.track_id
        FROM track_quality q
        WHERE q.tier < 6
          AND EXISTS (
              SELECT 1 FROM track_sources rs
              WHERE rs.track_id = q.track_id
                AND rs.connector <> 'local'
                AND rs.available
                AND COALESCE(rs.quality_tier, 0) > q.tier
          )
        ORDER BY q.tier ASC, q.track_id DESC
        LIMIT $1
        "#,
    )
    .bind(limit)
    .fetch_all(&state.pool)
    .await?;
    let mut queued = 0usize;
    for tid in tids {
        if matches!(
            downloader::enqueue(&state.pool, tid, None, None, true, None, None, true).await,
            Ok(Some(_))
        ) {
            queued += 1;
        }
    }
    Ok(Json(json!({ "ok": true, "queued": queued })))
}

pub async fn quality_delete(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    AppJson(body): AppJson<QualityIdsRequest>,
) -> Result<Json<Value>, ApiError> {
    let ids = unique_ids_500(&body.track_ids);
    let q_dir = music_dir(&state.settings).join("_orphaned").join("quality");
    fs::create_dir_all(&q_dir)
        .await
        .map_err(|e| ApiError::internal(e.to_string()))?;
    let mut deleted = 0usize;
    let mut deleted_files = 0usize;
    let mut bytes_freed = 0u64;
    let mut skipped = 0usize;
    for tid in ids {
        let rows = sqlx::query(
            "SELECT id, file_path, COALESCE(permanent, FALSE) AS permanent FROM track_sources WHERE track_id = $1 AND connector = 'local'",
        )
        .bind(tid)
        .fetch_all(&state.pool)
        .await?;
        let has_permanent = rows
            .iter()
            .any(|r| r.try_get::<bool, _>("permanent").unwrap_or(false));
        if has_permanent {
            skipped += 1;
            continue;
        }
        for r in &rows {
            if let Ok(Some(fp)) = r.try_get::<Option<String>, _>("file_path") {
                let src = StdPath::new(&fp);
                if src.is_file() {
                    let sz = fs::metadata(src).await.map(|m| m.len()).unwrap_or(0);
                    let fname = src
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("audio.bin");
                    let dest =
                        q_dir.join(format!("{tid}-{}-{fname}", Utc::now().timestamp_millis()));
                    let moved = match fs::rename(src, &dest).await {
                        Ok(()) => true,
                        Err(_) => {
                            fs::copy(src, &dest).await.is_ok() && fs::remove_file(src).await.is_ok()
                        }
                    };
                    if moved {
                        deleted_files += 1;
                        bytes_freed += sz;
                    }
                }
            }
        }
        sqlx::query("DELETE FROM track_sources WHERE track_id = $1 AND connector = 'local'")
            .bind(tid)
            .execute(&state.pool)
            .await?;
        sqlx::query("DELETE FROM track_quality WHERE track_id = $1")
            .bind(tid)
            .execute(&state.pool)
            .await?;
        deleted += 1;
    }
    Ok(Json(json!({
        "ok": true,
        "deleted": deleted,
        "deletedFiles": deleted_files,
        "bytesFreed": bytes_freed,
        "skipped": skipped,
    })))
}

pub async fn quality_replace_track(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(track_id): Path<i64>,
    multipart: Multipart,
) -> Result<Json<Value>, ApiError> {
    let exists: Option<i64> = sqlx::query_scalar("SELECT id FROM tracks WHERE id = $1")
        .bind(track_id)
        .fetch_optional(&state.pool)
        .await?;
    if exists.is_none() {
        return Err(ApiError::not_found("Track not found"));
    }

    let staging = kwhale_media::library::staging_dir(&state.settings);
    let (tmp_path, mime, total_bytes) =
        stream_replace_upload(multipart, &staging, &format!("qrep-{track_id}")).await?;

    let res = kwhale_media::library::replace_track_file(
        &state.pool,
        &state.settings,
        track_id,
        &tmp_path,
        &mime,
        "manual_replace",
        true,
        None,
        true,
        true,
    )
    .await;
    let _ = fs::remove_file(&tmp_path).await;
    let replaced = res.map_err(|e| ApiError::bad_request(e.to_string()))?;

    Ok(Json(json!({
        "ok": true,
        "trackId": track_id.to_string(),
        "filePath": replaced.file_path,
        "codec": replaced.codec,
        "bitrateKbps": replaced.bitrate_kbps,
        "versionId": replaced.version_id,
        "bytes": total_bytes,
    })))
}

// ── Recommendations admin ────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExplainPromptRequest {
    pub prompt: String,
    #[serde(default = "default_40")]
    pub size: usize,
    pub user_id: Option<i32>,
    pub llm_api_key: Option<String>,
    pub llm_endpoint: Option<String>,
    pub llm_model: Option<String>,
}

fn default_40() -> usize {
    40
}

pub async fn recommendations_overview(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Result<Json<Value>, ApiError> {
    let data = kwhale_rec::analytics::overview(&state.pool, &state.settings).await?;
    Ok(Json(data))
}

pub async fn recommendations_refresh(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Result<Json<Value>, ApiError> {
    kwhale_rec::stats::refresh_stats(&state.pool).await?;
    state.rec.clear_cache();
    let overview = kwhale_rec::analytics::overview(&state.pool, &state.settings).await?;
    Ok(Json(json!({ "ok": true, "overview": overview })))
}

pub async fn recommendations_weekly_run(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Result<Json<Value>, ApiError> {
    let report = kwhale_rec::weekly_releases::run(&state.pool, true).await?;
    let mut val = serde_json::to_value(report).unwrap_or_else(|_| json!({}));
    if let Some(obj) = val.as_object_mut() {
        obj.insert("ok".to_owned(), json!(true));
    }
    Ok(Json(val))
}

pub async fn recommendations_explain_prompt(
    State(state): State<AppState>,
    AdminUser(admin): AdminUser,
    AppJson(body): AppJson<ExplainPromptRequest>,
) -> Json<Value> {
    let uid = body.user_id.unwrap_or(admin.id);
    let overrides = LlmOverrides {
        api_key: body.llm_api_key,
        endpoint: body.llm_endpoint,
        model: body.llm_model,
    };
    Json(
        state
            .rec
            .explain_prompt(
                &state.pool,
                &state.settings,
                &state.http,
                uid,
                &body.prompt,
                body.size.clamp(1, 100),
                &overrides,
            )
            .await,
    )
}

// ── Censorship reports ───────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct CensorshipListQuery {
    pub status: Option<String>,
    #[serde(default = "default_50")]
    pub limit: i64,
    #[serde(default)]
    pub offset: i64,
}

#[derive(Debug, Deserialize)]
pub struct CensorshipResolveRequest {
    #[serde(default = "default_resolved")]
    pub status: String,
}

fn default_resolved() -> String {
    "resolved".to_owned()
}

pub async fn list_censorship_reports(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    AppQuery(q): AppQuery<CensorshipListQuery>,
) -> Result<Json<Value>, ApiError> {
    let lim = q.limit.clamp(1, 200);
    let offset = q.offset.max(0);
    let status_filter: Option<&str> = match q.status.as_deref().map(str::trim) {
        None | Some("") => Some("pending"),
        Some("all") => None,
        Some(other) => Some(other),
    };
    let rows = sqlx::query(
        r#"
        SELECT cr.id, cr.track_id, cr.reason, cr.comment, cr.position_ms,
               cr.status, cr.created_at, cr.updated_at, cr.last_job_id,
               t.title, t.artists, t.album,
               u.username, u.display_name,
               EXISTS (
                   SELECT 1 FROM track_sources s
                   WHERE s.track_id = cr.track_id AND s.connector = 'local' AND s.available
               ) AS has_local
        FROM censorship_reports cr
        JOIN tracks t ON t.id = cr.track_id
        LEFT JOIN users u ON u.id = cr.user_id
        WHERE ($1::text IS NULL OR cr.status = $1)
        ORDER BY cr.created_at DESC
        LIMIT $2 OFFSET $3
        "#,
    )
    .bind(status_filter)
    .bind(lim)
    .bind(offset)
    .fetch_all(&state.pool)
    .await?;

    let pending: i64 = sqlx::query_scalar(
        "SELECT COUNT(*)::bigint FROM censorship_reports WHERE status = 'pending'",
    )
    .fetch_one(&state.pool)
    .await?;

    let items: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            let created: Option<DateTime<Utc>> = r.try_get("created_at").ok().flatten();
            let updated: Option<DateTime<Utc>> = r.try_get("updated_at").ok().flatten();
            let username: Option<String> = r.try_get("username").ok().flatten();
            let display_name: Option<String> = r.try_get("display_name").ok().flatten();
            let user_label = display_name.or(username);
            json!({
                "id": r.try_get::<i64, _>("id").unwrap_or_default(),
                "trackId": r.try_get::<i64, _>("track_id").unwrap_or_default().to_string(),
                "title": r.try_get::<String, _>("title").unwrap_or_default(),
                "artists": r.try_get::<Option<Vec<String>>, _>("artists").ok().flatten().unwrap_or_default(),
                "album": r.try_get::<Option<String>, _>("album").ok().flatten(),
                "reason": r.try_get::<String, _>("reason").unwrap_or_default(),
                "comment": r.try_get::<Option<String>, _>("comment").ok().flatten(),
                "positionMs": r.try_get::<Option<i64>, _>("position_ms").ok().flatten(),
                "status": r.try_get::<String, _>("status").unwrap_or_default(),
                "lastJobId": r.try_get::<Option<i64>, _>("last_job_id").ok().flatten(),
                "hasLocal": r.try_get::<bool, _>("has_local").unwrap_or(false),
                "user": user_label,
                "reporter": user_label,
                "createdAt": created.map(|d| d.to_rfc3339()),
                "updatedAt": updated.map(|d| d.to_rfc3339()),
            })
        })
        .collect();
    Ok(Json(json!({ "items": items, "pendingCount": pending })))
}

pub async fn resolve_censorship_report(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(report_id): Path<i64>,
    AppJson(body): AppJson<CensorshipResolveRequest>,
) -> Result<Json<Value>, ApiError> {
    if !matches!(
        body.status.as_str(),
        "pending" | "resolved" | "dismissed" | "rejected"
    ) {
        return Err(ApiError::bad_request(
            "status must be pending, resolved, dismissed or rejected",
        ));
    }
    let row = sqlx::query(
        r#"
        UPDATE censorship_reports
        SET status = $2, updated_at = NOW()
        WHERE id = $1
        RETURNING id, status, updated_at
        "#,
    )
    .bind(report_id)
    .bind(&body.status)
    .fetch_optional(&state.pool)
    .await?
    .ok_or_else(|| ApiError::not_found("Report not found"))?;
    let updated: Option<DateTime<Utc>> = row.try_get("updated_at").ok().flatten();
    Ok(Json(json!({
        "ok": true,
        "id": row.try_get::<i64, _>("id").unwrap_or(report_id),
        "status": row.try_get::<String, _>("status").unwrap_or(body.status),
        "updatedAt": updated.map(|d| d.to_rfc3339()),
    })))
}

pub async fn replace_censored_track(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(report_id): Path<i64>,
    req: axum::extract::Request,
) -> Result<Json<Value>, ApiError> {
    let tid: i64 = sqlx::query_scalar("SELECT track_id FROM censorship_reports WHERE id = $1")
        .bind(report_id)
        .fetch_optional(&state.pool)
        .await?
        .ok_or_else(|| ApiError::not_found("Report not found"))?;

    let is_multipart = req
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("multipart/form-data"));
    if is_multipart {
        use axum::extract::FromRequest as _;
        let multipart = Multipart::from_request(req, &state)
            .await
            .map_err(|e| ApiError::bad_request(format!("multipart error: {e}")))?;
        let staging = kwhale_media::library::staging_dir(&state.settings);
        let (tmp_path, mime, total_bytes) =
            stream_replace_upload(multipart, &staging, &format!("crep-{report_id}")).await?;
        let res = kwhale_media::library::replace_track_file(
            &state.pool,
            &state.settings,
            tid,
            &tmp_path,
            &mime,
            "manual_censorship",
            true,
            None,
            true,
            true,
        )
        .await;
        let _ = fs::remove_file(&tmp_path).await;
        let replaced = res.map_err(|e| ApiError::bad_request(e.to_string()))?;
        sqlx::query(
            "UPDATE censorship_reports SET status = 'resolved', updated_at = NOW() WHERE id = $1",
        )
        .bind(report_id)
        .execute(&state.pool)
        .await?;
        return Ok(Json(json!({
            "ok": true,
            "reportId": report_id,
            "trackId": tid.to_string(),
            "filePath": replaced.file_path,
            "versionId": replaced.version_id,
            "bytes": total_bytes,
            "status": "resolved",
        })));
    }

    let job_id: i64 = sqlx::query_scalar(
        r#"
        INSERT INTO replacement_jobs (track_id, report_id, kind, state, priority, shadow)
        VALUES ($1, $2, 'censored', 'queued', 10, FALSE)
        RETURNING id
        "#,
    )
    .bind(tid)
    .bind(report_id)
    .fetch_one(&state.pool)
    .await?;

    sqlx::query("UPDATE censorship_reports SET last_job_id = $2, updated_at = NOW() WHERE id = $1")
        .bind(report_id)
        .bind(job_id)
        .execute(&state.pool)
        .await?;

    Ok(Json(json!({
        "ok": true,
        "reportId": report_id,
        "trackId": tid.to_string(),
        "jobId": job_id,
    })))
}

// ── Replacement layer & Soulseek diagnostics ─────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct ReplacementJobsQuery {
    pub state: Option<String>,
    pub kind: Option<String>,
    #[serde(default = "default_50")]
    pub limit: i64,
    #[serde(default)]
    pub offset: i64,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplacementApproveRequest {
    pub candidate_id: Option<i64>,
}

#[derive(Debug, Deserialize)]
pub struct SoulseekDiagSearchRequest {
    pub query: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SoulseekHealRequest {
    #[serde(default)]
    pub force_hard: bool,
}

fn iso_opt(dt: Option<DateTime<Utc>>) -> Option<String> {
    dt.map(|d| d.to_rfc3339())
}

pub async fn list_replacement_jobs(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    AppQuery(q): AppQuery<ReplacementJobsQuery>,
) -> Result<Json<Value>, ApiError> {
    let lim = q.limit.clamp(1, 200);
    let offset = q.offset.max(0);
    let rows = sqlx::query(
        r#"
        SELECT j.id, j.track_id, j.report_id, j.kind, j.state, j.priority,
               j.batch_no, j.attempts, j.shadow, j.tokens_total,
               j.cost_usd::float8 AS cost_usd, j.applied_candidate_id,
               j.applied_version_id, j.error, j.created_at, j.updated_at,
               j.started_at, j.finished_at,
               t.title, t.artists, t.album
        FROM replacement_jobs j
        JOIN tracks t ON t.id = j.track_id
        WHERE ($1::text IS NULL OR j.state = $1)
          AND ($2::text IS NULL OR j.kind = $2)
        ORDER BY j.created_at DESC, j.id DESC
        LIMIT $3 OFFSET $4
        "#,
    )
    .bind(q.state.as_deref().filter(|s| !s.is_empty()))
    .bind(q.kind.as_deref().filter(|s| !s.is_empty()))
    .bind(lim)
    .bind(offset)
    .fetch_all(&state.pool)
    .await?;

    let items: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            json!({
                "id": r.try_get::<i64, _>("id").unwrap_or_default(),
                "trackId": r.try_get::<i64, _>("track_id").unwrap_or_default().to_string(),
                "reportId": r.try_get::<Option<i64>, _>("report_id").ok().flatten(),
                "kind": r.try_get::<String, _>("kind").unwrap_or_default(),
                "state": r.try_get::<String, _>("state").unwrap_or_default(),
                "priority": r.try_get::<i32, _>("priority").unwrap_or(100),
                "batchNo": r.try_get::<i32, _>("batch_no").unwrap_or(0),
                "attempts": r.try_get::<i32, _>("attempts").unwrap_or(0),
                "shadow": r.try_get::<bool, _>("shadow").unwrap_or(true),
                "tokensTotal": r.try_get::<i32, _>("tokens_total").unwrap_or(0),
                "costUsd": r.try_get::<f64, _>("cost_usd").unwrap_or(0.0),
                "appliedCandidateId": r.try_get::<Option<i64>, _>("applied_candidate_id").ok().flatten(),
                "appliedVersionId": r.try_get::<Option<i64>, _>("applied_version_id").ok().flatten(),
                "error": r.try_get::<Option<String>, _>("error").ok().flatten(),
                "title": r.try_get::<String, _>("title").unwrap_or_default(),
                "artists": r.try_get::<Option<Vec<String>>, _>("artists").ok().flatten().unwrap_or_default(),
                "album": r.try_get::<Option<String>, _>("album").ok().flatten(),
                "createdAt": iso_opt(r.try_get("created_at").ok().flatten()),
                "updatedAt": iso_opt(r.try_get("updated_at").ok().flatten()),
                "startedAt": iso_opt(r.try_get("started_at").ok().flatten()),
                "finishedAt": iso_opt(r.try_get("finished_at").ok().flatten()),
            })
        })
        .collect();
    Ok(Json(json!({ "items": items })))
}

pub async fn get_replacement_job_detail(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(job_id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    let jr = sqlx::query(
        r#"
        SELECT j.id, j.track_id, j.report_id, j.kind, j.state, j.priority,
               j.batch_no, j.attempts, j.shadow, j.tokens_total,
               j.cost_usd::float8 AS cost_usd, j.metrics, j.evidence,
               j.applied_candidate_id, j.applied_version_id, j.error,
               j.created_at, j.updated_at, j.started_at, j.finished_at,
               t.title, t.artists, t.album, t.duration_sec, t.isrc
        FROM replacement_jobs j
        JOIN tracks t ON t.id = j.track_id
        WHERE j.id = $1
        "#,
    )
    .bind(job_id)
    .fetch_optional(&state.pool)
    .await?
    .ok_or_else(|| ApiError::not_found("Replacement job not found"))?;
    let tid: i64 = jr.try_get("track_id")?;

    let cands = sqlx::query(
        r#"
        SELECT id, batch_no, source, external_ref, title, artists, duration_sec,
               bitrate_kbps, ext, quality_tier, lossless_verdict, cutoff_hz,
               download_status, reject_reason, created_at
        FROM replacement_candidates
        WHERE job_id = $1
        ORDER BY batch_no, id
        "#,
    )
    .bind(job_id)
    .fetch_all(&state.pool)
    .await?;
    let candidates: Vec<Value> = cands
        .into_iter()
        .map(|r| {
            json!({
                "id": r.try_get::<i64, _>("id").unwrap_or_default(),
                "batchNo": r.try_get::<i32, _>("batch_no").unwrap_or(1),
                "source": r.try_get::<String, _>("source").unwrap_or_default(),
                "externalRef": r.try_get::<String, _>("external_ref").unwrap_or_default(),
                "title": r.try_get::<Option<String>, _>("title").ok().flatten(),
                "artists": r.try_get::<Option<Vec<String>>, _>("artists").ok().flatten().unwrap_or_default(),
                "durationSec": r.try_get::<Option<f64>, _>("duration_sec").ok().flatten(),
                "bitrateKbps": r.try_get::<Option<i32>, _>("bitrate_kbps").ok().flatten(),
                "ext": r.try_get::<Option<String>, _>("ext").ok().flatten(),
                "qualityTier": r.try_get::<Option<i32>, _>("quality_tier").ok().flatten(),
                "losslessVerdict": r.try_get::<Option<String>, _>("lossless_verdict").ok().flatten(),
                "cutoffHz": r.try_get::<Option<f64>, _>("cutoff_hz").ok().flatten(),
                "downloadStatus": r.try_get::<String, _>("download_status").unwrap_or_default(),
                "rejectReason": r.try_get::<Option<String>, _>("reject_reason").ok().flatten(),
                "createdAt": iso_opt(r.try_get("created_at").ok().flatten()),
            })
        })
        .collect();

    let pairs_rows = sqlx::query(
        r#"
        SELECT id, candidate_id, pass, analysis_status, lag_sec, tempo_drift_sec,
               global_corr, profile, overview_path, zoom_path, created_at
        FROM replacement_pairs
        WHERE job_id = $1
        ORDER BY id
        "#,
    )
    .bind(job_id)
    .fetch_all(&state.pool)
    .await?;
    let pairs: Vec<Value> = pairs_rows
        .into_iter()
        .map(|r| {
            let ov: Option<String> = r.try_get("overview_path").ok().flatten();
            let zm: Option<String> = r.try_get("zoom_path").ok().flatten();
            json!({
                "id": r.try_get::<i64, _>("id").unwrap_or_default(),
                "candidateId": r.try_get::<i64, _>("candidate_id").unwrap_or_default(),
                "pass": r.try_get::<String, _>("pass").unwrap_or_default(),
                "analysisStatus": r.try_get::<String, _>("analysis_status").unwrap_or_default(),
                "lagSec": r.try_get::<Option<f64>, _>("lag_sec").ok().flatten(),
                "tempoDriftSec": r.try_get::<Option<f64>, _>("tempo_drift_sec").ok().flatten(),
                "globalCorr": r.try_get::<Option<f64>, _>("global_corr").ok().flatten(),
                "profile": r.try_get::<Value, _>("profile").unwrap_or_else(|_| json!({})),
                "hasOverview": ov.as_deref().is_some_and(|p| StdPath::new(p).is_file()),
                "hasZoom": zm.as_deref().is_some_and(|p| StdPath::new(p).is_file()),
                "createdAt": iso_opt(r.try_get("created_at").ok().flatten()),
            })
        })
        .collect();

    let dec_rows = sqlx::query(
        r#"
        SELECT id, batch_no, stage, best_candidate_id, verdict, confidence,
               reason, model, cost_usd::float8 AS cost_usd, elapsed_s, created_at
        FROM replacement_decisions
        WHERE job_id = $1
        ORDER BY id
        "#,
    )
    .bind(job_id)
    .fetch_all(&state.pool)
    .await?;
    let decisions: Vec<Value> = dec_rows
        .into_iter()
        .map(|r| {
            json!({
                "id": r.try_get::<i64, _>("id").unwrap_or_default(),
                "batchNo": r.try_get::<i32, _>("batch_no").unwrap_or(1),
                "stage": r.try_get::<String, _>("stage").unwrap_or_default(),
                "bestCandidateId": r.try_get::<Option<i64>, _>("best_candidate_id").ok().flatten(),
                "verdict": r.try_get::<String, _>("verdict").unwrap_or_default(),
                "confidence": r.try_get::<Option<String>, _>("confidence").ok().flatten(),
                "reason": r.try_get::<Option<String>, _>("reason").ok().flatten(),
                "model": r.try_get::<Option<String>, _>("model").ok().flatten(),
                "costUsd": r.try_get::<f64, _>("cost_usd").unwrap_or(0.0),
                "elapsedS": r.try_get::<Option<f64>, _>("elapsed_s").ok().flatten(),
                "createdAt": iso_opt(r.try_get("created_at").ok().flatten()),
            })
        })
        .collect();

    let ver_rows = sqlx::query(
        r#"
        SELECT id, file_path, codec, bitrate_kbps, duration_sec, reason, created_at, rolled_back_at
        FROM track_versions
        WHERE track_id = $1
        ORDER BY created_at DESC
        LIMIT 20
        "#,
    )
    .bind(tid)
    .fetch_all(&state.pool)
    .await?;
    let versions: Vec<Value> = ver_rows
        .into_iter()
        .map(|r| {
            json!({
                "id": r.try_get::<i64, _>("id").unwrap_or_default(),
                "filePath": r.try_get::<String, _>("file_path").unwrap_or_default(),
                "codec": r.try_get::<Option<String>, _>("codec").ok().flatten(),
                "bitrateKbps": r.try_get::<Option<i32>, _>("bitrate_kbps").ok().flatten(),
                "durationSec": r.try_get::<Option<f64>, _>("duration_sec").ok().flatten(),
                "reason": r.try_get::<String, _>("reason").unwrap_or_default(),
                "createdAt": iso_opt(r.try_get("created_at").ok().flatten()),
                "rolledBackAt": iso_opt(r.try_get("rolled_back_at").ok().flatten()),
            })
        })
        .collect();

    Ok(Json(json!({
        "job": {
            "id": jr.try_get::<i64, _>("id").unwrap_or(job_id),
            "trackId": tid.to_string(),
            "reportId": jr.try_get::<Option<i64>, _>("report_id").ok().flatten(),
            "kind": jr.try_get::<String, _>("kind").unwrap_or_default(),
            "state": jr.try_get::<String, _>("state").unwrap_or_default(),
            "priority": jr.try_get::<i32, _>("priority").unwrap_or(100),
            "shadow": jr.try_get::<bool, _>("shadow").unwrap_or(true),
            "tokensTotal": jr.try_get::<i32, _>("tokens_total").unwrap_or(0),
            "costUsd": jr.try_get::<f64, _>("cost_usd").unwrap_or(0.0),
            "metrics": jr.try_get::<Value, _>("metrics").unwrap_or_else(|_| json!({})),
            "evidence": jr.try_get::<Value, _>("evidence").unwrap_or_else(|_| json!({})),
            "error": jr.try_get::<Option<String>, _>("error").ok().flatten(),
            "title": jr.try_get::<String, _>("title").unwrap_or_default(),
            "artists": jr.try_get::<Option<Vec<String>>, _>("artists").ok().flatten().unwrap_or_default(),
            "album": jr.try_get::<Option<String>, _>("album").ok().flatten(),
            "durationSec": jr.try_get::<Option<i32>, _>("duration_sec").ok().flatten(),
            "isrc": jr.try_get::<Option<String>, _>("isrc").ok().flatten(),
            "createdAt": iso_opt(jr.try_get("created_at").ok().flatten()),
            "updatedAt": iso_opt(jr.try_get("updated_at").ok().flatten()),
        },
        "candidates": candidates,
        "pairs": pairs,
        "decisions": decisions,
        "versions": versions,
    })))
}

pub async fn get_replacement_pair_image(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path((job_id, pair_id, kind)): Path<(i64, i64, String)>,
) -> Result<Response, ApiError> {
    if !matches!(kind.as_str(), "overview" | "zoom") {
        return Err(ApiError::not_found("unknown image kind"));
    }
    let row = sqlx::query(
        "SELECT overview_path, zoom_path FROM replacement_pairs WHERE id = $1 AND job_id = $2",
    )
    .bind(pair_id)
    .bind(job_id)
    .fetch_optional(&state.pool)
    .await?
    .ok_or_else(|| ApiError::not_found("Pair not found"))?;
    let col = if kind == "overview" {
        "overview_path"
    } else {
        "zoom_path"
    };
    let path_str = row
        .try_get::<Option<String>, _>(col)
        .ok()
        .flatten()
        .ok_or_else(|| ApiError::not_found("Image not found"))?;
    let cache_root = std::fs::canonicalize(&state.settings.replacement_cache_dir)
        .map_err(|_| ApiError::not_found("Cache directory missing"))?;
    let resolved =
        std::fs::canonicalize(&path_str).map_err(|_| ApiError::not_found("Image file missing"))?;
    if !resolved.starts_with(&cache_root) {
        return Err(ApiError::new(
            403,
            "forbidden",
            "image path outside cache root",
        ));
    }
    let bytes = fs::read(&resolved)
        .await
        .map_err(|_| ApiError::not_found("Image file missing"))?;
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .body(Body::from(bytes))
        .unwrap();
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("image/png"));
    Ok(resp)
}

pub async fn approve_replacement_job(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(job_id): Path<i64>,
    body: axum::body::Bytes,
) -> Result<Json<Value>, ApiError> {
    let req: ReplacementApproveRequest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        ReplacementApproveRequest::default()
    } else {
        serde_json::from_slice(&body)
            .map_err(|e| ApiError::bad_request(format!("invalid JSON: {e}")))?
    };
    let job_kind: String = sqlx::query_scalar("SELECT kind FROM replacement_jobs WHERE id = $1")
        .bind(job_id)
        .fetch_optional(&state.pool)
        .await?
        .ok_or_else(|| ApiError::not_found("Replacement job not found"))?;
    let cid = if let Some(id) = req.candidate_id {
        let valid: Option<String> = sqlx::query_scalar(
            "SELECT download_status FROM replacement_candidates WHERE id = $1 AND job_id = $2",
        )
        .bind(id)
        .bind(job_id)
        .fetch_optional(&state.pool)
        .await?;
        let Some(dl_status) = valid else {
            return Err(ApiError::bad_request(
                "candidate does not belong to this job",
            ));
        };
        if job_kind != "wrong_metadata" && dl_status != "ok" {
            return Err(ApiError::bad_request("candidate download_status is not ok"));
        }
        id
    } else if job_kind == "wrong_metadata" {
        sqlx::query_scalar(
            "SELECT id FROM replacement_candidates WHERE job_id = $1 ORDER BY id DESC LIMIT 1",
        )
        .bind(job_id)
        .fetch_optional(&state.pool)
        .await?
        .unwrap_or(0)
    } else {
        sqlx::query_scalar(
            "SELECT id FROM replacement_candidates WHERE job_id = $1 AND download_status = 'ok' ORDER BY id DESC LIMIT 1",
        )
        .bind(job_id)
        .fetch_optional(&state.pool)
        .await?
        .ok_or_else(|| ApiError::bad_request("no downloaded candidate available to approve"))?
    };
    sqlx::query(
        r#"
        UPDATE replacement_jobs
        SET state = 'applying',
            applied_candidate_id = NULLIF($2, 0),
            shadow = FALSE,
            error = NULL,
            finished_at = NULL,
            updated_at = NOW()
        WHERE id = $1
        "#,
    )
    .bind(job_id)
    .bind(cid)
    .execute(&state.pool)
    .await?;
    Ok(Json(json!({
        "ok": true,
        "id": job_id,
        "state": "applying",
        "candidateId": (cid > 0).then_some(cid),
    })))
}

pub async fn reject_replacement_job(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(job_id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    let st: String = sqlx::query_scalar(
        r#"
        UPDATE replacement_jobs
        SET state = 'cancelled', finished_at = NOW(), updated_at = NOW()
        WHERE id = $1
        RETURNING state
        "#,
    )
    .bind(job_id)
    .fetch_optional(&state.pool)
    .await?
    .ok_or_else(|| ApiError::not_found("Replacement job not found"))?;
    Ok(Json(json!({ "ok": true, "id": job_id, "state": st })))
}

pub async fn retry_replacement_job(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(job_id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    let st: String = sqlx::query_scalar(
        r#"
        UPDATE replacement_jobs
        SET state = 'queued', batch_no = 0, error = NULL, finished_at = NULL, run_after = NOW(), updated_at = NOW()
        WHERE id = $1
        RETURNING state
        "#,
    )
    .bind(job_id)
    .fetch_optional(&state.pool)
    .await?
    .ok_or_else(|| ApiError::not_found("Replacement job not found"))?;
    Ok(Json(json!({ "ok": true, "id": job_id, "state": st })))
}

pub async fn rollback_replacement_version(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(version_id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    match kwhale_media::library::rollback_track_version(
        &state.pool,
        &state.settings,
        version_id,
        true,
    )
    .await
    {
        Ok(res) => Ok(Json(json!({
            "ok": true,
            "versionId": version_id,
            "rolledBackVersionId": res.rolled_back_version_id,
            "trackId": res.track_id.to_string(),
            "filePath": res.replaced.file_path,
        }))),
        Err(kwhale_media::library::LibraryError::Version(msg)) => {
            if msg.contains("not found") {
                Err(ApiError::not_found(msg))
            } else {
                Err(ApiError::new(409, "conflict", msg))
            }
        }
        Err(err) => Err(ApiError::internal(err.to_string())),
    }
}

pub async fn diag_soulseek_search(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    AppJson(body): AppJson<SoulseekDiagSearchRequest>,
) -> Json<Value> {
    use kwhale_replacement::connectors_v3::{SoulseekAdapter, SourceAdapter as _};

    let adapter = SoulseekAdapter::from_settings(&state.settings);
    if !adapter.configured() {
        return Json(json!({
            "query": body.query,
            "status": "unconfigured",
            "error": "SLSKD_URL is not configured",
            "count": 0,
            "items": [],
        }));
    }
    let outcome = adapter.search(&body.query, 50).await;
    Json(json!({
        "query": body.query,
        "status": outcome.status,
        "error": outcome.error,
        "count": outcome.items.len(),
        "rawCount": outcome.raw_count,
        "complete": outcome.complete,
        "elapsedSec": outcome.elapsed_s,
        "items": outcome.items,
    }))
}

pub async fn heal_soulseek(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    body: axum::body::Bytes,
) -> Json<Value> {
    use kwhale_replacement::connectors_v3::SoulseekAdapter;

    let req: SoulseekHealRequest = if body.iter().all(|b| b.is_ascii_whitespace()) {
        SoulseekHealRequest::default()
    } else {
        serde_json::from_slice(&body).unwrap_or_default()
    };
    let adapter = SoulseekAdapter::from_settings(&state.settings);
    if !adapter.configured() {
        return Json(json!({
            "ok": false,
            "status": "unconfigured",
            "error": "SLSKD_URL is not configured",
            "forceHard": req.force_hard,
        }));
    }
    let res = adapter.heal_now(req.force_hard).await;
    let ok = res.get("healed").and_then(Value::as_bool).unwrap_or(false);
    Json(json!({
        "ok": ok,
        "status": if ok { "healthy" } else { "degraded" },
        "forceHard": req.force_hard,
        "result": res,
    }))
}

pub async fn get_replacement_metrics(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Result<Json<Value>, ApiError> {
    let state_rows =
        sqlx::query("SELECT state, COUNT(*)::bigint AS n FROM replacement_jobs GROUP BY state")
            .fetch_all(&state.pool)
            .await?;
    let mut by_state = Map::new();
    for r in state_rows {
        if let Ok(s) = r.try_get::<String, _>("state") {
            by_state.insert(s, json!(r.try_get::<i64, _>("n").unwrap_or(0)));
        }
    }

    let src_rows = sqlx::query(
        r#"
        SELECT c.source, COUNT(*)::bigint AS n
        FROM replacement_jobs j
        JOIN replacement_candidates c ON c.id = j.applied_candidate_id
        WHERE j.state = 'applied'
        GROUP BY c.source
        "#,
    )
    .fetch_all(&state.pool)
    .await?;
    let mut applied_by_source = Map::new();
    for r in src_rows {
        if let Ok(s) = r.try_get::<String, _>("source") {
            applied_by_source.insert(s, json!(r.try_get::<i64, _>("n").unwrap_or(0)));
        }
    }

    let agg = sqlx::query(
        r#"
        SELECT COALESCE(SUM(cost_usd), 0)::float8 AS total_cost,
               COALESCE(AVG(cost_usd) FILTER (WHERE tokens_total > 0), 0)::float8 AS avg_cost,
               COALESCE(SUM(tokens_total), 0)::bigint AS total_tokens
        FROM replacement_jobs
        "#,
    )
    .fetch_one(&state.pool)
    .await?;

    let rollbacks: i64 = sqlx::query_scalar(
        "SELECT COUNT(*)::bigint FROM track_versions WHERE rolled_back_at IS NOT NULL",
    )
    .fetch_one(&state.pool)
    .await?;

    Ok(Json(json!({
        "mode": state.settings.replacement_mode,
        "mlEnabled": !state.settings.tcpp_model_path.trim().is_empty(),
        "nightEnabled": state.settings.replacement_night_enabled,
        "byState": by_state,
        "appliedBySource": applied_by_source,
        "totalCostUsd": agg.try_get::<f64, _>("total_cost").unwrap_or(0.0),
        "avgCostUsd": agg.try_get::<f64, _>("avg_cost").unwrap_or(0.0),
        "totalTokens": agg.try_get::<i64, _>("total_tokens").unwrap_or(0),
        "rollbacks": rollbacks,
        "services": {
            "slskd": service_status(&state.pool, "slskd").await,
            "replacement_worker": service_status(&state.pool, "replacement_worker").await,
        },
    })))
}
