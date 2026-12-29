//! Minimal Stage 1 admin API routes needed by the Stage 1 black-box contract suites.

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use chrono::{DateTime, Utc};
use kwhale_core::auth::{generate_invite_token, hash_token};
use kwhale_media::library::{list_releases, store_release};
use serde::Deserialize;
use serde_json::{Value, json};
use sqlx::Row as _;

use crate::error::{ApiError, AppJson, AppQuery};
use crate::extractors::AdminUser;
use crate::state::AppState;

#[derive(Debug, Deserialize)]
pub struct InviteRequest {
    #[serde(default = "default_days")]
    pub days: i32,
}

fn default_days() -> i32 {
    7
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppReleaseUploadQuery {
    pub version_code: i32,
    pub version_name: String,
    pub notes: Option<String>,
}

pub async fn me(AdminUser(admin): AdminUser) -> Json<Value> {
    Json(json!({
        "id": admin.id.to_string(),
        "displayName": admin.display_name.unwrap_or(admin.username),
        "email": admin.email,
        "role": admin.role,
    }))
}

pub async fn list_invites(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Result<Json<Value>, ApiError> {
    let rows = sqlx::query(
        r#"
        SELECT i.id, i.created_at, i.expires_at, i.used_at, i.revoked_at,
               cu.display_name AS created_by_name, uu.display_name AS used_by_name
        FROM invites i
        LEFT JOIN users cu ON cu.id = i.created_by
        LEFT JOIN users uu ON uu.id = i.used_by
        ORDER BY i.id DESC
        "#,
    )
    .fetch_all(&state.pool)
    .await?;

    let now = Utc::now();
    let items: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            let id: i64 = r.try_get("id").unwrap_or_default();
            let created_at: Option<DateTime<Utc>> = r.try_get("created_at").ok().flatten();
            let expires_at: Option<DateTime<Utc>> = r.try_get("expires_at").ok().flatten();
            let used_at: Option<DateTime<Utc>> = r.try_get("used_at").ok().flatten();
            let revoked_at: Option<DateTime<Utc>> = r.try_get("revoked_at").ok().flatten();
            let status = if revoked_at.is_some() {
                "revoked"
            } else if used_at.is_some() {
                "used"
            } else if expires_at.is_some_and(|e| e < now) {
                "expired"
            } else {
                "active"
            };
            json!({
                "id": id.to_string(),
                "createdAt": created_at.map(|d| d.to_rfc3339()),
                "expiresAt": expires_at.map(|d| d.to_rfc3339()),
                "usedAt": used_at.map(|d| d.to_rfc3339()),
                "revokedAt": revoked_at.map(|d| d.to_rfc3339()),
                "createdBy": r.try_get::<Option<String>, _>("created_by_name").ok().flatten(),
                "usedBy": r.try_get::<Option<String>, _>("used_by_name").ok().flatten(),
                "status": status,
            })
        })
        .collect();
    Ok(Json(json!({ "items": items })))
}

pub async fn create_invite(
    State(state): State<AppState>,
    AdminUser(admin): AdminUser,
    AppJson(body): AppJson<InviteRequest>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let raw = generate_invite_token();
    let hash = hash_token(&raw);
    let days = body.days.clamp(1, 365);
    let row = sqlx::query(
        r#"
        INSERT INTO invites (token_hash, created_by, expires_at)
        VALUES ($1, $2, NOW() + make_interval(days => $3))
        RETURNING id, created_at, expires_at
        "#,
    )
    .bind(&hash)
    .bind(admin.id)
    .bind(days)
    .fetch_one(&state.pool)
    .await?;
    let id: i64 = row.try_get("id")?;
    let created_at: DateTime<Utc> = row.try_get("created_at")?;
    let expires_at: DateTime<Utc> = row.try_get("expires_at")?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "id": id.to_string(),
            "token": raw,
            "createdAt": created_at.to_rfc3339(),
            "expiresAt": expires_at.to_rfc3339(),
        })),
    ))
}

pub async fn revoke_invite(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(invite_id): Path<i64>,
) -> Result<StatusCode, ApiError> {
    let row = sqlx::query(
        "UPDATE invites SET revoked_at = NOW() WHERE id = $1 AND used_at IS NULL RETURNING id",
    )
    .bind(invite_id)
    .fetch_optional(&state.pool)
    .await?;
    if row.is_none() {
        return Err(ApiError::not_found("Invite not found or already used"));
    }
    Ok(StatusCode::NO_CONTENT)
}

pub async fn list_users(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Result<Json<Value>, ApiError> {
    let rows = sqlx::query(
        r#"
        SELECT u.id, u.username, u.email, u.display_name, u.role, u.created_at,
               (
                   SELECT COUNT(*) FROM refresh_tokens rt
                   WHERE rt.user_id = u.id AND rt.revoked_at IS NULL AND rt.expires_at > NOW()
               ) AS active_sessions
        FROM users u ORDER BY u.id
        "#,
    )
    .fetch_all(&state.pool)
    .await?;
    let items: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            let id: i32 = r.try_get("id").unwrap_or_default();
            let uname: String = r.try_get("username").unwrap_or_default();
            let dname: Option<String> = r.try_get("display_name").ok().flatten();
            let created_at: Option<DateTime<Utc>> = r.try_get("created_at").ok().flatten();
            json!({
                "id": id.to_string(),
                "email": r.try_get::<Option<String>, _>("email").ok().flatten(),
                "displayName": dname.unwrap_or(uname),
                "role": r.try_get::<String, _>("role").unwrap_or_else(|_| "user".to_owned()),
                "activeSessions": r.try_get::<i64, _>("active_sessions").unwrap_or(0),
                "createdAt": created_at.map(|d| d.to_rfc3339()),
            })
        })
        .collect();
    Ok(Json(json!({ "items": items })))
}

pub async fn list_app_releases(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Result<Json<Value>, ApiError> {
    let items: Vec<Value> = list_releases(&state.pool)
        .await?
        .into_iter()
        .map(|r| {
            json!({
                "id": r.id,
                "versionCode": r.version_code,
                "versionName": r.version_name,
                "notes": r.notes,
                "sha256": r.sha256,
                "sizeBytes": r.size_bytes,
                "createdAt": r.created_at,
            })
        })
        .collect();
    Ok(Json(json!({ "items": items })))
}

pub async fn upload_app_release(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    AppQuery(q): AppQuery<AppReleaseUploadQuery>,
    body: Bytes,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    if body.is_empty() {
        return Err(ApiError::bad_request("empty APK body"));
    }
    let rel = store_release(
        &state.pool,
        &state.settings,
        &body,
        q.version_code,
        &q.version_name,
        q.notes.as_deref(),
    )
    .await
    .map_err(|e| {
        tracing::error!(error = %e, "app release store failed");
        ApiError::internal("failed to store release")
    })?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "id": rel.id,
            "versionCode": rel.version_code,
            "versionName": rel.version_name,
            "notes": rel.notes,
            "sha256": rel.sha256,
            "sizeBytes": rel.size_bytes,
            "createdAt": rel.created_at,
        })),
    ))
}
