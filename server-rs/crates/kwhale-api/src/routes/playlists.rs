//! Playlists CRUD, tracks, ordering, cover upload/delete, follow, and bulk-like routes.

use axum::Json;
use axum::extract::{Multipart, Path, State};
use axum::http::{HeaderMap, StatusCode};
use serde::Deserialize;
use sqlx::{PgPool, Row as _};

use crate::dto::{
    LikeAllResult, Playlist, PlaylistCreate, PlaylistReorder, PlaylistTracksAdd, PlaylistUpdate,
    PlaylistsPage, TracksPage,
};
use crate::error::{ApiError, AppJson, AppQuery};
use crate::extractors::{
    AuthUser, header_idempotency_key, idempotent_get, idempotent_put, make_cursor, page_params,
    parse_id,
};
use crate::serializers::{build_playlist_dto, build_track_dtos, like_all_tracks};
use crate::state::AppState;

const MAX_COVER_BYTES: usize = 10 * 1024 * 1024;

#[derive(Debug, Deserialize)]
pub struct ListPlaylistsQuery {
    #[serde(default = "default_owner")]
    pub owner: String,
    pub cursor: Option<String>,
    pub limit: Option<i64>,
}

fn default_owner() -> String {
    "me".to_owned()
}

#[derive(Debug, Deserialize)]
pub struct PageQuery {
    pub cursor: Option<String>,
    pub limit: Option<i64>,
}

async fn playlist_exists(pool: &PgPool, pid: i64) -> Result<bool, sqlx::Error> {
    Ok(sqlx::query("SELECT id FROM playlists WHERE id = $1")
        .bind(pid)
        .fetch_optional(pool)
        .await?
        .is_some())
}

async fn playlist_owns(pool: &PgPool, pid: i64, user_id: i32) -> Result<bool, sqlx::Error> {
    Ok(
        sqlx::query("SELECT id FROM playlists WHERE id = $1 AND user_id = $2")
            .bind(pid)
            .bind(user_id)
            .fetch_optional(pool)
            .await?
            .is_some(),
    )
}

async fn get_playlist_row(
    pool: &PgPool,
    pid: i64,
    user_id: i32,
) -> Result<Option<sqlx::postgres::PgRow>, sqlx::Error> {
    sqlx::query(
        r#"
        SELECT p.*,
               (SELECT COUNT(*) FROM playlist_tracks pt WHERE pt.playlist_id = p.id) AS track_count,
               EXISTS (SELECT 1 FROM playlist_follows pf2 WHERE pf2.playlist_id = p.id AND pf2.user_id = $2) AS is_following
        FROM playlists p
        WHERE p.id = $1 AND (p.user_id = $2 OR p.visibility IN ('unlisted', 'public'))
        "#,
    )
    .bind(pid)
    .bind(user_id)
    .fetch_optional(pool)
    .await
}

async fn renumber_playlist(pool: &PgPool, pid: i64) -> Result<(), sqlx::Error> {
    let rows = sqlx::query(
        "SELECT track_id FROM playlist_tracks WHERE playlist_id = $1 ORDER BY position",
    )
    .bind(pid)
    .fetch_all(pool)
    .await?;
    for (idx, r) in rows.into_iter().enumerate() {
        let tid: i64 = r.try_get("track_id")?;
        sqlx::query(
            "UPDATE playlist_tracks SET position = $3 WHERE playlist_id = $1 AND track_id = $2",
        )
        .bind(pid)
        .bind(tid)
        .bind((idx + 1) as i32)
        .execute(pool)
        .await?;
    }
    Ok(())
}

async fn playlist_with_tracks(
    state: &AppState,
    row: &sqlx::postgres::PgRow,
    user_id: i32,
    limit: i64,
) -> Result<Playlist, ApiError> {
    let pid: i64 = row.try_get("id")?;
    let t_rows = sqlx::query(
        "SELECT track_id FROM playlist_tracks WHERE playlist_id = $1 ORDER BY position LIMIT $2",
    )
    .bind(pid)
    .bind(limit)
    .fetch_all(&state.pool)
    .await?;
    let tids: Vec<i64> = t_rows
        .into_iter()
        .filter_map(|r| r.try_get("track_id").ok())
        .collect();
    let tracks = build_track_dtos(state, &tids, Some(user_id)).await?;
    build_playlist_dto(state, row, user_id, tracks).await
}

fn validate_visibility(vis: &str) -> Result<(), ApiError> {
    if matches!(vis, "private" | "unlisted" | "public") {
        Ok(())
    } else {
        Err(ApiError::bad_request(
            "visibility must be private, unlisted, or public",
        ))
    }
}

pub async fn list_playlists(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppQuery(q): AppQuery<ListPlaylistsQuery>,
) -> Result<Json<PlaylistsPage>, ApiError> {
    let (lim, offset) = page_params(q.cursor.as_deref(), q.limit)?;
    let (total, rows) = if q.owner == "all" {
        let total: i64 = sqlx::query_scalar(
            r#"
            SELECT COUNT(*) FROM playlists p
            WHERE p.user_id = $1 OR p.visibility = 'public'
               OR EXISTS (SELECT 1 FROM playlist_follows f WHERE f.playlist_id = p.id AND f.user_id = $1)
            "#,
        )
        .bind(user.id)
        .fetch_one(&state.pool)
        .await?;
        let rows = sqlx::query(
            r#"
            SELECT p.*,
                   (SELECT COUNT(*) FROM playlist_tracks pt WHERE pt.playlist_id = p.id) AS track_count,
                   EXISTS (SELECT 1 FROM playlist_follows pf2 WHERE pf2.playlist_id = p.id AND pf2.user_id = $1) AS is_following
            FROM playlists p
            WHERE p.user_id = $1 OR p.visibility = 'public'
               OR EXISTS (SELECT 1 FROM playlist_follows f WHERE f.playlist_id = p.id AND f.user_id = $1)
            ORDER BY p.updated_at DESC
            LIMIT $2 OFFSET $3
            "#,
        )
        .bind(user.id)
        .bind(lim)
        .bind(offset)
        .fetch_all(&state.pool)
        .await?;
        (total, rows)
    } else {
        let total: i64 = sqlx::query_scalar(
            r#"
            SELECT COUNT(*) FROM playlists p
            WHERE p.user_id = $1
              AND NOT (
                  p.source = 'recommendation' AND p.is_system = TRUE
                  AND NOT EXISTS (SELECT 1 FROM playlist_tracks pt WHERE pt.playlist_id = p.id)
              )
            "#,
        )
        .bind(user.id)
        .fetch_one(&state.pool)
        .await?;
        let rows = sqlx::query(
            r#"
            SELECT p.*,
                   (SELECT COUNT(*) FROM playlist_tracks pt WHERE pt.playlist_id = p.id) AS track_count,
                   EXISTS (SELECT 1 FROM playlist_follows pf2 WHERE pf2.playlist_id = p.id AND pf2.user_id = $1) AS is_following
            FROM playlists p
            WHERE p.user_id = $1
              AND NOT (
                  p.source = 'recommendation' AND p.is_system = TRUE
                  AND NOT EXISTS (SELECT 1 FROM playlist_tracks pt WHERE pt.playlist_id = p.id)
              )
            ORDER BY p.updated_at DESC
            LIMIT $2 OFFSET $3
            "#,
        )
        .bind(user.id)
        .bind(lim)
        .bind(offset)
        .fetch_all(&state.pool)
        .await?;
        (total, rows)
    };

    let mut items = Vec::with_capacity(rows.len());
    for r in &rows {
        items.push(build_playlist_dto(&state, r, user.id, Vec::new()).await?);
    }
    Ok(Json(PlaylistsPage {
        items,
        next_cursor: make_cursor(offset, total, lim),
        total: None,
    }))
}

pub async fn create_playlist(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    headers: HeaderMap,
    AppJson(body): AppJson<PlaylistCreate>,
) -> Result<(StatusCode, Json<Playlist>), ApiError> {
    let idem_key = header_idempotency_key(&headers);
    if let Some(cached) = idempotent_get(&state.pool, user.id, idem_key, "playlist-create").await?
        && let Ok(parsed) = serde_json::from_value::<Playlist>(cached)
    {
        return Ok((StatusCode::CREATED, Json(parsed)));
    }
    validate_visibility(&body.visibility)?;
    let title = body.title.trim();
    if title.is_empty() {
        return Err(ApiError::bad_request("title must not be empty"));
    }

    let pid: i64 = sqlx::query_scalar(
        "INSERT INTO playlists (user_id, name, description, visibility, is_system, source) VALUES ($1, $2, $3, $4, FALSE, 'user') RETURNING id",
    )
    .bind(user.id)
    .bind(title)
    .bind(&body.description)
    .bind(&body.visibility)
    .fetch_one(&state.pool)
    .await?;

    let row = get_playlist_row(&state.pool, pid, user.id)
        .await?
        .ok_or_else(|| ApiError::internal("Playlist creation failed"))?;
    let dto = build_playlist_dto(&state, &row, user.id, Vec::new()).await?;
    if let Ok(val) = serde_json::to_value(&dto) {
        let _ = idempotent_put(&state.pool, user.id, idem_key, "playlist-create", &val).await;
    }
    Ok((StatusCode::CREATED, Json(dto)))
}

pub async fn get_playlist(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(playlist_id): Path<String>,
) -> Result<Json<Playlist>, ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    let row = get_playlist_row(&state.pool, pid, user.id)
        .await?
        .ok_or_else(|| ApiError::not_found("Playlist not found"))?;
    Ok(Json(
        playlist_with_tracks(&state, &row, user.id, 200).await?,
    ))
}

pub async fn update_playlist(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(playlist_id): Path<String>,
    AppJson(body): AppJson<PlaylistUpdate>,
) -> Result<Json<Playlist>, ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    if let Some(ref v) = body.visibility {
        validate_visibility(v)?;
    }
    if !playlist_exists(&state.pool, pid).await? {
        return Err(ApiError::not_found("Playlist not found"));
    }
    if !playlist_owns(&state.pool, pid, user.id).await? {
        return Err(ApiError::forbidden("Playlist not owned"));
    }
    sqlx::query(
        r#"
        UPDATE playlists SET
            name = COALESCE($2, name),
            description = COALESCE($3, description),
            visibility = COALESCE($4, visibility),
            updated_at = NOW()
        WHERE id = $1
        "#,
    )
    .bind(pid)
    .bind(&body.title)
    .bind(&body.description)
    .bind(&body.visibility)
    .execute(&state.pool)
    .await?;
    let row = get_playlist_row(&state.pool, pid, user.id)
        .await?
        .ok_or_else(|| ApiError::not_found("Playlist not found"))?;
    Ok(Json(
        playlist_with_tracks(&state, &row, user.id, 200).await?,
    ))
}

pub async fn delete_playlist(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(playlist_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    if !playlist_exists(&state.pool, pid).await? {
        return Err(ApiError::not_found("Playlist not found"));
    }
    let deleted = sqlx::query("DELETE FROM playlists WHERE id = $1 AND user_id = $2 RETURNING id")
        .bind(pid)
        .bind(user.id)
        .fetch_optional(&state.pool)
        .await?;
    if deleted.is_none() {
        return Err(ApiError::forbidden("Playlist not owned"));
    }
    Ok(StatusCode::NO_CONTENT)
}

pub async fn get_playlist_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(playlist_id): Path<String>,
    AppQuery(q): AppQuery<PageQuery>,
) -> Result<Json<TracksPage>, ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    let (lim, offset) = page_params(q.cursor.as_deref(), q.limit)?;
    if get_playlist_row(&state.pool, pid, user.id).await?.is_none() {
        return Err(ApiError::not_found("Playlist not found"));
    }
    let total: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM playlist_tracks WHERE playlist_id = $1")
            .bind(pid)
            .fetch_one(&state.pool)
            .await?;
    let rows = sqlx::query(
        "SELECT track_id FROM playlist_tracks WHERE playlist_id = $1 ORDER BY position LIMIT $2 OFFSET $3",
    )
    .bind(pid)
    .bind(lim)
    .bind(offset)
    .fetch_all(&state.pool)
    .await?;
    let ids: Vec<i64> = rows
        .into_iter()
        .filter_map(|r| r.try_get("track_id").ok())
        .collect();
    let items = build_track_dtos(&state, &ids, Some(user.id)).await?;
    Ok(Json(TracksPage {
        items,
        next_cursor: make_cursor(offset, total, lim),
        total: None,
    }))
}

pub async fn add_playlist_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    headers: HeaderMap,
    Path(playlist_id): Path<String>,
    AppJson(body): AppJson<PlaylistTracksAdd>,
) -> Result<Json<Playlist>, ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    let idem_key = header_idempotency_key(&headers);
    let endpoint = format!("playlist-add:{pid}");
    if let Some(cached) = idempotent_get(&state.pool, user.id, idem_key, &endpoint).await?
        && let Ok(parsed) = serde_json::from_value::<Playlist>(cached)
    {
        return Ok(Json(parsed));
    }
    if body.track_ids.is_empty() || body.track_ids.len() > 1000 {
        return Err(ApiError::bad_request("trackIds must contain 1..1000 items"));
    }
    let mut track_ids = Vec::with_capacity(body.track_ids.len());
    for raw in &body.track_ids {
        track_ids.push(parse_id(raw, "trackId")?);
    }
    if !playlist_exists(&state.pool, pid).await? {
        return Err(ApiError::not_found("Playlist not found"));
    }
    if !playlist_owns(&state.pool, pid, user.id).await? {
        return Err(ApiError::forbidden("Playlist not owned"));
    }

    let valid_rows = sqlx::query("SELECT id FROM tracks WHERE id = ANY($1::bigint[])")
        .bind(&track_ids)
        .fetch_all(&state.pool)
        .await?;
    let valid_set: std::collections::HashSet<i64> = valid_rows
        .into_iter()
        .filter_map(|r| r.try_get("id").ok())
        .collect();
    let valid: Vec<i64> = track_ids
        .into_iter()
        .filter(|id| valid_set.contains(id))
        .collect();

    if !valid.is_empty() {
        let max_pos: i32 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(position), 0)::int4 FROM playlist_tracks WHERE playlist_id = $1",
        )
        .bind(pid)
        .fetch_one(&state.pool)
        .await?;
        let start = match body.position {
            Some(p) if p >= 0 && p <= max_pos => {
                let st = p + 1;
                sqlx::query(
                    "UPDATE playlist_tracks SET position = position + $2 WHERE playlist_id = $1 AND position >= $3",
                )
                .bind(pid)
                .bind(valid.len() as i32)
                .bind(st)
                .execute(&state.pool)
                .await?;
                st
            }
            _ => max_pos + 1,
        };
        for (idx, tid) in valid.into_iter().enumerate() {
            sqlx::query(
                "INSERT INTO playlist_tracks (playlist_id, track_id, position) VALUES ($1, $2, $3) ON CONFLICT (playlist_id, track_id) DO NOTHING",
            )
            .bind(pid)
            .bind(tid)
            .bind(start + idx as i32)
            .execute(&state.pool)
            .await?;
        }
        renumber_playlist(&state.pool, pid).await?;
        sqlx::query("UPDATE playlists SET updated_at = NOW() WHERE id = $1")
            .bind(pid)
            .execute(&state.pool)
            .await?;
    }

    let row = get_playlist_row(&state.pool, pid, user.id)
        .await?
        .ok_or_else(|| ApiError::not_found("Playlist not found"))?;
    let dto = playlist_with_tracks(&state, &row, user.id, 200).await?;
    if let Ok(val) = serde_json::to_value(&dto) {
        let _ = idempotent_put(&state.pool, user.id, idem_key, &endpoint, &val).await;
    }
    Ok(Json(dto))
}

pub async fn remove_playlist_track(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path((playlist_id, track_id)): Path<(String, String)>,
) -> Result<StatusCode, ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    let tid = parse_id(&track_id, "trackId")?;
    if !playlist_exists(&state.pool, pid).await? {
        return Err(ApiError::not_found("Playlist not found"));
    }
    if !playlist_owns(&state.pool, pid, user.id).await? {
        return Err(ApiError::forbidden("Playlist not owned"));
    }
    let deleted = sqlx::query(
        "DELETE FROM playlist_tracks WHERE playlist_id = $1 AND track_id = $2 RETURNING track_id",
    )
    .bind(pid)
    .bind(tid)
    .fetch_optional(&state.pool)
    .await?;
    if deleted.is_none() {
        return Err(ApiError::not_found("Track not found in playlist"));
    }
    renumber_playlist(&state.pool, pid).await?;
    sqlx::query("UPDATE playlists SET updated_at = NOW() WHERE id = $1")
        .bind(pid)
        .execute(&state.pool)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn reorder_playlist_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(playlist_id): Path<String>,
    AppJson(body): AppJson<PlaylistReorder>,
) -> Result<Json<Playlist>, ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    if body.track_ids.is_empty() || body.track_ids.len() > 5000 {
        return Err(ApiError::bad_request("trackIds must contain 1..5000 items"));
    }
    if !playlist_exists(&state.pool, pid).await? {
        return Err(ApiError::not_found("Playlist not found"));
    }
    if !playlist_owns(&state.pool, pid, user.id).await? {
        return Err(ApiError::forbidden("Playlist not owned"));
    }
    let mut wanted = Vec::with_capacity(body.track_ids.len());
    for raw in &body.track_ids {
        wanted.push(parse_id(raw, "trackId")?);
    }

    let current: Vec<i64> = sqlx::query(
        "SELECT track_id FROM playlist_tracks WHERE playlist_id = $1 ORDER BY position",
    )
    .bind(pid)
    .fetch_all(&state.pool)
    .await?
    .into_iter()
    .filter_map(|r| r.try_get("track_id").ok())
    .collect();
    let current_set: std::collections::HashSet<i64> = current.iter().copied().collect();
    let wanted_set: std::collections::HashSet<i64> = wanted.iter().copied().collect();

    let mut ordered: Vec<i64> = wanted
        .into_iter()
        .filter(|id| current_set.contains(id))
        .collect();
    ordered.extend(current.into_iter().filter(|id| !wanted_set.contains(id)));

    for (idx, tid) in ordered.into_iter().enumerate() {
        sqlx::query(
            "UPDATE playlist_tracks SET position = $3 WHERE playlist_id = $1 AND track_id = $2",
        )
        .bind(pid)
        .bind(tid)
        .bind((idx + 1) as i32)
        .execute(&state.pool)
        .await?;
    }
    sqlx::query("UPDATE playlists SET updated_at = NOW() WHERE id = $1")
        .bind(pid)
        .execute(&state.pool)
        .await?;

    let row = get_playlist_row(&state.pool, pid, user.id)
        .await?
        .ok_or_else(|| ApiError::not_found("Playlist not found"))?;
    Ok(Json(
        playlist_with_tracks(&state, &row, user.id, 200).await?,
    ))
}

pub async fn follow_playlist(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(playlist_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    let Some(row) = get_playlist_row(&state.pool, pid, user.id).await? else {
        return Err(ApiError::not_found("Playlist not found"));
    };
    let owner_id: i32 = row.try_get("user_id")?;
    if owner_id == user.id {
        return Err(ApiError::bad_request("Cannot follow your own playlist"));
    }
    sqlx::query("INSERT INTO playlist_follows (user_id, playlist_id) VALUES ($1, $2) ON CONFLICT DO NOTHING")
        .bind(user.id)
        .bind(pid)
        .execute(&state.pool)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn unfollow_playlist(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(playlist_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    sqlx::query("DELETE FROM playlist_follows WHERE user_id = $1 AND playlist_id = $2")
        .bind(user.id)
        .bind(pid)
        .execute(&state.pool)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn upload_playlist_cover(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(playlist_id): Path<String>,
    mut multipart: Multipart,
) -> Result<Json<Playlist>, ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    let Some(row) = get_playlist_row(&state.pool, pid, user.id).await? else {
        return Err(ApiError::not_found("Playlist not found"));
    };
    let owner_id: i32 = row.try_get("user_id")?;
    if owner_id != user.id {
        return Err(ApiError::forbidden("Playlist not owned"));
    }

    let mut mime = String::new();
    let mut data: Option<Vec<u8>> = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request(format!("invalid multipart: {e}")))?
    {
        if field.name() == Some("file") {
            mime = field
                .content_type()
                .unwrap_or("")
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_owned();
            if !mime.starts_with("image/") {
                return Err(ApiError::new(
                    415,
                    "unsupported_media_type",
                    "Cover must be an image",
                ));
            }
            let bytes = field
                .bytes()
                .await
                .map_err(|e| ApiError::bad_request(format!("failed reading cover: {e}")))?;
            if bytes.is_empty() {
                return Err(ApiError::bad_request("Empty image"));
            }
            if bytes.len() > MAX_COVER_BYTES {
                return Err(ApiError::new(
                    413,
                    "payload_too_large",
                    "Cover is larger than 10 MB",
                ));
            }
            data = Some(bytes.to_vec());
            break;
        }
    }

    let Some(bytes) = data else {
        return Err(ApiError::bad_request("file field is required"));
    };
    let image_id = state
        .images
        .store_uploaded_image(&bytes, &mime, None)
        .await?;
    sqlx::query("UPDATE playlists SET cover_image_id = $2, updated_at = NOW() WHERE id = $1")
        .bind(pid)
        .bind(&image_id)
        .execute(&state.pool)
        .await?;

    let updated = get_playlist_row(&state.pool, pid, user.id)
        .await?
        .ok_or_else(|| ApiError::not_found("Playlist not found"))?;
    Ok(Json(
        playlist_with_tracks(&state, &updated, user.id, 200).await?,
    ))
}

pub async fn delete_playlist_cover(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(playlist_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    let Some(row) = get_playlist_row(&state.pool, pid, user.id).await? else {
        return Err(ApiError::not_found("Playlist not found"));
    };
    let owner_id: i32 = row.try_get("user_id")?;
    if owner_id != user.id {
        return Err(ApiError::forbidden("Playlist not owned"));
    }
    sqlx::query("UPDATE playlists SET cover_image_id = NULL, updated_at = NOW() WHERE id = $1")
        .bind(pid)
        .execute(&state.pool)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn like_playlist_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    headers: HeaderMap,
    Path(playlist_id): Path<String>,
) -> Result<(StatusCode, Json<LikeAllResult>), ApiError> {
    let pid = parse_id(&playlist_id, "playlistId")?;
    let idem_key = header_idempotency_key(&headers);
    let endpoint = format!("playlist-like:{pid}");
    if let Some(cached) = idempotent_get(&state.pool, user.id, idem_key, &endpoint).await?
        && let Ok(parsed) = serde_json::from_value::<LikeAllResult>(cached)
    {
        return Ok((StatusCode::ACCEPTED, Json(parsed)));
    }
    if get_playlist_row(&state.pool, pid, user.id).await?.is_none() {
        return Err(ApiError::not_found("Playlist not found"));
    }
    let rows = sqlx::query(
        "SELECT track_id FROM playlist_tracks WHERE playlist_id = $1 ORDER BY position LIMIT 10000",
    )
    .bind(pid)
    .fetch_all(&state.pool)
    .await?;
    let ids: Vec<i64> = rows
        .into_iter()
        .filter_map(|r| r.try_get("track_id").ok())
        .collect();
    let result = like_all_tracks(&state.pool, &ids, user.id).await;
    if let Ok(val) = serde_json::to_value(&result) {
        let _ = idempotent_put(&state.pool, user.id, idem_key, &endpoint, &val).await;
    }
    Ok((StatusCode::ACCEPTED, Json(result)))
}
