//! Own-track uploads and metadata enrichment proposal routes.

use std::fs;
use std::path::Path as FsPath;

use axum::Json;
use axum::extract::{Multipart, Path, State};
use axum::http::StatusCode;
use chrono::{DateTime, Utc};
use kwhale_media::fingerprint::UploadHint;
use kwhale_media::library::{is_audio_ext, process_manual_file, staging_dir};
use serde_json::{Value, json};
use sqlx::Row as _;
use uuid::Uuid;

use crate::dto::Track;
use crate::error::ApiError;
use crate::extractors::AuthUser;
use crate::serializers::track_dto;
use crate::state::AppState;

const MAX_UPLOAD_BYTES: usize = 100 * 1024 * 1024;
const MAX_TEXT_FIELD_BYTES: usize = 16 * 1024;

async fn read_bounded_text(
    field: &mut axum::extract::multipart::Field<'_>,
) -> Result<String, ApiError> {
    let mut buf = Vec::new();
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|e| ApiError::bad_request(format!("invalid multipart text field: {e}")))?
    {
        if buf.len() + chunk.len() > MAX_TEXT_FIELD_BYTES {
            return Err(ApiError::new(
                413,
                "field_too_large",
                "metadata field exceeds 16 KiB limit",
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(String::from_utf8_lossy(&buf).trim().to_owned())
}

pub async fn upload_track(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<Track>), ApiError> {
    let mut hint = UploadHint::default();
    let mut temp_file: Option<(std::path::PathBuf, std::path::PathBuf)> = None;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request(format!("invalid multipart body: {e}")))?
    {
        match field.name() {
            Some("title") => {
                let t = read_bounded_text(&mut field).await?;
                if !t.is_empty() {
                    hint.title = Some(t);
                }
            }
            Some("artist") => {
                let t = read_bounded_text(&mut field).await?;
                if !t.is_empty() {
                    hint.artist = Some(t);
                }
            }
            Some("album") => {
                let t = read_bounded_text(&mut field).await?;
                if !t.is_empty() {
                    hint.album = Some(t);
                }
            }
            Some("file") => {
                if let Some((prev_dir, _)) = temp_file.take() {
                    let _ = tokio::fs::remove_dir_all(&prev_dir).await;
                }
                let filename = field.file_name().unwrap_or("").trim().to_owned();
                if filename.is_empty() {
                    return Err(ApiError::bad_request("filename is required"));
                }
                let ext = FsPath::new(&filename)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| format!(".{}", s.to_ascii_lowercase()))
                    .unwrap_or_default();
                if !is_audio_ext(&ext) {
                    let shown = if ext.is_empty() { "none" } else { &ext };
                    return Err(ApiError::bad_request(format!(
                        "unsupported audio type: {shown}"
                    )));
                }

                let upload_id = &Uuid::new_v4().simple().to_string()[..12];
                let dest_dir = staging_dir(&state.settings).join("manual").join(upload_id);
                tokio::fs::create_dir_all(&dest_dir)
                    .await
                    .map_err(|e| ApiError::internal(format!("staging mkdir failed: {e}")))?;
                let dest = dest_dir.join(format!("upload{ext}"));
                let mut f = tokio::fs::File::create(&dest)
                    .await
                    .map_err(|e| ApiError::internal(format!("staging file create failed: {e}")))?;

                use tokio::io::AsyncWriteExt as _;
                let mut total = 0usize;
                loop {
                    let chunk = match field.chunk().await {
                        Ok(Some(c)) => c,
                        Ok(None) => break,
                        Err(e) => {
                            let _ = tokio::fs::remove_dir_all(&dest_dir).await;
                            return Err(ApiError::bad_request(format!(
                                "failed reading upload stream: {e}"
                            )));
                        }
                    };
                    total += chunk.len();
                    if total > MAX_UPLOAD_BYTES {
                        let _ = tokio::fs::remove_dir_all(&dest_dir).await;
                        return Err(ApiError::new(
                            413,
                            "upload_too_large",
                            "file is larger than 100 MB",
                        ));
                    }
                    if let Err(e) = f.write_all(&chunk).await {
                        let _ = tokio::fs::remove_dir_all(&dest_dir).await;
                        return Err(ApiError::internal(format!("failed writing upload: {e}")));
                    }
                }
                if let Err(e) = f.flush().await {
                    let _ = tokio::fs::remove_dir_all(&dest_dir).await;
                    return Err(ApiError::internal(format!("failed flushing upload: {e}")));
                }
                temp_file = Some((dest_dir, dest));
            }
            _ => {}
        }
    }

    let Some((dest_dir, dest)) = temp_file else {
        return Err(ApiError::bad_request("file is required"));
    };
    let hint_opt = if hint.title.is_some() || hint.artist.is_some() || hint.album.is_some() {
        Some(&hint)
    } else {
        None
    };

    let result = process_manual_file(
        &state.pool,
        &state.settings,
        &state.http,
        &dest,
        hint_opt,
        Some(user.id),
    )
    .await;
    let _ = fs::remove_dir(&dest_dir);

    let track_id = match result {
        Ok(Some(tid)) => tid,
        Ok(None) => {
            return Err(ApiError::new(
                422,
                "validation_failed",
                "could not resolve metadata (no tags/fingerprint match); quarantined",
            ));
        }
        Err(e) => {
            tracing::error!(user_id = user.id, error = %e, "upload processing failed");
            return Err(ApiError::internal("processing failed"));
        }
    };

    let dto = track_dto(&state, track_id, Some(user.id))
        .await?
        .ok_or_else(|| ApiError::internal("uploaded track vanished"))?;
    Ok((StatusCode::CREATED, Json(dto)))
}

pub async fn list_enrichments(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
) -> Result<Json<Value>, ApiError> {
    let rows = sqlx::query(
        r#"
        SELECT p.id, p.track_id, p.proposed, p.source, p.created_at,
               t.title, t.artists
        FROM track_enrichment_proposals p
        JOIN tracks t ON t.id = p.track_id
        WHERE p.user_id = $1 AND p.status = 'pending'
        ORDER BY p.created_at DESC
        "#,
    )
    .bind(user.id)
    .fetch_all(&state.pool)
    .await?;

    let items: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            let id: i64 = r.try_get("id").unwrap_or_default();
            let tid: i64 = r.try_get("track_id").unwrap_or_default();
            let proposed: Option<sqlx::types::Json<Value>> = r.try_get("proposed").ok().flatten();
            let created_at: Option<DateTime<Utc>> = r.try_get("created_at").ok().flatten();
            json!({
                "id": id,
                "trackId": tid,
                "title": r.try_get::<String, _>("title").unwrap_or_default(),
                "artists": r.try_get::<Vec<String>, _>("artists").unwrap_or_default(),
                "proposed": proposed.map(|p| p.0).unwrap_or_else(|| json!({})),
                "source": r.try_get::<Option<String>, _>("source").ok().flatten(),
                "createdAt": created_at.map(|d| d.to_rfc3339()),
            })
        })
        .collect();
    Ok(Json(json!({ "items": items })))
}

pub async fn confirm_enrichment(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(proposal_id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    let row = sqlx::query(
        "SELECT track_id, proposed, status FROM track_enrichment_proposals WHERE id = $1 AND user_id = $2",
    )
    .bind(proposal_id)
    .bind(user.id)
    .fetch_optional(&state.pool)
    .await?;
    let Some(r) = row else {
        return Err(ApiError::not_found(
            "enrichment proposal not found or already handled",
        ));
    };
    let status: String = r.try_get("status").unwrap_or_default();
    if status != "pending" {
        return Err(ApiError::not_found(
            "enrichment proposal not found or already handled",
        ));
    }
    let tid: i64 = r.try_get("track_id")?;
    let proposed: Value = r
        .try_get::<Option<sqlx::types::Json<Value>>, _>("proposed")
        .ok()
        .flatten()
        .map(|p| p.0)
        .unwrap_or_else(|| json!({}));

    if let Some(obj) = proposed.as_object() {
        let album = obj.get("album").and_then(Value::as_str);
        let year = obj.get("year").and_then(Value::as_i64).map(|v| v as i32);
        let genre = obj.get("genre").and_then(Value::as_str);
        if album.is_some() || year.is_some() || genre.is_some() {
            sqlx::query(
                r#"
                UPDATE tracks SET
                    album = COALESCE($2, album),
                    year = COALESCE($3, year),
                    genre = COALESCE($4, genre)
                WHERE id = $1
                "#,
            )
            .bind(tid)
            .bind(album)
            .bind(year)
            .bind(genre)
            .execute(&state.pool)
            .await?;
        }
        if let Some(cov) = obj.get("cover_url").and_then(Value::as_str) {
            sqlx::query("UPDATE track_sources SET cover_url = $2 WHERE track_id = $1")
                .bind(tid)
                .bind(cov)
                .execute(&state.pool)
                .await?;
        }
        if let Some(isrc) = obj.get("isrc").and_then(Value::as_str) {
            sqlx::query(
                r#"
                INSERT INTO track_source_metadata (track_id, connector, external_id, isrc, updated_at)
                SELECT $1, 'local', 'local::enriched', $2, NOW()
                WHERE NOT EXISTS (
                    SELECT 1 FROM track_source_metadata
                    WHERE track_id = $1 AND isrc IS NOT NULL AND isrc <> ''
                )
                ON CONFLICT (track_id, connector, external_id) DO UPDATE SET isrc = EXCLUDED.isrc
                "#,
            )
            .bind(tid)
            .bind(isrc)
            .execute(&state.pool)
            .await?;
        }
    }

    sqlx::query(
        "UPDATE track_enrichment_proposals SET status = 'confirmed', updated_at = NOW() WHERE id = $1",
    )
    .bind(proposal_id)
    .execute(&state.pool)
    .await?;

    Ok(Json(json!({
        "ok": true,
        "id": proposal_id,
        "status": "confirmed",
    })))
}

pub async fn reject_enrichment(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(proposal_id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    let row = sqlx::query(
        "UPDATE track_enrichment_proposals SET status = 'rejected', updated_at = NOW() WHERE id = $1 AND user_id = $2 AND status = 'pending' RETURNING id",
    )
    .bind(proposal_id)
    .bind(user.id)
    .fetch_optional(&state.pool)
    .await?;
    if row.is_none() {
        return Err(ApiError::not_found(
            "enrichment proposal not found or already handled",
        ));
    }
    Ok(Json(json!({
        "ok": true,
        "id": proposal_id,
        "status": "rejected",
    })))
}
