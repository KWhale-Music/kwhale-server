//! In-app Android APK release endpoints (`/v1/app-release/latest`, `/v1/app-release/apk`).

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::StatusCode;
use axum::http::header::{CONTENT_DISPOSITION, CONTENT_TYPE, HeaderValue};
use axum::response::Response;
use kwhale_media::library::latest_release;
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::extractors::AuthUser;
use crate::state::AppState;

pub async fn latest(
    State(state): State<AppState>,
    AuthUser(_user): AuthUser,
) -> Result<Json<Value>, ApiError> {
    let rel = latest_release(&state.pool, &state.settings)
        .await?
        .ok_or_else(|| ApiError::not_found("No release published"))?;
    Ok(Json(json!({
        "id": rel.id,
        "versionCode": rel.version_code,
        "versionName": rel.version_name,
        "notes": rel.notes,
        "sha256": rel.sha256,
        "sizeBytes": rel.size_bytes,
        "createdAt": rel.created_at,
        "downloadUrl": "/v1/app-release/apk",
    })))
}

pub async fn apk(
    State(state): State<AppState>,
    AuthUser(_user): AuthUser,
) -> Result<Response, ApiError> {
    let rel = latest_release(&state.pool, &state.settings)
        .await?
        .ok_or_else(|| ApiError::not_found("No release published"))?;
    if !rel.path.is_file() {
        return Err(ApiError::not_found("Release file missing on server"));
    }
    let file = tokio::fs::File::open(&rel.path)
        .await
        .map_err(|_| ApiError::not_found("Release file missing on server"))?;
    let meta = file.metadata().await.ok();
    let stream = tokio_util::io::ReaderStream::new(file);
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .body(Body::from_stream(stream))
        .unwrap();
    if let Some(m) = meta
        && let Ok(hv) = HeaderValue::from_str(&m.len().to_string())
    {
        resp.headers_mut()
            .insert(axum::http::header::CONTENT_LENGTH, hv);
    }
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/vnd.android.package-archive"),
    );
    let disp = format!("attachment; filename=\"kwhale-{}.apk\"", rel.version_name);
    if let Ok(hv) = HeaderValue::from_str(&disp) {
        resp.headers_mut().insert(CONTENT_DISPOSITION, hv);
    }
    Ok(resp)
}
