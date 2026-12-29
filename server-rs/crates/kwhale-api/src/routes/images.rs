//! Cached cover image delivery (`/v1/images/{imageId}?size=`) with fast ETag/304.

use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderValue, IF_NONE_MATCH};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use kwhale_media::images::is_valid_size;
use serde::Deserialize;

use crate::error::{ApiError, AppQuery};
use crate::state::AppState;

#[derive(Debug, Deserialize)]
pub struct ImageQuery {
    #[serde(default = "default_size")]
    pub size: String,
}

fn default_size() -> String {
    "md".to_owned()
}

fn normalize_etag(s: &str) -> &str {
    s.trim().trim_start_matches("W/").trim().trim_matches('"')
}

pub fn etag_matches(header_val: Option<&str>, etag: &str) -> bool {
    let Some(raw) = header_val else {
        return false;
    };
    let target = normalize_etag(etag);
    raw.split(',').any(|part| {
        let cand = normalize_etag(part);
        cand == target || cand == "*"
    })
}

pub async fn get_image(
    State(state): State<AppState>,
    Path(image_id): Path<String>,
    AppQuery(q): AppQuery<ImageQuery>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if !is_valid_size(&q.size) {
        return Err(ApiError::bad_request("invalid image size"));
    }
    let inm = headers.get(IF_NONE_MATCH).and_then(|v| v.to_str().ok());

    if inm.is_some()
        && let Ok(Some((etag, _mime))) = state.images.get_image_meta(&image_id, &q.size).await
        && etag_matches(inm, &etag)
    {
        let mut resp = Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .body(Body::empty())
            .unwrap();
        if let Ok(hv) = HeaderValue::from_str(&etag) {
            resp.headers_mut().insert(ETAG, hv);
        }
        return Ok(resp);
    }

    let payload = state.images.get_image(&image_id, &q.size).await?;
    if etag_matches(inm, &payload.etag) {
        let mut resp = Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .body(Body::empty())
            .unwrap();
        if let Ok(hv) = HeaderValue::from_str(&payload.etag) {
            resp.headers_mut().insert(ETAG, hv);
        }
        return Ok(resp);
    }

    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .body(Body::from(payload.data))
        .unwrap();
    if let Ok(hv) = HeaderValue::from_str(&payload.mime) {
        resp.headers_mut().insert(CONTENT_TYPE, hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&payload.etag) {
        resp.headers_mut().insert(ETAG, hv);
    }
    resp.headers_mut().insert(
        CACHE_CONTROL,
        HeaderValue::from_static(payload.cache_control),
    );
    if payload.neg_cache_fallback {
        resp.headers_mut().insert(
            "x-cover-fallback",
            HeaderValue::from_static("negative-cache"),
        );
    }
    Ok(resp)
}
