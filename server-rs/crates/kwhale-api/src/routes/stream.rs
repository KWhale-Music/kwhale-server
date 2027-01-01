//! Audio streaming (`GET`/`HEAD`, Range 206, signed URLs, Opus profiles, Edge headers) and downloads.

use std::io::SeekFrom;

use axum::body::Body;
use axum::extract::{FromRequestParts, OriginalUri, Path, State};
use axum::http::header::{
    ACCEPT_RANGES, CACHE_CONTROL, CONTENT_DISPOSITION, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE,
    ETAG, HeaderValue, LAST_MODIFIED, RANGE, USER_AGENT,
};
use axum::http::request::Parts;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use chrono::Utc;
use futures_util::stream;
use kwhale_connectors::StreamDecoder;
use kwhale_core::auth::verify_media_signature;
use kwhale_media::stream::{StreamResolution, parse_single_range};
use kwhale_media::transcode::normalize_quality;
use serde::Deserialize;
use tokio::io::{AsyncReadExt as _, AsyncSeekExt as _};
use tokio_util::io::ReaderStream;

use crate::error::{ApiError, AppQuery};
use crate::extractors::{AuthUser, parse_id};
use crate::state::AppState;

/// Authenticate media endpoints via `?exp=&sig=` HMAC signature OR Bearer JWT.
pub struct MediaAuth {
    pub signed: bool,
}

#[derive(Deserialize)]
struct SigParams {
    exp: Option<i64>,
    sig: Option<String>,
}

impl FromRequestParts<AppState> for MediaAuth {
    type Rejection = ApiError;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &AppState,
    ) -> Result<Self, Self::Rejection> {
        let query = parts.uri.query().unwrap_or("");
        if let Ok(params) = serde_urlencoded_parse(query)
            && (params.exp.is_some() || params.sig.is_some())
        {
            let orig_path = parts
                .extensions
                .get::<OriginalUri>()
                .map(|u| u.0.path().to_owned())
                .unwrap_or_else(|| parts.uri.path().to_owned());
            let valid = match (params.exp, params.sig.as_deref()) {
                (Some(exp), Some(sig)) => verify_media_signature(
                    &state.settings.jwt_secret,
                    &orig_path,
                    exp,
                    sig,
                    Utc::now().timestamp(),
                ),
                _ => false,
            };
            if !valid {
                return Err(ApiError::unauthorized(
                    "token_expired",
                    "Media signature is invalid or expired",
                ));
            }
            return Ok(Self { signed: true });
        }
        let _ = AuthUser::from_request_parts(parts, state).await?;
        Ok(Self { signed: false })
    }
}

fn serde_urlencoded_parse(query: &str) -> Result<SigParams, ()> {
    let mut exp = None;
    let mut sig = None;
    for pair in query.split('&').filter(|s| !s.is_empty()) {
        if let Some((k, v)) = pair.split_once('=') {
            match k {
                "exp" => exp = v.parse::<i64>().ok(),
                "sig" => sig = Some(v.to_owned()),
                _ => {}
            }
        }
    }
    Ok(SigParams { exp, sig })
}

#[derive(Debug, Deserialize)]
pub struct StreamQuery {
    #[serde(
        default,
        deserialize_with = "crate::extractors::deserialize_lenient_bool"
    )]
    pub compat: bool,
    #[serde(default = "default_original")]
    pub quality: String,
}

fn default_original() -> String {
    "original".to_owned()
}

pub async fn get_stream(
    State(state): State<AppState>,
    auth: MediaAuth,
    Path(track_id): Path<String>,
    AppQuery(q): AppQuery<StreamQuery>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    serve_stream(
        &state,
        auth.signed,
        &track_id,
        &q.quality,
        q.compat,
        q.quality != "original",
        false,
        &headers,
    )
    .await
}

pub async fn head_stream(
    State(state): State<AppState>,
    auth: MediaAuth,
    Path(track_id): Path<String>,
    AppQuery(q): AppQuery<StreamQuery>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    serve_stream(
        &state,
        auth.signed,
        &track_id,
        &q.quality,
        q.compat,
        q.quality != "original",
        true,
        &headers,
    )
    .await
}

pub async fn get_stream_quality(
    State(state): State<AppState>,
    auth: MediaAuth,
    Path((track_id, quality)): Path<(String, String)>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if !matches!(quality.as_str(), "high" | "normal" | "low") {
        return Err(ApiError::bad_request("invalid audio quality profile"));
    }
    serve_stream(
        &state,
        auth.signed,
        &track_id,
        &quality,
        false,
        false,
        false,
        &headers,
    )
    .await
}

pub async fn head_stream_quality(
    State(state): State<AppState>,
    auth: MediaAuth,
    Path((track_id, quality)): Path<(String, String)>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if !matches!(quality.as_str(), "high" | "normal" | "low") {
        return Err(ApiError::bad_request("invalid audio quality profile"));
    }
    serve_stream(
        &state,
        auth.signed,
        &track_id,
        &quality,
        false,
        false,
        true,
        &headers,
    )
    .await
}

fn strip_url_fragment(url: &str) -> &str {
    url.split('#').next().unwrap_or(url)
}

fn parse_content_range_start(hdr: Option<&HeaderValue>) -> u64 {
    let Some(s) = hdr.and_then(|v| v.to_str().ok()) else {
        return 0;
    };
    let Some(spec) = s.split_whitespace().nth(1) else {
        return 0;
    };
    spec.split('-')
        .next()
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or(0)
}

fn maybe_decode_body<S, E>(upstream: S, decoder: Option<Box<dyn StreamDecoder>>) -> Body
where
    S: futures_util::Stream<Item = Result<Bytes, E>> + Send + 'static,
    E: Into<Box<dyn std::error::Error + Send + Sync>> + Send + 'static,
{
    let Some(dec) = decoder else {
        return Body::from_stream(upstream);
    };
    let s = stream::unfold(
        (Box::pin(upstream), dec, false),
        |(mut st, mut d, done)| async move {
            use futures_util::StreamExt as _;
            if done {
                return None;
            }
            loop {
                match st.next().await {
                    Some(Ok(chunk)) => {
                        let out = d.process(&chunk);
                        if !out.is_empty() {
                            return Some((Ok::<Bytes, E>(Bytes::from(out)), (st, d, false)));
                        }
                    }
                    Some(Err(e)) => return Some((Err(e), (st, d, true))),
                    None => {
                        let tail = d.finish();
                        if tail.is_empty() {
                            return None;
                        }
                        return Some((Ok(Bytes::from(tail)), (st, d, true)));
                    }
                }
            }
        },
    );
    Body::from_stream(s)
}

pub async fn download_track(
    State(state): State<AppState>,
    AuthUser(_user): AuthUser,
    Path(track_id): Path<String>,
    AppQuery(q): AppQuery<StreamQuery>,
) -> Result<Response, ApiError> {
    let tid = parse_id(&track_id, "trackId")?;
    let canon = normalize_quality(Some(&q.quality))
        .ok_or_else(|| ApiError::bad_request("invalid audio quality profile"))?;
    let res = state
        .stream
        .resolve(
            &state.pool,
            &state.settings,
            &state.registry,
            &state.httpcore,
            &state.transcode,
            tid,
            false,
            canon,
            "private, no-store",
            Some("0"),
        )
        .await?;
    match res {
        StreamResolution::Local(target) => {
            let fname = target
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("track-{tid}.mp3"));
            let file = tokio::fs::File::open(&target.path)
                .await
                .map_err(|_| ApiError::new(410, "gone", "local file missing"))?;
            let stream = ReaderStream::with_capacity(file, state.settings.stream_chunk_size);
            let mut resp = Response::builder()
                .status(StatusCode::OK)
                .body(Body::from_stream(stream))
                .unwrap();
            resp.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static(target.mime));
            resp.headers_mut().insert(
                CONTENT_LENGTH,
                HeaderValue::from_str(&target.total_size.to_string()).unwrap(),
            );
            if let Ok(hv) = HeaderValue::from_str(&format!("attachment; filename=\"{fname}\"")) {
                resp.headers_mut().insert(CONTENT_DISPOSITION, hv);
            }
            Ok(resp)
        }
        StreamResolution::Remote(remote) => {
            let clean_url = strip_url_fragment(&remote.info.url);
            let mut req = remote.client.get(clean_url);
            for (k, v) in &remote.info.headers {
                req = req.header(k, v);
            }
            let upstream = req
                .send()
                .await
                .map_err(|_| ApiError::new(502, "upstream_error", "remote download failed"))?;
            if !upstream.status().is_success() {
                return Err(ApiError::new(
                    502,
                    "upstream_error",
                    "remote download failed",
                ));
            }
            let ext = kwhale_media::stream::ext_for_mime(&remote.info.mime);
            let decoder = remote.connector_impl.stream_decoder(&remote.info, 0);
            let body = maybe_decode_body(upstream.bytes_stream(), decoder);
            let mut resp = Response::builder()
                .status(StatusCode::OK)
                .body(body)
                .unwrap();
            if let Ok(hv) = HeaderValue::from_str(&remote.info.mime) {
                resp.headers_mut().insert(CONTENT_TYPE, hv);
            }
            if let Ok(hv) =
                HeaderValue::from_str(&format!("attachment; filename=\"track-{tid}{ext}\""))
            {
                resp.headers_mut().insert(CONTENT_DISPOSITION, hv);
            }
            Ok(resp)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn serve_stream(
    state: &AppState,
    signed: bool,
    track_id_raw: &str,
    quality: &str,
    compat: bool,
    via_query_override: bool,
    head_only: bool,
    headers: &HeaderMap,
) -> Result<Response, ApiError> {
    let tid = parse_id(track_id_raw, "trackId")?;
    let canon = normalize_quality(Some(quality))
        .ok_or_else(|| ApiError::bad_request("invalid audio quality profile"))?;
    let started = std::time::Instant::now();

    let mut cache_control = if signed {
        "public, max-age=3600"
    } else {
        "private, max-age=3600"
    };
    let mut accel_override: Option<&str> = None;
    if via_query_override && canon != "original" {
        cache_control = "private, no-store";
        accel_override = Some("0");
    }

    let ua = headers
        .get(USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let use_compat = compat || ua.contains("lavaplayer");
    let range_hdr = headers.get(RANGE).and_then(|v| v.to_str().ok());

    let resolution = state
        .stream
        .resolve(
            &state.pool,
            &state.settings,
            &state.registry,
            &state.httpcore,
            &state.transcode,
            tid,
            use_compat,
            canon,
            cache_control,
            accel_override,
        )
        .await?;

    match resolution {
        StreamResolution::Local(target) => {
            let bounds = parse_single_range(range_hdr, target.total_size)?;
            let (status, content_len, start, end) = match bounds {
                Some((s, e)) => (StatusCode::PARTIAL_CONTENT, e - s + 1, s, e),
                None => (
                    StatusCode::OK,
                    target.total_size,
                    0,
                    target.total_size.saturating_sub(1),
                ),
            };

            let body = if head_only {
                Body::empty()
            } else {
                let mut file = tokio::fs::File::open(&target.path)
                    .await
                    .map_err(|_| ApiError::new(410, "gone", "local file missing"))?;
                if start > 0 {
                    file.seek(SeekFrom::Start(start))
                        .await
                        .map_err(|_| ApiError::internal("seek failed"))?;
                }
                let bounded = file.take(content_len);
                let _ = end;
                Body::from_stream(ReaderStream::with_capacity(
                    bounded,
                    state.settings.stream_chunk_size,
                ))
            };

            let mut resp = Response::builder().status(status).body(body).unwrap();
            let h = resp.headers_mut();
            h.insert(CONTENT_TYPE, HeaderValue::from_static(target.mime));
            h.insert(ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            h.insert(
                CONTENT_LENGTH,
                HeaderValue::from_str(&content_len.to_string()).unwrap(),
            );
            if let Ok(hv) = HeaderValue::from_str(&target.etag) {
                h.insert(ETAG, hv);
            }
            if let Ok(hv) = HeaderValue::from_str(&target.last_modified) {
                h.insert(LAST_MODIFIED, hv);
            }
            if let Ok(hv) = HeaderValue::from_str(&target.cache_control) {
                h.insert(CACHE_CONTROL, hv);
            }
            if let Some(ax) = target.accel_expires
                && let Ok(hv) = HeaderValue::from_str(&ax)
            {
                h.insert("x-accel-expires", hv);
            }
            h.insert(
                "x-audio-representation",
                HeaderValue::from_static(target.representation),
            );
            if status == StatusCode::PARTIAL_CONTENT
                && let Ok(hv) =
                    HeaderValue::from_str(&format!("bytes {start}-{end}/{}", target.total_size))
            {
                h.insert(CONTENT_RANGE, hv);
            }
            let source = if target.etag.starts_with("local:") {
                "local"
            } else if target.etag.starts_with("cache:") {
                "cache"
            } else {
                "other"
            };
            tracing::info!(
                track_id = tid,
                requested_quality = canon,
                served_representation = target.representation,
                source,
                status = status.as_u16(),
                head = head_only,
                has_range = range_hdr.is_some(),
                latency_ms = started.elapsed().as_millis() as u64,
                "stream served",
            );
            Ok(resp)
        }
        StreamResolution::Remote(remote) => {
            let clean_url = strip_url_fragment(&remote.info.url);
            let mut req = if head_only {
                remote.client.head(clean_url)
            } else {
                remote.client.get(clean_url)
            };
            for (k, v) in &remote.info.headers {
                req = req.header(k, v);
            }
            if let Some(rh) = range_hdr {
                req = req.header(RANGE, rh);
            }
            let upstream = req
                .send()
                .await
                .map_err(|_| ApiError::new(502, "upstream_error", "remote stream error"))?;
            let status =
                StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            if !status.is_success() && status != StatusCode::PARTIAL_CONTENT {
                return Err(ApiError::new(
                    502,
                    "upstream_error",
                    format!("upstream returned {status}"),
                ));
            }
            let content_range = upstream.headers().get(CONTENT_RANGE).cloned();
            let content_len = upstream.headers().get(CONTENT_LENGTH).cloned();
            let remote_connector = remote.connector.clone();
            let body = if head_only {
                Body::empty()
            } else {
                if range_hdr.is_some() {
                    state.stream.schedule_warm(
                        (*state.settings).clone(),
                        (*state.httpcore).clone(),
                        tid,
                        remote.connector,
                        remote.info.clone(),
                    );
                }
                let abs_offset = parse_content_range_start(content_range.as_ref());
                let decoder = remote
                    .connector_impl
                    .stream_decoder(&remote.info, abs_offset);
                maybe_decode_body(upstream.bytes_stream(), decoder)
            };
            let mut resp = Response::builder().status(status).body(body).unwrap();
            let h = resp.headers_mut();
            if let Ok(hv) = HeaderValue::from_str(&remote.info.mime) {
                h.insert(CONTENT_TYPE, hv);
            }
            h.insert(ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            h.insert(CACHE_CONTROL, HeaderValue::from_static("private, no-store"));
            if let Some(cl) = content_len {
                h.insert(CONTENT_LENGTH, cl);
            }
            if let Some(cr) = content_range {
                h.insert(CONTENT_RANGE, cr);
            }
            tracing::info!(
                track_id = tid,
                requested_quality = canon,
                served_representation = "remote",
                source = remote_connector.as_str(),
                status = status.as_u16(),
                head = head_only,
                has_range = range_hdr.is_some(),
                latency_ms = started.elapsed().as_millis() as u64,
                "stream served",
            );
            Ok(resp)
        }
    }
}
