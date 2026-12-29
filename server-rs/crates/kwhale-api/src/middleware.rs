//! HTTP middleware matching Python `main.py` response headers and CORS policy.

use std::time::Instant;

use axum::body::{Body, to_bytes};
use axum::http::header::{
    AUTHORIZATION, CACHE_CONTROL, CONTENT_LENGTH, CONTENT_TYPE, HeaderValue, VARY,
};
use axum::http::{Method, Request};
use axum::middleware::Next;
use axum::response::Response;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

/// Attach `X-Response-Time`, default `/v1/*` cache privacy headers, and RFC 7807 `instance`.
pub async fn response_headers_middleware(req: Request<Body>, next: Next) -> Response {
    let started = Instant::now();
    let req_path = req.uri().path().to_owned();
    let is_v1 = req_path.starts_with("/v1/");
    let is_head = req.method() == Method::HEAD;
    let has_auth = req.headers().contains_key(AUTHORIZATION);

    let mut resp = next.run(req).await;
    let ms = started.elapsed().as_millis();
    if let Ok(hv) = HeaderValue::from_str(&format!("{ms}ms")) {
        resp.headers_mut().insert("x-response-time", hv);
    }

    if !is_head
        && resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.starts_with("application/problem+json"))
    {
        let (mut parts, body) = resp.into_parts();
        if let Ok(bytes) = to_bytes(body, 64 * 1024).await {
            let final_bytes = match serde_json::from_slice::<serde_json::Value>(&bytes) {
                Ok(mut val) => {
                    if let Some(obj) = val.as_object_mut()
                        && !obj.contains_key("instance")
                    {
                        obj.insert("instance".to_owned(), serde_json::Value::String(req_path));
                        serde_json::to_vec(&val).unwrap_or_else(|_| bytes.to_vec())
                    } else {
                        bytes.to_vec()
                    }
                }
                Err(_) => bytes.to_vec(),
            };
            if let Ok(cl) = HeaderValue::from_str(&final_bytes.len().to_string()) {
                parts.headers.insert(CONTENT_LENGTH, cl);
            }
            resp = Response::from_parts(parts, Body::from(final_bytes));
        } else {
            resp = Response::from_parts(parts, Body::empty());
        }
    }

    if is_v1 {
        if !resp.headers().contains_key(CACHE_CONTROL) {
            resp.headers_mut()
                .insert(CACHE_CONTROL, HeaderValue::from_static("private, no-store"));
        }
        let cc = resp
            .headers()
            .get(CACHE_CONTROL)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !cc.contains("public") && has_auth {
            let existing = resp
                .headers()
                .get(VARY)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            let mut parts: Vec<String> = existing
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if !parts
                .iter()
                .any(|p| p.eq_ignore_ascii_case("authorization"))
            {
                parts.push("Authorization".to_owned());
            }
            if let Ok(hv) = HeaderValue::from_str(&parts.join(", ")) {
                resp.headers_mut().insert(VARY, hv);
            }
        }
    }

    resp
}

/// Build CORS layer matching `allow_credentials=False` Bearer-token API.
pub fn build_cors_layer(origins: &[String]) -> CorsLayer {
    let allow_origin = if origins.is_empty() {
        AllowOrigin::list(Vec::<HeaderValue>::new())
    } else if origins.iter().any(|o| o == "*") {
        AllowOrigin::any()
    } else {
        let parsed: Vec<HeaderValue> = origins
            .iter()
            .filter_map(|o| HeaderValue::from_str(o).ok())
            .collect();
        AllowOrigin::list(parsed)
    };
    CorsLayer::new()
        .allow_origin(allow_origin)
        .allow_credentials(false)
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PUT,
            Method::PATCH,
            Method::DELETE,
            Method::HEAD,
            Method::OPTIONS,
        ])
        .allow_headers(Any)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ApiError;
    use axum::Router;
    use axum::routing::get;

    #[tokio::test]
    async fn problem_json_responses_always_include_instance_and_content_type() {
        let app = Router::new()
            .route(
                "/v1/unauth",
                get(|| async { ApiError::unauthorized("unauthorized", "missing token") }),
            )
            .fallback(|| async { ApiError::not_found("Not Found") })
            .layer(axum::middleware::from_fn(response_headers_middleware));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        for (path, expected_status) in [("/v1/unauth", 401), ("/v1/does-not-exist", 404)] {
            let resp = client
                .get(format!("http://{addr}{path}"))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status().as_u16(), expected_status);
            assert!(
                resp.headers()
                    .get(CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|ct| ct.starts_with("application/problem+json"))
            );
            let body: serde_json::Value = resp.json().await.unwrap();
            assert_eq!(body["instance"], path);
        }

        srv.abort();
    }
}
