//! Core types, configuration, errors, auth/crypto primitives, and normalization/dedup/ranking rules.

pub mod auth;
pub mod config;
pub mod dedup;
pub mod genres;
pub mod identity;
pub mod normalize;
pub mod search_rank;
pub mod secrets;
pub mod text;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical API version exposed under `/v1`.
pub const API_VERSION: &str = "v1";

/// RFC 7807 `application/problem+json` error payload matching the Python server contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProblemBody {
    #[serde(rename = "type")]
    pub problem_type: String,
    pub title: String,
    pub status: u16,
    pub detail: String,
    pub code: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance: Option<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub fields: BTreeMap<String, String>,
}

/// Typed application error converted to RFC 7807 responses at the HTTP boundary.
#[derive(Debug, Error, Clone)]
#[error("{detail}")]
pub struct ProblemError {
    pub status: u16,
    pub code: String,
    pub detail: String,
    pub title: String,
    pub type_uri: String,
    pub fields: BTreeMap<String, String>,
    pub instance: Option<String>,
    /// Optional HTTP response headers (e.g. `Content-Range` on 416 responses).
    pub headers: Vec<(String, String)>,
}

impl ProblemError {
    pub fn new(status: u16, code: impl Into<String>, detail: impl Into<String>) -> Self {
        let code = code.into();
        Self {
            status,
            title: default_title(status).to_owned(),
            type_uri: format!("https://api.kwhale.example/problems/{code}"),
            code,
            detail: detail.into(),
            fields: BTreeMap::new(),
            instance: None,
            headers: Vec::new(),
        }
    }

    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    pub fn to_body(&self, fallback_instance: Option<&str>) -> ProblemBody {
        ProblemBody {
            problem_type: self.type_uri.clone(),
            title: self.title.clone(),
            status: self.status,
            detail: self.detail.clone(),
            code: self.code.clone(),
            instance: self
                .instance
                .clone()
                .or_else(|| fallback_instance.map(str::to_owned)),
            fields: self.fields.clone(),
        }
    }
}

pub fn default_title(status: u16) -> &'static str {
    match status {
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        410 => "Gone",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        416 => "Range Not Satisfiable",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn problem_body_serializes_rfc7807_fields() {
        let err = ProblemError::new(416, "range_not_satisfiable", "Requested range invalid")
            .with_header("Content-Range", "bytes */10");
        let body = err.to_body(Some("/v1/tracks/1/stream"));
        let json = serde_json::to_value(&body).expect("serialize ProblemBody");

        assert_eq!(json["status"], 416);
        assert_eq!(json["title"], "Range Not Satisfiable");
        assert_eq!(json["code"], "range_not_satisfiable");
        assert_eq!(json["instance"], "/v1/tracks/1/stream");
        assert!(json.get("fields").is_none());
        assert_eq!(
            err.headers,
            vec![("Content-Range".to_owned(), "bytes */10".to_owned())]
        );
    }
}
