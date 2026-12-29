//! Auth extractors, ID/pagination parsers, client IP helper, and DB-backed idempotency keys.

use std::net::SocketAddr;

use axum::extract::{ConnectInfo, FromRequestParts};
use axum::http::HeaderMap;
use axum::http::header::AUTHORIZATION;
use axum::http::request::Parts;
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE;
use chrono::Utc;
use kwhale_core::auth::{real_client_ip, verify_access_token};
use serde_json::Value;
use sqlx::{PgPool, Row as _};

use crate::error::ApiError;
use crate::state::{AppState, UserRow};

/// Authenticated Bearer JWT user (30s / 512-entry LRU cached).
#[derive(Debug, Clone)]
pub struct AuthUser(pub UserRow);

impl FromRequestParts<AppState> for AuthUser {
    type Rejection = ApiError;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &AppState,
    ) -> Result<Self, Self::Rejection> {
        let auth_hdr = parts
            .headers
            .get(AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let token = auth_hdr
            .strip_prefix("Bearer ")
            .or_else(|| auth_hdr.strip_prefix("bearer "))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ApiError::unauthorized("invalid_credentials", "Not authenticated"))?;

        let claims = verify_access_token(&state.settings.jwt_secret, token, Utc::now().timestamp())
            .map_err(|_| {
                ApiError::unauthorized("token_expired", "Access token is invalid or expired")
            })?;

        let user_id: i32 = claims
            .sub
            .parse()
            .map_err(|_| ApiError::unauthorized("invalid_credentials", "Invalid user subject"))?;

        if let Some(cached) = state.get_cached_user(user_id) {
            return Ok(Self(cached));
        }

        let row = sqlx::query_as::<_, UserRow>(
            "SELECT id, username, email, display_name, password_hash, role, created_at FROM users WHERE id = $1",
        )
        .bind(user_id)
        .fetch_optional(&state.pool)
        .await?
        .ok_or_else(|| {
            state.invalidate_user_cache(user_id);
            ApiError::unauthorized("invalid_credentials", "User no longer exists")
        })?;

        state.put_cached_user(row.clone());
        Ok(Self(row))
    }
}

/// Authenticated user whose `role` must be `"admin"`.
#[derive(Debug, Clone)]
pub struct AdminUser(pub UserRow);

impl FromRequestParts<AppState> for AdminUser {
    type Rejection = ApiError;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &AppState,
    ) -> Result<Self, Self::Rejection> {
        let AuthUser(user) = AuthUser::from_request_parts(parts, state).await?;
        if user.role != "admin" {
            return Err(ApiError::forbidden("Admin role required"));
        }
        Ok(Self(user))
    }
}

pub fn parse_id(value: &str, field: &str) -> Result<i64, ApiError> {
    value
        .parse::<i64>()
        .map_err(|_| ApiError::not_found(format!("{field} not found")))
}

pub fn page_params(cursor: Option<&str>, limit: Option<i64>) -> Result<(i64, i64), ApiError> {
    let lim = limit.unwrap_or(50);
    if !(1..=100).contains(&lim) {
        return Err(ApiError::bad_request("limit must be between 1 and 100"));
    }
    let mut offset = 0i64;
    if let Some(c) = cursor.filter(|s| !s.is_empty()) {
        let decoded = URL_SAFE
            .decode(c.as_bytes())
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
            .ok_or_else(|| ApiError::bad_request("invalid cursor"))?;
        let num = decoded
            .strip_prefix("o:")
            .ok_or_else(|| ApiError::bad_request("invalid cursor"))?;
        offset = num
            .parse::<i64>()
            .ok()
            .filter(|&o| o >= 0)
            .ok_or_else(|| ApiError::bad_request("invalid cursor"))?;
    }
    Ok((lim, offset))
}

pub fn make_cursor(offset: i64, total: i64, limit: i64) -> Option<String> {
    if offset + limit >= total {
        None
    } else {
        Some(URL_SAFE.encode(format!("o:{}", offset + limit).as_bytes()))
    }
}

pub fn extract_client_ip(
    headers: &HeaderMap,
    connect_info: Option<&ConnectInfo<SocketAddr>>,
) -> String {
    let peer = connect_info.map(|c| c.0.ip());
    let xff = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok());
    let xri = headers.get("x-real-ip").and_then(|v| v.to_str().ok());
    real_client_ip(peer, xff, xri)
}

pub fn header_idempotency_key(headers: &HeaderMap) -> Option<&str> {
    headers
        .get("idempotency-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub async fn idempotent_get(
    pool: &PgPool,
    user_id: i32,
    key: Option<&str>,
    endpoint: &str,
) -> Result<Option<Value>, ApiError> {
    let Some(k) = key.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let row = sqlx::query(
        "SELECT response FROM idempotency_keys WHERE key = $1 AND user_id = $2 AND endpoint = $3",
    )
    .bind(k)
    .bind(user_id)
    .bind(endpoint)
    .fetch_optional(pool)
    .await?;
    Ok(row.and_then(|r| {
        let j: Option<sqlx::types::Json<Value>> = r.try_get("response").ok().flatten();
        j.map(|v| v.0)
    }))
}

pub async fn idempotent_put(
    pool: &PgPool,
    user_id: i32,
    key: Option<&str>,
    endpoint: &str,
    response: &Value,
) -> Result<(), ApiError> {
    let Some(k) = key.filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    sqlx::query(
        r#"
        INSERT INTO idempotency_keys (key, user_id, endpoint, response)
        VALUES ($1, $2, $3, $4)
        ON CONFLICT (user_id, endpoint, key) DO NOTHING
        "#,
    )
    .bind(k)
    .bind(user_id)
    .bind(endpoint)
    .bind(sqlx::types::Json(response))
    .execute(pool)
    .await?;
    Ok(())
}

/// Deserialize query-string booleans matching FastAPI (`1`/`0`/`true`/`false`/`yes`/`no`/`on`/`off`).
pub fn deserialize_lenient_bool<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct LenientBoolVisitor;

    impl serde::de::Visitor<'_> for LenientBoolVisitor {
        type Value = bool;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a boolean string such as true/false or 1/0")
        }

        fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
            Ok(value)
        }

        fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            match value {
                0 => Ok(false),
                1 => Ok(true),
                other => Err(E::invalid_value(
                    serde::de::Unexpected::Signed(other),
                    &self,
                )),
            }
        }

        fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            match value {
                0 => Ok(false),
                1 => Ok(true),
                other => Err(E::invalid_value(
                    serde::de::Unexpected::Unsigned(other),
                    &self,
                )),
            }
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            match value.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => Ok(true),
                "0" | "false" | "no" | "off" | "" => Ok(false),
                other => Err(E::invalid_value(serde::de::Unexpected::Str(other), &self)),
            }
        }
    }

    deserializer.deserialize_any(LenientBoolVisitor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, Deserialize)]
    struct SampleQuery {
        #[serde(default, deserialize_with = "deserialize_lenient_bool")]
        compat: bool,
    }

    #[test]
    fn lenient_bool_accepts_fastapi_query_values() {
        for (raw, expected) in [
            ("compat=1", true),
            ("compat=0", false),
            ("compat=true", true),
            ("compat=false", false),
            ("compat=yes", true),
            ("compat=on", true),
            ("compat=no", false),
            ("compat=off", false),
        ] {
            let q: SampleQuery = serde_json::from_str(&format!(
                "{{\"compat\":\"{}\"}}",
                raw.strip_prefix("compat=").unwrap()
            ))
            .expect(raw);
            assert_eq!(q.compat, expected, "{raw}");
        }
        let err = serde_json::from_str::<SampleQuery>(r#"{"compat":"maybe"}"#);
        assert!(err.is_err());
    }
}
