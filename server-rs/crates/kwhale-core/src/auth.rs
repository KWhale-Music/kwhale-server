//! Authentication primitives matching `server/app/auth.py` and Prague `edge-jwt-auth`.
//!
//! Pure Rust implementation (no `openssl-sys` or `ring`):
//! - `scrypt$16384$8$1$<std_b64_salt>$<std_b64_hash>` + legacy `<salt>$<sha256hex>`
//! - HS256 JWT (`sub`, `email`, `role`, `exp`)
//! - Signed media URLs (`HMAC-SHA256(b"kwhale-media-v1:" + secret, "{path}:{exp}")[:32]`)
//! - Trusted-proxy client IP extraction and bounded in-memory brute-force throttle

use std::collections::HashMap;
use std::net::IpAddr;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use hmac::{Hmac, Mac};
use rand::RngCore;
use scrypt::{Params as ScryptParams, scrypt};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use thiserror::Error;

type HmacSha256 = Hmac<Sha256>;

const SCRYPT_PREFIX: &str = "scrypt$";
const SCRYPT_LOG_N: u8 = 14; // 2^14 = 16384
const SCRYPT_R: u32 = 8;
const SCRYPT_P: u32 = 1;
const SCRYPT_LEN: usize = 32;

const LOGIN_MAX_FAILURES: usize = 5;
const REGISTER_MAX_ATTEMPTS: usize = 10;
const THROTTLE_WINDOW: Duration = Duration::from_secs(300);
const THROTTLE_MAX_KEYS: usize = 4096;

#[derive(Debug, Error)]
pub enum AuthError {
    #[error("password hashing failed: {0}")]
    HashFailed(String),
    #[error("JWT encoding failed: {0}")]
    JwtEncode(String),
    #[error("access token is invalid or expired")]
    InvalidToken,
    #[error("too many attempts, try again later")]
    RateLimited,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessClaims {
    pub sub: String,
    #[serde(default)]
    pub email: String,
    #[serde(default = "default_role")]
    pub role: String,
    pub exp: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub username: Option<String>,
}

fn default_role() -> String {
    "user".to_owned()
}

#[derive(Debug, Deserialize)]
struct JwtHeader {
    alg: String,
}

/// Hash password with scrypt (`N=16384, r=8, p=1, dklen=32`) in Python-compatible format.
pub fn hash_password(password: &str) -> Result<String, AuthError> {
    let mut salt = [0u8; 16];
    rand::rngs::OsRng.fill_bytes(&mut salt);
    let params = ScryptParams::new(SCRYPT_LOG_N, SCRYPT_R, SCRYPT_P, SCRYPT_LEN)
        .map_err(|e| AuthError::HashFailed(e.to_string()))?;
    let mut out = [0u8; SCRYPT_LEN];
    scrypt(password.as_bytes(), &salt, &params, &mut out)
        .map_err(|e| AuthError::HashFailed(e.to_string()))?;
    Ok(format!(
        "{SCRYPT_PREFIX}{}${}${}${}${}",
        1u32 << SCRYPT_LOG_N,
        SCRYPT_R,
        SCRYPT_P,
        STANDARD.encode(salt),
        STANDARD.encode(out)
    ))
}

/// Verify a password against either `scrypt$...` or legacy `<salt>$<sha256hex>`.
pub fn verify_password(password: &str, stored: &str) -> bool {
    if let Some(rest) = stored.strip_prefix(SCRYPT_PREFIX) {
        verify_scrypt(password, rest)
    } else {
        verify_legacy(password, stored)
    }
}

fn verify_scrypt(password: &str, rest: &str) -> bool {
    let parts: Vec<&str> = rest.split('$').collect();
    if parts.len() != 5 {
        return false;
    }
    let Ok(n) = parts[0].parse::<u32>() else {
        return false;
    };
    if n == 0 || !n.is_power_of_two() {
        return false;
    }
    let log_n = n.trailing_zeros() as u8;
    let Ok(r) = parts[1].parse::<u32>() else {
        return false;
    };
    let Ok(p) = parts[2].parse::<u32>() else {
        return false;
    };
    let Ok(salt) = STANDARD.decode(parts[3]) else {
        return false;
    };
    let Ok(expected) = STANDARD.decode(parts[4]) else {
        return false;
    };
    if expected.is_empty() || expected.len() > 128 {
        return false;
    }
    let Ok(params) = ScryptParams::new(log_n, r, p, expected.len()) else {
        return false;
    };
    let mut computed = vec![0u8; expected.len()];
    if scrypt(password.as_bytes(), &salt, &params, &mut computed).is_err() {
        return false;
    }
    computed.ct_eq(&expected).into()
}

fn verify_legacy(password: &str, stored: &str) -> bool {
    let Some((salt, digest_hex)) = stored.split_once('$') else {
        return false;
    };
    let mut hasher = Sha256::new();
    hasher.update(format!("{salt}:{password}").as_bytes());
    let computed_hex = hex::encode(hasher.finalize());
    computed_hex.as_bytes().ct_eq(digest_hex.as_bytes()).into()
}

/// Returns true when the stored password hash uses the legacy SHA-256 format.
pub fn password_needs_rehash(stored: &str) -> bool {
    !stored.starts_with(SCRYPT_PREFIX)
}

/// Lowercase SHA-256 hex digest matching `auth.hash_token`.
pub fn hash_token(token: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(token.as_bytes());
    hex::encode(hasher.finalize())
}

/// Generate a 384-bit URL-safe refresh token (matching Python `secrets.token_urlsafe(48)`).
pub fn generate_refresh_token() -> String {
    let mut buf = [0u8; 48];
    rand::rngs::OsRng.fill_bytes(&mut buf);
    URL_SAFE_NO_PAD.encode(buf)
}

/// Generate a 256-bit URL-safe invite token (matching Python `secrets.token_urlsafe(32)`).
pub fn generate_invite_token() -> String {
    let mut buf = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut buf);
    URL_SAFE_NO_PAD.encode(buf)
}

/// Create an HS256 JWT matching `auth.create_access_token`.
pub fn create_access_token(
    secret: &str,
    user_id: i64,
    email: &str,
    role: &str,
    ttl_minutes: i64,
    now_unix: i64,
) -> Result<String, AuthError> {
    let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT"}"#);
    let claims = AccessClaims {
        sub: user_id.to_string(),
        email: email.to_owned(),
        role: role.to_owned(),
        exp: now_unix + ttl_minutes.max(1) * 60,
        username: None,
    };
    let payload_json =
        serde_json::to_vec(&claims).map_err(|e| AuthError::JwtEncode(e.to_string()))?;
    let payload = URL_SAFE_NO_PAD.encode(payload_json);
    let signing_input = format!("{header}.{payload}");
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes())
        .map_err(|e| AuthError::JwtEncode(e.to_string()))?;
    mac.update(signing_input.as_bytes());
    let sig = URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes());
    Ok(format!("{signing_input}.{sig}"))
}

/// Verify an HS256 JWT signature and `exp` timestamp in constant time.
pub fn verify_access_token(
    secret: &str,
    token: &str,
    now_unix: i64,
) -> Result<AccessClaims, AuthError> {
    let mut parts = token.split('.');
    let (Some(header_b64), Some(payload_b64), Some(sig_b64), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(AuthError::InvalidToken);
    };

    let header_bytes = URL_SAFE_NO_PAD
        .decode(header_b64)
        .map_err(|_| AuthError::InvalidToken)?;
    let header: JwtHeader =
        serde_json::from_slice(&header_bytes).map_err(|_| AuthError::InvalidToken)?;
    if header.alg != "HS256" {
        return Err(AuthError::InvalidToken);
    }

    let sig_bytes = URL_SAFE_NO_PAD
        .decode(sig_b64)
        .map_err(|_| AuthError::InvalidToken)?;
    let signing_input = format!("{header_b64}.{payload_b64}");
    let mut mac =
        HmacSha256::new_from_slice(secret.as_bytes()).map_err(|_| AuthError::InvalidToken)?;
    mac.update(signing_input.as_bytes());
    let expected = mac.finalize().into_bytes();
    if !bool::from(expected.as_slice().ct_eq(&sig_bytes)) {
        return Err(AuthError::InvalidToken);
    }

    let payload_bytes = URL_SAFE_NO_PAD
        .decode(payload_b64)
        .map_err(|_| AuthError::InvalidToken)?;
    let claims: AccessClaims =
        serde_json::from_slice(&payload_bytes).map_err(|_| AuthError::InvalidToken)?;
    if claims.exp <= now_unix {
        return Err(AuthError::InvalidToken);
    }
    Ok(claims)
}

/// Sign a media URL path matching `auth.sign_media_path` and Prague `edge-jwt-auth`.
pub fn sign_media_path(secret: &str, path: &str, ttl_sec: i64, now_unix: i64) -> (i64, String) {
    let exp = now_unix + ttl_sec.max(1);
    let sig = compute_media_sig(secret, path, exp);
    (exp, sig)
}

/// Verify a signed media URL (`?exp=&sig=`) in constant time.
pub fn verify_media_signature(
    secret: &str,
    path: &str,
    exp: i64,
    sig: &str,
    now_unix: i64,
) -> bool {
    if sig.is_empty() || exp < now_unix {
        return false;
    }
    let expected = compute_media_sig(secret, path, exp);
    expected.as_bytes().ct_eq(sig.as_bytes()).into()
}

fn compute_media_sig(secret: &str, path: &str, exp: i64) -> String {
    let mut key = Vec::with_capacity("kwhale-media-v1:".len() + secret.len());
    key.extend_from_slice(b"kwhale-media-v1:");
    key.extend_from_slice(secret.as_bytes());
    let mut mac = HmacSha256::new_from_slice(&key).expect("HMAC accepts any key length");
    mac.update(format!("{path}:{exp}").as_bytes());
    hex::encode(mac.finalize().into_bytes())[..32].to_owned()
}

fn is_trusted_proxy(addr: IpAddr) -> bool {
    match addr {
        IpAddr::V4(v4) => v4.is_loopback() || v4.is_private(),
        IpAddr::V6(v6) => v6.is_loopback(),
    }
}

/// Resolve real client IP honoring `X-Forwarded-For` / `X-Real-IP` only for trusted proxies.
pub fn real_client_ip(
    peer: Option<IpAddr>,
    x_forwarded_for: Option<&str>,
    x_real_ip: Option<&str>,
) -> String {
    let Some(peer_ip) = peer else {
        return "?".to_owned();
    };
    if is_trusted_proxy(peer_ip) {
        if let Some(xff) = x_forwarded_for.map(str::trim).filter(|s| !s.is_empty()) {
            let parts: Vec<&str> = xff
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            for raw_ip in parts.iter().rev() {
                if let Ok(cand) = raw_ip.parse::<IpAddr>()
                    && !is_trusted_proxy(cand)
                {
                    return (*raw_ip).to_owned();
                }
            }
            if let Some(first) = parts.first() {
                return (*first).to_owned();
            }
        }
        if let Some(xri) = x_real_ip.map(str::trim).filter(|s| !s.is_empty()) {
            return xri.to_owned();
        }
    }
    peer_ip.to_string()
}

/// Bounded in-memory brute-force throttle for login and invite registration.
#[derive(Default)]
pub struct BruteForceThrottle {
    login_failures: HashMap<String, Vec<Instant>>,
    register_attempts: HashMap<String, Vec<Instant>>,
}

impl BruteForceThrottle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn check_login(&mut self, key: &str, now: Instant) -> Result<(), AuthError> {
        prune_entry(&mut self.login_failures, key, now);
        if self
            .login_failures
            .get(key)
            .is_some_and(|v| v.len() >= LOGIN_MAX_FAILURES)
        {
            return Err(AuthError::RateLimited);
        }
        Ok(())
    }

    pub fn record_login_failure(&mut self, key: &str, now: Instant) {
        prune_bucket(&mut self.login_failures, now);
        self.login_failures
            .entry(key.to_owned())
            .or_default()
            .push(now);
    }

    pub fn clear_login(&mut self, key: &str) {
        self.login_failures.remove(key);
    }

    pub fn check_and_record_register(&mut self, ip: &str, now: Instant) -> Result<(), AuthError> {
        prune_bucket(&mut self.register_attempts, now);
        let entry = self.register_attempts.entry(ip.to_owned()).or_default();
        if entry.len() >= REGISTER_MAX_ATTEMPTS {
            return Err(AuthError::RateLimited);
        }
        entry.push(now);
        Ok(())
    }
}

fn prune_entry(bucket: &mut HashMap<String, Vec<Instant>>, key: &str, now: Instant) {
    if let Some(vals) = bucket.get_mut(key) {
        vals.retain(|t| now.duration_since(*t) < THROTTLE_WINDOW);
        if vals.is_empty() {
            bucket.remove(key);
        }
    }
}

fn prune_bucket(bucket: &mut HashMap<String, Vec<Instant>>, now: Instant) {
    bucket.retain(|_, vals| {
        vals.retain(|t| now.duration_since(*t) < THROTTLE_WINDOW);
        !vals.is_empty()
    });
    if bucket.len() > THROTTLE_MAX_KEYS {
        let excess = bucket.len() - THROTTLE_MAX_KEYS;
        let drop_keys: Vec<String> = bucket.keys().take(excess).cloned().collect();
        for k in drop_keys {
            bucket.remove(&k);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_python_golden_scrypt_and_legacy_hashes() {
        let scrypt_blob = "scrypt$16384$8$1$ABEiM0RVZneImaq7zN3u/w==$P0r1TQAvV0dkxzjeyifqSDyejqyD5y1JBsNx/nKmG5E=";
        assert!(verify_password("kwhale-test-pass", scrypt_blob));
        assert!(!verify_password("wrong-pass", scrypt_blob));
        assert!(!password_needs_rehash(scrypt_blob));

        let legacy_blob =
            "oldsalt$ff9c7ad948eff0696695c04d9bdf5842ee4b8a7b6083f0357d103e369f3c0396";
        assert!(verify_password("legacy-pw", legacy_blob));
        assert!(!verify_password("wrong", legacy_blob));
        assert!(password_needs_rehash(legacy_blob));
    }

    #[test]
    fn scrypt_roundtrip() {
        let h = hash_password("my-secret-123").unwrap();
        assert!(h.starts_with("scrypt$16384$8$1$"));
        assert!(verify_password("my-secret-123", &h));
        assert!(!verify_password("other", &h));
    }

    #[test]
    fn verifies_python_golden_jwt_and_roundtrip() {
        let py_jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI0MiIsImVtYWlsIjoiZ29sZGVuQGV4YW1wbGUuY29tIiwicm9sZSI6ImFkbWluIiwiZXhwIjoyMDAwMDAwMDAwfQ.kOOYhkcoMkHGyZXWsPxP-6u0kKpR13RWpLSFb-e6Re4";
        let claims = verify_access_token("golden-jwt-secret", py_jwt, 1_900_000_000).unwrap();
        assert_eq!(claims.sub, "42");
        assert_eq!(claims.email, "golden@example.com");
        assert_eq!(claims.role, "admin");
        assert_eq!(claims.exp, 2_000_000_000);
        assert!(verify_access_token("golden-jwt-secret", py_jwt, 2_000_000_000).is_err());
        assert!(verify_access_token("wrong-secret", py_jwt, 1_900_000_000).is_err());

        let rs_jwt =
            create_access_token("golden-jwt-secret", 7, "u@example.com", "user", 15, 1_000)
                .unwrap();
        let decoded = verify_access_token("golden-jwt-secret", &rs_jwt, 1_001).unwrap();
        assert_eq!(decoded.sub, "7");
        assert_eq!(decoded.exp, 1_900);
    }

    #[test]
    fn verifies_python_golden_media_signature() {
        let expected_sig = "334236fe1b9f1cfeacca1e18e0481880";
        assert!(verify_media_signature(
            "golden-jwt-secret",
            "/v1/tracks/42/stream",
            2_000_000_000,
            expected_sig,
            1_900_000_000
        ));
        assert!(!verify_media_signature(
            "golden-jwt-secret",
            "/v1/tracks/43/stream",
            2_000_000_000,
            expected_sig,
            1_900_000_000
        ));
        assert!(!verify_media_signature(
            "golden-jwt-secret",
            "/v1/tracks/42/stream",
            2_000_000_000,
            expected_sig,
            2_000_000_001
        ));
    }

    #[test]
    fn client_ip_respects_trusted_proxy_boundary() {
        let loopback: IpAddr = "127.0.0.1".parse().unwrap();
        let public_peer: IpAddr = "203.0.113.10".parse().unwrap();
        assert_eq!(
            real_client_ip(Some(loopback), Some("198.51.100.7, 10.0.0.2"), None),
            "198.51.100.7"
        );
        assert_eq!(
            real_client_ip(Some(public_peer), Some("198.51.100.7"), None),
            "203.0.113.10"
        );
    }

    #[test]
    fn throttle_blocks_after_max_failures() {
        let mut th = BruteForceThrottle::new();
        let t0 = Instant::now();
        for _ in 0..LOGIN_MAX_FAILURES {
            assert!(th.check_login("ip:u", t0).is_ok());
            th.record_login_failure("ip:u", t0);
        }
        assert!(matches!(
            th.check_login("ip:u", t0 + Duration::from_secs(10)),
            Err(AuthError::RateLimited)
        ));
        assert!(
            th.check_login("ip:u", t0 + Duration::from_secs(301))
                .is_ok()
        );
    }
}
