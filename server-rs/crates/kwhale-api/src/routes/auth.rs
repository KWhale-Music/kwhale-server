//! Authentication and `/v1/me` profile routes.

use std::net::SocketAddr;
use std::sync::LazyLock;
use std::time::Instant;

use axum::Json;
use axum::extract::{ConnectInfo, Extension, State};
use axum::http::{HeaderMap, StatusCode};
use chrono::Utc;
use kwhale_core::auth::{
    create_access_token, generate_refresh_token, hash_password, hash_token, password_needs_rehash,
    verify_password,
};
use kwhale_core::config::Settings;
use regex::Regex;
use sqlx::{PgPool, Row as _};

use crate::dto::{
    AuthResponse, LoginRequest, LogoutRequest, PasswordChangeRequest, RefreshRequest,
    RegisterRequest, User, UserUpdate,
};
use crate::error::{ApiError, AppJson};
use crate::extractors::{AuthUser, extract_client_ip};
use crate::serializers::public_user;
use crate::state::{AppState, UserRow};

static EMAIL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[^@\s]+@[^@\s]+\.[^@\s]+$").unwrap());

/// Bootstrap the first admin if missing (create-only: never resets existing account).
pub async fn ensure_seed_user(pool: &PgPool, settings: &Settings) -> anyhow::Result<()> {
    let email = settings.seed_email.trim().to_ascii_lowercase();
    let existing =
        sqlx::query("SELECT 1 FROM users WHERE lower(email) = lower($1) OR username = $2 LIMIT 1")
            .bind(&email)
            .bind(&settings.seed_username)
            .fetch_optional(pool)
            .await?;
    if existing.is_some() {
        return Ok(());
    }
    if settings.seed_password.is_empty() {
        anyhow::bail!("SEED_PASSWORD is empty — refusing to create an admin with no password");
    }
    let pw = settings.seed_password.clone();
    let hash = tokio::task::spawn_blocking(move || hash_password(&pw)).await??;
    sqlx::query(
        "INSERT INTO users (username, password_hash, email, display_name, role) VALUES ($1, $2, $3, $4, 'admin')",
    )
    .bind(&settings.seed_username)
    .bind(&hash)
    .bind(&email)
    .bind(&settings.seed_display_name)
    .execute(pool)
    .await?;
    Ok(())
}

async fn issue_tokens(
    state: &AppState,
    user: &UserRow,
    device_id: Option<&str>,
) -> Result<AuthResponse, ApiError> {
    let now = Utc::now().timestamp();
    let access = create_access_token(
        &state.settings.jwt_secret,
        i64::from(user.id),
        user.email.as_deref().unwrap_or(""),
        &user.role,
        state.settings.jwt_access_minutes,
        now,
    )
    .map_err(|_| ApiError::internal("failed to sign access token"))?;

    let refresh = generate_refresh_token();
    let refresh_hash = hash_token(&refresh);
    sqlx::query(
        r#"
        INSERT INTO refresh_tokens (user_id, token_hash, device_id, expires_at)
        VALUES ($1, $2, $3, NOW() + make_interval(days => $4))
        "#,
    )
    .bind(user.id)
    .bind(&refresh_hash)
    .bind(device_id)
    .bind(state.settings.refresh_token_days as i32)
    .execute(&state.pool)
    .await?;

    Ok(AuthResponse {
        access_token: access,
        refresh_token: refresh,
        expires_in: state.settings.jwt_access_minutes * 60,
        token_type: "Bearer".to_owned(),
        user: public_user(user),
    })
}

pub async fn register(
    State(state): State<AppState>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    AppJson(body): AppJson<RegisterRequest>,
) -> Result<(StatusCode, Json<AuthResponse>), ApiError> {
    let ip = extract_client_ip(&headers, connect_info.as_ref().map(|e| &e.0));
    {
        let mut th = state.throttle.lock().unwrap_or_else(|e| e.into_inner());
        if th.check_and_record_register(&ip, Instant::now()).is_err() {
            return Err(ApiError::new(
                429,
                "rate_limited",
                "Слишком много попыток регистрации. Попробуйте позже.",
            ));
        }
    }

    if body.password.len() < 8 || body.password.len() > 128 {
        return Err(ApiError::bad_request("Password must be 8..128 characters"));
    }
    let email = body.email.trim().to_ascii_lowercase();
    if email.len() < 3 || email.len() > 320 || !EMAIL_RE.is_match(&email) {
        return Err(ApiError::bad_request("Invalid email address"));
    }
    let display_name = body.display_name.trim().to_owned();
    if display_name.is_empty() || display_name.chars().count() > 80 {
        return Err(ApiError::bad_request(
            "displayName must be 1..80 characters",
        ));
    }
    let invite_raw = body.invite_token.trim();
    if invite_raw.len() < 8 {
        return Err(ApiError::new(
            403,
            "invalid_invite",
            "Invite token is invalid or expired",
        ));
    }

    let pw = body.password.clone();
    let pw_hash = tokio::task::spawn_blocking(move || hash_password(&pw))
        .await
        .map_err(|_| ApiError::internal("password hashing failed"))?
        .map_err(|_| ApiError::internal("password hashing failed"))?;

    // Q4 fix: atomic transaction so a 409 email conflict never consumes the invite token.
    let mut tx = state.pool.begin().await?;
    let token_hash = hash_token(invite_raw);
    let invite_row = sqlx::query(
        r#"
        SELECT id FROM invites
        WHERE token_hash = $1 AND used_at IS NULL AND revoked_at IS NULL
          AND expires_at > NOW()
        FOR UPDATE
        "#,
    )
    .bind(&token_hash)
    .fetch_optional(&mut *tx)
    .await?;
    let Some(inv) = invite_row else {
        return Err(ApiError::new(
            403,
            "invalid_invite",
            "Invite token is invalid or expired",
        ));
    };
    let invite_id: i64 = inv.try_get("id")?;

    let existing_email = sqlx::query("SELECT id FROM users WHERE lower(email) = lower($1)")
        .bind(&email)
        .fetch_optional(&mut *tx)
        .await?;
    if existing_email.is_some() {
        return Err(ApiError::conflict("Email is already registered"));
    }

    let base_raw = email.split('@').next().unwrap_or("user");
    let base_username: String = base_raw
        .chars()
        .take(48)
        .collect::<String>()
        .trim()
        .to_owned();
    let base_username = if base_username.is_empty() {
        "user".to_owned()
    } else {
        base_username
    };
    let mut username = base_username.clone();
    let mut suffix = 0u32;
    while sqlx::query("SELECT id FROM users WHERE username = $1")
        .bind(&username)
        .fetch_optional(&mut *tx)
        .await?
        .is_some()
    {
        suffix += 1;
        username = format!("{base_username}{suffix}");
    }

    let user: UserRow = sqlx::query_as(
        r#"
        INSERT INTO users (username, password_hash, email, display_name, role)
        VALUES ($1, $2, $3, $4, 'user')
        RETURNING id, username, email, display_name, password_hash, role, created_at
        "#,
    )
    .bind(&username)
    .bind(&pw_hash)
    .bind(&email)
    .bind(&display_name)
    .fetch_one(&mut *tx)
    .await?;

    sqlx::query("UPDATE invites SET used_by = $1, used_at = NOW() WHERE id = $2")
        .bind(user.id)
        .bind(invite_id)
        .execute(&mut *tx)
        .await?;

    tx.commit().await?;

    let resp = issue_tokens(&state, &user, body.device_id.as_deref()).await?;
    Ok((StatusCode::CREATED, Json(resp)))
}

pub async fn login(
    State(state): State<AppState>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    AppJson(body): AppJson<LoginRequest>,
) -> Result<Json<AuthResponse>, ApiError> {
    let ip = extract_client_ip(&headers, connect_info.as_ref().map(|e| &e.0));
    let key = format!("{ip}:{}", body.email.trim().to_ascii_lowercase());
    {
        let mut th = state.throttle.lock().unwrap_or_else(|e| e.into_inner());
        if th.check_login(&key, Instant::now()).is_err() {
            return Err(ApiError::new(
                429,
                "rate_limited",
                "Слишком много попыток входа. Попробуйте позже.",
            ));
        }
    }

    let row: Option<UserRow> = sqlx::query_as(
        "SELECT id, username, email, display_name, password_hash, role, created_at FROM users WHERE lower(email) = lower($1) LIMIT 1",
    )
    .bind(body.email.trim())
    .fetch_optional(&state.pool)
    .await?;

    let pw = body.password.clone();
    let verified = match &row {
        Some(u) => {
            let stored = u.password_hash.clone();
            tokio::task::spawn_blocking(move || verify_password(&pw, &stored))
                .await
                .unwrap_or(false)
        }
        None => {
            // Perform a dummy scrypt verification to prevent email-enumeration timing side-channel.
            let dummy = "$scrypt$n=16384,r=8,p=1$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=".to_owned();
            let _ = tokio::task::spawn_blocking(move || verify_password(&pw, &dummy)).await;
            false
        }
    };

    let Some(user) = row.filter(|_| verified) else {
        let mut th = state.throttle.lock().unwrap_or_else(|e| e.into_inner());
        th.record_login_failure(&key, Instant::now());
        return Err(ApiError::unauthorized(
            "invalid_credentials",
            "Invalid email or password",
        ));
    };

    {
        let mut th = state.throttle.lock().unwrap_or_else(|e| e.into_inner());
        th.clear_login(&key);
    }

    if password_needs_rehash(&user.password_hash) {
        let pw_rehash = body.password;
        if let Ok(Ok(new_hash)) =
            tokio::task::spawn_blocking(move || hash_password(&pw_rehash)).await
        {
            let _ = sqlx::query("UPDATE users SET password_hash = $1 WHERE id = $2")
                .bind(&new_hash)
                .bind(user.id)
                .execute(&state.pool)
                .await;
            state.invalidate_user_cache(user.id);
        }
    }

    let resp = issue_tokens(&state, &user, body.device_id.as_deref()).await?;
    Ok(Json(resp))
}

pub async fn refresh(
    State(state): State<AppState>,
    AppJson(body): AppJson<RefreshRequest>,
) -> Result<Json<AuthResponse>, ApiError> {
    let token_hash = hash_token(&body.refresh_token);
    // Q4 fix: preserve `device_id` across single-use refresh token rotation.
    let row = sqlx::query(
        r#"
        WITH revoked AS (
            UPDATE refresh_tokens
            SET revoked_at = NOW()
            WHERE token_hash = $1 AND revoked_at IS NULL AND expires_at > NOW()
            RETURNING user_id, device_id
        )
        SELECT u.id, u.username, u.email, u.display_name, u.password_hash, u.role, u.created_at,
               r.device_id AS prev_device_id
        FROM revoked r
        JOIN users u ON u.id = r.user_id
        "#,
    )
    .bind(&token_hash)
    .fetch_optional(&state.pool)
    .await?;

    let Some(r) = row else {
        return Err(ApiError::unauthorized(
            "token_expired",
            "Refresh token is invalid or expired",
        ));
    };

    let user = UserRow {
        id: r.try_get("id")?,
        username: r.try_get("username")?,
        email: r.try_get("email").ok().flatten(),
        display_name: r.try_get("display_name").ok().flatten(),
        password_hash: r.try_get("password_hash")?,
        role: r.try_get("role")?,
        created_at: r.try_get("created_at").ok().flatten(),
    };
    let prev_device: Option<String> = r.try_get("prev_device_id").ok().flatten();
    let resp = issue_tokens(&state, &user, prev_device.as_deref()).await?;
    Ok(Json(resp))
}

pub async fn logout(
    State(state): State<AppState>,
    AppJson(body): AppJson<LogoutRequest>,
) -> Result<StatusCode, ApiError> {
    let token_hash = hash_token(&body.refresh_token);
    sqlx::query("UPDATE refresh_tokens SET revoked_at = NOW() WHERE token_hash = $1")
        .bind(&token_hash)
        .execute(&state.pool)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn get_me(AuthUser(user): AuthUser) -> Json<User> {
    Json(public_user(&user))
}

pub async fn patch_me(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppJson(body): AppJson<UserUpdate>,
) -> Result<Json<User>, ApiError> {
    if body.display_name.is_none() && body.email.is_none() {
        return Ok(Json(public_user(&user)));
    }

    let mut new_display = user.display_name.clone();
    if let Some(dn) = body.display_name {
        let clean = dn.trim().to_owned();
        if clean.is_empty() || clean.chars().count() > 80 {
            return Err(ApiError::bad_request(
                "displayName must be 1..80 characters",
            ));
        }
        new_display = Some(clean);
    }

    let mut new_email = user.email.clone();
    if let Some(em) = body.email {
        let clean = em.trim().to_ascii_lowercase();
        if clean.len() < 3 || clean.len() > 320 || !EMAIL_RE.is_match(&clean) {
            return Err(ApiError::bad_request("Invalid email address"));
        }
        let conflict =
            sqlx::query("SELECT id FROM users WHERE lower(email) = lower($1) AND id <> $2 LIMIT 1")
                .bind(&clean)
                .bind(user.id)
                .fetch_optional(&state.pool)
                .await?;
        if conflict.is_some() {
            return Err(ApiError::conflict("Email is already registered"));
        }
        new_email = Some(clean);
    }

    let updated: UserRow = sqlx::query_as(
        r#"
        UPDATE users SET display_name = $2, email = $3
        WHERE id = $1
        RETURNING id, username, email, display_name, password_hash, role, created_at
        "#,
    )
    .bind(user.id)
    .bind(&new_display)
    .bind(&new_email)
    .fetch_one(&state.pool)
    .await?;
    state.invalidate_user_cache(user.id);
    Ok(Json(public_user(&updated)))
}

pub async fn change_my_password(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppJson(body): AppJson<PasswordChangeRequest>,
) -> Result<StatusCode, ApiError> {
    if body.new_password.len() < 8 || body.new_password.len() > 128 {
        return Err(ApiError::bad_request("Password must be 8..128 characters"));
    }
    let pw = body.new_password;
    let hash = tokio::task::spawn_blocking(move || hash_password(&pw))
        .await
        .map_err(|_| ApiError::internal("password hashing failed"))?
        .map_err(|_| ApiError::internal("password hashing failed"))?;
    sqlx::query("UPDATE users SET password_hash = $1 WHERE id = $2")
        .bind(&hash)
        .bind(user.id)
        .execute(&state.pool)
        .await?;
    state.invalidate_user_cache(user.id);
    Ok(StatusCode::NO_CONTENT)
}
