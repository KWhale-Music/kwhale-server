//! Server-wide source accounts (AES-256-GCM encrypted credentials) and metadata priority.

use std::collections::BTreeSet;
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

use kwhale_core::config::Settings;
use kwhale_core::secrets::{decrypt_text, encrypt_text};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::{PgPool, Row as _};

pub const S_CONNECTED: &str = "connected";
pub const S_EXPIRED: &str = "expired";
pub const S_ERROR: &str = "error";
pub const S_DISABLED: &str = "disabled";

pub const NO_LOGIN: &[&str] = &["soundcloud", "ytmusic"];

pub const DEFAULT_METADATA_ORDER: &[&str] = &[
    "icm",
    "yandex",
    "qobuz",
    "tidal",
    "deezer",
    "zvuk",
    "vk",
    "ytmusic",
    "soundcloud",
];

#[derive(Debug, Clone, Serialize)]
pub struct SourceSpec {
    pub name: &'static str,
    pub label: &'static str,
    pub auth: &'static str,
    pub fields: &'static [&'static str],
    pub optional_fields: &'static [&'static str],
    pub alt_fields: &'static [&'static str],
    pub env_keys: &'static [&'static str],
    pub playback: &'static str,
    pub help: &'static str,
}

pub const SOURCE_SPECS: &[SourceSpec] = &[
    SourceSpec {
        name: "icm",
        label: "ICM (Apple Music)",
        auth: "token",
        fields: &[],
        optional_fields: &["partner_key"],
        alt_fields: &[],
        env_keys: &["ICM_PARTNER_KEY"],
        playback: "MP3 320 / AAC; метаданные, альбомы и точные даты релиза",
        help: "partner-ключ ICM из админки или .env (ICM_PARTNER_KEY)",
    },
    SourceSpec {
        name: "yandex",
        label: "Яндекс Музыка",
        auth: "token",
        fields: &[],
        optional_fields: &["token"],
        alt_fields: &[],
        env_keys: &["YANDEX_MUSIC_TOKEN"],
        playback: "FLAC / MP3 320 с подпиской Плюс",
        help: "OAuth-токен из админки или .env (YANDEX_MUSIC_TOKEN)",
    },
    SourceSpec {
        name: "soundcloud",
        label: "SoundCloud",
        auth: "env",
        fields: &[],
        optional_fields: &[],
        alt_fields: &[],
        env_keys: &["SOUNDCLOUD_CLIENT_ID"],
        playback: "стримы Go+/обычные (MP3/Opus/AAC) + yt-dlp fallback",
        help: "работает автоматически (авто-скрапинг client_id + yt-dlp fallback)",
    },
    SourceSpec {
        name: "ytmusic",
        label: "YouTube Music",
        auth: "env",
        fields: &[],
        optional_fields: &[],
        alt_fields: &[],
        env_keys: &[],
        playback: "поиск InnerTube + поток через yt-dlp (M4A/Opus)",
        help: "поиск InnerTube + поток через yt-dlp, ключи не нужны",
    },
    SourceSpec {
        name: "deezer",
        label: "Deezer",
        auth: "cookie",
        fields: &["arl"],
        optional_fields: &[],
        alt_fields: &[],
        env_keys: &[],
        playback: "MP3 320 — бесплатно; FLAC — подписка Hi-Fi",
        help: "вставьте cookie arl — остальное сервер получит сам",
    },
    SourceSpec {
        name: "zvuk",
        label: "Звук (SberZvuk)",
        auth: "password",
        fields: &["email", "password"],
        optional_fields: &[],
        alt_fields: &["token"],
        env_keys: &[],
        playback: "каталог по подписке; поиск доступен всем",
        help: "логин email/пароль или вставьте токен",
    },
    SourceSpec {
        name: "vk",
        label: "ВКонтакте",
        auth: "token",
        fields: &[],
        optional_fields: &["token", "cookies"],
        alt_fields: &[],
        env_keys: &[],
        playback: "поиск каталога (артисты, альбомы, треки) + HLS/MP3 стрим",
        help: "1 клик через расширение KWhale VK Sync",
    },
    SourceSpec {
        name: "qobuz",
        label: "Qobuz",
        auth: "token",
        fields: &["token"],
        optional_fields: &["app_id", "app_secret"],
        alt_fields: &[],
        env_keys: &[],
        playback: "стриминг — только с подпиской (иначе каталог и поиск)",
        help: "без подписки доступны поиск и метаданные (ISRC)",
    },
    SourceSpec {
        name: "tidal",
        label: "Tidal",
        auth: "token",
        fields: &["refresh_token"],
        optional_fields: &["license_country"],
        alt_fields: &[],
        env_keys: &[],
        playback: "стриминг — только Premium (иначе каталог и поиск)",
        help: "без Premium доступны поиск и метаданные (ISRC)",
    },
];

pub fn find_spec(name: &str) -> Option<&'static SourceSpec> {
    SOURCE_SPECS.iter().find(|s| s.name == name)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceAccount {
    pub connector: String,
    pub kind: String,
    pub payload: Value,
    pub profile: Value,
    pub status: String,
    pub enabled: bool,
}

impl SourceAccount {
    pub fn redacted(&self) -> Value {
        let has_payload = self.payload.as_object().is_some_and(|m| !m.is_empty());
        json!({
            "connector": self.connector,
            "kind": self.kind,
            "status": self.status,
            "enabled": self.enabled,
            "profile": self.profile,
            "has_payload": has_payload,
        })
    }
}

pub async fn get_account(
    pool: &PgPool,
    settings: &Settings,
    connector: &str,
) -> Result<Option<SourceAccount>, sqlx::Error> {
    let row = sqlx::query("SELECT * FROM source_accounts WHERE connector = $1")
        .bind(connector)
        .fetch_optional(pool)
        .await?;
    Ok(row.map(|r| row_to_account(r, settings.enc_key_material())))
}

/// Return the decrypted credential JSON object for `connector`, if present.
pub async fn get_payload(
    pool: &PgPool,
    settings: &Settings,
    connector: &str,
) -> Result<Option<serde_json::Map<String, Value>>, sqlx::Error> {
    Ok(get_account(pool, settings, connector)
        .await?
        .and_then(|acc| acc.payload.as_object().cloned()))
}

/// Merge `updates` into the decrypted `source_accounts.payload_enc` JSON object.
pub async fn update_payload(
    pool: &PgPool,
    settings: &Settings,
    connector: &str,
    updates: &serde_json::Map<String, Value>,
) -> Result<(), String> {
    let existing = get_payload(pool, settings, connector)
        .await
        .map_err(|e| e.to_string())?;
    let Some(mut merged) = existing else {
        tracing::debug!(%connector, "update_payload skipped: source_accounts row missing");
        return Ok(());
    };
    for (k, v) in updates {
        if !v.is_null() {
            merged.insert(k.clone(), v.clone());
        }
    }
    let plain = serde_json::to_string(&Value::Object(merged)).map_err(|e| e.to_string())?;
    let enc = encrypt_text(settings.enc_key_material(), &plain).map_err(|e| e.to_string())?;
    sqlx::query(
        "UPDATE source_accounts SET payload_enc = $2, updated_at = NOW() WHERE connector = $1",
    )
    .bind(connector)
    .bind(&enc)
    .execute(pool)
    .await
    .map_err(|e| e.to_string())?;
    Ok(())
}

fn row_to_account(r: sqlx::postgres::PgRow, key_material: &str) -> SourceAccount {
    let connector: String = r.try_get("connector").unwrap_or_default();
    let payload_enc: Option<String> = r.try_get("payload_enc").ok().flatten();
    let payload = payload_enc
        .as_deref()
        .filter(|s| !s.is_empty())
        .and_then(|blob| match decrypt_text(key_material, blob) {
            Ok(plain) => serde_json::from_str(&plain).ok(),
            Err(e) => {
                tracing::error!(%connector, error = %e, "source_accounts payload decrypt failed");
                None
            }
        })
        .unwrap_or_else(|| json!({}));
    let profile = r
        .try_get::<Option<sqlx::types::Json<Value>>, _>("profile")
        .ok()
        .flatten()
        .map(|p| p.0)
        .unwrap_or_else(|| json!({}));
    SourceAccount {
        connector,
        kind: r
            .try_get::<Option<String>, _>("kind")
            .ok()
            .flatten()
            .unwrap_or_else(|| "account".to_owned()),
        payload,
        profile,
        status: r
            .try_get::<Option<String>, _>("status")
            .ok()
            .flatten()
            .unwrap_or_else(|| S_CONNECTED.to_owned()),
        enabled: r.try_get("enabled").unwrap_or(true),
    }
}

pub async fn save_account(
    pool: &PgPool,
    settings: &Settings,
    connector: &str,
    payload: &Value,
    profile: &Value,
    status: &str,
) -> Result<(), String> {
    let payload_is_empty = payload.is_null()
        || payload.as_object().is_some_and(|m| {
            m.is_empty()
                || m.values()
                    .all(|v| v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty()))
        });
    let merged_payload = if payload_is_empty {
        match get_payload(pool, settings, connector)
            .await
            .map_err(|e| e.to_string())?
        {
            Some(existing) if !existing.is_empty() => Value::Object(existing),
            _ => payload.clone(),
        }
    } else {
        payload.clone()
    };
    let plain = serde_json::to_string(&merged_payload).map_err(|e| e.to_string())?;
    let enc = encrypt_text(settings.enc_key_material(), &plain).map_err(|e| e.to_string())?;
    let kind = find_spec(connector)
        .filter(|s| s.auth == "env")
        .map(|_| "env")
        .unwrap_or("account");
    sqlx::query(
        r#"
        INSERT INTO source_accounts (connector, kind, payload_enc, profile, status, enabled, updated_at)
        VALUES ($1, $2, $3, $4, $5, TRUE, NOW())
        ON CONFLICT (connector) DO UPDATE
        SET payload_enc = EXCLUDED.payload_enc,
            profile = EXCLUDED.profile,
            status = EXCLUDED.status,
            enabled = TRUE,
            updated_at = NOW()
        "#,
    )
    .bind(connector)
    .bind(kind)
    .bind(&enc)
    .bind(sqlx::types::Json(profile))
    .bind(status)
    .execute(pool)
    .await
    .map_err(|e| e.to_string())?;
    Ok(())
}

pub async fn set_profile(
    pool: &PgPool,
    connector: &str,
    profile: &Value,
    status: &str,
) -> Result<(), sqlx::Error> {
    sqlx::query(
        r#"
        UPDATE source_accounts
        SET profile = $2, status = $3, updated_at = NOW()
        WHERE connector = $1
        "#,
    )
    .bind(connector)
    .bind(sqlx::types::Json(profile))
    .bind(status)
    .execute(pool)
    .await?;
    Ok(())
}

pub async fn set_enabled(pool: &PgPool, connector: &str, enabled: bool) -> Result<(), sqlx::Error> {
    let status = if enabled { S_CONNECTED } else { S_DISABLED };
    sqlx::query(
        r#"
        INSERT INTO source_accounts (connector, kind, status, enabled, updated_at)
        VALUES ($1, 'account', $2, $3, NOW())
        ON CONFLICT (connector) DO UPDATE
        SET enabled = EXCLUDED.enabled, updated_at = NOW()
        "#,
    )
    .bind(connector)
    .bind(status)
    .bind(enabled)
    .execute(pool)
    .await?;
    Ok(())
}

pub async fn disconnect(pool: &PgPool, connector: &str) -> Result<(), sqlx::Error> {
    sqlx::query("DELETE FROM source_accounts WHERE connector = $1")
        .bind(connector)
        .execute(pool)
        .await?;
    Ok(())
}

pub async fn enabled_connectors(pool: &PgPool) -> Result<BTreeSet<String>, sqlx::Error> {
    enabled_connectors_with_settings(pool, None, &[]).await
}

pub async fn enabled_connectors_with_settings(
    pool: &PgPool,
    settings: Option<&Settings>,
    extra_names: &[String],
) -> Result<BTreeSet<String>, sqlx::Error> {
    let rows = sqlx::query("SELECT connector, enabled FROM source_accounts")
        .fetch_all(pool)
        .await?;
    let mut disabled = BTreeSet::new();
    let mut enabled = BTreeSet::new();
    for r in rows {
        let name: String = r
            .try_get::<String, _>("connector")
            .unwrap_or_default()
            .to_ascii_lowercase();
        let on: bool = r.try_get("enabled").unwrap_or(true);
        if on {
            enabled.insert(name);
        } else {
            disabled.insert(name);
        }
    }
    for &nl in NO_LOGIN {
        if !disabled.contains(nl) {
            enabled.insert(nl.to_owned());
        }
    }
    if let Some(s) = settings {
        if !s.icm_partner_key.trim().is_empty() && !disabled.contains("icm") {
            enabled.insert("icm".to_owned());
        }
        if !s.yandex_token.trim().is_empty() && !disabled.contains("yandex") {
            enabled.insert("yandex".to_owned());
        }
    }
    for raw in extra_names {
        let name = raw.trim().to_ascii_lowercase();
        if !name.is_empty() && !disabled.contains(&name) {
            enabled.insert(name);
        }
    }
    Ok(enabled)
}

pub async fn admin_view(pool: &PgPool, settings: &Settings) -> Result<Vec<Value>, sqlx::Error> {
    let rows = sqlx::query("SELECT * FROM source_accounts")
        .fetch_all(pool)
        .await?;
    let mut by_name = std::collections::HashMap::new();
    for r in rows {
        let acc = row_to_account(r, settings.enc_key_material());
        by_name.insert(acc.connector.clone(), acc);
    }
    let mut items = Vec::with_capacity(SOURCE_SPECS.len());
    for spec in SOURCE_SPECS {
        let acc = by_name.get(spec.name);
        let env_configured = spec.env_keys.iter().any(|k| match *k {
            "ICM_PARTNER_KEY" => !settings.icm_partner_key.trim().is_empty(),
            "YANDEX_MUSIC_TOKEN" => !settings.yandex_token.trim().is_empty(),
            _ => std::env::var(k).is_ok_and(|v| !v.trim().is_empty()),
        });
        let enabled = acc.map(|a| a.enabled).unwrap_or(true);
        let status = if !enabled {
            S_DISABLED.to_owned()
        } else if let Some(a) = acc {
            a.status.clone()
        } else if NO_LOGIN.contains(&spec.name) || env_configured {
            S_CONNECTED.to_owned()
        } else {
            "disconnected".to_owned()
        };
        let connected = enabled && status == S_CONNECTED;
        let available = connected || (enabled && (NO_LOGIN.contains(&spec.name) || env_configured));
        let effective_proxy = if !settings.proxy_enabled {
            String::new()
        } else if let Some(ov) = settings.source_proxies.get(spec.name) {
            if matches!(
                ov.to_ascii_lowercase().as_str(),
                "direct" | "none" | "off" | "false" | "0"
            ) {
                String::new()
            } else {
                ov.clone()
            }
        } else if matches!(spec.name, "yandex" | "vk" | "zvuk" | "icm" | "local") {
            String::new()
        } else if !settings.source_proxy_default.is_empty() {
            settings.source_proxy_default.clone()
        } else {
            settings.vpn_proxy.clone()
        };
        let profile = acc.map(|a| a.profile.clone()).unwrap_or_else(|| json!({}));
        items.push(json!({
            "name": spec.name,
            "label": spec.label,
            "auth": spec.auth,
            "fields": spec.fields,
            "optionalFields": spec.optional_fields,
            "altFields": spec.alt_fields,
            "envKeys": spec.env_keys,
            "playback": spec.playback,
            "help": spec.help,
            "fieldHelp": spec.help,
            "instructions": spec.help,
            "status": status,
            "enabled": enabled,
            "disabled": !enabled,
            "connected": connected,
            "available": available,
            "profile": profile,
            "envConfigured": env_configured,
            "envReady": env_configured,
            "effectiveProxy": kwhale_core::config::safe_url(&effective_proxy),
        }));
    }
    Ok(items)
}

// ── Metadata Priority (60s TTL cache) ──────────────────────────────────────

const PRIORITY_TTL: Duration = Duration::from_secs(60);

type PriorityCache = RwLock<Option<(Instant, Vec<String>)>>;

fn priority_cache() -> &'static PriorityCache {
    static CACHE: OnceLock<PriorityCache> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(None))
}

pub async fn metadata_order(pool: &PgPool) -> Vec<String> {
    if let Ok(guard) = priority_cache().read()
        && let Some((ts, ref list)) = *guard
        && ts.elapsed() < PRIORITY_TTL
    {
        return list.clone();
    }
    let rows =
        sqlx::query("SELECT connector FROM source_metadata_priority ORDER BY priority, connector")
            .fetch_all(pool)
            .await
            .unwrap_or_default();
    let order: Vec<String> = if rows.is_empty() {
        DEFAULT_METADATA_ORDER
            .iter()
            .map(|s| (*s).to_owned())
            .collect()
    } else {
        rows.into_iter()
            .filter_map(|r| r.try_get::<String, _>("connector").ok())
            .collect()
    };
    if let Ok(mut guard) = priority_cache().write() {
        *guard = Some((Instant::now(), order.clone()));
    }
    order
}

pub async fn set_metadata_order(pool: &PgPool, order: &[String]) -> Result<Vec<String>, String> {
    let mut clean = Vec::new();
    for raw in order {
        let name = raw.trim().to_ascii_lowercase();
        if !name.is_empty() && !clean.contains(&name) {
            clean.push(name);
        }
    }
    if clean.is_empty() {
        return Err("order must not be empty".to_owned());
    }
    for (idx, name) in clean.iter().enumerate() {
        sqlx::query(
            r#"
            INSERT INTO source_metadata_priority (connector, priority)
            VALUES ($1, $2)
            ON CONFLICT (connector) DO UPDATE SET priority = EXCLUDED.priority
            "#,
        )
        .bind(name)
        .bind(((idx + 1) * 10) as i32)
        .execute(pool)
        .await
        .map_err(|e| e.to_string())?;
    }
    if let Ok(mut guard) = priority_cache().write() {
        *guard = None;
    }
    Ok(metadata_order(pool).await)
}

pub async fn priority_rows(pool: &PgPool) -> Result<Vec<Value>, sqlx::Error> {
    let rows = sqlx::query(
        "SELECT connector, priority FROM source_metadata_priority ORDER BY priority, connector",
    )
    .fetch_all(pool)
    .await?;
    Ok(rows
        .into_iter()
        .map(|r| {
            json!({
                "connector": r.try_get::<String, _>("connector").unwrap_or_default(),
                "priority": r.try_get::<i32, _>("priority").unwrap_or(100),
            })
        })
        .collect())
}

pub fn search_rank(connector: &str, quality_tier: i32) -> (u8, i32) {
    (if connector == "icm" { 0 } else { 1 }, -quality_tier)
}
