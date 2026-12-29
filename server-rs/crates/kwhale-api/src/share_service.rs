//! Share links service: canonical short links with sliding TTL, platform links & redirect allowlist.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use axum::http::{HeaderMap, Uri};
use chrono::{DateTime, NaiveDate, Utc};
use kwhale_core::config::Settings;
use kwhale_media::images::{ImageService, PLACEHOLDER_ID};
use regex::Regex;
use serde_json::Value;
use sqlx::{PgPool, Row as _};
use url::Url;
use uuid::Uuid;

pub const PLATFORM_ORDER: &[&str] = &[
    "yandex",
    "apple",
    "spotify",
    "ytmusic",
    "youtube",
    "soundcloud",
    "vk",
    "deezer",
    "tidal",
    "qobuz",
    "zvuk",
];

pub fn platform_label(platform: &str) -> &'static str {
    match platform {
        "yandex" => "Яндекс Музыка",
        "apple" => "Apple Music",
        "spotify" => "Spotify",
        "ytmusic" => "YouTube Music",
        "youtube" => "YouTube",
        "soundcloud" => "SoundCloud",
        "vk" => "VK Музыка",
        "deezer" => "Deezer",
        "tidal" => "Tidal",
        "qobuz" => "Qobuz",
        "zvuk" => "Звук",
        _ => "Unknown",
    }
}

pub fn connector_to_platform(connector: &str) -> Option<&'static str> {
    match connector {
        "icm" => Some("apple"),
        "yandex" => Some("yandex"),
        "ytmusic" => Some("ytmusic"),
        "soundcloud" => Some("soundcloud"),
        "vk" => Some("vk"),
        "deezer" => Some("deezer"),
        "tidal" => Some("tidal"),
        "qobuz" => Some("qobuz"),
        "zvuk" => Some("zvuk"),
        _ => None,
    }
}

fn platform_hosts(platform: &str) -> &'static [&'static str] {
    match platform {
        "yandex" => &["music.yandex.ru", "music.yandex.com"],
        "apple" => &["music.apple.com", "itunes.apple.com"],
        "spotify" => &["open.spotify.com"],
        "ytmusic" => &[
            "music.youtube.com",
            "www.youtube.com",
            "youtube.com",
            "youtu.be",
        ],
        "youtube" => &[
            "www.youtube.com",
            "youtube.com",
            "youtu.be",
            "m.youtube.com",
        ],
        "soundcloud" => &["soundcloud.com", "www.soundcloud.com", "m.soundcloud.com"],
        "vk" => &["vk.com", "www.vk.com", "m.vk.com"],
        "deezer" => &["www.deezer.com", "deezer.com", "link.deezer.com"],
        "tidal" => &["tidal.com", "listen.tidal.com"],
        "qobuz" => &["play.qobuz.com", "open.qobuz.com", "www.qobuz.com"],
        "zvuk" => &["zvuk.com", "www.zvuk.com"],
        _ => &[],
    }
}

fn share_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9_-]{4,32}$").expect("valid regex"))
}

fn ytm_track_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9_-]{11}$").expect("valid regex"))
}

fn ytm_album_browse_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(?:MPRE|VL|PL)[A-Za-z0-9_-]+$").expect("valid regex"))
}

fn ytm_album_list_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^OLAK[A-Za-z0-9_-]+$").expect("valid regex"))
}

fn ytm_artist_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^UC[A-Za-z0-9_-]{20,}$").expect("valid regex"))
}

fn vk_owner_pair_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^-?\d+_\d+(?:_[A-Za-z0-9]+)?$").expect("valid regex"))
}

fn vk_artist_slug_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z0-9._-]{2,}$").expect("valid regex"))
}

#[derive(Debug, Clone)]
pub struct ShareEntity {
    pub kind: String,
    pub entity_id: i64,
    pub title: String,
    pub subtitle: Option<String>,
    pub meta: Option<String>,
    pub duration_sec: Option<i32>,
    pub image_id: String,
    pub sources: std::collections::BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct PlatformLink {
    pub platform: String,
    pub label: String,
    pub url: String,
    pub exact: bool,
}

#[derive(Debug, Clone)]
pub struct ShareRecord {
    pub id: String,
    pub kind: String,
    pub entity_id: i64,
    pub title: String,
    pub subtitle: Option<String>,
    pub meta: Option<String>,
    pub duration_sec: Option<i32>,
    pub image_id: String,
    pub platforms: Vec<PlatformLink>,
    pub clicks_total: i64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
}

impl ShareRecord {
    pub fn is_expired(&self) -> bool {
        self.expires_at <= Utc::now()
    }
}

#[derive(Debug)]
pub enum ShareError {
    NotFound,
    Expired,
    Internal(String),
}

pub fn is_valid_share_id(share_id: &str) -> bool {
    share_id_re().is_match(share_id)
}

pub fn new_share_id() -> String {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    const LIMIT: u8 = 252; // 36 * 7 for uniform rejection sampling
    let mut out = String::with_capacity(8);
    while out.len() < 8 {
        for b in *Uuid::new_v4().as_bytes() {
            if b < LIMIT {
                out.push(ALPHABET[(b % 36) as usize] as char);
                if out.len() == 8 {
                    break;
                }
            }
        }
    }
    out
}

pub fn request_origin(headers: &HeaderMap, uri: &Uri) -> String {
    let raw_proto = headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .or_else(|| uri.scheme_str())
        .unwrap_or("https")
        .split(',')
        .next()
        .unwrap_or("https")
        .trim();
    let proto = if raw_proto == "http" || raw_proto == "https" {
        raw_proto
    } else {
        "https"
    };
    let raw_host = headers
        .get("x-forwarded-host")
        .or_else(|| headers.get("host"))
        .and_then(|v| v.to_str().ok())
        .or_else(|| uri.authority().map(|a| a.as_str()))
        .unwrap_or("localhost:19001")
        .split(',')
        .next()
        .unwrap_or("localhost:19001")
        .trim();
    format!("{proto}://{raw_host}")
        .trim_end_matches('/')
        .to_owned()
}

pub fn format_duration(seconds: Option<i32>) -> Option<String> {
    let s = seconds.filter(|&v| v > 0)?;
    let hrs = s / 3600;
    let rem = s % 3600;
    let mins = rem / 60;
    let secs = rem % 60;
    if hrs > 0 {
        Some(format!("{hrs}:{mins:02}:{secs:02}"))
    } else {
        Some(format!("{mins}:{secs:02}"))
    }
}

pub fn ru_plural_owned(n: i64, one: &str, few: &str, many: &str) -> String {
    let n_abs = n.abs();
    let mod100 = n_abs % 100;
    let mod10 = n_abs % 10;
    if (11..=14).contains(&mod100) {
        many.to_owned()
    } else if mod10 == 1 {
        one.to_owned()
    } else if (2..=4).contains(&mod10) {
        few.to_owned()
    } else {
        many.to_owned()
    }
}

pub fn is_safe_redirect_url(platform: &str, raw_url: &str) -> bool {
    let hosts = platform_hosts(platform);
    if hosts.is_empty() || raw_url.is_empty() {
        return false;
    }
    let Ok(parsed) = Url::parse(raw_url) else {
        return false;
    };
    if parsed.scheme() != "https" {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let lower = host.to_ascii_lowercase();
    hosts.contains(&lower.as_str())
}

pub fn deep_link_for(kind: &str, entity_id: i64) -> String {
    format!("kwhale://{kind}/{entity_id}")
}

pub fn android_intent_uri(kind: &str, entity_id: i64, fallback_url: &str) -> String {
    let encoded: String = url::form_urlencoded::byte_serialize(fallback_url.as_bytes()).collect();
    format!(
        "intent://{kind}/{entity_id}#Intent;scheme=kwhale;package=org.dueattendant149.kwhale;S.browser_fallback_url={encoded};end"
    )
}

fn is_synthetic_id(external_id: &str) -> bool {
    let low = external_id.to_ascii_lowercase();
    external_id.is_empty()
        || low.starts_with("local::")
        || low.starts_with("custom_")
        || low.starts_with("album:")
        || low.starts_with("track:")
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

pub fn exact_url_sync(platform: &str, kind: &str, eid: &str) -> Option<String> {
    match platform {
        "yandex" if is_digits(eid) => Some(format!("https://music.yandex.ru/{kind}/{eid}")),
        "apple" if is_digits(eid) => {
            let seg = match kind {
                "track" => "song",
                "album" => "album",
                _ => "artist",
            };
            Some(format!("https://music.apple.com/{seg}/{eid}"))
        }
        "ytmusic" => match kind {
            "track" if ytm_track_re().is_match(eid) => {
                Some(format!("https://music.youtube.com/watch?v={eid}"))
            }
            "album" if ytm_album_browse_re().is_match(eid) => {
                Some(format!("https://music.youtube.com/browse/{eid}"))
            }
            "album" if ytm_album_list_re().is_match(eid) => {
                Some(format!("https://music.youtube.com/playlist?list={eid}"))
            }
            "artist" if ytm_artist_re().is_match(eid) => {
                Some(format!("https://music.youtube.com/channel/{eid}"))
            }
            _ => None,
        },
        "vk" => match kind {
            "track" if vk_owner_pair_re().is_match(eid) => {
                Some(format!("https://vk.com/audio{eid}"))
            }
            "album" if vk_owner_pair_re().is_match(eid) => {
                Some(format!("https://vk.com/music/album/{eid}"))
            }
            "artist" if vk_artist_slug_re().is_match(eid) && !is_digits(eid) => {
                Some(format!("https://vk.com/artist/{eid}"))
            }
            _ => None,
        },
        "deezer" if is_digits(eid) => Some(format!("https://www.deezer.com/{kind}/{eid}")),
        "tidal" if is_digits(eid) => Some(format!("https://tidal.com/browse/{kind}/{eid}")),
        "zvuk" if is_digits(eid) => {
            let sub = match kind {
                "track" => "track",
                "album" => "release",
                _ => "artist",
            };
            Some(format!("https://zvuk.com/{sub}/{eid}"))
        }
        _ => None,
    }
}

fn pct_encode_segment(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn pct_encode_plus(input: &str) -> String {
    url::form_urlencoded::byte_serialize(input.as_bytes()).collect()
}

pub fn search_url(
    platform: &str,
    kind: &str,
    title: &str,
    subtitle: Option<&str>,
) -> Option<String> {
    let mut parts = Vec::new();
    if kind != "artist"
        && let Some(sub) = subtitle.map(str::trim).filter(|s| !s.is_empty())
    {
        parts.push(sub);
    }
    let clean_title = title.trim();
    if !clean_title.is_empty() {
        parts.push(clean_title);
    }
    let q = if parts.len() > 1 {
        parts.join(" — ")
    } else {
        parts.first().copied().unwrap_or(clean_title).to_owned()
    };
    let q_simple = if parts.is_empty() {
        clean_title.to_owned()
    } else {
        parts.join(" ")
    };
    let eq = pct_encode_plus(&q);
    let eq_simple = pct_encode_plus(&q_simple);
    let yandex_types = match kind {
        "album" => "albums",
        "artist" => "artists",
        _ => "tracks",
    };
    let sc_scopes = match kind {
        "album" => "albums",
        "artist" => "people",
        _ => "sounds",
    };
    Some(match platform {
        "yandex" => format!("https://music.yandex.ru/search?text={eq}&type={yandex_types}"),
        "apple" => format!("https://music.apple.com/search?term={eq_simple}"),
        "spotify" => format!(
            "https://open.spotify.com/search/{}",
            pct_encode_segment(&q_simple)
        ),
        "ytmusic" => format!("https://music.youtube.com/search?q={eq}"),
        "youtube" => format!("https://www.youtube.com/results?search_query={eq_simple}"),
        "soundcloud" => format!("https://soundcloud.com/search/{sc_scopes}?q={eq_simple}"),
        "vk" => format!("https://vk.com/audio?q={eq}"),
        "deezer" => format!(
            "https://www.deezer.com/search/{}",
            pct_encode_segment(&q_simple)
        ),
        "tidal" => format!("https://listen.tidal.com/search?q={eq_simple}"),
        "qobuz" => format!("https://play.qobuz.com/search?q={eq_simple}"),
        "zvuk" => format!("https://zvuk.com/search?query={eq_simple}"),
        _ => return None,
    })
}

async fn connected_platforms(pool: &PgPool) -> BTreeSet<String> {
    let rows = sqlx::query(
        "SELECT connector FROM source_accounts WHERE enabled = TRUE AND status = 'connected'",
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    let mut out = BTreeSet::new();
    for r in rows {
        if let Ok(conn) = r.try_get::<String, _>("connector")
            && let Some(plat) = connector_to_platform(&conn.to_ascii_lowercase())
        {
            out.insert(plat.to_owned());
        }
    }
    out
}

pub async fn load_entity(
    pool: &PgPool,
    images: &ImageService,
    kind: &str,
    entity_id: i64,
) -> Result<Option<ShareEntity>, sqlx::Error> {
    match kind {
        "track" => {
            let Some(r) = sqlx::query(
                "SELECT id, title, artists, album, duration_sec, cover_url FROM tracks WHERE id = $1",
            )
            .bind(entity_id)
            .fetch_optional(pool)
            .await?
            else {
                return Ok(None);
            };
            let title: String = r.try_get("title").unwrap_or_default();
            let artists: Vec<String> = r
                .try_get::<Option<Vec<String>>, _>("artists")
                .ok()
                .flatten()
                .unwrap_or_default();
            let subtitle = {
                let joined = artists
                    .iter()
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(", ");
                (!joined.is_empty()).then_some(joined)
            };
            let album: Option<String> = r.try_get("album").ok().flatten();
            let duration_sec: Option<i32> = r.try_get("duration_sec").ok().flatten();
            let cover_url: Option<String> = r.try_get("cover_url").ok().flatten();
            let mut meta_parts = Vec::new();
            if let Some(a) = album.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                meta_parts.push(a.to_owned());
            }
            if let Some(dur) = format_duration(duration_sec) {
                meta_parts.push(dur);
            }
            let src_rows = sqlx::query(
                "SELECT connector, external_id FROM track_sources WHERE track_id = $1 AND available = TRUE",
            )
            .bind(entity_id)
            .fetch_all(pool)
            .await?;
            let mut sources = std::collections::BTreeMap::new();
            for sr in src_rows {
                let conn: String = sr.try_get("connector").unwrap_or_default();
                let eid: String = sr.try_get("external_id").unwrap_or_default();
                let eid = eid.trim();
                if let Some(plat) = connector_to_platform(&conn.to_ascii_lowercase())
                    && !is_synthetic_id(eid)
                {
                    sources
                        .entry(plat.to_owned())
                        .or_insert_with(|| eid.to_owned());
                }
            }
            let image_id = images
                .image_ref(cover_url.as_deref())
                .await
                .unwrap_or_else(|_| PLACEHOLDER_ID.to_owned());
            Ok(Some(ShareEntity {
                kind: "track".to_owned(),
                entity_id,
                title,
                subtitle,
                meta: (!meta_parts.is_empty()).then(|| meta_parts.join(" · ")),
                duration_sec,
                image_id,
                sources,
            }))
        }
        "album" => {
            let Some(r) = sqlx::query(
                r#"
                SELECT a.id, a.title, a.year, a.release_date, a.track_count, a.cover_url,
                       ar.name AS artist_name
                FROM albums a
                JOIN artists ar ON ar.id = a.artist_id
                WHERE a.id = $1
                "#,
            )
            .bind(entity_id)
            .fetch_optional(pool)
            .await?
            else {
                return Ok(None);
            };
            let title: String = r.try_get("title").unwrap_or_default();
            let year: Option<i32> = r.try_get("year").ok().flatten().or_else(|| {
                r.try_get::<Option<NaiveDate>, _>("release_date")
                    .ok()
                    .flatten()
                    .map(|d| chrono::Datelike::year(&d))
            });
            let tcount: i64 = r
                .try_get::<Option<i32>, _>("track_count")
                .ok()
                .flatten()
                .unwrap_or(0) as i64;
            let mut meta_parts = Vec::new();
            if let Some(y) = year.filter(|&v| v > 0) {
                meta_parts.push(y.to_string());
            }
            if tcount > 0 {
                meta_parts.push(format!(
                    "{tcount} {}",
                    ru_plural_owned(tcount, "трек", "трека", "треков")
                ));
            }
            let artist_name: Option<String> = r.try_get("artist_name").ok().flatten();
            let cover_url: Option<String> = r.try_get("cover_url").ok().flatten();
            let src_rows = sqlx::query(
                "SELECT connector, external_id FROM album_sources WHERE album_id = $1 AND available = TRUE",
            )
            .bind(entity_id)
            .fetch_all(pool)
            .await?;
            let mut sources = std::collections::BTreeMap::new();
            for sr in src_rows {
                let conn: String = sr.try_get("connector").unwrap_or_default();
                let eid: String = sr.try_get("external_id").unwrap_or_default();
                let eid = eid.trim();
                if let Some(plat) = connector_to_platform(&conn.to_ascii_lowercase())
                    && !is_synthetic_id(eid)
                {
                    sources
                        .entry(plat.to_owned())
                        .or_insert_with(|| eid.to_owned());
                }
            }
            let image_id = images
                .image_ref(cover_url.as_deref())
                .await
                .unwrap_or_else(|_| PLACEHOLDER_ID.to_owned());
            Ok(Some(ShareEntity {
                kind: "album".to_owned(),
                entity_id,
                title,
                subtitle: artist_name.filter(|s| !s.is_empty()),
                meta: Some(if meta_parts.is_empty() {
                    "Альбом".to_owned()
                } else {
                    meta_parts.join(" · ")
                }),
                duration_sec: None,
                image_id,
                sources,
            }))
        }
        "artist" => {
            let Some(r) = sqlx::query(
                r#"
                SELECT ar.id, ar.name, ar.cover_url, ar.genre,
                       (SELECT COUNT(*) FROM albums a WHERE a.artist_id = ar.id) AS album_count
                FROM artists ar
                WHERE ar.id = $1
                "#,
            )
            .bind(entity_id)
            .fetch_optional(pool)
            .await?
            else {
                return Ok(None);
            };
            let name: String = r.try_get("name").unwrap_or_default();
            let genre: Option<String> = r.try_get("genre").ok().flatten();
            let acount: i64 = r.try_get("album_count").unwrap_or(0);
            let cover_url: Option<String> = r.try_get("cover_url").ok().flatten();
            let mut meta_parts = Vec::new();
            if let Some(g) = genre.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                meta_parts.push(g.to_owned());
            }
            if acount > 0 {
                meta_parts.push(format!(
                    "{acount} {}",
                    ru_plural_owned(acount, "альбом", "альбома", "альбомов")
                ));
            }
            let src_rows = sqlx::query(
                "SELECT connector, external_id FROM artist_sources WHERE artist_id = $1 AND available = TRUE",
            )
            .bind(entity_id)
            .fetch_all(pool)
            .await?;
            let mut sources = std::collections::BTreeMap::new();
            for sr in src_rows {
                let conn: String = sr.try_get("connector").unwrap_or_default();
                let eid: String = sr.try_get("external_id").unwrap_or_default();
                let eid = eid.trim();
                if let Some(plat) = connector_to_platform(&conn.to_ascii_lowercase())
                    && !is_synthetic_id(eid)
                {
                    sources
                        .entry(plat.to_owned())
                        .or_insert_with(|| eid.to_owned());
                }
            }
            let image_id = images
                .image_ref(cover_url.as_deref())
                .await
                .unwrap_or_else(|_| PLACEHOLDER_ID.to_owned());
            Ok(Some(ShareEntity {
                kind: "artist".to_owned(),
                entity_id,
                title: name,
                subtitle: Some("Исполнитель".to_owned()),
                meta: (!meta_parts.is_empty()).then(|| meta_parts.join(" · ")),
                duration_sec: None,
                image_id,
                sources,
            }))
        }
        _ => Ok(None),
    }
}

pub async fn resolve_platform_links(pool: &PgPool, entity: &ShareEntity) -> Vec<PlatformLink> {
    let mut target_set = connected_platforms(pool).await;
    for k in entity.sources.keys() {
        target_set.insert(k.clone());
    }
    if entity.kind == "track" {
        target_set.insert("spotify".to_owned());
        target_set.insert("youtube".to_owned());
    }
    if target_set.is_empty() {
        for p in [
            "yandex",
            "apple",
            "spotify",
            "ytmusic",
            "youtube",
            "soundcloud",
            "vk",
        ] {
            target_set.insert(p.to_owned());
        }
    }

    let mut exact = Vec::new();
    let mut fallback = Vec::new();
    for &plat in PLATFORM_ORDER {
        if !target_set.contains(plat) {
            continue;
        }
        let label = platform_label(plat).to_owned();
        if let Some(eid) = entity.sources.get(plat)
            && let Some(url) = exact_url_sync(plat, &entity.kind, eid)
            && is_safe_redirect_url(plat, &url)
        {
            exact.push(PlatformLink {
                platform: plat.to_owned(),
                label,
                url,
                exact: true,
            });
            continue;
        }
        if let Some(url) = search_url(
            plat,
            &entity.kind,
            &entity.title,
            entity.subtitle.as_deref(),
        ) && is_safe_redirect_url(plat, &url)
        {
            fallback.push(PlatformLink {
                platform: plat.to_owned(),
                label,
                url,
                exact: false,
            });
        }
    }
    exact.extend(fallback);
    exact
}

fn row_to_record(r: &sqlx::postgres::PgRow) -> ShareRecord {
    let links_val = r
        .try_get::<Option<sqlx::types::Json<Value>>, _>("links")
        .ok()
        .flatten()
        .map(|j| j.0)
        .unwrap_or_else(|| Value::Array(Vec::new()));
    let mut platforms = Vec::new();
    for item in links_val.as_array().into_iter().flatten() {
        let Some(plat) = item.get("platform").and_then(Value::as_str) else {
            continue;
        };
        let Some(url) = item.get("url").and_then(Value::as_str) else {
            continue;
        };
        if !is_safe_redirect_url(plat, url) {
            continue;
        }
        platforms.push(PlatformLink {
            platform: plat.to_owned(),
            label: item
                .get("label")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| platform_label(plat).to_owned()),
            url: url.to_owned(),
            exact: item.get("exact").and_then(Value::as_bool).unwrap_or(false),
        });
    }
    ShareRecord {
        id: r.try_get("id").unwrap_or_default(),
        kind: r.try_get("kind").unwrap_or_default(),
        entity_id: r.try_get("entity_id").unwrap_or_default(),
        title: r.try_get("title").unwrap_or_default(),
        subtitle: r.try_get("subtitle").ok().flatten(),
        meta: r.try_get("meta").ok().flatten(),
        duration_sec: r.try_get("duration_sec").ok().flatten(),
        image_id: r
            .try_get::<Option<String>, _>("image_id")
            .ok()
            .flatten()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| PLACEHOLDER_ID.to_owned()),
        platforms,
        clicks_total: r.try_get("clicks_total").unwrap_or(0),
        created_at: r.try_get("created_at").unwrap_or_else(|_| Utc::now()),
        updated_at: r.try_get("updated_at").unwrap_or_else(|_| Utc::now()),
        expires_at: r.try_get("expires_at").unwrap_or_else(|_| Utc::now()),
    }
}

pub async fn create_or_refresh_share(
    pool: &PgPool,
    images: &ImageService,
    settings: &Settings,
    kind: &str,
    entity_id: i64,
    user_id: Option<i32>,
) -> Result<ShareRecord, ShareError> {
    let entity = load_entity(pool, images, kind, entity_id)
        .await
        .map_err(|e| ShareError::Internal(e.to_string()))?
        .ok_or(ShareError::NotFound)?;

    let links = resolve_platform_links(pool, &entity).await;
    let links_json = Value::Array(
        links
            .iter()
            .map(|item| {
                serde_json::json!({
                    "platform": item.platform,
                    "label": item.label,
                    "url": item.url,
                    "exact": item.exact,
                })
            })
            .collect(),
    );
    let ttl_days = settings.share_link_ttl_days.max(1);
    let new_expires_at = Utc::now() + chrono::Duration::days(ttl_days);

    let mut tx = pool
        .begin()
        .await
        .map_err(|e| ShareError::Internal(e.to_string()))?;

    let existing = sqlx::query(
        "SELECT id, expires_at FROM share_links WHERE kind = $1 AND entity_id = $2 FOR UPDATE",
    )
    .bind(kind)
    .bind(entity_id)
    .fetch_optional(&mut *tx)
    .await
    .map_err(|e| ShareError::Internal(e.to_string()))?;

    let row = if let Some(ex) = existing {
        let ex_id: String = ex.try_get("id").unwrap_or_default();
        let ex_exp: DateTime<Utc> = ex.try_get("expires_at").unwrap_or_else(|_| Utc::now());
        if ex_exp > Utc::now() {
            sqlx::query(
                r#"
                UPDATE share_links
                SET title = $2,
                    subtitle = $3,
                    meta = $4,
                    duration_sec = $5,
                    image_id = $6,
                    links = $7,
                    updated_at = NOW(),
                    expires_at = $8
                WHERE id = $1
                RETURNING *
                "#,
            )
            .bind(&ex_id)
            .bind(&entity.title)
            .bind(&entity.subtitle)
            .bind(&entity.meta)
            .bind(entity.duration_sec)
            .bind(&entity.image_id)
            .bind(sqlx::types::Json(&links_json))
            .bind(new_expires_at)
            .fetch_one(&mut *tx)
            .await
            .map_err(|e| ShareError::Internal(e.to_string()))?
        } else {
            sqlx::query("DELETE FROM share_links WHERE id = $1")
                .bind(&ex_id)
                .execute(&mut *tx)
                .await
                .map_err(|e| ShareError::Internal(e.to_string()))?;
            insert_new_share(&mut tx, &entity, user_id, &links_json, new_expires_at).await?
        }
    } else {
        insert_new_share(&mut tx, &entity, user_id, &links_json, new_expires_at).await?
    };

    tx.commit()
        .await
        .map_err(|e| ShareError::Internal(e.to_string()))?;
    Ok(row_to_record(&row))
}

async fn insert_new_share(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    entity: &ShareEntity,
    user_id: Option<i32>,
    links_json: &Value,
    expires_at: DateTime<Utc>,
) -> Result<sqlx::postgres::PgRow, ShareError> {
    let mut sid = new_share_id();
    for _ in 0..5 {
        let clash: Option<i32> = sqlx::query_scalar("SELECT 1 FROM share_links WHERE id = $1")
            .bind(&sid)
            .fetch_optional(&mut **tx)
            .await
            .map_err(|e| ShareError::Internal(e.to_string()))?;
        if clash.is_none() {
            break;
        }
        sid = new_share_id();
    }
    sqlx::query(
        r#"
        INSERT INTO share_links
            (id, kind, entity_id, created_by, title, subtitle, meta, duration_sec,
             image_id, links, clicks_total, created_at, updated_at, expires_at)
        VALUES
            ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, 0, NOW(), NOW(), $11)
        RETURNING *
        "#,
    )
    .bind(&sid)
    .bind(&entity.kind)
    .bind(entity.entity_id)
    .bind(user_id)
    .bind(&entity.title)
    .bind(&entity.subtitle)
    .bind(&entity.meta)
    .bind(entity.duration_sec)
    .bind(&entity.image_id)
    .bind(sqlx::types::Json(links_json))
    .bind(expires_at)
    .fetch_one(&mut **tx)
    .await
    .map_err(|e| ShareError::Internal(e.to_string()))
}

pub async fn get_share(pool: &PgPool, share_id: &str) -> Result<ShareRecord, ShareError> {
    if !is_valid_share_id(share_id) {
        return Err(ShareError::NotFound);
    }
    let row = sqlx::query("SELECT * FROM share_links WHERE id = $1")
        .bind(share_id)
        .fetch_optional(pool)
        .await
        .map_err(|e| ShareError::Internal(e.to_string()))?
        .ok_or(ShareError::NotFound)?;
    let rec = row_to_record(&row);
    if rec.is_expired() {
        return Err(ShareError::Expired);
    }
    Ok(rec)
}

pub async fn record_click(
    pool: &PgPool,
    share_id: &str,
    platform: &str,
) -> Result<String, ShareError> {
    let rec = get_share(pool, share_id).await?;
    let target = rec
        .platforms
        .iter()
        .find(|p| p.platform == platform && is_safe_redirect_url(platform, &p.url))
        .ok_or(ShareError::NotFound)?;
    let url = target.url.clone();

    let mut tx = pool
        .begin()
        .await
        .map_err(|e| ShareError::Internal(e.to_string()))?;
    sqlx::query("UPDATE share_links SET clicks_total = clicks_total + 1 WHERE id = $1")
        .bind(share_id)
        .execute(&mut *tx)
        .await
        .map_err(|e| ShareError::Internal(e.to_string()))?;
    sqlx::query("INSERT INTO share_clicks (share_id, platform) VALUES ($1, $2)")
        .bind(share_id)
        .bind(platform)
        .execute(&mut *tx)
        .await
        .map_err(|e| ShareError::Internal(e.to_string()))?;
    tx.commit()
        .await
        .map_err(|e| ShareError::Internal(e.to_string()))?;
    Ok(url)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_redirect_allowlist_and_blocks_open_redirects() {
        assert!(is_safe_redirect_url(
            "yandex",
            "https://music.yandex.ru/track/123"
        ));
        assert!(!is_safe_redirect_url(
            "yandex",
            "http://music.yandex.ru/track/123"
        ));
        assert!(!is_safe_redirect_url(
            "yandex",
            "https://evil.example/track/1"
        ));
        assert!(!is_safe_redirect_url(
            "evil",
            "https://music.yandex.ru/track/1"
        ));
    }

    #[test]
    fn builds_exact_and_search_platform_urls() {
        assert_eq!(
            exact_url_sync("yandex", "track", "12345").as_deref(),
            Some("https://music.yandex.ru/track/12345")
        );
        assert_eq!(
            exact_url_sync("apple", "track", "999").as_deref(),
            Some("https://music.apple.com/song/999")
        );
        assert_eq!(
            exact_url_sync("ytmusic", "track", "dQw4w9WgXcQ").as_deref(),
            Some("https://music.youtube.com/watch?v=dQw4w9WgXcQ")
        );
        assert!(
            search_url("spotify", "track", "Звёзды", Some("Молчат Дома"))
                .unwrap()
                .starts_with("https://open.spotify.com/search/")
        );
    }

    #[test]
    fn formats_origin_duration_and_ru_plural() {
        let mut h = HeaderMap::new();
        h.insert("x-forwarded-proto", "https".parse().unwrap());
        h.insert("x-forwarded-host", "music.example.org".parse().unwrap());
        let u: Uri = "/v1/share".parse().unwrap();
        assert_eq!(request_origin(&h, &u), "https://music.example.org");
        assert_eq!(format_duration(Some(230)).as_deref(), Some("3:50"));
        assert_eq!(format_duration(Some(3661)).as_deref(), Some("1:01:01"));
        assert_eq!(ru_plural_owned(1, "трек", "трека", "треков"), "трек");
        assert_eq!(ru_plural_owned(2, "трек", "трека", "треков"), "трека");
        assert_eq!(ru_plural_owned(11, "трек", "трека", "треков"), "треков");
    }
}
