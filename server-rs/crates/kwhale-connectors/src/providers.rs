//! Auxiliary metadata providers: DB lyrics cache (+ LRCLIB fallback) and iTunes cover art.

use std::time::Duration;

use serde_json::Value;
use sqlx::PgPool;

use crate::httpcore::HttpCore;

#[derive(Debug, Clone, Default)]
pub struct LyricsResult {
    pub lyrics: Option<String>,
    pub lrc: Option<String>,
}

/// Fetch lyrics from LRCLIB (best-effort; `lyrics_cache` table is not in frozen `schema.sql`).
pub async fn get_lyrics(
    _pool: &PgPool,
    httpcore: &HttpCore,
    artist: &str,
    title: &str,
    duration_sec: i32,
    album: Option<&str>,
    _track_id: Option<i64>,
) -> Option<LyricsResult> {
    if artist.trim().is_empty() || title.trim().is_empty() {
        return None;
    }

    let client = httpcore.client("providers").await;
    httpcore.throttle("lrclib.net").await;
    let mut req = client
        .get("https://lrclib.net/api/get")
        .timeout(Duration::from_secs(6))
        .query(&[("artist_name", artist), ("track_name", title)]);
    if let Some(alb) = album.filter(|s| !s.is_empty()) {
        req = req.query(&[("album_name", alb)]);
    }
    if duration_sec > 0 {
        req = req.query(&[("duration", &duration_sec.to_string())]);
    }
    let resp = req.send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let json: Value = resp.json().await.ok()?;
    let lyrics = json
        .get("plainLyrics")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let lrc = json
        .get("syncedLyrics")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    if lyrics.is_none() && lrc.is_none() {
        return None;
    }
    Some(LyricsResult { lyrics, lrc })
}

/// Best-effort iTunes Search cover artwork lookup.
pub async fn itunes_cover(
    httpcore: &HttpCore,
    artist: &str,
    title: &str,
    album: Option<&str>,
) -> Option<String> {
    let term = format!("{artist} {title} {}", album.unwrap_or(""))
        .trim()
        .to_owned();
    if term.is_empty() {
        return None;
    }
    let client = httpcore.client("itunes").await;
    httpcore.throttle("itunes.apple.com").await;
    let resp = client
        .get("https://itunes.apple.com/search")
        .timeout(Duration::from_secs(6))
        .query(&[
            ("term", term.as_str()),
            ("media", "music"),
            ("entity", "song"),
            ("limit", "3"),
        ])
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let json: Value = resp.json().await.ok()?;
    let url = json
        .get("results")?
        .as_array()?
        .first()?
        .get("artworkUrl100")?
        .as_str()?;
    Some(url.replace("100x100bb", "1000x1000bb"))
}
