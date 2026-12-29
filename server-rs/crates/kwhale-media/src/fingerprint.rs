//! Fingerprint and tag resolution for uploaded audio files.
//!
//! Priority: user hints > existing embedded tags (`lofty`) > optional external
//! `shazamio` CLI helper > optional `fpcalc` + AcoustID lookup.

use std::path::Path;
use std::time::Duration;

use lofty::file::{AudioFile as _, TaggedFileExt as _};
use lofty::probe::Probe;
use lofty::tag::{Accessor as _, ItemKey};
use serde::Deserialize;
use tokio::process::Command;

const ACOUSTID_URL: &str = "https://api.acoustid.org/v2/lookup";

#[derive(Debug, Clone, Default)]
pub struct UploadHint {
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct ResolvedMeta {
    pub title: Option<String>,
    pub artist: Option<String>,
    pub artists: Vec<String>,
    pub album_artist: Option<String>,
    pub album: Option<String>,
    pub track_number: Option<i32>,
    pub year: Option<i32>,
    pub genre: Option<String>,
    pub isrc: Option<String>,
    pub duration_sec: Option<i32>,
    pub cover_url: Option<String>,
}

/// Read embedded metadata and duration from an audio file using `lofty`.
pub fn read_existing_tags(path: &Path) -> ResolvedMeta {
    let Ok(probe) = Probe::open(path) else {
        return ResolvedMeta::default();
    };
    let Ok(tagged) = probe.read() else {
        return ResolvedMeta::default();
    };
    let dur = tagged.properties().duration().as_secs();
    let duration_sec = if dur > 0 { Some(dur as i32) } else { None };
    let Some(tag) = tagged.primary_tag().or_else(|| tagged.first_tag()) else {
        return ResolvedMeta {
            duration_sec,
            ..Default::default()
        };
    };

    let raw_artists: Vec<String> = tag
        .get_strings(&ItemKey::TrackArtist)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    let artist = if raw_artists.len() > 1 {
        Some(raw_artists.join(", "))
    } else {
        tag.artist()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    let year = tag.year().map(|y| y as i32).or_else(|| {
        tag.get_string(&ItemKey::RecordingDate)
            .and_then(|d| d.get(..4))
            .and_then(|y| y.parse::<i32>().ok())
    });

    ResolvedMeta {
        title: tag
            .title()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty()),
        artist,
        artists: raw_artists,
        album_artist: tag
            .get_string(&ItemKey::AlbumArtist)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        album: tag
            .album()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty()),
        track_number: tag.track().map(|n| n as i32).filter(|&n| n > 0),
        year,
        genre: tag
            .genre()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty()),
        isrc: tag
            .get_string(&ItemKey::Isrc)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        duration_sec,
        cover_url: None,
    }
}

/// Resolve canonical metadata for a manual upload; returns `None` when title/artist remain unknown.
pub async fn resolve(
    filepath: &Path,
    hint: Option<&UploadHint>,
    acoustid_key: Option<&str>,
    http: &reqwest::Client,
) -> Option<ResolvedMeta> {
    let path_owned = filepath.to_path_buf();
    let mut meta = tokio::task::spawn_blocking(move || read_existing_tags(&path_owned))
        .await
        .unwrap_or_default();

    if let Some(h) = hint {
        if let Some(t) = h.title.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            meta.title = Some(t.to_owned());
        }
        if let Some(a) = h.artist.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            meta.artist = Some(a.to_owned());
        }
        if let Some(al) = h.album.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            meta.album = Some(al.to_owned());
        }
    }

    if has_title_and_artist(&meta) {
        return Some(meta);
    }

    if let Some(shazam) = shazam_cli_lookup(filepath).await {
        merge_missing(&mut meta, shazam);
        if has_title_and_artist(&meta) {
            return Some(meta);
        }
    }

    if let Some(key) = acoustid_key.filter(|s| !s.trim().is_empty())
        && let Some(acoustid) = acoustid_lookup(filepath, meta.duration_sec, key, http).await
    {
        merge_missing(&mut meta, acoustid);
        if has_title_and_artist(&meta) {
            return Some(meta);
        }
    }

    has_title_and_artist(&meta).then_some(meta)
}

fn has_title_and_artist(meta: &ResolvedMeta) -> bool {
    meta.title.as_deref().is_some_and(|s| !s.trim().is_empty())
        && meta.artist.as_deref().is_some_and(|s| !s.trim().is_empty())
}

fn merge_missing(dst: &mut ResolvedMeta, src: ResolvedMeta) {
    if dst.title.is_none() {
        dst.title = src.title;
    }
    if dst.artist.is_none() {
        dst.artist = src.artist;
    }
    if dst.artists.is_empty() {
        dst.artists = src.artists;
    }
    if dst.album_artist.is_none() {
        dst.album_artist = src.album_artist;
    }
    if dst.album.is_none() {
        dst.album = src.album;
    }
    if dst.year.is_none() {
        dst.year = src.year;
    }
    if dst.genre.is_none() {
        dst.genre = src.genre;
    }
    if dst.isrc.is_none() {
        dst.isrc = src.isrc;
    }
    if dst.duration_sec.is_none() {
        dst.duration_sec = src.duration_sec;
    }
    if dst.cover_url.is_none() {
        dst.cover_url = src.cover_url;
    }
}

#[derive(Debug, Clone, Default)]
pub struct AudioIdResult {
    pub meta: ResolvedMeta,
    /// `"high"`, `"medium"`, `"low"`, or `"none"`.
    pub confidence: &'static str,
    /// `"shazam+acoustid"`, `"shazam"`, `"acoustid"`, or `"none"`.
    pub source: &'static str,
}

/// Always run Shazam + AcoustID audio fingerprinting (even when embedded tags exist),
/// cross-checking both signals for `wrong_metadata` auto-identification.
pub async fn identify_audio(
    filepath: &Path,
    expected_duration_sec: Option<i32>,
    acoustid_key: Option<&str>,
    http: &reqwest::Client,
) -> AudioIdResult {
    let shazam = shazam_cli_lookup(filepath).await;
    let acoustid = match acoustid_key.filter(|s| !s.trim().is_empty()) {
        Some(key) => acoustid_lookup(filepath, expected_duration_sec, key, http).await,
        None => None,
    };

    match (shazam, acoustid) {
        (Some(mut sh), Some(ac)) => {
            let titles_agree = match (&sh.title, &ac.title) {
                (Some(a), Some(b)) => {
                    let al = a.trim().to_lowercase();
                    let bl = b.trim().to_lowercase();
                    al == bl || al.contains(&bl) || bl.contains(&al)
                }
                _ => false,
            };
            let isrc_present = sh.isrc.is_some();
            merge_missing(&mut sh, ac);
            let conf = if titles_agree || isrc_present {
                "high"
            } else {
                "medium"
            };
            AudioIdResult {
                meta: sh,
                confidence: conf,
                source: "shazam+acoustid",
            }
        }
        (Some(sh), None) => {
            let conf = if sh.isrc.is_some() && has_title_and_artist(&sh) {
                "high"
            } else if has_title_and_artist(&sh) {
                "medium"
            } else {
                "low"
            };
            AudioIdResult {
                meta: sh,
                confidence: conf,
                source: "shazam",
            }
        }
        (None, Some(ac)) => AudioIdResult {
            confidence: if has_title_and_artist(&ac) {
                "medium"
            } else {
                "low"
            },
            meta: ac,
            source: "acoustid",
        },
        (None, None) => AudioIdResult {
            meta: ResolvedMeta::default(),
            confidence: "none",
            source: "none",
        },
    }
}

/// Optional external `kwhale-shazam` CLI helper (`KWHALE_SHAZAM_BIN` / `SHAZAMIO_BIN`).
async fn shazam_cli_lookup(filepath: &Path) -> Option<ResolvedMeta> {
    let bin = std::env::var("KWHALE_SHAZAM_BIN")
        .or_else(|_| std::env::var("SHAZAMIO_BIN"))
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "kwhale-shazam".to_owned());
    let mut cmd = Command::new(&bin);
    cmd.arg(filepath)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let output = match tokio::time::timeout(Duration::from_secs(25), cmd.output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => {
            tracing::warn!(bin = %bin, error = %e, "kwhale-shazam exec failed");
            return None;
        }
        Err(_) => {
            tracing::warn!(bin = %bin, "kwhale-shazam timed out after 25s");
            return None;
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail = kwhale_core::text::tail_chars(stderr.trim(), 240);
        if output.status.code() != Some(3) {
            tracing::warn!(code = ?output.status.code(), stderr = %tail, "kwhale-shazam failed");
        }
        return None;
    }
    #[derive(Deserialize)]
    struct ShazamOut {
        title: Option<String>,
        artist: Option<String>,
        #[serde(default)]
        artists: Vec<String>,
        album: Option<String>,
        year: Option<i32>,
        genre: Option<String>,
        isrc: Option<String>,
        cover_url: Option<String>,
        duration_sec: Option<i32>,
    }
    let parsed: ShazamOut = serde_json::from_slice(&output.stdout).ok()?;
    let artists = if !parsed.artists.is_empty() {
        parsed.artists
    } else if let Some(ref a) = parsed.artist {
        kwhale_core::normalize::split_artists_strict(a)
    } else {
        Vec::new()
    };
    Some(ResolvedMeta {
        title: parsed.title,
        artist: parsed.artist,
        artists,
        album: parsed.album,
        year: parsed.year,
        genre: parsed.genre,
        isrc: parsed.isrc.filter(|s| !s.trim().is_empty()),
        cover_url: parsed.cover_url,
        duration_sec: parsed.duration_sec,
        ..Default::default()
    })
}

async fn acoustid_lookup(
    filepath: &Path,
    expected_duration_sec: Option<i32>,
    client_key: &str,
    http: &reqwest::Client,
) -> Option<ResolvedMeta> {
    let mut fp_cmd = Command::new("fpcalc");
    fp_cmd
        .arg("-json")
        .arg(filepath)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let output = match tokio::time::timeout(Duration::from_secs(20), fp_cmd.output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => {
            tracing::warn!(error = %e, "fpcalc exec failed");
            return None;
        }
        Err(_) => {
            tracing::warn!("fpcalc timed out after 20s");
            return None;
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        tracing::warn!(
            code = ?output.status.code(),
            stderr = %kwhale_core::text::tail_chars(stderr.trim(), 200),
            "fpcalc failed"
        );
        return None;
    }
    #[derive(Deserialize)]
    struct FpCalcOut {
        duration: Option<f64>,
        fingerprint: Option<String>,
    }
    let fp: FpCalcOut = serde_json::from_slice(&output.stdout).ok()?;
    let duration = fp.duration? as i64;
    let fingerprint = fp.fingerprint?;
    if duration <= 0 || fingerprint.is_empty() {
        return None;
    }

    let mut json_opt: Option<serde_json::Value> = None;
    for attempt in 0..2 {
        match http
            .get(ACOUSTID_URL)
            .timeout(Duration::from_secs(12))
            .query(&[
                ("client", client_key),
                ("duration", &duration.to_string()),
                ("fingerprint", &fingerprint),
                ("meta", "recordings releasegroups releases"),
            ])
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(v) = resp.json::<serde_json::Value>().await {
                    json_opt = Some(v);
                    break;
                }
            }
            Ok(resp) => {
                tracing::warn!(status = %resp.status(), attempt, "acoustid HTTP error");
            }
            Err(e) => {
                tracing::warn!(error = %e.without_url(), attempt, "acoustid request failed");
            }
        }
        if attempt == 0 {
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
    }

    let json = json_opt?;
    let results = json.get("results")?.as_array()?;
    let target_dur = expected_duration_sec
        .map(|d| d as f64)
        .unwrap_or(duration as f64);

    for hit in results {
        let score = hit
            .get("score")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        if score < 0.70 {
            continue;
        }
        let Some(recs) = hit.get("recordings").and_then(serde_json::Value::as_array) else {
            continue;
        };
        for rec in recs {
            let Some(title) = rec.get("title").and_then(serde_json::Value::as_str) else {
                continue;
            };
            if let Some(rec_dur) = rec.get("duration").and_then(serde_json::Value::as_f64)
                && rec_dur > 0.0
                && target_dur > 0.0
                && (rec_dur - target_dur).abs() > 5.0
            {
                continue;
            }
            let artists: Vec<String> = rec
                .get("artists")
                .and_then(serde_json::Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|a| a.get("name").and_then(serde_json::Value::as_str))
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect();
            if artists.is_empty() {
                continue;
            }
            let album = rec
                .get("releasegroups")
                .and_then(serde_json::Value::as_array)
                .and_then(|a| a.first())
                .and_then(|rg| rg.get("title"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            let year = rec
                .get("releases")
                .and_then(serde_json::Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|rel| {
                    rel.get("date")
                        .and_then(|d| d.get("year"))
                        .and_then(serde_json::Value::as_i64)
                })
                .map(|y| y as i32)
                .filter(|&y| (1900..=2100).contains(&y))
                .min();
            let artist_joined = artists.join(", ");
            return Some(ResolvedMeta {
                title: Some(title.trim().to_owned()),
                artist: Some(artist_joined),
                artists,
                album,
                year,
                duration_sec: Some(duration as i32),
                ..Default::default()
            });
        }
    }
    None
}
