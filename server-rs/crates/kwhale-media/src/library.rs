//! Managed library paths, atomic file finalize, manual upload ingestion, and APK releases.

use std::collections::HashSet;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use kwhale_core::config::Settings;
use kwhale_core::dedup::{normalize_artist, normalize_title};
use kwhale_core::identity::identity_hash;
use kwhale_core::normalize::{flatten_artist_names, split_connector_artists};
use serde_json::Value;
use sha2::{Digest as _, Sha256};
use sqlx::{PgPool, Row as _};
use thiserror::Error;
use uuid::Uuid;

use crate::fingerprint::{self, UploadHint};
use crate::tagging::{Canonical, detect_audio_mime, short_track_hash, write_tags};

pub const AUDIO_EXTS: &[&str] = &[
    ".mp3", ".flac", ".m4a", ".mp4", ".ogg", ".opus", ".wav", ".aac",
];
pub const DEFAULT_INDEX_KINDS: &[(&str, &str)] = &[
    ("dsp", "essentia-2.1b6-v2"),
    ("tags", "tags-v1"),
    ("audio", "dsp-zscore-v2"),
    ("text", "giga-v2-rich"),
];

#[derive(Debug, Error)]
pub enum LibraryError {
    #[error("db error: {0}")]
    Db(#[from] sqlx::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("track {0} not found")]
    TrackNotFound(i64),
    #[error("refusing target outside managed library: {0}")]
    PathEscape(String),
    #[error("audio verify failed: {0}")]
    Verify(String),
    #[error("version error: {0}")]
    Version(String),
}

pub fn is_audio_ext(ext: &str) -> bool {
    let lower = ext.to_ascii_lowercase();
    AUDIO_EXTS.contains(&lower.as_str())
}

pub fn music_dir(settings: &Settings) -> PathBuf {
    let d = settings.music_dir.clone();
    let _ = fs::create_dir_all(&d);
    d
}

pub fn staging_dir(settings: &Settings) -> PathBuf {
    let d = music_dir(settings).join("_incoming");
    let _ = fs::create_dir_all(&d);
    d
}

pub fn dropbox_dir(settings: &Settings) -> PathBuf {
    let d = music_dir(settings).join("_dropbox");
    let _ = fs::create_dir_all(&d);
    d
}

pub fn failed_dir(settings: &Settings) -> PathBuf {
    let d = music_dir(settings).join("_failed");
    let _ = fs::create_dir_all(&d);
    d
}

pub fn releases_dir(settings: &Settings) -> PathBuf {
    let d = settings.data_dir.join("app-releases");
    let _ = fs::create_dir_all(&d);
    d
}

pub fn inbox_dir(settings: &Settings) -> PathBuf {
    let d = releases_dir(settings).join("inbox");
    let _ = fs::create_dir_all(&d);
    d
}

fn move_file_atomic(src: &Path, dst: &Path) -> Result<(), std::io::Error> {
    if let Err(err) = fs::rename(src, dst) {
        if err.raw_os_error() == Some(18) {
            // EXDEV cross-device link fallback
            fs::copy(src, dst)?;
            let _ = fs::remove_file(src);
            return Ok(());
        }
        return Err(err);
    }
    Ok(())
}

fn quarantine(settings: &Settings, src: &Path) {
    let dir = failed_dir(settings);
    let _ = fs::create_dir_all(&dir);
    let Some(name) = src.file_name() else {
        return;
    };
    let dst = dir.join(name);
    if src.is_file() {
        let _ = fs::remove_file(&dst);
        if let Err(e) = move_file_atomic(src, &dst) {
            tracing::error!(error = %e, src = %src.display(), "quarantine move failed");
        }
    }
}

fn collect_existing_files(root: &Path) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file()
                && let Ok(rel) = path.strip_prefix(root)
            {
                out.insert(rel.to_string_lossy().replace('\\', "/").to_lowercase());
            }
        }
    }
    out
}

/// Tag staged audio file from canonical DB metadata, atomically move into `MUSIC_DIR`,
/// upsert local `track_sources` + `track_source_metadata`, and enqueue `index_jobs`.
pub async fn finalize(
    pool: &PgPool,
    settings: &Settings,
    track_id: i64,
    tmp_path: &Path,
    mime: &str,
    cover_bytes: Option<&[u8]>,
    permanent: bool,
) -> Result<PathBuf, LibraryError> {
    let row = sqlx::query(
        r#"
        SELECT title, artists, album, year, track_number, track_total,
               disc_number, disc_total, genre, cover_url, isrc, explicit
        FROM tracks WHERE id = $1
        "#,
    )
    .bind(track_id)
    .fetch_optional(pool)
    .await?
    .ok_or(LibraryError::TrackNotFound(track_id))?;

    let mut canonical = Canonical {
        title: row.try_get("title").unwrap_or_default(),
        artists: row.try_get::<Vec<String>, _>("artists").unwrap_or_default(),
        album: row.try_get("album").ok().flatten(),
        year: row.try_get("year").ok().flatten(),
        track_number: row.try_get("track_number").ok().flatten(),
        track_total: row.try_get("track_total").ok().flatten(),
        disc_number: row.try_get("disc_number").ok().flatten(),
        disc_total: row.try_get("disc_total").ok().flatten(),
        genre: row.try_get("genre").ok().flatten(),
        cover_url: row.try_get("cover_url").ok().flatten(),
        isrc: row.try_get("isrc").ok().flatten(),
        explicit: row.try_get("explicit").ok().flatten(),
        track_id_hash: short_track_hash(track_id),
        ..Default::default()
    };

    let tmp_owned = tmp_path.to_path_buf();
    let canon_clone = canonical.clone();
    let cover_owned = cover_bytes.map(|b| b.to_vec());
    if let Ok(Err(e)) = tokio::task::spawn_blocking(move || {
        write_tags(&tmp_owned, &canon_clone, cover_owned.as_deref())
    })
    .await
    {
        tracing::warn!(track_id, error = %e, "write_tags failed (continuing ingest)");
    }

    let ext = tmp_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "mp3".to_owned());

    let root = music_dir(settings);
    let root_canon = fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
    let root_scan = root.clone();
    let existing = tokio::task::spawn_blocking(move || collect_existing_files(&root_scan))
        .await
        .unwrap_or_default();

    let mut target = root.join(canonical.file_path(&ext, Some(&existing), None));
    if target.exists() {
        let sfx = format!("[{}]", &Uuid::new_v4().simple().to_string()[..8]);
        target = root.join(canonical.file_path(&ext, Some(&existing), Some(&sfx)));
    }
    let parent = target
        .parent()
        .ok_or_else(|| LibraryError::PathEscape(target.to_string_lossy().into_owned()))?;
    fs::create_dir_all(parent)?;
    let parent_canon = fs::canonicalize(parent)?;
    if !parent_canon.starts_with(&root_canon) {
        return Err(LibraryError::PathEscape(
            target.to_string_lossy().into_owned(),
        ));
    }

    move_file_atomic(tmp_path, &target)?;
    let fname = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| format!("{track_id}.{ext}"));
    let ext_id = format!("local::{fname}");
    let target_str = target.to_string_lossy().into_owned();

    sqlx::query(
        r#"
        INSERT INTO track_sources
            (track_id, connector, external_id, quality_tier, mime, file_path, available, permanent, updated_at)
        VALUES ($1, 'local', $2, 100, $3, $4, TRUE, $5, NOW())
        ON CONFLICT (connector, external_id) DO UPDATE
        SET file_path = EXCLUDED.file_path,
            mime = EXCLUDED.mime,
            available = TRUE,
            pending_delete_since = NULL,
            permanent = EXCLUDED.permanent,
            track_id = EXCLUDED.track_id,
            updated_at = NOW()
        "#,
    )
    .bind(track_id)
    .bind(&ext_id)
    .bind(mime)
    .bind(&target_str)
    .bind(permanent)
    .execute(pool)
    .await?;

    canonical.track_id_hash.clear();
    sqlx::query(
        r#"
        INSERT INTO track_source_metadata
            (track_id, connector, external_id, title, artists, album, year,
             track_number, track_total, disc_number, disc_total, genre,
             cover_url, isrc, duration_sec, quality_tier, updated_at)
        VALUES
            ($1, 'local', $2, $3, $4, $5, $6,
             $7, $8, $9, $10, $11, $12, $13, NULL, 100, NOW())
        ON CONFLICT (track_id, connector, external_id) DO UPDATE SET
            title = EXCLUDED.title,
            artists = EXCLUDED.artists,
            album = EXCLUDED.album,
            year = EXCLUDED.year,
            track_number = EXCLUDED.track_number,
            track_total = EXCLUDED.track_total,
            disc_number = EXCLUDED.disc_number,
            disc_total = EXCLUDED.disc_total,
            genre = EXCLUDED.genre,
            cover_url = EXCLUDED.cover_url,
            isrc = EXCLUDED.isrc,
            updated_at = NOW()
        "#,
    )
    .bind(track_id)
    .bind(&ext_id)
    .bind(&canonical.title)
    .bind(&canonical.artists)
    .bind(&canonical.album)
    .bind(canonical.year)
    .bind(canonical.track_number)
    .bind(canonical.track_total)
    .bind(canonical.disc_number)
    .bind(canonical.disc_total)
    .bind(&canonical.genre)
    .bind(&canonical.cover_url)
    .bind(&canonical.isrc)
    .execute(pool)
    .await?;

    for (kind, model_version) in DEFAULT_INDEX_KINDS {
        let _ = sqlx::query(
            r#"
            INSERT INTO index_jobs (track_id, kind, model_version, status, updated_at)
            VALUES ($1, $2, $3, 'pending', NOW())
            ON CONFLICT (track_id, kind, model_version) DO UPDATE
            SET status = 'pending', error = NULL, attempts = 0, updated_at = NOW()
            WHERE index_jobs.status = 'failed'
            "#,
        )
        .bind(track_id)
        .bind(*kind)
        .bind(*model_version)
        .execute(pool)
        .await;
    }

    Ok(target)
}

/// Full manual upload pipeline matching `server/app/services/manual.py`.
/// Returns `Ok(None)` when the file is quarantined to `_failed/`.
pub async fn process_manual_file(
    pool: &PgPool,
    settings: &Settings,
    http: &reqwest::Client,
    src: &Path,
    hint: Option<&UploadHint>,
    user_id: Option<i32>,
) -> Result<Option<i64>, LibraryError> {
    let ext = src
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| format!(".{}", s.to_ascii_lowercase()))
        .unwrap_or_default();
    if !is_audio_ext(&ext) {
        quarantine(settings, src);
        return Ok(None);
    }

    let acoustid = if settings.acoustid_client.is_empty() {
        None
    } else {
        Some(settings.acoustid_client.as_str())
    };
    let Some(meta) = fingerprint::resolve(src, hint, acoustid, http).await else {
        quarantine(settings, src);
        return Ok(None);
    };
    let Some(title) = meta.title.filter(|s| !s.trim().is_empty()) else {
        quarantine(settings, src);
        return Ok(None);
    };
    let Some(artist_str) = meta.artist.filter(|s| !s.trim().is_empty()) else {
        quarantine(settings, src);
        return Ok(None);
    };

    let raw_list = if !meta.artists.is_empty() && hint.and_then(|h| h.artist.as_deref()).is_none() {
        meta.artists
    } else {
        vec![artist_str]
    };
    let mut manual_artists = Vec::new();
    for raw in raw_list {
        let parts = split_connector_artists(Some(&raw));
        if parts.is_empty() {
            let t = raw.trim();
            if !t.is_empty() {
                manual_artists.push(t.to_owned());
            }
        } else {
            manual_artists.extend(parts);
        }
    }
    if manual_artists.is_empty() {
        manual_artists.push("Unknown".to_owned());
    }

    let existing_id =
        match_existing_track(pool, &title, &manual_artists, meta.duration_sec).await?;
    let track_id = if let Some(tid) = existing_id {
        sqlx::query(
            r#"
            UPDATE tracks SET
                album = COALESCE(album, $2),
                year = COALESCE(year, $3),
                track_number = COALESCE(track_number, $4),
                genre = COALESCE(genre, $5),
                cover_url = COALESCE(cover_url, $6),
                last_seen_at = NOW()
            WHERE id = $1
            "#,
        )
        .bind(tid)
        .bind(&meta.album)
        .bind(meta.year)
        .bind(meta.track_number)
        .bind(&meta.genre)
        .bind(&meta.cover_url)
        .execute(pool)
        .await?;
        tid
    } else {
        let ih = identity_hash(Some(&title), &manual_artists);
        let row = sqlx::query(
            r#"
            INSERT INTO tracks
                (title, artists, album, duration_sec, isrc, cover_url, year, track_number, genre, identity_hash, last_seen_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, NOW())
            RETURNING id
            "#,
        )
        .bind(&title)
        .bind(&manual_artists)
        .bind(&meta.album)
        .bind(meta.duration_sec)
        .bind(&meta.isrc)
        .bind(&meta.cover_url)
        .bind(meta.year)
        .bind(meta.track_number)
        .bind(&meta.genre)
        .bind(&ih)
        .fetch_one(pool)
        .await?;
        row.try_get("id")?
    };

    let stage_name = src
        .file_name()
        .map(|n| format!("manual_{}", n.to_string_lossy()))
        .unwrap_or_else(|| format!("manual_{track_id}{ext}"));
    let stage = staging_dir(settings).join(stage_name);
    move_file_atomic(src, &stage)?;

    let mut hdr = [0u8; 64];
    let n = fs::File::open(&stage)
        .and_then(|mut f| f.read(&mut hdr))
        .unwrap_or(0);
    let mime = detect_audio_mime(&stage, &hdr[..n]);

    if let Err(e) = finalize(pool, settings, track_id, &stage, mime, None, true).await {
        quarantine(settings, &stage);
        return Err(e);
    }

    if let Some(uid) = user_id {
        sqlx::query(
            "INSERT INTO favorites (user_id, track_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
        )
        .bind(uid)
        .bind(track_id)
        .execute(pool)
        .await?;
    }

    Ok(Some(track_id))
}

async fn match_existing_track(
    pool: &PgPool,
    title: &str,
    artists: &[String],
    duration: Option<i32>,
) -> Result<Option<i64>, sqlx::Error> {
    let nt = normalize_title(title);
    if nt.is_empty() {
        return Ok(None);
    }
    let wanted: HashSet<String> = flatten_artist_names(artists, true)
        .into_iter()
        .map(|p| normalize_artist(&p))
        .filter(|s| !s.is_empty())
        .collect();
    if wanted.is_empty() {
        return Ok(None);
    }
    let rows = sqlx::query("SELECT id, title, artists, duration_sec FROM tracks LIMIT 50000")
        .fetch_all(pool)
        .await?;
    for r in rows {
        let rt: String = r.try_get("title").unwrap_or_default();
        if normalize_title(&rt) != nt {
            continue;
        }
        let ra: Vec<String> = r.try_get("artists").unwrap_or_default();
        let have: HashSet<String> = flatten_artist_names(&ra, true)
            .into_iter()
            .map(|p| normalize_artist(&p))
            .filter(|s| !s.is_empty())
            .collect();
        if wanted.is_disjoint(&have) {
            continue;
        }
        let rd: Option<i32> = r.try_get("duration_sec").ok().flatten();
        if let (Some(d1), Some(d2)) = (duration, rd)
            && d1 > 0
            && d2 > 0
            && (d1 - d2).abs() > 2
        {
            continue;
        }
        return Ok(Some(r.try_get("id")?));
    }
    Ok(None)
}

/// Release metadata shared between `/v1/app-release/latest` and `/admin/api/app-releases`.
#[derive(Debug, Clone)]
pub struct ReleaseInfo {
    pub id: String,
    pub version_code: i32,
    pub version_name: String,
    pub notes: Option<String>,
    pub sha256: Option<String>,
    pub size_bytes: i64,
    pub created_at: Option<String>,
    pub path: PathBuf,
}

pub async fn store_release(
    pool: &PgPool,
    settings: &Settings,
    apk_bytes: &[u8],
    version_code: i32,
    version_name: &str,
    notes: Option<&str>,
) -> Result<ReleaseInfo, LibraryError> {
    let mut hasher = Sha256::new();
    hasher.update(apk_bytes);
    let sha = hex::encode(hasher.finalize());
    let size = apk_bytes.len() as i64;

    let row = sqlx::query(
        r#"
        INSERT INTO app_releases (version_code, version_name, notes, file_path, sha256, size_bytes)
        VALUES ($1, $2, $3, '', $4, $5)
        ON CONFLICT (version_code) DO UPDATE
        SET version_name = EXCLUDED.version_name,
            notes = EXCLUDED.notes,
            sha256 = EXCLUDED.sha256,
            size_bytes = EXCLUDED.size_bytes
        RETURNING id, created_at
        "#,
    )
    .bind(version_code)
    .bind(version_name)
    .bind(notes)
    .bind(&sha)
    .bind(size)
    .fetch_one(pool)
    .await?;
    let rid: i64 = row.try_get("id")?;
    let path = releases_dir(settings).join(format!("{rid}.apk"));
    fs::write(&path, apk_bytes)?;
    sqlx::query("UPDATE app_releases SET file_path = $2 WHERE id = $1")
        .bind(rid)
        .bind(path.to_string_lossy().into_owned())
        .execute(pool)
        .await?;
    let created_at: Option<chrono::DateTime<chrono::Utc>> =
        row.try_get("created_at").ok().flatten();
    Ok(ReleaseInfo {
        id: rid.to_string(),
        version_code,
        version_name: version_name.to_owned(),
        notes: notes.map(str::to_owned),
        sha256: Some(sha),
        size_bytes: size,
        created_at: created_at.map(|d| d.to_rfc3339()),
        path,
    })
}

pub async fn list_releases(pool: &PgPool) -> Result<Vec<ReleaseInfo>, sqlx::Error> {
    let rows = sqlx::query("SELECT * FROM app_releases ORDER BY version_code DESC LIMIT 50")
        .fetch_all(pool)
        .await?;
    Ok(rows.into_iter().map(row_to_release).collect())
}

pub async fn latest_release(
    pool: &PgPool,
    settings: &Settings,
) -> Result<Option<ReleaseInfo>, sqlx::Error> {
    let row = sqlx::query("SELECT * FROM app_releases ORDER BY version_code DESC LIMIT 1")
        .fetch_optional(pool)
        .await?;
    let mut best = row.map(row_to_release);

    let meta_path = inbox_dir(settings).join("client.json");
    if meta_path.is_file()
        && let Ok(text) = fs::read_to_string(&meta_path)
        && let Ok(meta) = serde_json::from_str::<Value>(&text)
    {
        let fname = meta
            .get("file")
            .and_then(Value::as_str)
            .unwrap_or("client.apk");
        let apk_path = inbox_dir(settings).join(fname);
        if apk_path.is_file()
            && let Ok(data) = fs::read(&apk_path)
        {
            let vc = meta.get("versionCode").and_then(Value::as_i64).unwrap_or(0) as i32;
            if best.as_ref().is_none_or(|b| vc > b.version_code) {
                let mut hasher = Sha256::new();
                hasher.update(&data);
                best = Some(ReleaseInfo {
                    id: format!("inbox:{fname}"),
                    version_code: vc,
                    version_name: meta
                        .get("versionName")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    notes: meta.get("notes").and_then(Value::as_str).map(str::to_owned),
                    sha256: Some(hex::encode(hasher.finalize())),
                    size_bytes: data.len() as i64,
                    created_at: None,
                    path: apk_path,
                });
            }
        }
    }
    Ok(best)
}

fn sha256_file_opt(path: &Path) -> Option<String> {
    let mut fh = fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 1 << 20];
    loop {
        let n = fh.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(hex::encode(hasher.finalize()))
}

fn mime_for_audio_ext(ext: &str) -> &'static str {
    match ext {
        ".flac" => "audio/flac",
        ".mp3" => "audio/mpeg",
        ".m4a" => "audio/mp4",
        ".aac" => "audio/aac",
        ".wav" => "audio/wav",
        ".ogg" => "audio/ogg",
        ".opus" => "audio/opus",
        _ => "audio/mpeg",
    }
}

#[derive(Debug, Clone)]
pub struct ReplaceTrackResult {
    pub file_path: String,
    pub codec: Option<String>,
    pub bitrate_kbps: Option<i32>,
    pub lossless: bool,
    pub duration_sec: Option<f32>,
    pub quarantined: usize,
    pub version_id: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct RollbackResult {
    pub rolled_back_version_id: i64,
    pub track_id: i64,
    pub replaced: ReplaceTrackResult,
}

#[derive(Debug, Clone)]
struct OldSourceSnapshot {
    source_id: i64,
    sha256: Option<String>,
    codec: Option<String>,
    bitrate_kbps: Option<i32>,
    duration_sec: Option<f64>,
}

/// Verify an audio file, finalize it for `track_id`, record `track_versions`,
/// quarantine superseded copies, force re-indexing, and rebuild transcodes.
#[allow(clippy::too_many_arguments)]
pub async fn replace_track_file(
    pool: &PgPool,
    settings: &Settings,
    track_id: i64,
    tmp_path: &Path,
    mime: &str,
    quarantine_reason: &str,
    permanent: bool,
    job_id: Option<i64>,
    update_duration: bool,
    rebuild_transcodes: bool,
) -> Result<ReplaceTrackResult, LibraryError> {
    let verify_path = tmp_path.to_path_buf();
    let info = tokio::task::spawn_blocking(move || crate::quality::verify_file(&verify_path))
        .await
        .map_err(|e| LibraryError::Verify(format!("join error: {e}")))?
        .map_err(LibraryError::Verify)?;

    // Snapshot existing local sources + quality before finalize() replaces rows.
    let old_rows = sqlx::query(
        r#"
        SELECT s.id AS source_id, s.file_path, q.codec, q.bitrate_kbps, q.duration_sec
        FROM track_sources s
        LEFT JOIN track_quality q ON q.track_id = s.track_id
        WHERE s.track_id = $1 AND s.connector = 'local'
        "#,
    )
    .bind(track_id)
    .fetch_all(pool)
    .await?;

    let mut old_meta = std::collections::HashMap::<String, OldSourceSnapshot>::new();
    for row in old_rows {
        let source_id: i64 = row.try_get("source_id")?;
        let fp_opt: Option<String> = row.try_get("file_path").ok().flatten();
        if let Some(fp) = fp_opt {
            let p = Path::new(&fp).to_path_buf();
            let sha256 = tokio::task::spawn_blocking(move || {
                if p.is_file() {
                    sha256_file_opt(&p)
                } else {
                    None
                }
            })
            .await
            .ok()
            .flatten();
            let codec: Option<String> = row.try_get("codec").ok().flatten();
            let bitrate_kbps: Option<i32> = row.try_get("bitrate_kbps").ok().flatten();
            let dur_real: Option<f32> = row.try_get("duration_sec").ok().flatten();
            old_meta.insert(
                fp,
                OldSourceSnapshot {
                    source_id,
                    sha256,
                    codec,
                    bitrate_kbps,
                    duration_sec: dur_real.map(|d| d as f64),
                },
            );
        }
    }

    crate::stream::invalidate_cached_stream(settings, track_id);
    let target = finalize(pool, settings, track_id, tmp_path, mime, None, permanent).await?;
    let target_str = target.to_string_lossy().into_owned();

    if let Ok(Some(new_sid)) = sqlx::query_scalar::<_, i64>(
        "SELECT id FROM track_sources WHERE track_id = $1 AND connector = 'local' AND file_path = $2 ORDER BY updated_at DESC LIMIT 1",
    )
    .bind(track_id)
    .bind(&target_str)
    .fetch_optional(pool)
    .await
    {
        let _ = crate::quality::upsert_track_quality(pool, track_id, new_sid, &info).await;
    }

    if update_duration
        && let Some(d) = info.duration_sec
        && d > 0.0
    {
        sqlx::query("UPDATE tracks SET duration_sec = $1 WHERE id = $2")
            .bind(d.round() as i32)
            .bind(track_id)
            .execute(pool)
            .await?;
    }

    let moved = crate::quality::quarantine_old_copies(
        pool,
        settings,
        track_id,
        &target,
        true,
        "versions",
        quarantine_reason,
    )
    .await?;

    let mut version_id: Option<i64> = None;
    for arch in &moved.archived {
        let meta = old_meta.get(&arch.old_path);
        let osid = meta.map(|m| m.source_id).unwrap_or(arch.source_id);
        let sha = meta.and_then(|m| m.sha256.as_deref());
        let codec = meta.and_then(|m| m.codec.as_deref());
        let br = meta.and_then(|m| m.bitrate_kbps);
        let dur = meta.and_then(|m| m.duration_sec);
        match sqlx::query_scalar::<_, i64>(
            r#"
            INSERT INTO track_versions
                (track_id, job_id, old_source_id, file_path, sha256, bytes,
                 codec, bitrate_kbps, duration_sec, reason)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            RETURNING id
            "#,
        )
        .bind(track_id)
        .bind(job_id)
        .bind(osid)
        .bind(&arch.archived_path)
        .bind(sha)
        .bind(arch.bytes as i64)
        .bind(codec)
        .bind(br)
        .bind(dur)
        .bind(quarantine_reason)
        .fetch_one(pool)
        .await
        {
            Ok(vid) => {
                if version_id.is_none() {
                    version_id = Some(vid);
                }
            }
            Err(err) => {
                tracing::warn!(track_id, error = %err, "track_versions insert failed");
            }
        }
    }

    // Force re-indexing after audio replacement.
    for (kind, model_version) in DEFAULT_INDEX_KINDS {
        let _ = sqlx::query(
            r#"
            INSERT INTO index_jobs (track_id, kind, model_version, status, attempts, last_error, updated_at)
            VALUES ($1, $2, $3, 'pending', 0, NULL, NOW())
            ON CONFLICT (track_id, kind, model_version) DO UPDATE
            SET status = 'pending', attempts = 0, last_error = NULL, updated_at = NOW()
            "#,
        )
        .bind(track_id)
        .bind(*kind)
        .bind(*model_version)
        .execute(pool)
        .await;
    }

    if rebuild_transcodes {
        crate::transcode::cleanup_track_transcodes(settings, track_id);
        let tm = crate::transcode::TranscodeManager::new();
        for profile in ["high", "normal", "low"] {
            if tm
                .ensure_transcoded(settings, track_id, &target, profile)
                .await
                .is_none()
            {
                tracing::warn!(track_id, profile, "transcode rebuild failed after replace");
            }
        }
    }

    Ok(ReplaceTrackResult {
        file_path: target_str,
        codec: info.codec,
        bitrate_kbps: info.bitrate_kbps,
        lossless: info.lossless,
        duration_sec: info.duration_sec,
        quarantined: moved.moved,
        version_id,
    })
}

/// Restore an archived `track_versions` file (and pre-replacement metadata if saved).
pub async fn rollback_track_version(
    pool: &PgPool,
    settings: &Settings,
    version_id: i64,
    rebuild_transcodes: bool,
) -> Result<RollbackResult, LibraryError> {
    let row = sqlx::query(
        "SELECT id, track_id, job_id, file_path, rolled_back_at FROM track_versions WHERE id = $1",
    )
    .bind(version_id)
    .fetch_optional(pool)
    .await?
    .ok_or_else(|| LibraryError::Version(format!("track_version {version_id} not found")))?;

    let rolled_back_at: Option<chrono::DateTime<chrono::Utc>> =
        row.try_get("rolled_back_at").ok().flatten();
    if rolled_back_at.is_some() {
        return Err(LibraryError::Version(format!(
            "track_version {version_id} already rolled back"
        )));
    }
    let arch_path_str: String = row.try_get("file_path").unwrap_or_default();
    let arch_path = Path::new(&arch_path_str);
    if arch_path_str.is_empty() || !arch_path.is_file() {
        return Err(LibraryError::Version(format!(
            "archived file missing for track_version {version_id}"
        )));
    }

    let track_id: i64 = row.try_get("track_id")?;
    let job_id: Option<i64> = row.try_get("job_id").ok().flatten();
    let ext = arch_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| format!(".{}", s.to_ascii_lowercase()))
        .unwrap_or_else(|| ".flac".to_owned());
    let mime = mime_for_audio_ext(&ext);
    let tag = &Uuid::new_v4().simple().to_string()[..8];
    let staged = staging_dir(settings).join(format!("rollback-{version_id}-{tag}{ext}"));
    fs::copy(arch_path, &staged)?;

    // Restore pre-replacement metadata BEFORE replace_track_file writes audio tags.
    if let Some(jid) = job_id
        && let Ok(Some(bm_val)) = sqlx::query_scalar::<_, Option<Value>>(
            "SELECT metrics->'before_metadata' FROM replacement_jobs WHERE id = $1",
        )
        .bind(jid)
        .fetch_optional(pool)
        .await
        && let Some(bm) = bm_val.as_ref().and_then(Value::as_object)
        && let Some(title) = bm
            .get("title")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        && let Some(artists_arr) = bm.get("artists").and_then(Value::as_array)
    {
        let artists: Vec<String> = artists_arr
            .iter()
            .filter_map(Value::as_str)
            .map(ToOwned::to_owned)
            .collect();
        if !artists.is_empty() {
            let ih = bm
                .get("identity_hash")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| identity_hash(Some(title), &artists));
            let album = bm
                .get("album")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let year = bm.get("year").and_then(Value::as_i64).map(|y| y as i32);
            let isrc = bm
                .get("isrc")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            if let Err(err) = sqlx::query(
                r#"
                UPDATE tracks
                SET title = $1, artists = $2, album = $3, year = $4, isrc = $5, identity_hash = $6
                WHERE id = $7
                "#,
            )
            .bind(title)
            .bind(&artists)
            .bind(album)
            .bind(year)
            .bind(isrc)
            .bind(&ih)
            .bind(track_id)
            .execute(pool)
            .await
            {
                tracing::warn!(track_id, error = %err, "rollback metadata restore failed");
            }
        }
    }

    let replaced = match replace_track_file(
        pool,
        settings,
        track_id,
        &staged,
        mime,
        "rollback",
        false,
        None,
        true,
        rebuild_transcodes,
    )
    .await
    {
        Ok(r) => r,
        Err(err) => {
            let _ = fs::remove_file(&staged);
            return Err(err);
        }
    };

    sqlx::query("UPDATE track_versions SET rolled_back_at = NOW() WHERE id = $1")
        .bind(version_id)
        .execute(pool)
        .await?;

    Ok(RollbackResult {
        rolled_back_version_id: version_id,
        track_id,
        replaced,
    })
}

fn row_to_release(r: sqlx::postgres::PgRow) -> ReleaseInfo {
    let id: i64 = r.try_get("id").unwrap_or_default();
    let created_at: Option<chrono::DateTime<chrono::Utc>> = r.try_get("created_at").ok().flatten();
    ReleaseInfo {
        id: id.to_string(),
        version_code: r.try_get("version_code").unwrap_or_default(),
        version_name: r.try_get("version_name").unwrap_or_default(),
        notes: r.try_get("notes").ok().flatten(),
        sha256: r.try_get("sha256").ok().flatten(),
        size_bytes: r.try_get("size_bytes").unwrap_or_default(),
        created_at: created_at.map(|d| d.to_rfc3339()),
        path: PathBuf::from(r.try_get::<String, _>("file_path").unwrap_or_default()),
    }
}
