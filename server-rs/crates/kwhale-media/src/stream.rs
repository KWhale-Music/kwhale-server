//! Streaming service: Range-206 local files, `_stream_cache` LRU, remote proxy + resolve cache.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kwhale_connectors::httpcore::{CHROME_UA, HttpCore};
use kwhale_connectors::source_accounts::metadata_order;
use kwhale_connectors::{ConnectorRegistry, StreamInfo};
use kwhale_core::ProblemError;
use kwhale_core::config::Settings;
use lru::LruCache;
use md5::{Digest as _, Md5};
use sqlx::{PgPool, Row as _};

use crate::transcode::{TranscodeManager, normalize_quality, representation_header};

const RESOLVE_TTL: Duration = Duration::from_secs(300);
const RESOLVE_CACHE_MAX: usize = 1024;
const COOLDOWN_DURATION: Duration = Duration::from_secs(180);
const COOLDOWN_STREAK: u32 = 3;

pub fn mime_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("flac") => "audio/flac",
        Some("m4a") | Some("mp4") => "audio/mp4",
        Some("aac") => "audio/aac",
        Some("ogg") => "audio/ogg",
        Some("opus") => "audio/opus",
        Some("wav") => "audio/wav",
        Some("webm") => "audio/webm",
        _ => "audio/mpeg",
    }
}

pub fn ext_for_mime(mime: &str) -> &'static str {
    let clean = mime
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match clean.as_str() {
        "audio/flac" => ".flac",
        "audio/alac" | "audio/mp4" | "audio/x-m4a" => ".m4a",
        "audio/aac" => ".aac",
        "audio/ogg" => ".ogg",
        "audio/opus" => ".opus",
        "audio/wav" => ".wav",
        "audio/webm" => ".webm",
        _ => ".mp3",
    }
}

/// Parse single HTTP byte Range header; returns `416` with `Content-Range` (Q4 fix).
pub fn parse_single_range(
    range_header: Option<&str>,
    total_size: u64,
) -> Result<Option<(u64, u64)>, Box<ProblemError>> {
    let Some(raw) = range_header.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let lower = raw.to_ascii_lowercase();
    if !lower.starts_with("bytes=") {
        return Ok(None);
    }
    let spec = raw[6..].split(',').next().unwrap_or("").trim();
    let Some((start_s, end_s)) = spec.split_once('-') else {
        return Err(Box::new(
            ProblemError::new(416, "range_not_satisfiable", "invalid range")
                .with_header("Content-Range", format!("bytes */{total_size}")),
        ));
    };
    if total_size == 0 {
        return Err(Box::new(
            ProblemError::new(416, "range_not_satisfiable", "range not satisfiable")
                .with_header("Content-Range", "bytes */0"),
        ));
    }
    let (start, end) = if start_s.is_empty() {
        let suffix: u64 = end_s.parse().ok().filter(|&v| v > 0).ok_or_else(|| {
            Box::new(
                ProblemError::new(416, "range_not_satisfiable", "invalid range")
                    .with_header("Content-Range", format!("bytes */{total_size}")),
            )
        })?;
        (total_size.saturating_sub(suffix), total_size - 1)
    } else if end_s.is_empty() {
        let st: u64 = start_s.parse().map_err(|_| {
            Box::new(
                ProblemError::new(416, "range_not_satisfiable", "invalid range")
                    .with_header("Content-Range", format!("bytes */{total_size}")),
            )
        })?;
        (st, total_size - 1)
    } else {
        let st: u64 = start_s.parse().map_err(|_| {
            Box::new(
                ProblemError::new(416, "range_not_satisfiable", "invalid range")
                    .with_header("Content-Range", format!("bytes */{total_size}")),
            )
        })?;
        let en: u64 = end_s.parse().map_err(|_| {
            Box::new(
                ProblemError::new(416, "range_not_satisfiable", "invalid range")
                    .with_header("Content-Range", format!("bytes */{total_size}")),
            )
        })?;
        (st, en.min(total_size - 1))
    };

    if start >= total_size || end < start {
        return Err(Box::new(
            ProblemError::new(416, "range_not_satisfiable", "range not satisfiable")
                .with_header("Content-Range", format!("bytes */{total_size}")),
        ));
    }
    Ok(Some((start, end)))
}

pub fn stream_cache_dir(settings: &Settings) -> PathBuf {
    let d = settings.music_dir.join("_stream_cache");
    let _ = fs::create_dir_all(&d);
    d
}

pub fn find_cached_stream(settings: &Settings, track_id: i64) -> Option<PathBuf> {
    let dir = stream_cache_dir(settings);
    let ttl_sec = (settings.stream_cache_ttl_hours * 3600.0).max(300.0);
    let now = SystemTime::now();
    let prefix = format!("{track_id}.");
    for entry in fs::read_dir(dir).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with(&prefix) || name.ends_with(".part") {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() || meta.len() == 0 {
            let _ = fs::remove_file(&path);
            continue;
        }
        if let Ok(mtime) = meta.modified()
            && let Ok(age) = now.duration_since(mtime)
            && age.as_secs_f64() > ttl_sec
        {
            let _ = fs::remove_file(&path);
            continue;
        }
        // Touch mtime for LRU freshness.
        if let Ok(f) = fs::OpenOptions::new().write(true).open(&path) {
            let _ = f.set_modified(now);
        }
        return Some(path);
    }
    None
}

pub fn invalidate_cached_stream(settings: &Settings, track_id: i64) {
    let dir = stream_cache_dir(settings);
    let prefix = format!("{track_id}.");
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with(&prefix) && !name.ends_with(".part") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

pub fn evict_stream_cache(settings: &Settings) -> (usize, u64) {
    let dir = stream_cache_dir(settings);
    let max_bytes = settings.stream_cache_max_mb.max(10) * 1024 * 1024;
    let ttl_sec = (settings.stream_cache_ttl_hours * 3600.0).max(300.0);
    let now = SystemTime::now();

    let mut evicted_files = 0usize;
    let mut evicted_bytes = 0u64;
    let mut total_bytes = 0u64;
    let mut entries: Vec<(SystemTime, u64, PathBuf)> = Vec::new();

    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
            let age = now
                .duration_since(mtime)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0);
            if name.ends_with(".part") {
                if age > 600.0 {
                    let _ = fs::remove_file(&path);
                }
                continue;
            }
            if meta.len() == 0 || age > ttl_sec {
                evicted_bytes += meta.len();
                evicted_files += 1;
                let _ = fs::remove_file(&path);
                continue;
            }
            total_bytes += meta.len();
            entries.push((mtime, meta.len(), path));
        }
    }

    if total_bytes > max_bytes {
        entries.sort_by_key(|e| e.0);
        for (_, sz, path) in entries {
            if total_bytes <= max_bytes {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                total_bytes = total_bytes.saturating_sub(sz);
                evicted_files += 1;
                evicted_bytes += sz;
            }
        }
    }
    (evicted_files, evicted_bytes)
}

#[derive(Debug, Clone)]
pub struct LocalStreamTarget {
    pub path: PathBuf,
    pub mime: &'static str,
    pub total_size: u64,
    pub etag: String,
    pub last_modified: String,
    pub cache_control: String,
    pub accel_expires: Option<String>,
    pub representation: &'static str,
}

#[derive(Clone)]
pub struct RemoteStreamTarget {
    pub connector: String,
    pub external_id: String,
    pub info: StreamInfo,
    pub client: reqwest::Client,
    pub connector_impl: Arc<dyn kwhale_connectors::Connector>,
}

impl std::fmt::Debug for RemoteStreamTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteStreamTarget")
            .field("connector", &self.connector)
            .field("external_id", &self.external_id)
            .field("info", &self.info)
            .finish()
    }
}

pub enum StreamResolution {
    Local(LocalStreamTarget),
    Remote(RemoteStreamTarget),
}

struct SourceRow {
    id: i64,
    connector: String,
    external_id: String,
    quality_tier: i32,
    file_path: Option<String>,
    quality_error: Option<String>,
}

type ResolveCache = Arc<Mutex<LruCache<(String, String, bool), (Instant, StreamInfo)>>>;

/// Manages resolve caching, connector cooldowns, and background `_stream_cache` warmups.
#[derive(Clone)]
pub struct StreamService {
    resolve_cache: ResolveCache,
    failures: Arc<Mutex<HashMap<String, u32>>>,
    cooldowns: Arc<Mutex<HashMap<String, Instant>>>,
    warming: Arc<Mutex<HashSet<i64>>>,
    assemble_locks: Arc<Mutex<HashMap<i64, Arc<tokio::sync::Mutex<()>>>>>,
}

impl Default for StreamService {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamService {
    pub fn new() -> Self {
        let cap = NonZeroUsize::new(RESOLVE_CACHE_MAX).expect("non-zero");
        Self {
            resolve_cache: Arc::new(Mutex::new(LruCache::new(cap))),
            failures: Arc::new(Mutex::new(HashMap::new())),
            cooldowns: Arc::new(Mutex::new(HashMap::new())),
            warming: Arc::new(Mutex::new(HashSet::new())),
            assemble_locks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn assemble_lock(&self, track_id: i64) -> Arc<tokio::sync::Mutex<()>> {
        let mut map = self
            .assemble_locks
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if map.len() > 256 {
            map.retain(|_, v| Arc::strong_count(v) > 1);
        }
        Arc::clone(
            map.entry(track_id)
                .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
        )
    }

    fn is_degraded(&self, connector: &str) -> bool {
        let mut cd = self.cooldowns.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&until) = cd.get(connector) {
            if Instant::now() < until {
                return true;
            }
            cd.remove(connector);
            self.failures
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(connector);
        }
        false
    }

    pub fn note_failure(&self, connector: &str) {
        let mut f = self.failures.lock().unwrap_or_else(|e| e.into_inner());
        let count = f.entry(connector.to_owned()).or_insert(0);
        *count += 1;
        if *count >= COOLDOWN_STREAK {
            self.cooldowns
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(connector.to_owned(), Instant::now() + COOLDOWN_DURATION);
            tracing::warn!(%connector, streak = *count, "stream connector entered 180s cooldown");
        }
    }

    pub fn note_ok(&self, connector: &str) {
        self.failures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(connector);
        self.cooldowns
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(connector);
    }

    pub fn forget_resolved(&self, connector: &str, external_id: &str, compat: bool) {
        self.resolve_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop(&(connector.to_owned(), external_id.to_owned(), compat));
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn resolve(
        &self,
        pool: &PgPool,
        settings: &Settings,
        registry: &ConnectorRegistry,
        httpcore: &HttpCore,
        transcode: &TranscodeManager,
        track_id: i64,
        compat: bool,
        quality: &str,
        cache_control: &str,
        accel_override: Option<&str>,
    ) -> Result<StreamResolution, Box<ProblemError>> {
        let req_quality = normalize_quality(Some(quality)).ok_or_else(|| {
            Box::new(ProblemError::new(
                400,
                "validation_failed",
                "invalid quality profile",
            ))
        })?;

        let exists = sqlx::query("SELECT id FROM tracks WHERE id = $1")
            .bind(track_id)
            .fetch_optional(pool)
            .await
            .map_err(|_| Box::new(ProblemError::new(500, "internal_error", "db error")))?;
        if exists.is_none() {
            return Err(Box::new(ProblemError::new(
                404,
                "not_found",
                "track not found",
            )));
        }

        let rows = sqlx::query(
            r#"
            SELECT s.id, s.connector, s.external_id, s.quality_tier, s.file_path, q.error AS quality_error
            FROM track_sources s
            LEFT JOIN track_quality q ON q.local_source_id = s.id
            WHERE s.track_id = $1 AND s.available
              AND NOT EXISTS (
                  SELECT 1 FROM source_accounts sa
                  WHERE sa.connector = s.connector AND sa.enabled = FALSE
              )
            ORDER BY CASE WHEN s.connector = 'local' THEN 0 ELSE 1 END,
                     (q.error IS NOT NULL) ASC,
                     s.permanent DESC,
                     s.quality_tier DESC,
                     s.updated_at DESC NULLS LAST
            "#,
        )
        .bind(track_id)
        .fetch_all(pool)
        .await
        .map_err(|_| Box::new(ProblemError::new(500, "internal_error", "db error")))?;

        if rows.is_empty() {
            return Err(Box::new(ProblemError::new(
                404,
                "not_found",
                "no available sources",
            )));
        }

        let order = metadata_order(pool).await;
        let mut locals = Vec::new();
        let mut remotes = Vec::new();
        for r in rows {
            let sr = SourceRow {
                id: r.try_get("id").unwrap_or_default(),
                connector: r.try_get("connector").unwrap_or_default(),
                external_id: r.try_get("external_id").unwrap_or_default(),
                quality_tier: r.try_get("quality_tier").unwrap_or(0),
                file_path: r.try_get("file_path").ok().flatten(),
                quality_error: r.try_get("quality_error").ok().flatten(),
            };
            if sr.connector == "local" {
                locals.push(sr);
            } else {
                remotes.push(sr);
            }
        }
        remotes.sort_by_key(|s| {
            (
                self.is_degraded(&s.connector),
                std::cmp::Reverse(s.quality_tier),
                order
                    .iter()
                    .position(|n| n == &s.connector)
                    .unwrap_or(order.len() + 1),
            )
        });

        // 1. Local library files
        for local in locals {
            if let Some(ref qerr) = local.quality_error {
                tracing::warn!(track_id, error = %qerr, "skipping corrupt local file");
                continue;
            }
            let Some(ref fp) = local.file_path else {
                continue;
            };
            let orig_path = PathBuf::from(fp);
            if !orig_path.is_file() {
                let _ = sqlx::query("UPDATE track_sources SET available = FALSE WHERE id = $1")
                    .bind(local.id)
                    .execute(pool)
                    .await;
                continue;
            }

            let mut serve_path = orig_path.clone();
            let mut rep = "original";
            let mut etag_prefix = format!("local:{}", local.id);
            let eff_accel = accel_override.unwrap_or("3600").to_owned();
            if req_quality != "original"
                && !compat
                && let Some(tc_path) = transcode
                    .ensure_transcoded(settings, track_id, &orig_path, req_quality)
                    .await
            {
                serve_path = tc_path;
                rep = representation_header(req_quality);
                etag_prefix = format!("local:{}:{rep}", local.id);
            }

            if let Some(target) = build_local_target(
                &serve_path,
                &etag_prefix,
                cache_control,
                Some(eff_accel),
                rep,
            ) {
                return Ok(StreamResolution::Local(target));
            }
        }

        // 2. `_stream_cache` LRU
        if let Some(cached) = find_cached_stream(settings, track_id)
            && let Some(target) = build_local_target(
                &cached,
                &format!("cache:{track_id}"),
                "private, no-store",
                Some("0".to_owned()),
                "original",
            )
        {
            return Ok(StreamResolution::Local(target));
        }

        // 3. Remote connectors
        for src in remotes {
            let Some(conn) = registry.get(&src.connector) else {
                continue;
            };
            if !conn.is_available().await {
                continue;
            }
            let key = (src.connector.clone(), src.external_id.clone(), compat);
            let cached_info = {
                let mut guard = self.resolve_cache.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .get(&key)
                    .filter(|(exp, _)| *exp > Instant::now())
                    .map(|(_, info)| info.clone())
            };
            let info = match cached_info {
                Some(i) => i,
                None => match tokio::time::timeout(
                    Duration::from_secs(8),
                    conn.resolve_stream(&src.external_id, compat),
                )
                .await
                {
                    Ok(Ok(Some(i))) if !i.url.is_empty() || !i.segment_urls.is_empty() => {
                        if i.transform.is_none() && i.segment_urls.is_empty() {
                            self.resolve_cache
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .put(key, (Instant::now() + RESOLVE_TTL, i.clone()));
                        }
                        i
                    }
                    Ok(Ok(None)) => {
                        let _ =
                            sqlx::query("UPDATE track_sources SET available = FALSE WHERE id = $1")
                                .bind(src.id)
                                .execute(pool)
                                .await;
                        self.note_failure(&src.connector);
                        continue;
                    }
                    _ => {
                        self.forget_resolved(&src.connector, &src.external_id, compat);
                        self.note_failure(&src.connector);
                        continue;
                    }
                },
            };

            if conn.needs_assembly(&info) {
                let lock = self.assemble_lock(track_id);
                let _guard = lock.lock().await;
                if let Some(cached) = find_cached_stream(settings, track_id)
                    && let Some(target) = build_local_target(
                        &cached,
                        &format!("cache:{track_id}"),
                        "private, no-store",
                        Some("0".to_owned()),
                        "original",
                    )
                {
                    return Ok(StreamResolution::Local(target));
                }
                let ext = ext_for_mime(&info.mime);
                let cache_dir = stream_cache_dir(settings);
                let _ = fs::create_dir_all(&cache_dir);
                let part_path = cache_dir.join(format!("{track_id}.{}.part", uuid::Uuid::new_v4()));
                let final_path = cache_dir.join(format!("{track_id}{ext}"));
                match conn.assemble_stream(&info, &part_path).await {
                    Ok(()) => {
                        let size_ok = fs::metadata(&part_path)
                            .map(|m| m.len() >= 512)
                            .unwrap_or(false);
                        if !size_ok {
                            let _ = fs::remove_file(&part_path);
                            self.note_failure(&src.connector);
                            continue;
                        }
                        if fs::rename(&part_path, &final_path).is_err() {
                            if fs::copy(&part_path, &final_path).is_err() {
                                let _ = fs::remove_file(&part_path);
                                self.note_failure(&src.connector);
                                continue;
                            }
                            let _ = fs::remove_file(&part_path);
                        }
                        evict_stream_cache(settings);
                        self.note_ok(&src.connector);
                        if let Some(target) = build_local_target(
                            &final_path,
                            &format!("cache:{track_id}"),
                            "private, no-store",
                            Some("0".to_owned()),
                            "original",
                        ) {
                            return Ok(StreamResolution::Local(target));
                        }
                        continue;
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&part_path);
                        tracing::warn!(connector = %src.connector, track_id, error = %e, "stream assemble failed");
                        self.note_failure(&src.connector);
                        continue;
                    }
                }
            }

            let client = httpcore.client(&src.connector).await;
            self.note_ok(&src.connector);
            return Ok(StreamResolution::Remote(RemoteStreamTarget {
                connector: src.connector,
                external_id: src.external_id,
                info,
                client,
                connector_impl: conn,
            }));
        }

        Err(Box::new(ProblemError::new(
            404,
            "not_found",
            "no playable sources available",
        )))
    }

    pub fn schedule_warm(
        &self,
        settings: Settings,
        httpcore: HttpCore,
        track_id: i64,
        connector: String,
        info: StreamInfo,
    ) {
        if info.url.is_empty() || info.transform.is_some() || !info.segment_urls.is_empty() {
            return;
        }
        if find_cached_stream(&settings, track_id).is_some() {
            return;
        }
        {
            let mut w = self.warming.lock().unwrap_or_else(|e| e.into_inner());
            if !w.insert(track_id) {
                return;
            }
        }
        let warming = self.warming.clone();
        tokio::spawn(async move {
            let ext = ext_for_mime(&info.mime);
            let dir = stream_cache_dir(&settings);
            let final_path = dir.join(format!("{track_id}{ext}"));
            let part_path = dir.join(format!("{track_id}_{}{ext}.part", std::process::id()));
            if !final_path.is_file() {
                let client = httpcore.client(&connector).await;
                if let Ok(resp) = client
                    .get(&info.url)
                    .header("User-Agent", CHROME_UA)
                    .send()
                    .await
                    && resp.status().is_success()
                    && let Ok(mut file) = tokio::fs::File::create(&part_path).await
                {
                    use futures_util::StreamExt as _;
                    use tokio::io::AsyncWriteExt as _;
                    const MAX_WARM_BYTES: u64 = 128 * 1024 * 1024;
                    let mut stream = resp.bytes_stream();
                    let mut total = 0u64;
                    let mut ok = true;
                    while let Some(chunk) =
                        tokio::time::timeout(std::time::Duration::from_secs(30), stream.next())
                            .await
                            .ok()
                            .flatten()
                    {
                        match chunk {
                            Ok(bytes) => {
                                total += bytes.len() as u64;
                                if total > MAX_WARM_BYTES || file.write_all(&bytes).await.is_err() {
                                    ok = false;
                                    break;
                                }
                            }
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok && total > 0 && file.flush().await.is_ok() {
                        drop(file);
                        let _ = tokio::fs::rename(&part_path, &final_path).await;
                        evict_stream_cache(&settings);
                    }
                }
                let _ = tokio::fs::remove_file(&part_path).await;
            }
            warming
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&track_id);
        });
    }
}

fn build_local_target(
    path: &Path,
    etag_prefix: &str,
    cache_control: &str,
    accel_expires: Option<String>,
    representation: &'static str,
) -> Option<LocalStreamTarget> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let total_size = meta.len();
    let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
    let mtime_sec = mtime
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut hasher = Md5::new();
    hasher.update(format!("{etag_prefix}:{mtime_sec}-{total_size}").as_bytes());
    let etag = format!("\"{}\"", hex::encode(hasher.finalize()));
    let last_modified = httpdate::fmt_http_date(mtime);
    Some(LocalStreamTarget {
        path: path.to_path_buf(),
        mime: mime_for_path(path),
        total_size,
        etag,
        last_modified,
        cache_control: cache_control.to_owned(),
        accel_expires,
        representation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_range_handles_valid_and_returns_416_content_range() {
        assert_eq!(parse_single_range(None, 100).unwrap(), None);
        assert_eq!(
            parse_single_range(Some("bytes=0-9"), 100).unwrap(),
            Some((0, 9))
        );
        assert_eq!(
            parse_single_range(Some("bytes=90-"), 100).unwrap(),
            Some((90, 99))
        );
        assert_eq!(
            parse_single_range(Some("bytes=-10"), 100).unwrap(),
            Some((90, 99))
        );
        assert_eq!(
            parse_single_range(Some("bytes=50-500"), 100).unwrap(),
            Some((50, 99))
        );

        let err = parse_single_range(Some("bytes=150-200"), 100).unwrap_err();
        assert_eq!(err.status, 416);
        assert_eq!(
            err.headers,
            vec![("Content-Range".to_owned(), "bytes */100".to_owned())]
        );
    }
}
