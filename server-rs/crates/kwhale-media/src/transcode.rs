//! Pre-encoded WebM Opus working libraries (`160` / `96` / `64` kbps) with `-cues_to_front 1`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use kwhale_core::config::Settings;
use sqlx::{PgPool, Row as _};
use tokio::process::Command;
use tokio::sync::Mutex;

pub const TRANSCODE_VERSION: &str = "v1";

pub fn normalize_quality(raw: Option<&str>) -> Option<&'static str> {
    let Some(r) = raw else {
        return Some("original");
    };
    match r.trim().to_ascii_lowercase().as_str() {
        "" | "original" => Some("original"),
        "high" | "160" | "160k" | "opus160" => Some("high"),
        "normal" | "96" | "96k" | "opus96" => Some("normal"),
        "low" | "64" | "64k" | "opus64" => Some("low"),
        _ => None,
    }
}

pub fn bitrate_for_profile(profile: &str) -> Option<u32> {
    match profile {
        "high" => Some(160),
        "normal" => Some(96),
        "low" => Some(64),
        _ => None,
    }
}

pub fn representation_header(profile: &str) -> &'static str {
    match profile {
        "high" => "opus160",
        "normal" => "opus96",
        "low" => "opus64",
        _ => "original",
    }
}

pub fn transcode_root(settings: &Settings) -> PathBuf {
    settings
        .music_dir
        .join("_transcode")
        .join(TRANSCODE_VERSION)
}

pub fn transcode_path(settings: &Settings, track_id: i64, profile: &str) -> Option<PathBuf> {
    let bitrate = bitrate_for_profile(profile)?;
    let shard = format!("{:02}", track_id.rem_euclid(100));
    Some(
        transcode_root(settings)
            .join(bitrate.to_string())
            .join(shard)
            .join(format!("{track_id}.webm")),
    )
}

fn is_fresh(dst: &Path, src: &Path) -> bool {
    let (Ok(dst_m), Ok(src_m)) = (fs::metadata(dst), fs::metadata(src)) else {
        return false;
    };
    if dst_m.len() == 0 {
        return false;
    }
    match (dst_m.modified(), src_m.modified()) {
        (Ok(dm), Ok(sm)) => dm >= sm,
        _ => false,
    }
}

type TranscodeLockMap = Arc<Mutex<HashMap<(i64, String), Arc<Mutex<()>>>>>;

/// Deduplicating async transcode manager (singleflight per `(track_id, profile)`).
#[derive(Clone, Default)]
pub struct TranscodeManager {
    locks: TranscodeLockMap,
}

impl TranscodeManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn ensure_transcoded(
        &self,
        settings: &Settings,
        track_id: i64,
        src_path: &Path,
        profile: &str,
    ) -> Option<PathBuf> {
        let canon = normalize_quality(Some(profile))?;
        if canon == "original" {
            return None;
        }
        let dst = transcode_path(settings, track_id, canon)?;
        if is_fresh(&dst, src_path) {
            return Some(dst);
        }
        let bitrate = bitrate_for_profile(canon)?;
        let key = (track_id, canon.to_owned());
        let lock = {
            let mut map = self.locks.lock().await;
            map.entry(key.clone())
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };
        let _guard = lock.lock().await;
        if is_fresh(&dst, src_path) {
            return Some(dst);
        }
        let ok = run_ffmpeg(src_path, &dst, bitrate).await;
        if ok && dst.is_file() { Some(dst) } else { None }
    }
}

async fn run_ffmpeg(src: &Path, dst: &Path, bitrate: u32) -> bool {
    let Ok(meta) = fs::metadata(src) else {
        return false;
    };
    if !meta.is_file() || meta.len() < 256 {
        return false;
    }
    if let Some(parent) = dst.parent()
        && fs::create_dir_all(parent).is_err()
    {
        return false;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = dst.with_file_name(format!(
        ".{}.{}.{nanos}.tmp",
        dst.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id()
    ));

    let res = tokio::time::timeout(
        std::time::Duration::from_secs(300),
        Command::new("ffmpeg")
            .args([
                "-y",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-i",
            ])
            .arg(src)
            .args([
                "-map",
                "0:a:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-vn",
                "-sn",
                "-dn",
                "-c:a",
                "libopus",
                "-b:a",
                &format!("{bitrate}k"),
                "-vbr",
                "on",
                "-compression_level",
                "10",
                "-application",
                "audio",
                "-frame_duration",
                "20",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-f",
                "webm",
                "-cues_to_front",
                "1",
            ])
            .arg(&tmp)
            .output(),
    )
    .await;

    match res {
        Ok(Ok(out))
            if out.status.success()
                && tmp.is_file()
                && fs::metadata(&tmp).is_ok_and(|m| m.len() > 0) =>
        {
            if fs::rename(&tmp, dst).is_ok() {
                true
            } else {
                let _ = fs::remove_file(&tmp);
                false
            }
        }
        Ok(Ok(out)) => {
            let err = String::from_utf8_lossy(&out.stderr);
            tracing::warn!(src = %src.display(), bitrate, error = %err.trim(), "ffmpeg transcode failed");
            let _ = fs::remove_file(&tmp);
            false
        }
        _ => {
            let _ = fs::remove_file(&tmp);
            false
        }
    }
}

pub fn cleanup_track_transcodes(settings: &Settings, track_id: i64) {
    for profile in ["high", "normal", "low"] {
        if let Some(p) = transcode_path(settings, track_id, profile) {
            let _ = fs::remove_file(p);
        }
    }
}

pub async fn backfill_transcodes(
    pool: &PgPool,
    settings: &Settings,
    workers: usize,
) -> Result<usize, sqlx::Error> {
    let rows = sqlx::query(
        r#"
        SELECT DISTINCT ON (track_id) track_id, file_path
        FROM track_sources
        WHERE connector = 'local' AND available AND file_path IS NOT NULL
        ORDER BY track_id, id DESC
        "#,
    )
    .fetch_all(pool)
    .await?;

    let sem = Arc::new(tokio::sync::Semaphore::new(workers.clamp(1, 4)));
    let mgr = TranscodeManager::new();
    let mut handles = Vec::new();
    for r in rows {
        let tid: i64 = r.try_get("track_id")?;
        let fp: String = r.try_get("file_path")?;
        let settings_c = settings.clone();
        let mgr_c = mgr.clone();
        let sem_c = sem.clone();
        handles.push(tokio::spawn(async move {
            let _permit = sem_c.acquire().await.ok()?;
            let p = PathBuf::from(fp);
            let mut ok_count = 0usize;
            for prof in ["high", "normal", "low"] {
                if mgr_c
                    .ensure_transcoded(&settings_c, tid, &p, prof)
                    .await
                    .is_some()
                {
                    ok_count += 1;
                }
            }
            Some(ok_count)
        }));
    }
    let mut done = 0usize;
    for h in handles {
        if let Ok(Some(n)) = h.await {
            done += n;
        }
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_profiles_and_computes_sharded_paths() {
        assert_eq!(normalize_quality(None), Some("original"));
        assert_eq!(normalize_quality(Some("160k")), Some("high"));
        assert_eq!(normalize_quality(Some("opus96")), Some("normal"));
        assert_eq!(normalize_quality(Some("64")), Some("low"));
        assert_eq!(normalize_quality(Some("flac-invalid")), None);
        assert_eq!(representation_header("high"), "opus160");
        assert_eq!(representation_header("normal"), "opus96");
        assert_eq!(representation_header("low"), "opus64");

        let empty = std::collections::BTreeMap::new();
        let cfg = Settings::from_lookup(
            |k| (k == "MUSIC_DIR").then(|| "/srv/music".to_owned()),
            &empty,
        )
        .unwrap();
        assert_eq!(
            transcode_path(&cfg, 1234, "high").unwrap(),
            PathBuf::from("/srv/music/_transcode/v1/160/34/1234.webm")
        );
    }
}
