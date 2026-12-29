//! Local audio quality probing via `lofty` (+ optional `ffprobe`).

use std::fs;
use std::io::Read as _;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use kwhale_core::config::Settings;
use lofty::file::{AudioFile as _, FileType, TaggedFileExt as _};
use lofty::probe::Probe;
use sqlx::{PgPool, Row as _};
use uuid::Uuid;

pub const TIER_UNKNOWN: i32 = 0;
pub const TIER_LOW: i32 = 1;
pub const TIER_128: i32 = 2;
pub const TIER_192: i32 = 3;
pub const TIER_256: i32 = 4;
pub const TIER_320: i32 = 5;
pub const TIER_LOSSLESS: i32 = 6;

#[derive(Debug, Clone)]
pub struct AudioQuality {
    pub codec: Option<String>,
    pub bitrate_kbps: Option<i32>,
    pub sample_rate: Option<i32>,
    pub bit_depth: Option<i32>,
    pub channels: Option<i32>,
    pub lossless: bool,
    pub tier: i32,
    pub bytes: i64,
    pub duration_sec: Option<f32>,
    pub error: Option<String>,
}

pub fn tier_for(bitrate_kbps: Option<i32>, lossless: bool) -> i32 {
    if lossless {
        return TIER_LOSSLESS;
    }
    let Some(br) = bitrate_kbps else {
        return TIER_UNKNOWN;
    };
    if br >= 318 {
        TIER_320
    } else if br >= 254 {
        TIER_256
    } else if br >= 190 {
        TIER_192
    } else if br >= 126 {
        TIER_128
    } else {
        TIER_LOW
    }
}

pub fn probe_file(path: &Path) -> Result<AudioQuality, String> {
    let meta = fs::metadata(path).map_err(|e| format!("stat failed: {e}"))?;
    let bytes = meta.len() as i64;
    if bytes <= 0 {
        return Err("empty file".to_owned());
    }

    let tagged = Probe::open(path)
        .map_err(|e| format!("open failed: {e}"))?
        .read()
        .map_err(|e| format!("probe failed: {e}"))?;
    let props = tagged.properties();
    let ftype = tagged.file_type();
    let (codec, lossless) = match ftype {
        FileType::Flac => ("flac", true),
        FileType::Wav => ("wav", true),
        FileType::Mpeg => ("mp3", false),
        FileType::Opus => ("opus", false),
        FileType::Vorbis => ("vorbis", false),
        FileType::Mp4 => ("mp4", false),
        FileType::Aac => ("aac", false),
        _ => ("unknown", false),
    };
    let bitrate_kbps = props.audio_bitrate().map(|b| b as i32);
    let sample_rate = props.sample_rate().map(|s| s as i32);
    let bit_depth = props.bit_depth().map(|d| d as i32);
    let channels = props.channels().map(|c| c as i32);
    let dur = props.duration().as_secs_f32();
    let duration_sec = (dur > 0.0).then_some(dur);
    let tier = tier_for(bitrate_kbps, lossless);

    Ok(AudioQuality {
        codec: Some(codec.to_owned()),
        bitrate_kbps,
        sample_rate,
        bit_depth,
        channels,
        lossless,
        tier,
        bytes,
        duration_sec,
        error: None,
    })
}

fn run_cmd_timeout(mut cmd: Command, timeout: Duration) -> Result<std::process::Output, String> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("spawn failed: {e}"))?;
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let start = Instant::now();
    let (status_res, stdout, stderr) = std::thread::scope(|s| {
        let out_h = s.spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut r) = stdout_pipe.take() {
                let _ = r.read_to_end(&mut buf);
            }
            buf
        });
        let err_h = s.spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut r) = stderr_pipe.take() {
                let _ = r.read_to_end(&mut buf);
            }
            buf
        });
        let st = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Ok(None) => {
                    if start.elapsed() >= timeout {
                        let _ = child.kill();
                        let _ = child.wait();
                        break Err("command timed out".to_owned());
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
                Err(e) => break Err(format!("wait failed: {e}")),
            }
        };
        (
            st,
            out_h.join().unwrap_or_default(),
            err_h.join().unwrap_or_default(),
        )
    });
    Ok(std::process::Output {
        status: status_res?,
        stdout,
        stderr,
    })
}

fn probe_with_ffprobe(path: &Path) -> Result<AudioQuality, String> {
    let mut cmd = Command::new("ffprobe");
    cmd.args([
        "-v",
        "error",
        "-show_entries",
        "format=duration,bit_rate:stream=codec_type,codec_name,sample_rate,channels,bits_per_raw_sample,bits_per_sample",
        "-of",
        "json",
    ])
    .arg(path);
    let out = run_cmd_timeout(cmd, Duration::from_secs(30))?;
    if !out.status.success() {
        return Err("unsupported or unreadable audio".to_owned());
    }
    let data: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|_| "unsupported or unreadable audio")?;
    let stream = data
        .get("streams")
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            arr.iter()
                .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("audio"))
        })
        .ok_or_else(|| "unsupported or unreadable audio".to_owned())?;
    let fmt = data.get("format");
    let parse_i32 = |v: Option<&serde_json::Value>| -> Option<i32> {
        let v = v?;
        v.as_i64()
            .and_then(|x| i32::try_from(x).ok())
            .or_else(|| v.as_str()?.trim().parse::<i32>().ok())
    };
    let parse_f64 = |v: Option<&serde_json::Value>| -> Option<f64> {
        let v = v?;
        v.as_f64()
            .or_else(|| v.as_str()?.trim().parse::<f64>().ok())
    };
    let size = fs::metadata(path)
        .map_err(|e| format!("stat failed: {e}"))?
        .len() as i64;
    let codec = stream
        .get("codec_name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_else(|| "unknown".to_owned());
    let sample_rate = parse_i32(stream.get("sample_rate"));
    let channels = parse_i32(stream.get("channels"));
    let bit_depth = parse_i32(stream.get("bits_per_raw_sample"))
        .or_else(|| parse_i32(stream.get("bits_per_sample")));
    let duration = parse_f64(fmt.and_then(|f| f.get("duration")));
    let mut bitrate = parse_i32(fmt.and_then(|f| f.get("bit_rate"))).map(|b| b / 1000);
    let lossless = codec == "flac" || codec == "alac" || codec.starts_with("pcm_");
    if lossless && let (Some(sr), Some(bits), Some(ch)) = (sample_rate, bit_depth, channels) {
        bitrate = Some(((sr as i64 * bits as i64 * ch as i64) as f64 / 1000.0).round() as i32);
    }
    if bitrate.is_none()
        && let Some(d) = duration
        && d > 0.0
    {
        bitrate = Some(((size as f64 * 8.0 / d) / 1000.0).round() as i32);
    }
    Ok(AudioQuality {
        codec: Some(codec),
        bitrate_kbps: bitrate,
        sample_rate,
        bit_depth,
        channels,
        lossless,
        tier: tier_for(bitrate, lossless),
        bytes: size,
        duration_sec: duration.map(|d| d as f32),
        error: None,
    })
}

/// Probe audio header via `lofty`, falling back to `ffprobe` for fragmented containers.
pub fn probe_file_with_ffprobe_fallback(path: &Path) -> Result<AudioQuality, String> {
    match probe_file(path) {
        Ok(q) => Ok(q),
        Err(_) => probe_with_ffprobe(path),
    }
}

/// Verify audio header and full frame decode via `ffmpeg -v error -i <path> -f null -`.
pub fn verify_file(path: &Path) -> Result<AudioQuality, String> {
    let info = probe_file_with_ffprobe_fallback(path)?;
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "null", "-"]);
    match run_cmd_timeout(cmd, Duration::from_secs(30)) {
        Ok(out) if !out.status.success() => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let last = stderr
                .lines()
                .map(str::trim)
                .rfind(|s| !s.is_empty())
                .unwrap_or("decode error");
            let end = last.floor_char_boundary(200);
            Err(format!("corrupt audio stream: {}", &last[..end]))
        }
        Ok(_) => Ok(info),
        Err(e) if e.contains("No such file") => Ok(info),
        Err(e) => Err(format!("audio decode verification failed: {e}")),
    }
}

pub async fn upsert_track_quality(
    pool: &PgPool,
    track_id: i64,
    local_source_id: i64,
    q: &AudioQuality,
) -> Result<(), sqlx::Error> {
    sqlx::query(
        r#"
        INSERT INTO track_quality
            (track_id, local_source_id, file_path, codec, bitrate_kbps, sample_rate, bit_depth,
             channels, lossless, tier, bytes, duration_sec, error, measured_at)
        VALUES ($1, $2, COALESCE((SELECT file_path FROM track_sources WHERE id = $2), ''),
                $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, NOW())
        ON CONFLICT (track_id) DO UPDATE SET
            local_source_id = EXCLUDED.local_source_id,
            file_path = EXCLUDED.file_path,
            codec = EXCLUDED.codec,
            bitrate_kbps = EXCLUDED.bitrate_kbps,
            sample_rate = EXCLUDED.sample_rate,
            bit_depth = EXCLUDED.bit_depth,
            channels = EXCLUDED.channels,
            lossless = EXCLUDED.lossless,
            tier = EXCLUDED.tier,
            bytes = EXCLUDED.bytes,
            duration_sec = EXCLUDED.duration_sec,
            error = EXCLUDED.error,
            measured_at = NOW()
        "#,
    )
    .bind(track_id)
    .bind(local_source_id)
    .bind(&q.codec)
    .bind(q.bitrate_kbps)
    .bind(q.sample_rate)
    .bind(q.bit_depth)
    .bind(q.channels)
    .bind(q.lossless)
    .bind(q.tier as i16)
    .bind(q.bytes)
    .bind(q.duration_sec)
    .bind(&q.error)
    .execute(pool)
    .await?;
    Ok(())
}

#[derive(Debug, Clone)]
pub struct ArchivedCopy {
    pub source_id: i64,
    pub old_path: String,
    pub archived_path: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct QuarantineResult {
    pub moved: usize,
    pub bytes: u64,
    pub archived: Vec<ArchivedCopy>,
}

fn move_cross_device(src: &Path, dst: &Path) -> Result<(), std::io::Error> {
    if let Err(err) = fs::rename(src, dst) {
        if err.raw_os_error() == Some(18) {
            fs::copy(src, dst)?;
            let _ = fs::remove_file(src);
            return Ok(());
        }
        return Err(err);
    }
    Ok(())
}

/// Move superseded local copies into `<music_dir>/_orphaned/<subdir>/` and drop stale rows.
pub async fn quarantine_old_copies(
    pool: &PgPool,
    settings: &Settings,
    track_id: i64,
    keep_path: &Path,
    include_permanent: bool,
    subdir: &str,
    prefix: &str,
) -> Result<QuarantineResult, sqlx::Error> {
    let keep = keep_path.to_string_lossy().into_owned();
    let rows = sqlx::query(
        r#"
        SELECT id, file_path, permanent
        FROM track_sources
        WHERE track_id = $1 AND connector = 'local' AND file_path IS DISTINCT FROM $2
        "#,
    )
    .bind(track_id)
    .bind(&keep)
    .fetch_all(pool)
    .await?;

    let q_root = settings.music_dir.join("_orphaned").join(subdir);
    let mut moved = 0usize;
    let mut bytes_moved = 0_u64;
    let mut archived = Vec::new();

    for row in rows {
        let sid: i64 = row.try_get("id")?;
        let permanent: bool = row.try_get("permanent").unwrap_or(false);
        if permanent && !include_permanent {
            continue;
        }
        let fp_opt: Option<String> = row.try_get("file_path").ok().flatten();
        if let Some(fp_str) = fp_opt {
            let src = Path::new(&fp_str);
            if src.is_file() {
                let fname = src
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| format!("{track_id}.audio"));
                let tag = &Uuid::new_v4().simple().to_string()[..8];
                let dst = q_root.join(format!("{prefix}-{track_id}-{tag}-{fname}"));
                let size = fs::metadata(src).map(|m| m.len()).unwrap_or(0);
                if let Err(err) =
                    fs::create_dir_all(&q_root).and_then(|_| move_cross_device(src, &dst))
                {
                    tracing::warn!(track_id, path = %src.display(), error = %err, "quarantine move failed");
                } else {
                    bytes_moved += size;
                    moved += 1;
                    archived.push(ArchivedCopy {
                        source_id: sid,
                        old_path: fp_str,
                        archived_path: dst.to_string_lossy().into_owned(),
                        bytes: size,
                    });
                }
            }
        }
        if let Err(err) = sqlx::query("DELETE FROM track_sources WHERE id = $1")
            .bind(sid)
            .execute(pool)
            .await
        {
            tracing::warn!(track_id, source_id = sid, error = %err, "failed removing old track_sources row");
        }
    }

    let _ = sqlx::query(
        r#"
        DELETE FROM track_quality q
        WHERE q.track_id = $1
          AND NOT EXISTS (
              SELECT 1 FROM track_sources s
              WHERE s.track_id = $1 AND s.connector = 'local'
          )
        "#,
    )
    .bind(track_id)
    .execute(pool)
    .await;

    Ok(QuarantineResult {
        moved,
        bytes: bytes_moved,
        archived,
    })
}

pub async fn scan_all(pool: &PgPool, limit: i64) -> Result<(usize, usize), sqlx::Error> {
    scan_all_with_options(pool, limit, false).await
}

pub async fn scan_all_with_options(
    pool: &PgPool,
    limit: i64,
    force: bool,
) -> Result<(usize, usize), sqlx::Error> {
    let rows = if force {
        sqlx::query(
            r#"
            SELECT DISTINCT ON (s.track_id) s.id, s.track_id, s.file_path
            FROM track_sources s
            WHERE s.connector = 'local' AND s.available AND s.file_path IS NOT NULL
            ORDER BY s.track_id, s.id DESC
            LIMIT $1
            "#,
        )
        .bind(limit.max(1))
        .fetch_all(pool)
        .await?
    } else {
        sqlx::query(
            r#"
            SELECT DISTINCT ON (s.track_id) s.id, s.track_id, s.file_path
            FROM track_sources s
            LEFT JOIN track_quality q ON q.track_id = s.track_id
            WHERE s.connector = 'local' AND s.available AND s.file_path IS NOT NULL
              AND (q.track_id IS NULL OR q.measured_at IS NULL OR q.error IS NOT NULL)
            ORDER BY s.track_id, s.id DESC
            LIMIT $1
            "#,
        )
        .bind(limit.max(1))
        .fetch_all(pool)
        .await?
    };

    let mut ok_n = 0usize;
    let mut err_n = 0usize;
    for r in rows {
        let sid: i64 = r.try_get("id")?;
        let tid: i64 = r.try_get("track_id")?;
        let fp: String = r.try_get("file_path")?;
        let p = Path::new(&fp).to_path_buf();
        let res = tokio::task::spawn_blocking(move || probe_file(&p)).await;
        match res {
            Ok(Ok(q)) => {
                upsert_track_quality(pool, tid, sid, &q).await?;
                ok_n += 1;
            }
            Ok(Err(e)) => {
                let err_q = AudioQuality {
                    codec: None,
                    bitrate_kbps: None,
                    sample_rate: None,
                    bit_depth: None,
                    channels: None,
                    lossless: false,
                    tier: TIER_UNKNOWN,
                    bytes: fs::metadata(&fp).map(|m| m.len() as i64).unwrap_or(0),
                    duration_sec: None,
                    error: Some(e),
                };
                upsert_track_quality(pool, tid, sid, &err_q).await?;
                err_n += 1;
            }
            Err(_) => err_n += 1,
        }
    }
    Ok((ok_n, err_n))
}
