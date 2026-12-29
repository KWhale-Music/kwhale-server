//! Small stdlib/ffmpeg helpers shared by replacement v3 connectors and verifier.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProbeInfo {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub duration_sec: Option<f64>,
    pub bitrate_kbps: Option<i32>,
    pub codec: Option<String>,
    pub sample_rate: Option<i32>,
    pub bit_depth: Option<i32>,
    #[serde(default)]
    pub tags: BTreeMap<String, String>,
}

/// Compute lowercase hex SHA-256 of a local file using a 1 MiB streaming buffer.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut fh = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 1 << 20];
    loop {
        let n = fh.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn run_cmd_timeout(mut cmd: Command, timeout: Duration) -> Result<std::process::Output, String> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("spawn:{e}"))?;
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
                        break Err("timeout".to_owned());
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
                Err(e) => break Err(format!("wait:{e}")),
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

fn val_to_f64(val: Option<&serde_json::Value>) -> Option<f64> {
    let v = val?;
    v.as_f64()
        .or_else(|| v.as_str()?.trim().parse::<f64>().ok())
}

fn val_to_i32(val: Option<&serde_json::Value>) -> Option<i32> {
    let v = val?;
    v.as_i64()
        .and_then(|x| i32::try_from(x).ok())
        .or_else(|| v.as_str()?.trim().parse::<i32>().ok())
}

/// Return format/codec/tags/duration/bitrate info via `ffprobe` JSON (never panics).
pub fn ffprobe_info(path: &Path, timeout_s: u64) -> ProbeInfo {
    let mut cmd = Command::new("ffprobe");
    cmd.args([
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
    ])
    .arg(path);
    let out = match run_cmd_timeout(cmd, Duration::from_secs(timeout_s.max(5))) {
        Ok(o) => o,
        Err(e) => {
            return ProbeInfo {
                ok: false,
                error: Some(format!("ffprobe_exc:{e}")),
                ..ProbeInfo::default()
            };
        }
    };
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let tail = kwhale_core::text::tail_chars(&stderr, 160);
        return ProbeInfo {
            ok: false,
            error: Some(format!("ffprobe_rc:{:?}:{tail}", out.status.code())),
            ..ProbeInfo::default()
        };
    }
    let data: serde_json::Value = match serde_json::from_slice(&out.stdout) {
        Ok(v) => v,
        Err(_) => {
            return ProbeInfo {
                ok: false,
                error: Some("ffprobe_bad_json".to_owned()),
                ..ProbeInfo::default()
            };
        }
    };

    let fmt = data.get("format");
    let audio_stream = data
        .get("streams")
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            arr.iter()
                .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("audio"))
        });

    let mut tags = BTreeMap::new();
    for map in [
        fmt.and_then(|f| f.get("tags")).and_then(|t| t.as_object()),
        audio_stream
            .and_then(|s| s.get("tags"))
            .and_then(|t| t.as_object()),
    ]
    .into_iter()
    .flatten()
    {
        for (k, v) in map {
            let kl = k.to_lowercase();
            if matches!(
                kl.as_str(),
                "title" | "artist" | "album" | "isrc" | "album_artist" | "date"
            ) && let Some(s) = v.as_str()
            {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    tags.insert(kl, trimmed.to_owned());
                }
            }
        }
    }

    let dur = val_to_f64(fmt.and_then(|f| f.get("duration")))
        .or_else(|| val_to_f64(audio_stream.and_then(|s| s.get("duration"))))
        .unwrap_or(0.0);
    let br = val_to_f64(fmt.and_then(|f| f.get("bit_rate")))
        .or_else(|| val_to_f64(audio_stream.and_then(|s| s.get("bit_rate"))))
        .map(|b| (b / 1000.0) as i32)
        .filter(|&b| b > 0);
    let codec = audio_stream
        .and_then(|s| s.get("codec_name"))
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned);
    let sample_rate = val_to_i32(audio_stream.and_then(|s| s.get("sample_rate")));
    let bit_depth = val_to_i32(audio_stream.and_then(|s| s.get("bits_per_raw_sample")))
        .or_else(|| val_to_i32(audio_stream.and_then(|s| s.get("bits_per_sample"))));

    ProbeInfo {
        ok: audio_stream.is_some() && dur > 0.0,
        error: None,
        duration_sec: (dur > 0.0).then_some((dur * 1000.0).round() / 1000.0),
        bitrate_kbps: br,
        codec,
        sample_rate,
        bit_depth,
        tags,
    }
}

/// RMS (dBFS) of only the last `seconds` of audio (fast seek, catches silence padding).
pub fn tail_rms_db(path: &Path, seconds: f64, duration_sec: Option<f64>) -> Option<f64> {
    let start_s = duration_sec.map(|d| (d - seconds).max(0.0)).unwrap_or(0.0);
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-nostdin", "-v", "error"]);
    if start_s > 0.0 {
        cmd.args(["-ss", &format!("{start_s:.2}")]);
    }
    cmd.arg("-i").arg(path).args([
        "-t",
        &seconds.to_string(),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "-",
    ]);
    let out = run_cmd_timeout(cmd, Duration::from_secs(30)).ok()?;
    if !out.status.success() || out.stdout.len() < 3200 {
        return None;
    }
    let (chunks, _) = out.stdout.as_chunks::<2>();
    if chunks.is_empty() {
        return None;
    }
    let sum_sq: f64 = chunks
        .iter()
        .map(|b| {
            let v = i16::from_le_bytes(*b) as f64 / 32_768.0;
            v * v
        })
        .sum();
    let rms = (sum_sq / chunks.len() as f64).sqrt();
    let db = 20.0 * (rms + 1e-12).log10();
    Some((db * 100.0).round() / 100.0)
}
