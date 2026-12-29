//! Spectral and container integrity verification for lossless audio files.
//!
//! Native Rust port of `app/services/lossless.py` using `realfft` for Welch
//! median PSD brickwall detection plus `ffprobe`/`ffmpeg`/`flac` CLI checks.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};

pub const LOSSLESS_CODECS: &[&str] = &[
    "flac",
    "alac",
    "wavpack",
    "ape",
    "pcm_s16le",
    "pcm_s24le",
    "pcm_s32le",
    "pcm_f32le",
    "pcm_s16be",
    "pcm_s24be",
];

// Welch median PSD parameters
pub const PSD_SR: u32 = 44_100;
pub const PSD_NFFT: usize = 8_192;
pub const PSD_HOP: usize = 4_096;
pub const PSD_MAX_FRAMES: usize = 1_200;
pub const REF_BAND_HZ: (f64, f64) = (2_000.0, 8_000.0);
pub const CUTOFF_MIN_HZ: f64 = 10_000.0;
pub const CUTOFF_DROP_DB: f64 = 60.0;
pub const CUTOFF_MIN_SPAN_HZ: f64 = 1_000.0;
pub const HD_BAND_HZ: (f64, f64) = (16_000.0, 20_000.0);
pub const TOTAL_BAND_MAX_HZ: f64 = 20_000.0;

// Calibrated classification thresholds (F0 calibration: 56 real FLAC + 36 MP3->FLAC)
pub const SUSPECT_CUTOFF_MAX_HZ: f64 = 19_200.0;
pub const SUSPECT_CLIFF_MIN_DB_PER_KHZ: f64 = 30.0;
pub const SHELF_DROP_DB: f64 = 40.0;
pub const SHELF_MIN_SPAN_HZ: f64 = 2_000.0;
pub const SHELF_TAIL_FLATNESS_DB: f64 = 6.0;
pub const MIN_STEREO_44K_FLAC_KBPS: i64 = 350;
pub const HONEST_LOSSY_MIN_KBPS: i64 = 192;
pub const HONEST_LOSSY_MIN_CUTOFF_HZ: f64 = 16_000.0;
pub const SAME_MASTER_CUTOFF_TOL_HZ: f64 = 500.0;

// Degenerate "noise fake" detector thresholds
pub const NOISE_FAKE_MIN_FLATNESS: f64 = 0.45;
pub const NOISE_FAKE_MAX_DYN_RANGE_DB: f64 = 2.0;
pub const NOISE_FAKE_FLATNESS_BAND_HZ: (f64, f64) = (100.0, 8_000.0);
pub const DYN_FRAME_SEC: f64 = 0.1;

const FLAC_MD5_UNSET_MARKER: &str = "cannot check md5 signature since it was unset";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LosslessAnalysis {
    pub verdict: String,
    pub codec: Option<String>,
    pub container: Option<String>,
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
    pub bit_depth: Option<u32>,
    pub duration_sec: Option<f64>,
    pub bitrate_kbps: Option<i64>,
    pub bytes: Option<u64>,
    pub decode_ok: bool,
    pub flac_md5_ok: Option<bool>,
    pub flac_md5_unset: bool,
    pub bitrate_anomaly: bool,
    pub ref_db: Option<f64>,
    pub cutoff_hz: Option<f64>,
    pub cliff_db_per_khz: Option<f64>,
    pub hd_energy_ratio: Option<f64>,
    pub hd_median_rel_db: Option<f64>,
    pub crest_db: Option<f64>,
    pub clip_pct: Option<f64>,
    pub flatness: Option<f64>,
    pub dyn_range_db: Option<f64>,
    pub noise_fake: bool,
    pub reason: String,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpectralFeatures {
    pub ref_db: Option<f64>,
    pub cutoff_hz: Option<f64>,
    pub cliff_db_per_khz: Option<f64>,
    pub hd_energy_ratio: Option<f64>,
    pub hd_median_rel_db: Option<f64>,
    pub crest_db: Option<f64>,
    pub clip_pct: Option<f64>,
    pub flatness: Option<f64>,
    pub dyn_range_db: Option<f64>,
    pub noise_fake: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareMode {
    Censored,
    QualityScan,
}

#[derive(Debug, Clone, Copy, Default)]
struct SignalHealth {
    crest_db: Option<f64>,
    clip_pct: Option<f64>,
    dyn_range_db: Option<f64>,
}

fn is_lossless_codec(codec: Option<&str>) -> bool {
    codec.is_some_and(|c| LOSSLESS_CODECS.contains(&c))
}

fn round_digits(value: f64, digits: i32) -> f64 {
    let factor = 10_f64.powi(digits);
    (value * factor).round_ties_even() / factor
}

fn round_opt(value: Option<f64>, digits: i32) -> Option<f64> {
    value.map(|v| round_digits(v, digits))
}

fn round_sig_8(value: f64) -> f64 {
    let s = format!("{value:.8e}");
    s.parse::<f64>().unwrap_or(value)
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let clamped = q.clamp(0.0, 100.0);
    let pos = (clamped / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let w = pos - lo as f64;
        sorted[lo] * (1.0 - w) + sorted[hi] * w
    }
}

fn percentile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut tmp = values.to_vec();
    tmp.sort_by(|a, b| a.total_cmp(b));
    percentile_sorted(&tmp, q)
}

fn median_slice(values: &[f64]) -> f64 {
    percentile(values, 50.0)
}

/// Exact `np.median` on `f32` column slice using `select_nth_unstable_by`.
fn median_f32_mut(buf: &mut [f32]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return buf[0] as f64;
    }
    let mid = n / 2;
    let (_, hi_val, _) = buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi = *hi_val as f64;
    if n % 2 == 1 {
        hi
    } else {
        let lo = buf[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        0.5 * (lo + hi)
    }
}

/// Compute Welch-style median PSD (in dB) across Hann-windowed frames.
///
/// Matches `lossless.py::compute_welch_median_psd`.
pub fn compute_welch_median_psd(
    samples: &[f32],
    sr: u32,
    n_fft: usize,
    hop: usize,
    max_frames: usize,
) -> (Vec<f64>, Vec<f64>) {
    if samples.is_empty() || n_fft < 2 || hop == 0 || max_frames == 0 {
        return (Vec::new(), Vec::new());
    }

    let padded: Vec<f32>;
    let x: &[f32] = if samples.len() < n_fft {
        let mut p = Vec::with_capacity(n_fft);
        p.extend_from_slice(samples);
        p.resize(n_fft, 0.0);
        padded = p;
        &padded
    } else {
        samples
    };

    let denom = (n_fft - 1) as f64;
    let win: Vec<f64> = (0..n_fft)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / denom).cos())
        .collect();
    let win_energy: f64 = win.iter().map(|w| w * w).sum();
    let scale = 1.0 / (win_energy * sr as f64 + 1e-20);

    let n_total = 1 + (x.len() - n_fft) / hop;
    let indices: Vec<usize> = if n_total > max_frames {
        if max_frames == 1 {
            vec![0]
        } else {
            (0..max_frames)
                .map(|i| ((i as f64 * (n_total - 1) as f64) / (max_frames - 1) as f64) as usize)
                .collect()
        }
    } else {
        (0..n_total).collect()
    };

    let n_bins = n_fft / 2 + 1;
    let n_frames = indices.len();
    let mut planner = RealFftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut input = fft.make_input_vec();
    let mut spectrum = fft.make_output_vec();
    let mut scratch = fft.make_scratch_vec();

    // Column-major [bin * n_frames + row] makes per-bin median cache-local.
    let mut power = vec![0_f32; n_bins * n_frames];
    for (row, &frame_idx) in indices.iter().enumerate() {
        let start = frame_idx * hop;
        let frame = &x[start..start + n_fft];
        for i in 0..n_fft {
            input[i] = frame[i] as f64 * win[i];
        }
        if fft
            .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
            .is_err()
        {
            return (Vec::new(), Vec::new());
        }
        for (bin, c) in spectrum.iter().enumerate() {
            let mut p = (c.re * c.re + c.im * c.im) * scale;
            if n_bins > 2 && bin > 0 && bin < n_bins - 1 {
                p *= 2.0;
            }
            power[bin * n_frames + row] = p as f32;
        }
    }

    let mut psd_db = Vec::with_capacity(n_bins);
    for bin in 0..n_bins {
        let start = bin * n_frames;
        let med = median_f32_mut(&mut power[start..start + n_frames]);
        psd_db.push(10.0 * (med + 1e-20).log10());
    }
    let bin_hz = sr as f64 / n_fft as f64;
    let freqs: Vec<f64> = (0..n_bins).map(|k| k as f64 * bin_hz).collect();
    (freqs, psd_db)
}

fn find_cutoff_and_cliff(
    freqs: &[f64],
    psd_db: &[f64],
    ref_db: f64,
    drop_db: f64,
    min_span_hz: f64,
    require_flat_tail: bool,
) -> (Option<f64>, Option<f64>) {
    let bin_hz = if freqs.len() > 1 {
        freqs[1] - freqs[0]
    } else {
        1.0
    };
    let threshold_db = ref_db - drop_db;
    let min_run = (min_span_hz / bin_hz.max(1e-9)).round_ties_even().max(1.0) as usize;

    let hi_indices: Vec<usize> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| (f >= CUTOFF_MIN_HZ).then_some(i))
        .collect();

    let mut cutoff_idx: Option<usize> = None;
    if hi_indices.len() >= min_run {
        let mut run = 0usize;
        for (pos, &idx) in hi_indices.iter().enumerate() {
            if psd_db[idx] <= threshold_db {
                run += 1;
                if run >= min_run {
                    cutoff_idx = Some(hi_indices[pos + 1 - min_run]);
                    break;
                }
            } else {
                run = 0;
            }
        }
    }

    let Some(cutoff_idx) = cutoff_idx else {
        return (None, None);
    };

    let cutoff_hz = freqs[cutoff_idx];
    if require_flat_tail {
        let mut tail: Vec<f64> = freqs
            .iter()
            .zip(psd_db.iter())
            .filter_map(|(&f, &p)| (f >= cutoff_hz + 500.0 && f <= 21_000.0).then_some(p))
            .collect();
        if tail.len() < 4 {
            return (None, None);
        }
        tail.sort_by(|a, b| a.total_cmp(b));
        let spread = percentile_sorted(&tail, 90.0) - percentile_sorted(&tail, 10.0);
        if spread > SHELF_TAIL_FLATNESS_DB {
            return (None, None);
        }
    }

    let win_radius = (1_000.0 / bin_hz).round_ties_even() as isize;
    let win_lo = (cutoff_idx as isize - win_radius).max(0) as usize;
    let win_hi = (cutoff_idx as isize + win_radius).min(freqs.len() as isize - 1) as usize;
    let step_bins = ((250.0 / bin_hz).round_ties_even() as usize).max(1);
    let mut max_slope = 0.0_f64;
    let last_i = win_hi.saturating_sub(step_bins).max(win_lo);
    for i in win_lo..=last_i {
        let j = (i + step_bins).min(win_hi);
        let df_khz = (freqs[j] - freqs[i]) / 1_000.0;
        if df_khz > 0.0 {
            let slope = (psd_db[i] - psd_db[j]) / df_khz;
            if slope > max_slope {
                max_slope = slope;
            }
        }
    }

    let left: Vec<f64> = freqs
        .iter()
        .zip(psd_db.iter())
        .filter_map(|(&f, &p)| (f >= cutoff_hz - 1_000.0 && f < cutoff_hz).then_some(p))
        .collect();
    let right: Vec<f64> = freqs
        .iter()
        .zip(psd_db.iter())
        .filter_map(|(&f, &p)| (f >= cutoff_hz && f <= cutoff_hz + 1_000.0).then_some(p))
        .collect();
    let contrast = if !left.is_empty() && !right.is_empty() {
        median_slice(&left) - median_slice(&right)
    } else {
        0.0
    };

    let cliff = max_slope.max(contrast).max(0.0);
    (Some(cutoff_hz), Some(cliff))
}

fn signal_health_features(samples: &[f32], sr: u32) -> SignalHealth {
    if samples.is_empty() {
        return SignalHealth::default();
    }
    let n = samples.len() as f64;
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f64;
    let mut clip_count = 0usize;
    for &s in samples {
        let v = s as f64;
        let av = v.abs();
        sum_sq += v * v;
        if av > peak {
            peak = av;
        }
        if av >= 0.999 {
            clip_count += 1;
        }
    }
    let rms = (sum_sq / n + 1e-30).sqrt();
    let peak_safe = peak + 1e-30;
    let crest_db = 20.0 * (peak_safe / rms).log10();
    let clip_pct = (clip_count as f64 / n) * 100.0;

    let frame = ((sr as f64 * DYN_FRAME_SEC).round_ties_even() as usize).max(1);
    let n_frames = samples.len() / frame;
    let dyn_range_db = if n_frames >= 8 {
        let mut rms_db = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            let block = &samples[f * frame..(f + 1) * frame];
            let mean_sq =
                block.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / frame as f64;
            rms_db.push(10.0 * (mean_sq + 1e-20).log10());
        }
        rms_db.sort_by(|a, b| a.total_cmp(b));
        Some(percentile_sorted(&rms_db, 95.0) - percentile_sorted(&rms_db, 10.0))
    } else {
        None
    };

    SignalHealth {
        crest_db: Some(round_digits(crest_db, 2)),
        clip_pct: Some(round_digits(clip_pct, 4)),
        dyn_range_db: round_opt(dyn_range_db, 2),
    }
}

/// Extract reference level, brickwall cutoff, HD energy, and signal health features.
pub fn measure_spectral_features(samples: &[f32], sr: u32) -> SpectralFeatures {
    let health = signal_health_features(samples, sr);
    let (freqs, psd_db) = compute_welch_median_psd(samples, sr, PSD_NFFT, PSD_HOP, PSD_MAX_FRAMES);
    if freqs.is_empty() || psd_db.is_empty() {
        return SpectralFeatures {
            crest_db: health.crest_db,
            clip_pct: health.clip_pct,
            dyn_range_db: health.dyn_range_db,
            ..SpectralFeatures::default()
        };
    }

    let lin_psd: Vec<f64> = psd_db.iter().map(|&db| 10_f64.powf(db / 10.0)).collect();
    let band_vals: Vec<f64> = freqs
        .iter()
        .zip(lin_psd.iter())
        .filter_map(|(&f, &p)| {
            (f >= NOISE_FAKE_FLATNESS_BAND_HZ.0 && f <= NOISE_FAKE_FLATNESS_BAND_HZ.1)
                .then_some(p.max(1e-30))
        })
        .collect();
    let flatness = if band_vals.len() >= 4 {
        let denom = band_vals.iter().sum::<f64>() / band_vals.len() as f64;
        if denom > 0.0 {
            let log_mean = band_vals.iter().map(|v| v.ln()).sum::<f64>() / band_vals.len() as f64;
            Some(log_mean.exp() / denom)
        } else {
            None
        }
    } else {
        None
    };

    let noise_fake = flatness.is_some_and(|fl| fl >= NOISE_FAKE_MIN_FLATNESS)
        && health
            .dyn_range_db
            .is_some_and(|dr| dr <= NOISE_FAKE_MAX_DYN_RANGE_DB);

    let ref_vals: Vec<f64> = freqs
        .iter()
        .zip(psd_db.iter())
        .filter_map(|(&f, &p)| (f >= REF_BAND_HZ.0 && f <= REF_BAND_HZ.1).then_some(p))
        .collect();
    if ref_vals.is_empty() {
        return SpectralFeatures {
            flatness: round_opt(flatness, 4),
            noise_fake,
            crest_db: health.crest_db,
            clip_pct: health.clip_pct,
            dyn_range_db: health.dyn_range_db,
            ..SpectralFeatures::default()
        };
    }

    let ref_db = median_slice(&ref_vals);
    let (mut cutoff_hz, mut cliff_db_per_khz) = find_cutoff_and_cliff(
        &freqs,
        &psd_db,
        ref_db,
        CUTOFF_DROP_DB,
        CUTOFF_MIN_SPAN_HZ,
        false,
    );
    if cutoff_hz.is_none() {
        let (shelf_cut, shelf_cliff) = find_cutoff_and_cliff(
            &freqs,
            &psd_db,
            ref_db,
            SHELF_DROP_DB,
            SHELF_MIN_SPAN_HZ,
            true,
        );
        if let (Some(sc), Some(scl)) = (shelf_cut, shelf_cliff)
            && sc < SUSPECT_CUTOFF_MAX_HZ
            && scl >= SUSPECT_CLIFF_MIN_DB_PER_KHZ
        {
            cutoff_hz = Some(sc);
            cliff_db_per_khz = Some(scl);
        }
    }

    let total_energy: f64 = freqs
        .iter()
        .zip(lin_psd.iter())
        .filter(|&(f, _)| (0.0..=TOTAL_BAND_MAX_HZ).contains(f))
        .map(|(_, &p)| p)
        .sum();
    let hd_lin: Vec<f64> = freqs
        .iter()
        .zip(lin_psd.iter())
        .filter_map(|(&f, &p)| (f >= HD_BAND_HZ.0 && f <= HD_BAND_HZ.1).then_some(p))
        .collect();
    let hd_db: Vec<f64> = freqs
        .iter()
        .zip(psd_db.iter())
        .filter_map(|(&f, &p)| (f >= HD_BAND_HZ.0 && f <= HD_BAND_HZ.1).then_some(p))
        .collect();

    let (hd_energy_ratio, hd_median_rel_db) = if total_energy > 0.0 && !hd_lin.is_empty() {
        let ratio = hd_lin.iter().sum::<f64>() / total_energy;
        let rel = median_slice(&hd_db) - ref_db;
        (Some(round_sig_8(ratio)), Some(round_digits(rel, 2)))
    } else {
        (None, None)
    };

    SpectralFeatures {
        ref_db: Some(round_digits(ref_db, 2)),
        cutoff_hz: round_opt(cutoff_hz, 1),
        cliff_db_per_khz: round_opt(cliff_db_per_khz, 2),
        hd_energy_ratio,
        hd_median_rel_db,
        crest_db: health.crest_db,
        clip_pct: health.clip_pct,
        flatness: round_opt(flatness, 4),
        dyn_range_db: health.dyn_range_db,
        noise_fake,
    }
}

/// Classify a decoded lossless track as `verified_clean` or `suspect_lossy_source`.
pub fn classify_lossless_features(
    cutoff_hz: Option<f64>,
    cliff_db_per_khz: Option<f64>,
    _hd_energy_ratio: Option<f64>,
    bitrate_anomaly: bool,
    sample_rate: Option<u32>,
) -> (&'static str, String) {
    if let Some(sr) = sample_rate
        && sr < 40_000
    {
        return ("verified_clean", format!("low_native_sample_rate:{sr}"));
    }

    if let Some(cut) = cutoff_hz
        && cut < SUSPECT_CUTOFF_MAX_HZ
    {
        let cliff = cliff_db_per_khz.unwrap_or(0.0);
        if cliff >= SUSPECT_CLIFF_MIN_DB_PER_KHZ {
            return (
                "suspect_lossy_source",
                format!("brickwall_cutoff:{cut:.0}Hz_cliff:{cliff:.1}dB/kHz"),
            );
        }
    }

    if bitrate_anomaly
        && let Some(cut) = cutoff_hz
        && cut < SUSPECT_CUTOFF_MAX_HZ
        && cliff_db_per_khz.unwrap_or(0.0) >= 15.0
    {
        return (
            "suspect_lossy_source",
            format!("bitrate_anomaly_with_cutoff:{cut:.0}Hz"),
        );
    }

    ("verified_clean", "clean".to_owned())
}

struct CmdOutput {
    ok: bool,
    status_code: Option<i32>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

fn run_command_timeout(mut cmd: Command, timeout: Duration) -> Result<CmdOutput, std::io::Error> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let start = Instant::now();

    let (status_res, out_res, err_res) = std::thread::scope(|s| {
        let out_handle = s.spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut r) = stdout_pipe.take() {
                let _ = r.read_to_end(&mut buf);
            }
            buf
        });
        let err_handle = s.spawn(move || {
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
                        break Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            format!("command timed out after {}s", timeout.as_secs()),
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(15));
                }
                Err(e) => break Err(e),
            }
        };
        let stdout = out_handle.join().unwrap_or_default();
        let stderr = err_handle.join().unwrap_or_default();
        (st, stdout, stderr)
    });

    let status = status_res?;
    Ok(CmdOutput {
        ok: status.success(),
        status_code: status.code(),
        stdout: out_res,
        stderr: err_res,
    })
}

fn json_to_u32(val: Option<&serde_json::Value>) -> Option<u32> {
    let v = val?;
    if let Some(u) = v.as_u64() {
        return u32::try_from(u).ok();
    }
    let s = v.as_str()?.trim();
    if s.is_empty() || s == "N/A" {
        return None;
    }
    s.parse::<u32>().ok()
}

fn json_to_i64(val: Option<&serde_json::Value>) -> Option<i64> {
    let v = val?;
    if let Some(i) = v.as_i64() {
        return Some(i);
    }
    let s = v.as_str()?.trim();
    if s.is_empty() || s == "N/A" {
        return None;
    }
    s.parse::<i64>().ok()
}

fn json_to_f64(val: Option<&serde_json::Value>) -> Option<f64> {
    let v = val?;
    if let Some(f) = v.as_f64() {
        return Some(f);
    }
    let s = v.as_str()?.trim();
    if s.is_empty() || s == "N/A" {
        return None;
    }
    s.parse::<f64>().ok()
}

fn ffprobe_file(path: &Path) -> (serde_json::Value, Vec<String>) {
    let mut cmd = Command::new("ffprobe");
    cmd.args([
        "-v",
        "error",
        "-show_entries",
        "format=duration,bit_rate,format_name:stream=codec_name,codec_type,sample_rate,channels,bit_rate,bits_per_raw_sample,bits_per_sample,sample_fmt",
        "-of",
        "json",
    ])
    .arg(path);
    match run_command_timeout(cmd, Duration::from_secs(60)) {
        Ok(out) => {
            if !out.ok {
                let err_txt = String::from_utf8_lossy(&out.stderr);
                let tail: Vec<String> = err_txt
                    .lines()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .rev()
                    .take(3)
                    .map(ToOwned::to_owned)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                let errs = if tail.is_empty() {
                    vec![format!("ffprobe exited with {:?}", out.status_code)]
                } else {
                    tail
                };
                return (serde_json::Value::Null, errs);
            }
            match serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                Ok(v) => (v, Vec::new()),
                Err(e) => (
                    serde_json::Value::Null,
                    vec![format!("ffprobe invalid json: {e}")],
                ),
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (
            serde_json::Value::Null,
            vec!["ffprobe not found in PATH".to_owned()],
        ),
        Err(e) => (serde_json::Value::Null, vec![format!("ffprobe error: {e}")]),
    }
}

fn verify_decode_ffmpeg(path: &Path) -> (bool, Vec<String>) {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "null", "-"]);
    match run_command_timeout(cmd, Duration::from_secs(180)) {
        Ok(out) => {
            let err_txt = String::from_utf8_lossy(&out.stderr);
            let err_lines: Vec<String> = err_txt
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .collect();
            if !out.ok || !err_lines.is_empty() {
                let tail: Vec<String> = if err_lines.len() > 3 {
                    err_lines[err_lines.len() - 3..].to_vec()
                } else if !err_lines.is_empty() {
                    err_lines
                } else {
                    vec![format!("ffmpeg exited with {:?}", out.status_code)]
                };
                (false, tail)
            } else {
                (true, Vec::new())
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            (false, vec!["ffmpeg not found in PATH".to_owned()])
        }
        Err(e) => (false, vec![format!("ffmpeg decode error: {e}")]),
    }
}

/// Pure-Rust check of the FLAC STREAMINFO 128-bit MD5 signature (all zeros = unset).
fn check_flac_md5_unset_header(path: &Path) -> bool {
    let Ok(mut fh) = std::fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0_u8; 42];
    if fh.read_exact(&mut hdr).is_err() {
        return false;
    }
    if &hdr[0..4] != b"fLaC" {
        return false;
    }
    let block_type = hdr[4] & 0x7f;
    let block_len = ((hdr[5] as usize) << 16) | ((hdr[6] as usize) << 8) | (hdr[7] as usize);
    if block_type != 0 || block_len < 34 {
        return false;
    }
    hdr[26..42].iter().all(|&b| b == 0)
}

fn verify_flac(path: &Path) -> (bool, Option<bool>, bool, Vec<String>) {
    let mut cmd = Command::new("flac");
    cmd.args(["-t", "--no-utf8-convert"]).arg(path);
    match run_command_timeout(cmd, Duration::from_secs(180)) {
        Ok(out) => {
            let stderr_text = String::from_utf8_lossy(&out.stderr);
            let md5_unset = stderr_text.to_lowercase().contains(FLAC_MD5_UNSET_MARKER);
            if out.ok {
                if md5_unset {
                    (true, Some(false), true, Vec::new())
                } else {
                    (true, Some(true), false, Vec::new())
                }
            } else {
                let lines: Vec<String> = stderr_text
                    .lines()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect();
                let tail = if lines.len() > 3 {
                    lines[lines.len() - 3..].to_vec()
                } else if !lines.is_empty() {
                    lines
                } else {
                    vec![format!("flac -t exited with {:?}", out.status_code)]
                };
                (false, Some(false), md5_unset, tail)
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let (decode_ok, errors) = verify_decode_ffmpeg(path);
            let md5_unset = if decode_ok {
                check_flac_md5_unset_header(path)
            } else {
                false
            };
            let md5_ok = if decode_ok { None } else { Some(false) };
            (decode_ok, md5_ok, md5_unset, errors)
        }
        Err(e) => (
            false,
            Some(false),
            false,
            vec![format!("flac -t error: {e}")],
        ),
    }
}

fn decode_mono_pcm(path: &Path, sr: u32) -> Result<Vec<f32>, Vec<String>> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-i"]).arg(path).args([
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        &sr.to_string(),
        "-f",
        "f32le",
        "-",
    ]);
    let out = match run_command_timeout(cmd, Duration::from_secs(180)) {
        Ok(o) => o,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(vec!["ffmpeg not found in PATH".to_owned()]);
        }
        Err(e) => return Err(vec![format!("ffmpeg pcm decode error: {e}")]),
    };
    if !out.ok || out.stdout.is_empty() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        let tail = if !stderr.is_empty() {
            kwhale_core::text::tail_chars(&stderr, 300).to_owned()
        } else {
            format!("ffmpeg pcm decode exited with {:?}", out.status_code)
        };
        return Err(vec![tail]);
    }
    let (chunks, _) = out.stdout.as_chunks::<4>();
    if chunks.is_empty() {
        return Err(vec!["empty decoded PCM stream".to_owned()]);
    }
    Ok(chunks.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// Inspect container integrity, decode health, and spectral cutoff of an audio file.
pub fn analyze_file(path: &Path) -> LosslessAnalysis {
    if !path.is_file() {
        return LosslessAnalysis {
            verdict: "invalid".to_owned(),
            reason: "file_not_found".to_owned(),
            errors: vec![format!("missing file: {}", path.display())],
            ..LosslessAnalysis::default()
        };
    }

    let size_bytes = match std::fs::metadata(path) {
        Ok(m) => m.len(),
        Err(e) => {
            return LosslessAnalysis {
                verdict: "invalid".to_owned(),
                reason: "stat_failed".to_owned(),
                errors: vec![e.to_string()],
                ..LosslessAnalysis::default()
            };
        }
    };
    if size_bytes == 0 {
        return LosslessAnalysis {
            verdict: "invalid".to_owned(),
            bytes: Some(0),
            reason: "empty_file".to_owned(),
            errors: vec!["file is empty".to_owned()],
            ..LosslessAnalysis::default()
        };
    }

    let (probe, probe_errors) = ffprobe_file(path);
    let fmt = probe.get("format");
    let audio_streams: Vec<&serde_json::Value> = probe
        .get("streams")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("audio"))
                .collect()
        })
        .unwrap_or_default();

    let Some(st) = audio_streams.first().copied() else {
        return LosslessAnalysis {
            verdict: "invalid".to_owned(),
            bytes: Some(size_bytes),
            reason: "no_audio_stream".to_owned(),
            errors: if probe_errors.is_empty() {
                vec!["no audio stream found".to_owned()]
            } else {
                probe_errors
            },
            ..LosslessAnalysis::default()
        };
    };

    let codec = st
        .get("codec_name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_lowercase())
        .filter(|s| !s.is_empty());
    let container = fmt
        .and_then(|f| f.get("format_name"))
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned)
        .filter(|s| !s.is_empty());
    let sample_rate = json_to_u32(st.get("sample_rate"));
    let channels = json_to_u32(st.get("channels"));
    let bit_depth = json_to_u32(st.get("bits_per_raw_sample"))
        .or_else(|| json_to_u32(st.get("bits_per_sample")));
    let duration_sec = json_to_f64(fmt.and_then(|f| f.get("duration")));
    let raw_bitrate = json_to_i64(fmt.and_then(|f| f.get("bit_rate")))
        .or_else(|| json_to_i64(st.get("bit_rate")));
    let bitrate_kbps = raw_bitrate
        .filter(|&b| b != 0)
        .map(|b| (b as f64 / 1_000.0).round_ties_even() as i64)
        .or_else(|| {
            duration_sec
                .filter(|&d| d > 0.0)
                .map(|d| ((size_bytes as f64 * 8.0) / d / 1_000.0).round_ties_even() as i64)
        });

    let is_lossless = is_lossless_codec(codec.as_deref());
    let is_raw_flac = codec.as_deref() == Some("flac")
        && container
            .as_deref()
            .is_some_and(|c| c.to_lowercase().contains("flac"));

    let (decode_ok, flac_md5_ok, flac_md5_unset, decode_errors) = if is_raw_flac {
        verify_flac(path)
    } else {
        let (ok, errs) = verify_decode_ffmpeg(path);
        (ok, None, false, errs)
    };

    let bitrate_anomaly = is_lossless
        && sample_rate.is_some_and(|sr| sr >= 44_100)
        && channels.is_some_and(|ch| ch >= 2)
        && bitrate_kbps.is_some_and(|br| br < MIN_STEREO_44K_FLAC_KBPS);

    if !decode_ok {
        return LosslessAnalysis {
            verdict: "invalid".to_owned(),
            codec,
            container,
            sample_rate,
            channels,
            bit_depth,
            duration_sec: round_opt(duration_sec, 3),
            bitrate_kbps,
            bytes: Some(size_bytes),
            decode_ok: false,
            flac_md5_ok,
            flac_md5_unset,
            bitrate_anomaly,
            reason: "decode_or_md5_failed".to_owned(),
            errors: decode_errors,
            ..LosslessAnalysis::default()
        };
    }

    let samples = match decode_mono_pcm(path, PSD_SR) {
        Ok(s) => s,
        Err(pcm_errors) => {
            return LosslessAnalysis {
                verdict: "invalid".to_owned(),
                codec,
                container,
                sample_rate,
                channels,
                bit_depth,
                duration_sec: round_opt(duration_sec, 3),
                bitrate_kbps,
                bytes: Some(size_bytes),
                decode_ok: false,
                flac_md5_ok,
                flac_md5_unset,
                bitrate_anomaly,
                reason: "pcm_decode_failed".to_owned(),
                errors: pcm_errors,
                ..LosslessAnalysis::default()
            };
        }
    };

    let feats = measure_spectral_features(&samples, PSD_SR);
    if feats.noise_fake {
        let fl_str = feats
            .flatness
            .map(|v| v.to_string())
            .unwrap_or_else(|| "None".to_owned());
        let dr_str = feats
            .dyn_range_db
            .map(|v| v.to_string())
            .unwrap_or_else(|| "None".to_owned());
        return LosslessAnalysis {
            verdict: "noise_fake".to_owned(),
            codec,
            container,
            sample_rate,
            channels,
            bit_depth,
            duration_sec: round_opt(duration_sec, 3),
            bitrate_kbps,
            bytes: Some(size_bytes),
            decode_ok: true,
            flac_md5_ok,
            flac_md5_unset,
            bitrate_anomaly,
            ref_db: feats.ref_db,
            cutoff_hz: feats.cutoff_hz,
            cliff_db_per_khz: feats.cliff_db_per_khz,
            hd_energy_ratio: feats.hd_energy_ratio,
            hd_median_rel_db: feats.hd_median_rel_db,
            crest_db: feats.crest_db,
            clip_pct: feats.clip_pct,
            flatness: feats.flatness,
            dyn_range_db: feats.dyn_range_db,
            noise_fake: true,
            reason: format!("noise_fake:flatness={fl_str},dyn_range={dr_str}dB"),
            errors: Vec::new(),
        };
    }

    if !is_lossless {
        let c = codec.as_deref().unwrap_or("unknown");
        return LosslessAnalysis {
            verdict: "not_lossless".to_owned(),
            codec: codec.clone(),
            container,
            sample_rate,
            channels,
            bit_depth,
            duration_sec: round_opt(duration_sec, 3),
            bitrate_kbps,
            bytes: Some(size_bytes),
            decode_ok: true,
            flac_md5_ok: None,
            flac_md5_unset: false,
            bitrate_anomaly: false,
            ref_db: feats.ref_db,
            cutoff_hz: feats.cutoff_hz,
            cliff_db_per_khz: feats.cliff_db_per_khz,
            hd_energy_ratio: feats.hd_energy_ratio,
            hd_median_rel_db: feats.hd_median_rel_db,
            crest_db: feats.crest_db,
            clip_pct: feats.clip_pct,
            flatness: feats.flatness,
            dyn_range_db: feats.dyn_range_db,
            noise_fake: false,
            reason: format!("lossy_codec:{c}"),
            errors: Vec::new(),
        };
    }

    let (verdict, reason) = classify_lossless_features(
        feats.cutoff_hz,
        feats.cliff_db_per_khz,
        feats.hd_energy_ratio,
        bitrate_anomaly,
        sample_rate,
    );
    LosslessAnalysis {
        verdict: verdict.to_owned(),
        codec,
        container,
        sample_rate,
        channels,
        bit_depth,
        duration_sec: round_opt(duration_sec, 3),
        bitrate_kbps,
        bytes: Some(size_bytes),
        decode_ok: true,
        flac_md5_ok,
        flac_md5_unset,
        bitrate_anomaly,
        ref_db: feats.ref_db,
        cutoff_hz: feats.cutoff_hz,
        cliff_db_per_khz: feats.cliff_db_per_khz,
        hd_energy_ratio: feats.hd_energy_ratio,
        hd_median_rel_db: feats.hd_median_rel_db,
        crest_db: feats.crest_db,
        clip_pct: feats.clip_pct,
        flatness: feats.flatness,
        dyn_range_db: feats.dyn_range_db,
        noise_fake: false,
        reason,
        errors: Vec::new(),
    }
}

/// Return whether a lossy candidate is acceptable for censored auto-replacement.
pub fn is_honest_lossy(analysis: &LosslessAnalysis) -> (bool, String) {
    if analysis.verdict == "noise_fake" || analysis.noise_fake {
        let why = if analysis.reason.is_empty() {
            "noise_fake".to_owned()
        } else {
            analysis.reason.clone()
        };
        return (false, why);
    }
    if !analysis.decode_ok {
        return (false, "decode_failed".to_owned());
    }
    let kbps = analysis.bitrate_kbps.unwrap_or(0);
    if kbps < HONEST_LOSSY_MIN_KBPS {
        return (
            false,
            format!("bitrate_below_{HONEST_LOSSY_MIN_KBPS}:{kbps}"),
        );
    }
    if let Some(cut) = analysis.cutoff_hz
        && cut < HONEST_LOSSY_MIN_CUTOFF_HZ
    {
        return (
            false,
            format!(
                "cutoff_below_{}:{cut:.0}",
                HONEST_LOSSY_MIN_CUTOFF_HZ as i64
            ),
        );
    }
    (true, "honest_lossy".to_owned())
}

fn same_cutoff(a: &LosslessAnalysis, b: &LosslessAnalysis) -> bool {
    match (a.cutoff_hz, b.cutoff_hz) {
        (Some(ca), Some(cb)) => (ca - cb).abs() <= SAME_MASTER_CUTOFF_TOL_HZ,
        _ => false,
    }
}

/// Compare candidate lossless verdict against the existing library file (V1).
pub fn compare_with_v1(
    cand: &LosslessAnalysis,
    v1: Option<&LosslessAnalysis>,
    mode: CompareMode,
) -> (String, String) {
    if cand.verdict == "invalid" {
        return ("invalid".to_owned(), cand.reason.clone());
    }
    if cand.verdict == "noise_fake" || cand.noise_fake {
        let why = if cand.reason.is_empty() {
            "noise_fake_audio".to_owned()
        } else {
            cand.reason.clone()
        };
        return ("noise_fake".to_owned(), why);
    }

    let v1_is_lossless = v1.is_some_and(|x| is_lossless_codec(x.codec.as_deref()));

    match mode {
        CompareMode::QualityScan => {
            if cand.verdict == "not_lossless" {
                return ("not_lossless".to_owned(), cand.reason.clone());
            }
            if cand.verdict == "suspect_lossy_source" {
                if let Some(v) = v1
                    && v1_is_lossless
                    && v.verdict == "verified_clean"
                {
                    return (
                        "suspect_lossy_source".to_owned(),
                        "candidate_has_brickwall_absent_in_v1".to_owned(),
                    );
                }
                if let Some(v) = v1
                    && v1_is_lossless
                    && same_cutoff(cand, v)
                {
                    return (
                        "suspect_lossy_source".to_owned(),
                        "same_brickwall_master_not_an_upgrade".to_owned(),
                    );
                }
                return ("suspect_lossy_source".to_owned(), cand.reason.clone());
            }
            ("verified_clean".to_owned(), cand.reason.clone())
        }
        CompareMode::Censored => {
            if cand.verdict == "not_lossless" {
                let (ok, why) = is_honest_lossy(cand);
                let label = if ok { "honest_lossy" } else { "rejected_lossy" };
                return (label.to_owned(), why);
            }
            if cand.verdict == "suspect_lossy_source" {
                if let Some(v) = v1
                    && v1_is_lossless
                    && same_cutoff(cand, v)
                {
                    return (
                        "verified_clean".to_owned(),
                        "same_master_cutoff_as_v1".to_owned(),
                    );
                }
                return ("suspect_lossy_source".to_owned(), cand.reason.clone());
            }
            ("verified_clean".to_owned(), cand.reason.clone())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn next_f64(&mut self) -> f64 {
            let bits = (self.next_u64() >> 11) as f64;
            bits / (1_u64 << 53) as f64
        }
        fn next_normal(&mut self) -> f64 {
            let u1 = self.next_f64().max(1e-12);
            let u2 = self.next_f64();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "kwhale_lossless_test_{label}_{}",
                uuid::Uuid::new_v4().simple()
            ));
            std::fs::create_dir_all(&p).expect("create tempdir");
            Self(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn has_ffmpeg() -> bool {
        Command::new("ffmpeg")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    fn has_ffprobe() -> bool {
        Command::new("ffprobe")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    fn write_wav_stereo(path: &Path, samples: &[f32], sr: u32) {
        let mut pcm = Vec::with_capacity(samples.len() * 4);
        for &s in samples {
            let clamped = s.clamp(-1.0, 1.0);
            let v = (clamped * 32_767.0) as i16;
            let bytes = v.to_le_bytes();
            pcm.extend_from_slice(&bytes);
            pcm.extend_from_slice(&bytes);
        }
        let channels = 2_u16;
        let bits = 16_u16;
        let byte_rate = sr * channels as u32 * (bits / 8) as u32;
        let block_align = channels * (bits / 8);
        let data_len = pcm.len() as u32;
        let mut buf = Vec::with_capacity(44 + pcm.len());
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_len).to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16_u32.to_le_bytes());
        buf.extend_from_slice(&1_u16.to_le_bytes());
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sr.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&bits.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_len.to_le_bytes());
        buf.extend_from_slice(&pcm);
        std::fs::write(path, buf).expect("write wav");
    }

    fn make_noise_signal(duration_s: f64, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed);
        let n = (PSD_SR as f64 * duration_s) as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / PSD_SR as f64;
            let env = 0.35 + 0.65 * (2.0 * std::f64::consts::PI * 0.23 * t + 0.4).sin().abs();
            out.push((rng.next_normal() * env * 0.12) as f32);
        }
        out
    }

    fn apply_fft_filter<F: Fn(f64) -> f64>(x: &[f32], gain_fn: F) -> Vec<f32> {
        let n = x.len();
        let mut planner = RealFftPlanner::<f64>::new();
        let fwd = planner.plan_fft_forward(n);
        let inv = planner.plan_fft_inverse(n);
        let mut inp: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let mut spec = fwd.make_output_vec();
        fwd.process(&mut inp, &mut spec).expect("rfft");
        let bin_hz = PSD_SR as f64 / n as f64;
        for (k, c) in spec.iter_mut().enumerate() {
            let g = gain_fn(k as f64 * bin_hz);
            c.re *= g;
            c.im *= g;
        }
        let mut out = inv.make_output_vec();
        inv.process(&mut spec, &mut out).expect("irfft");
        let scale = 1.0 / n as f64;
        let mut peak = 0.0_f64;
        for v in &mut out {
            *v *= scale;
            peak = peak.max(v.abs());
        }
        let norm = if peak > 0.9 { 0.9 / peak } else { 1.0 };
        out.into_iter().map(|v| (v * norm) as f32).collect()
    }

    fn run_ffmpeg(args: &[&str]) {
        let st = Command::new("ffmpeg")
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .expect("spawn ffmpeg");
        assert!(
            st.status.success(),
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&st.stderr)
        );
    }

    #[test]
    fn full_band_signal_is_verified_clean() {
        let x = make_noise_signal(6.0, 7);
        let feats = measure_spectral_features(&x, PSD_SR);
        assert!(feats.cutoff_hz.is_none(), "{feats:?}");
        assert!(feats.hd_energy_ratio.is_some_and(|r| r > 0.01), "{feats:?}");
        let (verdict, _) = classify_lossless_features(
            feats.cutoff_hz,
            feats.cliff_db_per_khz,
            feats.hd_energy_ratio,
            false,
            Some(PSD_SR),
        );
        assert_eq!(verdict, "verified_clean");
    }

    #[test]
    fn dark_lofi_smooth_rolloff_is_not_flagged() {
        let base = make_noise_signal(8.0, 11);
        let dark = apply_fft_filter(&base, |f| 1.0 / (1.0 + (f / 4_000.0).powi(2)).powf(1.5));
        let feats = measure_spectral_features(&dark, PSD_SR);
        let (verdict, _) = classify_lossless_features(
            feats.cutoff_hz,
            feats.cliff_db_per_khz,
            feats.hd_energy_ratio,
            false,
            Some(PSD_SR),
        );
        assert_eq!(verdict, "verified_clean", "False positive: {feats:?}");
    }

    #[test]
    fn vintage_gentle_rolloff_below_60db_is_not_flagged() {
        let base = make_noise_signal(8.0, 13);
        let vinyl = apply_fft_filter(&base, |f| (-(f / 4_200.0).powi(2) * 0.6).exp().max(1e-3));
        let feats = measure_spectral_features(&vinyl, PSD_SR);
        let (verdict, _) = classify_lossless_features(
            feats.cutoff_hz,
            feats.cliff_db_per_khz,
            feats.hd_energy_ratio,
            false,
            Some(PSD_SR),
        );
        assert_eq!(verdict, "verified_clean", "False positive: {feats:?}");
    }

    #[test]
    fn loud_floor_shelf_cutoff_is_detected() {
        let base = make_noise_signal(8.0, 29);
        let mut rng = Rng(33);
        let mut sig = apply_fft_filter(&base, |f| if f <= 16_500.0 { 1.0 } else { 1e-4 });
        for s in &mut sig {
            *s += (rng.next_normal() * 4e-4) as f32;
        }
        let feats = measure_spectral_features(&sig, PSD_SR);
        let cut = feats.cutoff_hz.expect("expected cutoff");
        assert!((15_800.0..=17_500.0).contains(&cut), "{feats:?}");
        let (verdict, _) = classify_lossless_features(
            feats.cutoff_hz,
            feats.cliff_db_per_khz,
            feats.hd_energy_ratio,
            false,
            Some(PSD_SR),
        );
        assert_eq!(verdict, "suspect_lossy_source", "{feats:?}");
    }

    #[test]
    fn brickwall_cutoff_is_detected() {
        for cutoff in [16_000.0_f64, 18_000.0_f64] {
            let base = make_noise_signal(8.0, 19);
            let sig = apply_fft_filter(&base, |f| if f <= cutoff { 1.0 } else { 1e-4 });
            let feats = measure_spectral_features(&sig, PSD_SR);
            let cut = feats.cutoff_hz.expect("expected cutoff");
            assert!(
                (cut - cutoff).abs() <= 400.0,
                "cutoff={cutoff} feats={feats:?}"
            );
            assert!(
                feats.cliff_db_per_khz.is_some_and(|c| c >= 30.0),
                "cutoff={cutoff} feats={feats:?}"
            );
            let (verdict, _) = classify_lossless_features(
                feats.cutoff_hz,
                feats.cliff_db_per_khz,
                feats.hd_energy_ratio,
                false,
                Some(PSD_SR),
            );
            assert_eq!(verdict, "suspect_lossy_source");
        }
    }

    #[test]
    fn ffmpeg_clean_flac_and_mp3_transcodes() {
        if !has_ffmpeg() {
            return;
        }
        let tmp = TempDir::new("flac_mp3");
        let wav_path = tmp.path().join("clean.wav");
        let clean_flac = tmp.path().join("clean.flac");
        write_wav_stereo(&wav_path, &make_noise_signal(6.0, 23), PSD_SR);

        run_ffmpeg(&[
            "-v",
            "error",
            "-y",
            "-i",
            wav_path.to_str().unwrap(),
            "-c:a",
            "flac",
            clean_flac.to_str().unwrap(),
        ]);
        let res_clean = analyze_file(&clean_flac);
        assert!(res_clean.decode_ok, "{res_clean:?}");
        assert_eq!(res_clean.verdict, "verified_clean", "{res_clean:?}");

        for kbps in [128, 192] {
            let mp3_path = tmp.path().join(format!("src_{kbps}.mp3"));
            let fake_flac = tmp.path().join(format!("fake_{kbps}.flac"));
            let br = format!("{kbps}k");
            run_ffmpeg(&[
                "-v",
                "error",
                "-y",
                "-i",
                wav_path.to_str().unwrap(),
                "-c:a",
                "libmp3lame",
                "-b:a",
                &br,
                mp3_path.to_str().unwrap(),
            ]);
            run_ffmpeg(&[
                "-v",
                "error",
                "-y",
                "-i",
                mp3_path.to_str().unwrap(),
                "-c:a",
                "flac",
                fake_flac.to_str().unwrap(),
            ]);
            let res_fake = analyze_file(&fake_flac);
            assert!(res_fake.decode_ok, "{kbps}k: {res_fake:?}");
            assert_eq!(
                res_fake.verdict, "suspect_lossy_source",
                "{kbps}k: {res_fake:?}"
            );
        }

        let mp3_320 = tmp.path().join("direct_320.mp3");
        run_ffmpeg(&[
            "-v",
            "error",
            "-y",
            "-i",
            wav_path.to_str().unwrap(),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "320k",
            mp3_320.to_str().unwrap(),
        ]);
        let res_320 = analyze_file(&mp3_320);
        assert_eq!(res_320.verdict, "not_lossless");
        assert!(is_honest_lossy(&res_320).0, "{res_320:?}");

        let res_128 = analyze_file(&tmp.path().join("src_128.mp3"));
        assert_eq!(res_128.verdict, "not_lossless");
        assert!(!is_honest_lossy(&res_128).0, "{res_128:?}");
    }

    #[test]
    fn m4a_wrapped_flac_is_verified_clean() {
        if !has_ffmpeg() {
            return;
        }
        let tmp = TempDir::new("m4a_flac");
        let wav_path = tmp.path().join("clean.wav");
        let m4a_flac = tmp.path().join("wrapped.m4a");
        write_wav_stereo(&wav_path, &make_noise_signal(6.0, 41), PSD_SR);
        run_ffmpeg(&[
            "-v",
            "error",
            "-y",
            "-i",
            wav_path.to_str().unwrap(),
            "-c:a",
            "flac",
            "-strict",
            "-2",
            "-f",
            "mp4",
            m4a_flac.to_str().unwrap(),
        ]);
        let res = analyze_file(&m4a_flac);
        assert_eq!(res.codec.as_deref(), Some("flac"));
        assert!(
            res.container
                .as_deref()
                .is_some_and(|c| !c.to_lowercase().contains("flac"))
        );
        assert!(res.decode_ok, "{res:?}");
        assert!(res.flac_md5_ok.is_none());
        assert_eq!(res.verdict, "verified_clean", "{res:?}");
    }

    #[test]
    fn corrupt_flac_is_invalid() {
        if !has_ffmpeg() {
            return;
        }
        let tmp = TempDir::new("corrupt_flac");
        let wav_path = tmp.path().join("src.wav");
        let flac_path = tmp.path().join("src.flac");
        let broken_path = tmp.path().join("broken.flac");
        write_wav_stereo(&wav_path, &make_noise_signal(5.0, 31), PSD_SR);
        run_ffmpeg(&[
            "-v",
            "error",
            "-y",
            "-i",
            wav_path.to_str().unwrap(),
            "-c:a",
            "flac",
            flac_path.to_str().unwrap(),
        ]);
        let data = std::fs::read(&flac_path).expect("read flac");
        let cut = (data.len() / 2).max(100).min(data.len());
        std::fs::write(&broken_path, &data[..cut]).expect("write broken");
        let res = analyze_file(&broken_path);
        assert_eq!(res.verdict, "invalid");
        assert!(!res.decode_ok);
    }

    #[test]
    fn constant_clipped_noise_is_flagged_noise_fake() {
        if !has_ffmpeg() || !has_ffprobe() {
            return;
        }
        let tmp = TempDir::new("noise_fake");
        let mut rng = Rng(11);
        let n = PSD_SR as usize * 4;
        let fake: Vec<f32> = (0..n)
            .map(|_| (rng.next_normal() * 2.0).clamp(-1.0, 1.0) as f32)
            .collect();
        let wav_path = tmp.path().join("fake.wav");
        write_wav_stereo(&wav_path, &fake, PSD_SR);

        let res = analyze_file(&wav_path);
        assert_eq!(res.verdict, "noise_fake", "{res:?}");
        assert!(res.noise_fake);
        assert!(res.decode_ok);
        assert!(res.flatness.is_some_and(|v| v >= NOISE_FAKE_MIN_FLATNESS));
        assert!(
            res.dyn_range_db
                .is_some_and(|v| v <= NOISE_FAKE_MAX_DYN_RANGE_DB)
        );

        let (v, why) = compare_with_v1(&res, None, CompareMode::Censored);
        assert_eq!(v, "noise_fake");
        assert!(why.starts_with("noise_fake"), "{why}");
        let (v2, _) = compare_with_v1(&res, None, CompareMode::QualityScan);
        assert_eq!(v2, "noise_fake");
        assert!(!is_honest_lossy(&res).0);
    }

    #[test]
    fn dynamic_music_like_signal_is_not_noise_fake() {
        let x = make_noise_signal(6.0, 7);
        let feats = measure_spectral_features(&x, PSD_SR);
        assert!(feats.flatness.is_some());
        assert!(
            feats
                .dyn_range_db
                .is_some_and(|v| v > NOISE_FAKE_MAX_DYN_RANGE_DB)
        );
        assert!(!feats.noise_fake);
    }

    #[test]
    fn compare_with_v1_modes() {
        let clean_v1 = LosslessAnalysis {
            verdict: "verified_clean".to_owned(),
            codec: Some("flac".to_owned()),
            decode_ok: true,
            ..LosslessAnalysis::default()
        };
        let cutoff_v1 = LosslessAnalysis {
            verdict: "suspect_lossy_source".to_owned(),
            codec: Some("flac".to_owned()),
            decode_ok: true,
            cutoff_hz: Some(17_500.0),
            cliff_db_per_khz: Some(35.0),
            ..LosslessAnalysis::default()
        };
        let cutoff_cand = LosslessAnalysis {
            verdict: "suspect_lossy_source".to_owned(),
            codec: Some("flac".to_owned()),
            decode_ok: true,
            cutoff_hz: Some(17_600.0),
            cliff_db_per_khz: Some(36.0),
            ..LosslessAnalysis::default()
        };

        assert_eq!(
            compare_with_v1(&cutoff_cand, Some(&clean_v1), CompareMode::QualityScan).0,
            "suspect_lossy_source"
        );
        assert_eq!(
            compare_with_v1(&cutoff_cand, Some(&clean_v1), CompareMode::Censored).0,
            "suspect_lossy_source"
        );

        let (v, why) = compare_with_v1(&cutoff_cand, Some(&cutoff_v1), CompareMode::QualityScan);
        assert_eq!(v, "suspect_lossy_source");
        assert!(why.contains("not_an_upgrade"), "{why}");
        let (v2, why2) = compare_with_v1(&cutoff_cand, Some(&cutoff_v1), CompareMode::Censored);
        assert_eq!(v2, "verified_clean");
        assert!(why2.contains("same_master"), "{why2}");
    }
}
