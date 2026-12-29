//! Deterministic replacement verifier: GigaAM SSL embeddings + FFT bass gate.
//!
//! Native Rust port of `app/services/replacement/verifier.py` (zero `unsafe`).
//! Curve algorithm matches the validated frame-cosine method (40 ms frame step,
//! 1 s windows / 0.2 s hop, anchor-lag alignment, MAD threshold capped at 0.14)
//! plus an FFT bass-band (30–150 Hz) envelope correlation check.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, bail};
use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::gigaam_ffi::{
    EncodeManifest, EncodeManifestItem, EncodeSummary, load_npz, read_wav16_mono, save_npz,
};

pub const PARAMS_VERSION: &str = "gigaam-ssl-v1";
const DEFAULT_MIN_BG_COS: f64 = 0.85;
const DEFAULT_QUALITY_MIN_BG_COS: f64 = 0.90;
const DEFAULT_MIN_BASS_CORR: f64 = 0.75;
const DEFAULT_EMB_TTL_HOURS: f64 = 24.0;
const VERDICT_TTL_SECS: u64 = 7 * 86_400;

// ══════════════════════════════════════════════════════════════════════════════
// Data types
// ══════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone)]
pub struct Matrix2D {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Matrix2D {
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != rows * cols {
            bail!("Matrix2D shape mismatch: {} != {rows}*{cols}", data.len());
        }
        Ok(Self { rows, cols, data })
    }

    pub fn row(&self, r: usize) -> &[f32] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    pub fn transpose(&self) -> Self {
        let mut out = vec![0_f32; self.rows * self.cols];
        for r in 0..self.rows {
            let src = self.row(r);
            for (c, &v) in src.iter().enumerate() {
                out[c * self.rows + r] = v;
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data: out,
        }
    }

    pub fn l2norm_rows(&self) -> Self {
        let mut out = Vec::with_capacity(self.data.len());
        for r in 0..self.rows {
            let row = self.row(r);
            let norm_sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let denom = norm_sq.sqrt().max(1e-9) as f32;
            for &v in row {
                out.push(v / denom);
            }
        }
        Self {
            rows: self.rows,
            cols: self.cols,
            data: out,
        }
    }

    /// Linearly interpolate rows at fractional indices (clamped to `[0, rows-1]`).
    fn interp_row_into(&self, pos: f64, dst: &mut [f32]) {
        let max_idx = (self.rows.saturating_sub(1)) as f64;
        let clamped = pos.clamp(0.0, max_idx);
        let idx0 = clamped.floor() as usize;
        let idx1 = (idx0 + 1).min(self.rows - 1);
        let w = (clamped - idx0 as f64) as f32;
        let inv = 1.0 - w;
        let r0 = self.row(idx0);
        let r1 = self.row(idx1);
        for c in 0..self.cols {
            dst[c] = r0[c] * inv + r1[c] * w;
        }
    }

    fn interp_rows(&self, positions: &[f64]) -> Self {
        let mut data = vec![0_f32; positions.len() * self.cols];
        for (i, &p) in positions.iter().enumerate() {
            let dst = &mut data[i * self.cols..(i + 1) * self.cols];
            self.interp_row_into(p, dst);
        }
        Self {
            rows: positions.len(),
            cols: self.cols,
            data,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurveParams {
    pub dt_s: f64,
    pub window_s: f64,
    pub hop_s: f64,
    pub residual_tolerance_s: f64,
    pub median_cos: f64,
    pub mad_sigma: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drop_threshold_raw: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drop_threshold_cap: Option<f64>,
    pub drop_threshold: f64,
    pub cos_threshold: f64,
    pub global_lag_s: f64,
    pub min_interval_s: f64,
    pub merge_gap_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurveInterval {
    pub start_s: f64,
    pub end_s: f64,
    pub dur_s: f64,
    pub mean_cos: f64,
    pub min_cos: f64,
    pub drop_vs_median: f64,
    pub mean_lag_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurveResult {
    pub params: CurveParams,
    pub duration_v1_s: f64,
    pub duration_cand_s: f64,
    pub t: Vec<f64>,
    pub cos: Vec<f64>,
    pub lag_s: Vec<f64>,
    pub intervals: Vec<CurveInterval>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BassGateResult {
    pub bass_med_cos: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bass_mean_cos: Option<f64>,
    #[serde(default)]
    pub lag_offset_s: f64,
    pub n_blocks: usize,
    pub bass_ok: bool,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionResult {
    pub passed: bool,
    pub label: String,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WrongVersionDecision {
    pub branch: String,
    pub passed: bool,
    pub label: String,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct EmbeddingItem {
    pub sha: String,
    pub emb: Matrix2D,
    pub dt: f64,
    pub dur: f64,
    pub env: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanupStats {
    pub deleted_now: usize,
    pub deleted_stale: usize,
    pub verdict_cache_expired: usize,
    pub freed_mb: f64,
    pub deleted_sample: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairComparison {
    pub params_version: String,
    pub v1_sha: String,
    pub cand_sha: String,
    pub curve: CurveResult,
    pub bass: BassGateResult,
    pub verdict_cache_hit: bool,
}

#[derive(Debug, Clone)]
pub struct VerifierConfig {
    pub min_bg_cos: f64,
    pub quality_min_bg_cos: f64,
    pub min_bass_corr: f64,
    pub emb_ttl_hours: f64,
    pub tcpp_lib_dir: PathBuf,
    pub tcpp_model_path: PathBuf,
    pub tcpp_device_index: i32,
    pub threads: usize,
    pub batch_size: usize,
}

impl Default for VerifierConfig {
    fn default() -> Self {
        Self {
            min_bg_cos: DEFAULT_MIN_BG_COS,
            quality_min_bg_cos: DEFAULT_QUALITY_MIN_BG_COS,
            min_bass_corr: DEFAULT_MIN_BASS_CORR,
            emb_ttl_hours: DEFAULT_EMB_TTL_HOURS,
            tcpp_lib_dir: PathBuf::from("/opt/tcpp"),
            tcpp_model_path: PathBuf::from("/data/tcpp/gigaam-multilingual-v2-e2e-rnnt-F16.gguf"),
            tcpp_device_index: 0,
            threads: 3,
            batch_size: 4,
        }
    }
}

impl VerifierConfig {
    pub fn from_settings(s: &kwhale_core::config::Settings) -> Self {
        Self {
            min_bg_cos: s.gigaam_min_bg_cos,
            quality_min_bg_cos: s.gigaam_quality_min_bg_cos,
            min_bass_corr: s.gigaam_min_bass_corr,
            emb_ttl_hours: s.gigaam_emb_ttl_hours,
            tcpp_lib_dir: s.tcpp_lib_dir.clone(),
            tcpp_model_path: PathBuf::from(&s.tcpp_model_path),
            tcpp_device_index: s.tcpp_device_index,
            threads: s.gigaam_threads.max(1),
            batch_size: s.gigaam_batch_size.max(1),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AudioInputFile {
    pub sha: String,
    pub path: PathBuf,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RunnerStats {
    pub cache_hits: usize,
    pub computed: usize,
    pub batches: usize,
    pub inference_s_total: f64,
    pub model_load_s_total: f64,
    pub max_peak_rss_mb: f64,
}

// ══════════════════════════════════════════════════════════════════════════════
// Math helpers
// ══════════════════════════════════════════════════════════════════════════════

fn round_n(v: f64, digits: i32) -> f64 {
    let f = 10_f64.powi(digits);
    (v * f).round_ties_even() / f
}

fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    if stop <= start || step <= 0.0 {
        return Vec::new();
    }
    let count = ((stop - start) / step).ceil().max(0.0) as usize;
    (0..count).map(|i| start + i as f64 * step).collect()
}

fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![start];
    }
    let step = (stop - start) / (num - 1) as f64;
    (0..num).map(|i| start + i as f64 * step).collect()
}

fn interp1d(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if xp.is_empty() {
        return 0.0;
    }
    if x <= xp[0] {
        return fp[0];
    }
    let last = xp.len() - 1;
    if x >= xp[last] {
        return fp[last];
    }
    let idx = xp
        .partition_point(|&v| v <= x)
        .saturating_sub(1)
        .min(last - 1);
    let x0 = xp[idx];
    let x1 = xp[idx + 1];
    let span = x1 - x0;
    if span <= 0.0 {
        return fp[idx];
    }
    let w = (x - x0) / span;
    fp[idx] * (1.0 - w) + fp[idx + 1] * w
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut tmp = values.to_vec();
    tmp.sort_by(|a, b| a.total_cmp(b));
    let mid = tmp.len() / 2;
    if tmp.len() % 2 == 1 {
        tmp[mid]
    } else {
        0.5 * (tmp[mid - 1] + tmp[mid])
    }
}

fn normalize_vec(v: &mut [f32]) {
    let norm_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let denom = norm_sq.sqrt().max(1e-9) as f32;
    for x in v {
        *x /= denom;
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

fn mean_window_norm(mat: &Matrix2D, positions: &[f64], dt: f64, buf: &mut [f32], tmp: &mut [f32]) {
    buf.fill(0.0);
    for &t in positions {
        mat.interp_row_into(t / dt, tmp);
        for (dst, &src) in buf.iter_mut().zip(tmp.iter()) {
            *dst += src;
        }
    }
    let inv = 1.0 / positions.len() as f32;
    for dst in buf.iter_mut() {
        *dst *= inv;
    }
    normalize_vec(buf);
}

// ══════════════════════════════════════════════════════════════════════════════
// Pure deterministic verifier math
// ══════════════════════════════════════════════════════════════════════════════

/// Frame-embedding cosine curve and divergence intervals.
///
/// Exact Rust port of `verifier.py::compute_curve`.
pub fn compute_curve(v1_emb: &Matrix2D, cand_emb: &Matrix2D, dt: f64) -> CurveResult {
    let r1 = if v1_emb.rows < v1_emb.cols {
        v1_emb.transpose()
    } else {
        v1_emb.clone()
    };
    let rc = if cand_emb.rows < cand_emb.cols {
        cand_emb.transpose()
    } else {
        cand_emb.clone()
    };
    let v1 = r1.l2norm_rows();
    let c = rc.l2norm_rows();
    let dt = if dt > 0.0 { dt } else { 0.04 };
    let dur1 = v1.rows as f64 * dt;
    let dur2 = c.rows as f64 * dt;

    if dur1 < 2.0 || dur2 < 2.0 || v1.rows == 0 || c.rows == 0 || v1.cols != c.cols {
        return CurveResult {
            params: CurveParams {
                dt_s: dt,
                window_s: 1.0,
                hop_s: 0.2,
                residual_tolerance_s: 0.2,
                median_cos: 0.0,
                mad_sigma: 1.0,
                drop_threshold_raw: None,
                drop_threshold_cap: None,
                drop_threshold: 0.08,
                cos_threshold: -0.08,
                global_lag_s: 0.0,
                min_interval_s: 0.3,
                merge_gap_s: 0.5,
            },
            duration_v1_s: round_n(dur1, 2),
            duration_cand_s: round_n(dur2, 2),
            t: Vec::new(),
            cos: Vec::new(),
            lag_s: Vec::new(),
            intervals: Vec::new(),
            error: Some("too_short_for_curve".to_owned()),
        };
    }

    let dim = v1.cols;
    let mut row_tmp = vec![0_f32; dim];

    // 1) Coarse global lag on 0.5 s samples.
    let t_min = 5.0_f64.min(dur1 * 0.2);
    let ts_coarse = arange(t_min, (t_min + 0.5).max(dur1 - t_min), 0.5);
    let pos_coarse: Vec<f64> = ts_coarse.iter().map(|&t| t / dt).collect();
    let u1_coarse = v1.interp_rows(&pos_coarse).l2norm_rows();
    let lags_global = arange(-12.0, 12.001, 0.05);
    let mut best_lg = 0.0_f64;
    let mut best_sc = -2.0_f64;
    let c_max_pos = (c.rows - 1) as f64;
    for lg in lags_global {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for (i, &tc) in ts_coarse.iter().enumerate() {
            let pos = (tc + lg) / dt;
            if pos >= 0.0 && pos < c_max_pos {
                c.interp_row_into(pos, &mut row_tmp);
                normalize_vec(&mut row_tmp);
                sum += dot_f32(u1_coarse.row(i), &row_tmp);
                count += 1;
            }
        }
        if count >= 5 {
            let sc = sum / count as f64;
            if sc > best_sc {
                best_sc = sc;
                best_lg = lg;
            }
        }
    }

    // 2) Smooth local lag per 6 s anchor block (every 4 s) within +/-1.2 s of global lag.
    let ac_start = 3.0_f64.min(dur1 * 0.25);
    let anchor_centers = arange(ac_start, (ac_start + 0.1).max(dur1 - 3.0), 4.0);
    let mut local_lags = Vec::new();
    let mut anchor_valid = Vec::new();
    for ac in anchor_centers {
        let tb = arange((ac - 2.5).max(0.0), (ac + 2.5).min(dur1), 0.16);
        if tb.len() < 5 {
            continue;
        }
        let pos_b: Vec<f64> = tb.iter().map(|&t| t / dt).collect();
        let u1b = v1.interp_rows(&pos_b);
        let lags = linspace(best_lg - 1.2, best_lg + 1.2, 49);
        let mut best_local_sc = -1e8_f64;
        let mut best_local_lg = best_lg;
        let mut found = false;
        for lg in lags {
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for (i, &t) in tb.iter().enumerate() {
                let ct = t + lg;
                if ct >= 0.0 && ct < dur2 {
                    c.interp_row_into(ct / dt, &mut row_tmp);
                    normalize_vec(&mut row_tmp);
                    sum += dot_f32(u1b.row(i), &row_tmp);
                    count += 1;
                }
            }
            if count >= 5 {
                let sc = sum / count as f64;
                if sc > best_local_sc {
                    best_local_sc = sc;
                    best_local_lg = lg;
                    found = true;
                }
            }
        }
        if found {
            local_lags.push(best_local_lg);
            anchor_valid.push(ac);
        }
    }
    if anchor_valid.is_empty() {
        anchor_valid = vec![0.0, dur1];
        local_lags = vec![best_lg, best_lg];
    }

    // 3) Cosine curve on 1 s windows every 0.2 s (max over residual +/-0.2 s local jitter).
    let tc_start = 1.0_f64.min(dur1 * 0.25);
    let t_centers_all = arange(tc_start, (tc_start + 0.1).max(dur1 - 1.0), 0.2);
    let mut t_kept = Vec::with_capacity(t_centers_all.len());
    let mut cos_vals = Vec::with_capacity(t_centers_all.len());
    let mut lag_kept = Vec::with_capacity(t_centers_all.len());

    let mut u1w = vec![0_f32; dim];
    let mut u2w = vec![0_f32; dim];
    for t in t_centers_all {
        let lg = interp1d(t, &anchor_valid, &local_lags);
        let p1 = arange((t - 0.5).max(0.0), (t + 0.5).min(dur1), dt);
        if p1.len() < 5 {
            continue;
        }
        mean_window_norm(&v1, &p1, dt, &mut u1w, &mut row_tmp);
        let mut best_c: Option<f64> = None;
        for resid in [-0.2_f64, -0.1, 0.0, 0.1, 0.2] {
            let c0 = (t + lg + resid - 0.5).max(0.0);
            let c1 = (t + lg + resid + 0.5).min(dur2);
            if c1 - c0 < 0.2 {
                continue;
            }
            let p2 = arange(c0, c1, dt);
            if p2.len() < 5 {
                continue;
            }
            mean_window_norm(&c, &p2, dt, &mut u2w, &mut row_tmp);
            let val = dot_f32(&u1w, &u2w);
            if best_c.is_none_or(|b| val > b) {
                best_c = Some(val);
            }
        }
        if let Some(bc) = best_c {
            t_kept.push(t);
            cos_vals.push(bc);
            lag_kept.push(lg);
        }
    }

    if cos_vals.is_empty() {
        cos_vals.push(0.0);
        t_kept.push(0.0);
        lag_kept.push(best_lg);
    }

    let med = median_f64(&cos_vals);
    let abs_dev: Vec<f64> = cos_vals.iter().map(|&x| (x - med).abs()).collect();
    let mad_sig = 1.4826 * median_f64(&abs_dev);
    let drop_thr_raw = (4.0 * mad_sig).max(0.08);
    let drop_thr_cap = 0.14;
    let drop_thr = drop_thr_raw.min(drop_thr_cap);
    let thr = med - drop_thr;

    let mut runs: Vec<(f64, f64)> = Vec::new();
    let mut i = 0usize;
    while i < t_kept.len() {
        if cos_vals[i] < thr {
            let mut j = i;
            while j + 1 < t_kept.len() && cos_vals[j + 1] < thr {
                j += 1;
            }
            runs.push((t_kept[i], t_kept[j] + 0.2));
            i = j + 1;
        } else {
            i += 1;
        }
    }

    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (s, e) in runs {
        if let Some(last) = merged.last_mut()
            && s - last.1 < 0.5
        {
            last.1 = e;
        } else {
            merged.push((s, e));
        }
    }

    let mut intervals = Vec::new();
    for (s0, e0) in merged {
        let s_r = (s0 - 0.1).max(0.0);
        let e_r = (e0 + 0.1).min(dur1);
        if e_r - s_r < 0.3 {
            continue;
        }
        let mut vals = Vec::new();
        let mut lgs = Vec::new();
        for ((&tv, &cv), &lv) in t_kept.iter().zip(cos_vals.iter()).zip(lag_kept.iter()) {
            if tv >= s_r - 0.2 && tv <= e_r + 0.2 {
                vals.push(cv);
                lgs.push(lv);
            }
        }
        if vals.is_empty() {
            continue;
        }
        let mean_c = vals.iter().sum::<f64>() / vals.len() as f64;
        let min_c = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let mean_lg = lgs.iter().sum::<f64>() / lgs.len() as f64;
        intervals.push(CurveInterval {
            start_s: round_n(s_r, 2),
            end_s: round_n(e_r, 2),
            dur_s: round_n(e_r - s_r, 2),
            mean_cos: round_n(mean_c, 4),
            min_cos: round_n(min_c, 4),
            drop_vs_median: round_n(med - min_c, 4),
            mean_lag_s: round_n(mean_lg, 3),
        });
    }

    CurveResult {
        params: CurveParams {
            dt_s: dt,
            window_s: 1.0,
            hop_s: 0.2,
            residual_tolerance_s: 0.2,
            median_cos: round_n(med, 4),
            mad_sigma: round_n(mad_sig, 4),
            drop_threshold_raw: Some(round_n(drop_thr_raw, 4)),
            drop_threshold_cap: Some(drop_thr_cap),
            drop_threshold: round_n(drop_thr, 4),
            cos_threshold: round_n(thr, 4),
            global_lag_s: round_n(best_lg, 3),
            min_interval_s: 0.3,
            merge_gap_s: 0.5,
        },
        duration_v1_s: round_n(dur1, 2),
        duration_cand_s: round_n(dur2, 2),
        t: t_kept.into_iter().map(|v| round_n(v, 2)).collect(),
        cos: cos_vals.into_iter().map(|v| round_n(v, 4)).collect(),
        lag_s: lag_kept.into_iter().map(|v| round_n(v, 3)).collect(),
        intervals,
        error: None,
    }
}

/// FFT bandpass filter with raised-cosine 10 Hz transition skirts (handles odd/even lengths).
pub fn bandpass_fft(x: &[f32], lo: f64, hi: f64, sr: u32) -> Vec<f32> {
    let n = x.len();
    if n < 2 {
        return x.to_vec();
    }
    let mut planner = RealFftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(n);
    let inv = planner.plan_fft_inverse(n);
    let mut inp: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let mut spec = fwd.make_output_vec();
    if fwd.process(&mut inp, &mut spec).is_err() {
        return vec![0_f32; n];
    }

    let bin_hz = sr as f64 / n as f64;
    let pi = std::f64::consts::PI;
    for (k, c) in spec.iter_mut().enumerate() {
        let f = k as f64 * bin_hz;
        let g = if f >= lo && f <= hi {
            1.0
        } else if f >= lo - 10.0 && f < lo {
            0.5 * (1.0 - (pi * (f - (lo - 10.0)) / 10.0).cos())
        } else if f > hi && f <= hi + 10.0 {
            0.5 * (1.0 + (pi * (f - hi) / 10.0).cos())
        } else {
            0.0
        };
        c.re *= g;
        c.im *= g;
    }

    let mut out = inv.make_output_vec();
    if inv.process(&mut spec, &mut out).is_err() {
        return vec![0_f32; n];
    }
    let scale = 1.0 / n as f64;
    out.into_iter().map(|v| (v * scale) as f32).collect()
}

/// 20 ms RMS log-envelope of the FFT-bandpassed 30–150 Hz signal.
pub fn bass_envelope(pcm: &[f32], sr: u32, lo: f64, hi: f64) -> Vec<f32> {
    let la = bandpass_fft(pcm, lo, hi, sr);
    let hop = (sr as f64 * 0.02) as usize;
    if hop == 0 {
        return Vec::new();
    }
    let n_blocks = la.len() / hop;
    if n_blocks < 50 {
        return Vec::new();
    }
    let mut env = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let chunk = &la[b * hop..(b + 1) * hop];
        let mean_sq = chunk.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / hop as f64;
        let rms = (mean_sq + 1e-12).sqrt();
        env.push((rms * 50.0).ln_1p() as f32);
    }
    env
}

fn pearson_corr(a: &[f32], b: &[f32]) -> Option<f64> {
    let n = a.len();
    if n == 0 || n != b.len() {
        return None;
    }
    let ma = a.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let mb = b.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let mut cov = 0.0_f64;
    let mut va = 0.0_f64;
    let mut vb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = x as f64 - ma;
        let dy = y as f64 - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    let std_a = (va / n as f64).sqrt();
    let std_b = (vb / n as f64).sqrt();
    if std_a < 1e-4 || std_b < 1e-4 {
        return None;
    }
    Some(cov / (va.sqrt() * vb.sqrt()))
}

pub fn compute_bass_gate(
    pcm_v1: &[f32],
    pcm_cand: &[f32],
    curve: &CurveResult,
    sr: u32,
    lo: f64,
    hi: f64,
    exclude_intervals: bool,
) -> BassGateResult {
    let ea = bass_envelope(pcm_v1, sr, lo, hi);
    let eb = bass_envelope(pcm_cand, sr, lo, hi);
    compute_bass_gate_from_env(&ea, &eb, curve, exclude_intervals)
}

/// Envelope correlation around embedding global lag outside divergence intervals.
pub fn compute_bass_gate_from_env(
    ea: &[f32],
    eb: &[f32],
    curve: &CurveResult,
    exclude_intervals: bool,
) -> BassGateResult {
    let hop_rate = 50.0_f64;
    if ea.len() < 100 || eb.len() < 100 {
        return BassGateResult {
            bass_med_cos: None,
            bass_mean_cos: None,
            lag_offset_s: 0.0,
            n_blocks: 0,
            bass_ok: true,
            note: "too_short".to_owned(),
        };
    }

    let lg_frames = curve.params.global_lag_s;
    let max_lag = (3.0 * hop_rate) as isize;
    let center_k = (lg_frames * hop_rate).round_ties_even() as isize;

    let mean_a = ea.iter().map(|&v| v as f64).sum::<f64>() / ea.len() as f64;
    let mean_b = eb.iter().map(|&v| v as f64).sum::<f64>() / eb.len() as f64;
    let ea_z: Vec<f64> = ea.iter().map(|&v| v as f64 - mean_a).collect();
    let eb_z: Vec<f64> = eb.iter().map(|&v| v as f64 - mean_b).collect();

    let mut best_k = center_k;
    let mut best_cc = -1e18_f64;
    for k in (center_k - max_lag)..=(center_k + max_lag) {
        let sa = (-k).max(0) as usize;
        let sb = k.max(0) as usize;
        if sa >= ea_z.len() || sb >= eb_z.len() {
            continue;
        }
        let nn = (ea_z.len() - sa).min(eb_z.len() - sb);
        if nn < 100 {
            continue;
        }
        let mut cc = 0.0_f64;
        for i in 0..nn {
            cc += ea_z[sa + i] * eb_z[sb + i];
        }
        if cc > best_cc {
            best_cc = cc;
            best_k = k;
        }
    }

    let mut b_corrs = Vec::new();
    let dur = (ea.len() as f64 / hop_rate)
        .min(eb.len() as f64 / hop_rate - (best_k as f64 / hop_rate).abs());
    let win = hop_rate as usize;
    for t0 in arange(2.0, 2.1_f64.max(dur - 2.0), 1.0) {
        if exclude_intervals
            && curve
                .intervals
                .iter()
                .any(|x| x.start_s - 0.4 <= t0 && t0 <= x.end_s + 0.4)
        {
            continue;
        }
        let i0_i = (t0 * hop_rate).round_ties_even() as isize;
        let j0_i = ((t0 + best_k as f64 / hop_rate) * hop_rate).round_ties_even() as isize;
        if i0_i < 0 || j0_i < 0 {
            continue;
        }
        let i0 = i0_i as usize;
        let j0 = j0_i as usize;
        if i0 + win > ea.len() || j0 + win > eb.len() {
            continue;
        }
        if let Some(corr) = pearson_corr(&ea[i0..i0 + win], &eb[j0..j0 + win]) {
            b_corrs.push(corr);
        }
    }

    let (med, mean) = if b_corrs.is_empty() {
        (None, None)
    } else {
        (
            Some(round_n(median_f64(&b_corrs), 4)),
            Some(round_n(
                b_corrs.iter().sum::<f64>() / b_corrs.len() as f64,
                4,
            )),
        )
    };
    let bass_ok = if b_corrs.len() < 5 {
        true
    } else {
        med.is_some_and(|v| v >= DEFAULT_MIN_BASS_CORR)
    };

    BassGateResult {
        bass_med_cos: med,
        bass_mean_cos: mean,
        lag_offset_s: round_n(best_k as f64 / hop_rate, 3),
        n_blocks: b_corrs.len(),
        bass_ok,
        note: if b_corrs.len() < 5 {
            "insufficient_blocks".to_owned()
        } else {
            String::new()
        },
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Decision rules
// ══════════════════════════════════════════════════════════════════════════════

fn bass_passes(bass: &BassGateResult, min_bass_corr: f64) -> (bool, String) {
    if bass.n_blocks < 5 {
        return (true, "bass_insufficient_blocks_skipped".to_owned());
    }
    match bass.bass_med_cos {
        Some(v) if v >= min_bass_corr => (true, format!("bass_ok:{v}>={min_bass_corr}")),
        Some(v) => (false, format!("bass_below:{v}<{min_bass_corr}")),
        None => (false, format!("bass_below:None<{min_bass_corr}")),
    }
}

/// Uncensored candidate vs censored V1: same master, local vocal divergences, bass matches.
pub fn decide_uncensored(
    curve: &CurveResult,
    bass: &BassGateResult,
    min_bg_cos: Option<f64>,
    min_bass_corr: Option<f64>,
) -> DecisionResult {
    let min_bg = min_bg_cos.unwrap_or(DEFAULT_MIN_BG_COS);
    let min_bass = min_bass_corr.unwrap_or(DEFAULT_MIN_BASS_CORR);
    let med = curve.params.median_cos;
    let n_iv = curve.intervals.len();
    let (bass_ok, bass_why) = bass_passes(bass, min_bass);

    if med < min_bg {
        return DecisionResult {
            passed: false,
            label: "other_version".to_owned(),
            reasons: vec![format!("median_cos_below:{med:.4}<{min_bg}"), bass_why],
        };
    }
    if !bass_ok {
        return DecisionResult {
            passed: false,
            label: "drum_remix_or_instrumental".to_owned(),
            reasons: vec![bass_why],
        };
    }
    if n_iv == 0 {
        let label = if med >= 0.95 {
            "same_censored"
        } else {
            "same_version_low_diff"
        };
        return DecisionResult {
            passed: false,
            label: label.to_owned(),
            reasons: vec![format!("no_divergence_intervals(med={med:.4})"), bass_why],
        };
    }
    DecisionResult {
        passed: true,
        label: "uncensored".to_owned(),
        reasons: vec![
            format!("median_cos_ok:{med:.4}>={min_bg}"),
            format!("divergence_intervals:{n_iv}"),
            bass_why,
        ],
    }
}

/// Quality upgrade gate: candidate must match V1 content with zero local divergences.
pub fn decide_quality_clean(
    curve: &CurveResult,
    bass: &BassGateResult,
    min_bg_cos: Option<f64>,
    min_bass_corr: Option<f64>,
) -> DecisionResult {
    let min_bg = min_bg_cos.unwrap_or(DEFAULT_QUALITY_MIN_BG_COS);
    let min_bass = min_bass_corr.unwrap_or(DEFAULT_MIN_BASS_CORR);
    let med = curve.params.median_cos;
    let n_iv = curve.intervals.len();
    let (bass_ok, bass_why) = bass_passes(bass, min_bass);

    if med < min_bg {
        return DecisionResult {
            passed: false,
            label: "other_version_or_master".to_owned(),
            reasons: vec![format!("median_cos_below:{med:.4}<{min_bg}")],
        };
    }
    if n_iv > 0 {
        return DecisionResult {
            passed: false,
            label: "content_differs".to_owned(),
            reasons: vec![
                format!("content_divergences_present:{n_iv}(possible censorship/cut)"),
                bass_why,
            ],
        };
    }
    if !bass_ok {
        return DecisionResult {
            passed: false,
            label: "drum_remix".to_owned(),
            reasons: vec![bass_why],
        };
    }
    DecisionResult {
        passed: true,
        label: "clean_same".to_owned(),
        reasons: vec![
            format!("median_cos_ok:{med:.4}>={min_bg}"),
            "zero_intervals".to_owned(),
            bass_why,
        ],
    }
}

/// Censorship check of an ISRC-duration candidate inside `wrong_version`.
pub fn classify_wrong_version_pair(
    curve: &CurveResult,
    bass: &BassGateResult,
    min_bg_cos: Option<f64>,
    min_bass_corr: Option<f64>,
) -> WrongVersionDecision {
    let min_bg = min_bg_cos.unwrap_or(DEFAULT_MIN_BG_COS);
    let min_bass = min_bass_corr.unwrap_or(DEFAULT_MIN_BASS_CORR);
    let med = curve.params.median_cos;
    let n_iv = curve.intervals.len();
    let (bass_ok, bass_why) = bass_passes(bass, min_bass);

    if med >= min_bg {
        if n_iv == 0 && bass_ok {
            return WrongVersionDecision {
                branch: "auto_apply_clean".to_owned(),
                passed: true,
                label: "no_censorship_divergence".to_owned(),
                reasons: vec![
                    format!("same_master_median_cos:{med:.4}"),
                    "zero_intervals".to_owned(),
                    bass_why,
                ],
            };
        }
        return WrongVersionDecision {
            branch: "uncens_pipeline".to_owned(),
            passed: false,
            label: "divergence_on_same_master".to_owned(),
            reasons: vec![
                format!("same_master_median_cos:{med:.4}"),
                format!("intervals:{n_iv}"),
                bass_why,
            ],
        };
    }
    WrongVersionDecision {
        branch: "auto_apply_isrc_matched".to_owned(),
        passed: true,
        label: "v1_different_master_accept_isrc".to_owned(),
        reasons: vec![format!(
            "median_cos_vs_v1:{med:.4}<{min_bg} (V1 is another version/master; matching ISRC duration)"
        )],
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Embedding store, verdict cache, TTL cleanup
// ══════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone)]
pub struct EmbeddingStore {
    pub dir: PathBuf,
    pub verdict_dir: PathBuf,
}

impl EmbeddingStore {
    pub fn new(root: &Path) -> Self {
        Self {
            dir: root.join("emb_ssl"),
            verdict_dir: root.join("enc_verdicts"),
        }
    }

    pub fn emb_path(&self, sha: &str) -> PathBuf {
        let safe = if kwhale_core::text::is_valid_sha256_hex(sha) {
            sha
        } else {
            "invalid"
        };
        self.dir.join(format!("{safe}.npz"))
    }

    pub fn load(&self, sha: &str) -> Option<EmbeddingItem> {
        if !kwhale_core::text::is_valid_sha256_hex(sha) {
            return None;
        }
        let p = self.emb_path(sha);
        if !p.is_file() {
            return None;
        }
        match load_npz(&p) {
            Ok(npz) => {
                let emb = Matrix2D::from_vec(npz.rows, npz.cols, npz.emb).ok()?;
                touch_mtime(&p);
                Some(EmbeddingItem {
                    sha: sha.to_owned(),
                    emb,
                    dt: npz.dt,
                    dur: npz.dur,
                    env: npz.env,
                })
            }
            Err(err) => {
                tracing::warn!(sha = kwhale_core::text::head_chars(sha, 12), error = %err, "embedding cache corrupt");
                let _ = std::fs::remove_file(&p);
                None
            }
        }
    }

    pub fn save(
        &self,
        sha: &str,
        emb: &Matrix2D,
        dt: f64,
        dur: f64,
        env: Option<&[f32]>,
    ) -> Result<PathBuf> {
        std::fs::create_dir_all(&self.dir)?;
        let p = self.emb_path(sha);
        save_npz(&p, &emb.data, emb.rows, emb.cols, dt, dur, env)?;
        Ok(p)
    }

    pub fn verdict_key(&self, v1_sha: &str, cand_sha: &str) -> PathBuf {
        let v1_prefix = &v1_sha[..v1_sha.len().min(32)];
        let c_prefix = &cand_sha[..cand_sha.len().min(32)];
        self.verdict_dir
            .join(format!("{v1_prefix}_{c_prefix}_{PARAMS_VERSION}.json"))
    }

    pub fn load_verdict(&self, v1_sha: &str, cand_sha: &str) -> Option<PairComparison> {
        let p = self.verdict_key(v1_sha, cand_sha);
        if !p.is_file() {
            return None;
        }
        let txt = std::fs::read_to_string(&p).ok()?;
        let parsed: PairComparison = serde_json::from_str(&txt).ok()?;
        touch_mtime(&p);
        Some(parsed)
    }

    pub fn save_verdict(&self, v1_sha: &str, cand_sha: &str, payload: &PairComparison) {
        if std::fs::create_dir_all(&self.verdict_dir).is_err() {
            return;
        }
        let p = self.verdict_key(v1_sha, cand_sha);
        let tmp = p.with_extension(format!(
            "{}.tmp",
            &uuid::Uuid::new_v4().simple().to_string()[..6]
        ));
        if let Ok(json) = serde_json::to_string(payload)
            && std::fs::write(&tmp, json).is_ok()
        {
            let _ = std::fs::rename(&tmp, &p);
        }
    }

    pub fn cleanup_after_job(
        &self,
        used_shas: &HashSet<String>,
        keep_shas: &HashSet<String>,
        ttl_hours: Option<f64>,
    ) -> CleanupStats {
        let ttl_secs = ttl_hours.unwrap_or(DEFAULT_EMB_TTL_HOURS) * 3_600.0;
        let now = SystemTime::now();
        let mut deleted_now = 0usize;
        let mut deleted_stale = 0usize;
        let mut freed_bytes = 0_u64;
        let mut deleted_sample = Vec::new();

        if let Ok(rd) = std::fs::read_dir(&self.dir) {
            for entry in rd.flatten() {
                let path = entry.path();
                let ext = path.extension().and_then(|e| e.to_str());
                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                let age_s = meta
                    .modified()
                    .ok()
                    .and_then(|m| now.duration_since(m).ok())
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0);

                if ext == Some("tmp") || ext == Some("writing") {
                    if age_s > 3_600.0 {
                        let _ = std::fs::remove_file(&path);
                    }
                    continue;
                }
                if ext != Some("npz") {
                    continue;
                }
                let Some(sha) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if keep_shas.contains(sha) {
                    continue;
                }
                if used_shas.contains(sha) {
                    freed_bytes += meta.len();
                    deleted_now += 1;
                    if deleted_sample.len() < 20 {
                        deleted_sample.push(sha[..sha.len().min(12)].to_owned());
                    }
                    let _ = std::fs::remove_file(&path);
                } else if age_s > ttl_secs {
                    freed_bytes += meta.len();
                    deleted_stale += 1;
                    let _ = std::fs::remove_file(&path);
                }
            }
        }

        let mut verdict_cache_expired = 0usize;
        if let Ok(rd) = std::fs::read_dir(&self.verdict_dir) {
            for entry in rd.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("json") {
                    continue;
                }
                let age_s = entry
                    .metadata()
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .and_then(|m| now.duration_since(m).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                if age_s > VERDICT_TTL_SECS {
                    let _ = std::fs::remove_file(&path);
                    verdict_cache_expired += 1;
                }
            }
        }

        CleanupStats {
            deleted_now,
            deleted_stale,
            verdict_cache_expired,
            freed_mb: round_n(freed_bytes as f64 / (1024.0 * 1024.0), 2),
            deleted_sample,
        }
    }
}

fn touch_mtime(path: &Path) {
    if let Ok(f) = std::fs::OpenOptions::new().write(true).open(path) {
        let _ = f.set_modified(SystemTime::now());
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Isolated child-process runner (`kwhale-server gigaam-encode`)
// ══════════════════════════════════════════════════════════════════════════════

pub type CancelCheck = Arc<dyn Fn() -> bool + Send + Sync>;

async fn decode_wav16_mono_ffmpeg(src: &Path, dst: &Path) -> Result<Vec<f32>> {
    if let Some(parent) = dst.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let out = tokio::time::timeout(
        Duration::from_secs(90),
        Command::new("ffmpeg")
            .args(["-nostdin", "-y", "-v", "error", "-i"])
            .arg(src)
            .args(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
            .arg(dst)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .context("ffmpeg decode_wav16 timeout")??;

    let size = tokio::fs::metadata(dst).await.map(|m| m.len()).unwrap_or(0);
    if !out.status.success() || size < 3_200 {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let tail = kwhale_core::text::tail_chars(&stderr, 200);
        bail!("decode_failed:{tail}");
    }
    let dst_owned = dst.to_path_buf();
    let pcm = tokio::task::spawn_blocking(move || read_wav16_mono(&dst_owned)).await??;
    if (pcm.len() as f64 / 16_000.0) <= 0.5 {
        bail!("audio_too_short");
    }
    Ok(pcm)
}

pub struct GigaAMRunner {
    pub store: EmbeddingStore,
    pub cfg: VerifierConfig,
    pub stats: RunnerStats,
    pub child_exe: Option<PathBuf>,
}

struct PendingEncode {
    sha: String,
    wav_path: PathBuf,
    env: Vec<f32>,
}

impl GigaAMRunner {
    pub fn new(store: EmbeddingStore, cfg: VerifierConfig) -> Self {
        Self {
            store,
            cfg,
            stats: RunnerStats::default(),
            child_exe: None,
        }
    }

    pub async fn get_or_encode(
        &mut self,
        files: &[AudioInputFile],
        work_dir: &Path,
        cancel_check: Option<&CancelCheck>,
    ) -> Result<HashMap<String, EmbeddingItem>> {
        let mut out = HashMap::new();
        let mut to_compute = Vec::new();
        let mut seen = HashSet::new();
        let wav_dir = work_dir.join("wav16");
        tokio::fs::create_dir_all(&wav_dir).await?;

        for f in files {
            if !seen.insert(f.sha.clone()) {
                continue;
            }
            if !kwhale_core::text::is_valid_sha256_hex(&f.sha) {
                bail!("invalid_sha256_identifier");
            }
            if let Some(cached) = self.store.load(&f.sha) {
                self.stats.cache_hits += 1;
                out.insert(f.sha.clone(), cached);
                continue;
            }
            let sha_prefix = kwhale_core::text::head_chars(&f.sha, 20);
            let dst_wav = wav_dir.join(format!("{sha_prefix}.wav"));
            let pcm = decode_wav16_mono_ffmpeg(&f.path, &dst_wav)
                .await
                .with_context(|| {
                    format!(
                        "decode_wav16_failed:{}",
                        kwhale_core::text::head_chars(&f.sha, 12)
                    )
                })?;
            let env = tokio::task::spawn_blocking(move || bass_envelope(&pcm, 16_000, 30.0, 150.0))
                .await
                .context("bass_envelope join error")?;
            to_compute.push(PendingEncode {
                sha: f.sha.clone(),
                wav_path: dst_wav,
                env,
            });
        }

        if !to_compute.is_empty() {
            let tmp_dir = work_dir.join(format!(
                "emb_batch_{}",
                &uuid::Uuid::new_v4().simple().to_string()[..8]
            ));
            tokio::fs::create_dir_all(&tmp_dir).await?;
            let batch_size = self.cfg.batch_size.max(1);
            let res: Result<()> = async {
                for chunk in to_compute.chunks(batch_size) {
                    if cancel_check.is_some_and(|c| c()) {
                        bail!("job cancelled during embedding");
                    }
                    let (summary, paths) =
                        self.run_one_batch(chunk, &tmp_dir, cancel_check).await?;
                    for item in chunk {
                        let npz_path = paths.get(&item.sha).ok_or_else(|| {
                            anyhow::anyhow!("missing output path for {}", item.sha)
                        })?;
                        if !npz_path.is_file() {
                            bail!(
                                "missing_output_npz_for:{}",
                                &item.sha[..item.sha.len().min(12)]
                            );
                        }
                        let npz = load_npz(npz_path)?;
                        let emb = Matrix2D::from_vec(npz.rows, npz.cols, npz.emb)?;
                        self.store
                            .save(&item.sha, &emb, npz.dt, npz.dur, Some(&item.env))?;
                        out.insert(
                            item.sha.clone(),
                            EmbeddingItem {
                                sha: item.sha.clone(),
                                emb,
                                dt: npz.dt,
                                dur: npz.dur,
                                env: Some(item.env.clone()),
                            },
                        );
                        let _ = std::fs::remove_file(npz_path);
                        self.stats.computed += 1;
                    }
                    self.stats.batches += 1;
                    self.stats.inference_s_total =
                        round_n(self.stats.inference_s_total + summary.total_inference_s, 3);
                    self.stats.model_load_s_total =
                        round_n(self.stats.model_load_s_total + summary.model_load_s, 2);
                    self.stats.max_peak_rss_mb =
                        self.stats.max_peak_rss_mb.max(summary.peak_rss_mb);
                }
                Ok(())
            }
            .await;
            let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
            res?;
        }

        // Backfill bass envelope for cached entries missing `env`.
        for f in files {
            if let Some(entry) = out.get_mut(&f.sha)
                && entry.env.as_ref().is_none_or(|e| e.len() < 100)
            {
                let dst_wav = wav_dir.join(format!("{}.wav", &f.sha[..f.sha.len().min(20)]));
                if let Ok(pcm) = decode_wav16_mono_ffmpeg(&f.path, &dst_wav).await {
                    let env = bass_envelope(&pcm, 16_000, 30.0, 150.0);
                    let _ = self
                        .store
                        .save(&f.sha, &entry.emb, entry.dt, entry.dur, Some(&env));
                    entry.env = Some(env);
                }
            }
        }
        Ok(out)
    }

    async fn run_one_batch(
        &self,
        chunk: &[PendingEncode],
        tmp_dir: &Path,
        cancel_check: Option<&CancelCheck>,
    ) -> Result<(EncodeSummary, HashMap<String, PathBuf>)> {
        let batch_id = uuid::Uuid::new_v4().simple().to_string();
        let short_id = &batch_id[..8];
        let manifest_path = tmp_dir.join(format!("manifest_{short_id}.json"));
        let result_json = tmp_dir.join(format!("result_{short_id}.json"));

        let mut paths = HashMap::new();
        let mut items = Vec::with_capacity(chunk.len());
        for item in chunk {
            let prefix = &item.sha[..item.sha.len().min(24)];
            let out_npz = tmp_dir.join(format!("{prefix}_{short_id}.npz"));
            items.push(EncodeManifestItem {
                sha256: item.sha.clone(),
                wav_path: item.wav_path.to_string_lossy().into_owned(),
                out_npz: out_npz.to_string_lossy().into_owned(),
            });
            paths.insert(item.sha.clone(), out_npz);
        }

        let spec = EncodeManifest {
            backend: Some("tcpp_vulkan".to_owned()),
            tcpp_lib_dir: Some(self.cfg.tcpp_lib_dir.to_string_lossy().into_owned()),
            tcpp_model_path: Some(self.cfg.tcpp_model_path.to_string_lossy().into_owned()),
            tcpp_device_index: self.cfg.tcpp_device_index,
            threads: self.cfg.threads.max(1),
            result_json: result_json.to_string_lossy().into_owned(),
            files: items,
        };
        tokio::fs::write(&manifest_path, serde_json::to_string(&spec)?).await?;

        let exe = match &self.child_exe {
            Some(p) => p.clone(),
            None => std::env::current_exe().context("resolve current_exe for gigaam-encode")?,
        };
        let mut cmd = Command::new(exe);
        cmd.args(["gigaam-encode", "--manifest"])
            .arg(&manifest_path)
            .env("OMP_NUM_THREADS", self.cfg.threads.max(1).to_string())
            .env("MKL_NUM_THREADS", self.cfg.threads.max(1).to_string())
            .env("TRANSCRIBE_ENCODE_ONLY", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let ld_dir = self.cfg.tcpp_lib_dir.to_string_lossy();
        let new_ld = match std::env::var("LD_LIBRARY_PATH") {
            Ok(existing) if !existing.is_empty() => format!("{ld_dir}:{existing}"),
            _ => ld_dir.into_owned(),
        };
        cmd.env("LD_LIBRARY_PATH", new_ld);

        let t0 = Instant::now();
        let mut child = cmd.spawn().context("spawn gigaam-encode child")?;
        let stderr_pipe = child.stderr.take();
        let stdout_pipe = child.stdout.take();
        let stderr_task = tokio::spawn(async move {
            use tokio::io::AsyncReadExt as _;
            let mut buf = Vec::new();
            if let Some(mut s) = stderr_pipe {
                let _ = s.read_to_end(&mut buf).await;
            }
            buf
        });
        let stdout_task = tokio::spawn(async move {
            use tokio::io::AsyncReadExt as _;
            let mut buf = Vec::new();
            if let Some(mut s) = stdout_pipe {
                let _ = s.read_to_end(&mut buf).await;
            }
            buf
        });
        let timeout = Duration::from_secs(300.max(150 * chunk.len() as u64));
        loop {
            if cancel_check.is_some_and(|c| c()) {
                let _ = child.kill().await;
                bail!("job cancelled during gigaam-encode");
            }
            if t0.elapsed() > timeout {
                let _ = child.kill().await;
                bail!("gigaam_batch_timeout_{}s", timeout.as_secs());
            }
            if child.try_wait()?.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        let status = child.wait().await?;
        let stderr_bytes = stderr_task.await.unwrap_or_default();
        let _stdout_bytes = stdout_task.await.unwrap_or_default();
        let wall_s = round_n(t0.elapsed().as_secs_f64(), 2);
        if !status.success() || !result_json.is_file() {
            let stderr = String::from_utf8_lossy(&stderr_bytes);
            let tail = kwhale_core::text::tail_chars(&stderr, 500);
            bail!(
                "gigaam_batch_failed rc={:?} wall={wall_s}s stderr={tail}",
                status.code()
            );
        }
        let summary: EncodeSummary =
            serde_json::from_str(&tokio::fs::read_to_string(&result_json).await?)?;
        for r in &summary.results {
            tracing::info!(
                sha = &r.sha256[..r.sha256.len().min(12)],
                frames = r.frames,
                inf_s = r.inference_s,
                rtf = ?r.rtf,
                "gigaam encoded"
            );
        }
        Ok((summary, paths))
    }
}

/// Compute (or reuse cached) curve + bass gate for a pair of local audio files.
pub async fn compute_pair_comparison(
    runner: &mut GigaAMRunner,
    v1_file: &AudioInputFile,
    cand_file: &AudioInputFile,
    work_dir: &Path,
    cancel_check: Option<&CancelCheck>,
) -> Result<PairComparison> {
    if let Some(mut cached) = runner.store.load_verdict(&v1_file.sha, &cand_file.sha) {
        runner.stats.cache_hits += 2;
        cached.verdict_cache_hit = true;
        return Ok(cached);
    }

    let embs = runner
        .get_or_encode(
            &[v1_file.clone(), cand_file.clone()],
            work_dir,
            cancel_check,
        )
        .await?;
    let v1_item = embs
        .get(&v1_file.sha)
        .ok_or_else(|| anyhow::anyhow!("missing v1 embedding"))?;
    let c_item = embs
        .get(&cand_file.sha)
        .ok_or_else(|| anyhow::anyhow!("missing cand embedding"))?;
    let dt = if v1_item.dt > 0.0 { v1_item.dt } else { 0.04 };
    let curve = compute_curve(&v1_item.emb, &c_item.emb, dt);
    let bass = match (v1_item.env.as_deref(), c_item.env.as_deref()) {
        (Some(ea), Some(eb)) if ea.len() > 100 && eb.len() > 100 => {
            compute_bass_gate_from_env(ea, eb, &curve, true)
        }
        _ => BassGateResult {
            bass_med_cos: None,
            bass_mean_cos: None,
            lag_offset_s: 0.0,
            n_blocks: 0,
            bass_ok: true,
            note: "env_missing".to_owned(),
        },
    };
    let payload = PairComparison {
        params_version: PARAMS_VERSION.to_owned(),
        v1_sha: v1_file.sha.clone(),
        cand_sha: cand_file.sha.clone(),
        curve,
        bass,
        verdict_cache_hit: false,
    };
    runner
        .store
        .save_verdict(&v1_file.sha, &cand_file.sha, &payload);
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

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
            (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
        }
        fn next_normal(&mut self) -> f32 {
            let u1 = self.next_f64().max(1e-12);
            let u2 = self.next_f64();
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        }
    }

    fn synthetic_embedding_sequence(
        seed: u64,
        seconds: f64,
        seed_shift: f64,
        dim: usize,
    ) -> Matrix2D {
        let mut rng = Rng(seed);
        let dt = 0.04;
        let n_frames = (seconds / dt) as usize;
        let k = 12usize;
        let mut basis = vec![0_f32; k * dim];
        for v in &mut basis {
            *v = rng.next_normal();
        }
        let mut data = vec![0_f32; n_frames * dim];
        for r in 0..n_frames {
            let t = if n_frames > 1 {
                (40.0 + seed_shift) * (r as f64 / (n_frames - 1) as f64)
            } else {
                0.0
            };
            let mut row = vec![0_f32; dim];
            for i in 0..k {
                let w = (0.7 * t + i as f64).sin() as f32;
                let base = &basis[i * dim..(i + 1) * dim];
                for c in 0..dim {
                    row[c] += w * base[c];
                }
            }
            for c in &mut row {
                *c += 0.05 * rng.next_normal();
            }
            normalize_vec(&mut row);
            data[r * dim..(r + 1) * dim].copy_from_slice(&row);
        }
        Matrix2D {
            rows: n_frames,
            cols: dim,
            data,
        }
    }

    fn inject_segment(dst: &mut Matrix2D, alt: &Matrix2D, start_s: f64, span_s: f64) {
        let f0 = (start_s / 0.04) as usize;
        let span = (span_s / 0.04) as usize;
        for i in 0..span {
            if f0 + i >= dst.rows || i >= alt.rows {
                break;
            }
            let src = &alt.data[i * alt.cols..(i + 1) * alt.cols];
            dst.data[(f0 + i) * dst.cols..(f0 + i + 1) * dst.cols].copy_from_slice(src);
        }
    }

    fn shift_rows(src: &Matrix2D, lag_frames: usize) -> Matrix2D {
        let mut out = vec![0_f32; src.rows * src.cols];
        for r in 0..src.rows {
            let src_r = r.saturating_sub(lag_frames);
            out[r * src.cols..(r + 1) * src.cols]
                .copy_from_slice(&src.data[src_r * src.cols..(src_r + 1) * src.cols]);
        }
        Matrix2D {
            rows: src.rows,
            cols: src.cols,
            data: out,
        }
    }

    fn mix_noise(src: &Matrix2D, seed: u64, sigma: f32) -> Matrix2D {
        let mut rng = Rng(seed);
        let mut data = src.data.clone();
        for r in 0..src.rows {
            let row = &mut data[r * src.cols..(r + 1) * src.cols];
            for v in row.iter_mut() {
                *v += sigma * rng.next_normal();
            }
            normalize_vec(row);
        }
        Matrix2D {
            rows: src.rows,
            cols: src.cols,
            data,
        }
    }

    #[test]
    fn curve_caps_drop_threshold_at_014_without_false_positives() {
        let mut rng = Rng(7);
        let n = 400usize;
        let dim = 128usize;
        let mut v1_data = vec![0_f32; n * dim];
        let mut cand_data = vec![0_f32; n * dim];
        for r in 0..n {
            v1_data[r * dim] = 1.0;
            cand_data[r * dim] = 1.0;
            for c in 1..dim {
                cand_data[r * dim + c] = 0.25 * rng.next_normal();
            }
        }
        for r in 100..130 {
            cand_data[r * dim] = 0.35;
            cand_data[r * dim + 1] = 0.9;
        }
        let v1 = Matrix2D::from_vec(n, dim, v1_data).unwrap();
        let cand = Matrix2D::from_vec(n, dim, cand_data).unwrap();
        let curve = compute_curve(&v1, &cand, 0.04);
        assert_eq!(curve.params.drop_threshold_cap, Some(0.14));
        assert!(curve.params.drop_threshold <= 0.14, "{:?}", curve.params);
        assert!(
            curve.params.drop_threshold_raw.unwrap() >= 0.08,
            "{:?}",
            curve.params
        );
    }

    #[test]
    fn curve_and_decisions_distinguish_uncensored_same_censored_and_other() {
        let dur = 120.0;
        let e_v1 = synthetic_embedding_sequence(42, dur, 0.0, 128);
        let mut e_unc = e_v1.clone();
        let alt = synthetic_embedding_sequence(99, 10.0, 3.7, 128);
        inject_segment(&mut e_unc, &alt, 40.0, 3.0);
        inject_segment(&mut e_unc, &alt, 70.0, 3.0);
        let e_cand = shift_rows(&e_unc, 20); // 0.8s lag

        let curve_same = compute_curve(&e_v1, &e_v1, 0.04);
        let c_bass = BassGateResult {
            bass_med_cos: Some(0.99),
            bass_mean_cos: Some(0.99),
            lag_offset_s: 0.0,
            n_blocks: 50,
            bass_ok: true,
            note: String::new(),
        };
        assert!(!decide_uncensored(&curve_same, &c_bass, None, None).passed);
        assert!(decide_quality_clean(&curve_same, &c_bass, None, None).passed);
        assert!(curve_same.intervals.is_empty());

        let curve_unc = compute_curve(&e_v1, &e_cand, 0.04);
        let b_ok = BassGateResult {
            bass_med_cos: Some(0.95),
            bass_mean_cos: Some(0.95),
            lag_offset_s: 0.8,
            n_blocks: 50,
            bass_ok: true,
            note: String::new(),
        };
        let dec = decide_uncensored(&curve_unc, &b_ok, None, None);
        assert!(
            dec.passed,
            "expected uncensored detection, got {dec:?} nIv={}",
            curve_unc.intervals.len()
        );
        assert!(!decide_quality_clean(&curve_unc, &b_ok, None, None).passed);

        let e_other = synthetic_embedding_sequence(777, dur, 11.0, 128);
        let curve_other = compute_curve(&e_v1, &e_other, 0.04);
        let dec_other = decide_uncensored(&curve_other, &b_ok, None, None);
        assert!(!dec_other.passed);
        assert_eq!(dec_other.label, "other_version");
    }

    #[test]
    fn bass_envelope_gate_rejects_different_beat() {
        let sr = 16_000u32;
        let n = 60 * sr as usize;
        let mut beat1 = Vec::with_capacity(n);
        let mut beat2 = Vec::with_capacity(n);
        let pi = std::f64::consts::PI;
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let car = (2.0 * pi * 55.0 * t).sin();
            let env1 = if (2.0 * pi * 2.0 * t).sin() > 0.3 {
                1.0
            } else {
                0.0
            };
            let mod2 = (2.0 * pi * 3.7 * t + 1.3 * (0.4 * t).sin()).sin();
            let env2 = if mod2 > 0.0 { 1.0 } else { 0.0 };
            beat1.push((car * env1) as f32);
            beat2.push((car * env2) as f32);
        }
        let c_fake = compute_curve(
            &Matrix2D::from_vec(10, 1, vec![1.0; 10]).unwrap(),
            &Matrix2D::from_vec(10, 1, vec![1.0; 10]).unwrap(),
            0.04,
        );
        let b_same = compute_bass_gate(&beat1, &beat1, &c_fake, sr, 30.0, 150.0, true);
        let b_diff = compute_bass_gate(&beat1, &beat2, &c_fake, sr, 30.0, 150.0, true);
        assert!(b_same.bass_med_cos.is_some_and(|v| v > 0.95), "{b_same:?}");
        assert!(b_diff.bass_med_cos.is_some_and(|v| v < 0.75), "{b_diff:?}");
    }

    #[test]
    fn embedding_store_save_load_and_auto_cleanup() {
        let root = std::env::temp_dir().join(format!(
            "kwhale_emb_store_{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let store = EmbeddingStore::new(&root);
        let mut rng = Rng(1);
        let data: Vec<f32> = (0..100 * 64).map(|_| rng.next_normal()).collect();
        let emb = Matrix2D::from_vec(100, 64, data).unwrap();
        let env = vec![1.0_f32; 200];

        let sa = "a".repeat(64);
        let sb = "b".repeat(64);
        let sv = "v".repeat(64);
        store.save(&sa, &emb, 0.04, 4.0, Some(&env)).unwrap();
        store.save(&sb, &emb, 0.04, 4.0, Some(&env)).unwrap();
        store.save(&sv, &emb, 0.04, 4.0, Some(&env)).unwrap();

        let loaded = store.load(&sa).expect("load sa");
        assert_eq!(loaded.emb.rows, 100);
        assert_eq!(loaded.emb.cols, 64);
        for (x, y) in loaded.emb.data.iter().zip(emb.data.iter()) {
            assert!((x - y).abs() < 1e-2);
        }
        assert_eq!(loaded.env.unwrap().len(), 200);

        let used: HashSet<String> = [sa.clone(), sb.clone(), sv.clone()].into_iter().collect();
        let keep: HashSet<String> = [sv.clone()].into_iter().collect();
        let res = store.cleanup_after_job(&used, &keep, None);
        assert_eq!(res.deleted_now, 2);
        assert!(!store.emb_path(&sa).exists());
        assert!(store.emb_path(&sv).is_file());

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Deterministic 22-pair calibration matrix exercising every decision rule branch
    /// (`decide_uncensored`, `decide_quality_clean`, `classify_wrong_version_pair`)
    /// through the full `compute_curve` + bass-gate evaluation path.
    ///
    /// Note: production `.npz` calibration fixtures are not stored in the repo / on `pc`;
    /// this matrix validates the exact Rust math and threshold boundaries across 22 labeled
    /// synthetic scenarios.
    #[test]
    fn calibration_22_pairs_exact_verdicts() {
        let dim = 64usize;
        let dur = 90.0;
        let base = synthetic_embedding_sequence(1001, dur, 0.0, dim);
        let alt = synthetic_embedding_sequence(2002, 12.0, 4.5, dim);
        let other = synthetic_embedding_sequence(3003, dur, 13.0, dim);

        let mut unc_1 = base.clone();
        inject_segment(&mut unc_1, &alt, 30.0, 3.0);

        let mut unc_2 = base.clone();
        inject_segment(&mut unc_2, &alt, 20.0, 2.5);
        inject_segment(&mut unc_2, &alt, 55.0, 3.0);

        let mut unc_3 = base.clone();
        inject_segment(&mut unc_3, &alt, 15.0, 2.0);
        inject_segment(&mut unc_3, &alt, 42.0, 2.5);
        inject_segment(&mut unc_3, &alt, 68.0, 2.0);

        let unc_2_lag = shift_rows(&unc_2, 25); // +1.0 s lag
        let unc_1_jitter = mix_noise(&unc_1, 444, 0.03);
        let base_noisy_clean = mix_noise(&base, 555, 0.03);
        let base_lag = shift_rows(&base, 15); // +0.6 s lag
        let base_med_noise = mix_noise(&base, 666, 0.075); // ~0.86-0.91 cos

        let c_same = compute_curve(&base, &base, 0.04);
        let c_same_lag = compute_curve(&base, &base_lag, 0.04);
        let c_same_noisy = compute_curve(&base, &base_noisy_clean, 0.04);
        let c_med_noise = compute_curve(&base, &base_med_noise, 0.04);
        let c_unc_1 = compute_curve(&base, &unc_1, 0.04);
        let c_unc_2 = compute_curve(&base, &unc_2, 0.04);
        let c_unc_3 = compute_curve(&base, &unc_3, 0.04);
        let c_unc_2_lag = compute_curve(&base, &unc_2_lag, 0.04);
        let c_unc_1_jit = compute_curve(&base, &unc_1_jitter, 0.04);
        let c_other = compute_curve(&base, &other, 0.04);
        // 40 frames * 0.04 s = 1.6 s (< 2.0 s), with rows >= cols so it is not transposed.
        let c_short = compute_curve(
            &Matrix2D::from_vec(40, 16, vec![1.0; 40 * 16]).unwrap(),
            &Matrix2D::from_vec(40, 16, vec![1.0; 40 * 16]).unwrap(),
            0.04,
        );

        let b = |val: Option<f64>, n_blocks: usize| BassGateResult {
            bass_med_cos: val,
            bass_mean_cos: val,
            lag_offset_s: 0.0,
            n_blocks,
            bass_ok: n_blocks < 5 || val.is_some_and(|v| v >= 0.75),
            note: String::new(),
        };

        let bass_ok = b(Some(0.95), 40);
        let bass_exact = b(Some(0.75), 40);
        let bass_fail = b(Some(0.62), 40);
        let bass_none = b(None, 40);
        let bass_few = b(Some(0.10), 3);

        // 1..10: decide_uncensored
        let unc_cases: Vec<(&str, &CurveResult, &BassGateResult, bool, &str)> = vec![
            ("u01_single_dip", &c_unc_1, &bass_ok, true, "uncensored"),
            ("u02_two_dips", &c_unc_2, &bass_ok, true, "uncensored"),
            ("u03_three_dips", &c_unc_3, &bass_ok, true, "uncensored"),
            (
                "u04_two_dips_lagged",
                &c_unc_2_lag,
                &bass_ok,
                true,
                "uncensored",
            ),
            (
                "u05_dip_with_noise",
                &c_unc_1_jit,
                &bass_exact,
                true,
                "uncensored",
            ),
            (
                "u06_same_censored",
                &c_same,
                &bass_ok,
                false,
                "same_censored",
            ),
            (
                "u07_same_lagged",
                &c_same_lag,
                &bass_ok,
                false,
                "same_censored",
            ),
            (
                "u08_other_version",
                &c_other,
                &bass_ok,
                false,
                "other_version",
            ),
            (
                "u09_drum_remix",
                &c_unc_1,
                &bass_fail,
                false,
                "drum_remix_or_instrumental",
            ),
            (
                "u10_bass_missing",
                &c_unc_1,
                &bass_none,
                false,
                "drum_remix_or_instrumental",
            ),
            (
                "u11_bass_skipped_few",
                &c_unc_1,
                &bass_few,
                true,
                "uncensored",
            ),
            (
                "u12_short_track",
                &c_short,
                &bass_ok,
                false,
                "other_version",
            ),
        ];

        let mut passed_count = 0usize;
        for (name, curve, bass, exp_pass, exp_label) in unc_cases {
            let d = decide_uncensored(curve, bass, None, None);
            assert_eq!(
                (d.passed, d.label.as_str()),
                (exp_pass, exp_label),
                "case {name}: {d:?}"
            );
            passed_count += 1;
        }

        // 13..17: decide_quality_clean
        let q_cases: Vec<(&str, &CurveResult, &BassGateResult, bool, &str)> = vec![
            ("q13_clean_same", &c_same, &bass_ok, true, "clean_same"),
            (
                "q14_clean_lagged",
                &c_same_lag,
                &bass_exact,
                true,
                "clean_same",
            ),
            (
                "q15_clean_noisy",
                &c_same_noisy,
                &bass_ok,
                true,
                "clean_same",
            ),
            (
                "q16_content_differs",
                &c_unc_1,
                &bass_ok,
                false,
                "content_differs",
            ),
            ("q17_drum_remix", &c_same, &bass_fail, false, "drum_remix"),
            (
                "q18_other_master",
                &c_other,
                &bass_ok,
                false,
                "other_version_or_master",
            ),
        ];
        for (name, curve, bass, exp_pass, exp_label) in q_cases {
            let d = decide_quality_clean(curve, bass, None, None);
            assert_eq!(
                (d.passed, d.label.as_str()),
                (exp_pass, exp_label),
                "case {name}: {d:?}"
            );
            passed_count += 1;
        }

        // 19..22: classify_wrong_version_pair
        let wv_cases: Vec<(&str, &CurveResult, &BassGateResult, &str, bool)> = vec![
            (
                "w19_same_master_clean",
                &c_same,
                &bass_ok,
                "auto_apply_clean",
                true,
            ),
            (
                "w20_same_master_dip",
                &c_unc_2,
                &bass_ok,
                "uncens_pipeline",
                false,
            ),
            (
                "w21_same_master_remix",
                &c_med_noise,
                &bass_fail,
                "uncens_pipeline",
                false,
            ),
            (
                "w22_diff_master_isrc",
                &c_other,
                &bass_fail,
                "auto_apply_isrc_matched",
                true,
            ),
        ];
        for (name, curve, bass, exp_branch, exp_pass) in wv_cases {
            let d = classify_wrong_version_pair(curve, bass, None, None);
            assert_eq!(
                (d.branch.as_str(), d.passed),
                (exp_branch, exp_pass),
                "case {name}: {d:?}"
            );
            passed_count += 1;
        }

        assert_eq!(passed_count, 22);
    }
}
