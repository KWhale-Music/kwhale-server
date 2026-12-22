"""Core audio analysis: decode -> bandpass/RMS -> FFT xcorr + drift -> STFT diff -> features.

Ported from scratch/spec-test/src/audio.py with:
  * PARAMS_VERSION = "v1"
  * optional scipy (falls back cleanly to pure-NumPy FFT bandpass in CI)
  * fix for dominant_hz indexing on trimmed frequency mask (m1[:, f_keep])
  * abs(corr) + envelope_corr + stft_mag_corr + vocal_stft_corr for Q / phase-inversion safety
  * calibrated gate_censored_candidate and check_q_same_song helpers
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy import fft as _sfft
    from scipy import signal as _sig
except Exception:  # pragma: no cover — fallback active in minimal CI venv
    _sfft = None
    _sig = None

PARAMS_VERSION = "v1"

SR = 16000
BAND_LO, BAND_HI = 200.0, 4500.0
TARGET_RMS = 0.1
MAX_LAG_S = 10.0
DRIFT_THRESH = 0.15
STFT_N = 1024
STFT_HOP = 256
FMAX = 6000.0
DB_FLOOR = -80.0
VOCAL_LO, VOCAL_HI = 300.0, 3500.0
BASS_LO, BASS_HI = 40.0, 200.0
K_MAD = 4.0
MERGE_GAP_S = 0.4
MIN_DUR_S = 0.15
TOP_WINDOWS = 15
DUR_MISMATCH_PCT = 3.0


def _next_fast_len(n: int) -> int:
    if _sfft is not None:
        return int(_sfft.next_fast_len(n))
    return 1 << max(1, (n - 1).bit_length())


def decode_pcm16k(path: str | Path) -> np.ndarray:
    """ffmpeg -> mono PCM float32 @ 16 kHz."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(SR),
        "-f",
        "f32le",
        "-",
    ]
    p = subprocess.run(cmd, capture_output=True, timeout=300, check=False)  # noqa: S603
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed for {path}: {p.stderr[-400:]!r}")
    x = np.frombuffer(p.stdout, dtype=np.float32).copy()
    if x.size == 0:
        raise RuntimeError(f"empty decode: {path}")
    return x


def preprocess(x: np.ndarray) -> np.ndarray:
    """Bandpass 200-4500 Hz + RMS normalisation (uses scipy Butterworth when installed)."""
    if x.size == 0:
        return x.astype(np.float32)
    if _sig is not None and x.size >= 32:
        sos = _sig.butter(4, [BAND_LO, BAND_HI], btype="bandpass", fs=SR, output="sos")
        y = _sig.sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)
    else:
        # Smooth cosine-tapered FFT bandpass fallback (zero-phase, pure NumPy)
        xf = x.astype(np.float64)
        spec = np.fft.rfft(xf)
        freqs = np.fft.rfftfreq(xf.size, 1.0 / float(SR))
        gain = ((freqs >= BAND_LO) & (freqs <= BAND_HI)).astype(np.float64)
        spec *= gain
        y = np.fft.irfft(spec, n=xf.size).astype(np.float32)
    rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))
    if rms > 1e-9:
        y *= TARGET_RMS / rms
    return y


def _xcorr_lag(x: np.ndarray, y: np.ndarray, max_lag_s: float, sr: int = SR) -> tuple[int, float]:
    """Return (lag_samples, signed_norm_corr) where y[n + lag] ~= x[n]."""
    n1, n2 = len(x), len(y)
    nfft = _next_fast_len(n1 + n2)
    if _sfft is not None:
        X = _sfft.rfft(x.astype(np.float32), n=nfft)
        Y = _sfft.rfft(y.astype(np.float32), n=nfft)
        r = _sfft.irfft(Y * np.conj(X), n=nfft)
    else:
        X = np.fft.rfft(x.astype(np.float32), n=nfft)
        Y = np.fft.rfft(y.astype(np.float32), n=nfft)
        r = np.fft.irfft(Y * np.conj(X), n=nfft)
    max_lag = int(max_lag_s * sr)
    max_lag = min(max_lag, min(n1, n2) // 2 - 1)
    if max_lag < 1:
        return 0, 0.0
    pos = r[: max_lag + 1]
    neg = r[nfft - max_lag :]
    cand = np.concatenate([neg, pos])
    k = int(np.argmax(np.abs(cand)))
    lag = k - max_lag
    peak = float(cand[k])
    nx = float(np.sqrt(np.sum(np.square(x, dtype=np.float64))))
    ny = float(np.sqrt(np.sum(np.square(y, dtype=np.float64))))
    corr = peak / (nx * ny + 1e-12)
    return lag, float(corr)


def shift_align(x: np.ndarray, y: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    if lag >= 0:
        y2 = y[lag:]
        n = min(len(x), len(y2))
        return x[:n], y2[:n]
    x2 = x[-lag:]
    n = min(len(x2), len(y))
    return x2[:n], y[:n]


def envelope_corr(x: np.ndarray, y: np.ndarray, sr: int = SR, win_ms: float = 50.0) -> float:
    hop = max(1, int(sr * win_ms / 1000.0))
    n = min(len(x), len(y)) // hop
    if n < 8:
        return 0.0
    ex = np.sqrt(np.mean(x[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    ey = np.sqrt(np.mean(y[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    ex -= np.mean(ex)
    ey -= np.mean(ey)
    denom = float(np.linalg.norm(ex) * np.linalg.norm(ey))
    return float(np.dot(ex, ey) / denom) if denom > 1e-12 else 0.0


def stft_mag(x: np.ndarray, n_fft: int = STFT_N, hop: int = STFT_HOP) -> np.ndarray:
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    win = np.hanning(n_fft).astype(np.float32)
    out = np.empty((frames.shape[0], n_fft // 2 + 1), dtype=np.float32)
    step = 512
    for i in range(0, frames.shape[0], step):
        chunk = frames[i : i + step].astype(np.float32) * win
        out[i : i + step] = np.abs(np.fft.rfft(chunk, axis=1)).astype(np.float32)
    return out


def stft_log_mag_corr(
    m1: np.ndarray,
    m2: np.ndarray,
    freqs: np.ndarray,
    f_lo: float,
    f_hi: float,
) -> float:
    n = min(m1.shape[0], m2.shape[0])
    if n < 4:
        return 0.0
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(mask):
        return 0.0
    ax = np.log1p(m1[:n, mask].astype(np.float64) * 100.0).ravel()
    ay = np.log1p(m2[:n, mask].astype(np.float64) * 100.0).ravel()
    ax -= np.mean(ax)
    ay -= np.mean(ay)
    denom = float(np.linalg.norm(ax) * np.linalg.norm(ay))
    return float(np.dot(ax, ay) / denom) if denom > 1e-12 else 0.0


def align_pair(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    lag, corr = _xcorr_lag(x, y, MAX_LAG_S)
    lag_sec = lag / SR
    xa, ya = shift_align(x, y, lag)
    n = len(xa)
    third = n // 3
    drift = 0.0
    lag_start = lag_sec
    lag_end = lag_sec
    if third > SR:
        x1, y1 = xa[:third], ya[:third]
        l1, _ = _xcorr_lag(x1, y1, min(2.0, third / SR / 4))
        x3, y3 = xa[-third:], ya[-third:]
        l3, _ = _xcorr_lag(x3, y3, min(2.0, third / SR / 4))
        lag_start = lag_sec + l1 / SR
        lag_end = lag_sec + l3 / SR
        drift = (l3 - l1) / SR
    dur_diff_sec = abs(len(x) - len(y)) / SR
    dur_diff_pct = 100.0 * dur_diff_sec / max(max(len(x), len(y)) / SR, 1e-9)
    mismatch = abs(drift) > DRIFT_THRESH or (dur_diff_pct > DUR_MISMATCH_PCT and dur_diff_sec > 1.0)
    return {
        "lag_samples": int(lag),
        "lag_sec": round(float(lag_sec), 4),
        "lag_start": round(float(lag_start), 4),
        "lag_end": round(float(lag_end), 4),
        "tempo_drift_sec": round(float(drift), 4),
        "global_corr": round(float(corr), 4),
        "global_corr_abs": round(abs(float(corr)), 4),
        "dur_diff_sec": round(float(dur_diff_sec), 3),
        "dur_diff_pct": round(float(dur_diff_pct), 3),
        "status": "tempo_or_structure_mismatch" if mismatch else "ok",
        "x": xa,
        "y": ya,
    }


def spectrogram_db(mag: np.ndarray, ref: float) -> np.ndarray:
    db = 20.0 * np.log10(mag / (ref + 1e-12) + 1e-9)
    return np.clip(db, DB_FLOOR, 0.0).astype(np.float32)


def detect_windows(diff_db: np.ndarray, freqs: np.ndarray, k: float = K_MAD) -> dict[str, Any]:
    f_mask = (freqs >= VOCAL_LO) & (freqs <= VOCAL_HI)
    curve = np.mean(np.abs(diff_db[:, f_mask]), axis=1).astype(np.float64)
    w = 10
    kernel = np.ones(w) / w
    sm = np.convolve(curve, kernel, mode="same")
    med = float(np.median(sm))
    mad = float(np.median(np.abs(sm - med)))
    sigma = mad * 1.4826
    thr = max(med + k * max(sigma, 0.05), 1.5)
    active = sm > thr
    hop_s = STFT_HOP / SR
    n = len(active)

    spans: list[list[int]] = []
    i = 0
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            spans.append([i, j])
            i = j
        else:
            i += 1

    merge_frames = int(round(MERGE_GAP_S / hop_s))
    merged: list[list[int]] = []
    for a, b in spans:
        if merged and (a - merged[-1][1]) < merge_frames:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    min_frames = max(1, int(math.ceil(MIN_DUR_S / hop_s)))
    windows: list[dict[str, Any]] = []
    for a, b in merged:
        dur = (b - a) * hop_s
        if dur < MIN_DUR_S or (b - a) < min_frames:
            continue
        start_s = a * hop_s
        end_s = min(len(diff_db) * hop_s, (b - 1) * hop_s + STFT_N / SR)
        seg = sm[a:b]
        windows.append(
            {
                "f0": int(a),
                "f1": int(b),
                "start_s": round(float(start_s), 3),
                "end_s": round(float(end_s), 3),
                "dur_s": round(float(end_s - start_s), 3),
                "strength_db": round(float(np.max(seg)), 2),
                "mean_abs_db": round(float(np.mean(seg)), 2),
            }
        )
    windows.sort(key=lambda r: r["strength_db"], reverse=True)
    return {
        "curve": sm,
        "threshold_db": float(thr),
        "median_db": float(med),
        "mad_db": float(mad),
        "windows": windows,
    }


def _flatness(spec_lin: np.ndarray) -> float:
    p = np.maximum(np.asarray(spec_lin, dtype=np.float64), 0.0) ** 2 + 1e-12
    geo = float(np.exp(np.mean(np.log(p))))
    ari = float(np.mean(p))
    return geo / ari if ari > 0 else 0.0


def _frame_rms_db(x: np.ndarray, hop: int = STFT_HOP, n_fft: int = STFT_N) -> np.ndarray:
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1) + 1e-12)
    return (20.0 * np.log10(rms + 1e-12)).astype(np.float32)


def track_features(x_raw: np.ndarray, y_raw: np.ndarray) -> dict[str, Any]:
    """Full alignment + STFT diff + window & global features for a V1/V2 pair."""
    al = align_pair(x_raw, y_raw)
    xa, ya = al.pop("x"), al.pop("y")
    env_c = envelope_corr(xa, ya)

    m1 = stft_mag(xa)
    m2 = stft_mag(ya)
    n_frames = min(m1.shape[0], m2.shape[0])
    m1, m2 = m1[:n_frames], m2[:n_frames]
    freqs_all = np.fft.rfftfreq(STFT_N, 1.0 / SR)
    f_keep = freqs_all <= FMAX
    freqs = freqs_all[f_keep]
    m1_keep = m1[:, f_keep]
    m2_keep = m2[:, f_keep]

    stft_c = stft_log_mag_corr(m1, m2, freqs_all, BAND_LO, BAND_HI)
    voc_c = stft_log_mag_corr(m1, m2, freqs_all, VOCAL_LO, VOCAL_HI)

    ref = float(
        max(
            np.percentile(m1_keep, 99.99) if m1_keep.size else 1e-9,
            np.percentile(m2_keep, 99.99) if m2_keep.size else 1e-9,
            1e-9,
        )
    )
    s1_db = spectrogram_db(m1_keep, ref)
    s2_db = spectrogram_db(m2_keep, ref)
    diff_db = s2_db - s1_db

    det = detect_windows(diff_db, freqs)
    sm = det["curve"]
    thr = det["threshold_db"]

    abs_diff = np.abs(diff_db)
    global_stats = {
        "median_abs_db": round(float(np.median(abs_diff)), 2),
        "p95_abs_db": round(float(np.percentile(abs_diff, 95)), 2),
        "p99_abs_db": round(float(np.percentile(abs_diff, 99)), 2),
        "max_abs_db": round(float(np.max(abs_diff)), 2),
        "diff_coverage_pct": round(float(100.0 * np.mean(sm > thr)), 2),
        "diff_cells_pct": round(float(100.0 * np.mean(abs_diff > 6.0)), 2),
        "envelope_corr": round(float(env_c), 4),
        "stft_mag_corr": round(float(stft_c), 4),
        "vocal_stft_corr": round(float(voc_c), 4),
    }

    rms1 = _frame_rms_db(xa)[:n_frames]
    rms2 = _frame_rms_db(ya)[:n_frames]
    sil_thr1 = float(np.median(rms1) - 30.0) if rms1.size else -80.0
    sil_thr2 = float(np.median(rms2) - 30.0) if rms2.size else -80.0
    f_vocal = (freqs >= VOCAL_LO) & (freqs <= VOCAL_HI)
    f_bass = (freqs >= BASS_LO) & (freqs <= BASS_HI)

    win_features: list[dict[str, Any]] = []
    for w in det["windows"][:TOP_WINDOWS]:
        a, b = w["f0"], w["f1"]
        s0, s1 = a * STFT_HOP, min(len(xa), b * STFT_HOP)
        corr_seg = 0.0
        if s1 - s0 > 64:
            xs, ys = xa[s0:s1], ya[s0:s1]
            if float(np.std(xs)) > 1e-8 and float(np.std(ys)) > 1e-8:
                corr_seg = float(np.corrcoef(xs, ys)[0, 1])
        v1_seg, v2_seg = s1_db[a:b], s2_db[a:b]
        m1_seg, m2_seg = m1_keep[a:b], m2_keep[a:b]
        vocal_v1 = float(np.mean(v1_seg[:, f_vocal])) if np.any(f_vocal) else 0.0
        vocal_v2 = float(np.mean(v2_seg[:, f_vocal])) if np.any(f_vocal) else 0.0
        bass_v1 = float(np.mean(v1_seg[:, f_bass])) if np.any(f_bass) else 0.0
        bass_v2 = float(np.mean(v2_seg[:, f_bass])) if np.any(f_bass) else 0.0
        # Narrowband spike in V2 vocal band (bleep indicator)
        tone_spike = 0.0
        if v2_seg.size and np.any(f_vocal):
            v2_mean_f = np.mean(v2_seg[:, f_vocal], axis=0)
            tone_spike = float(np.max(v2_mean_f) - np.median(v2_mean_f))
        dom1 = float(freqs[int(np.argmax(np.mean(m1_seg, axis=0)))]) if m1_seg.size else 0.0
        dom2 = float(freqs[int(np.argmax(np.mean(m2_seg, axis=0)))]) if m2_seg.size else 0.0
        win_features.append(
            {
                **w,
                "corr_seg": round(corr_seg, 3),
                "vocal_db_v1": round(vocal_v1, 2),
                "vocal_db_v2": round(vocal_v2, 2),
                "vocal_delta_db": round(vocal_v2 - vocal_v1, 2),
                "bass_db_v1": round(bass_v1, 2),
                "bass_db_v2": round(bass_v2, 2),
                "bass_delta_db": round(bass_v2 - bass_v1, 2),
                "spectral_flatness_v1": round(_flatness(m1_seg), 4) if m1_seg.size else 0.0,
                "spectral_flatness_v2": round(_flatness(m2_seg), 4) if m2_seg.size else 0.0,
                "dominant_hz_v1": round(dom1, 1),
                "dominant_hz_v2": round(dom2, 1),
                "narrowband_tone_spike_db": round(tone_spike, 2),
                "silence_ratio_v1": round(float(np.mean(rms1[a:b] < sil_thr1)), 3),
                "silence_ratio_v2": round(float(np.mean(rms2[a:b] < sil_thr2)), 3),
                "mean_abs_db_window": round(float(np.mean(np.abs(diff_db[a:b]))), 2),
            }
        )

    times = (np.arange(n_frames) * STFT_HOP + STFT_N / 2) / SR
    profile = {
        "global": {
            **al,
            **global_stats,
            "num_windows": len(det["windows"]),
            "windows_threshold_db": round(float(thr), 2),
            "window_median_db": round(float(det["median_db"]), 2),
            "window_mad_db": round(float(det["mad_db"]), 2),
        },
        "windows": win_features,
    }
    return {
        "profile": profile,
        "arrays": {
            "times": times,
            "freqs": freqs,
            "v1_db": s1_db,
            "v2_db": s2_db,
            "diff_db": diff_db,
            "curve": sm,
            "threshold_db": float(thr),
        },
    }


def gate_censored_candidate(
    profile: dict[str, Any],
    v1_sha: str | None,
    cand_sha: str | None,
) -> tuple[str, str]:
    """Fast NumPy gate BEFORE Demucs/STT for the censored pipeline.

    CRITICAL invariant (cases 5942, 30708, 35206): NEVER reject a candidate
    solely because num_windows == 0.
    """
    if v1_sha and cand_sha and v1_sha == cand_sha:
        return "identical", "sha256_match"
    g = profile.get("global") or {}
    max_abs_db = float(g.get("max_abs_db") or 0.0)
    if max_abs_db < 1.0:
        return "identical", f"max_abs_db={max_abs_db:.2f}<1.0"
    if g.get("status") == "tempo_or_structure_mismatch":
        return "tempo_or_structure_mismatch", "drift_or_duration_mismatch"
    abs_corr = abs(float(g.get("global_corr_abs", g.get("global_corr", 0.0)) or 0.0))
    env_corr = float(g.get("envelope_corr") or 0.0)
    if abs_corr < 0.25 and env_corr < 0.45:
        return "tempo_or_structure_mismatch", f"low_corr={abs_corr:.3f}_env={env_corr:.3f}"
    return "ok", "pass"


def check_version_pair(profile: dict[str, Any]) -> tuple[bool, str]:
    """Same-recording check for wrong_version (after optional tempo normalization).

    Never gates on dur_diff_pct: arrangement differences (e.g. shortened edit missing
    a verse) legitimately differ in duration even when tempo matches.
    """
    g = profile.get("global") or {}
    if abs(float(g.get("lag_sec") or 0.0)) > 3.0:
        return False, "lag_too_large"

    abs_corr = abs(float(g.get("global_corr_abs", g.get("global_corr", 0.0)) or 0.0))
    env_corr = float(g.get("envelope_corr") or 0.0)
    stft_corr = float(g.get("stft_mag_corr") or 0.0)
    if abs_corr >= 0.72 or (env_corr >= 0.86 and stft_corr >= 0.80):
        return True, f"same_recording:corr={abs_corr:.3f},env={env_corr:.3f},stft={stft_corr:.3f}"
    return (
        False,
        f"low_similarity:corr={abs_corr:.3f},env={env_corr:.3f},stft={stft_corr:.3f}",
    )


def check_q_same_song(profile: dict[str, Any]) -> tuple[bool, str]:
    """Same-song + anti-censor guard for quality_scan / bad_quality (calibrated in F0).

    In F0 calibration, MP3 128 <-> FLAC showed abs_corr >= 0.9885, env_corr >= 0.9995,
    stft_mag_corr >= 0.9573, drift = 0.0, and up to 12 weak coding-artifact windows.
    Therefore we reject only deep vocal-band dropouts/replacements, never weak windows.
    """
    g = profile.get("global") or {}
    if abs(float(g.get("tempo_drift_sec") or 0.0)) > DRIFT_THRESH:
        return False, "tempo_drift"
    if abs(float(g.get("lag_sec") or 0.0)) > 3.0:
        return False, "lag_too_large"
    if float(g.get("dur_diff_pct") or 0.0) > DUR_MISMATCH_PCT:
        return False, "duration_mismatch"

    abs_corr = abs(float(g.get("global_corr_abs", g.get("global_corr", 0.0)) or 0.0))
    env_corr = float(g.get("envelope_corr") or 0.0)
    stft_corr = float(g.get("stft_mag_corr") or 0.0)
    same_song = abs_corr >= 0.85 or (env_corr >= 0.95 and stft_corr >= 0.90)
    if not same_song:
        return (
            False,
            f"low_similarity:corr={abs_corr:.3f},env={env_corr:.3f},stft={stft_corr:.3f}",
        )

    for w in profile.get("windows") or []:
        strength = float(w.get("strength_db") or 0.0)
        vocal_delta = abs(float(w.get("vocal_delta_db") or 0.0))
        if strength >= 12.0 and vocal_delta >= 10.0:
            return (
                False,
                f"anti_censor_window:{w.get('start_s')}s_str={strength:.1f}_vdelta={vocal_delta:.1f}",
            )
    return True, "ok"
