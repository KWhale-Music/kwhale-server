"""Deterministic replacement verifier: GigaAM SSL embeddings + NumPy bass gate.

No LLM, no STT, no temperature, no nondeterministic separator. Curve algorithm is the
exact validated frame-cosine method (40 ms frame step, 1 s windows / 0.2 s hop, anchor-lag
alignment, MAD threshold) plus an honest FFT bass-band (30-150 Hz) envelope check outside
divergence intervals that rejects drum-remix candidates without vocal-stem separation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import signal
import sys
import time
import urllib.request
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np

from ...config import settings
from .media_utils import decode_wav16_mono

log = logging.getLogger("kwhale.replacement.verifier")

PARAMS_VERSION = "gigaam-ssl-v1"
GIGAAM_CKPT_NAME = "multilingual_v2_ssl.ckpt"
GIGAAM_CKPT_MD5 = "ea8a54fb545b2e0f89a7f23dd9bcd807"
GIGAAM_CKPT_URL = f"https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/{GIGAAM_CKPT_NAME}"
GIGAAM_ONNX_W8_NAME = "multilingual_v2_ssl_encoder_w8.onnx"
GIGAAM_ONNX_META_NAME = "gigaam_ssl_meta.json"

CancelCheck = Callable[[], Awaitable[bool]]


# ══════════════════════════════════════════════════════════════════════════════
# Pure NumPy math (deterministic, unit-tested offline)
# ══════════════════════════════════════════════════════════════════════════════


def l2norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-9)).astype(np.float32)


def interp_rows(mat: np.ndarray, pos: np.ndarray) -> np.ndarray:
    pos = np.clip(pos, 0.0, float(mat.shape[0] - 1))
    idx0 = np.floor(pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, mat.shape[0] - 1)
    w = (pos - idx0)[:, None].astype(np.float32)
    return mat[idx0] * (1.0 - w) + mat[idx1] * w


def compute_curve(
    v1_emb: np.ndarray, cand_emb: np.ndarray, dt: float = 0.04
) -> dict[str, Any]:
    """Frame-embedding cosine curve and divergence intervals (no sentinel -1.0 windows)."""
    r1 = v1_emb.astype(np.float32)
    rc = cand_emb.astype(np.float32)
    if r1.shape[0] < r1.shape[1]:
        r1 = r1.T
    if rc.shape[0] < rc.shape[1]:
        rc = rc.T
    v1 = l2norm_rows(r1)
    c = l2norm_rows(rc)
    dt = float(dt) if dt > 0 else 0.04
    dur1 = v1.shape[0] * dt
    dur2 = c.shape[0] * dt
    if dur1 < 2.0 or dur2 < 2.0:
        return {
            "params": {
                "dt_s": dt, "window_s": 1.0, "hop_s": 0.2, "residual_tolerance_s": 0.2,
                "median_cos": 0.0, "mad_sigma": 1.0, "drop_threshold": 0.08,
                "cos_threshold": -0.08, "global_lag_s": 0.0, "min_interval_s": 0.3, "merge_gap_s": 0.5,
            },
            "duration_v1_s": round(dur1, 2), "duration_cand_s": round(dur2, 2),
            "t": [], "cos": [], "lag_s": [], "intervals": [], "error": "too_short_for_curve",
        }

    # 1) Coarse global lag (cand_time = v1_time + lag) on 0.5 s samples
    t_min = min(5.0, dur1 * 0.2)
    ts_coarse = np.arange(t_min, max(t_min + 0.5, dur1 - t_min), 0.5)
    u1_coarse = l2norm_rows(interp_rows(v1, ts_coarse / dt))
    lags_global = np.arange(-12.0, 12.001, 0.05)
    best_lg, best_sc = 0.0, -2.0
    for lg in lags_global:
        pos = (ts_coarse + lg) / dt
        valid = (pos >= 0) & (pos < c.shape[0] - 1)
        if valid.sum() < 5:
            continue
        u2g = l2norm_rows(interp_rows(c, pos))
        sc = float(np.mean(np.sum(u1_coarse[valid] * u2g[valid], axis=1)))
        if sc > best_sc:
            best_sc, best_lg = sc, float(lg)

    # 2) Smooth local lag per 6 s anchor block (every 4 s) within +/-1.2 s of global lag
    anchor_centers = np.arange(min(3.0, dur1 * 0.25), max(min(3.0, dur1 * 0.25) + 0.1, dur1 - 3.0), 4.0)
    local_lags: list[float] = []
    anchor_valid: list[float] = []
    for ac in anchor_centers:
        tb = np.arange(max(0.0, ac - 2.5), min(ac + 2.5, dur1), 0.16)
        if len(tb) < 5:
            continue
        u1b = interp_rows(v1, tb / dt)
        lags = np.linspace(best_lg - 1.2, best_lg + 1.2, 49)
        scores = np.full(len(lags), -1e9)
        for li, lg in enumerate(lags):
            ct = tb + lg
            ok = (ct >= 0) & (ct < dur2)
            if ok.sum() < 5:
                continue
            u2b = l2norm_rows(interp_rows(c, ct[ok] / dt))
            scores[li] = float(np.mean(np.sum(u1b[ok] * u2b, axis=1)))
        bi = int(np.argmax(scores))
        if scores[bi] > -1e8:
            local_lags.append(float(lags[bi]))
            anchor_valid.append(float(ac))
    if not anchor_valid:
        anchor_valid = [0.0, dur1]
        local_lags = [best_lg, best_lg]

    # 3) Cosine curve on 1 s windows every 0.2 s (max over residual +/-0.2 s local jitter)
    t_centers_all = np.arange(min(1.0, dur1 * 0.25), max(min(1.0, dur1 * 0.25) + 0.1, dur1 - 1.0), 0.2)
    lags_t = np.interp(t_centers_all, np.array(anchor_valid), np.array(local_lags))
    t_kept: list[float] = []
    cos_vals: list[float] = []
    lag_kept: list[float] = []
    for t, lg in zip(t_centers_all, lags_t, strict=True):
        t0, t1 = max(0.0, t - 0.5), min(dur1, t + 0.5)
        p1 = np.arange(t0, t1, dt)
        if len(p1) < 5:
            continue
        u1w = interp_rows(v1, p1 / dt).mean(axis=0)
        u1w = u1w / max(float(np.linalg.norm(u1w)), 1e-9)
        best_c: float | None = None
        for resid in (-0.2, -0.1, 0.0, 0.1, 0.2):
            ct_c = t + lg + resid - 0.5
            ct_e = t + lg + resid + 0.5
            c0, c1 = max(0.0, ct_c), min(dur2, ct_e)
            if c1 - c0 < 0.2:
                continue
            p2 = np.arange(c0, c1, dt)
            if len(p2) < 5:
                continue
            u2w = interp_rows(c, p2 / dt).mean(axis=0)
            u2w = u2w / max(float(np.linalg.norm(u2w)), 1e-9)
            val = float(np.dot(u1w, u2w))
            if best_c is None or val > best_c:
                best_c = val
        if best_c is not None:
            t_kept.append(float(t))
            cos_vals.append(float(best_c))
            lag_kept.append(float(lg))

    cos_arr = np.array(cos_vals, dtype=np.float64)
    if cos_arr.size == 0:
        cos_arr = np.array([0.0], dtype=np.float64)
        t_kept = [0.0]
        lag_kept = [best_lg]
    t_arr = np.array(t_kept, dtype=np.float64)
    med = float(np.median(cos_arr))
    mad_sig = float(1.4826 * np.median(np.abs(cos_arr - med)))
    drop_thr_raw = max(4.0 * mad_sig, 0.08)
    drop_thr_cap = 0.14
    drop_thr = min(drop_thr_raw, drop_thr_cap)
    thr = med - drop_thr

    below = cos_arr < thr
    runs: list[list[float]] = []
    i = 0
    n = len(t_arr)
    while i < n:
        if below[i]:
            j = i
            while j + 1 < n and below[j + 1]:
                j += 1
            runs.append([float(t_arr[i]), float(t_arr[j]) + 0.2])
            i = j + 1
        else:
            i += 1
    merged: list[list[float]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < 0.5:
            merged[-1][1] = r[1]
        else:
            merged.append(r)

    intervals = []
    for s0, e0 in merged:
        s_r, e_r = max(0.0, float(s0 - 0.1)), min(dur1, float(e0 + 0.1))
        if e_r - s_r < 0.3:
            continue
        mask = (t_arr >= s_r - 0.2) & (t_arr <= e_r + 0.2)
        vals = cos_arr[mask]
        if vals.size == 0:
            continue
        intervals.append({
            "start_s": round(s_r, 2),
            "end_s": round(e_r, 2),
            "dur_s": round(e_r - s_r, 2),
            "mean_cos": round(float(np.mean(vals)), 4),
            "min_cos": round(float(np.min(vals)), 4),
            "drop_vs_median": round(med - float(np.min(vals)), 4),
            "mean_lag_s": round(float(np.mean(np.array(lag_kept)[mask])), 3),
        })

    return {
        "params": {
            "dt_s": dt, "window_s": 1.0, "hop_s": 0.2, "residual_tolerance_s": 0.2,
            "median_cos": round(med, 4), "mad_sigma": round(mad_sig, 4),
            "drop_threshold_raw": round(drop_thr_raw, 4),
            "drop_threshold_cap": drop_thr_cap,
            "drop_threshold": round(drop_thr, 4), "cos_threshold": round(thr, 4),
            "global_lag_s": round(best_lg, 3), "min_interval_s": 0.3, "merge_gap_s": 0.5,
        },
        "duration_v1_s": round(dur1, 2),
        "duration_cand_s": round(dur2, 2),
        "t": [round(float(x), 2) for x in t_arr],
        "cos": [round(float(x), 4) for x in cos_arr],
        "lag_s": [round(float(x), 3) for x in lag_kept],
        "intervals": intervals,
    }


def _bandpass_fft(x: np.ndarray, lo: float, hi: float, sr: int = 16000) -> np.ndarray:
    n = len(x)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = np.zeros_like(freqs)
    mask[(freqs >= lo) & (freqs <= hi)] = 1.0
    left = (freqs >= lo - 10) & (freqs < lo)
    right = (freqs > hi) & (freqs <= hi + 10)
    mask[left] = 0.5 * (1 - np.cos(np.pi * (freqs[left] - (lo - 10)) / 10.0))
    mask[right] = 0.5 * (1 + np.cos(np.pi * (freqs[right] - hi) / 10.0))
    return np.fft.irfft(spec * mask, n=n)


def bass_envelope(pcm: np.ndarray, sr: int = 16000, lo: float = 30.0, hi: float = 150.0) -> np.ndarray:
    """20 ms RMS log-envelope of the FFT-bandpassed 30-150 Hz signal."""
    la = _bandpass_fft(pcm.astype(np.float32), lo, hi, sr)
    hop = int(sr * 0.02)
    na = (len(la) // hop) * hop
    if na < hop * 50:
        return np.zeros(0, dtype=np.float32)
    rms = np.sqrt(np.mean(la[:na].reshape(-1, hop) ** 2, axis=1) + 1e-12)
    return np.log1p(rms * 50.0).astype(np.float32)


def compute_bass_gate(
    pcm_v1: np.ndarray,
    pcm_cand: np.ndarray,
    curve: dict[str, Any],
    *,
    sr: int = 16000,
    lo: float = 30.0,
    hi: float = 150.0,
    exclude_intervals: bool = True,
) -> dict[str, Any]:
    ea = bass_envelope(pcm_v1, sr=sr, lo=lo, hi=hi)
    eb = bass_envelope(pcm_cand, sr=sr, lo=lo, hi=hi)
    return compute_bass_gate_from_env(ea, eb, curve, exclude_intervals=exclude_intervals)


def compute_bass_gate_from_env(
    ea: np.ndarray, eb: np.ndarray, curve: dict[str, Any], *, exclude_intervals: bool = True
) -> dict[str, Any]:
    """Envelope correlation around embedding global lag outside divergence intervals."""
    hop_rate = 50.0
    if len(ea) < 100 or len(eb) < 100:
        return {"bass_med_cos": None, "bass_mean_cos": None, "lag_offset_s": 0.0, "n_blocks": 0, "bass_ok": True, "note": "too_short"}

    lg_frames = float((curve.get("params") or {}).get("global_lag_s") or 0.0)
    max_lag = int(3.0 * hop_rate)
    center_k = int(round(lg_frames * hop_rate))
    best_k = center_k
    best_cc = -1e18
    ea_z = ea - ea.mean()
    eb_z = eb - eb.mean()
    for k in range(center_k - max_lag, center_k + max_lag + 1):
        sa = max(0, -k)
        sb = max(0, k)
        nn = min(len(ea_z) - sa, len(eb_z) - sb)
        if nn < 100:
            continue
        cc = float(np.dot(ea_z[sa:sa + nn], eb_z[sb:sb + nn]))
        if cc > best_cc:
            best_cc = cc
            best_k = k

    b_corrs: list[float] = []
    dur = min(len(ea) / hop_rate, len(eb) / hop_rate - abs(best_k / hop_rate))
    ivs = curve.get("intervals") or []
    for t0 in np.arange(2.0, max(2.1, dur - 2.0), 1.0):
        t0 = float(t0)
        if exclude_intervals and any(x["start_s"] - 0.4 <= t0 <= x["end_s"] + 0.4 for x in ivs):
            continue
        i0 = int(round(t0 * hop_rate))
        j0 = int(round((t0 + best_k / hop_rate) * hop_rate))
        win = int(hop_rate)
        if j0 < 0 or j0 + win > len(eb) or i0 < 0 or i0 + win > len(ea):
            continue
        xa = ea[i0:i0 + win]
        xb = eb[j0:j0 + win]
        if xa.std() < 1e-4 or xb.std() < 1e-4:
            continue
        b_corrs.append(float(np.corrcoef(xa, xb)[0, 1]))
    med = round(float(np.median(b_corrs)), 4) if b_corrs else None
    mean = round(float(np.mean(b_corrs)), 4) if b_corrs else None
    bass_ok = True if len(b_corrs) < 5 else bool(med is not None and med >= 0.75)
    return {
        "bass_med_cos": med,
        "bass_mean_cos": mean,
        "lag_offset_s": round(best_k / hop_rate, 3),
        "n_blocks": len(b_corrs),
        "bass_ok": bass_ok,
        "note": "insufficient_blocks" if len(b_corrs) < 5 else "",
    }


# ══════════════════════════════════════════════════════════════════════════════
# Decision rules (thresholds over the deterministic curve + bass gate)
# ══════════════════════════════════════════════════════════════════════════════


def _bass_passes(bass_info: dict[str, Any], min_bass_corr: float) -> tuple[bool, str]:
    if bass_info.get("n_blocks", 0) < 5:
        return True, "bass_insufficient_blocks_skipped"
    val = bass_info.get("bass_med_cos")
    if val is None or float(val) < min_bass_corr:
        return False, f"bass_below:{val}<{min_bass_corr}"
    return True, f"bass_ok:{val}>={min_bass_corr}"


def decide_uncensored(
    curve: dict[str, Any],
    bass_info: dict[str, Any],
    *,
    min_bg_cos: float | None = None,
    min_bass_corr: float | None = None,
) -> dict[str, Any]:
    """Uncensored candidate vs censored V1: same master, has local vocal divergences, bass matches."""
    min_bg = float(settings.gigaam_min_bg_cos if min_bg_cos is None else min_bg_cos)
    min_bass = float(settings.gigaam_min_bass_corr if min_bass_corr is None else min_bass_corr)
    med = float((curve.get("params") or {}).get("median_cos") or 0.0)
    n_iv = len(curve.get("intervals") or [])
    bass_ok, bass_why = _bass_passes(bass_info, min_bass)
    reasons: list[str] = []

    if med < min_bg:
        reasons.append(f"median_cos_below:{med:.4f}<{min_bg}")
        return {"passed": False, "label": "other_version", "reasons": reasons + [bass_why]}
    if not bass_ok:
        reasons.append(bass_why)
        return {"passed": False, "label": "drum_remix_or_instrumental", "reasons": reasons}
    if n_iv == 0:
        label = "same_censored" if med >= 0.95 else "same_version_low_diff"
        return {"passed": False, "label": label, "reasons": [f"no_divergence_intervals(med={med:.4f})", bass_why]}
    return {
        "passed": True, "label": "uncensored",
        "reasons": [f"median_cos_ok:{med:.4f}>={min_bg}", f"divergence_intervals:{n_iv}", bass_why],
    }


def decide_quality_clean(
    curve: dict[str, Any],
    bass_info: dict[str, Any],
    *,
    min_bg_cos: float | None = None,
    min_bass_corr: float | None = None,
) -> dict[str, Any]:
    """Quality upgrade gate: candidate must match V1 content with zero local divergences."""
    min_bg = float(settings.gigaam_quality_min_bg_cos if min_bg_cos is None else min_bg_cos)
    min_bass = float(settings.gigaam_min_bass_corr if min_bass_corr is None else min_bass_corr)
    med = float((curve.get("params") or {}).get("median_cos") or 0.0)
    n_iv = len(curve.get("intervals") or [])
    bass_ok, bass_why = _bass_passes(bass_info, min_bass)
    reasons: list[str] = []
    if med < min_bg:
        reasons.append(f"median_cos_below:{med:.4f}<{min_bg}")
        return {"passed": False, "label": "other_version_or_master", "reasons": reasons}
    if n_iv > 0:
        reasons.append(f"content_divergences_present:{n_iv}(possible censorship/cut)")
        return {"passed": False, "label": "content_differs", "reasons": reasons + [bass_why]}
    if not bass_ok:
        reasons.append(bass_why)
        return {"passed": False, "label": "drum_remix", "reasons": reasons}
    return {"passed": True, "label": "clean_same", "reasons": [f"median_cos_ok:{med:.4f}>={min_bg}", "zero_intervals", bass_why]}


def classify_wrong_version_pair(
    curve: dict[str, Any],
    bass_info: dict[str, Any],
    *,
    min_bg_cos: float | None = None,
    min_bass_corr: float | None = None,
) -> dict[str, Any]:
    """Censorship check of an ISRC-duration candidate inside wrong_version.

    V1 itself may be a wrong master/recording (that is why the job exists), so low
    `median_cos` with V1 is NOT a reason to reject the candidate. Only when candidate
    and V1 share the same master (`median_cos >= min_bg`) do local divergences point to
    censorship/edit divergence -> route the job through the uncens pipeline.
    """
    min_bg = float(settings.gigaam_min_bg_cos if min_bg_cos is None else min_bg_cos)
    min_bass = float(settings.gigaam_min_bass_corr if min_bass_corr is None else min_bass_corr)
    med = float((curve.get("params") or {}).get("median_cos") or 0.0)
    n_iv = len(curve.get("intervals") or [])
    bass_ok, bass_why = _bass_passes(bass_info, min_bass)
    if med >= min_bg:
        if n_iv == 0 and bass_ok:
            return {
                "branch": "auto_apply_clean", "passed": True, "label": "no_censorship_divergence",
                "reasons": [f"same_master_median_cos:{med:.4f}", "zero_intervals", bass_why],
            }
        return {
            "branch": "uncens_pipeline", "passed": False, "label": "divergence_on_same_master",
            "reasons": [f"same_master_median_cos:{med:.4f}", f"intervals:{n_iv}", bass_why],
        }
    # V1 is a different master/version: accept verified ISRC-duration match, never penalize for differing from wrong V1
    return {
        "branch": "auto_apply_isrc_matched", "passed": True, "label": "v1_different_master_accept_isrc",
        "reasons": [f"median_cos_vs_v1:{med:.4f}<{min_bg} (V1 is another version/master; matching ISRC duration)"],
    }


# ══════════════════════════════════════════════════════════════════════════════
# Embedding store, verdict cache, auto-cleanup
# ══════════════════════════════════════════════════════════════════════════════


class EmbeddingStore:
    def __init__(self, root: Path | None = None) -> None:
        base = Path(root) if root is not None else Path(settings.replacement_cache_dir)
        self.dir = base / "emb_ssl"
        self.verdict_dir = base / "enc_verdicts"

    def emb_path(self, sha: str) -> Path:
        return self.dir / f"{sha}.npz"

    def load(self, sha: str) -> dict[str, Any] | None:
        p = self.emb_path(sha)
        if not p.is_file():
            return None
        try:
            with np.load(p, allow_pickle=False) as z:
                emb = z["emb"].astype(np.float32)
                dt = float(z["dt"]) if "dt" in z else 0.04
                dur = float(z["dur"]) if "dur" in z else float(emb.shape[0]) * dt
                env_arr = z["env"] if "env" in z else np.zeros(0, dtype=np.float32)
                env = env_arr.astype(np.float32) if env_arr.size > 0 else None
            os.utime(p, None)  # refresh mtime for LRU/TTL sweep
            return {"sha": sha, "emb": emb, "dt": dt, "dur": dur, "env": env}
        except Exception as exc:  # noqa: BLE001
            log.warning("embedding cache corrupt for %s: %s", sha[:12], exc)
            p.unlink(missing_ok=True)
            return None

    def save(self, sha: str, emb: np.ndarray, dt: float, dur: float, env: np.ndarray | None = None) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.emb_path(sha)
        tmp = self.dir / f".{sha}.{uuid.uuid4().hex[:8]}.tmp"
        env_arr = np.asarray(env, dtype=np.float32) if env is not None else np.zeros(0, dtype=np.float32)
        with open(tmp, "wb") as fh:
            np.savez(fh, emb=emb.astype(np.float16), dt=np.float64(dt), dur=np.float64(dur), env=env_arr)
        os.replace(tmp, p)
        return p

    def verdict_key(self, v1_sha: str, cand_sha: str) -> Path:
        return self.verdict_dir / f"{v1_sha[:32]}_{cand_sha[:32]}_{PARAMS_VERSION}.json"

    def load_verdict(self, v1_sha: str, cand_sha: str) -> dict[str, Any] | None:
        p = self.verdict_key(v1_sha, cand_sha)
        if not p.is_file():
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            os.utime(p, None)
            return d if isinstance(d, dict) else None
        except Exception:  # noqa: BLE001
            return None

    def save_verdict(self, v1_sha: str, cand_sha: str, payload: dict[str, Any]) -> None:
        try:
            self.verdict_dir.mkdir(parents=True, exist_ok=True)
            p = self.verdict_key(v1_sha, cand_sha)
            tmp = p.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, p)
        except OSError as exc:
            log.debug("verdict cache write failed: %s", exc)

    def cleanup_after_job(
        self, used_shas: set[str], keep_shas: set[str], ttl_hours: float | None = None
    ) -> dict[str, Any]:
        """Auto-clean embeddings after a job: delete job's temporary embeddings and stale orphans."""
        ttl_s = float(ttl_hours if ttl_hours is not None else settings.gigaam_emb_ttl_hours) * 3600.0
        now = time.time()
        deleted_now = 0
        deleted_stale = 0
        freed_bytes = 0
        deleted_files: list[str] = []
        if not self.dir.is_dir():
            return {"deleted_now": 0, "deleted_stale": 0, "freed_mb": 0.0}

        for p in list(self.dir.glob("*.npz")):
            sha = p.stem
            try:
                age = now - p.stat().st_mtime
                sz = p.stat().st_size
            except OSError:
                continue
            if sha in keep_shas:
                continue
            if sha in used_shas:
                freed_bytes += sz
                deleted_now += 1
                deleted_files.append(sha[:12])
                p.unlink(missing_ok=True)
            elif age > ttl_s:
                freed_bytes += sz
                deleted_stale += 1
                p.unlink(missing_ok=True)
        # Clean stale partial writes
        for tmp in self.dir.glob("*.tmp"):
            try:
                if now - tmp.stat().st_mtime > 3600.0:
                    tmp.unlink(missing_ok=True)
            except OSError:
                pass
        # Verdict cache: bound size by TTL (7 days) so stale pair verdicts don't grow forever
        verdict_deleted = 0
        if self.verdict_dir.is_dir():
            v_ttl = 7 * 86400.0
            for vp in self.verdict_dir.glob("*.json"):
                try:
                    if now - vp.stat().st_mtime > v_ttl:
                        vp.unlink(missing_ok=True)
                        verdict_deleted += 1
                except OSError:
                    pass
        return {
            "deleted_now": deleted_now,
            "deleted_stale": deleted_stale,
            "verdict_cache_expired": verdict_deleted,
            "freed_mb": round(freed_bytes / (1024 * 1024), 2),
            "deleted_sample": deleted_files[:20],
        }


# ══════════════════════════════════════════════════════════════════════════════
# Model weights + isolated batch inference runner
# ══════════════════════════════════════════════════════════════════════════════


def ensure_model_ckpt(model_dir: Path | None = None) -> Path:
    """Ensure `multilingual_v2_ssl.ckpt` is present and MD5-verified (once via marker)."""
    mdir = Path(model_dir) if model_dir is not None else Path(settings.gigaam_model_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    ckpt = mdir / GIGAAM_CKPT_NAME
    marker = mdir / f"{GIGAAM_CKPT_NAME}.md5ok"

    def _md5_ok() -> bool:
        if not ckpt.is_file() or ckpt.stat().st_size < 1_000_000_000:
            return False
        if marker.is_file() and marker.read_text().strip() == GIGAAM_CKPT_MD5:
            return True
        h = hashlib.md5()
        with ckpt.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        ok = h.hexdigest() == GIGAAM_CKPT_MD5
        if ok:
            marker.write_text(GIGAAM_CKPT_MD5, encoding="utf-8")
        return ok

    if _md5_ok():
        return ckpt
    part = mdir / f".{GIGAAM_CKPT_NAME}.{uuid.uuid4().hex[:8]}.part"
    try:
        urllib.request.urlretrieve(GIGAAM_CKPT_URL, str(part))  # noqa: S310 — pinned official URL + MD5 below
        os.replace(part, ckpt)
        marker.unlink(missing_ok=True)
        if not _md5_ok():
            raise RuntimeError("GigaAM ckpt MD5 mismatch after download")
        return ckpt
    finally:
        part.unlink(missing_ok=True)


def resolve_model_artifacts(model_dir: Path | None = None) -> dict[str, Any]:
    """Select verified encoder backend: tcpp_vulkan (RX 550) -> ONNX W8 (CPU) -> PyTorch fp32."""
    tcpp_lib = Path(settings.tcpp_lib_dir)
    tcpp_model = Path(settings.tcpp_model_path) if settings.tcpp_model_path else None
    if (
        tcpp_model is not None
        and (tcpp_lib / "libtranscribe.so").is_file()
        and tcpp_model.is_file()
    ):
        return {
            "backend": "tcpp_vulkan",
            "tcpp_lib_dir": tcpp_lib,
            "tcpp_model_path": tcpp_model,
            "tcpp_device_index": int(settings.tcpp_device_index),
            "onnx_path": None,
            "meta_path": None,
            "ckpt_path": None,
        }
    mdir = Path(model_dir) if model_dir is not None else Path(settings.gigaam_model_dir)
    onnx_w8 = mdir / GIGAAM_ONNX_W8_NAME
    meta = mdir / GIGAAM_ONNX_META_NAME
    if onnx_w8.is_file() and meta.is_file():
        return {"backend": "onnx_w8", "onnx_path": onnx_w8, "meta_path": meta, "ckpt_path": None}
    ckpt = ensure_model_ckpt(mdir)
    return {"backend": "torch_fp32", "onnx_path": None, "meta_path": None, "ckpt_path": ckpt}


class GigaAMRunner:
    def __init__(
        self,
        store: EmbeddingStore | None = None,
        ckpt_path: Path | None = None,
        threads: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.store = store or EmbeddingStore()
        self.ckpt_path = ckpt_path
        self.threads = max(1, int(threads or settings.gigaam_threads))
        self.batch_size = max(1, int(batch_size or settings.gigaam_batch_size))
        self.stats = {"cache_hits": 0, "computed": 0, "batches": 0, "inference_s_total": 0.0, "model_load_s_total": 0.0, "max_peak_rss_mb": 0.0}
        self._artifacts: dict[str, Any] | None = None

    async def _ckpt_or_onnx(self) -> dict[str, Any]:
        if self.ckpt_path and self.ckpt_path.is_file():
            return {"backend": "torch_fp32", "onnx_path": None, "meta_path": None, "ckpt_path": self.ckpt_path}
        if self._artifacts is not None:
            return self._artifacts
        self._artifacts = await asyncio.to_thread(resolve_model_artifacts)
        return self._artifacts

    async def get_or_encode(
        self,
        files: list[dict[str, Any]],
        work_dir: Path,
        cancel_check: CancelCheck | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return {sha: {emb, dt, dur}} computing missing embeddings in isolated batches.

        `files` items: {"sha": ..., "path": <any audio path>} (decoded to 16k mono wav here).
        """
        out: dict[str, dict[str, Any]] = {}
        to_compute: list[dict[str, Any]] = []
        seen: set[str] = set()
        wav_dir = work_dir / "wav16"
        wav_dir.mkdir(parents=True, exist_ok=True)

        for f in files:
            sha = str(f["sha"])
            if sha in seen:
                continue
            seen.add(sha)
            cached = self.store.load(sha)
            if cached is not None:
                out[sha] = cached
                self.stats["cache_hits"] += 1
                continue
            src = Path(f["path"])
            dst_wav = wav_dir / f"{sha[:20]}.wav"
            dec = await asyncio.to_thread(decode_wav16_mono, src, dst_wav)
            if not dec.get("ok"):
                raise RuntimeError(f"decode_wav16_failed:{sha[:12]}:{dec.get('error')}")
            env = bass_envelope(dec["pcm"])
            to_compute.append({"sha": sha, "wav_path": dst_wav, "env": env, "dec": dec})

        if to_compute:
            artifacts = await self._ckpt_or_onnx()
            tmp_dir = work_dir / f"emb_batch_{uuid.uuid4().hex[:8]}"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            try:
                for start in range(0, len(to_compute), self.batch_size):
                    if cancel_check and await cancel_check():
                        raise asyncio.CancelledError("job cancelled during embedding")
                    chunk = to_compute[start:start + self.batch_size]
                    batch = await self._run_one_batch(artifacts, chunk, tmp_dir)
                    for item in chunk:
                        sha = item["sha"]
                        npz_path = Path(batch["paths"][sha])
                        if not npz_path.is_file():
                            raise RuntimeError(f"missing_output_npz_for:{sha[:12]}")
                        with np.load(npz_path, allow_pickle=False) as z:
                            emb = z["emb"].astype(np.float32)
                            dt = float(z["dt"]) if "dt" in z else 0.04
                            dur = float(z["dur"]) if "dur" in z else float(emb.shape[0]) * dt
                        self.store.save(sha, emb, dt, dur, env=item["env"])
                        out[sha] = {"sha": sha, "emb": emb, "dt": dt, "dur": dur, "env": item["env"]}
                        npz_path.unlink(missing_ok=True)
                        self.stats["computed"] += 1
                    self.stats["batches"] += 1
                    self.stats["inference_s_total"] = round(self.stats["inference_s_total"] + float(batch["summary"].get("total_inference_s") or 0), 3)
                    self.stats["model_load_s_total"] = round(self.stats["model_load_s_total"] + float(batch["summary"].get("model_load_s") or 0), 2)
                    self.stats["max_peak_rss_mb"] = max(self.stats["max_peak_rss_mb"], float(batch["summary"].get("peak_rss_mb") or 0))
                    # Also trim cached V1 entries in store mtime so keep-alive works
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        # Ensure every cached item also has a bass envelope (legacy entries without `env` decoded once)
        for f in files:
            sha = str(f["sha"])
            if sha in out and (out[sha].get("env") is None or len(out[sha]["env"]) < 100):
                src = Path(f["path"])
                dst_wav = wav_dir / f"{sha[:20]}.wav"
                dec = await asyncio.to_thread(decode_wav16_mono, src, dst_wav)
                if dec.get("ok"):
                    env = bass_envelope(dec["pcm"])
                    out[sha]["env"] = env
                    self.store.save(sha, out[sha]["emb"], out[sha]["dt"], out[sha]["dur"], env=env)
        return out

    async def _run_one_batch(
        self, artifacts: dict[str, Any], chunk: list[dict[str, Any]], tmp_dir: Path
    ) -> dict[str, Any]:
        batch_id = uuid.uuid4().hex[:8]
        manifest_path = tmp_dir / f"manifest_{batch_id}.json"
        result_json = tmp_dir / f"result_{batch_id}.json"
        paths = {
            item["sha"]: str(tmp_dir / f"{item['sha'][:24]}_{batch_id}.npz")
            for item in chunk
        }
        spec = {
            "backend": artifacts.get("backend"),
            "tcpp_lib_dir": str(artifacts["tcpp_lib_dir"]) if artifacts.get("tcpp_lib_dir") else None,
            "tcpp_model_path": str(artifacts["tcpp_model_path"]) if artifacts.get("tcpp_model_path") else None,
            "tcpp_device_index": artifacts.get("tcpp_device_index", 0),
            "ckpt_path": str(artifacts["ckpt_path"]) if artifacts.get("ckpt_path") else None,
            "onnx_path": str(artifacts["onnx_path"]) if artifacts.get("onnx_path") else None,
            "meta_path": str(artifacts["meta_path"]) if artifacts.get("meta_path") else None,
            "threads": self.threads,
            "result_json": str(result_json),
            "files": [
                {"sha256": item["sha"], "wav_path": str(item["wav_path"]), "out_npz": paths[item["sha"]]}
                for item in chunk
            ],
        }
        manifest_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

        env = dict(os.environ)
        parent_dir = str(Path(__file__).resolve().parents[3])
        env["PYTHONPATH"] = parent_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["OMP_NUM_THREADS"] = str(self.threads)
        env["MKL_NUM_THREADS"] = str(self.threads)
        if artifacts.get("backend") == "tcpp_vulkan" and artifacts.get("tcpp_lib_dir"):
            ld = str(artifacts["tcpp_lib_dir"])
            env["LD_LIBRARY_PATH"] = ld + (os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
            env["TRANSCRIBE_ENCODE_ONLY"] = "1"

        cmd = [sys.executable, "-m", "app.services.replacement.gigaam_encode_subproc", "--manifest", str(manifest_path)]
        if shutil.which("nice"):
            cmd = ["nice", "-n", "10"] + cmd

        t0 = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=parent_dir, env=env, start_new_session=True,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        timeout_s = max(300.0, 150.0 * len(chunk))
        communicate_task = asyncio.create_task(proc.communicate())
        try:
            deadline = time.monotonic() + timeout_s
            while not communicate_task.done():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"gigaam_batch_timeout_{timeout_s:.0f}s")
                await asyncio.sleep(0.5)
            stdout_b, stderr_b = communicate_task.result()
        except asyncio.CancelledError:
            _kill_group(proc)
            try:
                await asyncio.wait_for(communicate_task, timeout=5.0)
            except Exception:  # noqa: BLE001
                pass
            raise
        except TimeoutError:
            _kill_group(proc)
            try:
                await asyncio.wait_for(communicate_task, timeout=5.0)
            except Exception:  # noqa: BLE001
                pass
            raise
        wall_s = round(time.monotonic() - t0, 2)
        if proc.returncode != 0 or not result_json.is_file():
            raise RuntimeError(
                f"gigaam_batch_failed rc={proc.returncode} wall={wall_s}s "
                f"stderr={stderr_b.decode('utf-8', errors='replace')[-500:]}"
            )
        summary = json.loads(result_json.read_text(encoding="utf-8"))
        summary["wall_s"] = wall_s
        for r in summary.get("results") or []:
            log.info(
                "gigaam encoded sha=%s frames=%s inf_s=%s rtf=%s",
                str(r.get("sha256"))[:12], r.get("frames"), r.get("inference_s"), r.get("rtf"),
            )
        return {"summary": summary, "paths": paths}


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


async def compute_pair_comparison(
    runner: GigaAMRunner,
    v1_file: dict[str, Any],
    cand_file: dict[str, Any],
    work_dir: Path,
    cancel_check: CancelCheck | None = None,
) -> dict[str, Any]:
    """Compute (or reuse cached) curve + bass gate for a pair of local audio files."""
    v1_sha = str(v1_file["sha"])
    cand_sha = str(cand_file["sha"])
    cached_verdict = runner.store.load_verdict(v1_sha, cand_sha)
    if cached_verdict is not None:
        runner.stats["cache_hits"] += 2
        return {**cached_verdict, "verdict_cache_hit": True}

    embs = await runner.get_or_encode([v1_file, cand_file], work_dir, cancel_check)
    v1_item = embs[v1_sha]
    c_item = embs[cand_sha]
    dt = float(v1_item.get("dt") or 0.04)
    curve = compute_curve(v1_item["emb"], c_item["emb"], dt=dt)
    env_v1 = v1_item.get("env")
    env_c = c_item.get("env")
    if env_v1 is not None and env_c is not None and len(env_v1) > 100 and len(env_c) > 100:
        bass = compute_bass_gate_from_env(env_v1, env_c, curve)
    else:
        bass = {"bass_med_cos": None, "n_blocks": 0, "bass_ok": True, "note": "env_missing"}
    payload = {
        "params_version": PARAMS_VERSION,
        "v1_sha": v1_sha,
        "cand_sha": cand_sha,
        "curve": curve,
        "bass": bass,
        "verdict_cache_hit": False,
    }
    runner.store.save_verdict(v1_sha, cand_sha, payload)
    return payload
