"""Spectral and container integrity verification for lossless audio files.

Detects corrupt streams, FLAC MD5 errors, low-bitrate anomalies, and lossy
transcodes disguised as FLAC/ALAC/WAV using a pure-NumPy Welch median PSD
brickwall detector (no scipy dependency so tests and CI run lightweight).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

LosslessVerdict = Literal[
    "verified_clean",
    "suspect_lossy_source",
    "invalid",
    "not_lossless",
    "noise_fake",
]
CompareMode = Literal["censored", "quality_scan"]

LOSSLESS_CODECS = frozenset(
    {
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
    }
)

# Welch median PSD parameters
PSD_SR = 44100
PSD_NFFT = 8192
PSD_HOP = 4096
PSD_MAX_FRAMES = 1200
REF_BAND_HZ = (2000.0, 8000.0)
CUTOFF_MIN_HZ = 10000.0
CUTOFF_DROP_DB = 60.0
CUTOFF_MIN_SPAN_HZ = 1000.0
HD_BAND_HZ = (16000.0, 20000.0)
TOTAL_BAND_MAX_HZ = 20000.0

# Calibrated classification thresholds (F0 calibration on server: 56 real FLAC + 36 MP3->FLAC)
SUSPECT_CUTOFF_MAX_HZ = 19200.0
SUSPECT_CLIFF_MIN_DB_PER_KHZ = 30.0
SHELF_DROP_DB = 40.0
SHELF_MIN_SPAN_HZ = 2000.0
SHELF_TAIL_FLATNESS_DB = 6.0
MIN_STEREO_44K_FLAC_KBPS = 350
HONEST_LOSSY_MIN_KBPS = 192
HONEST_LOSSY_MIN_CUTOFF_HZ = 16000.0
SAME_MASTER_CUTOFF_TOL_HZ = 500.0

# Degenerate "noise fake" detector (calibrated on 311 downloaded candidate
# files on server, 2026-12-23): 7 constant-noise fakes had sonic flatness
# 0.60-0.63 and 100ms-loudness dynamic range 0.57-0.96 dB; all normal music
# had either flatness <= 0.32 (dyn range < 4 dB) or dyn range >= 7.5 dB.
NOISE_FAKE_MIN_FLATNESS = 0.45
NOISE_FAKE_MAX_DYN_RANGE_DB = 2.0
NOISE_FAKE_FLATNESS_BAND_HZ = (100.0, 8000.0)
DYN_FRAME_SEC = 0.1

_FLAC_MD5_UNSET_MARKER = "cannot check MD5 signature since it was unset"


@dataclass(slots=True)
class LosslessAnalysis:
    """Result of container, decode, and spectral lossless verification."""

    verdict: LosslessVerdict
    codec: str | None = None
    container: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    bit_depth: int | None = None
    duration_sec: float | None = None
    bitrate_kbps: int | None = None
    bytes: int | None = None
    decode_ok: bool = False
    flac_md5_ok: bool | None = None
    flac_md5_unset: bool = False
    bitrate_anomaly: bool = False
    ref_db: float | None = None
    cutoff_hz: float | None = None
    cliff_db_per_khz: float | None = None
    hd_energy_ratio: float | None = None
    hd_median_rel_db: float | None = None
    crest_db: float | None = None
    clip_pct: float | None = None
    flatness: float | None = None
    dyn_range_db: float | None = None
    noise_fake: bool = False
    reason: str = ""
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "codec": self.codec,
            "container": self.container,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bit_depth": self.bit_depth,
            "duration_sec": self.duration_sec,
            "bitrate_kbps": self.bitrate_kbps,
            "bytes": self.bytes,
            "decode_ok": self.decode_ok,
            "flac_md5_ok": self.flac_md5_ok,
            "flac_md5_unset": self.flac_md5_unset,
            "bitrate_anomaly": self.bitrate_anomaly,
            "ref_db": self.ref_db,
            "cutoff_hz": self.cutoff_hz,
            "cliff_db_per_khz": self.cliff_db_per_khz,
            "hd_energy_ratio": self.hd_energy_ratio,
            "hd_median_rel_db": self.hd_median_rel_db,
            "crest_db": self.crest_db,
            "clip_pct": self.clip_pct,
            "flatness": self.flatness,
            "dyn_range_db": self.dyn_range_db,
            "noise_fake": self.noise_fake,
            "reason": self.reason,
            "errors": list(self.errors),
        }


def _to_int(value: Any) -> int | None:
    try:
        return int(value) if value not in (None, "", "N/A") else None
    except (TypeError, ValueError):
        return None


def _to_float(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "", "N/A") else None
    except (TypeError, ValueError):
        return None


def _round_opt(value: float | None, ndigits: int) -> float | None:
    return round(float(value), ndigits) if value is not None else None


def compute_welch_median_psd(
    samples: np.ndarray,
    sr: int = PSD_SR,
    n_fft: int = PSD_NFFT,
    hop: int = PSD_HOP,
    max_frames: int = PSD_MAX_FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Welch-style median PSD (in dB) across Hann-windowed frames."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1:
        x = x.reshape(-1)
    if x.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))

    win = np.hanning(n_fft).astype(np.float32)
    win_energy = float(np.sum(win.astype(np.float64) ** 2))
    scale = 1.0 / (win_energy * float(sr) + 1e-20)

    n_total = 1 + (x.size - n_fft) // hop
    if n_total > max_frames:
        indices = np.linspace(0, n_total - 1, max_frames, dtype=np.int64)
    else:
        indices = np.arange(n_total, dtype=np.int64)

    n_bins = n_fft // 2 + 1
    power = np.empty((indices.size, n_bins), dtype=np.float32)
    for row, frame_idx in enumerate(indices):
        start = int(frame_idx) * hop
        frame = x[start : start + n_fft] * win
        spec = np.fft.rfft(frame)
        p = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2) * scale
        if n_bins > 2:
            p[1:-1] *= 2.0
        power[row] = p

    med_psd = np.median(power, axis=0).astype(np.float64)
    psd_db = 10.0 * np.log10(med_psd + 1e-20)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    return freqs, psd_db


def _find_cutoff_and_cliff(
    freqs: np.ndarray,
    psd_db: np.ndarray,
    ref_db: float,
    drop_db: float,
    min_span_hz: float,
    *,
    require_flat_tail: bool = False,
) -> tuple[float | None, float | None]:
    bin_hz = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
    threshold_db = ref_db - drop_db
    min_run = max(1, int(round(min_span_hz / max(bin_hz, 1e-9))))
    hi_indices = np.flatnonzero(freqs >= CUTOFF_MIN_HZ)
    cutoff_idx: int | None = None
    if hi_indices.size >= min_run:
        below = psd_db[hi_indices] <= threshold_db
        run = 0
        for pos, flag in enumerate(below):
            if flag:
                run += 1
                if run >= min_run:
                    cutoff_idx = int(hi_indices[pos - min_run + 1])
                    break
            else:
                run = 0

    if cutoff_idx is None:
        return None, None

    cutoff_hz = float(freqs[cutoff_idx])
    if require_flat_tail:
        # Flat quantization noise shelf stays roughly level through 21 kHz.
        tail_mask = (freqs >= cutoff_hz + 500.0) & (freqs <= 21000.0)
        if np.count_nonzero(tail_mask) < 4:
            return None, None
        tail = psd_db[tail_mask]
        spread = float(np.percentile(tail, 90) - np.percentile(tail, 10))
        if spread > SHELF_TAIL_FLATNESS_DB:
            return None, None

    # Measure steepest drop (dB / kHz) inside [cutoff - 1 kHz, cutoff + 1 kHz].
    win_lo = max(0, cutoff_idx - int(round(1000.0 / bin_hz)))
    win_hi = min(freqs.size - 1, cutoff_idx + int(round(1000.0 / bin_hz)))
    step_bins = max(1, int(round(250.0 / bin_hz)))
    max_slope = 0.0
    for i in range(win_lo, max(win_lo, win_hi - step_bins) + 1):
        j = min(win_hi, i + step_bins)
        df_khz = (float(freqs[j]) - float(freqs[i])) / 1000.0
        if df_khz > 0:
            slope = (float(psd_db[i]) - float(psd_db[j])) / df_khz
            if slope > max_slope:
                max_slope = slope

    # Fallback: contrast between median PSD in [cutoff-1kHz..cutoff] and [cutoff..cutoff+1kHz]
    left_mask = (freqs >= cutoff_hz - 1000.0) & (freqs < cutoff_hz)
    right_mask = (freqs >= cutoff_hz) & (freqs <= cutoff_hz + 1000.0)
    contrast = 0.0
    if np.any(left_mask) and np.any(right_mask):
        contrast = float(np.median(psd_db[left_mask]) - np.median(psd_db[right_mask]))
    cliff_db_per_khz = max(max_slope, contrast, 0.0)
    return cutoff_hz, cliff_db_per_khz


def _signal_health_features(samples: np.ndarray, sr: int = PSD_SR) -> dict[str, Any]:
    """Time-domain health: crest factor, clipping share, 100ms loudness range."""
    x = np.asarray(samples, dtype=np.float64)
    if x.size == 0:
        return {"crest_db": None, "clip_pct": None, "dyn_range_db": None}
    rms = float(np.sqrt(np.mean(x * x) + 1e-30))
    peak = float(np.max(np.abs(x)) + 1e-30)
    crest_db = float(20.0 * np.log10(peak / rms))
    clip_pct = float(np.mean(np.abs(x) >= 0.999) * 100.0)
    frame = max(1, int(round(sr * DYN_FRAME_SEC)))
    n_frames = x.size // frame
    dyn_range_db: float | None = None
    if n_frames >= 8:
        blocks = x[: n_frames * frame].reshape(n_frames, frame)
        rms_db = 10.0 * np.log10(np.mean(blocks * blocks, axis=1) + 1e-20)
        dyn_range_db = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10))
    return {
        "crest_db": _round_opt(crest_db, 2),
        "clip_pct": _round_opt(clip_pct, 4),
        "dyn_range_db": _round_opt(dyn_range_db, 2),
    }


def measure_spectral_features(
    samples: np.ndarray,
    sr: int = PSD_SR,
) -> dict[str, Any]:
    """Extract reference level, brickwall cutoff, HD energy and health features."""
    health = _signal_health_features(samples, sr=sr)
    freqs, psd_db = compute_welch_median_psd(samples, sr=sr)
    if freqs.size == 0 or psd_db.size == 0:
        return {
            "ref_db": None,
            "cutoff_hz": None,
            "cliff_db_per_khz": None,
            "hd_energy_ratio": None,
            "hd_median_rel_db": None,
            "flatness": None,
            "noise_fake": False,
            **health,
        }

    lin_psd = np.power(10.0, psd_db / 10.0)
    band_mask = (freqs >= NOISE_FAKE_FLATNESS_BAND_HZ[0]) & (
        freqs <= NOISE_FAKE_FLATNESS_BAND_HZ[1]
    )
    flatness: float | None = None
    if np.count_nonzero(band_mask) >= 4:
        pb = np.maximum(lin_psd[band_mask], 1e-30)
        denom = float(np.mean(pb))
        if denom > 0.0:
            flatness = float(np.exp(np.mean(np.log(pb))) / denom)
    noise_fake = bool(
        flatness is not None
        and flatness >= NOISE_FAKE_MIN_FLATNESS
        and health.get("dyn_range_db") is not None
        and float(health["dyn_range_db"]) <= NOISE_FAKE_MAX_DYN_RANGE_DB
    )

    ref_mask = (freqs >= REF_BAND_HZ[0]) & (freqs <= REF_BAND_HZ[1])
    if not np.any(ref_mask):
        return {
            "ref_db": None,
            "cutoff_hz": None,
            "cliff_db_per_khz": None,
            "hd_energy_ratio": None,
            "hd_median_rel_db": None,
            "flatness": _round_opt(flatness, 4),
            "noise_fake": noise_fake,
            **health,
        }

    ref_db = float(np.median(psd_db[ref_mask]))
    cutoff_hz, cliff_db_per_khz = _find_cutoff_and_cliff(
        freqs, psd_db, ref_db, CUTOFF_DROP_DB, CUTOFF_MIN_SPAN_HZ
    )
    if cutoff_hz is None:
        # Secondary adaptive check for loud/dithered lossy transcodes whose
        # quantization floor sits at -40..-59 dB instead of <= -60 dB.
        shelf_cut, shelf_cliff = _find_cutoff_and_cliff(
            freqs,
            psd_db,
            ref_db,
            SHELF_DROP_DB,
            SHELF_MIN_SPAN_HZ,
            require_flat_tail=True,
        )
        if (
            shelf_cut is not None
            and shelf_cliff is not None
            and shelf_cut < SUSPECT_CUTOFF_MAX_HZ
            and shelf_cliff >= SUSPECT_CLIFF_MIN_DB_PER_KHZ
        ):
            cutoff_hz, cliff_db_per_khz = shelf_cut, shelf_cliff

    # Energy ratio 16-20 kHz vs 0-20 kHz on median linear PSD
    total_mask = (freqs >= 0.0) & (freqs <= TOTAL_BAND_MAX_HZ)
    hd_mask = (freqs >= HD_BAND_HZ[0]) & (freqs <= HD_BAND_HZ[1])
    total_energy = float(np.sum(lin_psd[total_mask]))
    hd_energy_ratio: float | None = None
    hd_median_rel_db: float | None = None
    if total_energy > 0.0 and np.any(hd_mask):
        hd_energy_ratio = float(np.sum(lin_psd[hd_mask]) / total_energy)
        hd_median_rel_db = float(np.median(psd_db[hd_mask]) - ref_db)

    return {
        "ref_db": _round_opt(ref_db, 2),
        "cutoff_hz": _round_opt(cutoff_hz, 1),
        "cliff_db_per_khz": _round_opt(cliff_db_per_khz, 2),
        "hd_energy_ratio": float(f"{hd_energy_ratio:.8g}") if hd_energy_ratio is not None else None,
        "hd_median_rel_db": _round_opt(hd_median_rel_db, 2),
        "flatness": _round_opt(flatness, 4),
        "noise_fake": noise_fake,
        **health,
    }


def _ffprobe(path: Path) -> tuple[dict[str, Any], list[str]]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {}, ["ffprobe not found in PATH"]
    try:
        proc = subprocess.run(  # noqa: S603 — fixed argv, local file
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration,bit_rate,format_name:"
                "stream=codec_name,codec_type,sample_rate,channels,bit_rate,"
                "bits_per_raw_sample,bits_per_sample,sample_fmt",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {}, [f"ffprobe error: {exc}"]
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()[-3:]
        return {}, err or [f"ffprobe exited with {proc.returncode}"]
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError as exc:
        return {}, [f"ffprobe invalid json: {exc}"]
    return data, []


def _verify_decode_ffmpeg(path: Path) -> tuple[bool, list[str]]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False, ["ffmpeg not found in PATH"]
    try:
        proc = subprocess.run(  # noqa: S603 — fixed argv, local file
            [ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, [f"ffmpeg decode error: {exc}"]
    err_lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
    if proc.returncode != 0 or err_lines:
        return False, (err_lines[-3:] or [f"ffmpeg exited with {proc.returncode}"])
    return True, []


def _check_flac_md5_unset_mutagen(path: Path) -> bool:
    try:
        from mutagen.flac import FLAC

        meta = FLAC(path)
        return int(getattr(meta.info, "md5_signature", 0) or 0) == 0
    except Exception:
        return False


def _verify_flac(path: Path) -> tuple[bool, bool | None, bool, list[str]]:
    """Verify FLAC integrity using `flac -t`, falling back to ffmpeg + mutagen."""
    flac_bin = shutil.which("flac")
    if flac_bin:
        try:
            proc = subprocess.run(  # noqa: S603 — fixed argv, local file
                [flac_bin, "-t", "--no-utf8-convert", str(path)],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, False, False, [f"flac -t error: {exc}"]

        stderr_text = proc.stderr or ""
        md5_unset = _FLAC_MD5_UNSET_MARKER.lower() in stderr_text.lower()
        if proc.returncode == 0:
            if md5_unset:
                return True, False, True, []
            return True, True, False, []
        lines = [ln.strip() for ln in stderr_text.splitlines() if ln.strip()]
        return False, False, md5_unset, lines[-3:] or [f"flac -t exited with {proc.returncode}"]

    decode_ok, errors = _verify_decode_ffmpeg(path)
    md5_unset = _check_flac_md5_unset_mutagen(path) if decode_ok else False
    return decode_ok, (None if decode_ok else False), md5_unset, errors


def _decode_mono_pcm(path: Path, sr: int = PSD_SR) -> tuple[np.ndarray | None, list[str]]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None, ["ffmpeg not found in PATH"]
    try:
        proc = subprocess.run(  # noqa: S603 — fixed argv, local file
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                str(sr),
                "-f",
                "f32le",
                "-",
            ],
            capture_output=True,
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, [f"ffmpeg pcm decode error: {exc}"]
    if proc.returncode != 0 or not proc.stdout:
        stderr = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        return None, [stderr[-300:] or f"ffmpeg pcm decode exited with {proc.returncode}"]
    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        return None, ["empty decoded PCM stream"]
    return samples, []


def classify_lossless_features(
    *,
    cutoff_hz: float | None,
    cliff_db_per_khz: float | None,
    hd_energy_ratio: float | None,
    bitrate_anomaly: bool = False,
    sample_rate: int | None = None,
) -> tuple[Literal["verified_clean", "suspect_lossy_source"], str]:
    """Classify a decoded lossless track as clean or suspect lossy transcode."""
    # If native sample rate is below ~40 kHz, Nyquist is naturally under 20 kHz.
    if sample_rate is not None and sample_rate < 40000:
        return "verified_clean", f"low_native_sample_rate:{sample_rate}"

    if cutoff_hz is not None and cutoff_hz < SUSPECT_CUTOFF_MAX_HZ:
        cliff = cliff_db_per_khz if cliff_db_per_khz is not None else 0.0
        # Cliff steepness is the primary safeguard against false positives on
        # dark underground rap, lo-fi, vinyl, and vintage jazz with gentle roll-off.
        if cliff >= SUSPECT_CLIFF_MIN_DB_PER_KHZ:
            return (
                "suspect_lossy_source",
                f"brickwall_cutoff:{cutoff_hz:.0f}Hz_cliff:{cliff:.1f}dB/kHz",
            )

    if (
        bitrate_anomaly
        and cutoff_hz is not None
        and cutoff_hz < SUSPECT_CUTOFF_MAX_HZ
        and (cliff_db_per_khz or 0.0) >= 15.0
    ):
        return "suspect_lossy_source", f"bitrate_anomaly_with_cutoff:{cutoff_hz:.0f}Hz"

    return "verified_clean", "clean"


def analyze_file(path: str | Path) -> LosslessAnalysis:
    """Inspect container integrity, decode health, and spectral cutoff of an audio file."""
    file_path = Path(path)
    if not file_path.is_file():
        return LosslessAnalysis(
            verdict="invalid",
            reason="file_not_found",
            errors=[f"missing file: {file_path}"],
        )

    size_bytes = file_path.stat().st_size
    if size_bytes <= 0:
        return LosslessAnalysis(
            verdict="invalid",
            bytes=size_bytes,
            reason="empty_file",
            errors=["file is empty"],
        )

    probe, probe_errors = _ffprobe(file_path)
    fmt = probe.get("format") or {}
    streams = [s for s in (probe.get("streams") or []) if s.get("codec_type") == "audio"]
    if not streams:
        return LosslessAnalysis(
            verdict="invalid",
            bytes=size_bytes,
            reason="no_audio_stream",
            errors=probe_errors or ["no audio stream found"],
        )

    st = streams[0]
    codec = str(st.get("codec_name") or "").lower() or None
    container = str(fmt.get("format_name") or "") or None
    sample_rate = _to_int(st.get("sample_rate"))
    channels = _to_int(st.get("channels"))
    bit_depth = _to_int(st.get("bits_per_raw_sample")) or _to_int(st.get("bits_per_sample"))
    duration_sec = _to_float(fmt.get("duration"))
    fmt_bitrate = _to_int(fmt.get("bit_rate"))
    stream_bitrate = _to_int(st.get("bit_rate"))
    raw_bitrate = fmt_bitrate or stream_bitrate
    bitrate_kbps = int(round(raw_bitrate / 1000.0)) if raw_bitrate else None
    if bitrate_kbps is None and duration_sec and duration_sec > 0:
        bitrate_kbps = int(round((size_bytes * 8.0) / duration_sec / 1000.0))

    is_lossless = codec in LOSSLESS_CODECS
    is_raw_flac = codec == "flac" and "flac" in (container or "").lower()
    flac_md5_ok: bool | None = None
    flac_md5_unset = False
    if is_raw_flac:
        decode_ok, flac_md5_ok, flac_md5_unset, decode_errors = _verify_flac(file_path)
    else:
        # MP4/M4A-wrapped FLAC (and other lossless containers) cannot be passed
        # directly to `flac -t`, so verify full decode via ffmpeg instead.
        decode_ok, decode_errors = _verify_decode_ffmpeg(file_path)

    bitrate_anomaly = bool(
        is_lossless
        and sample_rate is not None
        and sample_rate >= 44100
        and channels is not None
        and channels >= 2
        and bitrate_kbps is not None
        and bitrate_kbps < MIN_STEREO_44K_FLAC_KBPS
    )

    if not decode_ok:
        return LosslessAnalysis(
            verdict="invalid",
            codec=codec,
            container=container,
            sample_rate=sample_rate,
            channels=channels,
            bit_depth=bit_depth,
            duration_sec=_round_opt(duration_sec, 3),
            bitrate_kbps=bitrate_kbps,
            bytes=size_bytes,
            decode_ok=False,
            flac_md5_ok=flac_md5_ok,
            flac_md5_unset=flac_md5_unset,
            bitrate_anomaly=bitrate_anomaly,
            reason="decode_or_md5_failed",
            errors=decode_errors,
        )

    samples, pcm_errors = _decode_mono_pcm(file_path, sr=PSD_SR)
    if samples is None:
        return LosslessAnalysis(
            verdict="invalid",
            codec=codec,
            container=container,
            sample_rate=sample_rate,
            channels=channels,
            bit_depth=bit_depth,
            duration_sec=_round_opt(duration_sec, 3),
            bitrate_kbps=bitrate_kbps,
            bytes=size_bytes,
            decode_ok=False,
            flac_md5_ok=flac_md5_ok,
            flac_md5_unset=flac_md5_unset,
            bitrate_anomaly=bitrate_anomaly,
            reason="pcm_decode_failed",
            errors=pcm_errors,
        )

    feats = measure_spectral_features(samples, sr=PSD_SR)
    health_kwargs = {
        "ref_db": feats["ref_db"],
        "cutoff_hz": feats["cutoff_hz"],
        "cliff_db_per_khz": feats["cliff_db_per_khz"],
        "hd_energy_ratio": feats["hd_energy_ratio"],
        "hd_median_rel_db": feats["hd_median_rel_db"],
        "crest_db": feats.get("crest_db"),
        "clip_pct": feats.get("clip_pct"),
        "flatness": feats.get("flatness"),
        "dyn_range_db": feats.get("dyn_range_db"),
        "noise_fake": bool(feats.get("noise_fake")),
    }

    if feats.get("noise_fake"):
        return LosslessAnalysis(
            verdict="noise_fake",
            codec=codec,
            container=container,
            sample_rate=sample_rate,
            channels=channels,
            bit_depth=bit_depth,
            duration_sec=_round_opt(duration_sec, 3),
            bitrate_kbps=bitrate_kbps,
            bytes=size_bytes,
            decode_ok=True,
            flac_md5_ok=flac_md5_ok,
            flac_md5_unset=flac_md5_unset,
            bitrate_anomaly=bitrate_anomaly,
            reason=f"noise_fake:flatness={feats.get('flatness')},dyn_range={feats.get('dyn_range_db')}dB",
            **health_kwargs,
        )

    if not is_lossless:
        return LosslessAnalysis(
            verdict="not_lossless",
            codec=codec,
            container=container,
            sample_rate=sample_rate,
            channels=channels,
            bit_depth=bit_depth,
            duration_sec=_round_opt(duration_sec, 3),
            bitrate_kbps=bitrate_kbps,
            bytes=size_bytes,
            decode_ok=True,
            flac_md5_ok=None,
            flac_md5_unset=False,
            bitrate_anomaly=False,
            reason=f"lossy_codec:{codec or 'unknown'}",
            **health_kwargs,
        )

    verdict, reason = classify_lossless_features(
        cutoff_hz=feats["cutoff_hz"],
        cliff_db_per_khz=feats["cliff_db_per_khz"],
        hd_energy_ratio=feats["hd_energy_ratio"],
        bitrate_anomaly=bitrate_anomaly,
        sample_rate=sample_rate,
    )
    return LosslessAnalysis(
        verdict=verdict,
        codec=codec,
        container=container,
        sample_rate=sample_rate,
        channels=channels,
        bit_depth=bit_depth,
        duration_sec=_round_opt(duration_sec, 3),
        bitrate_kbps=bitrate_kbps,
        bytes=size_bytes,
        decode_ok=True,
        flac_md5_ok=flac_md5_ok,
        flac_md5_unset=flac_md5_unset,
        bitrate_anomaly=bitrate_anomaly,
        reason=reason,
        **health_kwargs,
    )


def is_honest_lossy(analysis: LosslessAnalysis) -> tuple[bool, str]:
    """Return whether a lossy candidate is acceptable for censored auto-replacement."""
    if analysis.verdict == "noise_fake" or analysis.noise_fake:
        return False, analysis.reason or "noise_fake"
    if not analysis.decode_ok:
        return False, "decode_failed"
    kbps = analysis.bitrate_kbps or 0
    if kbps < HONEST_LOSSY_MIN_KBPS:
        return False, f"bitrate_below_{HONEST_LOSSY_MIN_KBPS}:{kbps}"
    if analysis.cutoff_hz is not None and analysis.cutoff_hz < HONEST_LOSSY_MIN_CUTOFF_HZ:
        return False, f"cutoff_below_{int(HONEST_LOSSY_MIN_CUTOFF_HZ)}:{analysis.cutoff_hz:.0f}"
    return True, "honest_lossy"


def _same_cutoff(a: LosslessAnalysis, b: LosslessAnalysis) -> bool:
    if a.cutoff_hz is None or b.cutoff_hz is None:
        return False
    return abs(a.cutoff_hz - b.cutoff_hz) <= SAME_MASTER_CUTOFF_TOL_HZ


def compare_with_v1(
    cand: LosslessAnalysis,
    v1: LosslessAnalysis | None,
    *,
    mode: CompareMode = "quality_scan",
) -> tuple[str, str]:
    """Compare candidate lossless verdict against the existing library file (V1)."""
    if cand.verdict == "invalid":
        return "invalid", cand.reason
    if cand.verdict == "noise_fake" or cand.noise_fake:
        return "noise_fake", cand.reason or "noise_fake_audio"

    v1_is_lossless = v1 is not None and v1.codec in LOSSLESS_CODECS

    if mode == "quality_scan":
        if cand.verdict == "not_lossless":
            return "not_lossless", cand.reason
        if cand.verdict == "suspect_lossy_source":
            if v1_is_lossless and v1 is not None and v1.verdict == "verified_clean":
                return "suspect_lossy_source", "candidate_has_brickwall_absent_in_v1"
            if v1_is_lossless and v1 is not None and _same_cutoff(cand, v1):
                return "suspect_lossy_source", "same_brickwall_master_not_an_upgrade"
            return "suspect_lossy_source", cand.reason
        return "verified_clean", cand.reason

    # mode == "censored"
    if cand.verdict == "not_lossless":
        ok, why = is_honest_lossy(cand)
        return ("honest_lossy" if ok else "rejected_lossy"), why

    if cand.verdict == "suspect_lossy_source":
        if v1_is_lossless and v1 is not None and _same_cutoff(cand, v1):
            return "verified_clean", "same_master_cutoff_as_v1"
        return "suspect_lossy_source", cand.reason

    return "verified_clean", cand.reason
