"""Small stdlib/ffmpeg helpers shared by v3 replacement connectors and verifier."""

from __future__ import annotations

import hashlib
import json
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def ffprobe_info(path: str | Path, timeout_s: float = 25.0) -> dict[str, Any]:
    """Return format/codec/tags duration/bitrate info via ffprobe JSON (never raises)."""
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_format", "-show_streams",
                "-of", "json", str(path),
            ],
            capture_output=True, text=True, timeout=timeout_s, check=False,
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"ffprobe_exc:{type(exc).__name__}"}
    if proc.returncode != 0:
        return {"ok": False, "error": f"ffprobe_rc:{proc.returncode}:{proc.stderr[-160:]}"}
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError:
        return {"ok": False, "error": "ffprobe_bad_json"}
    fmt = data.get("format") or {}
    audio_streams = [
        s for s in (data.get("streams") or []) if s.get("codec_type") == "audio"
    ]
    st = audio_streams[0] if audio_streams else {}
    tags = {str(k).lower(): v for k, v in (fmt.get("tags") or {}).items()}
    tags.update({str(k).lower(): v for k, v in (st.get("tags") or {}).items()})
    try:
        dur = float(fmt.get("duration") or st.get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0
    try:
        br = int(float(fmt.get("bit_rate") or st.get("bit_rate") or 0) / 1000) or None
    except (TypeError, ValueError):
        br = None
    return {
        "ok": bool(audio_streams) and dur > 0,
        "duration_sec": round(dur, 3) if dur > 0 else None,
        "bitrate_kbps": br,
        "codec": st.get("codec_name"),
        "sample_rate": int(st["sample_rate"]) if str(st.get("sample_rate", "")).isdigit() else None,
        "bit_depth": st.get("bits_per_raw_sample") or st.get("bits_per_sample"),
        "tags": {
            k: str(tags[k]).strip()
            for k in ("title", "artist", "album", "isrc", "album_artist", "date")
            if tags.get(k)
        },
    }


def decode_wav16_mono(src: str | Path, dst: str | Path, timeout_s: float = 90.0) -> dict[str, Any]:
    """Decode any audio into 16 kHz mono s16le WAV. Acts as a full-stream decode check."""
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src),
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst_p),
            ],
            capture_output=True, text=True, timeout=timeout_s, check=False,
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"ffmpeg_exc:{type(exc).__name__}"}
    if proc.returncode != 0 or not dst_p.is_file() or dst_p.stat().st_size < 3200:
        return {"ok": False, "error": f"decode_failed:{proc.stderr[-200:]}"}
    with wave.open(str(dst_p), "rb") as w:
        frames = w.getnframes()
        raw = w.readframes(frames)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    dur = len(pcm) / 16000.0
    if dur <= 0.5:
        return {"ok": False, "error": f"audio_too_short:{dur:.2f}"}
    # RMS of the final 5 seconds (dBFS) to catch files padded with long digital silence
    tail_n = min(len(pcm), 5 * 16000)
    tail_rms_db = (
        round(float(20.0 * np.log10(np.sqrt(np.mean(pcm[-tail_n:] ** 2)) + 1e-12)), 2)
        if tail_n > 1600 else -120.0
    )
    rms_all_db = round(float(20.0 * np.log10(np.sqrt(np.mean(pcm ** 2)) + 1e-12)), 2)
    return {
        "ok": True,
        "duration_sec": round(dur, 3),
        "pcm": pcm,
        "tail_5s_rms_db": tail_rms_db,
        "overall_rms_db": rms_all_db,
        "wav_path": str(dst_p),
    }


def tail_rms_db(path: str | Path, seconds: float = 5.0, duration_sec: float | None = None) -> float | None:
    """RMS (dBFS) of only the last `seconds` of audio (fast seek, for silence-padding check)."""
    start_s = max(0.0, float(duration_sec or 0.0) - seconds) if duration_sec else 0.0
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start_s > 0:
        cmd += ["-ss", f"{start_s:.2f}"]
    cmd += ["-i", str(path), "-t", str(seconds), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30.0, check=False)
    except Exception:  # noqa: BLE001
        return None
    if proc.returncode != 0 or len(proc.stdout) < 3200:
        return None
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return round(float(20.0 * np.log10(np.sqrt(np.mean(pcm ** 2)) + 1e-12)), 2)
