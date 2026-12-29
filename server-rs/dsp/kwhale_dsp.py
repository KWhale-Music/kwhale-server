"""Minimal Python DSP sidecar (`kwhale-dsp`) for KWhale v3 Rust server (ADR 003).

Strictly claims only `kind = 'dsp'` (`model_version = 'essentia-2.1b6-v2'`) rows from
Postgres `index_jobs`, extracts Essentia acoustic features + embedded lyrics inside
an isolated worker process, upserts `track_features`, and queues `tags` / `audio` jobs
for the Rust `kwhale-server indexer` worker.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import asyncpg

try:
    import essentia.standard as es
except ImportError:  # pragma: no cover — verified in runtime image
    es = None  # type: ignore[assignment]

try:
    import mutagen
except ImportError:  # pragma: no cover
    mutagen = None  # type: ignore[assignment]

import numpy as np

DSP_MODEL_VERSION = "essentia-2.1b6-v2"
TAGS_MODEL_VERSION = "tags-v1"
AUDIO_MODEL_VERSION = "dsp-zscore-v2"
SAMPLE_RATE = 44100
FRAME_SIZE = 2048
HOP_SIZE = 1024
FFMPEG_TIMEOUT_SEC = 180
HEARTBEAT_PATH = Path("/tmp/kwhale-dsp.alive")
KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_LRC_TS_RE = re.compile(r"\[\d{1,2}:\d{2}(?:[.:]\d{1,3})?\]")
_FFMPEG_FIRST_EXTS = frozenset({".opus"})

log = logging.getLogger("kwhale-dsp")


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _extract_embedded_lyrics(path: str) -> str | None:
    if mutagen is None:
        return None
    try:
        mf = mutagen.File(path)
    except Exception:
        return None
    if mf is None or not getattr(mf, "tags", None):
        return None
    tags = mf.tags
    chunks: list[str] = []
    try:
        for key in tags.keys():
            kl = str(key).lower()
            if kl.startswith("uslt") or kl in ("lyrics", "©lyr", "\xa9lyr", "unsyncedlyrics"):
                val = tags[key]
                if hasattr(val, "text"):
                    txt = val.text
                    chunks.append("\n".join(txt) if isinstance(txt, list) else str(txt))
                elif isinstance(val, list):
                    chunks.append("\n".join(str(v) for v in val))
                else:
                    chunks.append(str(val))
    except Exception:
        return None
    for chunk in chunks:
        cleaned = _LRC_TS_RE.sub("", chunk or "")
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        if cleaned:
            return cleaned[:4000]
    return None


def _require_essentia():
    if es is None:
        raise RuntimeError("essentia is not installed in this environment")
    return es


def _load_audio_via_ffmpeg(path: str, cause: Exception | None = None):
    es_mod = _require_essentia()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"AudioLoader failed ({cause}); ffmpeg is not installed") from cause
    fd, wav_path = tempfile.mkstemp(prefix="kwhale-dsp-", suffix=".wav")
    os.close(fd)
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-i",
                path,
                "-vn",
                "-ac",
                "2",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "wav",
                wav_path,
            ],
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SEC,
            check=False,
        )
        if proc.returncode != 0 or os.path.getsize(wav_path) == 0:
            tail = (proc.stderr or "").strip().splitlines()
            reason = tail[-1][:200] if tail else "unknown ffmpeg error"
            raise RuntimeError(f"ffmpeg decode failed: {reason}") from cause
        return es_mod.AudioLoader(filename=wav_path)()
    finally:
        try:
            os.unlink(wav_path)
        except OSError:
            pass


def _load_audio(path: str):
    es_mod = _require_essentia()
    if Path(path).suffix.lower() in _FFMPEG_FIRST_EXTS and shutil.which("ffmpeg"):
        return _load_audio_via_ffmpeg(path)
    try:
        return es_mod.AudioLoader(filename=path)()
    except Exception as exc:
        return _load_audio_via_ffmpeg(path, cause=exc)


def extract_dsp(path: str) -> dict[str, Any]:
    """Extract Essentia DSP features + embedded lyrics (parity with server/app/indexer.py)."""
    es_mod = _require_essentia()
    loaded = _load_audio(path)
    stereo = np.asarray(loaded[0], dtype=np.float32)
    sample_rate = float(loaded[1])
    mono = stereo.mean(axis=1) if stereo.ndim > 1 else stereo
    if int(round(sample_rate)) != SAMPLE_RATE and len(mono) > 0:
        mono = es_mod.Resample(inputSampleRate=sample_rate, outputSampleRate=float(SAMPLE_RATE))(
            mono
        )
        work_sr = float(SAMPLE_RATE)
    else:
        work_sr = sample_rate

    bpm, _beats, beat_confidence, _est, _intv = es_mod.RhythmExtractor2013(
        method="multifeature"
    )(mono)
    key, scale, key_strength = es_mod.KeyExtractor()(mono)
    dance_res = es_mod.Danceability()(mono)
    danceability = _clamp01(float(dance_res[0] if isinstance(dance_res, tuple) else dance_res) / 3.0)

    try:
        integrated: float | None = float(es_mod.LoudnessEBUR128(sampleRate=sample_rate)(stereo)[2])
    except Exception:
        integrated = None
    try:
        dc_res = es_mod.DynamicComplexity()(mono)
        dynamic_complexity: float | None = float(dc_res[0] if isinstance(dc_res, tuple) else dc_res)
    except Exception:
        dynamic_complexity = None
    try:
        _onsets, onset_val = es_mod.OnsetRate()(mono)
        onset_rate: float | None = float(onset_val)
    except Exception:
        onset_rate = None

    windowing = es_mod.Windowing(type="hann")
    spectrum = es_mod.Spectrum()
    mfcc = es_mod.MFCC(numberCoefficients=13)
    centroid_alg = es_mod.Centroid(range=work_sr / 2.0)
    rolloff_alg = es_mod.RollOff(sampleRate=work_sr)
    flux_alg = es_mod.Flux()
    flatness_alg = es_mod.Flatness()
    zcr_alg = es_mod.ZeroCrossingRate()
    contrast_alg = es_mod.SpectralContrast(frameSize=FRAME_SIZE, sampleRate=work_sr)
    peaks_alg = es_mod.SpectralPeaks(sampleRate=work_sr)
    dissonance_alg = es_mod.Dissonance()
    salience_alg = es_mod.PitchSalience(sampleRate=work_sr)

    freqs = np.linspace(0.0, work_sr / 2.0, FRAME_SIZE // 2 + 1)
    bass_mask = (freqs >= 20.0) & (freqs <= 160.0)
    mid_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    high_mask = freqs >= 4000.0

    mfcc_rows: list[list[float]] = []
    centroids: list[float] = []
    rolloffs: list[float] = []
    fluxes: list[float] = []
    flatnesses: list[float] = []
    zcrs: list[float] = []
    contrasts: list[float] = []
    dissonances: list[float] = []
    saliences: list[float] = []
    bass_ratios: list[float] = []
    mid_ratios: list[float] = []
    high_ratios: list[float] = []

    for frame in es_mod.FrameGenerator(mono, frameSize=FRAME_SIZE, hopSize=HOP_SIZE):
        spec = spectrum(windowing(frame))
        _bands, coeffs = mfcc(spec)
        mfcc_rows.append([float(v) for v in coeffs])
        centroids.append(float(centroid_alg(spec)))
        rolloffs.append(float(rolloff_alg(spec)))
        fluxes.append(float(flux_alg(spec)))
        flatnesses.append(float(flatness_alg(spec)))
        zcrs.append(float(zcr_alg(frame)))
        try:
            c_vals, _valleys = contrast_alg(spec)
            contrasts.append(float(np.mean(c_vals)))
        except Exception:
            pass
        try:
            sal = float(salience_alg(spec))
            if np.isfinite(sal):
                saliences.append(sal)
        except Exception:
            pass
        try:
            p_freqs, p_mags = peaks_alg(spec)
            if len(p_freqs) > 1 and p_freqs[0] > 0.0:
                dis = float(dissonance_alg(p_freqs, p_mags))
                if np.isfinite(dis):
                    dissonances.append(dis)
        except Exception:
            pass
        power = np.asarray(spec, dtype=np.float32) ** 2
        total_e = float(np.sum(power))
        if total_e > 1e-12:
            bass_ratios.append(float(np.sum(power[bass_mask])) / total_e)
            mid_ratios.append(float(np.sum(power[mid_mask])) / total_e)
            high_ratios.append(float(np.sum(power[high_mask])) / total_e)

    mfcc_arr = np.asarray(mfcc_rows, dtype=np.float32) if mfcc_rows else np.empty((0, 13))
    mfcc_mean = mfcc_arr.mean(axis=0).round(4).tolist() if len(mfcc_rows) else None
    mfcc_std = mfcc_arr.std(axis=0).round(4).tolist() if len(mfcc_rows) else None

    bpm_val = float(bpm)
    mode_val = 1 if scale == "major" else 0
    key_str = float(key_strength)
    dance_val = round(danceability, 4)

    mean_centroid = float(np.mean(centroids)) if centroids else None
    mean_rolloff = float(np.mean(rolloffs)) if rolloffs else None
    mean_flux = float(np.mean(fluxes)) if fluxes else None
    mean_flatness = float(np.mean(flatnesses)) if flatnesses else None
    mean_zcr = float(np.mean(zcrs)) if zcrs else None
    mean_contrast = float(np.mean(contrasts)) if contrasts else None
    mean_dissonance = float(np.mean(dissonances)) if dissonances else None
    mean_salience = float(np.mean(saliences)) if saliences else None
    mean_bass = float(np.mean(bass_ratios)) if bass_ratios else None
    mean_mid = float(np.mean(mid_ratios)) if mid_ratios else None
    mean_high = float(np.mean(high_ratios)) if high_ratios else None

    loud_norm = _clamp01((integrated + 32.0) / 26.0) if integrated is not None else 0.5
    onset_norm = _clamp01(onset_rate / 7.5) if onset_rate is not None else 0.45
    flux_norm = _clamp01(float(np.log1p(max(0.0, mean_flux))) / 2.2) if mean_flux is not None else 0.45
    bpm_norm = _clamp01((bpm_val - 60.0) / 110.0) if bpm_val > 0 else 0.45
    zcr_norm = _clamp01(mean_zcr / 0.14) if mean_zcr is not None else 0.4
    dsp_energy = round(
        _clamp01(
            0.30 * onset_norm
            + 0.22 * flux_norm
            + 0.16 * bpm_norm
            + 0.12 * zcr_norm
            + 0.10 * dance_val
            + 0.10 * loud_norm
        ),
        4,
    )
    mode_delta = (0.14 if mode_val == 1 else -0.14) * _clamp01((key_str - 0.35) / 0.45)
    bright_norm = _clamp01((mean_centroid - 800.0) / 2800.0) if mean_centroid is not None else 0.5
    diss_norm = _clamp01((mean_dissonance or 0.4) / 0.7)
    dsp_valence = round(
        _clamp01(
            0.48
            + mode_delta
            + 0.22 * (dance_val - 0.5)
            + 0.18 * (bright_norm - 0.5)
            - 0.22 * (diss_norm - 0.5)
            + 0.12 * (dsp_energy - 0.5)
        ),
        4,
    )
    dyn_norm = _clamp01((dynamic_complexity or 4.0) / 9.0)
    contrast_norm = _clamp01(((mean_contrast or 0.5) - 0.2) / 0.6)
    flat_pen = _clamp01((mean_flatness or 0.08) / 0.25)
    bass_pen = _clamp01(((mean_bass or 0.3) - 0.25) / 0.45)
    acoustic_proxy = round(
        _clamp01(0.35 * dyn_norm + 0.35 * contrast_norm + 0.15 * (1.0 - flat_pen) + 0.15 * (1.0 - bass_pen)),
        4,
    )

    dsp_extra = {
        k: v
        for k, v in {
            "key_strength": round(key_str, 4),
            "spectral_flatness": round(mean_flatness, 5) if mean_flatness is not None else None,
            "spectral_contrast": round(mean_contrast, 4) if mean_contrast is not None else None,
            "zero_crossing_rate": round(mean_zcr, 5) if mean_zcr is not None else None,
            "dissonance": round(mean_dissonance, 4) if mean_dissonance is not None else None,
            "pitch_salience": round(mean_salience, 4) if mean_salience is not None else None,
            "bass_ratio": round(mean_bass, 4) if mean_bass is not None else None,
            "mid_ratio": round(mean_mid, 4) if mean_mid is not None else None,
            "high_ratio": round(mean_high, 4) if mean_high is not None else None,
            "acoustic_proxy": acoustic_proxy,
            "dsp_energy": dsp_energy,
            "dsp_valence": dsp_valence,
        }.items()
        if v is not None
    }

    return {
        "bpm": round(bpm_val, 2) if 0.0 < bpm_val <= 300.0 else None,
        "beat_confidence": round(float(beat_confidence), 4),
        "key": KEY_NAMES.index(key) if key in KEY_NAMES else None,
        "mode": mode_val,
        "loudness_lufs": round(integrated, 2) if integrated is not None else None,
        "dynamic_complexity": round(dynamic_complexity, 4) if dynamic_complexity is not None else None,
        "danceability": dance_val,
        "onset_rate": round(onset_rate, 4) if onset_rate is not None else None,
        "spectral_centroid": round(mean_centroid, 2) if mean_centroid is not None else None,
        "spectral_rolloff": round(mean_rolloff, 2) if mean_rolloff is not None else None,
        "spectral_flux": round(mean_flux, 5) if mean_flux is not None else None,
        "mfcc_mean": mfcc_mean,
        "mfcc_std": mfcc_std,
        "energy": dsp_energy,
        "valence": dsp_valence,
        "dsp_extra": json.dumps(dsp_extra),
        "lyrics": _extract_embedded_lyrics(path),
    }


def _touch_heartbeat() -> None:
    try:
        HEARTBEAT_PATH.write_text(str(int(time.time())), encoding="ascii")
    except OSError:
        pass


async def _claim_dsp(conn: asyncpg.Connection) -> asyncpg.Record | None:
    return await conn.fetchrow(
        """
        UPDATE index_jobs
        SET status = 'running', updated_at = NOW()
        WHERE id = (
            SELECT id FROM index_jobs
            WHERE status = 'pending' AND kind = 'dsp' AND model_version = $1
            ORDER BY id
            LIMIT 1
            FOR UPDATE SKIP LOCKED
        )
        RETURNING id, track_id
        """,
        DSP_MODEL_VERSION,
    )


async def _store_features(conn: asyncpg.Connection, track_id: int, f: dict[str, Any]) -> None:
    await conn.execute(
        """
        INSERT INTO track_features (
            track_id, bpm, beat_confidence, key, mode, loudness_lufs, dynamic_complexity,
            danceability, onset_rate, spectral_centroid, spectral_rolloff, spectral_flux,
            mfcc_mean, mfcc_std, energy, valence, dsp_extra, lyrics,
            extractor_version, indexed_at
        ) VALUES (
            $1, $2, $3, $4, $5, $6, $7,
            $8, $9, $10, $11, $12,
            $13, $14, $15, $16, CAST($17 AS jsonb), $18,
            $19, NOW()
        )
        ON CONFLICT (track_id) DO UPDATE SET
            bpm = EXCLUDED.bpm,
            beat_confidence = EXCLUDED.beat_confidence,
            key = EXCLUDED.key,
            mode = EXCLUDED.mode,
            loudness_lufs = EXCLUDED.loudness_lufs,
            dynamic_complexity = EXCLUDED.dynamic_complexity,
            danceability = EXCLUDED.danceability,
            onset_rate = EXCLUDED.onset_rate,
            spectral_centroid = EXCLUDED.spectral_centroid,
            spectral_rolloff = EXCLUDED.spectral_rolloff,
            spectral_flux = EXCLUDED.spectral_flux,
            mfcc_mean = EXCLUDED.mfcc_mean,
            mfcc_std = EXCLUDED.mfcc_std,
            energy = COALESCE(
                CASE WHEN track_features.semantic_energy IS NOT NULL AND EXCLUDED.energy IS NOT NULL
                     THEN 0.55 * track_features.semantic_energy + 0.45 * EXCLUDED.energy
                     ELSE NULL END,
                EXCLUDED.energy
            ),
            valence = COALESCE(
                CASE WHEN track_features.semantic_valence IS NOT NULL AND EXCLUDED.valence IS NOT NULL
                     THEN 0.68 * track_features.semantic_valence + 0.32 * EXCLUDED.valence
                     ELSE NULL END,
                EXCLUDED.valence
            ),
            dsp_extra = EXCLUDED.dsp_extra,
            lyrics = COALESCE(EXCLUDED.lyrics, track_features.lyrics),
            extractor_version = EXCLUDED.extractor_version,
            indexed_at = NOW()
        """,
        track_id,
        f["bpm"],
        f["beat_confidence"],
        f["key"],
        f["mode"],
        f["loudness_lufs"],
        f["dynamic_complexity"],
        f["danceability"],
        f["onset_rate"],
        f["spectral_centroid"],
        f["spectral_rolloff"],
        f["spectral_flux"],
        f["mfcc_mean"],
        f["mfcc_std"],
        f["energy"],
        f["valence"],
        f["dsp_extra"],
        f["lyrics"],
        DSP_MODEL_VERSION,
    )


async def _requeue_downstream(conn: asyncpg.Connection, track_id: int) -> None:
    row = await conn.fetchrow(
        "SELECT tags_source, tags_version FROM track_features WHERE track_id = $1",
        track_id,
    )
    keep_llm = (
        row is not None
        and row["tags_source"] == "llm"
        and row["tags_version"] == TAGS_MODEL_VERSION
    )
    pairs = [("audio", AUDIO_MODEL_VERSION)]
    if not keep_llm:
        pairs.append(("tags", TAGS_MODEL_VERSION))
    for kind, mv in pairs:
        await conn.execute(
            """
            INSERT INTO index_jobs (track_id, kind, model_version)
            VALUES ($1, $2, $3)
            ON CONFLICT (track_id, kind, model_version) DO UPDATE
            SET status = 'pending', attempts = 0, last_error = NULL, updated_at = NOW()
            """,
            track_id,
            kind,
            mv,
        )


async def _mark(
    conn: asyncpg.Connection, job_id: int, status: str, err: str | None = None, terminal: bool = False
) -> None:
    await conn.execute(
        """
        UPDATE index_jobs
        SET status = $2,
            last_error = $3,
            attempts = CASE
                WHEN $2 <> 'failed' THEN attempts
                WHEN $4 THEN 5
                ELSE attempts + 1
            END,
            updated_at = NOW()
        WHERE id = $1
        """,
        job_id,
        status,
        err,
        terminal,
    )


async def run() -> None:
    dsn = os.environ.get("DATABASE_URL", "").strip()
    if not dsn:
        raise RuntimeError("DATABASE_URL is required")
    dsn = dsn.replace("postgresql+asyncpg://", "postgresql://")
    music_dir = Path(os.environ.get("MUSIC_DIR", "/music"))

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=3)
    executor = ProcessPoolExecutor(max_workers=1)
    log.info("kwhale-dsp sidecar started (model=%s, music_dir=%s)", DSP_MODEL_VERSION, music_dir)
    try:
        while not stop_event.is_set():
            _touch_heartbeat()
            async with pool.acquire() as conn:
                job = await _claim_dsp(conn)
            if job is None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=4.0)
                except asyncio.TimeoutError:
                    pass
                continue

            jid = int(job["id"])
            tid = int(job["track_id"])
            try:
                async with pool.acquire() as conn:
                    rel = await conn.fetchval(
                        """
                        SELECT external_id FROM track_sources
                        WHERE track_id = $1 AND connector = 'local' AND available
                        LIMIT 1
                        """,
                        tid,
                    )
                if not rel:
                    async with pool.acquire() as conn:
                        await _mark(conn, jid, "failed", "no local source", terminal=True)
                    continue
                path = Path(rel)
                if not path.is_absolute():
                    path = music_dir / path
                if not path.is_file():
                    async with pool.acquire() as conn:
                        await _mark(conn, jid, "failed", f"missing file: {path.name}", terminal=True)
                    continue

                features = await loop.run_in_executor(executor, extract_dsp, str(path))
                async with pool.acquire() as conn:
                    await _store_features(conn, tid, features)
                    await _requeue_downstream(conn, tid)
                    await _mark(conn, jid, "done")
            except Exception as exc:
                log.warning("dsp failed for track=%s job=%s: %s", tid, jid, exc)
                if "BrokenProcessPool" in type(exc).__name__:
                    executor.shutdown(wait=False, cancel_futures=True)
                    executor = ProcessPoolExecutor(max_workers=1)
                async with pool.acquire() as conn:
                    await _mark(conn, jid, "failed", str(exc)[:400])
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        await pool.close()
        log.info("kwhale-dsp sidecar stopped")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(run())
