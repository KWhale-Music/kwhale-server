"""Isolated one-shot subprocess runners for heavy replacement steps (F2).

Keeps the asyncio coordinator's RSS near its idle baseline by running every heavy
step (audio-core + PNG render, Demucs vocal separation, Parakeet STT) in its own
short-lived process with:
  * global concurrency = 1 (one asyncio.Semaphore(1) for all heavy steps);
  * host MemAvailable guard (coexists with host `earlyoom` — never edits or
    bypasses earlyoom; when host memory is low the job is deferred instead);
  * `ionice -c 3` + `nice -n 15` + OMP/MKL/OPENBLAS thread caps;
  * parent-side VmRSS watchdog + wall-clock timeout + cooperative job cancel;
  * stdout/stderr redirected to log files (never PIPE — tqdm output from demucs
    must never deadlock a pipe buffer);
  * sha256-keyed disk caches for Demucs vocals and Parakeet transcripts.

No heavy ML/numpy/matplotlib imports at module import time: they live only inside
child-process entrypoints so importing this module in the worker costs ~0 RAM.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...config import settings

if TYPE_CHECKING:
    from .. import lossless

log = logging.getLogger("kwhale.replacement.ml_subproc")

CancelCheck = Callable[[], Awaitable[bool]]

# Cache format versions (bump when model/parameters change)
DEMUCS_CACHE_SUBDIR = "demucs"
STT_CACHE_VERSION = "parakeet-tdt-v3-int8-ts-v1"

# Defaults (overridable via env for ops tuning / tests)
DEFAULT_THREADS = 3
DEFAULT_MIN_MEM_PAIR_MB = 600.0
DEFAULT_MIN_MEM_ML_MB = 3500.0

PAIR_TIMEOUT_S = 180.0
PAIR_RSS_LIMIT_MB = 1000.0

DEMUCS_TIMEOUT_S = 600.0
DEMUCS_RSS_LIMIT_MB = 2250.0  # 2.2 GiB (< 2.3 GiB guide red line; F0 peak was 2.01 GiB)

STT_WHOLE_TIMEOUT_S = 240.0
STT_CHUNK_TIMEOUT_S = 360.0
STT_RSS_LIMIT_MB = 1700.0  # F0 30s-chunk peak was 1.31 GiB
STT_CHUNK_S = 30.0
STT_CHUNK_OVERLAP_S = 1.0
STT_WHOLE_MAX_SEC = 360.0


class MLSubprocessError(RuntimeError):
    """Failure of an isolated heavy step."""

    def __init__(self, reason: str, detail: str = "", *, peak_rss_mb: float = 0.0) -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail
        self.peak_rss_mb = peak_rss_mb


class MLCapacityDeferred(MLSubprocessError):
    """Host currently lacks free RAM headroom; defer the whole job (do not blame track)."""


class MLJobCancelled(Exception):
    """Job was cancelled by user/admin while an ML subprocess was running."""


# ─────────────────────────────────────────────────────────────────────────────
# Pure helpers (unit-testable without spawning processes or ML imports)
# ─────────────────────────────────────────────────────────────────────────────


def read_host_mem_available_mb(meminfo_path: str | Path = "/proc/meminfo") -> float | None:
    try:
        with open(meminfo_path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except Exception:  # noqa: BLE001
        return None
    return None


def read_host_load1(loadavg_path: str | Path = "/proc/loadavg") -> float | None:
    try:
        with open(loadavg_path, encoding="utf-8") as f:
            return float(f.read().split()[0])
    except Exception:  # noqa: BLE001
        return None


def read_pid_rss_mb(pid: int, proc_root: str | Path = "/proc") -> float | None:
    try:
        with open(Path(proc_root) / str(pid) / "status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:  # noqa: BLE001
        return None
    return None


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def check_host_capacity(
    kind: str,
    *,
    mem_available_mb: float | None = None,
    load1: float | None = None,
) -> tuple[bool, str]:
    """Check whether host has enough RAM headroom to start a heavy step.

    `kind="pair"` (light audio-core) has a smaller threshold than ML (`demucs`/`stt`).
    """
    if mem_available_mb is None:
        mem_available_mb = read_host_mem_available_mb()
    if kind == "pair":
        min_mb = env_float("REPLACEMENT_MIN_PAIR_MEM_AVAIL_MB", DEFAULT_MIN_MEM_PAIR_MB)
    else:
        min_mb = env_float("REPLACEMENT_MIN_MEM_AVAIL_MB", DEFAULT_MIN_MEM_ML_MB)
    if mem_available_mb is not None and mem_available_mb < min_mb:
        return False, f"low_mem_available:{mem_available_mb:.0f}MB<{min_mb:.0f}MB"

    max_load1 = env_float("REPLACEMENT_ML_MAX_LOAD1", 0.0)
    if max_load1 > 0 and kind != "pair":
        cur_load = load1 if load1 is not None else read_host_load1()
        if cur_load is not None and cur_load > max_load1:
            return False, f"high_load1:{cur_load:.1f}>{max_load1:.1f}"
    return True, "ok"


def _ml_env(threads: int | None = None) -> dict[str, str]:
    t = int(threads or int(os.environ.get("REPLACEMENT_ML_THREADS", str(DEFAULT_THREADS))))
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(t)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    models_dir = Path(settings.replacement_cache_dir) / "models"
    env.setdefault("HF_HOME", str(models_dir / "hf"))
    env.setdefault("TORCH_HOME", str(models_dir / "torch"))
    # Ensure the child resolves this exact `app` package root first.
    pkg_parent = str(Path(__file__).resolve().parents[3])
    prev_pp = env.get("PYTHONPATH") or ""
    env["PYTHONPATH"] = pkg_parent + (f":{prev_pp}" if prev_pp else "")
    return env


def _priority_wrap(argv: list[str]) -> list[str]:
    wrapped = list(argv)
    if shutil.which("nice"):
        wrapped = ["nice", "-n", "15", *wrapped]
    if shutil.which("ionice"):
        wrapped = ["ionice", "-c", "3", *wrapped]
    return wrapped


def _self_module_argv(command: str, spec_path: Path, out_path: Path) -> list[str]:
    return [
        sys.executable,
        "-u",
        "-m",
        "app.services.replacement.ml_subproc",
        command,
        "--spec",
        str(spec_path),
        "--out",
        str(out_path),
    ]


def _tail_text(path: Path, max_bytes: int = 1800) -> str:
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            data = f.read()
        return data.decode("utf-8", errors="replace").strip()
    except Exception:  # noqa: BLE001
        return ""


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# ─────────────────────────────────────────────────────────────────────────────
# STT transcript formatting (pure python — tested without onnxruntime)
# ─────────────────────────────────────────────────────────────────────────────


def onnx_result_to_transcript(r: Any) -> dict[str, Any]:
    """Convert onnx_asr TimestampedResult (tokens + timestamps) into words/segments."""
    toks = list(getattr(r, "tokens", None) or [])
    ts = list(getattr(r, "timestamps", None) or [])
    ends = list(getattr(r, "end_timestamps", None) or [])
    words: list[dict[str, Any]] = []
    cur = ""
    st: float | None = None
    en: float | None = None
    for i, tok in enumerate(toks):
        tok = str(tok)
        if tok.startswith(" ") or tok.startswith("\u2581") or cur == "":
            if cur.strip():
                words.append(
                    {
                        "w": cur.strip(),
                        "start": round(float(st or 0.0), 2),
                        "end": round(float(en or 0.0), 2),
                        "p": None,
                    }
                )
            cur = tok.replace("\u2581", " ")
            st = ts[i] if i < len(ts) else None
        else:
            cur += tok
        en = ends[i] if i < len(ends) else (ts[i] if i < len(ts) else None)
    if cur.strip():
        words.append(
            {
                "w": cur.strip(),
                "start": round(float(st or 0.0), 2),
                "end": round(float(en or 0.0), 2),
                "p": None,
            }
        )
    seg_start = words[0]["start"] if words else 0.0
    seg_end = words[-1]["end"] if words else 0.0
    text = str(getattr(r, "text", "") or "").strip()
    if not text and words:
        text = " ".join(w["w"] for w in words)
    return {
        "text": text,
        "segments": [
            {
                "start": seg_start,
                "end": seg_end,
                "text": text,
                "words": words,
            }
        ]
        if words or text
        else [],
    }


def guess_script_language(text: str) -> str:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return "unknown"
    cyr = sum(1 for ch in letters if "\u0400" <= ch <= "\u04FF")
    lat = sum(1 for ch in letters if ("a" <= ch.lower() <= "z"))
    if cyr / len(letters) >= 0.4:
        return "ru"
    if lat / len(letters) >= 0.5:
        return "latn_or_other"
    return "other"


def build_chunk_transcript(
    parts: list[tuple[float, dict[str, Any]]],
    *,
    overlap_s: float,
    duration_sec: float,
) -> dict[str, Any]:
    """Merge per-chunk transcripts by assigning each word to its midpoint region.

    Boundaries between adjacent chunks sit at the midpoint of their overlap zone:
    `[prev_offset + overlap/2, next_offset + overlap/2)`. A word belongs to chunk
    `i` when its absolute midpoint falls inside that interval — no duplicated
    phrases on overlap and no words dropped at boundaries.
    """
    segments: list[dict[str, Any]] = []
    all_text: list[str] = []
    n = len(parts)
    for i, (offset_s, tr) in enumerate(parts):
        lower = float("-inf") if i == 0 else float(parts[i - 1][0]) + overlap_s / 2.0
        upper = float("inf") if i == n - 1 else float(parts[i + 1][0]) + overlap_s / 2.0

        raw_words = (tr.get("segments") or [{}])[0].get("words") or []
        words: list[dict[str, Any]] = []
        for w in raw_words:
            st = float(w.get("start") or 0.0) + offset_s
            en = float(w.get("end") or 0.0) + offset_s
            mid = (st + en) / 2.0
            if mid < lower or mid >= upper:
                continue
            words.append({**w, "start": round(st, 2), "end": round(en, 2)})

        if words:
            seg_text = " ".join(str(w["w"]) for w in words).strip()
            segments.append(
                {
                    "start": words[0]["start"],
                    "end": words[-1]["end"],
                    "text": seg_text,
                    "words": words,
                }
            )
            if seg_text:
                all_text.append(seg_text)
        elif str(tr.get("text") or "").strip():
            all_text.append(str(tr["text"]).strip())

    full_text = " ".join(all_text).strip()
    return {
        "text": full_text,
        "language": guess_script_language(full_text),
        "duration_sec": round(duration_sec, 2),
        "segments": segments,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Child-process entrypoints (run in short-lived python processes, then os._exit)
# ─────────────────────────────────────────────────────────────────────────────


def _child_pair(spec: dict[str, Any], out_path: Path) -> None:
    from app.services.replacement import audio, render

    v1_path = Path(spec["v1_path"])
    cand_path = Path(spec["cand_path"])
    prof_path = Path(spec["prof_path"])
    ov_path = Path(spec["ov_path"])
    zm_path = Path(spec["zm_path"])
    do_render = bool(spec.get("render_images", True))

    x = audio.preprocess(audio.decode_pcm16k(v1_path))
    y = audio.preprocess(audio.decode_pcm16k(cand_path))
    res = audio.track_features(x, y)
    prof = res["profile"]

    _atomic_write_json(prof_path, prof)
    if do_render:
        title = str(spec.get("title") or "")
        hint_s = spec.get("hint_s")
        render.render_overview(
            res["arrays"],
            prof,
            ov_path,
            title,
            hint_position_s=(float(hint_s) if hint_s is not None else None),
        )
        render.render_zoom_top(res["arrays"], prof, zm_path, title)

    if spec.get("run_gate", True):
        gate_status, gate_reason = audio.gate_censored_candidate(prof, spec.get("v1_sha"), spec.get("cand_sha"))
    else:
        g_status = str((prof.get("global") or {}).get("status") or "ok")
        gate_status, gate_reason = g_status, ("ok" if g_status == "ok" else g_status)

    _atomic_write_json(
        out_path,
        {
            "ok": True,
            "gate_status": gate_status,
            "gate_reason": gate_reason,
            "prof_path": str(prof_path),
            "ov_path": str(ov_path) if (do_render and ov_path.is_file()) else None,
            "zm_path": str(zm_path) if (do_render and zm_path.is_file()) else None,
        },
    )


def _lossless_from_dict(d: dict[str, Any]) -> lossless.LosslessAnalysis:
    from .. import lossless

    known = {f.name for f in dataclasses.fields(lossless.LosslessAnalysis)}
    return lossless.LosslessAnalysis(**{k: v for k, v in d.items() if k in known})


def _child_lossless(spec: dict[str, Any], out_path: Path) -> None:
    from .. import lossless

    la = lossless.analyze_file(Path(spec["path"]))
    _atomic_write_json(out_path, {"ok": True, "analysis": la.to_dict()})


def _child_stt(spec: dict[str, Any], out_path: Path) -> None:
    import numpy as np
    import onnx_asr
    import onnxruntime as ort

    t0 = time.time()
    audio_path = Path(spec["audio_path"])
    model_dir = Path(spec["model_dir"])
    threads = int(spec.get("threads") or DEFAULT_THREADS)
    mode = str(spec.get("mode") or "whole")

    p = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(audio_path),
            "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
        ],
        capture_output=True,
        timeout=300,
        check=True,
    )
    x = np.frombuffer(p.stdout, dtype=np.float32).copy()
    sr = 16000
    dur_s = len(x) / float(sr)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False

    model = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        path=str(model_dir),
        quantization="int8",
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    ).with_timestamps()
    load_s = time.time() - t0
    t1 = time.time()

    used_mode = mode
    if mode == "whole" and dur_s <= float(spec.get("max_whole_sec") or STT_WHOLE_MAX_SEC):
        r = model.recognize(x, sample_rate=sr)
        tr = onnx_result_to_transcript(r)
        tr["language"] = guess_script_language(tr.get("text") or "")
        tr["duration_sec"] = round(dur_s, 2)
        used_mode = "whole"
    else:
        used_mode = "chunk"
        chunk_s = float(spec.get("chunk_s") or STT_CHUNK_S)
        overlap_s = float(spec.get("overlap_s") or STT_CHUNK_OVERLAP_S)
        chunk_len = int(round(chunk_s * sr))
        step_len = max(1, int(round((chunk_s - overlap_s) * sr)))
        parts: list[tuple[float, dict[str, Any]]] = []
        pos = 0
        while pos < len(x):
            end = min(len(x), pos + chunk_len)
            seg = x[pos:end]
            if seg.size < int(0.2 * sr):
                break
            r = model.recognize(seg, sample_rate=sr)
            parts.append((pos / float(sr), onnx_result_to_transcript(r)))
            if end >= len(x):
                break
            pos += step_len
        tr = build_chunk_transcript(parts, overlap_s=overlap_s, duration_sec=dur_s)

    tr.update(
        {
            "model": "parakeet-tdt-0.6b-v3-int8",
            "engine": "onnx-asr",
            "mode": used_mode,
            "elapsed_load_s": round(load_s, 2),
            "elapsed_s": round(time.time() - t1, 2),
            "total_elapsed_s": round(time.time() - t0, 2),
        }
    )
    _atomic_write_json(out_path, {"ok": True, "transcript": tr})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["pair", "stt", "lossless"])
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    spec_path = Path(args.spec)
    out_path = Path(args.out)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    try:
        if args.command == "pair":
            _child_pair(spec, out_path)
        elif args.command == "lossless":
            _child_lossless(spec, out_path)
        else:
            _child_stt(spec, out_path)
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc(file=sys.stderr)
        try:
            _atomic_write_json(out_path, {"ok": False, "error": repr(exc)[:800]})
        except Exception:  # noqa: BLE001
            pass
        sys.exit(1)
    # Immediate exit: OS reclaims 100% of numpy/matplotlib/onnxruntime/torch RSS
    # without waiting on Python atexit handlers, GC, or OpenMP thread pools.
    os._exit(0)


# ─────────────────────────────────────────────────────────────────────────────
# Parent-side isolated runner (runs inside replacement_worker)
# ─────────────────────────────────────────────────────────────────────────────

_HEAVY_SEM: asyncio.Semaphore | None = None


def _get_heavy_sem() -> asyncio.Semaphore:
    global _HEAVY_SEM
    if _HEAVY_SEM is None:
        _HEAVY_SEM = asyncio.Semaphore(1)
    return _HEAVY_SEM


async def _terminate_group(proc: asyncio.subprocess.Process, grace_s: float = 3.0) -> None:
    if proc.returncode is not None:
        try:
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        except Exception:  # noqa: BLE001
            pass
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=grace_s)
        return
    except Exception:  # noqa: BLE001
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except Exception:  # noqa: BLE001
        pass


async def _execute_isolated(
    argv: list[str],
    *,
    kind: str,
    work_dir: Path,
    timeout_s: float,
    rss_limit_mb: float,
    cancel_check: CancelCheck | None = None,
    poll_s: float = 1.0,
    skip_capacity_check: bool = False,
) -> dict[str, Any]:
    if not skip_capacity_check:
        ok, why = check_host_capacity(kind)
        if not ok:
            raise MLCapacityDeferred("capacity_deferred", why)

    env = _ml_env()
    full_argv = _priority_wrap(argv)
    out_log = work_dir / "stdout.log"
    err_log = work_dir / "stderr.log"

    t0 = time.monotonic()
    peak_rss_mb = 0.0
    stop_reason: str | None = None
    stop_detail = ""

    with open(out_log, "wb") as fout, open(err_log, "wb") as ferr:
        proc = await asyncio.create_subprocess_exec(
            *full_argv,
            cwd=str(work_dir),
            env=env,
            stdout=fout,
            stderr=ferr,
            start_new_session=True,
        )
        try:
            while proc.returncode is None:
                rss = read_pid_rss_mb(proc.pid)
                if rss is not None:
                    peak_rss_mb = max(peak_rss_mb, rss)
                    if rss_limit_mb > 0 and rss > rss_limit_mb:
                        stop_reason = "rss_limit_exceeded"
                        stop_detail = f"VmRSS {rss:.0f} MiB > limit {rss_limit_mb:.0f} MiB"
                        break
                elapsed = time.monotonic() - t0
                if elapsed > timeout_s:
                    stop_reason = "timeout"
                    stop_detail = f"exceeded {timeout_s:.0f}s (peak RSS {peak_rss_mb:.0f} MiB)"
                    break
                if cancel_check is not None and await cancel_check():
                    raise MLJobCancelled("job cancelled while waiting for ML subprocess")
                await asyncio.sleep(poll_s)

            if stop_reason is not None:
                await _terminate_group(proc)
                raise MLSubprocessError(stop_reason, stop_detail, peak_rss_mb=peak_rss_mb)

            # Process finished normally (or already reaped) — ensure returncode settled.
            rc = await asyncio.wait_for(proc.wait(), timeout=5.0)
            elapsed = time.monotonic() - t0
            if rc != 0:
                err_tail = _tail_text(err_log) or _tail_text(out_log)
                extra_err = ""
                out_json = work_dir / "out.json"
                if out_json.is_file():
                    try:
                        od = json.loads(out_json.read_text(encoding="utf-8"))
                        if isinstance(od, dict) and od.get("error"):
                            extra_err = str(od["error"])
                    except Exception:  # noqa: BLE001
                        pass
                reason = "killed_by_signal" if rc < 0 else "nonzero_exit"
                parts = [p for p in (err_tail[-600:] if err_tail else "", extra_err[:400]) if p]
                detail = f"rc={rc}" + (f": {' | '.join(parts)}" if parts else "")
                raise MLSubprocessError(reason, detail, peak_rss_mb=peak_rss_mb)
            return {
                "returncode": rc,
                "elapsed_s": round(elapsed, 2),
                "peak_rss_mb": round(peak_rss_mb, 1),
            }
        finally:
            if proc.returncode is None:
                await _terminate_group(proc)


def _new_work_dir(kind: str) -> Path:
    base = Path(settings.replacement_cache_dir) / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{kind}_", dir=str(base)))


async def analyze_pair(
    v1_path: Path,
    cand_path: Path,
    *,
    prof_path: Path,
    ov_path: Path,
    zm_path: Path,
    title: str,
    hint_s: float | None,
    v1_sha: str | None,
    cand_sha: str | None,
    run_gate: bool = True,
    render_images: bool = True,
    cancel_check: CancelCheck | None = None,
) -> dict[str, Any]:
    """Run audio-core pair analysis + PNG render in an isolated one-shot process.

    Returns {profile, gate_status, gate_reason, overview_path, zoom_path, metrics}.
    Raises MLCapacityDeferred / MLSubprocessError / MLJobCancelled.
    """
    async with _get_heavy_sem():
        work_dir = _new_work_dir("pair")
        try:
            prof_path.parent.mkdir(parents=True, exist_ok=True)
            ov_path.parent.mkdir(parents=True, exist_ok=True)
            zm_path.parent.mkdir(parents=True, exist_ok=True)
            spec_path = work_dir / "spec.json"
            out_path = work_dir / "out.json"
            spec = {
                "v1_path": str(v1_path),
                "cand_path": str(cand_path),
                "prof_path": str(prof_path),
                "ov_path": str(ov_path),
                "zm_path": str(zm_path),
                "title": title,
                "hint_s": hint_s,
                "v1_sha": v1_sha,
                "cand_sha": cand_sha,
                "run_gate": run_gate,
                "render_images": render_images,
            }
            _atomic_write_json(spec_path, spec)
            meta = await _execute_isolated(
                _self_module_argv("pair", spec_path, out_path),
                kind="pair",
                work_dir=work_dir,
                timeout_s=env_float("REPLACEMENT_PAIR_TIMEOUT_S", PAIR_TIMEOUT_S),
                rss_limit_mb=env_float("REPLACEMENT_PAIR_RSS_LIMIT_MB", PAIR_RSS_LIMIT_MB),
                cancel_check=cancel_check,
                poll_s=0.7,
            )
            out_doc = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
            if not out_doc.get("ok"):
                raise MLSubprocessError("analysis_error", str(out_doc.get("error") or "no out.json"))
            prof = json.loads(prof_path.read_text(encoding="utf-8"))
            return {
                "profile": prof,
                "gate_status": str(out_doc.get("gate_status") or "ok"),
                "gate_reason": str(out_doc.get("gate_reason") or ""),
                "overview_path": out_doc.get("ov_path"),
                "zoom_path": out_doc.get("zm_path"),
                "metrics": meta,
            }
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


async def analyze_lossless(
    path: Path,
    *,
    cache_key_sha: str,
    cancel_check: CancelCheck | None = None,
) -> lossless.LosslessAnalysis:
    """Run lossless.analyze_file in an isolated one-shot subprocess, cached by sha256."""
    cache_path = Path(settings.replacement_cache_dir) / "lossless" / f"{cache_key_sha}.json"
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and "verdict" in cached:
                return _lossless_from_dict(cached)
        except Exception:  # noqa: BLE001
            pass

    async with _get_heavy_sem():
        if cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and "verdict" in cached:
                    return _lossless_from_dict(cached)
            except Exception:  # noqa: BLE001
                pass

        work_dir = _new_work_dir("lossless")
        try:
            spec_path = work_dir / "spec.json"
            out_path = work_dir / "out.json"
            _atomic_write_json(spec_path, {"path": str(path)})
            await _execute_isolated(
                _self_module_argv("lossless", spec_path, out_path),
                kind="pair",  # uses light pair memory threshold; RSS capped by limit below
                work_dir=work_dir,
                timeout_s=env_float("REPLACEMENT_LOSSLESS_TIMEOUT_S", 120.0),
                rss_limit_mb=env_float("REPLACEMENT_LOSSLESS_RSS_LIMIT_MB", 900.0),
                cancel_check=cancel_check,
                poll_s=0.5,
            )
            out_doc = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
            if not out_doc.get("ok") or not out_doc.get("analysis"):
                from .. import lossless as lossless_mod

                return lossless_mod.LosslessAnalysis(
                    verdict="invalid", decode_ok=False, reason=f"lossless_subproc_error:{out_doc.get('error', 'unknown')}"
                )
            la_dict = out_doc["analysis"]
            _atomic_write_json(cache_path, la_dict)
            return _lossless_from_dict(la_dict)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


async def separate_vocals(
    src_path: Path,
    *,
    sha256: str,
    cancel_check: CancelCheck | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Separate vocals with htdemucs (--segment 7 --shifts 1 --float32), cached by sha256."""
    dst = Path(settings.replacement_cache_dir) / DEMUCS_CACHE_SUBDIR / sha256 / "vocals.wav"
    if dst.is_file() and dst.stat().st_size > 100_000:
        return dst, {"status": "cached", "bytes": dst.stat().st_size, "elapsed_s": 0.0}

    async with _get_heavy_sem():
        # Re-check inside semaphore (another job may have just finished this sha).
        if dst.is_file() and dst.stat().st_size > 100_000:
            return dst, {"status": "cached", "bytes": dst.stat().st_size, "elapsed_s": 0.0}

        work_dir = _new_work_dir("demucs")
        try:
            tmp_out = work_dir / "out"
            tmp_out.mkdir(parents=True, exist_ok=True)
            demucs_bin = shutil.which("demucs") or "demucs"
            argv = [
                demucs_bin,
                "-n",
                "htdemucs",
                "--two-stems=vocals",
                "--segment",
                "7",
                "--shifts",
                "1",
                "--float32",
                "-j",
                "1",
                "-d",
                "cpu",
                "-o",
                str(tmp_out),
                str(src_path),
            ]
            meta = await _execute_isolated(
                argv,
                kind="demucs",
                work_dir=work_dir,
                timeout_s=env_float("REPLACEMENT_DEMUCS_TIMEOUT_S", DEMUCS_TIMEOUT_S),
                rss_limit_mb=env_float("REPLACEMENT_DEMUCS_RSS_LIMIT_MB", DEMUCS_RSS_LIMIT_MB),
                cancel_check=cancel_check,
                poll_s=2.0,
            )
            found = sorted(tmp_out.rglob("vocals.wav"))
            if not found:
                raise MLSubprocessError("vocals_missing", "demucs exited 0 without vocals.wav")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.parent / f"vocals.{os.getpid()}.{int(time.time() * 1000)}.tmp.wav"
            try:
                shutil.copyfile(found[0], tmp_dst)
                os.replace(tmp_dst, dst)
            finally:
                if tmp_dst.exists():
                    tmp_dst.unlink(missing_ok=True)
            return dst, {"status": "ok", **meta, "bytes": dst.stat().st_size}
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


async def _run_stt_once(
    audio_path: Path,
    *,
    mode: str,
    timeout_s: float,
    cancel_check: CancelCheck | None,
) -> dict[str, Any]:
    work_dir = _new_work_dir(f"stt_{mode}")
    try:
        spec_path = work_dir / "spec.json"
        out_path = work_dir / "out.json"
        model_dir = Path(settings.replacement_cache_dir) / "models" / "parakeet-onnx"
        spec = {
            "audio_path": str(audio_path),
            "model_dir": str(model_dir),
            "mode": mode,
            "threads": int(os.environ.get("REPLACEMENT_ML_THREADS", str(DEFAULT_THREADS))),
            "max_whole_sec": STT_WHOLE_MAX_SEC,
            "chunk_s": STT_CHUNK_S,
            "overlap_s": STT_CHUNK_OVERLAP_S,
        }
        _atomic_write_json(spec_path, spec)
        meta = await _execute_isolated(
            _self_module_argv("stt", spec_path, out_path),
            kind="stt",
            work_dir=work_dir,
            timeout_s=timeout_s,
            rss_limit_mb=env_float("REPLACEMENT_STT_RSS_LIMIT_MB", STT_RSS_LIMIT_MB),
            cancel_check=cancel_check,
            poll_s=1.5,
        )
        out_doc = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
        if not out_doc.get("ok") or not out_doc.get("transcript"):
            raise MLSubprocessError("stt_error", str(out_doc.get("error") or "no transcript"))
        tr = dict(out_doc["transcript"])
        return {"transcript": tr, "metrics": meta}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


async def transcribe_vocals(
    audio_path: Path,
    *,
    cache_key_sha: str,
    cancel_check: CancelCheck | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Transcribe vocals with Parakeet int8, cached by source sha256.

    Tries full-utterance recognition first (best Russian quality in spec-test cache),
    then automatically falls back to 30s overlap chunks if full-utterance exceeds
    the RSS budget or times out. Never kills host stability.
    """
    cache_path = (
        Path(settings.replacement_cache_dir) / "stt" / f"{cache_key_sha}.{STT_CACHE_VERSION}.json"
    )
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("segments"):
                return cached, {"status": "cached", "elapsed_s": 0.0}
        except Exception:  # noqa: BLE001
            pass

    async with _get_heavy_sem():
        if cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("segments"):
                    return cached, {"status": "cached", "elapsed_s": 0.0}
            except Exception:  # noqa: BLE001
                pass

        # Capacity check + retry semantics: MLCapacityDeferred propagates up.
        ok, why = check_host_capacity("stt")
        if not ok:
            raise MLCapacityDeferred("capacity_deferred", why)

        try:
            whole = await _run_stt_once(
                audio_path,
                mode="whole",
                timeout_s=env_float("REPLACEMENT_STT_WHOLE_TIMEOUT_S", STT_WHOLE_TIMEOUT_S),
                cancel_check=cancel_check,
            )
            tr = whole["transcript"]
            # Full pass done; note actual mode (long tracks > max_whole_sec auto-chunk inside).
            _atomic_write_json(cache_path, tr)
            return tr, {
                "status": "ok",
                "mode": tr.get("mode", "whole"),
                "retried_chunk": False,
                **whole["metrics"],
            }
        except MLSubprocessError as exc:
            if exc.reason not in ("rss_limit_exceeded", "timeout", "killed_by_signal"):
                raise
            log.warning(
                "Parakeet whole-file pass failed (%s: %s); retrying with %ss chunks",
                exc.reason,
                exc.detail[:200],
                STT_CHUNK_S,
            )

        # Capacity check before retry too
        ok, why = check_host_capacity("stt")
        if not ok:
            raise MLCapacityDeferred("capacity_deferred", why)
        chunked = await _run_stt_once(
            audio_path,
            mode="chunk",
            timeout_s=env_float("REPLACEMENT_STT_CHUNK_TIMEOUT_S", STT_CHUNK_TIMEOUT_S),
            cancel_check=cancel_check,
        )
        tr = chunked["transcript"]
        _atomic_write_json(cache_path, tr)
        return tr, {
            "status": "ok",
            "mode": tr.get("mode", "chunk"),
            "retried_chunk": True,
            **chunked["metrics"],
        }


if __name__ == "__main__":
    main()
