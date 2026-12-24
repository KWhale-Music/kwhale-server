"""Isolated GigaAM SSL embedding subprocess (one batch of WAV files per process).

Loads `multilingual_v2_ssl` once, frees loader temporaries (`gc` + `malloc_trim`),
runs `embed_audio` sequentially in fp32 inference mode, and stores fp16 frame vectors
(~14 MB per track instead of ~28 MB) with the exact measured frame step `dt`.

Never imports DB/network modules; deterministic and `temperature`-free.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _trim_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001 — non-glibc platform best-effort only
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    threads = max(1, int(spec.get("threads") or 3))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)

    # Use vendored exact gigaam package (MIT, commit 323ca69...) so no external download needed
    vendor_parent = str(Path(__file__).resolve().parent / "_vendor")
    if vendor_parent not in sys.path:
        sys.path.insert(0, vendor_parent)

    import gigaam
    import numpy as np
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # interop threads already initialized in this process

    ckpt = str(spec["ckpt_path"])
    t0 = time.monotonic()
    model = gigaam.load_model(
        ckpt, device="cpu", fp16_encoder=False, download_root=str(Path(ckpt).parent)
    )
    load_s = round(time.monotonic() - t0, 2)
    rss_raw_after_load = _rss_mb()
    _trim_memory()
    rss_trimmed_mb = _rss_mb()

    results = []
    total_inf_s = 0.0
    for item in spec.get("files") or []:
        wav_path = item["wav_path"]
        out_npz = item["out_npz"]
        t_inf0 = time.monotonic()
        with torch.inference_mode():
            encoded, encoded_len = model.embed_audio(wav_path)
        t_inf = time.monotonic() - t_inf0
        total_inf_s += t_inf

        raw = encoded.detach().float().cpu().numpy()[0]
        elen = int(encoded_len.detach().cpu().numpy()[0])
        if raw.ndim == 2 and raw.shape[0] < raw.shape[1]:
            arr = raw.T
        else:
            arr = raw
        arr = arr[:elen]
        dt_s = float(getattr(model.encoder, "frame_shift_ms", 40.0) or 40.0) / 1000.0
        dur_s = float(arr.shape[0]) * dt_s
        tmp_out = out_npz + ".writing"
        with open(tmp_out, "wb") as fh:
            np.savez(fh, emb=arr.astype(np.float16), dt=np.float64(dt_s), dur=np.float64(dur_s))
        os.replace(tmp_out, out_npz)
        results.append({
            "sha256": item["sha256"],
            "frames": int(arr.shape[0]),
            "dim": int(arr.shape[1]) if arr.ndim == 2 else 0,
            "inference_s": round(t_inf, 3),
            "rtf": round(t_inf / dur_s, 4) if dur_s > 0 else None,
        })
        print(f"EMBEDDED {item['sha256'][:12]} frames={arr.shape[0]} inf_s={t_inf:.2f}", flush=True)

    summary = {
        "status": "ok",
        "model_load_s": load_s,
        "rss_after_load_raw_mb": rss_raw_after_load,
        "rss_after_load_trimmed_mb": rss_trimmed_mb,
        "peak_rss_mb": _rss_mb(),
        "total_inference_s": round(total_inf_s, 3),
        "results": results,
    }
    Path(str(spec["result_json"])).write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    print("GIGAAM_SUMMARY " + json.dumps({k: summary[k] for k in ("model_load_s", "rss_after_load_raw_mb", "rss_after_load_trimmed_mb", "peak_rss_mb", "total_inference_s")}), flush=True)


if __name__ == "__main__":
    main()
