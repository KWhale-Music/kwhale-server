"""Isolated GigaAM SSL embedding subprocess (one batch of WAV files per process).

Supports three verified deterministic backends (in priority order):
  * **tcpp_vulkan (preferred on RX 550 server)**: `transcribe.cpp` (`ggml-vulkan`)
    with `gigaam-multilingual-v2-e2e-rnnt-F16.gguf` and `TRANSCRIBE_ENCODE_ONLY=1`
    (RNN-T decoder skipped 100%). ~708 MiB host RAM, ~7.8x RT, frees VRAM on exit.
  * **ONNX W8 (low-RAM CPU fallback)**: weight-only 8-bit `MatMulNBits` encoder
    (`multilingual_v2_ssl_encoder_w8.onnx`, ~760 MB) with fp32 activations and 30 s / 5 s
    chunked windowing.
  * **PyTorch fp32 (last-resort fallback)**: full-track `multilingual_v2_ssl.ckpt`.

Never imports DB/network modules; deterministic and `temperature`-free.
"""

from __future__ import annotations

import argparse
import array
import ctypes
import gc
import json
import os
import resource
import sys
import tempfile
import time
import wave
from pathlib import Path


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _cgroup_peak_mb() -> float | None:
    try:
        return round(int(Path("/sys/fs/cgroup/memory.peak").read_text().strip()) / 1048576.0, 1)
    except OSError:
        return None


def _trim_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001 — non-glibc platform best-effort only
        pass


def _read_wav16(path: str):
    import numpy as np

    with wave.open(path, "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _run_tcpp_vulkan(spec: dict, lib_dir: Path, model_path: Path, threads: int) -> None:
    """Run GigaAM encoder on Vulkan via transcribe.cpp with RNN-T decoder disabled."""
    import numpy as np

    class LoadParams(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_uint64),
            ("backend", ctypes.c_int),
            ("device", ctypes.c_void_p),
            ("no_mmap", ctypes.c_bool),
            ("metadata_only", ctypes.c_bool),
        ]

    class SessParams(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_uint64),
            ("n_threads", ctypes.c_int),
            ("kv_type", ctypes.c_int),
            ("n_ctx", ctypes.c_int32),
        ]

    class RunParams(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_uint64),
            ("task", ctypes.c_int),
            ("timestamps", ctypes.c_int),
            ("pnc", ctypes.c_int),
            ("itn", ctypes.c_int),
            ("diarize", ctypes.c_int),
            ("language", ctypes.c_char_p),
            ("target_language", ctypes.c_char_p),
            ("keep_special_tags", ctypes.c_bool),
            ("family", ctypes.c_void_p),
            ("spec_k_drafts", ctypes.c_int32),
            ("vocabulary", ctypes.c_void_p),
            ("n_vocabulary", ctypes.c_int32),
            ("prompt", ctypes.c_char_p),
            ("prefix", ctypes.c_char_p),
            ("transcript_style", ctypes.c_int),
        ]

    class Timings(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_uint64),
            ("load_ms", ctypes.c_float),
            ("mel_ms", ctypes.c_float),
            ("encode_ms", ctypes.c_float),
            ("decode_ms", ctypes.c_float),
        ]

    dump_dir = Path(tempfile.mkdtemp(prefix="tcpp_enc_"))
    os.environ["TRANSCRIBE_DUMP_DIR"] = str(dump_dir)
    os.environ["TRANSCRIBE_ENCODE_ONLY"] = "1"
    dt_s = 0.04
    device_idx = int(spec.get("tcpp_device_index") or 0)

    lib_so = lib_dir / "libtranscribe.so"
    lib = ctypes.CDLL(str(lib_so))
    lib.transcribe_init_backends.argtypes = [ctypes.c_char_p]
    lib.transcribe_init_backends.restype = ctypes.c_int
    lib.transcribe_device_get.argtypes = [ctypes.c_int]
    lib.transcribe_device_get.restype = ctypes.c_void_p
    lib.transcribe_model_load_params_init.argtypes = [ctypes.POINTER(LoadParams)]
    lib.transcribe_session_params_init.argtypes = [ctypes.POINTER(SessParams)]
    lib.transcribe_run_params_init.argtypes = [ctypes.POINTER(RunParams)]
    lib.transcribe_timings_init.argtypes = [ctypes.POINTER(Timings)]
    lib.transcribe_open.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(LoadParams),
        ctypes.POINTER(SessParams),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.transcribe_open.restype = ctypes.c_int
    lib.transcribe_run.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(RunParams),
    ]
    lib.transcribe_run.restype = ctypes.c_int
    lib.transcribe_get_timings.argtypes = [ctypes.c_void_p, ctypes.POINTER(Timings)]
    lib.transcribe_get_timings.restype = ctypes.c_int
    lib.transcribe_close.argtypes = [ctypes.c_void_p]

    rc = lib.transcribe_init_backends(str(lib_dir).encode("utf-8"))
    if rc != 0:
        raise RuntimeError(f"transcribe_init_backends failed rc={rc}")
    lp = LoadParams()
    lib.transcribe_model_load_params_init(ctypes.byref(lp))
    dev = lib.transcribe_device_get(device_idx)
    if not dev:
        raise RuntimeError(f"transcribe_device_get({device_idx}) returned NULL")
    lp.device = dev
    sp = SessParams()
    lib.transcribe_session_params_init(ctypes.byref(sp))
    sp.n_threads = threads

    sess = ctypes.c_void_p()
    t0 = time.monotonic()
    rc = lib.transcribe_open(
        str(model_path).encode("utf-8"), ctypes.byref(lp), ctypes.byref(sp), ctypes.byref(sess)
    )
    if rc != 0:
        raise RuntimeError(f"transcribe_open failed rc={rc}")
    load_s = round(time.monotonic() - t0, 2)
    rss_raw = _rss_mb()

    results = []
    total_inf_s = 0.0
    total_dec_s = 0.0
    try:
        for item in spec.get("files") or []:
            wav_path = item["wav_path"]
            out_npz = item["out_npz"]
            for stale in ("dec.enc_out.f32", "dec.enc_out.json", "frontend.mel.out.f32", "frontend.mel.out.json"):
                (dump_dir / stale).unlink(missing_ok=True)
            with wave.open(wav_path, "rb") as w:
                raw = w.readframes(w.getnframes())
            samples = array.array("h")
            samples.frombytes(raw)
            pcm = (ctypes.c_float * len(samples))(*(x / 32768.0 for x in samples))
            rp = RunParams()
            lib.transcribe_run_params_init(ctypes.byref(rp))
            t_inf0 = time.monotonic()
            rc = lib.transcribe_run(sess, pcm, len(samples), ctypes.byref(rp))
            t_inf = time.monotonic() - t_inf0
            if rc != 0:
                raise RuntimeError(f"transcribe_run failed for {item['sha256'][:12]} rc={rc}")
            tm = Timings()
            lib.transcribe_timings_init(ctypes.byref(tm))
            lib.transcribe_get_timings(sess, ctypes.byref(tm))
            meta_p = dump_dir / "dec.enc_out.json"
            data_p = dump_dir / "dec.enc_out.f32"
            if not meta_p.is_file() or not data_p.is_file():
                raise RuntimeError(f"transcribe_run produced no dec.enc_out dump for {item['sha256'][:12]}")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            shape = tuple(int(x) for x in meta["shape"])
            arr = np.fromfile(data_p, dtype=np.float32).reshape(shape)
            dur_s = float(arr.shape[0]) * dt_s
            total_inf_s += t_inf
            total_dec_s += float(tm.decode_ms) / 1000.0
            tmp_out = out_npz + ".writing"
            with open(tmp_out, "wb") as fh:
                np.savez(fh, emb=arr.astype(np.float16), dt=np.float64(dt_s), dur=np.float64(dur_s))
            os.replace(tmp_out, out_npz)
            results.append({
                "sha256": item["sha256"],
                "frames": int(arr.shape[0]),
                "dim": int(arr.shape[1]) if arr.ndim == 2 else 0,
                "inference_s": round(t_inf, 3),
                "encode_ms": round(float(tm.encode_ms), 1),
                "decode_ms": round(float(tm.decode_ms), 1),
                "rtf": round(t_inf / dur_s, 4) if dur_s > 0 else None,
            })
            print(
                f"EMBEDDED_TCPP {item['sha256'][:12]} frames={arr.shape[0]} "
                f"enc_s={tm.encode_ms/1000:.2f} dec_s={tm.decode_ms/1000:.2f}",
                flush=True,
            )
    finally:
        lib.transcribe_close(sess)
        import shutil

        shutil.rmtree(dump_dir, ignore_errors=True)

    summary = {
        "status": "ok",
        "backend": "tcpp_vulkan",
        "model_load_s": load_s,
        "rss_after_load_raw_mb": rss_raw,
        "rss_after_load_trimmed_mb": _rss_mb(),
        "peak_rss_mb": _rss_mb(),
        "cgroup_peak_mb": _cgroup_peak_mb(),
        "total_inference_s": round(total_inf_s, 3),
        "total_decode_s": round(total_dec_s, 3),
        "results": results,
    }
    Path(str(spec["result_json"])).write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    print(
        "GIGAAM_SUMMARY "
        + json.dumps({
            k: summary[k]
            for k in ("backend", "model_load_s", "peak_rss_mb", "cgroup_peak_mb", "total_inference_s", "total_decode_s")
        }),
        flush=True,
    )


def _run_onnx_w8(spec: dict, onnx_path: Path, meta_path: Path, threads: int) -> None:
    import hydra
    import numpy as np
    import onnxruntime as rt
    import torch
    from omegaconf import OmegaConf

    torch.set_num_threads(threads)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    dt_s = float(meta.get("frame_shift_ms") or 40.0) / 1000.0
    pre = hydra.utils.instantiate(OmegaConf.create(meta["preprocessor"])).eval()
    chunk_s = float(spec.get("chunk_s") or 30.0)
    ov_s = float(spec.get("ov_s") or 5.0)
    step_s = max(1.0, chunk_s - 2.0 * ov_s)
    sr = 16000

    opts = rt.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3

    t0 = time.monotonic()
    sess = rt.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    load_s = round(time.monotonic() - t0, 2)
    rss_raw = _rss_mb()
    _trim_memory()
    inps = [i.name for i in sess.get_inputs()]

    results = []
    total_inf_s = 0.0
    for item in spec.get("files") or []:
        wav_path = item["wav_path"]
        out_npz = item["out_npz"]
        x = _read_wav16(wav_path)
        tn = len(x)
        t_inf0 = time.monotonic()
        pieces = []
        pos = 0
        while pos < tn:
            end = min(tn, pos + int(chunk_s * sr))
            seg = x[pos:end]
            if len(seg) < 1600:
                break
            wt = torch.from_numpy(seg).unsqueeze(0)
            with torch.inference_mode():
                fs, ls = pre(wt, torch.tensor([wt.shape[-1]], dtype=torch.int64))
            oo = sess.run(
                None,
                {inps[0]: fs.numpy().astype(np.float32), inps[1]: ls.numpy().astype(np.int64)},
            )
            em = oo[0][0].T[: int(oo[1][0])]
            lk = 0 if pos == 0 else int(ov_s / dt_s)
            rd = 0 if end == tn else int(ov_s / dt_s)
            pieces.append(em[lk : len(em) - rd if rd else len(em)])
            if end == tn:
                break
            pos += int(step_s * sr)
        arr = (
            np.concatenate(pieces, axis=0).astype(np.float32)
            if pieces
            else np.zeros((0, 1024), dtype=np.float32)
        )
        t_inf = time.monotonic() - t_inf0
        total_inf_s += t_inf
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
        print(f"EMBEDDED_W8 {item['sha256'][:12]} frames={arr.shape[0]} inf_s={t_inf:.2f}", flush=True)

    summary = {
        "status": "ok",
        "backend": "onnx_w8",
        "model_load_s": load_s,
        "rss_after_load_raw_mb": rss_raw,
        "rss_after_load_trimmed_mb": _rss_mb(),
        "peak_rss_mb": _rss_mb(),
        "cgroup_peak_mb": _cgroup_peak_mb(),
        "total_inference_s": round(total_inf_s, 3),
        "results": results,
    }
    Path(str(spec["result_json"])).write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    print(
        "GIGAAM_SUMMARY "
        + json.dumps({k: summary[k] for k in ("backend", "model_load_s", "peak_rss_mb", "cgroup_peak_mb", "total_inference_s")}),
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    threads = max(1, int(spec.get("threads") or 3))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)

    backend = str(spec.get("backend") or "")
    tcpp_lib = spec.get("tcpp_lib_dir")
    tcpp_model = spec.get("tcpp_model_path")
    if backend == "tcpp_vulkan" or (
        tcpp_lib and tcpp_model and (Path(str(tcpp_lib)) / "libtranscribe.so").is_file() and Path(str(tcpp_model)).is_file()
    ):
        _run_tcpp_vulkan(spec, Path(str(tcpp_lib)), Path(str(tcpp_model)), threads)
        return

    vendor_parent = str(Path(__file__).resolve().parent / "_vendor")
    if vendor_parent not in sys.path:
        sys.path.insert(0, vendor_parent)

    onnx_raw = spec.get("onnx_path")
    meta_raw = spec.get("meta_path")
    if backend == "onnx_w8" or (
        onnx_raw and meta_raw and Path(str(onnx_raw)).is_file() and Path(str(meta_raw)).is_file()
    ):
        _run_onnx_w8(spec, Path(str(onnx_raw)), Path(str(meta_raw)), threads)
        return

    import gigaam
    import numpy as np
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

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
        "backend": "torch_fp32",
        "model_load_s": load_s,
        "rss_after_load_raw_mb": rss_raw_after_load,
        "rss_after_load_trimmed_mb": rss_trimmed_mb,
        "peak_rss_mb": _rss_mb(),
        "cgroup_peak_mb": _cgroup_peak_mb(),
        "total_inference_s": round(total_inf_s, 3),
        "results": results,
    }
    Path(str(spec["result_json"])).write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    print(
        "GIGAAM_SUMMARY "
        + json.dumps({k: summary[k] for k in ("backend", "model_load_s", "rss_after_load_raw_mb", "rss_after_load_trimmed_mb", "peak_rss_mb", "total_inference_s")}),
        flush=True,
    )


if __name__ == "__main__":
    main()
