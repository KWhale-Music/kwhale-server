# ADR 003: GigaAM C ABI FFI, Native DSP Verification, and Essentia Sidecar

- **Status:** Accepted
- **Date:** 2026-12-25

## Context
Audit of the active replacement v3 pipeline and indexer revealed that almost no runtime path truly requires Python ML frameworks:
- GigaAM `multilingual-v2 F16` (`tcpp_vulkan`) already calls `libtranscribe.so` directly via `ctypes` (`TRANSCRIBE_ENCODE_ONLY=1`); PyTorch, ONNX Runtime, Hydra, OmegaConf, and `_vendor/gigaam` are never loaded on the Vulkan path.
- `verifier.py` (frame-cosine curve, MAD threshold, 30–150 Hz bass gate) and `lossless.py` (Welch median PSD, noise/lossy detection) are pure 1D FFT and numeric math.
- `yt-dlp` is invoked for YouTube Music stream resolution/download only (search uses direct HTTP InnerTube; SoundCloud uses direct HTTP API).
- `yandex_music` is unused in production (`yandex_direct` is active).
- Only `Essentia` DSP (`indexer.py` `kind='dsp'`) and the rare `shazamio` fallback (`fingerprint.py`) remain genuinely tied to Python/C++ libraries.

## Decision
1. **GigaAM encoding (`kwhale-replacement::gigaam_ffi`):**
   - Load `libtranscribe.so` dynamically with `libloading` using exact `#[repr(C)]` definitions for `LoadParams`, `SessParams`, `RunParams`, `Timings` and the 10 C functions (`transcribe_init_backends`, `transcribe_device_get`, `transcribe_*_init`, `transcribe_open`, `transcribe_run`, `transcribe_get_timings`, `transcribe_close`).
   - Run encoding inside a short-lived child invocation (`kwhale-server gigaam-encode --manifest ...`) so GPU VRAM and ggml arenas are released 100% on process exit.
   - Use Vulkan GPU as primary and `libtranscribe.so` ggml-CPU as fallback — dropping PyTorch, ONNX-W8, Hydra, and `_vendor/gigaam` from the Rust replacement image.
2. **Numeric verification and spectral analysis:**
   - Implement `verifier` and `lossless` natively in Rust using `realfft` (+ `ffprobe`/`ffmpeg`/`flac` CLI). Keep calibration target identical: `22/22` on the labeled pairs (`drop_thr = min(max(4 * MAD, 0.08), 0.14)`, `median_cos >= 0.85`, `bass_med >= 0.75`).
3. **External CLIs:**
   - Invoke `yt-dlp` (+ `bun` JS runtime) directly from Rust via `tokio::process::Command` for YouTube Music stream/download.
   - Treat `shazamio` as an optional external CLI helper for untagged manual uploads (graceful skip when absent; `lofty` tag reading and `fpcalc`/AcoustID run natively).
4. **Single Python sidecar (`kwhale-dsp`):**
   - Isolate `Essentia` (`kind='dsp'` + `ffmpeg` decode for `.opus`) in a tiny separate container (`Dockerfile.dsp`) communicating via the existing Postgres `index_jobs` queue. Stages `tags`, `audio`, and `text` run in Rust inside `kwhale-server indexer`.

## Consequences
- Eliminates multi-gigabyte PyTorch/Demucs/SciPy/Matplotlib/ONNX dependencies from `api`, `downloader`, and `replacement` containers.
- Keeps the sole `unsafe` block tightly isolated inside `gigaam_ffi`.
- Allows independent memory limits (`mem_limit`, `pids_limit`) for `kwhale-dsp`.
