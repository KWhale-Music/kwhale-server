# KWhale v3 Benchmark Comparison (Python 3.12 / FastAPI vs Rust Release)

- **Date:** 2026-12-25 20:24 UTC
- **Commit:** `8cdfdcf`
- **Platform:** `Linux 7.2.7-200.fc44.x86_64 x86_64`, `12` CPUs
- **Dataset:** isolated `kwhale_test` — 500 tracks, 50 artists, 50 albums, 200 favorites, 20 playlists, 5,000 events, local WAV, cached cover PNG
- **Release binaries (stripped, `local-connectors` enabled):**
  - `kwhale-server`: `27 MB`
  - `kwhale`: `4.9 MB`
- **Reproduction:**
  - Python baseline: `cd kwhale-v3 && server/.venv/bin/python3 tests-blackbox/bench_baseline.py --target python`
  - Rust release: `cd kwhale-v3 && server/.venv/bin/python3 tests-blackbox/bench_baseline.py --target rust --measure-workers`

## Latency Comparison

| Endpoint | Iters | Python p50 (ms) | Rust p50 (ms) | p50 Speedup | Python p95 (ms) | Rust p95 (ms) | Rust p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GET /v1/health` | 25 | 0.82 | **0.26** | **3.2x** | 0.84 | **0.30** | 0.32 |
| `POST /v1/auth/login` | 10 | 32.12 | 35.14 | 0.9x* | 35.72 | 40.92 | 40.92 |
| `GET /v1/library/tracks?limit=50` | 25 | 60.29 | **5.79** | **10.4x** | 70.20 | **9.50** | 12.30 |
| `GET /v1/library/revision` | 25 | 3.65 | **1.34** | **2.7x** | 6.12 | **2.52** | 2.71 |
| `GET /v1/tracks/{id}/stream (Range 64K)` | 25 | 2.44 | **1.06** | **2.3x** | 2.84 | **2.64** | 2.85 |
| `GET /v1/images/{id}?size=md` | 25 | 1.95 | **0.56** | **3.5x** | 2.12 | **0.71** | 0.88 |
| `GET /v1/home` | 25 | 17.39 | **3.05** | **5.7x** | 25.16 | **3.77** | 5.79 |
| `GET /v1/mixes` | 25 | 26.59 | **22.68** | **1.2x** | 51.07 | **34.86** | 39.34 |
| `GET /v1/search?q=Horizon` | 25 | 497.12 | **15.20** | **32.7x** | 512.07 | **30.86** | 33.51 |
| `GET /share/card/{id}.png` | 10 | 1.83 | **1.01** | **1.8x** | 2.04 | **1.46** | 1.46 |

*\*`POST /v1/auth/login` is dominated by intentional `scrypt(N=16384, r=8, p=1)` password hashing work (within ~3 ms of Python's C/OpenSSL binding).*

## Process Memory (VmRSS / VmHWM vs Operational Limits)

| Role | Python Baseline | Rust Release (cold → warm / peak) | Limit | Headroom |
|---|---:|---:|---:|---:|
| `api` | `157.9 → 159.7 MiB` (peak `181.0 MiB`) | **`35.3 → 157.1 MiB`** (peak `157.1 MiB`) | `2048 MiB` (`2 GiB`) | **13.0x** |
| `downloader` | — | **`11.1 MiB`** (peak `11.1 MiB`) | `1024 MiB` (`1 GiB`) | **92.2x** |
| `indexer` | — | **`11.7 MiB`** (peak `11.7 MiB`) | `512 MiB` | **43.8x** |
| `replacement` | — | **`12.5 MiB`** (peak `12.5 MiB`, idle before GigaAM child) | `2000 MiB` | **160.0x** |

*Note: peak `api` RSS in Rust rises after `build_track_dtos` parallel chunking opens additional concurrent pool connections + cached statements (`35.3 MiB` baseline → `69.6 MiB` pre-optimization → `157.1 MiB` post-optimization), still `23.9 MiB` below Python's peak `181.0 MiB` and 13x below the `2 GiB` container limit.*

## Key Bugs & Optimizations Found During Stage 6 Benchmarking
1. **Image master AVIF decode bug (`kwhale-media/src/images.rs`):** Rust previously encoded cached masters as AVIF (`ravif`), which `image` crate cannot decode without system `libavif`/`dav1d` when resizing `?size=md`. Fixed by storing master rows in lossless WebP (`image-webp`), keeping resized variants in AVIF/WebP, and serving legacy Python-cached AVIF rows directly instead of HTTP `502`.
2. **Dead `lyrics_cache` lookup (`kwhale-api/src/serializers.rs`):** `build_track_dtos` queried a nonexistent `lyrics_cache` table (swallowing the error via `.unwrap_or_default()`, forcing `hasLyrics: false`). Fixed to read `tracks.has_lyrics` directly.
3. **Chunked parallel `build_track_dtos` (`kwhale-api/src/serializers.rs`):** Fetching `tracks WHERE id = ANY(...)` in parallel `<= 32`-row batches plus running 6 enrichment queries concurrently via `tokio::try_join!` eliminated a ~207 ms delayed-ACK stall seen on `>= 47`-row responses through rootless Podman `pasta` (`GET /v1/library/tracks?limit=50`: `230.7 ms → 5.79 ms`, **40x** faster; `GET /v1/search?q=Horizon`: `239.1 ms → 15.20 ms`, **15.7x** faster vs pre-opt / **32.7x** vs Python).
4. **RFC 7807 parity (`kwhale-api/src/lib.rs`, `middleware.rs`) & lenient query booleans (`extractors.rs`):** Fallback 404s now emit `application/problem+json`, all `problem+json` responses include `"instance"`, and query booleans (`?compat=1`, `?wait=1`, etc.) match FastAPI.
5. **`GET /admin/api/quality/overview` contract parity (`kwhale-api/src/routes/admin.rs`):** Restored exact Python/`admin.html` response schema (`days`, `library`, `downloaded`, `played`, `missingCount`, `failedCount`, `pendingCount`, `generatedAt`).
