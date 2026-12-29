# KWhale v3 Baseline Benchmarks (Python 3.12 / FastAPI baseline)

- **Date:** 2026-12-25 14:08 UTC
- **Commit:** `8cdfdcf`
- **Python:** `3.13.14`
- **Platform:** `Linux 7.2.7-200.fc44.x86_64 x86_64`
- **CPUs:** `12`
- **Dataset:** isolated `kwhale_test` — 500 tracks, 50 artists, 50 albums, 200 favorites, 20 playlists, 5,000 events, local WAV, cached cover PNG
- **Process memory (`api`):** VmRSS `157.9 MiB` → `159.7 MiB` (peak VmHWM `181.0 MiB`, pre-bench `157.9 MiB`)
- **Reproduction:** `cd kwhale-v3 && server/.venv/bin/python3 tests-blackbox/bench_baseline.py`

| Endpoint | Iterations | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|
| `GET /v1/health` | 25 | 0.82 | 0.84 | 0.99 |
| `POST /v1/auth/login` | 10 | 32.12 | 35.72 | 35.72 |
| `GET /v1/library/tracks?limit=50` | 25 | 60.29 | 70.20 | 76.26 |
| `GET /v1/library/revision` | 25 | 3.65 | 6.12 | 9.15 |
| `GET /v1/tracks/{id}/stream (Range 64K)` | 25 | 2.44 | 2.84 | 3.18 |
| `GET /v1/images/u125dde5de0c43ecf15d340d428a9b4f?size=md` | 25 | 1.95 | 2.12 | 2.29 |
| `GET /v1/home` | 25 | 17.39 | 25.16 | 25.94 |
| `GET /v1/mixes` | 25 | 26.59 | 51.07 | 58.09 |
| `GET /v1/search?q=Horizon` | 25 | 497.12 | 512.07 | 530.05 |
| `GET /share/card/{id}.png` | 10 | 1.83 | 2.04 | 2.04 |
