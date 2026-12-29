# `kwhale-dsp` Sidecar (ADR 003)

Minimal Python worker dedicated solely to Essentia C++ acoustic feature extraction (`kind = 'dsp'`, `model_version = 'essentia-2.1b6-v2'`).

## Contract
- **Reads:** Postgres `index_jobs` (`status = 'pending' AND kind = 'dsp' AND model_version = 'essentia-2.1b6-v2'`, claimed via `FOR UPDATE SKIP LOCKED`), `track_sources` (`connector = 'local' AND available`), and audio files under `MUSIC_DIR`.
- **Writes:** `track_features` (preserving blended `energy`/`valence` when `semantic_energy`/`semantic_valence` are already set) and enqueues `audio` (`dsp-zscore-v2`) + `tags` (`tags-v1`, unless `tags_source = 'llm'`).
- **Environment:** `DATABASE_URL` (required), `MUSIC_DIR` (default `/music`).
- **Health:** touches `/tmp/kwhale-dsp.alive` on each poll cycle.
- **Isolation:** runs Essentia inside a single-worker `ProcessPoolExecutor` so native decoder crashes never kill the supervisor loop. `.opus` files are decoded through `ffmpeg` first.
- All other indexing stages (`tags`, `audio`, `text`) run natively in Rust via `kwhale-server indexer`.
