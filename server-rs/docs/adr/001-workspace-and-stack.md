# ADR 001: Rust Workspace Structure, Core Stack, and `unsafe` Policy

- **Status:** Accepted
- **Date:** 2026-12-25

## Context
KWhale v3's server backend (`server/`, Python 3.12 / FastAPI) serves public `/v1`, `/share`, `/embed`, `/admin`, and `/ext` HTTP APIs plus background workers (`downloader`, `indexer`, `replacement`) backed by PostgreSQL 16 (`pgvector`). We are rewriting it in Rust inside the same repository (`server-rs/`) while keeping the Python server as an oracle until cutover.

Key operational priorities:
- Minimal runtime artifacts, dependencies, and RAM usage.
- Zero required C/C++ development headers on developer/CI hosts (no `openssl-sys`, `native-tls`, `libavif-dev`, `libwebp-dev`, or `clang`).
- Production-ready observability, graceful shutdown, fail-fast config validation, and strict type safety.

## Decision
1. **Single Cargo workspace (`server-rs/`, Rust Edition 2024, `AGPL-3.0-or-later`)** using glob member discovery (`members = ["crates/*"]`) so optional/private crates can be excluded cleanly from the public mirror.
2. **Two binaries + one narrow Python sidecar:**
   - `kwhale-server` — multi-role binary (`api`, `downloader`, `indexer`, `replacement`, `gigaam-encode`, `repair`, `transcode`, `quality`, `eval-rec`).
   - `kwhale` — standalone L2 deployment and operations CLI (`kwhale-cli`).
   - `kwhale-dsp` — minimal Python container strictly for Essentia DSP feature extraction (`kind='dsp'`).
3. **Pure-Rust core stack (added incrementally per stage):**
   - Runtime/HTTP: `tokio`, `axum 0.8`, `tower-http`, `reqwest` (`rustls-tls`, `socks`).
   - DB: `sqlx 0.9` (`runtime-tokio`, `tls-rustls-ring`, `postgres`, `pgvector`) with explicit transactions and `QueryBuilder`.
   - Rate limiting/state: `governor`, `arc-swap`.
   - Crypto/auth: `jsonwebtoken`, `scrypt`, `aes-gcm`, `hmac`, `sha2`, `sha1`.
   - Media/images/SSR: `lofty` + `id3` (for MP3 `SYLT`), `realfft`, `fast_image_resize`, `ravif`, `image-webp`, `tiny-skia`, `ab_glyph`, `rust-embed`, `askama`, `zip`.
   - CLI/observability: `clap`, `toml`, `thiserror`, `anyhow`, `tracing`, `tracing-subscriber`.
4. **`unsafe` policy:** `#![deny(unsafe_code)]` at workspace level. The sole permitted exception is `kwhale-replacement::gigaam_ffi`, which wraps the C ABI of `libtranscribe.so` in safe Rust abstractions with explicit pointer checks and `Drop`.

## Consequences
- Compiling on minimal Linux hosts and CI requires only `rustc`, `cargo`, and standard linker tooling.
- Pure-Rust AVIF (`ravif`) encodes slower than native `libavif`, which is acceptable because cover variants are cached in PostgreSQL (`image_variants`) with `immutable` HTTP caching; can be revisited behind a feature flag if benchmarks show a bottleneck.
- Shared release profile (`lto = "thin"`, `codegen-units = 1`, `strip = "symbols"`) keeps binaries compact and fast.
