# Changelog

All notable changes to KWhale Server are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.0.0-beta.2] - 2026-12-29

### Changed
- Synchronized workspace, server binary, and `kwhale` CLI versions to `3.0.0-beta.2`.
- Rewrote `README.md`, `README.ru.md`, and `.env.example` for the Rust v3 architecture, prebuilt GHCR images, `kwhale` CLI workflows, and updated environment variables.
- Updated `docs/RECOMMENDATIONS.md` and `docs/KWHALE_V1_SPEC.md` to document the `drive` («В дорогу») mood, Seeded Smart Shuffle, and the `wrong_metadata` contour (`bad_quality` compatibility alias).
- Exported `CHANGELOG.md` in the public mirror pipeline.

### Fixed
- Updated `tests-blackbox/test_bb_catalog_library.py` to accept both `wrong_metadata` and legacy `wrong_version` job kinds across Rust v3 and the Python oracle.

## [3.0.0-beta.1] - 2026-12-29

### Added
- Production **Rust v3** backend (`server-rs/` — 10-crate workspace on Rust Edition 2024, Axum 0.8, `sqlx`, `pgvector`) alongside the frozen Python `server/` oracle and shared `server/app/schema.sql`.
- Essentia DSP sidecar (`server-rs/dsp/`) and `server-rs/scripts/kwhale-shazam` recognition helper.
- `kwhale` L2 deployment and operations CLI (`init`, `adopt`, `apply`, `render`, `doctor`, `up`/`down`/`restart`/`status`/`logs`/`health`, `migrate`, `backup`/`restore`, `models`, `update` with SemVer `stable`/`beta` channels, SHA-256 verification, and Android APK release sync).
- Prebuilt GHCR container images (`kwhale-server`, `kwhale-dsp`, `kwhale-replacement`) and automated GitHub Releases workflow.
- Recommendations: added `mood:drive` («В дорогу») preset/mix (6 mood mixes total) and Seeded Smart Shuffle (anchors the first 10 tracks to the chosen seed with a smooth transition across tracks 11–18).
- Metadata & replacement: `wrong_metadata` contour (`bad_quality` alias preserved) with Shazam and upgraded AcoustID fingerprinting, ISRC-based deduplication, and non-shrinking artist synthesis.
- External drop-in JSON-RPC connector support via `CONNECTORS_DIR` (`./data/connectors.d`).

### Fixed
- Completed full audit remediation across streaming (`Range`/206, idle chunk timeouts, LRU cache touch), downloader recovery/verification, maintenance and GC retention, recommendation scoring/filters/indexer queues, connector throttling/error propagation/proxy routing, replacement transactions and self-heal locking, UTF-8 safe slicing, and CLI backup/restore hardening.
