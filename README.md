<div align="center">

**English** | [Русский](README.ru.md)

<br/>

<img src="docs/images/cover.png" alt="KWhale Server — self-hosted music streaming" width="100%"/>

# KWhale Server

**A self-hosted music backend — your catalogue, your rules.**

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-edition%202024-DEA584.svg)](https://www.rust-lang.org/)
[![Axum](https://img.shields.io/badge/Axum-0.8-24292F.svg)](https://github.com/tokio-rs/axum)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791.svg)](https://www.postgresql.org/)
[![Release](https://img.shields.io/github/v/release/KWhale-Music/kwhale-server?include_prereleases)](https://github.com/KWhale-Music/kwhale-server/releases)
[![CI](https://github.com/KWhale-Music/kwhale-server/actions/workflows/ci.yml/badge.svg)](https://github.com/KWhale-Music/kwhale-server/actions/workflows/ci.yml)

</div>

A Rust (Axum 0.8) + PostgreSQL 16 (`pgvector`) backend for your music library: one clean
`/v1` API, catalogue, playlists, streaming, AI recommendations, sharing, an updated
`/admin` panel, an Essentia DSP sidecar, and the `kwhale` deployment CLI. Built for
self-hosted Docker deployments and independent of external SaaS.

Part of the **KWhale** family:
[kwhale-android](https://github.com/KWhale-Music/kwhale-android) ·
[kwhale-desktop](https://github.com/KWhale-Music/kwhale-desktop) ·
[kwhale-agent](https://github.com/KWhale-Music/kwhale-agent)

## Features

- **One clean `/v1` API** — strict client-compatible contract (OpenAPI, RFC 7807 `application/problem+json` errors): auth, catalogue, playlists, likes, events, library, downloads, mixes, sharing, scoring, and admin.
- **Catalogue and local library** — tracks, albums, artists, playlists, favorites, history, uploads, ISRC-based deduplication, and non-shrinking metadata/artist synthesis.
- **Streaming** — HTTP `Range` / `206`, Opus transcoding, LRU stream cache with full-body-only caching, per-chunk idle timeouts, and signed URLs stripped from logs.
- **AI recommendations** — taste model over playback events, 6 mood mixes (`morning`, `focus`, `evening_chill`, `party`, `night`, `drive`), Seeded Smart Shuffle (anchors the first 10 tracks to the chosen track with a smooth transition), prompt mixes (`/v1/mixes/prompt`), weekly fresh-release playlists, and configurable scoring profiles.
- **Sharing and embeds** — canonical 7-day links (`/share`, `/embed`) with server-rendered OpenGraph cards.
- **Admin panel (`/admin`)** — sources, invites, roles, quality scanning/backfill, the `wrong_metadata` contour (`bad_quality` alias) with Shazam/AcoustID fingerprinting, and an optional replacement pipeline (`slskd` + Vulkan GigaAM).
- **`kwhale` L2 CLI & GHCR delivery** — declarative `kwhale.toml`, `init`/`adopt`/`apply`/`doctor`, backup/restore, model management, and SemVer-versioned updates (`kwhale update` on `stable`/`beta` channels with SHA-256 verification and Android APK release sync).
- **Security** — scrypt with transparent rehash, JWT access + rotating refresh tokens, AES-GCM envelopes for source credentials, fail-fast secret validation, create-only seed admin, and GC/fsck that protects playlist-pinned data.
- **Built for self-hosting** — prebuilt GHCR images or source builds via `docker-compose.yml`, PostgreSQL 16 + `pgvector`, no external SaaS.

## Screenshots

<div align="center">
<img src="docs/images/screens-share.png" alt="Public share page" width="34%"/>
</div>

<br/>

<img src="docs/images/screens-admin.png" alt="Admin panel: sources and metadata priority" width="100%"/>

## Quick start

### Option A — Prebuilt GHCR images (recommended)

Download the `kwhale-linux-x86_64` CLI binary from [GitHub Releases](https://github.com/KWhale-Music/kwhale-server/releases) (and verify it against `SHA256SUMS`), or deploy directly with Docker Compose:

```bash
git clone https://github.com/KWhale-Music/kwhale-server.git
cd kwhale-server

cp .env.example .env
# generate secrets and put them into .env:
#   JWT_SECRET=$(openssl rand -hex 32)
#   POSTGRES_PASSWORD=$(openssl rand -hex 16)
#   ACCOUNTS_ENC_KEY=$(openssl rand -hex 32)
#   SEED_PASSWORD=<a strong password for the first admin>

KWHALE_IMAGE_TAG=beta docker compose pull
KWHALE_IMAGE_TAG=beta docker compose up -d

# Health check: http://127.0.0.1:19001/v1/health
# Admin panel:  http://127.0.0.1:19001/admin
```

With the `kwhale` CLI you can manage the full lifecycle and SemVer updates:

```bash
kwhale init --dir /opt/kwhale      # interactive wizard -> kwhale.toml
kwhale apply --dir /opt/kwhale     # render .env (0600), compose, systemd units
kwhale up --dir /opt/kwhale
kwhale doctor --dir /opt/kwhale
kwhale update --check --channel beta
kwhale update --channel beta
```

### Option B — Build from source

```bash
git clone https://github.com/KWhale-Music/kwhale-server.git
cd kwhale-server
cp .env.example .env
# fill in secrets in .env (chmod 600 .env)

docker compose up -d --build
```

### Tests

Tests always run against the isolated `kwhale_test` database (never the production database):

```bash
cd server-rs
KWHALE_TEST_DATABASE_URL=postgresql://kwhale:kwhale@127.0.0.1:5433/kwhale_test \
  cargo test --workspace -- --test-threads=1
```

Black-box HTTP + DB contract tests live in `tests-blackbox/` and can be run against both the Rust server and the legacy Python oracle.

## Configuration

Everything is configured through environment variables (see `.env.example`) or `kwhale.toml` when using the CLI:

| Variable | Purpose |
|---|---|
| `KWHALE_IMAGE_TAG` | GHCR image tag (`beta`, `latest`, or pinned e.g. `v3.0.0-beta.2`) |
| `KWHALE_CONTAINER_USER` | Container `UID:GID` (default `10001:10001`; use `0:0` for mixed host `./data` ownership) |
| `DATABASE_URL` | PostgreSQL DSN |
| `POSTGRES_PASSWORD` | PostgreSQL password; generate a random one |
| `JWT_SECRET` | Access-token signing secret (`openssl rand -hex 32`); changing it invalidates all sessions |
| `ACCOUNTS_ENC_KEY` | AES-GCM key for source credentials (`openssl rand -hex 32`); changing it makes existing accounts unreadable |
| `SEED_USERNAME` / `SEED_PASSWORD` / `SEED_EMAIL` | Bootstrap admin (create-only, never overwrites) |
| `WEBUI_DIR` / `CONNECTORS_DIR` | Runtime paths for static web UI overrides and drop-in JSON-RPC connectors |
| `GIGA_EMBEDDINGS_URL` | External embeddings endpoint for semantic indexing and prompt mixes |
| `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL` | Optional LLM API for tagging and prompt mixes (defaults to `deepseek-chat`) |
| `ACOUSTID_CLIENT` | Optional AcoustID client key for audio fingerprint lookup in `wrong_metadata` |
| `STREAM_CACHE_MAX_MB` / `STREAM_CACHE_TTL_HOURS` | Stream cache budget |
| `PROXY_ENABLED`, `SOURCE_PROXY_DEFAULT`, `VPN_PROXY`, `SHAZAM_PROXY` | Optional per-source proxy routing |

## Connectors

The public server **does not ship ready-made connectors** to third-party music services:
those integrate with external APIs under each service's terms.

- **Core contract & registry:** `server-rs/crates/kwhale-connectors/`
- **Local compiled overlay (gitignored):** `server-rs/crates/kwhale-connectors-local/` (built with `LOCAL_CONNECTORS=1`)
- **Drop-in runtime plugins:** external JSON-RPC connectors placed in `CONNECTORS_DIR` (`./data/connectors.d`) — add or replace a connector and restart the server without recompiling.

For writing a connector, see the
[`kwhale-connectors`](https://github.com/KWhale-Music/kwhale-agent/tree/main/skills/kwhale-connectors)
skill in KWhale Agent. Use third-party APIs in accordance with their terms; the authors
take no responsibility for misuse.

## Architecture

```
server-rs/
├── crates/
│   ├── kwhale-core/              # config, normalization, ISRC dedup, search ranking, shared types
│   ├── kwhale-db/                # sqlx pool + schema loader (embeds server/app/schema.sql)
│   ├── kwhale-connectors/        # Connector trait, registry, HttpCore, DASH, external JSON-RPC loader
│   ├── kwhale-connectors-local/  # gitignored local source overlay (private builds only)
│   ├── kwhale-media/             # streaming, Opus transcode, downloader, GC, images, share cards, repair
│   ├── kwhale-rec/               # indexer, scoring, mood/prompt mixes, Smart Shuffle, weekly releases
│   ├── kwhale-replacement/       # replacement v3 pipeline, wrong_metadata contour, slskd, GigaAM FFI
│   ├── kwhale-api/               # Axum 0.8 routers (/v1, /admin, /share, /embed), RFC 7807 errors
│   ├── kwhale-server/            # multi-role binary (api, indexer, downloader, replacement, cli jobs)
│   └── kwhale-cli/               # `kwhale` L2 deployment, DR, models & SemVer updater CLI
├── dsp/                          # Essentia DSP sidecar container (kwhale_dsp.py)
├── scripts/kwhale-shazam         # Shazam recognition helper for wrong_metadata
└── docs/adr/                     # Architecture Decision Records
tests-blackbox/                   # Black-box HTTP + DB contract test suite
server/                           # Frozen legacy Python oracle (owns shared server/app/schema.sql)
CHANGELOG.md                      # Release notes
```

## Status

**Rust v3 Beta (`v3.0.0-beta.2`)** — running in production on a live multi-user library;
SemVer releases are published to GitHub Releases with prebuilt GHCR images (`:beta` / `:latest`)
and `kwhale-linux-x86_64` binaries. Migrations in `server/app/schema.sql` evolve additively.

## License

[AGPL-3.0](LICENSE) — you can run, modify and share the server, but if you offer it as a
network service, you must share your modifications under the same license.

Fonts are excluded: **Roboto** (Apache-2.0) and **DejaVu Sans** (Bitstream Vera / DejaVu)
remain under their own licenses and are not covered by the AGPL.
