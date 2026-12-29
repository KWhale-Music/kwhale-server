# ADR 005: `kwhale` L2 Deployment CLI, `kwhale.toml`, External Boundaries, and DR Invariants

- **Status:** Accepted
- **Date:** 2026-12-25

## Context
Current deployment relies on a bash wrapper (`release/kwhale`), manual `.env` editing, and several shell/Python scripts (`deploy_prod.sh`, `autodeploy.sh`, `sync_slskd_share.py`). The user wants a single Rust CLI that performs idempotent one-time setup and lifecycle management on Ubuntu 22.04/24.04 and Debian 12 via `kwhale.toml`, while keeping third-party HTTP/API infrastructure outside KWhale's own managed services.

## Decision
1. **Single source of truth (`kwhale.toml`):**
   - `kwhale init` — short interactive wizard collecting only essentials (access mode/public URL, admin email/password, optional external URLs/proxies/replacement toggle); auto-generates cryptographic secrets (`JWT_SECRET`, `ACCOUNTS_ENC_KEY`, `POSTGRES_PASSWORD`, `SLSKD_API_KEY`).
   - `kwhale adopt` — non-destructively imports an existing `.env` / `data/` installation into `kwhale.toml` without overwriting secrets or data.
   - `kwhale apply` / `render` (with `--dry-run` and package-install confirmation) — ensures Docker or Podman is installed, writes `.env` (`chmod 0600`), compose files, `slskd.yml`, directory layout/permissions, and `systemd` timers (`backup`, `health`, `update`, `sync-slskd-share`).
2. **Strict boundary for external HTTP/API services:**
   - KWhale CLI manages **only** KWhale's own stack (`kwhale-server`, `kwhale-dsp`, optional `replacement`), `postgres` (with `pgvector`), and local GigaAM model artifacts.
   - External services consumed over HTTP/API — **Caddy/TLS**, **`GIGA_EMBEDDINGS_URL`** server, proxies (**`sing-box`**, 3x-ui, hiddify), **DeepSeek LLM**, and external **`slskd`** — remain user-managed. `init`/`apply` write ready-to-copy config snippets and step-by-step instructions under `generated/external/`, and `kwhale doctor` verifies reachability, TLS/SNI hints, and Docker network attachments.
3. **Hardware detection and model management (`kwhale models list|fetch|verify|path|prune`):**
   - Detect GPU (`/dev/dri/renderD*`), kernel/DRM version (selecting Mesa 22.04 profile for legacy GPUs/kernels vs modern Mesa), CPU `avx_vnni` flag (never selecting broken int8 MLAS without `avx_vnni`), and host RAM.
   - Lazy HTTP Range-resumable download with SHA-256 verification, configurable `mirror_url`, and `--offline` / `--from-dir` mode.
4. **Hard Disaster Recovery invariants:**
   - `down` never passes `-v`; `uninstall` never deletes data without explicit `--purge-data`.
   - `backup` writes to a temporary file, enforces size `>= 1 MiB`, validates `pg_restore -l` TOC contains `TABLE DATA` for `tracks`, `users`, `playlists`, and `favorites`, then atomically renames.
   - `restore` never runs `pg_restore --clean` over the live DB: takes a safety backup, restores into staging `kwhale_restore` with `search_path` rewrite (`''` → `'public, pg_catalog'`) and `ON_ERROR_STOP=1`, prints row counts, terminates sessions, atomically swaps databases via `ALTER DATABASE ... RENAME`, restarts services, and verifies reverse-proxy network attachment if configured.

## Consequences
- Keeps KWhale's CLI lean, auditable, and strictly scoped to KWhale-owned components while still delivering a turnkey "fill in basics, follow generated snippet, run `doctor`" experience.
- Preserves full compatibility with existing `.env` keys and safe Postgres backup/restore runbooks.
