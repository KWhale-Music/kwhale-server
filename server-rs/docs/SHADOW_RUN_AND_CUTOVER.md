# Multi-Day Shadow Run & Production Cutover Runbook

> **Status:** Ready for user-approved execution. Do **NOT** execute production cutover, modify `release/`, run `repair` on the live `kwhale` database, or delete Python `server/` code without explicit operator consent.

## 1. Prerequisites
- All Stage 0–6 pre-shadow acceptance gates green (`cargo fmt`, `clippy -D warnings`, workspace unit + integration tests, `tests-blackbox/` + `test_bb_edge_cases.py`, `run_differential.py`, `benchmarks-comparison.md`, public mirror export check).
- Verified restorable PostgreSQL dump from the production stack created via `./kwhale backup`.

## 2. Create Isolated `kwhale_shadow` Database
Never point the shadow Rust stack at the live `kwhale` database.

```bash
# 1. Take and verify a fresh production dump
./kwhale backup backups/pre-shadow.dump

# 2. Restore into a separate database `kwhale_shadow` inside Postgres
docker compose exec -T postgres psql -U kwhale -d postgres -v ON_ERROR_STOP=1 \
  -c "DROP DATABASE IF EXISTS kwhale_shadow;" \
  -c "CREATE DATABASE kwhale_shadow OWNER kwhale;"

pg_restore -f - backups/pre-shadow.dump \
  | sed "s/SELECT pg_catalog.set_config('search_path', '', false);/SELECT pg_catalog.set_config('search_path', 'public, pg_catalog', false);/" \
  | docker compose exec -T postgres psql -U kwhale -d kwhale_shadow -v ON_ERROR_STOP=1 -q
```

## 3. Start Parallel Rust Shadow Stack (`127.0.0.1:19002`)
Use `server-rs/docker-compose.rust.yml` with distinct project name (`kwhale-rust`), distinct port (`19002`), and **read-only** `data/music` mount during read-only shadow comparison:

```bash
cd kwhale-v3
LOCAL_CONNECTORS=1 \
RUST_API_PORT=19002 \
RUST_POSTGRES_PORT=5434 \
POSTGRES_DB=kwhale_shadow \
REPLACEMENT_MODE=shadow \
docker compose -f server-rs/docker-compose.rust.yml up -d --build
```

Verify health:

```bash
curl -fsS http://127.0.0.1:19002/v1/health
docker compose -f server-rs/docker-compose.rust.yml ps
```

## 4. Read-Only Traffic Shadowing (Optional Reverse-Proxy Mirror)
In your user-managed Caddy/Nginx proxy, mirror safe `GET`/`HEAD` requests asynchronously to `127.0.0.1:19002` while keeping Python (`127.0.0.1:19001`) authoritative for all user traffic:

```nginx
# Example Nginx mirror location (inside the authoritative server block)
location /v1/ {
    mirror /_kwhale_shadow;
    mirror_request_body off;
    proxy_pass http://127.0.0.1:19001;
}

location = /_kwhale_shadow {
    internal;
    if ($request_method !~ ^(GET|HEAD)$) { return 204; }
    proxy_pass http://127.0.0.1:19002$request_uri;
    proxy_pass_request_body off;
    proxy_set_header Content-Length "";
    proxy_connect_timeout 500ms;
    proxy_read_timeout 5s;
}
```

Monitor for **at least 48–72 hours**:
- `5xx` error rate on Rust (`0` expected).
- `WARN`/`ERROR` log lines in `docker compose -f server-rs/docker-compose.rust.yml logs api downloader indexer replacement`.
- Memory RSS stability (`api <= 2 GiB`, `downloader <= 1 GiB`, `replacement <= 2 GiB`) via `docker stats`.
- Representative mutation replay against `kwhale_shadow`: login/refresh, likes, playlists CRUD, uploads, search, share/embed, and `replacement` shadow jobs.
- Dry-run check of Q9 repair:
  ```bash
  docker compose -f server-rs/docker-compose.rust.yml exec -T api \
    kwhale-server repair --merge-isrc --enrich-metadata --dry-run
  ```

## 5. Production Cutover Checklist (STOP — Requires Explicit Operator Approval)
1. Confirm multi-day shadow metrics are clean (`0` unexplained `5xx`, RSS flat, `0` schema errors).
2. Take verified backup: `./kwhale backup backups/pre-cutover.dump`.
3. Stop Python `api`, `downloader`, `indexer`, `replacement` (keep `postgres` and `pgdata` untouched!).
4. Start Rust `api`, `downloader`, `indexer`, `dsp` (+ optional `replacement` / `slskd`) against production DB with the **same** `JWT_SECRET`, `ACCOUNTS_ENC_KEY`, `MUSIC_DIR`, and `.env` (`0600`).
5. Confirm `GET /v1/health`, `GET /v1/me` (existing client JWT works without logout), stream Range `206`, share card PNG, and reverse-proxy network attachment (`caddy` ↔ `<project>_default`).
6. Run `kwhale doctor` and confirm all checks pass.
7. Only after explicit confirmation, run `kwhale-server repair --merge-isrc --enrich-metadata` (with `--dry-run` reviewed first).

## 6. Instant Rollback Procedure
Because the database schema, `JWT_SECRET`, `ACCOUNTS_ENC_KEY`, `scrypt$` hashes, and `MUSIC_DIR` layout remain 100% compatible:
1. Stop Rust containers (`docker compose -f server-rs/docker-compose.rust.yml down` — **never** pass `-v`!).
2. Start Python containers (`docker compose up -d`).
3. Verify `curl -fsS http://127.0.0.1:19001/v1/health`.
4. If any database mutation must be reverted, use `./kwhale restore backups/pre-cutover.dump` (never `pg_restore --clean` over live DB).
