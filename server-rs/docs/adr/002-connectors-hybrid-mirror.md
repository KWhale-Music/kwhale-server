# ADR 002: Hybrid Connector Architecture and Public Mirror Isolation

- **Status:** Accepted
- **Date:** 2026-12-25

## Context
The Python server keeps concrete source adapters inside a gitignored overlay (`server/app/connectors_local/`) loaded lazily at runtime, while the public mirror ships only the abstract contract (`app/connectors/`). In compiled Rust, dynamic Python-style imports are unavailable, yet operators still need:
1. Fast in-process execution for the core adapters (zero IPC overhead on streaming/decryption).
2. Ability to add a new connector or override/disable an existing one quickly without touching registry boilerplate — ideally by dropping a file and restarting the server.
3. Clean automated export to the public mirror with zero private crate references.

## Decision
Adopt a **hybrid two-tier connector model** behind the public `Connector` trait and `ConnectorRegistry` in `kwhale-connectors`:

1. **Compiled private crate (`server-rs/crates/kwhale-connectors-local/`, gitignored):**
   - Optional Cargo feature `local-connectors` on `kwhale-server`, fenced with explicit `# local-connectors-begin` / `# local-connectors-end` markers in `crates/kwhale-server/Cargo.toml`.
   - Uses `build.rs` / `inventory::submit!` so adding or removing a source file inside the private crate registers it automatically without editing a central list.
   - `scripts/export_public_mirror.py` excludes `kwhale-connectors-local` and `Cargo.lock`, strips the marker blocks, and verifies hygiene before publishing. Combined with `members = ["crates/*"]`, the exported public workspace builds cleanly with default features.
   - Any compiled-in connector can be disabled at runtime via config (`connectors.disabled`) or `/admin`.

2. **Runtime drop-in plugins (`connectors.d/*.toml`):**
   - On startup, `kwhale-server` scans `connectors.d/` for TOML manifests pointing to an external executable (Rust, Python, Go, shell, etc.) speaking a small JSON protocol over stdio or localhost HTTP.
   - Supported methods mirror `Connector`: `search`, `search_albums`, `search_artists`, `album_tracks`, `artist_albums`, `artist_top_tracks`, `resolve_stream`, `download`, `connect`, `check_account`.
   - A manifest with the same `name` as a built-in connector **overrides** it after a simple restart — enabling rapid hotfixes or brand-new connectors without recompiling `kwhale-server`.

## Consequences
- Core streaming connectors stay zero-overhead in-process with shared `reqwest` pools, SOCKS routing, and per-host `governor` rate limits.
- Public mirror users and CI get a complete compiling server plus a clear `connectors.d/` plugin contract.
- Requires keeping `export_public_mirror.py` marker handling covered by CI export-and-check verification.
