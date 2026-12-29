# ADR 004: Strengthened ISRC Lookup, Featured-Artist Extraction, and Metadata Synthesis

- **Status:** Accepted
- **Date:** 2026-12-25

## Context
Production usage exposed three concrete metadata defects in the Python upsert/merge pipeline:
1. **Duplicate tracks under different `track_id`s even with ISRC:** `_upsert_track` only checks `meta.isrc` of the single winning source (ignoring ISRCs on sibling sources), inserts `canonical.isrc` instead of `best_isrc`, and never checks existing `(connector, external_id)` mappings before creating a new row. `merge_duplicates` ignores `isrc` completely and demands exact artist-set equality.
2. **Dropped `feat` participants:** `_canonical_meta` takes `artists` from the highest-priority source (e.g. a catalog that stores guests inside `title` as `(feat. X)`), without running `extract_featured_artists(title)`. Later searches overwrite `tracks.artists` with only the current wave rather than merging all stored `track_source_metadata`.
3. **Incomplete canonical synthesis:** secondary sources only fill `duration/isrc/cover/year/album/explicit`, leaving `genre`, `track_number`, `track_total`, `disc_number`, and `disc_total` empty; `has_local=true` freezes even incomplete metadata forever.

## Decision
Without altering the frozen PostgreSQL schema or `/v1` wire contract:
1. **Upsert lookup order:**
   1. Existing `(connector, external_id)` in `track_sources`.
   2. Any valid `isrc` present on **any** member of the deduplicated source group (checked against `tracks.isrc` and `track_source_metadata.isrc`, with the existing `<=35s` preview vs `>=65s` full-track guard).
   3. `identity_hash` + `same_recording` (compatibility + duration tolerance).
2. **Full field-by-field synthesis across all `track_source_metadata` rows:**
   - Merge structured `artists[]` plus `extract_featured_artists(title)` from every source; never shrink an established multi-artist participant list down to a single artist; pick the highest-quality display spelling (Cyrillic / mixed-case over Latin transliteration / ALL CAPS) per canonical identity key.
   - Select canonical `isrc` by majority vote broken by `source_metadata_priority`.
   - Backfill missing `album`, `year`, `genre`, `track_number`, `track_total`, `disc_number`, `disc_total`, `cover_url`, and `explicit` using `source_metadata_priority`.
3. **Non-destructive enrichment for downloaded tracks (`has_local=true`):**
   - Never overwrite complete local/manual fields or change `track_id`, but allow backfilling empty fields and appending missing `feat` participants (with deferred re-tagging).
4. **Explicit repair command:**
   - Provide `kwhale-server repair --merge-isrc --enrich-metadata [--dry-run]` to consolidate existing ISRC duplicates (supporting compatible artist subsets) and enrich legacy rows — executed only manually after a verified DB backup.

## Consequences
- Every rule must preserve byte-for-byte parity with SQL `public.artist_norm*` and existing `identity_hash` values.
- Behavioral gains and upsert performance impact must be verified by unit/golden tests (including mixed `feat`-in-title + ISRC-duplicate fixtures) and before/after benchmarks on an isolated DB copy before cutover.
