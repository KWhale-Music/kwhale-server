"""GC: ephemeral tracks TTL + unlike-grace file removal.

Runs in one daily cycle (same scheduler as ICM keepalive):
  1. ephemeral: tracks with no favorites, no local file, last_seen older
     than EPHEMERAL_TTL_DAYS -> DELETE (cascades track_sources)
     Also pinned: tracks of liked albums (library cards stay playable)
  2. unlike-grace: local sources with pending_delete_since older than
     UNLIKE_GRACE_DAYS and zero favorites -> delete file from disk + row
  3. search_cache: expired rows

Liked albums/artists (favorite_albums / favorite_artists) and the entities
reachable from liked tracks are pinned from the entity sweeps too.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import sqlalchemy

from .. import db
from ..config import settings

log = logging.getLogger("kwhale.gc")

_GC_BATCH_SIZE = 500
_GC_STATEMENT_TIMEOUT_MS = 120_000

# a track belongs to a liked album (normalized album title + element-wise artist)
TRACK_IN_LIKED_ALBUM_SQL = """
    EXISTS (
        SELECT 1 FROM favorite_albums fa
        JOIN albums a ON a.id = fa.album_id
        JOIN artists ar ON ar.id = a.artist_id
        WHERE t.album IS NOT NULL
          AND lower(regexp_replace(t.album, '\\s+', '', 'g'))
              = lower(regexp_replace(a.title, '\\s+', '', 'g'))
          AND EXISTS (
              SELECT 1 FROM unnest(t.artists) AS an
              WHERE artist_matches(an, ar.name)
          )
    )
"""

# an artist name participates in a liked track (element-wise)
ARTIST_IN_LIKED_TRACK_SQL = """
    EXISTS (
        SELECT 1 FROM favorites f
        JOIN tracks t ON t.id = f.track_id
        WHERE EXISTS (
            SELECT 1 FROM unnest(t.artists) AS an
            WHERE artist_matches(an, ar.name)
        )
    )
"""

# a track belongs to a liked artist (its persisted discography is pinned too)
TRACK_IN_LIKED_ARTIST_SQL = """
    EXISTS (
        SELECT 1 FROM favorite_artists far
        JOIN artists ar ON ar.id = far.artist_id
        WHERE EXISTS (
            SELECT 1 FROM unnest(t.artists) AS an
            WHERE artist_matches(an, ar.name)
        )
    )
"""


async def _delete_in_batches(sql: str, params: dict[str, Any] | None = None) -> int:
    """Delete matching rows in bounded transactions to avoid statement timeouts and long locks."""
    total = 0
    payload: dict[str, Any] = {**(params or {}), "batch": _GC_BATCH_SIZE}
    while True:
        async with db.batch() as conn:
            if settings.db_statement_timeout_ms > 0:
                timeout_ms = max(settings.db_statement_timeout_ms, _GC_STATEMENT_TIMEOUT_MS)
                await conn.execute(
                    sqlalchemy.text(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
                )
            rows = await db.execute_returning(sql, payload)
        if not rows:
            return total
        total += len(rows)
        if len(rows) < _GC_BATCH_SIZE:
            return total


async def purge_search_cache() -> int:
    """Drop expired connector responses; safe to call far more often than GC."""
    rows = await db.execute_returning(
        "DELETE FROM search_cache WHERE expires_at < NOW() RETURNING cache_key",
    )
    return len(rows)


async def run_gc() -> dict[str, int]:
    stats = {
        "tracks_deleted": 0,
        "files_deleted": 0,
        "cache_deleted": 0,
        "images_deleted": 0,
    }

    # 1. unlike-grace: files first (rows reference them)
    expired_files = await db.fetch_all(
        """
        SELECT s.id, s.track_id, s.file_path
        FROM track_sources s
        WHERE s.connector = 'local'
          AND s.permanent = FALSE
          AND s.pending_delete_since IS NOT NULL
          AND s.pending_delete_since < NOW() - make_interval(days => :grace)
          AND NOT EXISTS (
              SELECT 1 FROM favorites f WHERE f.track_id = s.track_id
          )
          AND NOT EXISTS (
              SELECT 1 FROM playlist_tracks pt WHERE pt.track_id = s.track_id
          )
          AND NOT EXISTS (
              SELECT 1 FROM embed_widget_tracks ewt
              JOIN embed_widgets ew ON ew.id = ewt.widget_id
              WHERE ew.active AND ewt.track_id = s.track_id
          )
        """,
        {"grace": settings.unlike_grace_days},
    )
    for row in expired_files:
        if row["file_path"]:
            p = Path(row["file_path"])
            if p.is_file():
                try:
                    p.unlink()
                    stats["files_deleted"] += 1
                except OSError as e:
                    log.warning("file delete %s: %s", p, e)
        if row.get("track_id") is not None:
            from . import transcode

            transcode.cleanup_track_transcodes(int(row["track_id"]))
        await db.execute("DELETE FROM track_sources WHERE id = :i", {"i": row["id"]})

    # 2. ephemeral tracks (favorites, liked albums, playlists, and active embeds pin their tracks)
    stats["tracks_deleted"] = await _delete_in_batches(
        f"""
        WITH victims AS (
            SELECT t.id
            FROM tracks t
            WHERE t.last_seen_at < NOW() - make_interval(days => :ttl)
              AND NOT EXISTS (SELECT 1 FROM favorites f WHERE f.track_id = t.id)
              AND NOT EXISTS (SELECT 1 FROM playlist_tracks pt WHERE pt.track_id = t.id)
              AND NOT EXISTS (
                  SELECT 1 FROM embed_widget_tracks ewt
                  JOIN embed_widgets ew ON ew.id = ewt.widget_id
                  WHERE ew.active AND ewt.track_id = t.id
              )
              AND NOT EXISTS (SELECT 1 FROM download_jobs dj
                              WHERE dj.track_id = t.id AND dj.status IN ('pending', 'running'))
              AND NOT EXISTS (SELECT 1 FROM track_sources s
                              WHERE s.track_id = t.id AND s.connector = 'local')
              AND NOT {TRACK_IN_LIKED_ALBUM_SQL}
              AND NOT {TRACK_IN_LIKED_ARTIST_SQL}
            LIMIT :batch
        )
        DELETE FROM tracks t
        USING victims v
        WHERE t.id = v.id
        RETURNING t.id
        """,
        {"ttl": settings.ephemeral_ttl_days},
    )

    # 3. ephemeral albums: keep if liked, if the artist is liked, pinned by an
    #    active embed widget, if a local track matches, or if a liked track's album matches
    stats["albums_deleted"] = await _delete_in_batches(
        """
        WITH victims AS (
            SELECT a.id
            FROM albums a
            WHERE a.last_seen_at < NOW() - make_interval(days => :ttl)
              AND NOT EXISTS (SELECT 1 FROM favorite_albums fa WHERE fa.album_id = a.id)
              AND NOT EXISTS (
                  SELECT 1
                  FROM favorite_artists far
                  JOIN artists liked ON liked.id = far.artist_id
                  JOIN artists aar ON aar.id = a.artist_id
                  WHERE public.artist_matches(aar.name, liked.name)
              )
              AND NOT EXISTS (
                  SELECT 1 FROM embed_widgets ew
                  WHERE ew.active
                    AND ((ew.kind = 'album' AND ew.entity_id = a.id)
                         OR (ew.kind = 'artist' AND ew.entity_id = a.artist_id))
              )
              AND NOT EXISTS (
                  SELECT 1 FROM tracks t
                  JOIN track_sources s ON s.track_id = t.id AND s.connector = 'local'
                  WHERE lower(regexp_replace(t.album, '\\s+', '', 'g'))
                      = lower(regexp_replace(a.title, '\\s+', '', 'g'))
              )
              AND NOT EXISTS (
                  SELECT 1 FROM favorites f
                  JOIN tracks t ON t.id = f.track_id
                  WHERE t.album IS NOT NULL
                    AND lower(regexp_replace(t.album, '\\s+', '', 'g'))
                        = lower(regexp_replace(a.title, '\\s+', '', 'g'))
                    AND EXISTS (
                        SELECT 1 FROM unnest(t.artists) AS an
                        JOIN artists ar2 ON ar2.id = a.artist_id
                        WHERE artist_matches(an, ar2.name)
                    )
              )
            LIMIT :batch
        )
        DELETE FROM albums a
        USING victims v
        WHERE a.id = v.id
        RETURNING a.id
        """,
        {"ttl": settings.ephemeral_ttl_days},
    )

    # 4. ephemeral artists (no albums left after the album sweep; liked artists,
    #    active artist embeds, and artists of liked tracks are pinned).
    #    Precompute liked-artist norms once per batch so Postgres hash-probes instead of
    #    running artist_tokens() per artist x favorite track.
    stats["artists_deleted"] = await _delete_in_batches(
        """
        WITH liked_artist_norms AS (
            SELECT DISTINCT norm
            FROM (
                SELECT public.artist_norm_imm(an) AS norm
                FROM favorites f
                JOIN tracks t ON t.id = f.track_id
                CROSS JOIN LATERAL unnest(t.artists) AS an
                UNION ALL
                SELECT tok AS norm
                FROM favorites f
                JOIN tracks t ON t.id = f.track_id
                CROSS JOIN LATERAL unnest(t.artists) AS an
                CROSS JOIN LATERAL unnest(public.artist_tokens(an)) AS tok
            ) s
        ),
        victims AS (
            SELECT ar.id
            FROM artists ar
            WHERE ar.last_seen_at < NOW() - make_interval(days => :ttl)
              AND NOT EXISTS (SELECT 1 FROM albums al WHERE al.artist_id = ar.id)
              AND NOT EXISTS (SELECT 1 FROM favorite_artists far WHERE far.artist_id = ar.id)
              AND NOT EXISTS (
                  SELECT 1 FROM embed_widgets ew
                  WHERE ew.active AND ew.kind = 'artist' AND ew.entity_id = ar.id
              )
              AND NOT EXISTS (
                  SELECT 1 FROM liked_artist_norms lan
                  WHERE lan.norm = public.artist_norm_imm(ar.name)
              )
            LIMIT :batch
        )
        DELETE FROM artists ar
        USING victims v
        WHERE ar.id = v.id
        RETURNING ar.id
        """,
        {"ttl": settings.ephemeral_ttl_days},
    )

    # 5. search cache
    stats["cache_deleted"] = await purge_search_cache()

    # 6. disposable covers. A cover is pinned while it belongs to a liked
    # track, a playlist track, a liked album/artist, a local/downloaded track, a
    # queued download, or an active embed widget. Everything else expires after the TTL.
    pinned_urls = """
        SELECT btrim(t.cover_url) AS url
        FROM favorites f JOIN tracks t ON t.id = f.track_id
        WHERE COALESCE(btrim(t.cover_url), '') <> ''
        UNION
        SELECT btrim(m.cover_url) AS url
        FROM favorites f JOIN track_source_metadata m ON m.track_id = f.track_id
        WHERE COALESCE(btrim(m.cover_url), '') <> ''
        UNION
        SELECT btrim(t.cover_url) AS url
        FROM playlist_tracks pt JOIN tracks t ON t.id = pt.track_id
        WHERE COALESCE(btrim(t.cover_url), '') <> ''
        UNION
        SELECT btrim(t.cover_url) AS url
        FROM tracks t JOIN track_sources s
          ON s.track_id = t.id AND s.connector = 'local'
        WHERE COALESCE(btrim(t.cover_url), '') <> ''
        UNION
        SELECT btrim(a.cover_url) AS url
        FROM favorite_albums fa JOIN albums a ON a.id = fa.album_id
        WHERE COALESCE(btrim(a.cover_url), '') <> ''
        UNION
        SELECT btrim(ar.cover_url) AS url
        FROM favorite_artists far JOIN artists ar ON ar.id = far.artist_id
        WHERE COALESCE(btrim(ar.cover_url), '') <> ''
        UNION
        SELECT btrim(t.cover_url) AS url
        FROM download_jobs dj JOIN tracks t ON t.id = dj.track_id
        WHERE COALESCE(btrim(t.cover_url), '') <> ''
        UNION
        SELECT btrim(t.cover_url) AS url
        FROM embed_widget_tracks ewt
        JOIN embed_widgets ew ON ew.id = ewt.widget_id
        JOIN tracks t ON t.id = ewt.track_id
        WHERE ew.active AND COALESCE(btrim(t.cover_url), '') <> ''
    """
    stats["images_deleted"] = await _delete_in_batches(
        f"""
        WITH pinned AS ({pinned_urls}),
        victims AS (
            SELECT i.id
            FROM images i
            WHERE i.id <> 'placeholder'
              AND COALESCE(i.last_accessed_at, i.fetched_at, i.created_at)
                  < NOW() - make_interval(days => :ttl)
              AND NOT EXISTS (SELECT 1 FROM pinned p WHERE p.url = btrim(i.source_url))
              AND NOT (
                  i.source_url LIKE 'local-art://%'
                  AND EXISTS (
                      SELECT 1 FROM tracks t
                      WHERE 'local-art://' || t.id::text = i.source_url
                  )
              )
              AND NOT EXISTS (SELECT 1 FROM playlists pl WHERE pl.cover_image_id = i.id)
              AND NOT EXISTS (
                  SELECT 1 FROM share_links sl
                  WHERE sl.image_id = i.id AND sl.expires_at > NOW()
              )
              AND NOT EXISTS (
                  SELECT 1 FROM embed_widgets ew
                  WHERE ew.active AND ew.image_id = i.id
              )
            LIMIT :batch
        )
        DELETE FROM images i
        USING victims v
        WHERE i.id = v.id
        RETURNING i.id
        """,
        {"ttl": settings.image_cache_ttl_days},
    )

    # Stale artist sync states (one row per artist) are tiny, but keep the
    # table bounded: non-liked states older than a month can be dropped.
    await db.execute(
        """
        DELETE FROM artist_sync_state s
        WHERE s.expires_at IS NOT NULL
          AND s.expires_at < NOW() - INTERVAL '30 days'
          AND NOT EXISTS (
              SELECT 1 FROM favorite_artists fa WHERE fa.artist_id = s.artist_id
          )
        """
    )

    # 7. raw events retention (§10: default 180 days), idempotency keys & expired refresh tokens
    stats["events_deleted"] = await _delete_in_batches(
        """
        WITH victims AS (
            SELECT e.id
            FROM events e
            WHERE COALESCE(e.occurred_at, e.received_at) < NOW() - make_interval(days => :days)
            LIMIT :batch
        )
        DELETE FROM events e
        USING victims v
        WHERE e.id = v.id
        RETURNING e.id
        """,
        {"days": settings.events_retention_days},
    )

    await db.execute(
        "DELETE FROM idempotency_keys WHERE created_at < NOW() - INTERVAL '7 days'"
    )
    await db.execute(
        "DELETE FROM refresh_tokens WHERE expires_at < NOW() OR (revoked_at IS NOT NULL AND revoked_at < NOW() - INTERVAL '7 days')"
    )
    deleted_shares = await db.execute_returning(
        "DELETE FROM share_links WHERE expires_at <= NOW() RETURNING id"
    )
    stats["shares_deleted"] = len(deleted_shares)

    # 8. LRU stream cache eviction
    from .stream_service import evict_stream_cache

    sc_stats = evict_stream_cache()
    stats["stream_cache_evicted"] = sc_stats.get("evicted_files", 0)

    # 9. Replacement-layer retention:
    #    - _orphaned/versions/ files older than 30 days (keep row with file_path=''
    #      so repeat-report -> review keeps working)
    #    - data/uncensored/<job_id>/ older than 7 days for terminal jobs
    #    - replacement-cache/{images,profiles}/ unused files older than 60 days
    import shutil
    import time

    now_ts = time.time()
    stats["version_files_purged"] = 0
    old_versions = await db.fetch_all(
        """
        SELECT id, file_path
        FROM track_versions
        WHERE file_path <> ''
          AND created_at < NOW() - INTERVAL '30 days'
        LIMIT 500
        """
    )
    for row in old_versions:
        fp = str(row.get("file_path") or "")
        if not fp:
            continue
        in_use = await db.fetch_one(
            "SELECT 1 AS ok FROM track_sources WHERE connector = 'local' AND file_path = :fp LIMIT 1",
            {"fp": fp},
        )
        if in_use:
            continue
        p = Path(fp)
        try:
            if p.is_file():
                p.unlink()
                stats["version_files_purged"] += 1
        except OSError as exc:
            log.warning("version archive purge failed %s: %s", p, exc)
            continue
        await db.execute("UPDATE track_versions SET file_path = '' WHERE id = :id", {"id": row["id"]})

    stats["uncensored_dirs_purged"] = 0
    unc_root = Path(settings.uncensored_staging_dir)
    if unc_root.is_dir():
        terminal_jobs = await db.fetch_all(
            """
            SELECT id FROM replacement_jobs
            WHERE state IN ('applied', 'not_found', 'failed', 'cancelled')
              AND finished_at IS NOT NULL
              AND finished_at < NOW() - INTERVAL '7 days'
            LIMIT 500
            """
        )
        for jrow in terminal_jobs:
            jdir = unc_root / str(jrow["id"])
            if jdir.is_dir():
                try:
                    shutil.rmtree(jdir)
                    stats["uncensored_dirs_purged"] += 1
                except OSError as exc:
                    log.warning("uncensored dir purge failed %s: %s", jdir, exc)

    stats["replacement_cache_purged"] = 0
    cache_root = Path(settings.replacement_cache_dir)
    max_age_cache = 60 * 24 * 3600
    for sub in ("images", "profiles"):
        sub_dir = cache_root / sub
        if not sub_dir.is_dir():
            continue
        for p in sub_dir.rglob("*"):
            if p.is_file():
                try:
                    if now_ts - p.stat().st_mtime > max_age_cache:
                        p.unlink()
                        stats["replacement_cache_purged"] += 1
                except OSError as exc:
                    log.warning("replacement cache purge failed %s: %s", p, exc)

    if any(stats.values()):
        log.info("gc done: %s", stats)
    return stats


async def purge_incoming() -> dict[str, int]:
    """Remove staged files older than 24h (crash leftovers)."""

    from .library import staging_dir

    root = staging_dir()
    stats = {"incoming_purged": 0}
    cutoff = 24 * 3600
    import time

    now = time.time()
    for p in root.rglob("*"):
        if p.is_file() and now - p.stat().st_mtime > cutoff:
            try:
                p.unlink()
                stats["incoming_purged"] += 1
            except OSError as e:
                log.warning("incoming purge %s: %s", p, e)
    return stats
