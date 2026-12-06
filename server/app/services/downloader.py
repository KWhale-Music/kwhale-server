"""Downloader: favorites-driven download queue.

One job per track (unique), asyncio-driven, state in Postgres so restarts
resume pending work. Downloaded file -> tagged -> local source row with
pending_delete_since=NULL. Unlike-grace (14d) handled by GC.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from .. import db
from ..connectors import get_connector

log = logging.getLogger("kwhale.downloader")

MAX_ATTEMPTS = 3
_wake = asyncio.Event()
_runner_started = False


def staging_dir() -> Path:
    """Staging zone for connector downloads (GC purges files older than 24h)."""
    from .library import staging_dir

    return staging_dir()


async def enqueue(
    track_id: int,
    target_type: str | None = None,
    target_id: int | None = None,
    *,
    force: bool = False,
    preferred_connector: str | None = None,
    preferred_external_id: str | None = None,
    allow_fallback: bool = True,
) -> int | None:
    """Create a download job. Returns the job id, or None when nothing was queued.

    None means: the track already has an available local file, or a job is
    already pending/running. ``target_type``/``target_id`` record what the user
    asked for (track/album/playlist) so the client can show bulk progress.

    ``force`` is for the admin quality flow: download again (optionally from
    a specific ``preferred_connector``/``preferred_external_id``), verify the
    staged file, finalize it, then quarantine the old local copy. User uploads
    (permanent) are never replaced.
    """
    local_rows = await db.fetch_all(
        "SELECT id, permanent, available FROM track_sources WHERE track_id = :t AND connector = 'local'",
        {"t": track_id},
    )
    if local_rows:
        if any(row.get("permanent") for row in local_rows) and any(row.get("available") for row in local_rows):
            return None  # protected user upload
        if not force and any(row.get("available") for row in local_rows):
            return None  # shared library already has an available local copy
    pref_conn = (preferred_connector or "").strip() or None
    pref_ext = (preferred_external_id or "").strip() or None
    rows = await db.execute_returning(
        """
        INSERT INTO download_jobs
            (track_id, status, target_type, target_id, replace_local,
             preferred_connector, preferred_external_id, allow_fallback)
        VALUES (:t, 'pending', :tt, :ti, :force, :pc, :pe, :af)
        ON CONFLICT (track_id) DO UPDATE
        SET status = 'pending', error = NULL, attempts = 0, updated_at = NOW(),
            target_type = COALESCE(EXCLUDED.target_type, download_jobs.target_type),
            target_id = COALESCE(EXCLUDED.target_id, download_jobs.target_id),
            replace_local = EXCLUDED.replace_local,
            preferred_connector = EXCLUDED.preferred_connector,
            preferred_external_id = EXCLUDED.preferred_external_id,
            allow_fallback = EXCLUDED.allow_fallback
        WHERE download_jobs.status NOT IN ('pending', 'running')
        RETURNING id
        """,
        {
            "t": track_id,
            "tt": target_type,
            "ti": target_id,
            "force": force,
            "pc": pref_conn,
            "pe": pref_ext,
            "af": bool(allow_fallback),
        },
    )
    if not rows:
        return None
    _wake.set()
    return rows[0]["id"]


async def reconcile_missing(limit: int = 500) -> dict[str, int]:
    """Queue pinned tracks (favorites/playlists/embeds) missing an available local file."""
    rows = await db.fetch_all(
        """
        WITH pinned AS (
            SELECT track_id FROM favorites
            UNION
            SELECT track_id FROM playlist_tracks
            UNION
            SELECT ewt.track_id
            FROM embed_widget_tracks ewt
            JOIN embed_widgets ew ON ew.id = ewt.widget_id
            WHERE ew.active
        )
        SELECT p.track_id
        FROM pinned p
        WHERE NOT EXISTS (
            SELECT 1 FROM track_sources ls
            WHERE ls.track_id = p.track_id AND ls.connector = 'local' AND ls.available
        )
          AND NOT EXISTS (
            SELECT 1 FROM download_jobs dj
            WHERE dj.track_id = p.track_id AND dj.status IN ('pending', 'running')
          )
          AND (
            NOT EXISTS (
                SELECT 1 FROM download_jobs dj
                WHERE dj.track_id = p.track_id AND dj.status = 'failed'
            )
            OR EXISTS (
                SELECT 1 FROM download_jobs dj
                WHERE dj.track_id = p.track_id AND dj.status = 'failed'
                  AND (
                      dj.error LIKE '%Invalid cross-device link%'
                      OR EXISTS (
                          SELECT 1 FROM track_sources rs
                          WHERE rs.track_id = p.track_id
                            AND rs.connector != 'local' AND rs.available
                            AND rs.updated_at > dj.updated_at
                      )
                  )
            )
          )
        ORDER BY p.track_id
        LIMIT :lim
        """,
        {"lim": max(1, int(limit))},
    )
    queued = 0
    for row in rows:
        if await enqueue(int(row["track_id"]), force=False):
            queued += 1
    if queued:
        log.info("reconcile_missing: queued %s pinned tracks without local audio", queued)
    return {"candidates": len(rows), "queued": queued}


async def enqueue_if_needed(track_id: int) -> None:
    """Create download job if the track has no local file and no pending/running one."""
    await enqueue(track_id)


async def _next_job() -> dict[str, Any] | None:
    return await db.fetch_one(
        """
        SELECT j.id, j.track_id, j.attempts, j.replace_local, j.target_type,
               j.preferred_connector, j.preferred_external_id, j.allow_fallback
        FROM download_jobs j
        WHERE j.status = 'pending'
        ORDER BY j.id
        LIMIT 1
        FOR UPDATE SKIP LOCKED
        """,
    )


async def _sources_for(
    track_id: int,
    *,
    preferred_connector: str | None = None,
    preferred_external_id: str | None = None,
    allow_fallback: bool = True,
) -> list[dict[str, Any]]:
    rows = await db.fetch_all(
        """
        SELECT connector, external_id, quality_tier, delivered_tier
        FROM track_sources ts
        WHERE ts.track_id = :t
          AND ts.connector != 'local'
          AND ts.available
          AND NOT EXISTS (
              SELECT 1 FROM source_accounts sa
              WHERE sa.connector = ts.connector AND sa.enabled = FALSE
          )
        ORDER BY COALESCE(delivered_tier, quality_tier) DESC
        """,
        {"t": track_id},
    )
    if not allow_fallback and (preferred_connector or preferred_external_id):
        rows = [
            r
            for r in rows
            if (not preferred_connector or r["connector"] == preferred_connector)
            and (not preferred_external_id or r["external_id"] == preferred_external_id)
        ]
    from ..v1.priority import metadata_order

    order = await metadata_order()
    rank = {name: idx for idx, name in enumerate(order)}

    def _sort_key(r: dict[str, Any]) -> tuple[int, int, int, int]:
        exact_ext = (
            0
            if (preferred_external_id and r["external_id"] == preferred_external_id)
            else 1
        )
        pref_conn = (
            0
            if (preferred_connector and r["connector"] == preferred_connector)
            else 1
        )
        eff_tier = int(
            r["delivered_tier"] if r.get("delivered_tier") is not None else (r.get("quality_tier") or 0)
        )
        return (exact_ext, pref_conn, -eff_tier, rank.get(r["connector"], len(order) + 1))

    rows.sort(key=_sort_key)
    return rows


async def _claim(job_id: int) -> bool:
    rows = await db.execute_returning(
        """
        UPDATE download_jobs SET status = 'running', updated_at = NOW(), attempts = attempts + 1
        WHERE id = :i AND status = 'pending'
        RETURNING id
        """,
        {"i": job_id},
    )
    return bool(rows)


class ContentMismatch(RuntimeError):
    """The staged file is a different recording than the track row claims."""


# A row can carry a junk preview duration (~30 s) while the real recording is
# minutes long; the row is the suspect there, not the file. Only rows with a
# believable duration are used to judge content identity.
_MIN_RELIABLE_DURATION_SEC = 40
_DURATION_TOLERANCE_SEC = 30


async def content_mismatch(track_id: int, measured_sec: float | None) -> str | None:
    """Return a reason when [measured] contradicts the track row, else None.

    Mislabeled upstream catalog entries (icm 1836427648 served «amy» while
    catalogued as «body double», 2026-11-18) download fine and probe fine —
    only the duration betrays them. A wrong recording must never enter the
    managed library under the right tags.
    """
    row = await db.fetch_one("SELECT duration_sec FROM tracks WHERE id = :i", {"i": track_id})
    want = (row or {}).get("duration_sec")
    if not want or int(want) <= _MIN_RELIABLE_DURATION_SEC:
        return None
    if measured_sec is None:
        return None
    if measured_sec <= 0:
        return f"content mismatch: unreadable or 0s file while track is {int(want)}s"
    if abs(float(measured_sec) - float(want)) > _DURATION_TOLERANCE_SEC:
        return f"content mismatch: file is {float(measured_sec):.0f}s but track is {int(want)}s"
    return None


async def _record_source_attempt(
    track_id: int,
    connector_name: str,
    external_id: str,
    *,
    delivered_tier: int | None = None,
    error: str | None = None,
) -> None:
    try:
        if error is None and delivered_tier is not None:
            await db.execute(
                """
                UPDATE track_sources
                SET delivered_tier = :dt,
                    last_download_attempt_at = NOW(),
                    last_download_error = NULL
                WHERE track_id = :t AND connector = :c AND external_id = :e
                """,
                {"dt": int(delivered_tier), "t": track_id, "c": connector_name, "e": external_id},
            )
        else:
            await db.execute(
                """
                UPDATE track_sources
                SET last_download_attempt_at = NOW(),
                    last_download_error = :err
                WHERE track_id = :t AND connector = :c AND external_id = :e
                """,
                {"err": (error or "no file produced")[:300], "t": track_id, "c": connector_name, "e": external_id},
            )
    except Exception:  # noqa: BLE001 — telemetry must not break downloads
        log.debug("failed to record source attempt for %s %s/%s", track_id, connector_name, external_id)


async def _try_candidate_download(
    track_id: int,
    connector: Any,
    connector_name: str,
    external_id: str,
    *,
    verified: Any,
    finalize: Any,
    drop_on_mismatch: bool,
    min_delivered_tier: int | None = None,
    declined_out: list[bool] | None = None,
) -> tuple[Path, str] | None:
    from . import quality

    log.info("downloading track %s via %s (%s)", track_id, connector_name, external_id)
    try:
        downloaded = await connector.download(external_id, staging_dir())
    except Exception as exc:  # noqa: BLE001 — try next source
        log.warning("source %s/%s download failed for track %s: %s", connector_name, external_id, track_id, exc)
        await _record_source_attempt(track_id, connector_name, external_id, error=str(exc))
        return None
    if not downloaded:
        await _record_source_attempt(track_id, connector_name, external_id, error="empty response")
        return None
    path, mime = downloaded
    try:
        info = await verified(path)
    except ContentMismatch as exc:
        log.warning(
            "source %s/%s serves wrong content for track %s: %s",
            connector_name,
            external_id,
            track_id,
            exc,
        )
        Path(path).unlink(missing_ok=True)
        await _record_source_attempt(track_id, connector_name, external_id, error=str(exc))
        if drop_on_mismatch:
            await db.execute(
                "UPDATE track_sources SET available = FALSE "
                "WHERE track_id = :t AND connector = :c AND external_id = :e",
                {"t": track_id, "c": connector_name, "e": external_id},
            )
        return None
    except Exception as exc:  # noqa: BLE001 — unreadable, try next source
        log.warning(
            "source %s/%s failed audio verification for track %s: %s",
            connector_name,
            external_id,
            track_id,
            exc,
        )
        Path(path).unlink(missing_ok=True)
        await _record_source_attempt(track_id, connector_name, external_id, error=str(exc))
        return None
    delivered_tier: int | None = None
    if info is not None and getattr(info, "tier", None) is not None:
        delivered_tier = quality._current_equiv(
            getattr(info, "tier", None),
            getattr(info, "lossless", None),
            getattr(info, "bit_depth", None),
            getattr(info, "bitrate_kbps", None),
        )
    if min_delivered_tier is not None and (
        delivered_tier is None or delivered_tier <= min_delivered_tier
    ):
        log.info(
            "auto_upgrade skipped non-improvement for track %s via %s (delivered=%s <= existing=%s)",
            track_id,
            connector_name,
            delivered_tier,
            min_delivered_tier,
        )
        Path(path).unlink(missing_ok=True)
        await _record_source_attempt(
            track_id,
            connector_name,
            external_id,
            delivered_tier=delivered_tier,
        )
        if declined_out is not None:
            declined_out.append(True)
        return None
    final = await finalize(track_id, path, mime)
    await _record_source_attempt(
        track_id,
        connector_name,
        external_id,
        delivered_tier=delivered_tier,
    )
    log.info("library: track %s -> %s", track_id, final)
    return (final, mime)


async def _try_neighbor_sources(
    track_id: int,
    *,
    verified: Any,
    finalize: Any,
    already_tried: set[tuple[str, str]],
) -> tuple[Path, str] | None:
    """When attached sources are missing or unusable, search neighboring services."""
    from . import search_service
    from .search_rank import match_score

    track = await db.fetch_one(
        "SELECT title, artists, duration_sec FROM tracks WHERE id = :t", {"t": track_id}
    )
    if not track or not track.get("title"):
        return None
    artists = track.get("artists") or []
    query = " ".join([track["title"], artists[0] if artists else ""]).strip()
    if not query:
        return None
    try:
        metas = await search_service._fan_out(query, 8)
    except Exception as exc:  # noqa: BLE001
        log.warning("neighbor fallback search failed for track %s: %s", track_id, exc)
        return None
    if not metas:
        return None

    dead_rows = await db.fetch_all(
        "SELECT connector, external_id FROM track_sources WHERE track_id = :t AND available = FALSE",
        {"t": track_id},
    )
    dead = {(r["connector"], r["external_id"]) for r in dead_rows} | already_tried
    row_dur = int(track.get("duration_sec") or 0)
    ranked: list[tuple[int, float, Any]] = []
    for meta in metas:
        if (meta.connector, meta.external_id) in dead:
            continue
        score = match_score(track["title"], meta.title, *meta.artists)
        if score < 0.65:
            continue
        artist_score = match_score(artists[0], *meta.artists) if artists else 1.0
        if artist_score < 0.55:
            continue
        meta_dur = int(meta.duration_sec or 0)
        if row_dur >= _MIN_RELIABLE_DURATION_SEC and meta_dur >= _MIN_RELIABLE_DURATION_SEC:
            if abs(row_dur - meta_dur) > _DURATION_TOLERANCE_SEC:
                continue
        ranked.append((int(meta.quality_tier or 0), score, meta))

    ranked.sort(key=lambda item: (-item[0], -item[1]))
    for _tier, _score, meta in ranked[:5]:
        connector = get_connector(meta.connector)
        if connector is None:
            continue
        res = await _try_candidate_download(
            track_id,
            connector,
            meta.connector,
            meta.external_id,
            verified=verified,
            finalize=finalize,
            drop_on_mismatch=False,
        )
        if res:
            await db.execute(
                """
                INSERT INTO track_sources (track_id, connector, external_id, quality_tier, available)
                VALUES (:t, :c, :e, :q, TRUE)
                ON CONFLICT (connector, external_id) DO NOTHING
                """,
                {
                    "t": track_id,
                    "c": meta.connector,
                    "e": meta.external_id,
                    "q": int(meta.quality_tier or 0),
                },
            )
            log.info(
                "library (neighbor fallback %s/%s): track %s",
                meta.connector,
                meta.external_id,
                track_id,
            )
            return res
    return None


async def _process_one(job: dict[str, Any]) -> None:
    job_id = job["id"]
    if not await _claim(job_id):
        return
    try:
        import shutil

        from . import quality
        from .library import finalize
        from .stream_service import find_cached_stream, invalidate_cached_stream, mime_for_path

        track_id = int(job["track_id"])
        replace_local = bool(job.get("replace_local"))
        target_type = job.get("target_type")
        pref_conn = job.get("preferred_connector")
        pref_ext = job.get("preferred_external_id")
        allow_fallback = job.get("allow_fallback", True)
        min_delivered_tier: int | None = None
        if target_type == "auto_upgrade" and replace_local:
            cur_q = await db.fetch_one(
                "SELECT tier, lossless, bit_depth, bitrate_kbps, error FROM track_quality WHERE track_id = :t",
                {"t": track_id},
            )
            if cur_q and not cur_q.get("error"):
                min_delivered_tier = quality._current_equiv(
                    cur_q.get("tier"),
                    cur_q.get("lossless"),
                    cur_q.get("bit_depth"),
                    cur_q.get("bitrate_kbps"),
                )
        upgrade_declined: list[bool] = []
        result = None

        async def verified(path: str | Path) -> Any:
            """Readable audio AND the right recording — for every staged file."""
            info = await quality.verify_file(path)
            reason = await content_mismatch(track_id, info.duration_sec)
            if reason:
                raise ContentMismatch(reason)
            return info

        # Forced re-downloads must bypass any pre-existing _stream_cache entry so
        # stale/truncated streams are never promoted back into the library.
        if replace_local:
            invalidate_cached_stream(track_id)
        elif not pref_conn and not pref_ext:
            # Promote from 200 MB LRU stream cache if already played and cached
            cached = find_cached_stream(track_id)
            if cached is not None and cached.is_file():
                dest_stage = staging_dir() / f"cached_{track_id}{cached.suffix}"
                dest_stage.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached, dest_stage)
                mime = mime_for_path(dest_stage)
                try:
                    await verified(dest_stage)
                except Exception as exc:  # noqa: BLE001 — fall through to sources
                    log.warning("stream-cache promotion rejected for track %s: %s", track_id, exc)
                    dest_stage.unlink(missing_ok=True)
                    cached.unlink(missing_ok=True)  # the cache entry itself is poison
                else:
                    final = await finalize(track_id, dest_stage, mime)
                    cached.unlink(missing_ok=True)
                    log.info("library (promoted from stream cache): track %s -> %s", track_id, final)
                    result = (final, mime)

        if not result:
            sources = await _sources_for(
                track_id,
                preferred_connector=pref_conn,
                preferred_external_id=pref_ext,
                allow_fallback=bool(allow_fallback),
            )
            tried: set[tuple[str, str]] = set()
            for src in sources:
                tried.add((src["connector"], src["external_id"]))
                connector = get_connector(src["connector"])
                if connector is None:
                    continue
                result = await _try_candidate_download(
                    track_id,
                    connector,
                    src["connector"],
                    src["external_id"],
                    verified=verified,
                    finalize=finalize,
                    drop_on_mismatch=True,
                    min_delivered_tier=min_delivered_tier,
                    declined_out=upgrade_declined,
                )
                if result:
                    break
            if not result and allow_fallback:
                result = await _try_neighbor_sources(
                    track_id,
                    verified=verified,
                    finalize=finalize,
                    already_tried=tried,
                )
        if result and replace_local:
            try:
                await quality.quarantine_old_copies(track_id, result[0])
            except Exception:
                log.exception("quality replace cleanup failed for track %s", track_id)
        if result:
            await db.execute(
                "UPDATE download_jobs SET status = 'done', error = NULL, updated_at = NOW() WHERE id = :i",
                {"i": job_id},
            )
            try:
                from . import embed_service

                await embed_service.warm_track_for_active_widgets(track_id)
            except Exception:
                log.exception("post-download edge warm failed for track %s", track_id)
        elif target_type == "auto_upgrade" and upgrade_declined:
            await db.execute(
                "UPDATE download_jobs SET status = 'done', error = NULL, updated_at = NOW() WHERE id = :i",
                {"i": job_id},
            )
        else:
            raise RuntimeError("no source produced a file")
    except Exception as e:
        log.warning("download job %s failed: %s", job_id, e)
        attempts = job["attempts"] + 1
        status = "failed" if attempts >= MAX_ATTEMPTS else "pending"
        await db.execute(
            "UPDATE download_jobs SET status = :s, error = :e, updated_at = NOW() WHERE id = :i",
            {"s": status, "e": str(e), "i": job_id},
        )


async def _runner() -> None:
    while True:
        try:
            job = await _next_job()
        except Exception:
            log.exception("queue poll failed")
            job = None
        if job is None:
            _wake.clear()
            try:
                await asyncio.wait_for(_wake.wait(), timeout=30.0)
            except TimeoutError:
                pass
            continue
        await _process_one(job)


async def start_runner() -> None:
    global _runner_started
    if _runner_started:
        return
    _runner_started = True
    # resume interrupted jobs from a previous process
    await db.execute("UPDATE download_jobs SET status = 'pending' WHERE status = 'running'")
    try:
        await reconcile_missing(limit=500)
    except Exception:
        log.exception("startup reconcile_missing failed")
    asyncio.create_task(_runner())
    _wake.set()
    log.info("download runner started")
