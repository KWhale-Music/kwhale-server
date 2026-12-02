"""Friday 'new releases' playlist for liked artists.

One playlist per user, rebuilt in place every Friday from releases whose
release_date falls into the last seven days. No weekly playlist spam.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date, timedelta

from .. import db
from . import albums as albums_service
from . import artists as artists_service
from . import playlists as playlists_service
from .normalize import strip_version_junk

log = logging.getLogger("kwhale.weekly")

PLAYLIST_NAME = "Новинки пятницы"
MAX_TRACKS = 100
_SYNC_BATCH_LIMIT = 25


async def _sync_stale_favorites(user_id: int) -> None:
    """Refresh stale/unsynced favorite artists so recent release_date rows exist in DB."""
    stale_rows = await db.fetch_all(
        """
        SELECT fa.artist_id
        FROM favorite_artists fa
        LEFT JOIN artist_sync_state st ON st.artist_id = fa.artist_id
        WHERE fa.user_id = :u
          AND (
              st.artist_id IS NULL
              OR st.status != 'done'
              OR st.expires_at IS NULL
              OR st.expires_at <= NOW()
          )
        ORDER BY fa.created_at DESC
        LIMIT :lim
        """,
        {"u": user_id, "lim": _SYNC_BATCH_LIMIT},
    )
    for row in stale_rows:
        aid = int(row["artist_id"])
        try:
            await asyncio.wait_for(artists_service.sync_artist(aid), timeout=30.0)
        except Exception as exc:  # noqa: BLE001
            log.debug("weekly sync skipped artist %s: %s", aid, exc)


async def _album_track_ids(album_id: int, user_id: int) -> list[int]:
    rows = await db.fetch_all(
        """
        SELECT t.id, t.album, a.title AS album_title
        FROM tracks t
        JOIN albums a ON a.id = :a
        JOIN artists ar ON ar.id = a.artist_id
        WHERE (
            lower(regexp_replace(t.album, '\\s+', '', 'g'))
                = lower(regexp_replace(a.title, '\\s+', '', 'g'))
            OR lower(t.album) LIKE lower(a.title) || '%'
        )
          AND EXISTS (
              SELECT 1 FROM unnest(t.artists) AS an(name)
              WHERE artist_matches(an.name, ar.name)
          )
        LIMIT 20
        """,
        {"a": album_id},
    )
    if rows:
        matched = [
            int(row["id"])
            for row in rows
            if strip_version_junk(row["album"]).lower() == strip_version_junk(row["album_title"]).lower()
        ]
        if matched:
            return matched
        return [int(row["id"]) for row in rows]
    detail = await asyncio.wait_for(
        albums_service.get_album(album_id, user_id), timeout=12.0
    )
    if not detail:
        return []
    items = (detail.get("tracks") or {}).get("items") or []
    return [int(item["id"]) for item in items][:20]


async def _run_user(user_id: int, cutoff: date, today: date) -> int:
    await _sync_stale_favorites(user_id)
    release_rows = await db.fetch_all(
        """
        SELECT a.id
        FROM albums a
        JOIN artists ar ON ar.id = a.artist_id
        WHERE a.release_date IS NOT NULL
          AND a.release_date >= :cutoff
          AND a.release_date <= :today
          AND EXISTS (
              SELECT 1
              FROM favorite_artists fa
              JOIN artists liked ON liked.id = fa.artist_id
              WHERE fa.user_id = :u
                AND artist_matches(ar.name, liked.name)
          )
        ORDER BY a.release_date DESC, a.id DESC
        LIMIT 50
        """,
        {"u": user_id, "cutoff": cutoff, "today": today},
    )

    track_ids: list[int] = []
    seen: set[int] = set()
    for row in release_rows:
        for track_id in await _album_track_ids(int(row["id"]), user_id):
            if track_id not in seen:
                seen.add(track_id)
                track_ids.append(track_id)
            if len(track_ids) >= MAX_TRACKS:
                break
        if len(track_ids) >= MAX_TRACKS:
            break

    state = await db.fetch_one(
        "SELECT playlist_id FROM weekly_release_playlists WHERE user_id = :u",
        {"u": user_id},
    )
    playlist_id = int(state["playlist_id"]) if state and state.get("playlist_id") else None
    playlist = (
        await playlists_service.get_meta(playlist_id, user_id) if playlist_id else None
    )
    if playlist is None:
        created = await playlists_service.create(
            user_id,
            PLAYLIST_NAME,
            "Релизы любимых артистов за последние 7 дней",
            visibility="private",
            is_system=True,
            source="recommendation",
        )
        playlist_id = int(created["id"])
    else:
        await db.execute(
            """
            UPDATE playlists SET
                name = :n,
                description = :d,
                is_system = TRUE,
                source = 'recommendation',
                updated_at = NOW()
            WHERE id = :p
            """,
            {
                "n": PLAYLIST_NAME,
                "d": f"Релизы любимых артистов за последние 7 дней · {today.isoformat()}",
                "p": playlist_id,
            },
        )

    await db.execute(
        "DELETE FROM playlist_tracks WHERE playlist_id = :p", {"p": playlist_id}
    )
    if track_ids:
        await playlists_service.add_tracks(playlist_id, user_id, track_ids, 0)
    await db.execute(
        """
        INSERT INTO weekly_release_playlists (user_id, playlist_id, updated_at)
        VALUES (:u, :p, NOW())
        ON CONFLICT (user_id) DO UPDATE
        SET playlist_id = EXCLUDED.playlist_id, updated_at = NOW()
        """,
        {"u": user_id, "p": playlist_id},
    )
    return len(track_ids)


async def run(force: bool = False) -> dict[str, int]:
    today = date.today()
    last_friday = today - timedelta(days=(today.weekday() - 4) % 7)
    users = await db.fetch_all(
        "SELECT DISTINCT user_id FROM favorite_artists ORDER BY user_id"
    )
    total_tracks = 0
    processed = 0
    for row in users:
        user_id = int(row["user_id"])
        state = await db.fetch_one(
            """
            SELECT w.updated_at,
                   (SELECT count(*) FROM playlist_tracks pt WHERE pt.playlist_id = w.playlist_id) AS tracks
            FROM weekly_release_playlists w
            WHERE w.user_id = :u
            """,
            {"u": user_id},
        )
        updated_date = state["updated_at"].date() if (state and state.get("updated_at") is not None) else None
        tracks_cnt = int((state or {}).get("tracks") or 0)
        # Skip only when already refreshed for this Friday week (or retried today if empty).
        if not force and updated_date is not None:
            if updated_date >= last_friday and (tracks_cnt > 0 or updated_date >= today):
                continue
        try:
            total_tracks += await _run_user(user_id, today - timedelta(days=7), today)
            processed += 1
        except Exception:  # noqa: BLE001
            log.exception("weekly releases for user %s failed", user_id)
    if processed:
        log.info("weekly releases: users=%s tracks=%s", processed, total_tracks)
    return {"users": processed, "tracks": total_tracks, "skipped": 0}
