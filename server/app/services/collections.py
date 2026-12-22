"""Collections: provider registry — the extension point for future feeds.

Adding a new collection (e.g. a recommendation feed) = one entry in
REGISTRY with a page() implementation; GET /collections/{name}/tracks and
the registry listing pick it up automatically.
"""

from __future__ import annotations

import hashlib
from typing import Any

from .. import db
from .dto import build_track_dtos, page

# name -> {type, description}
# 'recommendations' is a RESERVED stub: GET /collections/{name}/tracks
# returns 501 until the recommendation engine lands (see AGENTS.md).
REGISTRY: dict[str, dict[str, str]] = {
    "favorites": {
        "type": "system",
        "description": "Tracks the user liked (download-on-like).",
    },
    "recommendations": {
        "type": "reserved",
        "description": "Reserved for the future recommendation engine.",
    },
}


async def list_collections() -> list[dict[str, str]]:
    return [{"name": name, **meta} for name, meta in REGISTRY.items()]


async def is_available(name: str) -> bool:
    return name in REGISTRY and name != "recommendations"


async def favorites_page(
    user_id: int, limit: int, offset: int, sort: str, query: str | None = None
) -> dict[str, Any]:
    order = {
        "added": "f.created_at DESC",
        "added_asc": "f.created_at ASC",
        "title": "lower(t.title)",
        "artist": "lower(array_to_string(t.artists, ', '))",
    }.get(sort, "f.created_at DESC")
    needle = f"%{(query or '').strip()}%"
    params: dict[str, Any] = {"u": user_id, "l": limit, "o": offset}
    where = "WHERE f.user_id = :u"
    if (query or "").strip():
        where += (
            " AND (t.title ILIKE :q"
            " OR t.artists_text ILIKE :q"
            " OR COALESCE(t.album, '') ILIKE :q)"
        )
        params["q"] = needle
    total = await db.fetch_one(
        f"""
        SELECT COUNT(*) AS n
        FROM favorites f JOIN tracks t ON t.id = f.track_id
        {where}
        """,
        params,
    )
    rows = await db.fetch_all(
        f"""
        SELECT f.track_id, t.title, t.artists, t.duration_sec FROM favorites f
        JOIN tracks t ON t.id = f.track_id
        {where}
        ORDER BY {order}
        LIMIT :l OFFSET :o
        """,
        params,
    )
    # Transition-period safety: a twin row of the same recording may still
    # carry its own old like. Collapse the page by identity so the library
    # never shows the same song twice (like() + repair --merge prevent new
    # twins from appearing at all).
    from .identity import identity_hash as _identity_hash

    seen: dict[str, list[int]] = {}
    ids: list[int] = []
    for r in rows:
        h = _identity_hash(r["title"], r["artists"])
        dur = r.get("duration_sec") or 0
        durs = seen.setdefault(h, [])
        if any(abs(dur - d) <= 15 for d in durs):
            continue
        durs.append(dur)
        ids.append(int(r["track_id"]))
    items = await build_track_dtos(ids, user_id)
    return page(items, total["n"] if total else 0, limit, offset)


async def reorder_favorites(user_id: int, track_ids: list[int]) -> dict[str, int]:
    """Arrange liked tracks so default/added order (created_at DESC) matches track_ids.

    Tracks already in favorites that are omitted from track_ids keep their
    relative order right after the reordered prefix.
    """
    rows = await db.fetch_all(
        "SELECT track_id FROM favorites WHERE user_id = :u ORDER BY created_at DESC",
        {"u": user_id},
    )
    current_ids = [int(r["track_id"]) for r in rows]
    current_set = set(current_ids)
    seen: set[int] = set()
    ordered: list[int] = []
    for tid in track_ids:
        if tid in current_set and tid not in seen:
            seen.add(tid)
            ordered.append(tid)
    tail = [tid for tid in current_ids if tid not in seen]
    full = ordered + tail
    if not full:
        return {"updated": 0, "matched": 0, "total": 0}

    async with db.batch():
        await db.execute(
            """
            UPDATE favorites AS f
            SET created_at = NOW() - (v.pos * INTERVAL '1 millisecond')
            FROM unnest(CAST(:ids AS bigint[])) WITH ORDINALITY AS v(tid, pos)
            WHERE f.user_id = :u AND f.track_id = v.tid
            """,
            {"u": user_id, "ids": full},
        )
    return {"updated": len(full), "matched": len(ordered), "total": len(current_ids)}


async def library_revision(user_id: int) -> dict[str, Any]:
    """Return lightweight per-section revision digests for cache diff checks."""
    fav_row = await db.fetch_one(
        """
        SELECT
            COUNT(*) AS cnt,
            COALESCE(
                md5(string_agg(
                    track_id::text || ':' || to_char(created_at AT TIME ZONE 'UTC', 'YYYYMMDDHH24MISSUS'),
                    ',' ORDER BY created_at DESC, track_id DESC
                )),
                'empty'
            ) AS rev
        FROM favorites
        WHERE user_id = :u
        """,
        {"u": user_id},
    )
    pl_row = await db.fetch_one(
        """
        SELECT
            COUNT(*) AS cnt,
            COALESCE(
                md5(string_agg(
                    p.id::text || ':' || p.name || ':' || COALESCE(p.cover_image_id, '')
                    || ':' || to_char(p.updated_at AT TIME ZONE 'UTC', 'YYYYMMDDHH24MISSUS')
                    || ':' || COALESCE(pf.created_us, '')
                    || ':' || COALESCE(pc.trk_cnt, 0)::text,
                    '|' ORDER BY p.updated_at DESC, p.id DESC
                )),
                'empty'
            ) AS rev
        FROM playlists p
        LEFT JOIN (
            SELECT playlist_id,
                   to_char(created_at AT TIME ZONE 'UTC', 'YYYYMMDDHH24MISSUS') AS created_us
            FROM playlist_follows
            WHERE user_id = :u
        ) pf ON pf.playlist_id = p.id
        LEFT JOIN LATERAL (
            SELECT COUNT(*) AS trk_cnt
            FROM playlist_tracks pt
            WHERE pt.playlist_id = p.id
        ) pc ON TRUE
        WHERE (p.user_id = :u OR pf.playlist_id IS NOT NULL)
          AND NOT (
              p.source = 'recommendation' AND p.is_system = TRUE
              AND COALESCE(pc.trk_cnt, 0) = 0
          )
        """,
        {"u": user_id},
    )
    al_row = await db.fetch_one(
        """
        SELECT
            COUNT(*) AS cnt,
            COALESCE(
                md5(string_agg(
                    album_id::text || ':' || to_char(created_at AT TIME ZONE 'UTC', 'YYYYMMDDHH24MISSUS'),
                    ',' ORDER BY created_at DESC, album_id DESC
                )),
                'empty'
            ) AS rev
        FROM favorite_albums
        WHERE user_id = :u
        """,
        {"u": user_id},
    )
    tracks_rev = str(fav_row["rev"]) if fav_row and fav_row.get("rev") else "empty"
    pl_rev = str(pl_row["rev"]) if pl_row and pl_row.get("rev") else "empty"
    al_rev = str(al_row["rev"]) if al_row and al_row.get("rev") else "empty"
    collections_rev = hashlib.sha256(f"{pl_rev}:{al_rev}".encode()).hexdigest()[:24]
    combined = hashlib.sha256(f"{tracks_rev}:{collections_rev}".encode()).hexdigest()[:24]
    rep_rows = await db.fetch_all(
        """
        SELECT track_id, replaced_at_iso FROM (
            SELECT DISTINCT ON (track_id)
                   track_id::text AS track_id,
                   to_char(created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.US"Z"') AS replaced_at_iso,
                   created_at AS ca
            FROM track_versions
            WHERE rolled_back_at IS NULL AND created_at >= NOW() - INTERVAL '30 days'
            ORDER BY track_id, created_at DESC
        ) sub
        ORDER BY ca DESC, track_id DESC
        LIMIT 200
        """
    )
    return {
        "revision": combined,
        "tracks_revision": tracks_rev,
        "collections_revision": collections_rev,
        "total_tracks": int(fav_row["cnt"]) if fav_row else 0,
        "playlist_count": int(pl_row["cnt"]) if pl_row else 0,
        "album_count": int(al_row["cnt"]) if al_row else 0,
        "replaced_tracks": [
            {"track_id": str(r["track_id"]), "replaced_at": str(r["replaced_at_iso"])}
            for r in rep_rows
        ],
    }
