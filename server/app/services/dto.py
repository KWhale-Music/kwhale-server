"""DTO builders: canonical Track/Album/Artist dicts shared by all API responses.

TrackDTO shape (everywhere): {id, title, artists, album, duration_sec, year,
track_number, genre, isrc, cover_url, in_library, sources[{connector,
quality_tier}], album_id, artist_ids, is_favorite}. external_id is internal —
never leaves the API.

Batch builders take a list of ids and issue a handful of queries (rows,
sources, entity links, favorites) — no N+1. Entity ids are resolved by
normalized name (albums/artists are text-linked in tracks), which is fine for
a personal catalogue; a huge one would want functional indexes instead.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .. import db
from .dedup import normalize_artist, normalize_title_or_raw
from .normalize import (
    album_title_key,
    artist_name_quality_rank,
    can_split_comma_collab,
    compact_artist_key,
    is_unambiguous_collab,
    safe_translit_artist_keys,
    split_artists_strict,
    strict_artist_keys,
)

# Long-lived in-process index TTL + non-blocking targeted SQL on cold cache:
# `_IDX_TTL = 60.0` previously caused EVERY search after 60 s idle to reload
# ~50k artists + ~54k albums synchronously (~6 s). Warm caches stay valid for
# 30 minutes (updated in-place via remember_* and refreshed in background), while
# cold calls query ONLY the artists/albums needed for the requested tracks (~12 ms).
_IDX_TTL = 1800.0
_idx_cache: dict[str, tuple[float, Any]] = {}
_idx_build_locks: dict[str, asyncio.Lock] = {}


def _idx_lock(name: str) -> asyncio.Lock:
    lock = _idx_build_locks.get(name)
    if lock is None:
        lock = asyncio.Lock()
        _idx_build_locks[name] = lock
    return lock


def _strict_artist_lookup_keys(name: str) -> list[str]:
    return strict_artist_keys(name)


def _artist_lookup_keys(name: str) -> list[str]:
    keys: list[str] = strict_artist_keys(name)
    for k in sorted(safe_translit_artist_keys(name)):
        if k and k not in keys:
            keys.append(k)
    return keys


def remember_artist(name: str, artist_id: int) -> None:
    """Keep the cached index fresh after an upsert creates an artist."""
    keys = _artist_lookup_keys(name)
    if not keys:
        return
    cached = _idx_cache.get("artists")
    if cached is not None:
        for k in keys:
            cached[1].setdefault(k, artist_id)


def remember_album(title: str, artist_name: str, album_id: int) -> None:
    """Keep the cached album index fresh after an upsert creates an album."""
    norm_title = normalize_title_or_raw(title)
    alb_title = album_title_key(title)
    norm_artist = normalize_artist(artist_name)
    comp_artist = compact_artist_key(artist_name)
    if not (norm_title or alb_title) or not (norm_artist or comp_artist):
        return
    cached = _idx_cache.get("albums")
    if cached is not None:
        for tk in dict.fromkeys(k for k in (norm_title, alb_title) if k):
            for ak in _artist_lookup_keys(artist_name):
                cached[1].setdefault((tk, ak), album_id)


async def build_track_dtos(
    track_ids: list[int], user_id: int | None = None
) -> list[dict[str, Any]]:
    """TrackDTOs for the given ids, in the same order as the input."""
    if not track_ids:
        return []
    placeholders = [f":i{i}" for i in range(len(track_ids))]
    params = {f"i{i}": tid for i, tid in enumerate(track_ids)}
    rows = await db.fetch_all(
        f"SELECT * FROM tracks WHERE id IN ({', '.join(placeholders)})", params
    )
    src_rows = await db.fetch_all(
        f"""
        SELECT track_id, connector, quality_tier
        FROM track_sources WHERE track_id IN ({", ".join(placeholders)})
        ORDER BY quality_tier DESC
        """,
        params,
    )
    rows_by_id = {r["id"]: r for r in rows}
    artist_index = _get_warm_index("artists")
    album_index_warm = _get_warm_index("albums")
    if artist_index is not None and album_index_warm is not None:
        album_index = album_index_warm
    else:
        artist_index, album_index = await _batch_entity_indexes(list(rows_by_id.values()))
    favorite_ids = await _cluster_flags(track_ids, rows_by_id, user_id, "favorites")
    disliked_ids = await _cluster_flags(track_ids, rows_by_id, user_id, "dislikes")

    by_id = rows_by_id
    # Every track we serve must be navigable: create entity rows that are
    # missing from the graph (search-only tracks were never upserted).
    if by_id:
        await _ensure_entity_rows(list(by_id.values()), artist_index, album_index)

    sources_by_track: dict[int, list[dict[str, Any]]] = {}
    for s in src_rows:
        sources_by_track.setdefault(s["track_id"], []).append(
            {"connector": s["connector"], "quality_tier": s["quality_tier"]}
        )
    out: list[dict[str, Any]] = []
    for tid in track_ids:
        r = by_id.get(tid)
        if r is None:
            continue
        dto = _track_dto(r, sources_by_track.get(tid, []))
        artists = r["artists"] or []
        dto["album_id"] = _match_album_id(r["album"], artists, album_index)
        dto["artist_ids"] = [_lookup_artist_id(n, artist_index) for n in artists]
        dto["is_favorite"] = tid in favorite_ids
        dto["is_disliked"] = tid in disliked_ids
        out.append(dto)
    return out


def _lookup_artist_id(name: str, artist_index: dict[str, int]) -> int | None:
    for k in _artist_lookup_keys(name):
        direct = artist_index.get(k)
        if direct is not None:
            return direct
    for part in split_artists_strict(name):
        for k in _artist_lookup_keys(part):
            pid = artist_index.get(k)
            if pid is not None:
                return pid
    return None


async def track_dto(track_id: int, user_id: int | None = None) -> dict[str, Any] | None:
    dtos = await build_track_dtos([track_id], user_id)
    return dtos[0] if dtos else None


_idx_refresh_tasks: dict[str, asyncio.Task[Any]] = {}


def _idx_cache_fresh(name: str) -> bool:
    cached = _idx_cache.get(name)
    return cached is not None and (time.monotonic() - cached[0]) < _IDX_TTL


def _get_warm_index(name: str) -> dict[Any, int] | None:
    """Return cached entity index even if past soft TTL, refreshing in background."""
    cached = _idx_cache.get(name)
    if cached is None:
        return None
    if (time.monotonic() - cached[0]) >= _IDX_TTL and name not in _idx_refresh_tasks:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            async def _refresh() -> None:
                try:
                    builder = _artist_id_index if name == "artists" else _album_id_index
                    await builder(force=True)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 — keep serving existing warm cache
                    pass
                finally:
                    _idx_refresh_tasks.pop(name, None)

            _idx_refresh_tasks[name] = loop.create_task(_refresh())
    return cached[1]


async def _batch_entity_indexes(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[tuple[str, str], int]]:
    """Resolve artist & album IDs ONLY for entities appearing in `rows` (~12 ms cold)."""
    names: list[str] = []
    seen_names: set[str] = set()
    for r in rows:
        for raw in r.get("artists") or []:
            if raw and raw not in seen_names:
                seen_names.add(raw)
                names.append(raw)
            for part in split_artists_strict(raw):
                if part and part not in seen_names:
                    seen_names.add(part)
                    names.append(part)

    artist_index: dict[str, int] = {}
    warm_artists = _get_warm_index("artists")
    if warm_artists is not None:
        artist_index = dict(warm_artists)
    elif names:
        tids = [int(r["id"]) for r in rows if r.get("id") is not None]
        artist_rows: list[dict[str, Any]] = []
        if tids:
            t_ph = [f":t{i}" for i in range(len(tids))]
            artist_rows.extend(
                await db.fetch_all(
                    f"""
                    SELECT DISTINCT ar.id, ar.name
                    FROM track_artists ta
                    JOIN artists ar ON ar.id = ta.artist_id
                    WHERE ta.track_id IN ({", ".join(t_ph)})
                    """,
                    {f"t{i}": v for i, v in enumerate(tids)},
                )
            )
        norm_exprs = [f"public.artist_norm_imm(:n{i})" for i in range(len(names))]
        params = {f"n{i}": v for i, v in enumerate(names)}
        artist_rows.extend(
            await db.fetch_all(
                f"""
                SELECT id, name FROM artists
                WHERE public.artist_norm_imm(name) = ANY(ARRAY[{", ".join(norm_exprs)}])
                """,
                params,
            )
        )
        artist_index = _build_artist_index(artist_rows)

    album_index: dict[tuple[str, str], int] = {}
    if _get_warm_index("albums") is not None:
        album_index = _get_warm_index("albums") or {}
    else:
        matched_aids = sorted(set(artist_index.values()))
        if matched_aids:
            a_ph = [f":a{i}" for i in range(len(matched_aids))]
            album_rows = await db.fetch_all(
                f"""
                SELECT a.id, a.title, ar.name AS artist_name
                FROM albums a JOIN artists ar ON ar.id = a.artist_id
                WHERE a.artist_id IN ({", ".join(a_ph)})
                """,
                {f"a{i}": v for i, v in enumerate(matched_aids)},
            )
            album_index = _build_album_index(album_rows)
    return artist_index, album_index


async def _artist_id_index(*, force: bool = False) -> dict[str, int]:
    """normalized artist name -> artist id (best display name wins on duplicates)."""
    if not force and _idx_cache_fresh("artists"):
        return _idx_cache["artists"][1]
    async with _idx_lock("artists"):
        if not force and _idx_cache_fresh("artists"):
            return _idx_cache["artists"][1]
        rows = await db.fetch_all("SELECT id, name FROM artists LIMIT 100000")
        index = await asyncio.to_thread(_build_artist_index, rows)
        _idx_cache["artists"] = (time.monotonic(), index)
        return index


def _build_artist_index(rows: list[dict[str, Any]]) -> dict[str, int]:
    """CPU part of the index build: normalize 56k names off the event loop."""
    ordered = sorted(
        rows,
        key=lambda r: (
            *tuple(-x for x in artist_name_quality_rank(r.get("name") or "")),
            int(r["id"]),
        ),
    )
    index: dict[str, int] = {}
    for r in ordered:
        for key in _artist_lookup_keys(r["name"] or ""):
            index.setdefault(key, r["id"])
    return index


def _expand_artist_entries(
    raw_names: list[str], artist_index: dict[str, int], single_names: set[str]
) -> list[str]:
    out: list[str] = []
    for name in raw_names:
        parts = split_artists_strict(name)
        if len(parts) <= 1:
            if name and name not in out:
                out.append(name)
            continue
        known = sum(
            1
            for p in parts
            if any(k in artist_index for k in _artist_lookup_keys(p))
            or normalize_artist(p) in single_names
        )
        should_split = (
            is_unambiguous_collab(name, parts)
            or known >= 2
            or can_split_comma_collab(name, parts, known)
        )
        chosen = parts if should_split else [name]
        for p in chosen:
            if p and p not in out:
                out.append(p)
    return out


async def _ensure_entity_rows(
    rows: list[dict[str, Any]],
    artist_index: dict[str, int],
    album_index: dict[tuple[str, str], int],
) -> None:
    """Materialise artist/album rows referenced by these tracks but missing.

    Navigation from the player (title -> album, artist -> artist card) needs
    real entity ids; tracks that only ever appeared in search results have
    none, so create source-less rows (the GC sweeps them when unused).
    """
    from .entity_upsert import ensure_album_by_title, ensure_artist_by_name

    # Collect solo names occurring across this batch so packed collabs like
    # "SALUKI, Toxi$" resolve cleanly against batch peers without shell rows.
    single_names: set[str] = set()
    for r in rows:
        for name in r["artists"] or []:
            if len(split_artists_strict(name)) <= 1:
                nk = normalize_artist(name)
                if nk:
                    single_names.add(nk)

    missing_artists: dict[str, str] = {}
    missing_albums: dict[tuple[str, str], tuple[Any, ...]] = {}
    for r in rows:
        resolved = _expand_artist_entries(list(r["artists"] or []), artist_index, single_names)
        for name in resolved:
            keys = _artist_lookup_keys(name)
            norm = normalize_artist(name)
            if norm and not any(k in artist_index for k in keys):
                missing_artists.setdefault(norm, name)
        title = r["album"]
        if title and resolved:
            artist_name = resolved[0]
            norm_t = normalize_title_or_raw(title)
            alb_t = album_title_key(title)
            a_keys = _artist_lookup_keys(artist_name)
            found = any(
                (tk, ak) in album_index
                for tk in (norm_t, alb_t)
                if tk
                for ak in a_keys
            )
            norm_a = normalize_artist(artist_name)
            key = (norm_t, norm_a)
            if norm_t and norm_a and not found:
                missing_albums.setdefault(
                    key, (title, artist_name, r.get("year"), r.get("cover_url"))
                )

    for _norm, name in missing_artists.items():
        artist_id = await ensure_artist_by_name(name)
        if artist_id:
            for k in _artist_lookup_keys(name):
                artist_index.setdefault(k, artist_id)

    for (_norm_title, _norm_artist), (title, artist_name, year, cover) in missing_albums.items():
        artist_id = next((artist_index[k] for k in _artist_lookup_keys(artist_name) if k in artist_index), None)
        if artist_id is None:
            continue
        album_id = await ensure_album_by_title(title, artist_id, year, cover)
        if album_id:
            remember_album(title, artist_name, album_id)


async def _album_id_index(*, force: bool = False) -> dict[tuple[str, str], int]:
    """(normalized title, normalized artist name) -> album id."""
    if not force and _idx_cache_fresh("albums"):
        return _idx_cache["albums"][1]
    async with _idx_lock("albums"):
        if not force and _idx_cache_fresh("albums"):
            return _idx_cache["albums"][1]
        rows = await db.fetch_all(
            """
            SELECT a.id, a.title, ar.name AS artist_name
            FROM albums a JOIN artists ar ON ar.id = a.artist_id
            """
        )
        index = await asyncio.to_thread(_build_album_index, rows)
        _idx_cache["albums"] = (time.monotonic(), index)
        return index


def _build_album_index(rows: list[dict[str, Any]]) -> dict[tuple[str, str], int]:
    index: dict[tuple[str, str], int] = {}
    for r in rows:
        t_raw = normalize_title_or_raw(r["title"])
        t_alb = album_title_key(r["title"])
        a_keys = _artist_lookup_keys(r["artist_name"] or "")
        for tk in dict.fromkeys(k for k in (t_raw, t_alb) if k):
            for ak in a_keys:
                if (tk, ak) not in index:
                    index[(tk, ak)] = r["id"]
    return index


def _match_album_id(
    album_title: str | None,
    artists: list[str],
    album_index: dict[tuple[str, str], int],
) -> int | None:
    if not album_title:
        return None
    title_keys = [k for k in (normalize_title_or_raw(album_title), album_title_key(album_title)) if k]
    if not title_keys:
        return None
    candidates: list[str] = []
    for artist in artists:
        if artist and artist not in candidates:
            candidates.append(artist)
    for artist in artists:
        for part in split_artists_strict(artist):
            if part and part not in candidates:
                candidates.append(part)
    for tk in title_keys:
        for artist in candidates:
            for ak in _artist_lookup_keys(artist):
                album_id = album_index.get((tk, ak))
                if album_id:
                    return album_id
    return None


async def _cluster_flags(
    track_ids: list[int], rows_by_id: dict[int, dict[str, Any]], user_id: int | None, table: str
) -> set[int]:
    """Requested ids flagged via ANY row of their identity cluster.

    A like lives on one tracks row, but the same recording may exist as a
    twin row (another source, ±15 s duration). Flag state must follow the
    recording, not the row — «лайкнутый трек отображается нелайкнутым».
    Candidates are narrowed by the identity_hash index in SQL, then the ±15 s
    window is applied in Python (identity.py owns the rule).
    """
    from .identity import duration_close, identity_hash

    if user_id is None or not track_ids:
        return set()
    placeholders = [f":f{i}" for i in range(len(track_ids))]
    params: dict[str, Any] = {"u": user_id}
    params.update({f"f{i}": tid for i, tid in enumerate(track_ids)})

    flagged: set[int] = set()
    # Direct flags on the requested rows themselves (covers legacy NULL-hash rows).
    direct = await db.fetch_all(
        f"SELECT track_id FROM {table} "
        f"WHERE user_id = :u AND track_id IN ({', '.join(placeholders)})",
        params,
    )
    flagged.update(int(r["track_id"]) for r in direct)

    # Cluster flags: any favorited/disliked twin row counts.
    hashes = {identity_hash(r.get("title"), r.get("artists")) for r in rows_by_id.values()}
    hash_list = sorted(hashes)
    h_placeholders = [f":h{i}" for i in range(len(hash_list))]
    h_params: dict[str, Any] = {"u": user_id}
    h_params.update({f"h{i}": h for i, h in enumerate(hash_list)})
    cands = await db.fetch_all(
        f"""
        SELECT DISTINCT f.track_id, x.title, x.artists, x.duration_sec, x.identity_hash
        FROM {table} f JOIN tracks x ON x.id = f.track_id
        WHERE f.user_id = :u AND x.identity_hash IN ({", ".join(h_placeholders)})
        """,
        h_params,
    )
    by_hash: dict[str, list[dict[str, Any]]] = {}
    for c in cands:
        by_hash.setdefault(c["identity_hash"], []).append(c)
    for tid, r in rows_by_id.items():
        h = identity_hash(r.get("title"), r.get("artists"))
        for c in by_hash.get(h, ()):
            if duration_close(r.get("duration_sec"), c.get("duration_sec")):
                flagged.add(tid)
                break
    return flagged


def _track_dto(row: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "artists": row["artists"],
        "album": row["album"],
        "duration_sec": row["duration_sec"],
        "year": row.get("year"),
        "track_number": row.get("track_number"),
        "track_total": row.get("track_total"),
        "disc_number": row.get("disc_number"),
        "disc_total": row.get("disc_total"),
        "explicit": row.get("explicit"),
        "has_lyrics": bool(row.get("has_lyrics")),
        "genre": row.get("genre"),
        "isrc": row["isrc"],
        "cover_url": row["cover_url"],
        "in_library": any(s["connector"] == "local" for s in sources),
        "sources": sources,
    }


def page(items: list[dict[str, Any]], total: int, limit: int, offset: int) -> dict[str, Any]:
    return {"items": items, "total": total, "limit": limit, "offset": offset}
