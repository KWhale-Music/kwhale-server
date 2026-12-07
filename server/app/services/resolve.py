"""Online entity resolution by name (cards opened from liked tracks).

When a card is opened for an entity that has no connector sources yet (rows
materialised from a liked track, or a stale row), search the connectors by
name, keep the best normalized match and let the caller link it as a source.
Results (including negatives) are cached for RESOLVE_TTL_HOURS so repeated
opens do not hammer the network -- connectors additionally cache their own
album/artist payloads for 24h.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .. import db
from ..connectors import get_connectors
from ..connectors.base import AlbumMeta, ArtistMeta
from .dedup import normalize_artist, normalize_title_or_raw
from .normalize import album_title_key, artists_compatible, safe_translit_artist_keys
from .search_service import cache_get, cache_put

log = logging.getLogger("kwhale.resolve")

RESOLVE_TTL_HOURS = 6
NEGATIVE_RESOLVE_TTL_HOURS = 1
PREFERRED_ORDER = ("icm", "yandex", "deezer", "vk", "soundcloud", "ytmusic")


def _artist_name_matches(a: str | None, b: str | None) -> bool:
    na = normalize_artist(a or "")
    nb = normalize_artist(b or "")
    if not na or not nb:
        return False
    if na == nb:
        return True
    ka = safe_translit_artist_keys(a or "")
    kb = safe_translit_artist_keys(b or "")
    if ka and kb and (ka & kb):
        return True
    return artists_compatible([a or ""], [b or ""], allow_subset=False)


def _album_title_matches(a: str | None, b: str | None) -> bool:
    na = normalize_title_or_raw(a or "")
    nb = normalize_title_or_raw(b or "")
    if na and nb and na == nb:
        return True
    ka = album_title_key(a)
    kb = album_title_key(b)
    return bool(ka and kb and ka == kb)


def _connector_rank(name: str) -> int:
    try:
        return PREFERRED_ORDER.index(name)
    except ValueError:
        return len(PREFERRED_ORDER)


async def _search_one(conn: Any, kind: str, query: str, limit: int) -> list[Any]:
    if not await conn.is_available():
        return []
    if kind == "album":
        return await conn.search_albums(query, limit) or []
    return await conn.search_artists(query, limit) or []


async def _fan_out(kind: str, query: str, limit: int = 8) -> tuple[list[Any], bool]:
    from .source_accounts import enabled_connectors

    connectors = get_connectors()
    enabled = await enabled_connectors()
    ordered = sorted(
        ((name, conn) for name, conn in connectors.items() if name in enabled),
        key=lambda kv: _connector_rank(kv[0]),
    )
    if not ordered:
        return [], False
    results = await asyncio.gather(
        *(asyncio.wait_for(_search_one(conn, kind, query, limit), timeout=4.5) for _, conn in ordered),
        return_exceptions=True,
    )
    metas: list[Any] = []
    any_failed = False
    for (name, _), result in zip(ordered, results, strict=False):
        if isinstance(result, BaseException):
            any_failed = True
            log.warning("resolve %s via %s failed: %s", kind, name, result)
            continue
        metas.extend(result)
    return metas, any_failed


def _artist_cache_entry(meta: ArtistMeta | None) -> dict[str, Any]:
    if meta is None:
        return {"found": False}
    return {
        "found": True,
        "meta": {
            "connector": meta.connector,
            "external_id": meta.external_id,
            "name": meta.name,
            "cover_url": meta.cover_url,
            "genre": meta.genre,
        },
    }


def _album_cache_entry(meta: AlbumMeta | None) -> dict[str, Any]:
    if meta is None:
        return {"found": False}
    return {
        "found": True,
        "meta": {
            "connector": meta.connector,
            "external_id": meta.external_id,
            "title": meta.title,
            "artist_name": meta.artist_name,
            "year": meta.year,
            "cover_url": meta.cover_url,
            "track_count": meta.track_count,
            "genre": meta.genre,
        },
    }


async def find_artist_online(name: str) -> ArtistMeta | None:
    """Best connector artist matching [name] (exact or cross-script), or None."""
    norm = normalize_artist(name)
    if not norm:
        return None
    cache_key = f"resolve:v2:artist:{norm}"
    cached = await cache_get(cache_key)
    if isinstance(cached, dict):
        if not cached.get("found"):
            return None
        meta = cached.get("meta") or {}
        if meta.get("connector") and meta.get("external_id"):
            return ArtistMeta(**meta, raw={})
        return None

    metas, any_failed = await _fan_out("artist", name)
    match = next((m for m in metas if _artist_name_matches(m.name, name)), None)
    if match is not None or not any_failed:
        ttl = RESOLVE_TTL_HOURS if match is not None else NEGATIVE_RESOLVE_TTL_HOURS
        await cache_put(cache_key, "resolve", _artist_cache_entry(match), ttl_hours=ttl)
    return match


async def find_album_online(title: str, artist_name: str) -> AlbumMeta | None:
    """Best connector album matching title+artist (exact or cross-script), or None."""
    norm_title = normalize_title_or_raw(title)
    norm_artist = normalize_artist(artist_name)
    if not norm_title:
        return None
    cache_key = f"resolve:v2:album:{norm_title}:{norm_artist}"
    cached = await cache_get(cache_key)
    if isinstance(cached, dict):
        if not cached.get("found"):
            return None
        meta = cached.get("meta") or {}
        if meta.get("connector") and meta.get("external_id"):
            return AlbumMeta(**meta, raw={})
        return None

    query = f"{artist_name} {title}".strip()
    metas, any_failed = await _fan_out("album", query)
    match = next(
        (
            m
            for m in metas
            if _album_title_matches(m.title, title)
            and (not norm_artist or _artist_name_matches(m.artist_name, artist_name))
        ),
        None,
    )
    if match is not None or not any_failed:
        ttl = RESOLVE_TTL_HOURS if match is not None else NEGATIVE_RESOLVE_TTL_HOURS
        await cache_put(cache_key, "resolve", _album_cache_entry(match), ttl_hours=ttl)
    return match


async def link_album_via_artist(
    album_id: int,
    title: str,
    artist_id: int,
    artist_name: str,
) -> bool:
    """Fallback resolution: match the album inside the artist's discography.

    Tries every enabled real artist source in priority order rather than
    stopping at the first source row.
    """
    from ..connectors import get_connector
    from .entity_upsert import link_album_source, upsert_artist
    from .source_accounts import enabled_connectors

    norm_title = normalize_title_or_raw(title)
    if not norm_title:
        return False

    meta_artist = await find_artist_online(artist_name)
    if meta_artist is not None:
        await upsert_artist(meta_artist)  # links the artist source

    enabled = await enabled_connectors()
    srcs = await db.fetch_all(
        """
        SELECT connector, external_id FROM artist_sources
        WHERE artist_id = :i AND available
          AND external_id NOT LIKE 'album:%'
          AND external_id NOT LIKE 'track:%'
        """,
        {"i": artist_id},
    )
    srcs = sorted(
        (s for s in srcs if s["connector"] in enabled),
        key=lambda s: _connector_rank(s["connector"]),
    )
    for src in srcs:
        connector = get_connector(src["connector"])
        if connector is None:
            continue
        try:
            if not await connector.is_available():
                continue
            metas = await connector.artist_albums(src["external_id"], 100) or []
        except Exception as e:
            log.warning("artist_albums via %s failed for %s: %s", src["connector"], artist_name, e)
            continue
        match = next(
            (m for m in metas if _album_title_matches(m.title, title)),
            None,
        )
        if match is not None:
            await link_album_source(album_id, match)
            return True
    return False
