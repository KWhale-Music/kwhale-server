"""Share links service: canonical short links with sliding TTL for tracks, albums, and artists."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from urllib.parse import quote, quote_plus, urlparse

from fastapi import Request

from .. import db
from ..config import settings
from ..errors import ProblemError
from ..v1 import images


def request_origin(request: Request) -> str:
    """Resolve external origin cleanly across Prague Edge, Caddy, and LAN direct."""
    raw_proto = (
        request.headers.get("x-forwarded-proto") or request.url.scheme or "https"
    ).split(",")[0].strip()
    proto = raw_proto if raw_proto in ("http", "https") else "https"
    raw_host = (
        request.headers.get("x-forwarded-host")
        or request.headers.get("host")
        or request.url.netloc
        or "localhost:19001"
    )
    host = raw_host.split(",")[0].strip()
    return f"{proto}://{host}".rstrip("/")

log = logging.getLogger("kwhale.share")

ShareKind = Literal["track", "album", "artist"]

_SHARE_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
_SHARE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,32}$")
_DIGITS_RE = re.compile(r"^\d+$")
_YTM_TRACK_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YTM_ALBUM_BROWSE_RE = re.compile(r"^(?:MPRE|VL|PL)[A-Za-z0-9_-]+$")
_YTM_ALBUM_LIST_RE = re.compile(r"^OLAK[A-Za-z0-9_-]+$")
_YTM_ARTIST_RE = re.compile(r"^UC[A-Za-z0-9_-]{20,}$")
_VK_OWNER_PAIR_RE = re.compile(r"^-?\d+_\d+(?:_[A-Za-z0-9]+)?$")
_VK_ARTIST_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]{2,}$")
_ISRC_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{3}\d{7}$")
_TOKEN_WORD_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_YT_INITIAL_DATA_RES = (
    re.compile(r"var\s+ytInitialData\s*=\s*(\{.*?\})\s*;\s*</script>", re.DOTALL),
    re.compile(r'window\["ytInitialData"\]\s*=\s*(\{.*?\})\s*;', re.DOTALL),
)
_VARIANT_TOKENS = frozenset({
    "remix", "ремикс", "slowed", "reverb", "nightcore", "speed", "sped",
    "live", "лайв", "instrumental", "инструментал", "karaoke", "караоке",
    "cover", "кавер", "acoustic", "акустика", "demo", "демо", "8d",
    "mashup", "edit", "vip", "bootleg", "flip", "version",
})
_ZVUK_TOKEN_CACHE: dict[str, Any] = {"token": "", "expires": 0.0}

# Ordered display preference across streaming services.
PLATFORM_ORDER: tuple[str, ...] = (
    "yandex",
    "apple",
    "spotify",
    "ytmusic",
    "youtube",
    "soundcloud",
    "vk",
    "deezer",
    "tidal",
    "qobuz",
    "zvuk",
)

PLATFORM_LABELS: dict[str, str] = {
    "yandex": "Яндекс Музыка",
    "apple": "Apple Music",
    "spotify": "Spotify",
    "ytmusic": "YouTube Music",
    "youtube": "YouTube",
    "soundcloud": "SoundCloud",
    "vk": "VK Музыка",
    "deezer": "Deezer",
    "tidal": "Tidal",
    "qobuz": "Qobuz",
    "zvuk": "Звук",
}

CONNECTOR_TO_PLATFORM: dict[str, str] = {
    "icm": "apple",
    "yandex": "yandex",
    "ytmusic": "ytmusic",
    "soundcloud": "soundcloud",
    "vk": "vk",
    "deezer": "deezer",
    "tidal": "tidal",
    "qobuz": "qobuz",
    "zvuk": "zvuk",
}

PLATFORM_HOSTS: dict[str, frozenset[str]] = {
    "yandex": frozenset({"music.yandex.ru", "music.yandex.com"}),
    "apple": frozenset({"music.apple.com", "itunes.apple.com"}),
    "spotify": frozenset({"open.spotify.com"}),
    "ytmusic": frozenset({"music.youtube.com", "www.youtube.com", "youtube.com", "youtu.be"}),
    "youtube": frozenset({"www.youtube.com", "youtube.com", "youtu.be", "m.youtube.com"}),
    "soundcloud": frozenset({"soundcloud.com", "www.soundcloud.com", "m.soundcloud.com"}),
    "vk": frozenset({"vk.com", "www.vk.com", "m.vk.com"}),
    "deezer": frozenset({"www.deezer.com", "deezer.com", "link.deezer.com"}),
    "tidal": frozenset({"tidal.com", "listen.tidal.com"}),
    "qobuz": frozenset({"play.qobuz.com", "open.qobuz.com", "www.qobuz.com"}),
    "zvuk": frozenset({"zvuk.com", "www.zvuk.com"}),
}


class ShareNotFoundError(Exception):
    """Raised when a share id does not exist or is malformed."""


class ShareExpiredError(Exception):
    """Raised when a share link exists in DB but its TTL has expired."""

    def __init__(self, record: ShareRecord) -> None:
        super().__init__(f"share {record.id} expired")
        self.record = record


@dataclass(slots=True)
class ShareEntity:
    kind: ShareKind
    entity_id: int
    title: str
    subtitle: str | None
    meta: str | None
    duration_sec: int | None
    image_id: str
    sources: dict[str, str]
    isrc: str | None = None


def _normalize_isrc(raw: Any) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9]", "", str(raw)).upper()
    return cleaned if _ISRC_RE.fullmatch(cleaned) else None


@dataclass(slots=True)
class PlatformLink:
    platform: str
    label: str
    url: str
    exact: bool


@dataclass(slots=True)
class ShareRecord:
    id: str
    kind: ShareKind
    entity_id: int
    title: str
    subtitle: str | None
    meta: str | None
    duration_sec: int | None
    image_id: str
    platforms: list[PlatformLink]
    clicks_total: int
    created_at: datetime
    updated_at: datetime
    expires_at: datetime

    @property
    def is_expired(self) -> bool:
        return self.expires_at <= datetime.now(UTC)


def format_duration(seconds: int | None) -> str | None:
    if not seconds or seconds <= 0:
        return None
    hrs, rem = divmod(int(seconds), 3600)
    mins, secs = divmod(rem, 60)
    if hrs:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def _ru_plural(n: int, one: str, few: str, many: str) -> str:
    n_abs = abs(n)
    mod100 = n_abs % 100
    mod10 = n_abs % 10
    if 11 <= mod100 <= 14:
        return many
    if mod10 == 1:
        return one
    if 2 <= mod10 <= 4:
        return few
    return many


def is_safe_redirect_url(platform: str, url: str) -> bool:
    """Validate destination host against explicit platform allowlist before 302."""
    hosts = PLATFORM_HOSTS.get(platform)
    if not hosts or not url:
        return False
    parsed = urlparse(url)
    return parsed.scheme == "https" and (parsed.hostname or "").lower() in hosts


def deep_link_for(kind: ShareKind, entity_id: int) -> str:
    return f"kwhale://{kind}/{entity_id}"


def android_intent_uri(kind: ShareKind, entity_id: int, fallback_url: str) -> str:
    encoded_fallback = quote(fallback_url, safe="")
    return (
        f"intent://{kind}/{entity_id}"
        f"#Intent;scheme=kwhale;package=org.dueattendant149.kwhale;"
        f"S.browser_fallback_url={encoded_fallback};end"
    )


def _new_share_id() -> str:
    return "".join(secrets.choice(_SHARE_ALPHABET) for _ in range(8))


def _is_synthetic_id(external_id: str) -> bool:
    low = external_id.lower()
    return (
        not external_id
        or low.startswith("local::")
        or low.startswith("custom_")
        or low.startswith("album:")
        or low.startswith("track:")
    )


async def _connected_platforms() -> set[str]:
    rows = await db.fetch_all(
        """
        SELECT connector
        FROM source_accounts
        WHERE enabled = TRUE AND status = 'connected'
        """
    )
    out: set[str] = set()
    for r in rows:
        plat = CONNECTOR_TO_PLATFORM.get(str(r["connector"]).lower())
        if plat:
            out.add(plat)
    return out


async def _load_entity(kind: ShareKind, entity_id: int) -> ShareEntity | None:
    if kind == "track":
        row = await db.fetch_one(
            """
            SELECT id, title, artists, album, duration_sec, cover_url, isrc
            FROM tracks
            WHERE id = :i
            """,
            {"i": entity_id},
        )
        if row is None:
            return None
        artists = [str(a).strip() for a in (row.get("artists") or []) if str(a).strip()]
        subtitle = ", ".join(artists) or None
        meta_parts: list[str] = []
        if row.get("album"):
            meta_parts.append(str(row["album"]).strip())
        dur_str = format_duration(row.get("duration_sec"))
        if dur_str:
            meta_parts.append(dur_str)
        src_rows = await db.fetch_all(
            "SELECT connector, external_id FROM track_sources WHERE track_id = :i AND available = TRUE",
            {"i": entity_id},
        )
        img = await images.image_ref(row.get("cover_url"))
        return ShareEntity(
            kind="track",
            entity_id=entity_id,
            title=str(row["title"]),
            subtitle=subtitle,
            meta=" · ".join(meta_parts) or None,
            duration_sec=row.get("duration_sec"),
            image_id=img.id,
            sources=_collect_sources(src_rows),
            isrc=_normalize_isrc(row.get("isrc")),
        )

    if kind == "album":
        row = await db.fetch_one(
            """
            SELECT a.id, a.title, a.year, a.release_date, a.track_count, a.cover_url,
                   ar.name AS artist_name
            FROM albums a
            JOIN artists ar ON ar.id = a.artist_id
            WHERE a.id = :i
            """,
            {"i": entity_id},
        )
        if row is None:
            return None
        year = row.get("year") or (
            row["release_date"].year if row.get("release_date") is not None else None
        )
        meta_parts = []
        if year:
            meta_parts.append(str(year))
        tcount = int(row.get("track_count") or 0)
        if tcount > 0:
            meta_parts.append(f"{tcount} {_ru_plural(tcount, 'трек', 'трека', 'треков')}")
        src_rows = await db.fetch_all(
            "SELECT connector, external_id FROM album_sources WHERE album_id = :i AND available = TRUE",
            {"i": entity_id},
        )
        img = await images.image_ref(row.get("cover_url"))
        return ShareEntity(
            kind="album",
            entity_id=entity_id,
            title=str(row["title"]),
            subtitle=str(row["artist_name"]) if row.get("artist_name") else None,
            meta=" · ".join(meta_parts) or "Альбом",
            duration_sec=None,
            image_id=img.id,
            sources=_collect_sources(src_rows),
        )

    # artist
    row = await db.fetch_one(
        """
        SELECT ar.id, ar.name, ar.cover_url, ar.genre,
               (SELECT COUNT(*) FROM albums a WHERE a.artist_id = ar.id) AS album_count
        FROM artists ar
        WHERE ar.id = :i
        """,
        {"i": entity_id},
    )
    if row is None:
        return None
    meta_parts = []
    if row.get("genre"):
        meta_parts.append(str(row["genre"]).strip())
    acount = int(row.get("album_count") or 0)
    if acount > 0:
        meta_parts.append(f"{acount} {_ru_plural(acount, 'альбом', 'альбома', 'альбомов')}")
    src_rows = await db.fetch_all(
        "SELECT connector, external_id FROM artist_sources WHERE artist_id = :i AND available = TRUE",
        {"i": entity_id},
    )
    img = await images.image_ref(row.get("cover_url"))
    return ShareEntity(
        kind="artist",
        entity_id=entity_id,
        title=str(row["name"]),
        subtitle="Исполнитель",
        meta=" · ".join(meta_parts) or None,
        duration_sec=None,
        image_id=img.id,
        sources=_collect_sources(src_rows),
    )


def _collect_sources(rows: list[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in rows:
        plat = CONNECTOR_TO_PLATFORM.get(str(r.get("connector") or "").lower())
        eid = str(r.get("external_id") or "").strip()
        if not plat or not eid or _is_synthetic_id(eid):
            continue
        out.setdefault(plat, eid)
    return out


async def _resolve_soundcloud_permalink(kind: ShareKind, external_id: str) -> str | None:
    if not _DIGITS_RE.fullmatch(external_id):
        return None
    cache_key = f"sc_share:{kind}:{external_id}"
    try:
        from .search_service import cache_get

        cached = await cache_get(cache_key)
        if isinstance(cached, dict) and isinstance(cached.get("url"), str):
            url = cached["url"]
            return url if is_safe_redirect_url("soundcloud", url) else None
    except Exception:  # noqa: BLE001 — optional cache lookup
        pass

    async def _fetch() -> str | None:
        from ..connectors import get_connector

        conn = get_connector("soundcloud")
        if conn is None:
            return None
        url = await conn.permalink_url(kind, external_id)
        if not url:
            return None
        url = str(url).strip()
        if url.startswith("http://"):
            url = "https://" + url[7:]
        return url if is_safe_redirect_url("soundcloud", url) else None

    try:
        url = await asyncio.wait_for(_fetch(), timeout=2.6)
    except Exception as exc:  # noqa: BLE001 — network timeout must fallback cleanly
        log.debug("soundcloud permalink lookup skipped for %s/%s: %s", kind, external_id, exc)
        return None

    if url:
        try:
            from .search_service import cache_put

            await cache_put(cache_key, "soundcloud", {"url": url}, ttl_hours=12)
        except Exception:  # noqa: BLE001
            pass
    return url


def _norm_tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    return {t.lower().replace("ё", "е") for t in _TOKEN_WORD_RE.findall(text) if len(t) > 1 or t.isdigit()}


def _has_variant_mismatch(src_title: str, cand_title: str) -> bool:
    src_t = _norm_tokens(src_title)
    cand_t = _norm_tokens(cand_title)
    # Reject remix/slowed/live/cover/etc. unless explicitly requested by the source title.
    return bool((cand_t - src_t) & _VARIANT_TOKENS) or bool((src_t - cand_t) & _VARIANT_TOKENS)


def _match_track_candidate(
    src_title: str,
    src_artist: str | None,
    src_dur: int | None,
    cand_title: str,
    cand_artist: str,
    cand_dur: int | None,
    *,
    dur_tol: int = 4,
) -> float:
    """Strict similarity score in [0, 1]; returns 0.0 on mismatch."""
    st = _norm_tokens(src_title)
    ct = _norm_tokens(cand_title)
    if not st or not ct:
        return 0.0
    if _has_variant_mismatch(src_title, cand_title):
        return 0.0
    title_overlap = len(st & ct) / max(len(st), 1)
    if title_overlap < 0.7:
        return 0.0

    sa = _norm_tokens(src_artist)
    ca = _norm_tokens(cand_artist)
    # For YouTube channels ("Title - Artist"), allow artist tokens to appear inside cand_title.
    artist_hay = ca | ct
    if sa:
        artist_overlap = len(sa & artist_hay) / max(len(sa), 1)
        if artist_overlap < 0.5:
            return 0.0
    else:
        artist_overlap = 0.7

    dur_score = 0.8
    if src_dur and cand_dur and src_dur > 0 and cand_dur > 0:
        diff = abs(int(src_dur) - int(cand_dur))
        if diff > dur_tol:
            return 0.0
        dur_score = max(0.0, 1.0 - diff / (dur_tol + 1))

    return 0.45 * title_overlap + 0.35 * artist_overlap + 0.20 * dur_score


def _parse_mmss(text: str | None) -> int | None:
    if not text:
        return None
    parts = [p.strip() for p in text.strip().split(":") if p.strip().isdigit()]
    if len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    return None


def _extract_yt_video_renderers(html_text: str) -> list[dict[str, Any]]:
    data: Any = None
    for rx in _YT_INITIAL_DATA_RES:
        m = rx.search(html_text)
        if m:
            try:
                data = json.loads(m.group(1))
                break
            except ValueError:
                continue
    if not isinstance(data, dict):
        return []
    found: list[dict[str, Any]] = []
    stack: list[Any] = [data]
    while stack and len(found) < 25:
        node = stack.pop()
        if isinstance(node, dict):
            vr = node.get("videoRenderer")
            if isinstance(vr, dict) and vr.get("videoId"):
                found.append(vr)
            else:
                stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return found


def _parse_musicapi_isrc_response(
    payload: dict[str, Any], expected_isrc: str
) -> dict[str, str]:
    """Extract verified Spotify / Apple Music URLs from MusicAPI /public/isrc response."""
    norm_expected = _normalize_isrc(expected_isrc)
    if not norm_expected:
        return {}
    results = payload.get("results") or {}
    if not isinstance(results, dict):
        return {}
    out: dict[str, str] = {}
    for src_key, plat in (("spotify", "spotify"), ("appleMusic", "apple")):
        entry = results.get(src_key)
        if not isinstance(entry, dict) or entry.get("status") != "found":
            continue
        track = entry.get("track") or {}
        if not isinstance(track, dict):
            continue
        got_isrc = _normalize_isrc(track.get("isrc"))
        if got_isrc and got_isrc != norm_expected:
            continue
        url = str(track.get("url") or "").strip()
        if url.startswith("http://"):
            url = "https://" + url[7:]
        if is_safe_redirect_url(plat, url):
            out[plat] = url
    return out


def _share_cache_key(prefix: str, ident: str) -> str:
    return "share_xplat:" + hashlib.sha256(f"{prefix}::{ident}".encode()).hexdigest()


async def _share_cache_get(prefix: str, ident: str) -> tuple[bool, Any]:
    try:
        from .search_service import cache_get

        val = await cache_get(_share_cache_key(prefix, ident))
        if val is not None:
            return True, val
    except Exception:  # noqa: BLE001
        pass
    return False, None


async def _share_cache_put(prefix: str, ident: str, connector: str, value: Any, *, ttl_hours: int) -> None:
    try:
        from .search_service import cache_put

        await cache_put(_share_cache_key(prefix, ident), connector, value, ttl_hours=ttl_hours)
    except Exception:  # noqa: BLE001
        pass


async def _zvuk_anon_token() -> str:
    from .. import httpcore

    now = time.monotonic()
    if _ZVUK_TOKEN_CACHE["token"] and _ZVUK_TOKEN_CACHE["expires"] > now:
        return str(_ZVUK_TOKEN_CACHE["token"])
    zc = httpcore.client("zvuk")
    resp = await zc.get("https://zvuk.com/api/tiny/profile", timeout=2.5)
    if resp.status_code != 200:
        return ""
    tok = str(((resp.json() or {}).get("result") or {}).get("token") or "").strip()
    if tok:
        _ZVUK_TOKEN_CACHE["token"] = tok
        _ZVUK_TOKEN_CACHE["expires"] = now + 1800.0
    return tok


async def _lookup_yandex_track(title: str, artist: str | None, dur: int | None) -> str | None:
    from .. import httpcore

    ident = f"{artist or ''}|{title}|{dur or 0}".lower()
    hit, cached = await _share_cache_get("yandex", ident)
    if hit:
        return cached.get("url") if isinstance(cached, dict) else None
    q = f"{artist} {title}".strip() if artist else title
    try:
        yc = httpcore.client("yandex")
        resp = await yc.get(
            "https://api.music.yandex.net/search",
            params={"text": q, "type": "track", "page": 0},
            timeout=2.5,
        )
        if resp.status_code != 200:
            return None
        items = (((resp.json() or {}).get("result") or {}).get("tracks") or {}).get("results") or []
    except Exception as exc:  # noqa: BLE001
        log.debug("share yandex lookup failed: %s", exc)
        return None
    best_url: str | None = None
    best_score = 0.0
    for it in items[:8]:
        if not isinstance(it, dict) or not it.get("id"):
            continue
        c_title = str(it.get("title") or "")
        c_artist = " ".join(str(a.get("name") or "") for a in (it.get("artists") or []) if isinstance(a, dict))
        c_dur = int(it["durationMs"] // 1000) if it.get("durationMs") else None
        sc = _match_track_candidate(title, artist, dur, c_title, c_artist, c_dur, dur_tol=4)
        if sc > best_score:
            best_score = sc
            albums = it.get("albums") or []
            aid = albums[0].get("id") if albums and isinstance(albums[0], dict) else None
            best_url = (
                f"https://music.yandex.ru/album/{aid}/track/{it['id']}"
                if aid
                else f"https://music.yandex.ru/track/{it['id']}"
            )
    await _share_cache_put("yandex", ident, "yandex", {"url": best_url}, ttl_hours=24 if best_url else 1)
    return best_url if best_url and is_safe_redirect_url("yandex", best_url) else None


async def _lookup_deezer_track(
    title: str, artist: str | None, dur: int | None, existing_eid: str | None = None
) -> tuple[str | None, str | None]:
    from .. import httpcore

    dc = httpcore.client("deezer")
    if existing_eid and _DIGITS_RE.fullmatch(existing_eid):
        hit, cached = await _share_cache_get("deezer_isrc", existing_eid)
        if hit and isinstance(cached, dict):
            return f"https://www.deezer.com/track/{existing_eid}", _normalize_isrc(cached.get("isrc"))
        try:
            resp = await dc.get(f"https://api.deezer.com/track/{existing_eid}", timeout=2.5)
            if resp.status_code == 200:
                isrc = _normalize_isrc((resp.json() or {}).get("isrc"))
                await _share_cache_put("deezer_isrc", existing_eid, "deezer", {"isrc": isrc}, ttl_hours=24 if isrc else 1)
                return f"https://www.deezer.com/track/{existing_eid}", isrc
        except Exception as exc:  # noqa: BLE001
            log.debug("share deezer isrc fetch failed: %s", exc)
        return None, None

    ident = f"{artist or ''}|{title}|{dur or 0}".lower()
    hit, cached = await _share_cache_get("deezer", ident)
    if hit and isinstance(cached, dict):
        return cached.get("url"), _normalize_isrc(cached.get("isrc"))
    q = f"{artist} {title}".strip() if artist else title
    try:
        resp = await dc.get("https://api.deezer.com/search", params={"q": q, "limit": 6}, timeout=2.5)
        if resp.status_code != 200:
            return None, None
        items = (resp.json() or {}).get("data") or []
    except Exception as exc:  # noqa: BLE001
        log.debug("share deezer lookup failed: %s", exc)
        return None, None
    best_id: str | None = None
    best_isrc: str | None = None
    best_score = 0.0
    for it in items[:6]:
        if not isinstance(it, dict) or not it.get("id"):
            continue
        c_title = str(it.get("title") or "")
        c_artist = str((it.get("artist") or {}).get("name") or "")
        c_dur = int(it["duration"]) if it.get("duration") else None
        sc = _match_track_candidate(title, artist, dur, c_title, c_artist, c_dur, dur_tol=4)
        if sc > best_score:
            best_score = sc
            best_id = str(it["id"])
            best_isrc = _normalize_isrc(it.get("isrc"))
    best_url = f"https://www.deezer.com/track/{best_id}" if best_id else None
    if best_id and not best_isrc:
        try:
            r2 = await dc.get(f"https://api.deezer.com/track/{best_id}", timeout=2.0)
            if r2.status_code == 200:
                best_isrc = _normalize_isrc((r2.json() or {}).get("isrc"))
        except Exception:  # noqa: BLE001
            pass
    await _share_cache_put(
        "deezer",
        ident,
        "deezer",
        {"url": best_url, "isrc": best_isrc},
        ttl_hours=24 if best_url else 1,
    )
    return (best_url if best_url and is_safe_redirect_url("deezer", best_url) else None), best_isrc


async def _lookup_apple_track(title: str, artist: str | None, dur: int | None) -> str | None:
    from .. import httpcore

    ident = f"{artist or ''}|{title}|{dur or 0}".lower()
    hit, cached = await _share_cache_get("apple", ident)
    if hit:
        return cached.get("url") if isinstance(cached, dict) else None
    q = f"{artist} {title}".strip() if artist else title
    ic = httpcore.client("icm")

    async def _query(cc: str) -> list[dict[str, Any]]:
        try:
            resp = await ic.get(
                "https://itunes.apple.com/search",
                params={"term": q, "entity": "song", "limit": 5, "country": cc},
                timeout=2.5,
            )
            if resp.status_code != 200:
                return []
            return list((resp.json() or {}).get("results") or [])
        except Exception as exc:  # noqa: BLE001
            log.debug("share apple %s lookup failed: %s", cc, exc)
            return []

    ru_items, us_items = await asyncio.gather(_query("ru"), _query("us"))
    best_url: str | None = None
    best_score = 0.0
    for it in (*ru_items, *us_items):
        if not isinstance(it, dict) or not it.get("trackId"):
            continue
        c_title = str(it.get("trackName") or "")
        c_artist = str(it.get("artistName") or "")
        c_dur = int(it["trackTimeMillis"] // 1000) if it.get("trackTimeMillis") else None
        sc = _match_track_candidate(title, artist, dur, c_title, c_artist, c_dur, dur_tol=4)
        if sc > best_score:
            best_score = sc
            raw_url = str(it.get("trackViewUrl") or "").strip()
            if raw_url.startswith("http://"):
                raw_url = "https://" + raw_url[7:]
            best_url = raw_url or f"https://music.apple.com/song/{it['trackId']}"
    await _share_cache_put("apple", ident, "icm", {"url": best_url}, ttl_hours=24 if best_url else 1)
    return best_url if best_url and is_safe_redirect_url("apple", best_url) else None


async def _lookup_zvuk_track(title: str, artist: str | None, dur: int | None) -> str | None:
    from .. import httpcore

    ident = f"{artist or ''}|{title}".lower()
    hit, cached = await _share_cache_get("zvuk", ident)
    if hit:
        return cached.get("url") if isinstance(cached, dict) else None
    q = f"{artist} {title}".strip() if artist else title
    try:
        tok = await _zvuk_anon_token()
        zc = httpcore.client("zvuk")
        resp = await zc.get(
            "https://zvuk.com/api/tiny/search",
            params={"query": q, "limit": 5, "type": "track"},
            headers={"x-auth-token": tok} if tok else {},
            timeout=2.5,
        )
        if resp.status_code != 200:
            return None
        items = ((((resp.json() or {}).get("result") or {}).get("search") or {}).get("tracks") or {}).get("items") or []
    except Exception as exc:  # noqa: BLE001
        log.debug("share zvuk lookup failed: %s", exc)
        return None
    best_url: str | None = None
    best_score = 0.0
    for it in items[:5]:
        if not isinstance(it, dict) or not it.get("id"):
            continue
        sc = _match_track_candidate(
            title, artist, None, str(it.get("title") or ""), str(it.get("aname") or ""), None
        )
        if sc > best_score:
            best_score = sc
            best_url = f"https://zvuk.com/track/{it['id']}"
    await _share_cache_put("zvuk", ident, "zvuk", {"url": best_url}, ttl_hours=24 if best_url else 1)
    return best_url if best_url and is_safe_redirect_url("zvuk", best_url) else None


async def _lookup_vk_track(title: str, artist: str | None, dur: int | None) -> str | None:
    from ..connectors import get_connector

    ident = f"{artist or ''}|{title}|{dur or 0}".lower()
    hit, cached = await _share_cache_get("vk", ident)
    if hit:
        return cached.get("url") if isinstance(cached, dict) else None
    conn = get_connector("vk")
    if conn is None:
        return None
    try:
        if not await conn.is_available():
            return None
        q = f"{artist} {title}".strip() if artist else title
        items = await conn.search(q, 5)
    except Exception as exc:  # noqa: BLE001
        log.debug("share vk lookup failed: %s", exc)
        return None
    best_url: str | None = None
    best_score = 0.0
    for m in items[:5]:
        if not m.external_id or not _VK_OWNER_PAIR_RE.fullmatch(m.external_id):
            continue
        sc = _match_track_candidate(
            title, artist, dur, m.title, " ".join(m.artists or []), m.duration_sec or None, dur_tol=4
        )
        if sc > best_score:
            best_score = sc
            best_url = f"https://vk.com/audio{m.external_id}"
    await _share_cache_put("vk", ident, "vk", {"url": best_url}, ttl_hours=24 if best_url else 1)
    return best_url if best_url and is_safe_redirect_url("vk", best_url) else None


async def _lookup_youtube_track(title: str, artist: str | None, dur: int | None) -> str | None:
    from .. import httpcore

    ident = f"{artist or ''}|{title}|{dur or 0}".lower()
    hit, cached = await _share_cache_get("youtube", ident)
    if hit:
        return cached.get("url") if isinstance(cached, dict) else None
    q = f"{artist} {title}".strip() if artist else title
    try:
        # Strictly routed through ytmusic client (singbox proxy when configured).
        ytc = httpcore.client("ytmusic")
        resp = await ytc.get(
            "https://www.youtube.com/results",
            params={"search_query": q, "hl": "ru"},
            timeout=3.0,
        )
        if resp.status_code != 200:
            return None
        renderers = _extract_yt_video_renderers(resp.text)
    except Exception as exc:  # noqa: BLE001
        log.debug("share youtube lookup failed: %s", exc)
        return None
    best_url: str | None = None
    best_score = 0.0
    for vr in renderers[:12]:
        vid = str(vr.get("videoId") or "")
        if not _YTM_TRACK_RE.fullmatch(vid):
            continue
        t_runs = (vr.get("title") or {}).get("runs") or []
        c_title = "".join(str(r.get("text") or "") for r in t_runs if isinstance(r, dict))
        o_runs = (
            ((vr.get("ownerText") or {}).get("runs"))
            or ((vr.get("longBylineText") or {}).get("runs"))
            or []
        )
        c_artist = "".join(str(r.get("text") or "") for r in o_runs if isinstance(r, dict))
        c_dur = _parse_mmss((vr.get("lengthText") or {}).get("simpleText"))
        sc = _match_track_candidate(title, artist, dur, c_title, c_artist, c_dur, dur_tol=10)
        if sc > best_score:
            best_score = sc
            best_url = f"https://www.youtube.com/watch?v={vid}"
    await _share_cache_put("youtube", ident, "ytmusic", {"url": best_url}, ttl_hours=24 if best_url else 1)
    return best_url if best_url and is_safe_redirect_url("youtube", best_url) else None


async def _lookup_musicapi_isrc(isrc: str) -> dict[str, str]:
    from .. import httpcore

    norm_isrc = _normalize_isrc(isrc)
    client_id = (settings.musicapi_client_id or "").strip()
    if not norm_isrc or not client_id:
        return {}
    hit, cached = await _share_cache_get("musicapi", norm_isrc)
    if hit and isinstance(cached, dict):
        return {k: str(v) for k, v in cached.items() if isinstance(v, str) and is_safe_redirect_url(k, v)}
    try:
        client = httpcore.client("deezer")
        resp = await client.get(
            f"https://api.musicapi.com/public/isrc/{norm_isrc}",
            params={"sources": "spotify,appleMusic"},
            headers={"Authorization": f"Token {client_id}"},
            timeout=2.5,
        )
        if resp.status_code != 200:
            log.debug("musicapi isrc %s returned HTTP %s", norm_isrc, resp.status_code)
            return {}
        parsed = _parse_musicapi_isrc_response(resp.json() or {}, norm_isrc)
    except Exception as exc:  # noqa: BLE001
        log.debug("musicapi isrc lookup failed for %s: %s", norm_isrc, exc)
        return {}
    await _share_cache_put("musicapi", norm_isrc, "spotify", parsed, ttl_hours=24 if parsed else 1)
    return parsed


async def _resolve_live_track_links(
    entity: ShareEntity,
    timeout_sec: float = 3.5,
) -> dict[str, str]:
    """Best-effort parallel cross-platform exact URL lookup within a tight budget."""
    found: dict[str, str] = {}
    isrc = entity.isrc
    deadline = time.monotonic() + timeout_sec

    async def _run_task(plat: str, coro: Awaitable[Any]) -> tuple[str, Any]:
        try:
            return plat, await coro
        except Exception as exc:  # noqa: BLE001
            log.debug("share live lookup %s error: %s", plat, exc)
            return plat, None

    tasks: list[Awaitable[tuple[str, Any]]] = []
    if "yandex" not in entity.sources:
        tasks.append(_run_task("yandex", _lookup_yandex_track(entity.title, entity.subtitle, entity.duration_sec)))
    if "apple" not in entity.sources:
        tasks.append(_run_task("apple", _lookup_apple_track(entity.title, entity.subtitle, entity.duration_sec)))
    if "zvuk" not in entity.sources:
        tasks.append(_run_task("zvuk", _lookup_zvuk_track(entity.title, entity.subtitle, entity.duration_sec)))
    if "vk" not in entity.sources:
        tasks.append(_run_task("vk", _lookup_vk_track(entity.title, entity.subtitle, entity.duration_sec)))
    if "youtube" not in entity.sources:
        tasks.append(_run_task("youtube", _lookup_youtube_track(entity.title, entity.subtitle, entity.duration_sec)))
    if "deezer" not in entity.sources:
        tasks.append(_run_task("deezer", _lookup_deezer_track(entity.title, entity.subtitle, entity.duration_sec)))
    elif not isrc:
        tasks.append(
            _run_task(
                "deezer_isrc",
                _lookup_deezer_track(entity.title, entity.subtitle, entity.duration_sec, entity.sources["deezer"]),
            )
        )

    if tasks:
        try:
            results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=max(0.4, deadline - time.monotonic()))
        except TimeoutError:
            results = []
        for plat, val in results:
            if plat in ("deezer", "deezer_isrc"):
                if isinstance(val, tuple):
                    url, dz_isrc = val
                    if plat == "deezer" and url:
                        found["deezer"] = url
                    if not isrc and dz_isrc:
                        isrc = dz_isrc
            elif isinstance(val, str) and val:
                found[plat] = val

    remaining = deadline - time.monotonic()
    if isrc and settings.musicapi_client_id and remaining > 0.3:
        if "spotify" not in entity.sources or ("apple" not in entity.sources and "apple" not in found):
            try:
                mapi = await asyncio.wait_for(_lookup_musicapi_isrc(isrc), timeout=remaining)
            except TimeoutError:
                mapi = {}
            if "spotify" in mapi and "spotify" not in entity.sources:
                found["spotify"] = mapi["spotify"]
            # Never overwrite an existing Apple link (DB or iTunes match).
            if "apple" in mapi and "apple" not in entity.sources and "apple" not in found:
                found["apple"] = mapi["apple"]
    return found


def _exact_url_sync(platform: str, kind: ShareKind, eid: str) -> str | None:
    if platform == "yandex" and _DIGITS_RE.fullmatch(eid):
        return f"https://music.yandex.ru/{kind}/{eid}"
    if platform == "apple" and _DIGITS_RE.fullmatch(eid):
        segment = {"track": "song", "album": "album", "artist": "artist"}[kind]
        return f"https://music.apple.com/{segment}/{eid}"
    if platform == "ytmusic":
        if kind == "track" and _YTM_TRACK_RE.fullmatch(eid):
            return f"https://music.youtube.com/watch?v={eid}"
        if kind == "album":
            if _YTM_ALBUM_BROWSE_RE.fullmatch(eid):
                return f"https://music.youtube.com/browse/{eid}"
            if _YTM_ALBUM_LIST_RE.fullmatch(eid):
                return f"https://music.youtube.com/playlist?list={eid}"
        if kind == "artist" and _YTM_ARTIST_RE.fullmatch(eid):
            return f"https://music.youtube.com/channel/{eid}"
    if platform == "vk":
        if kind == "track" and _VK_OWNER_PAIR_RE.fullmatch(eid):
            return f"https://vk.com/audio{eid}"
        if kind == "album" and _VK_OWNER_PAIR_RE.fullmatch(eid):
            return f"https://vk.com/music/album/{eid}"
        if kind == "artist" and _VK_ARTIST_SLUG_RE.fullmatch(eid) and not _DIGITS_RE.fullmatch(eid):
            return f"https://vk.com/artist/{eid}"
    if platform == "deezer" and _DIGITS_RE.fullmatch(eid):
        return f"https://www.deezer.com/{kind}/{eid}"
    if platform == "tidal" and _DIGITS_RE.fullmatch(eid):
        return f"https://tidal.com/browse/{kind}/{eid}"
    if platform == "zvuk" and _DIGITS_RE.fullmatch(eid):
        sub = {"track": "track", "album": "release", "artist": "artist"}[kind]
        return f"https://zvuk.com/{sub}/{eid}"
    return None


def _search_url(platform: str, kind: ShareKind, title: str, subtitle: str | None) -> str:
    query_parts = [p for p in (subtitle if kind != "artist" else None, title) if p]
    q = " — ".join(query_parts) if len(query_parts) > 1 else (query_parts[0] if query_parts else title)
    q_simple = " ".join(query_parts) or title
    eq = quote_plus(q)
    eq_simple = quote_plus(q_simple)

    yandex_types = {"track": "tracks", "album": "albums", "artist": "artists"}[kind]
    sc_scopes = {"track": "sounds", "album": "albums", "artist": "people"}[kind]
    builders: dict[str, str] = {
        "yandex": f"https://music.yandex.ru/search?text={eq}&type={yandex_types}",
        "apple": f"https://music.apple.com/search?term={eq_simple}",
        "spotify": f"https://open.spotify.com/search/{quote(q_simple, safe='')}",
        "ytmusic": f"https://music.youtube.com/search?q={eq}",
        "youtube": f"https://www.youtube.com/results?search_query={eq_simple}",
        "soundcloud": f"https://soundcloud.com/search/{sc_scopes}?q={eq_simple}",
        "vk": f"https://vk.com/audio?q={eq}",
        "deezer": f"https://www.deezer.com/search/{quote(q_simple, safe='')}",
        "tidal": f"https://listen.tidal.com/search?q={eq_simple}",
        "qobuz": f"https://play.qobuz.com/search?q={eq_simple}",
        "zvuk": f"https://zvuk.com/search?query={eq_simple}",
    }
    return builders[platform]


SoundCloudResolver = Callable[[ShareKind, str], Awaitable[str | None]]


async def resolve_platform_links(
    entity: ShareEntity,
    connected_platforms: set[str] | None = None,
    sc_resolver: SoundCloudResolver | None = None,
    *,
    live_lookup: bool = False,
) -> list[PlatformLink]:
    """Build exact + fallback search links for all connected services."""
    explicit_filter = connected_platforms is not None
    if connected_platforms is None:
        connected_platforms = await _connected_platforms()

    live_urls: dict[str, str] = {}
    if live_lookup and entity.kind == "track":
        live_urls = await _resolve_live_track_links(entity)

    # Connected services plus any service already linked directly on the entity.
    target_set = set(connected_platforms) | set(entity.sources.keys()) | set(live_urls.keys())
    if entity.kind == "track" and not explicit_filter:
        target_set |= {"spotify", "youtube"}
    if not target_set:
        target_set = {"yandex", "apple", "spotify", "ytmusic", "youtube", "soundcloud", "vk"}

    sc_lookup = sc_resolver or _resolve_soundcloud_permalink
    ordered = [p for p in PLATFORM_ORDER if p in target_set]

    async def _resolve_one(platform: str) -> PlatformLink | None:
        label = PLATFORM_LABELS.get(platform, platform)
        eid = entity.sources.get(platform)
        exact_url: str | None = None
        if eid:
            if platform == "soundcloud":
                exact_url = await sc_lookup(entity.kind, eid)
            else:
                exact_url = _exact_url_sync(platform, entity.kind, eid)
        if not exact_url and platform in live_urls:
            exact_url = live_urls[platform]
        if exact_url and is_safe_redirect_url(platform, exact_url):
            return PlatformLink(platform=platform, label=label, url=exact_url, exact=True)
        fallback = _search_url(platform, entity.kind, entity.title, entity.subtitle)
        if not is_safe_redirect_url(platform, fallback):
            return None
        return PlatformLink(platform=platform, label=label, url=fallback, exact=False)

    resolved = [item for item in await asyncio.gather(*(_resolve_one(p) for p in ordered)) if item]
    # Exact catalog links first, calm search fallbacks below (preserving platform order).
    exact_first = [item for item in resolved if item.exact]
    fallbacks = [item for item in resolved if not item.exact]
    return exact_first + fallbacks


def _row_to_record(row: dict[str, Any]) -> ShareRecord:
    raw_links = row.get("links") or []
    if isinstance(raw_links, str):
        raw_links = json.loads(raw_links)
    links: list[PlatformLink] = []
    for item in raw_links:
        if isinstance(item, dict) and item.get("platform") and item.get("url"):
            plat = str(item["platform"])
            url = str(item["url"])
            if is_safe_redirect_url(plat, url):
                links.append(
                    PlatformLink(
                        platform=plat,
                        label=str(item.get("label") or PLATFORM_LABELS.get(plat, plat)),
                        url=url,
                        exact=bool(item.get("exact")),
                    )
                )
    return ShareRecord(
        id=str(row["id"]),
        kind=row["kind"],
        entity_id=int(row["entity_id"]),
        title=str(row["title"]),
        subtitle=row.get("subtitle"),
        meta=row.get("meta"),
        duration_sec=row.get("duration_sec"),
        image_id=str(row.get("image_id") or images.PLACEHOLDER_ID),
        platforms=links,
        clicks_total=int(row.get("clicks_total") or 0),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        expires_at=row["expires_at"],
    )


async def create_or_refresh_share(
    kind: ShareKind,
    entity_id: int,
    user_id: int | None,
    ttl_days: int | None = None,
) -> ShareRecord:
    """Create or slide-extend the single canonical share link for (kind, entity_id)."""
    entity = await _load_entity(kind, entity_id)
    if entity is None:
        raise ProblemError(404, "not_found", f"{kind.capitalize()} not found")

    links = await resolve_platform_links(entity, live_lookup=True)
    links_json = json.dumps(
        [
            {"platform": item.platform, "label": item.label, "url": item.url, "exact": item.exact}
            for item in links
        ]
    )
    effective_ttl = max(1, int(ttl_days if ttl_days is not None else settings.share_link_ttl_days))
    new_expires_at = datetime.now(UTC) + timedelta(days=effective_ttl)

    async with db.batch():
        existing = await db.fetch_one(
            """
            SELECT * FROM share_links
            WHERE kind = :k AND entity_id = :e
            FOR UPDATE
            """,
            {"k": kind, "e": entity_id},
        )
        now = datetime.now(UTC)
        if existing and existing["expires_at"] > now:
            rows = await db.execute_returning(
                """
                UPDATE share_links
                SET title = :t,
                    subtitle = :s,
                    meta = :m,
                    duration_sec = :d,
                    image_id = :img,
                    links = CAST(:links AS jsonb),
                    updated_at = NOW(),
                    expires_at = :exp
                WHERE id = :id
                RETURNING *
                """,
                {
                    "id": existing["id"],
                    "t": entity.title,
                    "s": entity.subtitle,
                    "m": entity.meta,
                    "d": entity.duration_sec,
                    "img": entity.image_id,
                    "links": links_json,
                    "exp": new_expires_at,
                },
            )
            return _row_to_record(rows[0])

        if existing:
            await db.execute("DELETE FROM share_links WHERE id = :id", {"id": existing["id"]})

        # Rare collision guard across 8-char random IDs.
        share_id = _new_share_id()
        for _ in range(5):
            clash = await db.fetch_one("SELECT 1 FROM share_links WHERE id = :id", {"id": share_id})
            if not clash:
                break
            share_id = _new_share_id()

        rows = await db.execute_returning(
            """
            INSERT INTO share_links
                (id, kind, entity_id, created_by, title, subtitle, meta, duration_sec,
                 image_id, links, clicks_total, created_at, updated_at, expires_at)
            VALUES
                (:id, :k, :e, :u, :t, :s, :m, :d, :img, CAST(:links AS jsonb),
                 0, NOW(), NOW(), :exp)
            RETURNING *
            """,
            {
                "id": share_id,
                "k": kind,
                "e": entity_id,
                "u": user_id,
                "t": entity.title,
                "s": entity.subtitle,
                "m": entity.meta,
                "d": entity.duration_sec,
                "img": entity.image_id,
                "links": links_json,
                "exp": new_expires_at,
            },
        )
        return _row_to_record(rows[0])


async def get_share(share_id: str) -> ShareRecord:
    """Return active ShareRecord or raise ShareNotFoundError / ShareExpiredError."""
    if not _SHARE_ID_RE.fullmatch(share_id or ""):
        raise ShareNotFoundError(share_id)
    row = await db.fetch_one("SELECT * FROM share_links WHERE id = :id", {"id": share_id})
    if row is None:
        raise ShareNotFoundError(share_id)
    rec = _row_to_record(row)
    if rec.is_expired:
        raise ShareExpiredError(rec)
    return rec


async def record_click(share_id: str, platform: str) -> str:
    """Validate platform redirect, bump counters cleanly, and return target URL."""
    rec = await get_share(share_id)
    target = next((p for p in rec.platforms if p.platform == platform), None)
    if target is None or not is_safe_redirect_url(platform, target.url):
        raise ShareNotFoundError(f"{share_id}/{platform}")

    async with db.batch():
        await db.execute(
            "UPDATE share_links SET clicks_total = clicks_total + 1 WHERE id = :id",
            {"id": share_id},
        )
        await db.execute(
            "INSERT INTO share_clicks (share_id, platform) VALUES (:id, :p)",
            {"id": share_id, "p": platform},
        )
    return target.url
