"""Image cache: external cover URLs are hidden behind stable local ids."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import Response
from PIL import Image, ImageDraw
from PIL import features as pil_features

from .. import db
from ..errors import ProblemError
from ..services.normalize import sanitize_cover_url
from .schemas import ImageRef

log = logging.getLogger("kwhale.images")

PLACEHOLDER_ID = "placeholder"
_SIZES = {"xs": 144, "sm": 300, "md": 600, "lg": 1000}
_MIME_BY_FORMAT = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp", "AVIF": "image/avif"}

_NEG_CACHE_TTL = 240.0
_NEG_CACHE_MAX = 2048
_neg_cache: OrderedDict[str, float] = OrderedDict()
_inflight_loads: dict[str, asyncio.Task[dict[str, Any]]] = {}
_eager_tasks: set[asyncio.Task[Any]] = set()
_eager_ids: set[str] = set()
_eager_sem: asyncio.Semaphore | None = None
_AVIF_AVAILABLE = bool(pil_features.check("avif"))


def _get_eager_sem() -> asyncio.Semaphore:
    global _eager_sem
    if _eager_sem is None:
        _eager_sem = asyncio.Semaphore(4)
    return _eager_sem


def _encode_image(im: Image.Image, *, quality: int, fallback_quality: int = 80) -> tuple[bytes, str]:
    """Encode PIL RGB image to AVIF when supported, else WebP."""
    out = io.BytesIO()
    if _AVIF_AVAILABLE:
        try:
            im.save(out, format="AVIF", quality=quality, speed=6)
            return out.getvalue(), "image/avif"
        except Exception as exc:  # noqa: BLE001 — fallback cleanly to WebP
            log.debug("AVIF encode failed, falling back to WebP: %s", exc)
            out = io.BytesIO()
    im.save(out, format="WEBP", quality=fallback_quality, method=4)
    return out.getvalue(), "image/webp"


def _normalize_stored_image(raw: bytes) -> tuple[bytes, str, int | None, int | None]:
    """Downscale oversized covers to max 1000x1000 and store as AVIF (or WebP fallback)."""
    with Image.open(io.BytesIO(raw)) as src:
        im = src.convert("RGB")
        max_edge = _SIZES["lg"]
        if im.width > max_edge or im.height > max_edge:
            im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        width, height = im.size
        encoded, mime = _encode_image(im, quality=65, fallback_quality=82)
        return encoded, mime, width, height


def _is_neg_cached(image_id: str) -> bool:
    exp = _neg_cache.get(image_id)
    if exp is None:
        return False
    if exp <= time.monotonic():
        _neg_cache.pop(image_id, None)
        return False
    _neg_cache.move_to_end(image_id)
    return True


def _mark_neg_cached(image_id: str) -> None:
    _neg_cache[image_id] = time.monotonic() + _NEG_CACHE_TTL
    _neg_cache.move_to_end(image_id)
    while len(_neg_cache) > _NEG_CACHE_MAX:
        _neg_cache.popitem(last=False)


def clear_negative_cache() -> None:
    _neg_cache.clear()


def _is_expiring_cover_url(url: str) -> bool:
    return "vkuserphoto" in url.lower()


def schedule_eager_fetch(image_id: str) -> None:
    """Eagerly fetch expiring cover URLs (e.g. vkuserphoto.ru) in the background."""
    if not image_id or image_id == PLACEHOLDER_ID or image_id in _eager_ids:
        return
    if _is_neg_cached(image_id):
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    _eager_ids.add(image_id)

    async def _run() -> None:
        try:
            async with _get_eager_sem():
                await _load(image_id)
        except Exception:  # noqa: BLE001 — best-effort eager cache
            pass
        finally:
            _eager_ids.discard(image_id)

    task = loop.create_task(_run())
    _eager_tasks.add(task)
    task.add_done_callback(_eager_tasks.discard)


def image_id_for_url(url: str | None) -> str:
    cleaned = sanitize_cover_url(url)
    if not cleaned:
        return PLACEHOLDER_ID
    return hashlib.sha256(cleaned.encode()).hexdigest()[:32]


async def image_ref(url: str | None) -> ImageRef:
    cleaned = sanitize_cover_url(url)
    image_id = image_id_for_url(cleaned)
    if image_id != PLACEHOLDER_ID and cleaned:
        await db.execute(
            """
            INSERT INTO images (id, source_url) VALUES (:i, :u)
            ON CONFLICT (id) DO NOTHING
            """,
            {"i": image_id, "u": cleaned},
        )
        if _is_expiring_cover_url(cleaned):
            schedule_eager_fetch(image_id)
    return ImageRef(id=image_id)


async def image_refs_batch(urls: list[str | None]) -> dict[str, ImageRef]:
    """Batch-register cover URLs in a single DB round-trip and return url -> ImageRef."""
    pairs: dict[str, str] = {}
    clean_by_key: dict[str, str] = {}
    expiring_ids: list[str] = []
    for u in urls:
        if u:
            cleaned = sanitize_cover_url(u)
            if not cleaned:
                continue
            iid = image_id_for_url(cleaned)
            if iid != PLACEHOLDER_ID:
                pairs[iid] = cleaned
                clean_by_key[u] = iid
                clean_by_key[u.strip()] = iid
                if _is_expiring_cover_url(cleaned):
                    expiring_ids.append(iid)
    if pairs:
        iids = list(pairs.keys())
        surls = [pairs[k] for k in iids]
        await db.execute(
            """
            INSERT INTO images (id, source_url)
            SELECT unnest(CAST(:ids AS text[])), unnest(CAST(:urls AS text[]))
            ON CONFLICT (id) DO NOTHING
            """,
            {"ids": iids, "urls": surls},
        )
        for iid in dict.fromkeys(expiring_ids):
            schedule_eager_fetch(iid)
    out: dict[str, ImageRef] = {}
    for u in urls:
        if u:
            stripped = u.strip()
            iid = clean_by_key.get(u) or clean_by_key.get(stripped) or PLACEHOLDER_ID
            ref = ImageRef(id=iid)
            out[u] = ref
            out[stripped] = ref
    return out


async def store_uploaded_image(data: bytes, mime: str, *, source_url: str | None = None) -> str:
    """Persist an uploaded or embedded cover and return its image id."""
    url_key = source_url
    image_id = (
        image_id_for_url(url_key)
        if url_key
        else "u" + hashlib.sha256(data).hexdigest()[:31]
    )
    if url_key is None:
        url_key = f"upload://{image_id}"
    stored_data = data
    stored_mime = mime
    width = height = None
    try:
        stored_data, stored_mime, width, height = await asyncio.to_thread(_normalize_stored_image, data)
    except Exception:  # noqa: BLE001 — fallback to raw bytes if Pillow cannot re-encode
        try:
            with Image.open(io.BytesIO(data)) as im:
                width, height = im.size
        except Exception:  # noqa: BLE001
            pass
    etag = hashlib.sha256(stored_data).hexdigest()
    await db.execute(
        """
        INSERT INTO images
            (id, source_url, mime, data, etag, width, height, fetched_at, created_at, last_accessed_at)
        VALUES
            (:i, :u, :m, :d, :e, :w, :h, NOW(), NOW(), NOW())
        ON CONFLICT (id) DO UPDATE
        SET mime = EXCLUDED.mime, data = EXCLUDED.data, etag = EXCLUDED.etag,
            width = EXCLUDED.width, height = EXCLUDED.height,
            fetched_at = NOW(), last_accessed_at = NOW()
        """,
        {
            "i": image_id,
            "u": url_key,
            "m": stored_mime,
            "d": stored_data,
            "e": etag,
            "w": width,
            "h": height,
        },
    )
    _neg_cache.pop(image_id, None)
    await db.execute("DELETE FROM image_variants WHERE image_id = :i", {"i": image_id})
    return image_id


def placeholder_ref() -> ImageRef:
    return ImageRef(id=PLACEHOLDER_ID)


def _placeholder(size: str) -> tuple[bytes, str, str]:
    """Render a crisp resolution-independent placeholder emblem (no bitmap fonts)."""
    edge = _SIZES.get(size, _SIZES["md"])
    if size == "original":
        edge = _SIZES["lg"]

    # Build a smooth diagonal navy/slate gradient without per-pixel Python loops at high res.
    base_sz = 64
    base = Image.new("RGB", (base_sz, base_sz))
    px = base.load()
    for y in range(base_sz):
        for x in range(base_sz):
            t = (x + y) / (2 * (base_sz - 1))
            r = int(20 + 18 * t)
            g = int(27 + 25 * t)
            b = int(45 + 42 * t)
            px[x, y] = (r, g, b)
    img = base.resize((edge, edge), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(img)

    pad = edge * 0.16
    draw.rounded_rectangle(
        (pad, pad, edge - pad, edge - pad),
        radius=edge * 0.10,
        fill=(32, 44, 68),
        outline=(68, 96, 146),
        width=max(2, round(edge * 0.008)),
    )

    # Geometric K emblem centered inside the badge.
    cx, cy = edge * 0.5, edge * 0.5
    h = edge * 0.34
    stroke = edge * 0.068
    left = cx - h * 0.42
    right = cx + h * 0.44
    top = cy - h * 0.5
    bot = cy + h * 0.5
    draw.rectangle((left, top, left + stroke, bot), fill=(138, 191, 255))
    mid_x = left + stroke * 0.85
    draw.polygon(
        [
            (mid_x, cy),
            (right - stroke * 0.9, top),
            (right, top),
            (mid_x + stroke * 1.1, cy),
        ],
        fill=(138, 191, 255),
    )
    draw.polygon(
        [
            (mid_x + stroke * 0.35, cy - stroke * 0.35),
            (right, bot),
            (right - stroke * 0.95, bot),
            (mid_x, cy + stroke * 0.45),
        ],
        fill=(110, 168, 250),
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    return data, "image/png", hashlib.sha256(data).hexdigest()


def _resize(data: bytes, size: str) -> tuple[bytes, str, str]:
    if size == "original":
        return data, "", hashlib.sha256(data).hexdigest()
    edge = _SIZES.get(size, _SIZES["lg"])
    with Image.open(io.BytesIO(data)) as src:
        im = src.convert("RGB")
        w, h = im.size
        if w > edge or h > edge:
            im.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        resized, mime = _encode_image(im, quality=60, fallback_quality=80)
    return resized, mime, hashlib.sha256(resized).hexdigest()


async def _fetch_cover_bytes(url: str) -> bytes:
    """Fetch cover bytes with 1 retry toggling proxy vs direct on transient errors."""
    import httpx

    from .. import httpcore

    bucket = httpcore.connector_for_url(url)
    clients: list[Any] = [httpcore.client(bucket)]
    has_alt, alt_proxy = httpcore.fallback_proxy_for(bucket)
    if has_alt:
        clients.append(httpcore.client_with_proxy(alt_proxy))

    last_exc: Exception | None = None
    for idx, client in enumerate(clients):
        try:
            resp = await client.get(url, timeout=20.0)
            if resp.status_code in (429, 500, 502, 503, 504) and idx + 1 < len(clients):
                last_exc = httpx.HTTPStatusError(
                    f"HTTP {resp.status_code}", request=resp.request, response=resp
                )
                continue
            resp.raise_for_status()
            data = resp.content
            if not data:
                raise ProblemError(502, "upstream_error", "upstream returned empty image")
            return data
        except ProblemError:
            raise
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            retryable = isinstance(exc, (httpx.TimeoutException, httpx.TransportError)) or (
                isinstance(exc, httpx.HTTPStatusError)
                and exc.response.status_code in (429, 500, 502, 503, 504)
            )
            if retryable and idx + 1 < len(clients):
                log.debug("cover fetch %s failed (%s), retrying alternate route", url, exc)
                continue
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            break
    raise ProblemError(502, "upstream_error", f"image fetch failed: {last_exc}") from last_exc


async def _load_impl(image_id: str) -> dict[str, Any]:
    row = await db.fetch_one("SELECT * FROM images WHERE id = :i", {"i": image_id})
    if row is None:
        raise ProblemError(404, "not_found", "Image not found")
    if row.get("data") is None:
        url = sanitize_cover_url(row["source_url"])
        if not url or not url.lower().startswith(("http://", "https://")):
            _mark_neg_cached(image_id)
            raise ProblemError(502, "upstream_error", "image url is invalid")
        try:
            raw_data = await _fetch_cover_bytes(url)
        except ProblemError as exc:
            if exc.status >= 500:
                _mark_neg_cached(image_id)
            raise
        if len(raw_data) > 20 * 1024 * 1024:
            raise ProblemError(413, "upload_too_large", "image is too large")
        try:
            data, mime, width, height = await asyncio.to_thread(_normalize_stored_image, raw_data)
        except Exception as e:  # noqa: BLE001
            _mark_neg_cached(image_id)
            raise ProblemError(502, "upstream_error", f"upstream returned invalid image: {e}") from e
        etag = hashlib.sha256(data).hexdigest()
        await db.execute(
            """
            UPDATE images
            SET data = :d, mime = :m, etag = :e, width = :w, height = :h, fetched_at = NOW()
            WHERE id = :i
            """,
            {"d": data, "m": mime, "e": etag, "w": width, "h": height, "i": image_id},
        )
        await db.execute("DELETE FROM image_variants WHERE image_id = :i", {"i": image_id})
        _neg_cache.pop(image_id, None)
        row = {**row, "data": data, "mime": mime, "etag": etag, "width": width, "height": height}
    return row


async def _load(image_id: str) -> dict[str, Any]:
    """Singleflight image loader: deduplicates concurrent upstream fetches per image_id."""
    task = _inflight_loads.get(image_id)
    if task is None:
        loop = asyncio.get_running_loop()
        task = loop.create_task(_load_impl(image_id))
        _inflight_loads[image_id] = task

        def _cleanup(_t: asyncio.Task[dict[str, Any]], iid: str = image_id) -> None:
            _inflight_loads.pop(iid, None)

        task.add_done_callback(_cleanup)
    return await asyncio.shield(task)


async def recompress_image_row(image_id: str, raw_data: bytes) -> tuple[int, str]:
    """Re-encode an existing stored image to normalized AVIF (max 1000x1000) and drop variants."""
    data, mime, width, height = await asyncio.to_thread(_normalize_stored_image, raw_data)
    etag = hashlib.sha256(data).hexdigest()
    await db.execute(
        """
        UPDATE images
        SET data = :d, mime = :m, etag = :e, width = :w, height = :h
        WHERE id = :i
        """,
        {"d": data, "m": mime, "e": etag, "w": width, "h": height, "i": image_id},
    )
    await db.execute("DELETE FROM image_variants WHERE image_id = :i", {"i": image_id})
    return len(data), mime


def _extract_embedded_art(file_path: Path) -> tuple[bytes, str] | None:
    """Extract embedded cover art from MP3/MP4/FLAC/OGG/Opus via mutagen."""
    import base64

    from mutagen import File as MutagenFile
    from mutagen.flac import Picture

    try:
        audio = MutagenFile(str(file_path))
    except Exception:  # noqa: BLE001
        return None
    if audio is None:
        return None
    # FLAC pictures
    pics = getattr(audio, "pictures", None)
    if pics:
        pic = pics[0]
        if getattr(pic, "data", None):
            return bytes(pic.data), str(getattr(pic, "mime", None) or "image/jpeg")
    tags = getattr(audio, "tags", None)
    if not tags:
        return None
    # MP3 ID3 APIC
    if hasattr(tags, "getall"):
        apics = tags.getall("APIC")
        if apics and getattr(apics[0], "data", None):
            return bytes(apics[0].data), str(getattr(apics[0], "mime", None) or "image/jpeg")
    # MP4/M4A covr
    covr = tags.get("covr") if hasattr(tags, "get") else None
    if covr:
        item = covr[0]
        raw = bytes(item)
        if raw:
            mime = "image/png" if getattr(item, "imageformat", None) == 14 else "image/jpeg"
            return raw, mime
    # Ogg/Opus metadata_block_picture
    mbp = tags.get("metadata_block_picture") if hasattr(tags, "get") else None
    if mbp:
        try:
            pic = Picture(base64.b64decode(mbp[0]))
            if pic.data:
                return bytes(pic.data), str(pic.mime or "image/jpeg")
        except Exception:  # noqa: BLE001
            pass
    return None


async def ensure_local_track_cover(
    track_id: int,
    file_path: str | Path | None = None,
    *,
    allow_itunes_fallback: bool = True,
) -> str | None:
    """Guarantee a cached cover in `images` for a local track.

    Order: tracks.cover_url -> matching album cover -> embedded audio art -> iTunes Search.
    Returns the cached cover URL (or None if all sources failed).
    """
    row = await db.fetch_one(
        """
        SELECT t.id, t.title, t.artists, t.album, t.cover_url,
               (SELECT s.file_path FROM track_sources s
                WHERE s.track_id = t.id AND s.connector = 'local' AND s.available
                ORDER BY s.id DESC LIMIT 1) AS local_path
        FROM tracks t
        WHERE t.id = :i
        """,
        {"i": track_id},
    )
    if not row:
        return None

    async def _try_url(candidate: str | None) -> str | None:
        cleaned = sanitize_cover_url(candidate)
        if not cleaned:
            return None
        iid = image_id_for_url(cleaned)
        if iid == PLACEHOLDER_ID:
            return None
        await db.execute(
            "INSERT INTO images (id, source_url) VALUES (:i, :u) ON CONFLICT (id) DO NOTHING",
            {"i": iid, "u": cleaned},
        )
        try:
            loaded = await _load(iid)
            if loaded.get("data") is not None:
                if cleaned != (row.get("cover_url") or "").strip():
                    await db.execute(
                        "UPDATE tracks SET cover_url = :c WHERE id = :i",
                        {"c": cleaned, "i": track_id},
                    )
                return cleaned
        except Exception as exc:  # noqa: BLE001
            log.debug("ensure_local_track_cover url failed for track %s: %s", track_id, exc)
        return None

    # 1. Existing track cover_url
    got = await _try_url(row.get("cover_url"))
    if got:
        return got

    # 2. Album cover matching artist + album
    artists = list(row.get("artists") or [])
    album_title = (row.get("album") or "").strip()
    if album_title and artists:
        alb_row = await db.fetch_one(
            """
            SELECT a.cover_url
            FROM albums a
            JOIN artists ar ON ar.id = a.artist_id
            WHERE lower(regexp_replace(a.title, '\\s+', '', 'g'))
                  = lower(regexp_replace(:alb, '\\s+', '', 'g'))
              AND public.artist_matches(ar.name, :art)
              AND COALESCE(btrim(a.cover_url), '') <> ''
            ORDER BY a.id DESC
            LIMIT 1
            """,
            {"alb": album_title, "art": artists[0]},
        )
        if alb_row and alb_row.get("cover_url"):
            got = await _try_url(alb_row["cover_url"])
            if got:
                return got

    # 3. Embedded cover art inside the local audio file
    path_str = str(file_path or row.get("local_path") or "").strip()
    if path_str:
        fp = Path(path_str)
        if fp.is_file():
            embedded = await asyncio.to_thread(_extract_embedded_art, fp)
            if embedded is not None:
                raw_art, art_mime = embedded
                local_url = f"local-art://{track_id}"
                await store_uploaded_image(raw_art, art_mime, source_url=local_url)
                await db.execute(
                    "UPDATE tracks SET cover_url = :c WHERE id = :i",
                    {"c": local_url, "i": track_id},
                )
                return local_url

    # 4. Best-effort iTunes Search fallback
    if allow_itunes_fallback and artists and row.get("title"):
        from ..services.providers import itunes_cover

        try:
            it_url = await itunes_cover(artists[0], row["title"], album_title or None)
            if it_url:
                got = await _try_url(it_url)
                if got:
                    return got
        except Exception as exc:  # noqa: BLE001
            log.debug("ensure_local_track_cover itunes failed for track %s: %s", track_id, exc)
    return None


_touch_tasks: set[asyncio.Task[Any]] = set()
_touching_ids: set[str] = set()


def _schedule_touch_access(image_id: str) -> None:
    """Update last_accessed_at asynchronously so cached covers return without DB write latency."""
    if image_id in _touching_ids:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    _touching_ids.add(image_id)

    async def _run() -> None:
        try:
            await db.execute(
                """
                UPDATE images
                SET last_accessed_at = NOW()
                WHERE id = :i
                  AND (last_accessed_at IS NULL
                       OR last_accessed_at < NOW() - INTERVAL '1 hour')
                """,
                {"i": image_id},
            )
        except Exception:  # noqa: BLE001 — non-critical LRU touch
            pass
        finally:
            _touching_ids.discard(image_id)

    task = loop.create_task(_run())
    _touch_tasks.add(task)
    task.add_done_callback(_touch_tasks.discard)


async def get_image_meta(image_id: str, size: str = "md") -> tuple[str, str] | None:
    """Lightweight (etag, mime) lookup for 304 Not Modified without reading image BLOBs."""
    if image_id == PLACEHOLDER_ID:
        return None
    if size == "original":
        row = await db.fetch_one(
            "SELECT etag, mime FROM images WHERE id = :i AND data IS NOT NULL AND etag IS NOT NULL",
            {"i": image_id},
        )
    else:
        row = await db.fetch_one(
            "SELECT etag, mime FROM image_variants WHERE image_id = :i AND size = :s AND etag IS NOT NULL",
            {"i": image_id, "s": size},
        )
    if not row or not row.get("etag"):
        return None
    return f'"{row["etag"]}"', str(row.get("mime") or "image/avif")


async def get_image(image_id: str, size: str = "md") -> Response:
    if image_id == PLACEHOLDER_ID:
        data, mime, etag = _placeholder(size)
        return Response(
            content=data,
            media_type=mime,
            headers={
                "Cache-Control": "public, max-age=31536000, immutable",
                "ETag": f'"{etag}"',
            },
        )

    if _is_neg_cached(image_id):
        data, mime, etag = _placeholder(size)
        return Response(
            content=data,
            media_type=mime,
            headers={
                "Cache-Control": "public, max-age=60",
                "ETag": f'"{etag}"',
                "X-Cover-Fallback": "negative-cache",
            },
        )

    row = await _load(image_id)

    if size == "original":
        data = row["data"]
        mime = row.get("mime") or "image/jpeg"
        etag = row.get("etag") or hashlib.sha256(data).hexdigest()
    else:
        variant = await db.fetch_one(
            "SELECT data, mime, etag FROM image_variants WHERE image_id = :i AND size = :s",
            {"i": image_id, "s": size},
        )
        if variant:
            data, mime, etag = variant["data"], variant["mime"], variant["etag"]
        else:
            # PIL is CPU-bound: resizing on the event loop stalled every other
            # request (a screenful of 20 new covers serialised the API).
            try:
                data, mime, etag = await asyncio.to_thread(_resize, row["data"], size)
            except Exception as e:  # noqa: BLE001
                raise ProblemError(502, "upstream_error", f"cached image decode failed: {e}") from e
            if not mime:
                mime = row.get("mime") or "image/jpeg"
            await db.execute(
                """
                INSERT INTO image_variants (image_id, size, mime, data, etag)
                VALUES (:i, :s, :m, :d, :e)
                ON CONFLICT (image_id, size) DO UPDATE
                SET mime = EXCLUDED.mime, data = EXCLUDED.data, etag = EXCLUDED.etag
                """,
                {"i": image_id, "s": size, "m": mime, "d": data, "e": etag},
            )
    # Sliding TTL for disposable search covers; throttled and non-blocking so cached covers
    # don't wait on a DB write round-trip.
    _schedule_touch_access(image_id)
    return Response(
        content=data,
        media_type=mime,
        headers={
            "Cache-Control": "public, max-age=31536000, immutable",
            "ETag": f'"{etag}"',
        },
    )
