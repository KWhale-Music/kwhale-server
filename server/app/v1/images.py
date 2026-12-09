"""Image cache: external cover URLs are hidden behind stable local ids."""

from __future__ import annotations

import asyncio
import hashlib
import io
from typing import Any

from fastapi import Response
from PIL import Image, ImageDraw

from .. import db
from ..errors import ProblemError
from ..services.normalize import sanitize_cover_url
from .schemas import ImageRef

PLACEHOLDER_ID = "placeholder"
_SIZES = {"xs": 144, "sm": 300, "md": 600, "lg": 1000}
_MIME_BY_FORMAT = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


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
    return ImageRef(id=image_id)


async def image_refs_batch(urls: list[str | None]) -> dict[str, ImageRef]:
    """Batch-register cover URLs in a single DB round-trip and return url -> ImageRef."""
    pairs: dict[str, str] = {}
    clean_by_raw: dict[str, str] = {}
    for u in urls:
        if u:
            cleaned = sanitize_cover_url(u)
            if not cleaned:
                continue
            iid = image_id_for_url(cleaned)
            if iid != PLACEHOLDER_ID:
                pairs[iid] = cleaned
                clean_by_raw[u] = iid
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
    out: dict[str, ImageRef] = {}
    for u in urls:
        if u:
            iid = clean_by_raw.get(u) or PLACEHOLDER_ID
            out[u] = ImageRef(id=iid)
    return out


async def store_uploaded_image(data: bytes, mime: str) -> str:
    """Persist a user-uploaded playlist cover and return its image id."""
    image_id = "u" + hashlib.sha256(data).hexdigest()[:31]
    width = height = None
    try:
        with Image.open(io.BytesIO(data)) as im:
            width, height = im.size
    except Exception:  # noqa: BLE001
        pass
    await db.execute(
        """
        INSERT INTO images
            (id, source_url, mime, data, width, height, fetched_at, created_at, last_accessed_at)
        VALUES
            (:i, :u, :m, :d, :w, :h, NOW(), NOW(), NOW())
        ON CONFLICT (id) DO UPDATE
        SET mime = EXCLUDED.mime, data = EXCLUDED.data,
            width = EXCLUDED.width, height = EXCLUDED.height,
            fetched_at = NOW(), last_accessed_at = NOW()
        """,
        {
            "i": image_id,
            "u": f"upload://{image_id}",
            "m": mime,
            "d": data,
            "w": width,
            "h": height,
        },
    )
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
        if w <= edge and h <= edge:
            out = io.BytesIO()
            im.save(out, format="WEBP", quality=92, method=4)
        else:
            im.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            im.save(out, format="WEBP", quality=92, method=4)
    resized = out.getvalue()
    return resized, "image/webp", hashlib.sha256(resized).hexdigest()


async def _load(image_id: str) -> dict[str, Any]:
    row = await db.fetch_one("SELECT * FROM images WHERE id = :i", {"i": image_id})
    if row is None:
        raise ProblemError(404, "not_found", "Image not found")
    if row.get("data") is None:
        from .. import httpcore

        url = sanitize_cover_url(row["source_url"])
        if not url:
            raise ProblemError(502, "upstream_error", "image url is invalid")
        bucket = httpcore.connector_for_url(url)
        client = httpcore.client(bucket)
        try:
            resp = await client.get(url, timeout=20.0)
            resp.raise_for_status()
            data = resp.content
            mime = (resp.headers.get("content-type") or "image/jpeg").split(";")[0]
        except Exception as e:  # noqa: BLE001
            raise ProblemError(502, "upstream_error", f"image fetch failed: {e}") from e
        if not data:
            raise ProblemError(502, "upstream_error", "upstream returned empty image")
        if len(data) > 20 * 1024 * 1024:
            raise ProblemError(413, "upload_too_large", "image is too large")
        etag = hashlib.sha256(data).hexdigest()
        width: int | None = None
        height: int | None = None
        try:
            with Image.open(io.BytesIO(data)) as im:
                width, height = im.size
        except Exception as e:  # noqa: BLE001
            raise ProblemError(502, "upstream_error", f"upstream returned invalid image: {e}") from e
        await db.execute(
            """
            UPDATE images
            SET data = :d, mime = :m, etag = :e, width = :w, height = :h, fetched_at = NOW()
            WHERE id = :i
            """,
            {"d": data, "m": mime, "e": etag, "w": width, "h": height, "i": image_id},
        )
        row = {**row, "data": data, "mime": mime, "etag": etag, "width": width, "height": height}
    return row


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
