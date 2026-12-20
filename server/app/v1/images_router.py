"""KWhale v1 image endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Header, Query, Response

from ..errors import ProblemError
from .images import get_image, get_image_meta

router = APIRouter(prefix="/images", tags=["images"])


def _etag_matches(header_val: str | None, etag: str | None) -> bool:
    if not header_val or not etag:
        return False
    target = etag.strip().removeprefix("W/").strip().strip('"')
    for part in header_val.split(","):
        cand = part.strip().removeprefix("W/").strip().strip('"')
        if cand == target or cand == "*":
            return True
    return False


@router.get("/{imageId}")
async def image(
    imageId: str,
    size: str = Query("md"),
    if_none_match: str | None = Header(None, alias="If-None-Match"),
) -> Response:
    if size not in ("xs", "sm", "md", "lg", "original"):
        raise ProblemError(400, "validation_failed", "invalid image size")
    if if_none_match:
        meta = await get_image_meta(imageId, size)
        if meta is not None and _etag_matches(if_none_match, meta[0]):
            return Response(status_code=304, headers={"ETag": meta[0]})
    response = await get_image(imageId, size)
    etag = response.headers.get("ETag")
    if _etag_matches(if_none_match, etag):
        return Response(status_code=304, headers={"ETag": etag})
    return response
