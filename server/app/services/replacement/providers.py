"""Candidate discovery and download adapters for Soulseek, VK, and SoundCloud."""

from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path
from typing import Any

from ... import db
from ...connectors import get_connector
from .. import source_accounts
from ..soulseek_client import SoulseekClient
from .selection import (
    dedupe_and_group_peers,
    score_and_filter_candidates,
    strip_version_words,
)

log = logging.getLogger("kwhale.replacement.providers")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def build_search_query(track: dict[str, Any], kind: str) -> str:
    artists = list(track.get("artists") or [])
    artist = artists[0] if artists else ""
    title = str(track.get("title") or "")
    if kind == "wrong_version":
        title = strip_version_words(title)
    parts = [p.strip() for p in (artist, title) if p and p.strip()]
    return " ".join(parts)


def build_search_queries(track: dict[str, Any], kind: str) -> list[str]:
    """Base query variants in priority order (clean title without brackets/version words).

    Mirrors spec-test case3 `[f"{artist} {base_title}", base_title]` so streaming
    connectors find clean-title uploads even when canonical title has qualifiers.
    """
    artists = [str(a).strip() for a in (track.get("artists") or []) if str(a).strip()]
    artist = artists[0] if artists else ""
    title = str(track.get("title") or "").strip()
    clean_title = strip_version_words(title).strip(" -|+/,") or title
    candidates_q: list[str] = [f"{artist} {clean_title}".strip(), clean_title]
    out: list[str] = []
    for q in candidates_q:
        if q and q not in out:
            out.append(q)
    return out[:2]


def build_fallback_queries(track: dict[str, Any], kind: str) -> list[str]:
    """Kept for compatibility: simplified queries beyond the primary search query."""
    primary = build_search_query(track, kind)
    return [q for q in build_search_queries(track, kind) if q != primary][:2]


async def fetch_streaming_durations(track_id: int) -> list[float]:
    """Canonical duration hints from streaming metadata of this track and its ISRC."""
    rows = await db.fetch_all(
        """
        SELECT DISTINCT m.duration_sec
        FROM track_source_metadata m
        JOIN tracks t ON t.id = :t
        WHERE m.duration_sec IS NOT NULL
          AND m.duration_sec > 0
          AND (
              (m.track_id = t.id AND m.connector IN ('yandex', 'icm', 'deezer', 'ytmusic'))
              OR (
                  t.isrc IS NOT NULL AND t.isrc <> ''
                  AND upper(m.isrc) = upper(t.isrc)
                  AND m.connector IN ('yandex', 'icm', 'deezer', 'ytmusic', 'qobuz', 'tidal', 'zvuk')
              )
          )
        """,
        {"t": track_id},
    )
    return [float(r["duration_sec"]) for r in rows if r.get("duration_sec")]


async def _search_soulseek(
    slsk_client: SoulseekClient,
    query: str,
    *,
    kind: str,
    limit: int = 500,
) -> list[dict[str, Any]]:
    if not slsk_client.configured():
        return []
    try:
        items = await slsk_client.search(query, timeout_s=15.0, limit_files=limit)
    except Exception as exc:  # noqa: BLE001
        log.warning("soulseek search failed for %r: %s", query, exc)
        return []
    out: list[dict[str, Any]] = []
    for it in items:
        ext = str(it.get("ext") or "").lower().lstrip(".")
        if kind in ("quality_scan", "bad_quality") and ext not in ("flac", "wav", "alac"):
            continue
        origin = {
            "username": it["username"],
            "filename": it["filename"],
            "size": it.get("size"),
            "length_sec": it.get("length_sec"),
            "bitrate_kbps": it.get("bitrate_kbps"),
            "ext": ext,
            "query": query,
            "queue_length": it.get("queue_length"),
            "has_free_upload_slot": it.get("has_free_upload_slot"),
            "upload_speed": it.get("upload_speed"),
        }
        out.append(
            {
                "source": "soulseek",
                "external_ref": f"{it['username']}::{it['filename']}",
                "title": "",
                "artists": [],
                "duration_sec": float(it.get("length_sec") or 0.0),
                "bitrate_kbps": it.get("bitrate_kbps"),
                "ext": ext,
                "quality_tier": 85 if ext in ("flac", "wav", "alac") else 65,
                "origin": origin,
            }
        )
    return out


async def _search_connector(
    connector_name: str,
    query: str,
    *,
    limit: int = 15,
) -> list[dict[str, Any]]:
    conn = get_connector(connector_name)
    if conn is None:
        return []
    if connector_name == "vk":
        try:
            enabled = await source_accounts.enabled_connectors()
        except Exception:  # noqa: BLE001
            enabled = set()
        if "vk" not in enabled:
            log.info("replacement: vk connector disabled in source_accounts; skipping")
            return []
    try:
        if not await conn.is_available():
            return []
        metas = await conn.search(query, limit=limit)
    except Exception as exc:  # noqa: BLE001
        log.warning("replacement: %s search failed for %r: %s", connector_name, query, exc)
        return []

    out: list[dict[str, Any]] = []
    for m in metas:
        ext_guess = "m4a" if connector_name == "soundcloud" else "mp3"
        out.append(
            {
                "source": connector_name,
                "external_ref": str(m.external_id),
                "title": str(m.title or ""),
                "artists": list(m.artists or []),
                "duration_sec": float(m.duration_sec or 0.0),
                "bitrate_kbps": None,
                "ext": ext_guess,
                "quality_tier": int(m.quality_tier or 0),
                "origin": {
                    "connector": connector_name,
                    "external_id": str(m.external_id),
                    "query": query,
                    "connector_title": str(m.title or ""),
                    "isrc": m.isrc,
                    "album": m.album,
                },
            }
        )
    return out


async def collect_candidates(
    track: dict[str, Any],
    kind: str,
    slsk_client: SoulseekClient,
) -> list[dict[str, Any]]:
    """Collect, score, filter, and peer-dedupe candidates according to job kind.

    Streaming connectors (VK, SoundCloud) are queried on both base variants
    (`artist + clean_title`, `clean_title`) for strong pool coverage (as in spec-test).
    Soulseek is queried first on the primary variant and topped up with subsequent
    variants only when fewer than 3 Soulseek items were found (Batch-1 quota = 3),
    avoiding wasted 18s search-interval waits on tracks already rich in Soulseek hits.
    """
    queries = build_search_queries(track, kind)
    if not queries:
        return []

    raw_stream: list[dict[str, Any]] = []
    if kind in ("censored", "wrong_version"):
        for q in queries[:2]:
            raw_stream.extend(await _search_connector("vk", q, limit=10))
            raw_stream.extend(await _search_connector("soundcloud", q, limit=10))

    raw_slsk = await _search_soulseek(slsk_client, queries[0], kind=kind)
    pool = dedupe_and_group_peers(
        score_and_filter_candidates(track, [*raw_slsk, *raw_stream], kind=kind)
    )
    slsk_count = sum(1 for c in pool if c.get("source") == "soulseek")

    for q in queries[1:]:
        if slsk_count >= 3:
            break
        extra_raw = await _search_soulseek(slsk_client, q, kind=kind)
        if not extra_raw:
            continue
        extra_scored = score_and_filter_candidates(track, extra_raw, kind=kind)
        pool = dedupe_and_group_peers([*pool, *extra_scored])
        slsk_count = sum(1 for c in pool if c.get("source") == "soulseek")

    return pool


async def download_candidate(
    cand: dict[str, Any],
    dest_dir: Path,
    slsk_client: SoulseekClient,
    *,
    slsk_timeout_s: float = 600.0,
) -> tuple[Path | None, str | None, dict[str, Any]]:
    """Download a candidate into dest_dir; returns (local_path, sha256, meta)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    source = str(cand.get("source") or "")
    origin = dict(cand.get("origin") or {})

    if source == "soulseek":
        primary_peer = {
            "username": origin.get("username"),
            "filename": origin.get("filename"),
            "size": origin.get("size"),
        }
        fallbacks = list(cand.get("fallback_peers") or [])
        local, status, used_peer = await slsk_client.download_with_fallbacks(
            primary_peer,
            fallbacks,
            timeout_s=slsk_timeout_s,
            poll_s=5.0,
        )
        if local is None:
            return None, None, {"download_status": "failed", "error": status}
        ext = local.suffix.lower() or f".{cand.get('ext') or 'flac'}"
        cid = str(cand.get("candidate_id") or "slsk")
        staged = dest_dir / f"{cid}{ext}"
        try:
            if staged.exists():
                staged.unlink()
            shutil.copy2(local, staged)
        except OSError as exc:
            return None, None, {"download_status": "failed", "error": f"copy_error:{exc}"}
        sha = sha256_file(staged)
        return (
            staged,
            sha,
            {
                "download_status": "ok",
                "bytes": staged.stat().st_size,
                "used_peer": used_peer,
            },
        )

    # VK / SoundCloud via app.connectors
    conn = get_connector(source)
    if conn is None:
        return None, None, {"download_status": "failed", "error": f"connector_missing:{source}"}
    ext_id = str(origin.get("external_id") or cand.get("external_ref") or "")
    if not ext_id:
        return None, None, {"download_status": "failed", "error": "missing_external_id"}
    try:
        got = await conn.download(ext_id, dest_dir)
    except Exception as exc:  # noqa: BLE001
        return None, None, {"download_status": "failed", "error": f"download_exc:{exc}"}
    if not got:
        return None, None, {"download_status": "failed", "error": "download_returned_none"}
    downloaded_path, mime = got
    if not downloaded_path.is_file() or downloaded_path.stat().st_size <= 0:
        return None, None, {"download_status": "failed", "error": "empty_downloaded_file"}
    sha = sha256_file(downloaded_path)
    return (
        downloaded_path,
        sha,
        {
            "download_status": "ok",
            "bytes": downloaded_path.stat().st_size,
            "mime": mime,
        },
    )
