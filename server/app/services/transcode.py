"""Pre-encoded WebM Opus working libraries (160 / 96 / 64 kbps).

Originals in ``data/music/`` remain untouched. Derived files live under::

    {music_dir}/_transcode/v1/{bitrate}/{track_id % 100:02d}/{track_id}.webm

Each file uses ``-cues_to_front 1`` so players seeking via HTTP Range never
need a tail fetch before playback starts.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

from .. import db
from ..config import settings

log = logging.getLogger("kwhale.transcode")

TRANSCODE_VERSION = "v1"
PROFILES: dict[str, int] = {
    "high": 160,
    "normal": 96,
    "low": 64,
}
PROFILE_ALIASES: dict[str, str] = {
    "original": "original",
    "high": "high",
    "160": "high",
    "160k": "high",
    "opus160": "high",
    "normal": "normal",
    "96": "normal",
    "96k": "normal",
    "opus96": "normal",
    "low": "low",
    "64": "low",
    "64k": "low",
    "opus64": "low",
}
REPRESENTATION_BY_PROFILE: dict[str, str] = {
    "original": "original",
    "high": "opus160",
    "normal": "opus96",
    "low": "opus64",
}

_locks: dict[tuple[int, str], asyncio.Lock] = {}
_bg_queue: asyncio.Queue[tuple[int, Path]] | None = None
_bg_workers: list[asyncio.Task[None]] = []
_BG_WORKER_COUNT = 2


def normalize_quality(raw: str | None) -> str | None:
    """Normalize quality query/path value to original|high|normal|low, or None if invalid."""
    if raw is None:
        return "original"
    return PROFILE_ALIASES.get(raw.strip().lower())


def representation_header(profile: str) -> str:
    return REPRESENTATION_BY_PROFILE.get(profile, "original")


def transcode_root() -> Path:
    return Path(settings.music_dir) / "_transcode" / TRANSCODE_VERSION


def transcode_path(track_id: int, profile: str) -> Path:
    bitrate = PROFILES[profile]
    shard = f"{int(track_id) % 100:02d}"
    return transcode_root() / str(bitrate) / shard / f"{int(track_id)}.webm"


def _is_fresh(dst: Path, src: Path) -> bool:
    try:
        dst_st = dst.stat()
        src_st = src.stat()
    except OSError:
        return False
    return dst_st.st_size > 0 and dst_st.st_mtime >= src_st.st_mtime


def _lock_for(track_id: int, profile: str) -> asyncio.Lock:
    key = (int(track_id), profile)
    lock = _locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _locks[key] = lock
    return lock


def _ffmpeg_cmd(src: Path, tmp_dst: Path, bitrate: int) -> list[str]:
    return [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(src),
        "-map",
        "0:a:0",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-vn",
        "-sn",
        "-dn",
        "-c:a",
        "libopus",
        "-b:a",
        f"{bitrate}k",
        "-vbr",
        "on",
        "-compression_level",
        "10",
        "-application",
        "audio",
        "-frame_duration",
        "20",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-f",
        "webm",
        "-cues_to_front",
        "1",
        str(tmp_dst),
    ]


def _run_ffmpeg_sync(src: Path, dst: Path, bitrate: int) -> bool:
    """Run one single-threaded ffmpeg transcode atomically."""
    if not shutil.which("ffmpeg"):
        log.warning("ffmpeg not installed; skipping transcode for %s", src)
        return False
    try:
        if not src.is_file() or src.stat().st_size < 256:
            return False
    except OSError:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f".{dst.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        proc = subprocess.run(
            _ffmpeg_cmd(src, tmp_path, bitrate),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if proc.returncode != 0:
            log.warning("ffmpeg transcode %s (%sk) failed: %s", src, bitrate, (proc.stderr or "").strip()[:300])
            tmp_path.unlink(missing_ok=True)
            return False
        if not tmp_path.is_file() or tmp_path.stat().st_size <= 0:
            tmp_path.unlink(missing_ok=True)
            return False
        os.replace(tmp_path, dst)
        return True
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("ffmpeg transcode %s (%sk) error: %s", src, bitrate, exc)
        tmp_path.unlink(missing_ok=True)
        return False


async def ensure_transcoded(track_id: int, src_path: str | Path, profile: str) -> Path | None:
    """Return a fresh WebM Opus path for (track_id, profile), transcoding on demand if needed."""
    canon = normalize_quality(profile)
    if canon is None or canon == "original":
        return None
    src = Path(src_path)
    dst = transcode_path(track_id, canon)
    if _is_fresh(dst, src):
        return dst
    lock = _lock_for(track_id, canon)
    try:
        async with lock:
            if _is_fresh(dst, src):
                return dst
            ok = await asyncio.to_thread(_run_ffmpeg_sync, src, dst, PROFILES[canon])
            return dst if ok and dst.is_file() else None
    finally:
        if not lock.locked():
            _locks.pop((int(track_id), canon), None)


def cleanup_track_transcodes(track_id: int) -> int:
    """Delete all derived WebM Opus files for track_id."""
    removed = 0
    for profile in PROFILES:
        p = transcode_path(track_id, profile)
        if p.exists():
            try:
                p.unlink()
                removed += 1
            except OSError as exc:
                log.debug("transcode cleanup %s: %s", p, exc)
    return removed


async def _bg_worker_loop(queue: asyncio.Queue[tuple[int, Path]]) -> None:
    while True:
        track_id, src = await queue.get()
        try:
            for profile in ("high", "normal", "low"):
                dst = transcode_path(track_id, profile)
                if _is_fresh(dst, src):
                    continue
                await ensure_transcoded(track_id, src, profile)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — background transcode never kills worker
            log.warning("background transcode failed for track %s: %s", track_id, exc)
        finally:
            queue.task_done()


def enqueue_transcode(track_id: int, src_path: str | Path) -> None:
    """Schedule non-blocking generation of all 3 WebM Opus profiles via a bounded 2-worker queue."""
    global _bg_queue
    src = Path(src_path)
    try:
        if not src.is_file() or src.stat().st_size < 256 or not shutil.which("ffmpeg"):
            return
    except OSError:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if _bg_queue is None:
        _bg_queue = asyncio.Queue(maxsize=2048)
    if not _bg_workers or all(t.done() for t in _bg_workers):
        _bg_workers.clear()
        for _ in range(_BG_WORKER_COUNT):
            _bg_workers.append(loop.create_task(_bg_worker_loop(_bg_queue)))
    try:
        _bg_queue.put_nowait((int(track_id), src))
    except asyncio.QueueFull:
        log.warning("transcode background queue full; skipping track %s", track_id)


async def stop_worker() -> None:
    for task in list(_bg_workers):
        if not task.done():
            task.cancel()
    if _bg_workers:
        await asyncio.gather(*_bg_workers, return_exceptions=True)
    _bg_workers.clear()


async def backfill_all(*, workers: int = 2, profiles: tuple[str, ...] = ("high", "normal", "low")) -> dict[str, int]:
    """Transcode every available local track into the requested WebM Opus profiles."""
    try:
        os.nice(10)
    except OSError:
        pass
    rows = await db.fetch_all(
        """
        SELECT DISTINCT ON (s.track_id) s.track_id, s.file_path
        FROM track_sources s
        WHERE s.connector = 'local' AND s.available AND s.file_path IS NOT NULL
        ORDER BY s.track_id, s.permanent DESC, s.quality_tier DESC, s.id DESC
        """
    )
    total = len(rows)
    log.info("transcode backfill starting: %d local tracks, workers=%d, profiles=%s", total, workers, profiles)
    stats = {"total": total, "encoded": 0, "skipped": 0, "failed": 0, "tracks_done": 0}
    eff_workers = max(1, min(4, int(workers)))
    queue: asyncio.Queue[tuple[int, Path]] = asyncio.Queue()
    for r in rows:
        queue.put_nowait((int(r["track_id"]), Path(r["file_path"])))

    progress_lock = asyncio.Lock()

    async def _worker() -> None:
        while True:
            try:
                tid, src = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                if not src.is_file():
                    stats["skipped"] += len(profiles)
                else:
                    for prof in profiles:
                        dst = transcode_path(tid, prof)
                        if _is_fresh(dst, src):
                            stats["skipped"] += 1
                            continue
                        ok = await asyncio.to_thread(_run_ffmpeg_sync, src, dst, PROFILES[prof])
                        if ok:
                            stats["encoded"] += 1
                        else:
                            stats["failed"] += 1
            finally:
                async with progress_lock:
                    stats["tracks_done"] += 1
                    if stats["tracks_done"] % 100 == 0 or stats["tracks_done"] == total:
                        log.info(
                            "transcode progress: %d/%d tracks (encoded=%d skipped=%d failed=%d)",
                            stats["tracks_done"],
                            total,
                            stats["encoded"],
                            stats["skipped"],
                            stats["failed"],
                        )
                queue.task_done()

    await asyncio.gather(*(_worker() for _ in range(eff_workers)))
    log.info("transcode backfill done: %s", stats)
    return stats


async def _cli() -> None:
    parser = argparse.ArgumentParser(description="KWhale WebM Opus transcoder")
    parser.add_argument("--backfill", action="store_true", help="encode all local tracks")
    parser.add_argument("--workers", type=int, default=2, help="concurrent 1-thread ffmpeg workers (default: 2)")
    parser.add_argument(
        "--profiles",
        default="high,normal,low",
        help="comma-separated profiles (high,normal,low)",
    )
    args = parser.parse_args()
    if not args.backfill:
        parser.error("specify --backfill")
    profiles = tuple(p.strip().lower() for p in args.profiles.split(",") if p.strip().lower() in PROFILES)
    if not profiles:
        parser.error("no valid profiles requested")
    object.__setattr__(settings, "db_statement_timeout_ms", 0)
    await db.apply_schema()
    try:
        await backfill_all(workers=args.workers, profiles=profiles)
    finally:
        await db.close_engine()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(_cli())
