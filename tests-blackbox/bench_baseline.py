#!/usr/bin/env python3
"""Deterministic baseline benchmark harness for KWhale v3 (Python oracle & Rust target).

Seeds an isolated `kwhale_test` database with reproducible synthetic data (500 tracks,
50 artists, 50 albums, 20 playlists, 5,000 events, local audio, cached image), runs
warmup + timed iterations, records p50/p95/p99 latency and process VmRSS/VmHWM, and
writes a markdown report.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import io
import math
import os
import platform
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
import wave
from pathlib import Path
from typing import Any

import asyncpg
import httpx
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = REPO_ROOT / "server"
DEFAULT_DB_URL = "postgresql://kwhale:kwhale_v3_pg@localhost:5433/kwhale_test"
DEFAULT_OUT = REPO_ROOT / "server-rs" / "docs" / "benchmarks-baseline.md"


def _normalize_pg_url(raw_url: str) -> str:
    if raw_url.startswith("postgresql+asyncpg://"):
        return "postgresql://" + raw_url[len("postgresql+asyncpg://") :]
    return raw_url


def _check_safe_db(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    db_name = parsed.path.lstrip("/").split("/")[0]
    if not db_name or (db_name == "kwhale" and os.environ.get("ALLOW_PROD_DB_TESTS") != "1"):
        raise RuntimeError(f"REFUSED: benchmark refuses to run against DB '{db_name}'")
    return db_name


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_wav(path: Path, seconds: float = 2.0) -> None:
    sr = 44100
    n = int(sr * seconds)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        buf = bytearray()
        for i in range(n):
            buf.extend(struct.pack("<h", int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sr))))
        wf.writeframes(buf)


def _make_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (400, 400), (50, 110, 190)).save(buf, format="PNG")
    return buf.getvalue()


def _proc_mem_mib(pid: int) -> tuple[float, float]:
    rss_kb = 0.0
    hwm_kb = 0.0
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = float(line.split()[1])
    except OSError:
        pass
    return round(rss_kb / 1024.0, 1), round(hwm_kb / 1024.0, 1)


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return ordered[idx]


async def _recreate_db(db_url: str) -> None:
    parsed = urllib.parse.urlparse(db_url)
    target = parsed.path.lstrip("/")
    maint = urllib.parse.urlunparse(parsed._replace(path="/postgres"))
    conn = await asyncpg.connect(maint, timeout=10)
    try:
        if target == "kwhale_test":
            await conn.execute('DROP DATABASE IF EXISTS "kwhale_test" WITH (FORCE)')
            await conn.execute('CREATE DATABASE "kwhale_test"')
    finally:
        await conn.close()


async def _seed_dataset(db_url: str, audio_path: Path, user_id: int) -> dict[str, Any]:
    conn = await asyncpg.connect(db_url, timeout=30)
    try:
        artist_ids: list[int] = []
        for i in range(50):
            aid = await conn.fetchval(
                "INSERT INTO artists (name, genre, last_seen_at) VALUES ($1, $2, NOW()) RETURNING id",
                f"Bench Artist {i:02d}",
                ["Rock", "Pop", "Electronic", "Hip-Hop", "Indie"][i % 5],
            )
            artist_ids.append(int(aid))

        album_ids: list[int] = []
        for i in range(50):
            alb = await conn.fetchval(
                "INSERT INTO albums (title, artist_id, year, track_count, last_seen_at) VALUES ($1, $2, $3, 10, NOW()) RETURNING id",
                f"Bench Album {i:02d}",
                artist_ids[i],
                2010 + (i % 16),
            )
            album_ids.append(int(alb))

        track_ids: list[int] = []
        for i in range(500):
            ai = i % 50
            tid = await conn.fetchval(
                """
                INSERT INTO tracks (title, artists, album, duration_sec, year, track_number, genre, explicit, last_seen_at)
                VALUES ($1, ARRAY[$2], $3, $4, $5, $6, $7, FALSE, NOW())
                RETURNING id
                """,
                f"Bench Track {i:03d} Horizon",
                f"Bench Artist {ai:02d}",
                f"Bench Album {ai:02d}",
                180 + (i % 90),
                2010 + (ai % 16),
                (i // 50) + 1,
                ["Rock", "Pop", "Electronic", "Hip-Hop", "Indie"][ai % 5],
            )
            tid_int = int(tid)
            track_ids.append(tid_int)
            await conn.execute(
                "INSERT INTO track_artists (track_id, artist_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
                tid_int,
                artist_ids[ai],
            )
            await conn.execute(
                """
                INSERT INTO track_sources (track_id, connector, external_id, quality_tier, mime, file_path, available)
                VALUES ($1, 'local', $2, 100, 'audio/wav', $3, TRUE)
                ON CONFLICT DO NOTHING
                """,
                tid_int,
                f"local::bench-{tid_int}.wav",
                str(audio_path),
            )

        # Favorite first 200 tracks so /v1/library/tracks?limit=50 exercises pagination.
        now = dt.datetime.now(dt.UTC)
        await conn.executemany(
            "INSERT INTO favorites (user_id, track_id, created_at) VALUES ($1, $2, $3) ON CONFLICT DO NOTHING",
            [(user_id, tid, now - dt.timedelta(seconds=idx)) for idx, tid in enumerate(track_ids[:200])],
        )

        # 20 playlists
        playlist_ids: list[int] = []
        for i in range(20):
            pid = await conn.fetchval(
                "INSERT INTO playlists (user_id, name, source) VALUES ($1, $2, 'user') RETURNING id",
                user_id,
                f"Bench Playlist {i:02d}",
            )
            playlist_ids.append(int(pid))
            await conn.executemany(
                "INSERT INTO playlist_tracks (playlist_id, track_id, position) VALUES ($1, $2, $3) ON CONFLICT DO NOTHING",
                [(int(pid), track_ids[(i * 10 + j) % 500], j) for j in range(10)],
            )

        # 5,000 events
        events = [
            (
                uuid.uuid4(),
                user_id,
                "play" if i % 4 != 0 else "complete",
                track_ids[i % 500],
                now - dt.timedelta(minutes=i),
                '{"listenedMs": 90000, "timezoneOffsetMinutes": 180}',
            )
            for i in range(5000)
        ]
        await conn.executemany(
            """
            INSERT INTO events (id, user_id, type, track_id, occurred_at, payload)
            VALUES ($1, $2, $3, $4, $5, $6::jsonb)
            ON CONFLICT DO NOTHING
            """,
            events,
        )
        return {"track_id": track_ids[0], "playlist_id": playlist_ids[0]}
    finally:
        await conn.close()


def _bench_endpoint(
    client: httpx.Client,
    method: str,
    path: str,
    *,
    warmup: int = 3,
    iters: int = 25,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    expected_statuses: tuple[int, ...] = (200,),
) -> dict[str, Any]:
    for _ in range(warmup):
        r = client.request(method, path, headers=headers, json=json_body)
        assert r.status_code in expected_statuses, f"warmup {method} {path} -> {r.status_code}: {r.text[:200]}"
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        r = client.request(method, path, headers=headers, json=json_body)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert r.status_code in expected_statuses, f"{method} {path} -> {r.status_code}: {r.text[:200]}"
        samples.append(dt_ms)
    return {
        "p50": round(_percentile(samples, 50), 2),
        "p95": round(_percentile(samples, 95), 2),
        "p99": round(_percentile(samples, 99), 2),
        "iters": iters,
    }


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True)
            .strip()
        )
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--target", choices=("python", "rust"), default="python")
    ap.add_argument("--rust-bin", type=Path, default=REPO_ROOT / "server-rs" / "target" / "release" / "kwhale-server")
    ap.add_argument("--measure-workers", action="store_true")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    label = args.label or (
        "Rust release (`kwhale-server api`)" if args.target == "rust" else "Python 3.12 / FastAPI baseline"
    )

    args.rust_bin = args.rust_bin.resolve()
    db_url = _normalize_pg_url(os.environ.get("KWHALE_TEST_DATABASE_URL", DEFAULT_DB_URL))
    _check_safe_db(db_url)
    asyncio.run(_recreate_db(db_url))

    work = Path(tempfile.mkdtemp(prefix="kwhale-bench-"))
    server_proc: subprocess.Popen[bytes] | None = None
    log_fh = None
    try:
        music_dir = work / "music"
        music_dir.mkdir(parents=True, exist_ok=True)
        audio_path = music_dir / "bench.wav"
        _write_wav(audio_path, seconds=2.0)

        port = _pick_free_port()
        env = os.environ.copy()
        env.update(
            {
                "DATABASE_URL": db_url.replace("postgresql://", "postgresql+asyncpg://", 1),
                "MUSIC_DIR": str(music_dir),
                "DATA_DIR": str(work / "data"),
                "REPLACEMENT_CACHE_DIR": str(work / "rep"),
                "UNCENSORED_STAGING_DIR": str(work / "unc"),
                "JWT_SECRET": "bench-secret-0123456789abcdef",
                "ACCOUNTS_ENC_KEY": "bench-enc-0123456789abcdef",
                "SEED_USERNAME": "admin",
                "SEED_EMAIL": "admin@bench.test",
                "SEED_PASSWORD": "bench-password-123",
                "SEED_DISPLAY_NAME": "Bench Admin",
                "PROXY_ENABLED": "false",
                "DOWNLOADER_ENABLED": "false",
                "REPLACEMENT_MODE": "shadow",
                "GIGA_EMBEDDINGS_URL": "http://127.0.0.1:9/v1/embeddings",
                "SLSKD_URL": "http://127.0.0.1:9/api/v0",
                "ICM_PARTNER_KEY": "",
                "YANDEX_MUSIC_TOKEN": "",
                "DEEPSEEK_API_KEY": "",
                "PYTHONPATH": str(SERVER_DIR),
            }
        )
        if args.target == "rust":
            env["DATABASE_URL"] = db_url
            env["KWHALE_HOST"] = "127.0.0.1"
            env["KWHALE_PORT"] = str(port)
            env["RUST_LOG"] = "warn"
            log_fh = (work / "rust-api.log").open("wb")
            server_proc = subprocess.Popen(
                [str(args.rust_bin), "api"],
                cwd=str(work),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
        else:
            venv_py = SERVER_DIR / ".venv" / "bin" / "python3"
            log_fh = (work / "uvicorn.log").open("wb")
            server_proc = subprocess.Popen(
                [str(venv_py), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(SERVER_DIR),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"{base_url}/v1/health", timeout=1.0).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError(f"{args.target} server failed to become healthy for benchmark")

        with httpx.Client(base_url=base_url, timeout=20.0) as client:
            login_r = client.post(
                "/v1/auth/login",
                json={"email": "admin@bench.test", "password": "bench-password-123"},
            )
            login_r.raise_for_status()
            login_body = login_r.json()
            hdr = {"Authorization": f"Bearer {login_body['accessToken']}"}
            user_id = int(login_body["user"]["id"])

            seeded = asyncio.run(_seed_dataset(db_url, audio_path, user_id))
            tid = seeded["track_id"]
            pid = seeded["playlist_id"]

            # Create a real cached cover image + share link through HTTP.
            cov_r = client.post(
                f"/v1/playlists/{pid}/cover",
                headers=hdr,
                files={"file": ("cover.png", _make_png(), "image/png")},
            )
            cov_r.raise_for_status()
            pl_detail = client.get(f"/v1/playlists/{pid}", headers=hdr).json()
            image_id = (pl_detail.get("cover") or {}).get("id") or "placeholder"

            share_r = client.post("/v1/share", headers=hdr, json={"kind": "track", "id": str(tid)})
            share_r.raise_for_status()
            share_id = share_r.json()["id"]

            rss_before, hwm_before = _proc_mem_mib(server_proc.pid)
            cases = [
                ("GET /v1/health", "GET", "/v1/health", None, None, (200,), args.iters),
                (
                    "POST /v1/auth/login",
                    "POST",
                    "/v1/auth/login",
                    None,
                    {"email": "admin@bench.test", "password": "bench-password-123"},
                    (200,),
                    min(args.iters, 10),
                ),
                ("GET /v1/library/tracks?limit=50", "GET", "/v1/library/tracks?limit=50", hdr, None, (200,), args.iters),
                ("GET /v1/library/revision", "GET", "/v1/library/revision", hdr, None, (200,), args.iters),
                (
                    "GET /v1/tracks/{id}/stream (Range 64K)",
                    "GET",
                    f"/v1/tracks/{tid}/stream",
                    {**hdr, "Range": "bytes=0-65535"},
                    None,
                    (206,),
                    args.iters,
                ),
                (
                    f"GET /v1/images/{image_id}?size=md",
                    "GET",
                    f"/v1/images/{image_id}?size=md",
                    None,
                    None,
                    (200,),
                    args.iters,
                ),
                ("GET /v1/home", "GET", "/v1/home", hdr, None, (200,), args.iters),
                ("GET /v1/mixes", "GET", "/v1/mixes", hdr, None, (200,), args.iters),
                ("GET /v1/search?q=Horizon", "GET", "/v1/search?q=Horizon", hdr, None, (200,), args.iters),
                (
                    "GET /share/card/{id}.png",
                    "GET",
                    f"/share/card/{share_id}.png",
                    None,
                    None,
                    (200,),
                    min(args.iters, 10),
                ),
            ]
            rows = []
            for case_label, method, path, req_hdr, body, ok_codes, n_iters in cases:
                stats = _bench_endpoint(
                    client,
                    method,
                    path,
                    iters=n_iters,
                    headers=req_hdr,
                    json_body=body,
                    expected_statuses=ok_codes,
                )
                rows.append((case_label, stats))
            rss_after, hwm_after = _proc_mem_mib(server_proc.pid)

        worker_mem: dict[str, tuple[float, float]] = {}
        if args.target == "rust" and args.measure_workers:
            for role in ("downloader", "indexer", "replacement"):
                w_env = env.copy()
                w_env["DATABASE_URL"] = db_url
                w_env["RUST_LOG"] = "warn"
                wp = subprocess.Popen(
                    [str(args.rust_bin), role],
                    cwd=str(work),
                    env=w_env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                time.sleep(2.5)
                worker_mem[role] = _proc_mem_mib(wp.pid)
                wp.terminate()
                try:
                    wp.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    wp.kill()
                    wp.wait(timeout=5)

        now_str = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
        lines = [
            f"# KWhale v3 Benchmarks ({label})",
            "",
            f"- **Date:** {now_str}",
            f"- **Commit:** `{_git_sha()}`",
            f"- **Target:** `{args.target}`"
            + (f" (`{args.rust_bin.name}`)" if args.target == "rust" else f" (Python `{sys.version.split()[0]}`)"),
            f"- **Platform:** `{platform.system()} {platform.release()} {platform.machine()}`",
            f"- **CPUs:** `{os.cpu_count()}`",
            "- **Dataset:** isolated `kwhale_test` — 500 tracks, 50 artists, 50 albums, 200 favorites, 20 playlists, 5,000 events, local WAV, cached cover PNG",
            f"- **Process memory (`api`):** VmRSS `{rss_before} MiB` → `{rss_after} MiB` (peak VmHWM `{hwm_after} MiB`, pre-bench `{hwm_before} MiB`)",
        ]
        for role, (wrss, whwm) in worker_mem.items():
            lines.append(f"- **Process memory (`{role}`):** VmRSS `{wrss} MiB` (peak VmHWM `{whwm} MiB`)")
        lines.extend(
            [
                f"- **Reproduction:** `cd kwhale-v3 && server/.venv/bin/python3 tests-blackbox/bench_baseline.py --target {args.target}`",
                "",
                "| Endpoint | Iterations | p50 (ms) | p95 (ms) | p99 (ms) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for label, stats in rows:
            lines.append(
                f"| `{label}` | {stats['iters']} | {stats['p50']:.2f} | {stats['p95']:.2f} | {stats['p99']:.2f} |"
            )
        lines.append("")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(lines), encoding="utf-8")
        print(f"Wrote baseline report to {args.out}")
        print("\n".join(lines))
        return 0
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait(timeout=5)
        if log_fh is not None:
            log_fh.close()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
