"""Shared black-box HTTP + Postgres contract test harness for KWhale v3.

Runs identically against the Python reference server (default, auto-spawned on an
ephemeral port) or any already-running target (e.g. Rust `kwhale-server`) via
`KWHALE_BASE_URL=http://127.0.0.1:19002`.

Never imports `app.*`. Strictly refuses to run against the live `kwhale` database.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = REPO_ROOT / "server"
DEFAULT_TEST_DB_URL = "postgresql://kwhale:kwhale_v3_pg@localhost:5433/kwhale_test"

TEST_JWT_SECRET = "bb-test-jwt-secret-0123456789abcdef"
TEST_ENC_KEY = "bb-test-enc-key-0123456789abcdef"
TEST_SEED_USERNAME = "admin"
TEST_SEED_EMAIL = "admin@bb.test"
TEST_SEED_PASSWORD = "bb-admin-password-123"


def _normalize_pg_url(raw_url: str) -> str:
    """Convert SQLAlchemy URLs (`postgresql+asyncpg://...`) to plain `postgresql://`."""
    if raw_url.startswith("postgresql+asyncpg://"):
        return "postgresql://" + raw_url[len("postgresql+asyncpg://") :]
    return raw_url


def _resolve_test_db_url() -> str:
    raw = os.environ.get("KWHALE_TEST_DATABASE_URL", DEFAULT_TEST_DB_URL)
    url = _normalize_pg_url(raw)
    parsed = urllib.parse.urlparse(url)
    db_name = parsed.path.lstrip("/").split("/")[0]
    if not db_name:
        raise RuntimeError(f"KWHALE_TEST_DATABASE_URL has no database name: {url}")
    if db_name == "kwhale" and os.environ.get("ALLOW_PROD_DB_TESTS") != "1":
        raise RuntimeError(
            "REFUSED: black-box tests target the live production database 'kwhale'. "
            "Use 'kwhale_test' via KWHALE_TEST_DATABASE_URL."
        )
    return url


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_sample_png(width: int = 300, height: int = 300, color: tuple[int, int, int] = (44, 102, 178)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color)
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_sample_audio(dest: Path) -> Path:
    """Generate a valid ~1.2s audio file via ffmpeg (MP3 fallback to WAV)."""
    if shutil.which("ffmpeg"):
        res = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1.2",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-b:a",
                "128k",
                str(dest),
            ],
            check=False,
        )
        if res.returncode == 0 and dest.is_file() and dest.stat().st_size > 1000:
            return dest
    wav_path = dest.with_suffix(".wav")
    import math
    import struct
    import wave

    sr = 44100
    nframes = int(sr * 1.2)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(nframes):
            val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(frames)
    return wav_path


def _ensure_clean_test_db(db_url: str) -> None:
    parsed = urllib.parse.urlparse(db_url)
    target_db = parsed.path.lstrip("/")
    maint_url = urllib.parse.urlunparse(parsed._replace(path="/postgres"))

    async def _run() -> None:
        conn = await asyncpg.connect(maint_url, timeout=10)
        try:
            if target_db == "kwhale_test":
                await conn.execute('DROP DATABASE IF EXISTS "kwhale_test" WITH (FORCE)')
                await conn.execute('CREATE DATABASE "kwhale_test"')
            else:
                exists = await conn.fetchval(
                    "SELECT 1 FROM pg_database WHERE datname = $1", target_db
                )
                if not exists:
                    await conn.execute(f'CREATE DATABASE "{target_db}"')
        finally:
            await conn.close()

    asyncio.run(_run())


class DbHelper:
    """Simple synchronous wrapper around asyncpg for direct DB contract checks."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def _run(self, coro):
        return asyncio.run(coro)

    def fetch_one(self, sql: str, *args: Any) -> dict[str, Any] | None:
        async def _op():
            conn = await asyncpg.connect(self.dsn, timeout=10)
            try:
                row = await conn.fetchrow(sql, *args)
                return dict(row) if row is not None else None
            finally:
                await conn.close()

        return self._run(_op())

    def fetch_all(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        async def _op():
            conn = await asyncpg.connect(self.dsn, timeout=10)
            try:
                rows = await conn.fetch(sql, *args)
                return [dict(r) for r in rows]
            finally:
                await conn.close()

        return self._run(_op())

    def fetch_val(self, sql: str, *args: Any) -> Any:
        async def _op():
            conn = await asyncpg.connect(self.dsn, timeout=10)
            try:
                return await conn.fetchval(sql, *args)
            finally:
                await conn.close()

        return self._run(_op())

    def execute(self, sql: str, *args: Any) -> str:
        async def _op():
            conn = await asyncpg.connect(self.dsn, timeout=10)
            try:
                return await conn.execute(sql, *args)
            finally:
                await conn.close()

        return self._run(_op())

    def seed_track(
        self,
        title: str,
        artists: list[str] | None = None,
        album: str | None = "Test Album",
        duration_sec: int = 180,
        year: int = 2024,
        genre: str = "Rock",
        isrc: str | None = None,
        local_path: Path | None = None,
        mime: str = "audio/mpeg",
        cover_url: str | None = None,
    ) -> int:
        artists_val = artists or ["Test Artist"]
        row = self.fetch_one(
            """
            INSERT INTO tracks (title, artists, album, duration_sec, year, track_number, genre, explicit, isrc, cover_url, last_seen_at)
            VALUES ($1, $2::text[], $3, $4, $5, 1, $6, FALSE, $7, $8, NOW())
            RETURNING id
            """,
            title,
            artists_val,
            album,
            duration_sec,
            year,
            genre,
            isrc,
            cover_url,
        )
        assert row is not None
        tid = int(row["id"])
        if local_path is not None:
            self.execute(
                """
                INSERT INTO track_sources (track_id, connector, external_id, quality_tier, mime, file_path, available)
                VALUES ($1, 'local', $2, 100, $3, $4, TRUE)
                ON CONFLICT (connector, external_id) DO NOTHING
                """,
                tid,
                f"local::bb-{tid}-{local_path.name}",
                mime,
                str(local_path),
            )
        return tid


def _start_stub_server(cover_png: bytes, audio_bytes: bytes) -> tuple[ThreadingHTTPServer, str]:
    class StubHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length > 0 else b"{}"
            if self.path == "/v1/embeddings":
                try:
                    data = json.loads(body.decode("utf-8"))
                except ValueError:
                    data = {}
                inputs = data.get("input") or [""]
                if isinstance(inputs, str):
                    inputs = [inputs]
                vec = [0.0] * 1024
                vec[0] = 1.0
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"object": "embedding", "index": i, "embedding": vec}
                            for i in range(len(inputs))
                        ],
                    },
                )
                return
            if self.path.startswith("/api/v0/searches"):
                self._send_json(200, {"id": "stub-search-1", "isComplete": True, "state": "Completed"})
                return
            self._send_json(404, {"error": "not found"})

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/cover"):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(cover_png)))
                self.end_headers()
                self.wfile.write(cover_png)
                return
            if self.path.startswith("/audio"):
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(audio_bytes)))
                self.end_headers()
                self.wfile.write(audio_bytes)
                return
            if self.path == "/api/v0/application":
                self._send_json(
                    200,
                    {"server": {"isLoggedIn": True, "isConnected": True, "state": "Connected, LoggedIn"}},
                )
                return
            if self.path == "/api/v0/server":
                self._send_json(
                    200,
                    {"isLoggedIn": True, "isConnected": True, "state": "Connected, LoggedIn"},
                )
                return
            if self.path.endswith("/responses"):
                self._send_json(200, [])
                return
            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


@pytest.fixture(scope="session")
def test_db_url() -> str:
    url = _resolve_test_db_url()
    if not os.environ.get("KWHALE_BASE_URL"):
        _ensure_clean_test_db(url)
    return url


@pytest.fixture(scope="session")
def db(test_db_url: str) -> DbHelper:
    return DbHelper(test_db_url)


@pytest.fixture(scope="session")
def work_dir() -> Path:
    d = Path(tempfile.mkdtemp(prefix="kwhale-bb-"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="session")
def sample_png() -> bytes:
    return _make_sample_png()


@pytest.fixture(scope="session")
def sample_audio(work_dir: Path) -> Path:
    return _make_sample_audio(work_dir / "sample.mp3")


@pytest.fixture(scope="session")
def stub_url(sample_png: bytes, sample_audio: Path) -> str:
    srv, url = _start_stub_server(sample_png, sample_audio.read_bytes())
    yield url
    srv.shutdown()
    srv.server_close()


@pytest.fixture(scope="session")
def music_dir(work_dir: Path) -> Path:
    env_music = os.environ.get("KWHALE_BB_MUSIC_DIR")
    if env_music:
        p = Path(env_music)
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = work_dir / "music"
    p.mkdir(parents=True, exist_ok=True)
    return p


@pytest.fixture(scope="session")
def base_url(test_db_url: str, work_dir: Path, music_dir: Path, stub_url: str) -> str:
    external = os.environ.get("KWHALE_BASE_URL")
    if external:
        yield external.rstrip("/")
        return

    port = _pick_free_port()
    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "replacement-cache").mkdir(parents=True, exist_ok=True)
    (work_dir / "uncensored").mkdir(parents=True, exist_ok=True)

    sa_url = test_db_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    env = os.environ.copy()
    env.update(
        {
            "DATABASE_URL": sa_url,
            "MUSIC_DIR": str(music_dir),
            "DATA_DIR": str(data_dir),
            "REPLACEMENT_CACHE_DIR": str(work_dir / "replacement-cache"),
            "UNCENSORED_STAGING_DIR": str(work_dir / "uncensored"),
            "JWT_SECRET": TEST_JWT_SECRET,
            "ACCOUNTS_ENC_KEY": TEST_ENC_KEY,
            "SEED_USERNAME": TEST_SEED_USERNAME,
            "SEED_EMAIL": TEST_SEED_EMAIL,
            "SEED_PASSWORD": TEST_SEED_PASSWORD,
            "SEED_DISPLAY_NAME": "BB Admin",
            "PROXY_ENABLED": "false",
            "DOWNLOADER_ENABLED": "false",
            "REPLACEMENT_MODE": "shadow",
            "GIGA_EMBEDDINGS_URL": f"{stub_url}/v1/embeddings",
            "SLSKD_URL": f"{stub_url}/api/v0",
            "SLSKD_API_KEY": "bb-slskd-key",
            "ICM_PARTNER_KEY": "",
            "YANDEX_MUSIC_TOKEN": "",
            "DEEPSEEK_API_KEY": "",
            "PYTHONPATH": str(SERVER_DIR),
        }
    )

    venv_py = SERVER_DIR / ".venv" / "bin" / "python3"
    py_bin = str(venv_py) if venv_py.is_file() else sys.executable
    cmd = [py_bin, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)]

    log_file = (work_dir / "server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(SERVER_DIR), env=env, stdout=log_file, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"

    deadline = time.monotonic() + 30.0
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_file.close()
            tail = (work_dir / "server.log").read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"Target server exited early ({proc.returncode}):\n{tail}")
        try:
            r = httpx.get(f"{url}/v1/health", timeout=1.0)
            if r.status_code == 200:
                ready = True
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.2)

    if not ready:
        proc.terminate()
        log_file.close()
        tail = (work_dir / "server.log").read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"Target server did not become healthy in 30s:\n{tail}")

    yield url
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    log_file.close()


@pytest.fixture(scope="session")
def http(base_url: str) -> httpx.Client:
    with httpx.Client(base_url=base_url, timeout=15.0) as client:
        yield client


@pytest.fixture(scope="session")
def admin_headers(http: httpx.Client) -> dict[str, str]:
    r = http.post(
        "/v1/auth/login",
        json={"email": TEST_SEED_EMAIL, "password": TEST_SEED_PASSWORD},
    )
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['accessToken']}"}


@pytest.fixture(scope="session")
def user_headers(http: httpx.Client, admin_headers: dict[str, str]) -> dict[str, str]:
    inv = http.post("/admin/api/invites", headers=admin_headers, json={"days": 7})
    assert inv.status_code == 201, inv.text
    token = inv.json()["token"]
    email = f"bb-user-{uuid.uuid4().hex[:8]}@example.com"
    reg = http.post(
        "/v1/auth/register",
        json={
            "email": email,
            "password": "user-password-123",
            "displayName": "BB User",
            "inviteToken": token,
        },
    )
    assert reg.status_code == 201, reg.text
    return {"Authorization": f"Bearer {reg.json()['accessToken']}"}
