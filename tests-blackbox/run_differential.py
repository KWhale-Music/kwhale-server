#!/usr/bin/env python3
"""Differential verification, zero-logout cutover proof, and OpenAPI parity audit.

Runs strictly against isolated `kwhale_test` (refuses live `kwhale`).
Three parts:
  1. Cross-runtime zero-logout cutover proof: Python creates JWT, refresh token,
     legacy sha256 + scrypt users, signed media URL, AES-GCM source account,
     playlist, favorite, and share link; Rust starts on the EXACT SAME DB and
     must validate/rotate/stream/decrypt everything seamlessly.
  2. Side-by-side differential matrix: identical fresh DB snapshots against Python
     oracle and Rust release `kwhale-server`, comparing HTTP status, content-type
     class, JSON keys/types/nullability, string IDs, and recording approved Q4 deltas.
  3. Full OpenAPI route parity check against `kwhale-android/api/openapi.yaml`.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import math
import os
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
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = REPO_ROOT / "server"
OPENAPI_PATH = REPO_ROOT.parent / "kwhale-android" / "api" / "openapi.yaml"
DEFAULT_DB_URL = "postgresql://kwhale:kwhale_v3_pg@localhost:5433/kwhale_test"
DEFAULT_RUST_BIN = REPO_ROOT / "server-rs" / "target" / "release" / "kwhale-server"

JWT_SECRET = "diff-test-jwt-secret-0123456789abcdef"
ENC_KEY = "diff-test-enc-key-0123456789abcdef"
SEED_USER = "admin"
SEED_EMAIL = "admin@diff.test"
SEED_PASS = "diff-admin-password-123"


def _check_safe_db(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    db_name = parsed.path.lstrip("/").split("/")[0]
    if not db_name or (db_name == "kwhale" and os.environ.get("ALLOW_PROD_DB_TESTS") != "1"):
        raise RuntimeError(f"REFUSED: differential suite refuses DB '{db_name}'")
    return db_name


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_wav(path: Path, seconds: float = 1.5) -> None:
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
    Image.new("RGB", (320, 320), (60, 120, 180)).save(buf, format="PNG")
    return buf.getvalue()


async def _recreate_db(db_url: str) -> None:
    parsed = urllib.parse.urlparse(db_url)
    maint = urllib.parse.urlunparse(parsed._replace(path="/postgres"))
    conn = await asyncpg.connect(maint, timeout=10)
    try:
        await conn.execute('DROP DATABASE IF EXISTS "kwhale_test" WITH (FORCE)')
        await conn.execute('CREATE DATABASE "kwhale_test"')
    finally:
        await conn.close()


async def _pg_exec(db_url: str, sql: str, *args: Any) -> Any:
    conn = await asyncpg.connect(db_url, timeout=10)
    try:
        return await conn.execute(sql, *args)
    finally:
        await conn.close()


async def _pg_fetchval(db_url: str, sql: str, *args: Any) -> Any:
    conn = await asyncpg.connect(db_url, timeout=10)
    try:
        return await conn.fetchval(sql, *args)
    finally:
        await conn.close()


def _base_env(db_url: str, work_dir: Path, music_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "MUSIC_DIR": str(music_dir),
            "DATA_DIR": str(work_dir / "data"),
            "REPLACEMENT_CACHE_DIR": str(work_dir / "rep"),
            "UNCENSORED_STAGING_DIR": str(work_dir / "unc"),
            "JWT_SECRET": JWT_SECRET,
            "ACCOUNTS_ENC_KEY": ENC_KEY,
            "SEED_USERNAME": SEED_USER,
            "SEED_EMAIL": SEED_EMAIL,
            "SEED_PASSWORD": SEED_PASS,
            "SEED_DISPLAY_NAME": "Diff Admin",
            "PROXY_ENABLED": "false",
            "DOWNLOADER_ENABLED": "false",
            "REPLACEMENT_MODE": "shadow",
            "GIGA_EMBEDDINGS_URL": "http://127.0.0.1:9/v1/embeddings",
            "SLSKD_URL": "http://127.0.0.1:9/api/v0",
            "ICM_PARTNER_KEY": "",
            "YANDEX_MUSIC_TOKEN": "",
            "DEEPSEEK_API_KEY": "",
        }
    )
    return env


def _wait_ready(proc: subprocess.Popen[bytes], url: str, log_path: Path) -> None:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"Server exited early ({proc.returncode}):\n{tail}")
        try:
            if httpx.get(f"{url}/v1/health", timeout=1.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
    raise RuntimeError(f"Server failed to become healthy:\n{tail}")


def _start_python(db_url: str, work_dir: Path, music_dir: Path) -> tuple[subprocess.Popen[bytes], str, Path]:
    port = _pick_free_port()
    env = _base_env(db_url, work_dir, music_dir)
    env["DATABASE_URL"] = db_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    env["PYTHONPATH"] = str(SERVER_DIR)
    log_path = work_dir / f"py-{port}.log"
    fh = log_path.open("wb")
    venv_py = SERVER_DIR / ".venv" / "bin" / "python3"
    proc = subprocess.Popen(
        [str(venv_py), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(SERVER_DIR),
        env=env,
        stdout=fh,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    _wait_ready(proc, url, log_path)
    return proc, url, log_path


def _start_rust(rust_bin: Path, db_url: str, work_dir: Path, music_dir: Path) -> tuple[subprocess.Popen[bytes], str, Path]:
    port = _pick_free_port()
    env = _base_env(db_url, work_dir, music_dir)
    env["DATABASE_URL"] = db_url
    env["KWHALE_HOST"] = "127.0.0.1"
    env["KWHALE_PORT"] = str(port)
    env["RUST_LOG"] = "warn"
    log_path = work_dir / f"rs-{port}.log"
    fh = log_path.open("wb")
    proc = subprocess.Popen(
        [str(rust_bin), "api"],
        cwd=str(work_dir),
        env=env,
        stdout=fh,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    _wait_ready(proc, url, log_path)
    return proc, url, log_path


def _stop_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


async def _seed_common_db(db_url: str, audio_path: Path, user_id: int) -> dict[str, int]:
    conn = await asyncpg.connect(db_url, timeout=10)
    try:
        tid = int(
            await conn.fetchval(
                """
                INSERT INTO tracks (title, artists, album, duration_sec, year, track_number, genre, explicit, last_seen_at)
                VALUES ('Diff Horizon Song', ARRAY['Diff Artist', 'Guest'], 'Diff Album', 180, 2024, 1, 'Rock', FALSE, NOW())
                RETURNING id
                """
            )
        )
        await conn.execute(
            """
            INSERT INTO track_sources (track_id, connector, external_id, quality_tier, mime, file_path, available)
            VALUES ($1, 'local', $2, 100, 'audio/wav', $3, TRUE)
            """,
            tid,
            f"local::diff-{tid}.wav",
            str(audio_path),
        )
        await conn.execute(
            "INSERT INTO favorites (user_id, track_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
            user_id,
            tid,
        )
        pid = int(
            await conn.fetchval(
                "INSERT INTO playlists (user_id, name, source) VALUES ($1, 'Diff Playlist', 'user') RETURNING id",
                user_id,
            )
        )
        await conn.execute(
            "INSERT INTO playlist_tracks (playlist_id, track_id, position) VALUES ($1, $2, 0)",
            pid,
            tid,
        )
        return {"track_id": tid, "playlist_id": pid}
    finally:
        await conn.close()


def _ct_class(ct: str) -> str:
    base = (ct or "").split(";")[0].strip().lower()
    if base.startswith("audio/"):
        return "audio/*"
    return base


def _run_scenario_matrix(base_url: str, db_url: str, audio_path: Path) -> dict[str, dict[str, Any]]:
    raw_audio = audio_path.read_bytes()
    out: dict[str, dict[str, Any]] = {}
    with httpx.Client(
        base_url=base_url,
        timeout=15.0,
        limits=httpx.Limits(max_keepalive_connections=0),
    ) as c:
        def rec(name: str, resp: httpx.Response, extra: dict[str, Any] | None = None) -> None:
            entry: dict[str, Any] = {
                "status": resp.status_code,
                "ct": _ct_class(resp.headers.get("content-type", "")),
            }
            if entry["ct"] in ("application/json", "application/problem+json"):
                body = resp.json()
                if isinstance(body, dict):
                    entry["keys"] = sorted(body.keys())
                    if "nextCursor" in body:
                        entry["has_null_next_cursor"] = body["nextCursor"] is None
                    if "id" in body:
                        entry["id_type"] = type(body["id"]).__name__
                elif isinstance(body, list):
                    entry["is_list"] = True
            if extra:
                entry.update(extra)
            out[name] = entry

        rec("GET /v1/health", c.get("/v1/health"))
        rec("GET /v1/config", c.get("/v1/config"))
        rec("GET /v1/me (unauth)", c.get("/v1/me"))

        login = c.post("/v1/auth/login", json={"email": SEED_EMAIL, "password": SEED_PASS})
        assert login.status_code == 200, login.text
        rec("POST /v1/auth/login", login)
        hdr = {"Authorization": f"Bearer {login.json()['accessToken']}"}
        uid = int(login.json()["user"]["id"])

        seeded = asyncio.run(_seed_common_db(db_url, audio_path, uid))
        tid = seeded["track_id"]
        pid = seeded["playlist_id"]

        rec("GET /v1/me", c.get("/v1/me", headers=hdr))
        rec("GET /v1/library/tracks", c.get("/v1/library/tracks?limit=50", headers=hdr))
        rec("GET /v1/recommendations/top-artists", c.get("/v1/recommendations/top-artists", headers=hdr))
        rec("GET /v1/library/albums", c.get("/v1/library/albums?limit=50", headers=hdr))
        rec("GET /v1/library/revision", c.get("/v1/library/revision", headers=hdr))
        rec("GET /v1/tracks/{id}", c.get(f"/v1/tracks/{tid}", headers=hdr))
        rec("GET /v1/tracks/999999999", c.get("/v1/tracks/999999999", headers=hdr))
        rec("GET /v1/does-not-exist", c.get("/v1/does-not-exist", headers=hdr))
        rec("HEAD /v1/tracks/{id}/stream", c.head(f"/v1/tracks/{tid}/stream", headers=hdr))
        r206 = c.get(f"/v1/tracks/{tid}/stream", headers={**hdr, "Range": "bytes=0-127"})
        rec("GET /v1/tracks/{id}/stream (206)", r206, {"len": len(r206.content), "match": r206.content == raw_audio[:128]})
        r416 = c.get(f"/v1/tracks/{tid}/stream", headers={**hdr, "Range": f"bytes={len(raw_audio)+50}-"})
        rec("GET /v1/tracks/{id}/stream (416)", r416, {"has_content_range": "content-range" in r416.headers})
        rec("GET /v1/playlists", c.get("/v1/playlists", headers=hdr))
        rec("GET /v1/playlists/{id}", c.get(f"/v1/playlists/{pid}", headers=hdr))
        rec("GET /v1/home", c.get("/v1/home", headers=hdr))
        rec("GET /v1/mixes", c.get("/v1/mixes", headers=hdr))
        rec("GET /v1/search", c.get("/v1/search?q=Horizon", headers=hdr))

        share = c.post("/v1/share", headers=hdr, json={"kind": "track", "id": str(tid)})
        rec("POST /v1/share", share)
        sid = share.json()["id"]
        rec("GET /share/s/{id}", c.get(f"/share/s/{sid}"))
        rec("GET /share/card/{id}.png", c.get(f"/share/card/{sid}.png"))
        emb = c.post(
            "/admin/api/embeds",
            headers=hdr,
            json={"kind": "track", "entityId": tid, "theme": "dark", "layout": "compact"},
        )
        rec("POST /admin/api/embeds", emb)
        wid = emb.json()["item"]["id"]
        rec("GET /share/embed/{wid}", c.get(f"/share/embed/{wid}"))

        rec("GET /admin/api/status", c.get("/admin/api/status", headers=hdr))
        rec("GET /admin/api/quality/overview", c.get("/admin/api/quality/overview", headers=hdr))
        rec("GET /admin/api/users", c.get("/admin/api/users", headers=hdr))
        rec("GET /admin/api/sources", c.get("/admin/api/sources", headers=hdr))
        rec("GET /admin/api/censorship", c.get("/admin/api/censorship", headers=hdr))
        rec("POST /admin/api/invites", c.post("/admin/api/invites", headers=hdr, json={"days": 7}))
        rec("GET /v1/uploads/enrichments", c.get("/v1/uploads/enrichments", headers=hdr))
    return out


def _part1_zero_logout_cutover(rust_bin: Path, db_url: str, work_dir: Path, music_dir: Path, audio_path: Path) -> None:
    print("==> Part 1: Cross-runtime zero-logout cutover (Python -> Rust on SAME DB)")
    asyncio.run(_recreate_db(db_url))

    py_proc, py_url, _ = _start_python(db_url, work_dir, music_dir)
    try:
        with httpx.Client(base_url=py_url, timeout=15.0) as c:
            login = c.post("/v1/auth/login", json={"email": SEED_EMAIL, "password": SEED_PASS})
            login.raise_for_status()
            jwt_py = login.json()["accessToken"]
            refresh_py = login.json()["refreshToken"]
            hdr = {"Authorization": f"Bearer {jwt_py}"}
            uid = int(login.json()["user"]["id"])

            # Create scrypt user via invite
            inv = c.post("/admin/api/invites", headers=hdr, json={"days": 7})
            inv.raise_for_status()
            reg = c.post(
                "/v1/auth/register",
                json={
                    "email": "scrypt-cutover@example.com",
                    "password": "scrypt-password-123",
                    "displayName": "Scrypt User",
                    "inviteToken": inv.json()["token"],
                },
            )
            reg.raise_for_status()

            # Insert legacy sha256 user
            salt = "cutoversalt"
            legacy_pw = "legacy-cutover-123"
            legacy_hash = f"{salt}${hashlib.sha256(f'{salt}:{legacy_pw}'.encode()).hexdigest()}"
            asyncio.run(
                _pg_exec(
                    db_url,
                    "INSERT INTO users (username, password_hash, email, display_name, role) VALUES ('legacycut', $1, 'legacy-cutover@example.com', 'Legacy', 'user')",
                    legacy_hash,
                )
            )

            seeded = asyncio.run(_seed_common_db(db_url, audio_path, uid))
            tid = seeded["track_id"]

            signed_link = c.get(f"/v1/tracks/{tid}/stream-link", headers=hdr)
            signed_link.raise_for_status()
            signed_url_py = signed_link.json()["url"]

            share = c.post("/v1/share", headers=hdr, json={"kind": "track", "id": str(tid)})
            share.raise_for_status()
            share_id_py = share.json()["id"]

            # Seed AES-GCM `gcm1:` encrypted source account created by Python's secrets helper
            venv_py = SERVER_DIR / ".venv" / "bin" / "python3"
            enc_env = os.environ.copy()
            enc_env.update({"ACCOUNTS_ENC_KEY": ENC_KEY, "JWT_SECRET": JWT_SECRET, "PYTHONPATH": str(SERVER_DIR)})
            enc_stored = subprocess.check_output(
                [
                    str(venv_py),
                    "-c",
                    'import json; from app.services.secrets import encrypt_text; print(encrypt_text(json.dumps({"arl": "cutover-test-arl-value-0123456789"})))',
                ],
                env=enc_env,
                text=True,
            ).strip()
            assert enc_stored.startswith("gcm1:"), f"expected gcm1: ciphertext, got {enc_stored!r}"
            asyncio.run(
                _pg_exec(
                    db_url,
                    "INSERT INTO source_accounts (connector, kind, payload_enc, status, enabled) VALUES ('deezer', 'account', $1, 'connected', TRUE)",
                    enc_stored,
                )
            )
    finally:
        _stop_proc(py_proc)

    rs_proc, rs_url, _ = _start_rust(rust_bin, db_url, work_dir, music_dir)
    try:
        with httpx.Client(base_url=rs_url, timeout=15.0) as c:
            assert c.get("/v1/me", headers={"Authorization": f"Bearer {jwt_py}"}).status_code == 200
            rf = c.post("/v1/auth/refresh", json={"refreshToken": refresh_py})
            assert rf.status_code == 200, f"Rust failed to rotate Python refresh token: {rf.text}"

            raw_audio = audio_path.read_bytes()
            parsed_sig = urllib.parse.urlparse(signed_url_py)
            signed_rel_py = f"{parsed_sig.path}?{parsed_sig.query}"
            sr = c.get(signed_rel_py, headers={"Range": "bytes=0-63"})
            assert sr.status_code == 206 and sr.content == raw_audio[:64], f"Signed URL failed: {sr.status_code}"

            sc_login = c.post("/v1/auth/login", json={"email": "scrypt-cutover@example.com", "password": "scrypt-password-123"})
            assert sc_login.status_code == 200, sc_login.text

            lg_login = c.post("/v1/auth/login", json={"email": "legacy-cutover@example.com", "password": legacy_pw})
            assert lg_login.status_code == 200, lg_login.text

            rs_hdr = {"Authorization": f"Bearer {rf.json()['accessToken']}"}
            sources = c.get("/admin/api/sources", headers=rs_hdr)
            assert sources.status_code == 200, sources.text
            assert "deezer" in sources.text.lower()

            assert c.get(f"/share/s/{share_id_py}").status_code == 200
            card = c.get(f"/share/card/{share_id_py}.png")
            assert card.status_code == 200 and card.content[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        _stop_proc(rs_proc)
    print("    PASS: JWT, refresh rotation, signed URL, scrypt + legacy sha256, gcm1:, share & OG card all seamless!")


def _part2_differential(rust_bin: Path, db_url: str, work_dir: Path, music_dir: Path, audio_path: Path) -> list[dict[str, Any]]:
    print("==> Part 2: Side-by-side differential matrix (Python oracle vs Rust release)")
    asyncio.run(_recreate_db(db_url))
    py_proc, py_url, _ = _start_python(db_url, work_dir, music_dir)
    try:
        py_res = _run_scenario_matrix(py_url, db_url, audio_path)
    finally:
        _stop_proc(py_proc)

    asyncio.run(_recreate_db(db_url))
    rs_proc, rs_url, _ = _start_rust(rust_bin, db_url, work_dir, music_dir)
    try:
        rs_res = _run_scenario_matrix(rs_url, db_url, audio_path)
    finally:
        _stop_proc(rs_proc)

    unexpected: list[str] = []
    expected_q4: list[dict[str, Any]] = []
    for name in sorted(py_res.keys()):
        p = py_res[name]
        r = rs_res[name]
        if p == r:
            continue
        if name == "GET /v1/tracks/{id}/stream (416)" and p["status"] == r["status"] == 416 and p["has_content_range"] and r["has_content_range"]:
            expected_q4.append({"endpoint": name, "delta": "Rust wraps 416 in RFC 7807 application/problem+json (both preserve Content-Range)"})
            continue
        if name == "GET /v1/tracks/999999999" and p["status"] == 500 and r["status"] == 404 and r["ct"] == "application/problem+json":
            expected_q4.append({"endpoint": name, "delta": "Rust fix: missing track returns 404 problem+json instead of Python 500"})
            continue
        if name == "GET /admin/api/censorship" and p["status"] == r["status"] == 200:
            expected_q4.append({"endpoint": name, "delta": f"additive/normalized keys py={p.get('keys')} rs={r.get('keys')}"})
            continue
        # Allow additive extra JSON keys in Rust if all Python keys are present and status/ct match
        if (
            p["status"] == r["status"]
            and p["ct"] == r["ct"]
            and "keys" in p
            and "keys" in r
            and set(p["keys"]).issubset(set(r["keys"]))
            and p.get("has_null_next_cursor") == r.get("has_null_next_cursor")
            and p.get("id_type") == r.get("id_type")
        ):
            extra = sorted(set(r["keys"]) - set(p["keys"]))
            expected_q4.append({"endpoint": name, "delta": f"additive keys in Rust: {extra}"})
            continue
        unexpected.append(f"{name}:\n  py={p}\n  rs={r}")

    print(f"    Compared {len(py_res)} scenarios; expected_deltas={len(expected_q4)}; unexpected_diffs={len(unexpected)}")
    for d in expected_q4:
        print(f"    [EXPECTED] {d['endpoint']}: {d['delta']}")
    if unexpected:
        raise AssertionError("Unexpected differential discrepancies:\n" + "\n".join(unexpected))
    return expected_q4


def _part3_openapi_parity(rust_bin: Path, db_url: str, work_dir: Path, music_dir: Path) -> tuple[int, list[str]]:
    print("==> Part 3: Full OpenAPI route parity audit (kwhale-android/api/openapi.yaml)")
    spec = yaml.safe_load(OPENAPI_PATH.read_text(encoding="utf-8"))
    paths: dict[str, dict[str, Any]] = spec.get("paths", {})

    asyncio.run(_recreate_db(db_url))
    rs_proc, rs_url, _ = _start_rust(rust_bin, db_url, work_dir, music_dir)
    missing: list[str] = []
    checked = 0
    try:
        with httpx.Client(base_url=rs_url, timeout=10.0) as c:
            login = c.post("/v1/auth/login", json={"email": SEED_EMAIL, "password": SEED_PASS})
            login.raise_for_status()
            hdr = {"Authorization": f"Bearer {login.json()['accessToken']}"}

            for raw_path, methods in sorted(paths.items()):
                # Substitute path parameters with dummy safe IDs so Axum matches the route pattern.
                probe_path = raw_path
                for param in ("{trackId}", "{playlistId}", "{artistId}", "{albumId}", "{uploadId}", "{id}"):
                    probe_path = probe_path.replace(param, "999999999")
                probe_path = probe_path.replace("{quality}", "high").replace("{label}", "personal").replace("{imageId}", "missing").replace("{name}", "test").replace("{jobId}", "999999999")
                if not probe_path.startswith("/v1"):
                    probe_path = "/v1" + probe_path
                for method in methods:
                    m = method.upper()
                    if m not in ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"):
                        continue
                    checked += 1
                    r = c.request(m, probe_path, headers=hdr)
                    # Route missing in Axum returns 405 Method Not Allowed or plain-text empty 404 (not problem+json).
                    ct = r.headers.get("content-type", "")
                    if r.status_code == 405:
                        missing.append(f"{m} {raw_path} -> 405 Method Not Allowed")
                    elif r.status_code == 404 and not ct.startswith("application/problem+json") and r.text == "":
                        missing.append(f"{m} {raw_path} -> unrouted 404 (empty body)")
    finally:
        _stop_proc(rs_proc)

    print(f"    Probed {checked} OpenAPI operations across {len(paths)} paths; missing={len(missing)}")
    if missing:
        raise AssertionError("OpenAPI route parity failures:\n" + "\n".join(missing))
    return checked, missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust-bin", type=Path, default=DEFAULT_RUST_BIN)
    ap.add_argument("--db-url", default=os.environ.get("KWHALE_TEST_DATABASE_URL", DEFAULT_DB_URL))
    args = ap.parse_args()

    args.rust_bin = args.rust_bin.resolve()
    _check_safe_db(args.db_url)
    if not args.rust_bin.is_file():
        raise FileNotFoundError(f"Rust binary not found: {args.rust_bin}")

    work_dir = Path(tempfile.mkdtemp(prefix="kwhale-diff-"))
    try:
        music_dir = work_dir / "music"
        music_dir.mkdir(parents=True, exist_ok=True)
        audio_path = music_dir / "diff.wav"
        _write_wav(audio_path)

        _part1_zero_logout_cutover(args.rust_bin, args.db_url, work_dir, music_dir, audio_path)
        _part2_differential(args.rust_bin, args.db_url, work_dir, music_dir, audio_path)
        _part3_openapi_parity(args.rust_bin, args.db_url, work_dir, music_dir)
        print("\nALL DIFFERENTIAL, CUTOVER & OPENAPI CHECKS PASSED!")
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
