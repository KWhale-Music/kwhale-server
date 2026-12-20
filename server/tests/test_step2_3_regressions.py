"""Targeted regression tests for Step 2 (streaming, quality, duplicates) and Step 3
(censorship audio replacement, scoring_profiles calibration, weekly releases, source guides).
"""

from __future__ import annotations

import io
import os
import time
import uuid
import wave
from datetime import date, timedelta
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app import db
from app.auth import ensure_seed_user, hash_password
from app.config import settings
from app.main import app
from app.services import quality, stream_service, weekly_releases
from app.services.rec import mixes, stats


def _wav_bytes(seconds: float = 0.25) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(b"\x01\x00\xff\x7f" * int(44100 * seconds))
    return buf.getvalue()


@pytest.fixture(autouse=True)
async def _schema():
    await db.apply_schema()
    await ensure_seed_user()
    yield
    await db.close_engine()


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def _login(client: AsyncClient, email: str, password: str) -> dict[str, str]:
    r = await client.post("/v1/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['accessToken']}"}


async def _mk_user(client: AsyncClient) -> tuple[int, dict[str, str]]:
    slug = uuid.uuid4().hex[:8]
    email = f"step23-{slug}@example.com"
    rows = await db.execute_returning(
        "INSERT INTO users (username, password_hash, email, display_name, role) "
        "VALUES (:u, :p, :e, :d, 'user') RETURNING id",
        {"u": f"s23_{slug}", "p": hash_password("pw123456"), "e": email, "d": f"User {slug}"},
    )
    return int(rows[0]["id"]), await _login(client, email, "pw123456")


@pytest.mark.asyncio
async def test_censorship_replace_audio_clears_pending_flag(client, tmp_path):
    """Uploading replacement audio via censorship endpoint swaps permanent copies and clears flag."""
    old_file = tmp_path / f"censored-{uuid.uuid4().hex[:6]}.wav"
    old_file.write_bytes(_wav_bytes(0.2))
    tid_row = await db.execute_returning(
        "INSERT INTO tracks (title, artists, duration_sec) VALUES ('Blocked Song', ARRAY['Artist A'], 1) RETURNING id"
    )
    tid = int(tid_row[0]["id"])
    await db.execute(
        """
        INSERT INTO track_sources (track_id, connector, external_id, file_path, mime, available, permanent, quality_tier)
        VALUES (:t, 'local', :eid, :fp, 'audio/wav', TRUE, TRUE, 6)
        """,
        {"t": tid, "eid": f"local_{tid}_orig", "fp": str(old_file)},
    )
    try:
        _, user_headers = await _mk_user(client)
        rep = await client.post(
            f"/v1/tracks/{tid}/censorship",
            json={"reason": "censored", "comment": "beeps in verse", "positionMs": 12000},
            headers={**user_headers, "Idempotency-Key": str(uuid.uuid4())},
        )
        assert rep.status_code == 200, rep.text
        report_id = rep.json()["reportId"]

        admin_headers = await _login(client, settings.seed_email, settings.seed_password)
        listing = await client.get("/admin/api/censorship?status=pending", headers=admin_headers)
        assert listing.status_code == 200
        assert listing.json()["pendingCount"] >= 1
        mine = [it for it in listing.json()["items"] if it["trackId"] == tid]
        assert len(mine) == 1
        assert int(mine[0]["id"]) == int(report_id)
        assert mine[0]["hasLocal"] is True
        assert mine[0]["trackId"] == tid

        # Reject invalid non-audio bytes
        bad = await client.post(
            f"/admin/api/censorship/{report_id}/replace",
            files={"file": ("broken.mp3", b"not audio at all" * 50, "audio/mpeg")},
            headers=admin_headers,
        )
        assert bad.status_code == 422

        # Upload valid replacement audio
        good = await client.post(
            f"/admin/api/censorship/{report_id}/replace",
            files={"file": ("clean.wav", _wav_bytes(0.3), "audio/wav")},
            headers=admin_headers,
        )
        assert good.status_code == 200, good.text
        body = good.json()
        assert body["ok"] is True
        assert body["status"] == "resolved"
        assert body["quarantined"] >= 1
        assert not old_file.exists()

        # New file is active, clean, and censorship badge is gone for user
        tr = await client.get(f"/v1/tracks/{tid}", headers=user_headers)
        assert tr.status_code == 200
        assert tr.json()["isCensorshipReported"] is False

        stream_res = await client.get(f"/v1/tracks/{tid}/stream", headers=user_headers)
        assert stream_res.status_code == 200
        assert stream_res.headers.get("X-Accel-Expires") == "3600"

        new_path = Path(body["filePath"])
        if new_path.exists():
            new_path.unlink(missing_ok=True)
    finally:
        await db.execute("DELETE FROM censorship_reports WHERE track_id = :t", {"t": tid})
        await db.execute("DELETE FROM tracks WHERE id = :t", {"t": tid})


@pytest.mark.asyncio
async def test_multi_local_duplicate_and_corrupt_redownload(client, tmp_path):
    """Permanent valid local + corrupt duplicate must expose valid copy and allow duplicate cleanup."""
    valid_path = tmp_path / "good.wav"
    valid_path.write_bytes(_wav_bytes(0.3))
    corrupt_path = tmp_path / "broken.m4a"
    corrupt_path.write_bytes(b"ftypdash" + b"\x00" * 4096)

    # Track 1: like 'черное сердце' (permanent valid + corrupt non-permanent duplicate)
    t1 = int(
        (
            await db.execute_returning(
                "INSERT INTO tracks (title, artists, duration_sec) VALUES ('Black Heart Bug', ARRAY['aikko'], 180) RETURNING id"
            )
        )[0]["id"]
    )
    # Track 2: single corrupt non-permanent local + active remote source
    t2 = int(
        (
            await db.execute_returning(
                "INSERT INTO tracks (title, artists, duration_sec) VALUES ('Broken Remote Track', ARRAY['Artist B'], 180) RETURNING id"
            )
        )[0]["id"]
    )
    s_valid = int(
        (
            await db.execute_returning(
                "INSERT INTO track_sources (track_id, connector, external_id, file_path, mime, available, permanent, quality_tier) "
                "VALUES (:t, 'local', 'good_1', :fp, 'audio/wav', TRUE, TRUE, 6) RETURNING id",
                {"t": t1, "fp": str(valid_path)},
            )
        )[0]["id"]
    )
    s_corrupt = int(
        (
            await db.execute_returning(
                "INSERT INTO track_sources (track_id, connector, external_id, file_path, mime, available, permanent, quality_tier) "
                "VALUES (:t, 'local', 'broken_1', :fp, 'audio/mp4', TRUE, FALSE, 0) RETURNING id",
                {"t": t1, "fp": str(corrupt_path)},
            )
        )[0]["id"]
    )
    await db.execute(
        """
        INSERT INTO track_quality (track_id, local_source_id, file_path, codec, bitrate_kbps, lossless, tier, error)
        VALUES (:t, :sv, :fp, 'pcm', 1411, TRUE, 6, NULL)
        """,
        {"sv": s_valid, "t": t1, "fp": str(valid_path)},
    )

    s2_corrupt = int(
        (
            await db.execute_returning(
                "INSERT INTO track_sources (track_id, connector, external_id, file_path, mime, available, permanent, quality_tier) "
                "VALUES (:t, 'local', 'broken_2', :fp, 'audio/mp4', TRUE, FALSE, 0) RETURNING id",
                {"t": t2, "fp": str(corrupt_path)},
            )
        )[0]["id"]
    )
    await db.execute(
        "INSERT INTO source_accounts (connector, enabled) VALUES ('deezer', TRUE) "
        "ON CONFLICT (connector) DO UPDATE SET enabled = TRUE"
    )
    await db.execute(
        "INSERT INTO track_sources (track_id, connector, external_id, available, quality_tier) "
        "VALUES (:t, 'deezer', 'dz_999', TRUE, 6)",
        {"t": t2},
    )
    await db.execute(
        "INSERT INTO track_quality (track_id, local_source_id, file_path, codec, bitrate_kbps, lossless, tier, error) "
        "VALUES (:t, :sc, :fp, NULL, NULL, FALSE, 0, 'corrupt dash fragment')",
        {"sc": s2_corrupt, "t": t2, "fp": str(corrupt_path)},
    )

    try:
        admin_headers = await _login(client, settings.seed_email, settings.seed_password)

        # Duplicate filter finds Track 1 and prefers valid permanent copy (no error shown)
        dupes = await client.get("/admin/api/quality/tracks?duplicates=true", headers=admin_headers)
        assert dupes.status_code == 200
        t1_item = [it for it in dupes.json()["items"] if int(it["id"]) == t1]
        assert len(t1_item) == 1
        assert t1_item[0]["localCount"] == 2
        assert t1_item[0]["permanent"] is True
        assert t1_item[0]["quality"]["error"] is None

        # Duplicate cleanup removes corrupt non-permanent copy cleanly
        cleaned = await quality.quarantine_corrupt_nonpermanent_duplicates([t1])
        assert cleaned["cleanedDuplicates"] == 1
        rem = await db.fetch_one(
            "SELECT id FROM track_sources WHERE id = :s", {"s": s_corrupt}
        )
        assert rem is None

        # Corrupt + redownloadable filters expose Track 2 and allow queuing redownload
        bad = await client.get(
            "/admin/api/quality/tracks?corrupt=true&redownloadable=true",
            headers=admin_headers,
        )
        assert bad.status_code == 200
        t2_item = [it for it in bad.json()["items"] if int(it["id"]) == t2]
        assert len(t2_item) == 1
        assert t2_item[0]["hasRemote"] is True

        rd = await client.post(
            "/admin/api/quality/redownload",
            json={"trackIds": [t2]},
            headers=admin_headers,
        )
        assert rd.status_code == 200
        assert rd.json()["queued"] == 1

        # _load_track also prefers valid/permanent local source over corrupt local
        _, srcs = await stream_service._load_track(t2)
        assert any(s["connector"] == "deezer" for s in srcs)
    finally:
        await db.execute("DELETE FROM download_jobs WHERE track_id IN (:t1, :t2)", {"t1": t1, "t2": t2})
        await db.execute("DELETE FROM tracks WHERE id IN (:t1, :t2)", {"t1": t1, "t2": t2})


def test_stream_cache_headers_and_validation(tmp_path, monkeypatch):
    """Transitional headers forbid proxy caching; find_cached_stream avoids rapid mtime churn."""
    headers = stream_service._transitional_headers({"Content-Range": "bytes 0-9/100", "X-Custom": "drop"})
    assert headers["Cache-Control"] == "private, no-store"
    assert headers["X-Accel-Expires"] == "0"
    assert headers["Content-Range"] == "bytes 0-9/100"
    assert "X-Custom" not in headers

    corrupt = tmp_path / "corrupt.m4a"
    corrupt.write_bytes(b"\x00" * 8192)
    assert stream_service._cached_audio_valid(corrupt) is False

    valid = tmp_path / "ok.wav"
    valid.write_bytes(_wav_bytes(0.2))
    assert stream_service._cached_audio_valid(valid) is True

    cache_dir = tmp_path / "_stream_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_file = cache_dir / "4242.wav"
    cached_file.write_bytes(_wav_bytes(0.2))
    before_mtime = cached_file.stat().st_mtime
    monkeypatch.setattr(stream_service, "stream_cache_dir", lambda: cache_dir)
    found = stream_service.find_cached_stream(4242)
    assert found == cached_file
    assert abs(found.stat().st_mtime - before_mtime) < 0.01

    stale_mtime = time.time() - 400
    os.utime(cached_file, (stale_mtime, stale_mtime))
    found_stale = stream_service.find_cached_stream(4242)
    assert found_stale is not None
    assert found_stale.stat().st_mtime > stale_mtime + 100


@pytest.mark.asyncio
async def test_sources_instructions_and_check_fallback(client, monkeypatch):
    admin_headers = await _login(client, settings.seed_email, settings.seed_password)
    res = await client.get("/admin/api/sources", headers=admin_headers)
    assert res.status_code == 200
    items = res.json()["items"]
    assert len(items) == 9
    for src in items:
        assert isinstance(src["instructions"], list)
        assert len(src["instructions"]) >= 2
    vk = next(s for s in items if s["name"] == "vk")
    assert "token" in vk.get("optional_fields", [])
    assert "cookies" in vk.get("optional_fields", [])
    assert "web_token" in "\n".join(vk["instructions"])

    class _StubPublicConnector:
        async def check_account(self):
            raise NotImplementedError

        async def is_available(self) -> bool:
            return True

    import app.connectors as connectors_mod

    monkeypatch.setattr(connectors_mod, "get_connector", lambda _name: _StubPublicConnector())
    chk = await client.post("/admin/api/sources/soundcloud/check", headers=admin_headers)
    assert chk.status_code == 200
    body = chk.json()
    assert body["ok"] is True
    assert body["status"] == "connected"
    assert "работает без учётной записи" in body["message"]


@pytest.mark.asyncio
async def test_scoring_profiles_calibration_and_weekly_releases(client, monkeypatch):
    uid, _ = await _mk_user(client)
    slug = uuid.uuid4().hex[:6]
    artist_name = f"Weekly Artist {slug}"
    album_title = f"Fresh Drop {slug}"
    track_title = f"Friday Hit {slug}"

    ar_id = int(
        (
            await db.execute_returning(
                "INSERT INTO artists (name) VALUES (:n) RETURNING id",
                {"n": artist_name},
            )
        )[0]["id"]
    )
    alb_id = int(
        (
            await db.execute_returning(
                "INSERT INTO albums (title, artist_id, release_date, year) "
                "VALUES (:t, :a, :rd, :y) RETURNING id",
                {
                    "t": album_title,
                    "a": ar_id,
                    "rd": date.today() - timedelta(days=2),
                    "y": date.today().year,
                },
            )
        )[0]["id"]
    )
    t_id = int(
        (
            await db.execute_returning(
                "INSERT INTO tracks (title, artists, album) VALUES (:t, :ar, :al) RETURNING id",
                {"t": track_title, "ar": [artist_name], "al": album_title},
            )
        )[0]["id"]
    )
    await db.execute(
        "INSERT INTO track_sources (track_id, connector, external_id, available) VALUES (:t, 'icm', :e, TRUE)",
        {"t": t_id, "e": f"icm_{t_id}"},
    )
    await db.execute(
        "INSERT INTO favorite_artists (user_id, artist_id) VALUES (:u, :a) ON CONFLICT DO NOTHING",
        {"u": uid, "a": ar_id},
    )
    # Mark artist sync fresh so test does not hit external connectors
    await db.execute(
        "INSERT INTO artist_sync_state (artist_id, status, finished_at, expires_at) "
        "VALUES (:a, 'idle', NOW(), NOW() + INTERVAL '5 days') ON CONFLICT (artist_id) DO NOTHING",
        {"a": ar_id},
    )
    # 6 events with UUID ids, timezoneOffsetMinutes, and mood context so calibration triggers (total >= 5)
    for ev_type in ("complete", "like", "repeat", "complete", "complete", "skip"):
        await db.execute(
            """
            INSERT INTO events (id, user_id, track_id, type, payload, occurred_at)
            VALUES (:eid, :u, :t, :ty, CAST(:p AS jsonb), NOW())
            """,
            {
                "eid": str(uuid.uuid4()),
                "u": uid,
                "t": t_id,
                "ty": ev_type,
                "p": '{"timezoneOffsetMinutes": 180, "context": {"mixId": "mood:focus"}}',
            },
        )

    try:
        active_preset = await mixes._user_active_preset(uid)
        assert active_preset in {"morning", "focus", "evening_chill", "night"}
        updated_profiles = await stats.calibrate_scoring_profiles(min_signals=5)
        assert updated_profiles >= 1

        res = await weekly_releases.run(force=True)
        assert res["users"] >= 1
        assert res["tracks"] >= 1

        # Also check admin overview + refresh endpoint
        admin_headers = await _login(client, settings.seed_email, settings.seed_password)
        ref = await client.post("/admin/api/recommendations/refresh", headers=admin_headers)
        assert ref.status_code == 200
        ov = ref.json()["overview"]
        assert "moodProfiles" in ov
        assert "featureStats" in ov
        assert any(p.get("params") for p in ov["profiles"])
    finally:
        await db.execute("DELETE FROM weekly_release_playlists WHERE user_id = :u", {"u": uid})
        await db.execute("DELETE FROM playlists WHERE user_id = :u", {"u": uid})
        await db.execute("DELETE FROM events WHERE user_id = :u", {"u": uid})
        await db.execute("DELETE FROM tracks WHERE id = :t", {"t": t_id})
        await db.execute("DELETE FROM albums WHERE id = :a", {"a": alb_id})
        await db.execute("DELETE FROM artists WHERE id = :a", {"a": ar_id})
        await db.execute("DELETE FROM users WHERE id = :u", {"u": uid})


@pytest.mark.asyncio
async def test_downloader_neighbor_fallback_when_attached_unavailable(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from app.connectors.base import TrackMeta
    from app.services import downloader, library, quality, search_service

    slug = uuid.uuid4().hex[:6]
    t_row = (
        await db.execute_returning(
            "INSERT INTO tracks (title, artists, album, duration_sec, last_seen_at) "
            "VALUES (:t, :a, '', 200, NOW()) RETURNING id",
            {"t": f"Neighbor Track {slug}", "a": ["Artist One"]},
        )
    )[0]
    t_id = int(t_row["id"])
    job_row = None
    try:
        await db.execute(
            "INSERT INTO track_sources (track_id, connector, external_id, available) "
            "VALUES (:t, 'icm', :e, FALSE)",
            {"t": t_id, "e": f"bad-{slug}"},
        )
        job_row = (
            await db.execute_returning(
                "INSERT INTO download_jobs (track_id, status) VALUES (:t, 'pending') RETURNING id, track_id, attempts, replace_local",
                {"t": t_id},
            )
        )[0]

        async def fake_fan_out(query, limit):
            return [
                TrackMeta(
                    connector="yandex",
                    external_id=f"yx-{slug}",
                    title=f"Neighbor Track {slug}",
                    artists=["Artist One"],
                    duration_sec=201,
                    quality_tier=85,
                )
            ]

        staged = tmp_path / "dl.flac"
        staged.write_bytes(b"fLaCmock")
        final_file = tmp_path / "final.flac"
        final_file.write_bytes(b"fLaCmock")

        class _FakeYandex:
            async def download(self, external_id, dest_dir):
                assert external_id == f"yx-{slug}"
                return (staged, "audio/flac")

        async def fake_verify(path):
            return SimpleNamespace(duration_sec=201.0)

        async def fake_finalize(tid, path, mime):
            assert tid == t_id
            return str(final_file)

        monkeypatch.setattr(search_service, "_fan_out", fake_fan_out)
        monkeypatch.setattr(downloader, "get_connector", lambda n: _FakeYandex() if n == "yandex" else None)
        monkeypatch.setattr(quality, "verify_file", fake_verify)
        monkeypatch.setattr(library, "finalize", fake_finalize)

        await downloader._process_one(dict(job_row))
        job_done = await db.fetch_one("SELECT status, error FROM download_jobs WHERE id = :i", {"i": job_row["id"]})
        assert job_done is not None and job_done["status"] == "done" and job_done["error"] is None
        added = await db.fetch_one(
            "SELECT available, quality_tier FROM track_sources WHERE track_id = :t AND connector = 'yandex'",
            {"t": t_id},
        )
        assert added is not None and added["available"] is True and added["quality_tier"] == 85
    finally:
        await db.execute("DELETE FROM download_jobs WHERE track_id = :t", {"t": t_id})
        await db.execute("DELETE FROM track_sources WHERE track_id = :t", {"t": t_id})
        await db.execute("DELETE FROM tracks WHERE id = :t", {"t": t_id})


async def test_reconcile_missing_and_auto_upgrade_no_downgrade(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from app.services import downloader, library, quality

    slug = uuid.uuid4().hex[:8]
    u_rows = await db.execute_returning(
        "INSERT INTO users (username, email, display_name, password_hash, role) VALUES (:u, :e, 'Rec User', 'x', 'user') RETURNING id",
        {"u": f"rec_{slug}", "e": f"rec_{slug}@example.com"},
    )
    uid = int(u_rows[0]["id"])
    miss_rows = await db.execute_returning(
        "INSERT INTO tracks (title, artists, duration_sec) VALUES (:t, ARRAY['Sabrina'], 180) RETURNING id",
        {"t": f"Good Graces {slug}"},
    )
    miss_id = int(miss_rows[0]["id"])
    up_rows = await db.execute_returning(
        "INSERT INTO tracks (title, artists, duration_sec) VALUES (:t, ARRAY['UpArtist'], 200) RETURNING id",
        {"t": f"Keep 320 {slug}"},
    )
    up_id = int(up_rows[0]["id"])

    try:
        await db.execute("INSERT INTO favorites (user_id, track_id) VALUES (:u, :t)", {"u": uid, "t": miss_id})
        r1 = await downloader.reconcile_missing(limit=100)
        assert r1["queued"] >= 1
        r2 = await downloader.reconcile_missing(limit=100)
        assert r2["queued"] == 0

        # Auto-upgrade candidate currently has valid 320kbps MP3 (equiv=65),
        # while remote source returns only 115kbps (equiv=40): must NOT overwrite local file!
        old_file = tmp_path / f"keep320_{slug}.mp3"
        old_file.write_bytes(b"keep-320")
        await db.execute(
            """
            INSERT INTO track_sources (track_id, connector, external_id, quality_tier, mime, file_path, available)
            VALUES (:t, 'local', :le, 65, 'audio/mpeg', :p, TRUE),
                   (:t, 'yandex', :re, 85, NULL, NULL, TRUE)
            """,
            {"t": up_id, "le": f"loc-{slug}", "p": str(old_file), "re": f"yx-{slug}"},
        )
        await db.execute(
            """
            INSERT INTO track_quality (track_id, file_path, container, codec, bitrate_kbps, lossless, tier)
            VALUES (:t, :p, 'mp3', 'mp3', 320, FALSE, 5)
            """,
            {"t": up_id, "p": str(old_file)},
        )
        job_row = (
            await db.execute_returning(
                """
                INSERT INTO download_jobs
                    (track_id, status, target_type, replace_local, preferred_connector, preferred_external_id, allow_fallback)
                VALUES (:t, 'pending', 'auto_upgrade', TRUE, 'yandex', :re, FALSE)
                RETURNING id, track_id, attempts, replace_local, target_type, preferred_connector, preferred_external_id, allow_fallback
                """,
                {"t": up_id, "re": f"yx-{slug}"},
            )
        )[0]
        staged = tmp_path / f"low115_{slug}.m4a"
        staged.write_bytes(b"low-115")

        class _FakeConn:
            async def download(self, external_id, dest_dir):
                return (staged, "audio/mp4")

        finalize_called = []

        async def fake_verify(path):
            return SimpleNamespace(duration_sec=200.0, tier=2, lossless=False, bit_depth=None, bitrate_kbps=115)

        async def fake_finalize(tid, path, mime):
            finalize_called.append(tid)
            return str(path)

        monkeypatch.setattr(downloader, "get_connector", lambda n: _FakeConn() if n == "yandex" else None)
        monkeypatch.setattr(quality, "verify_file", fake_verify)
        monkeypatch.setattr(library, "finalize", fake_finalize)

        await downloader._process_one(dict(job_row))
        assert finalize_called == []
        assert old_file.exists()
        src = await db.fetch_one(
            "SELECT delivered_tier FROM track_sources WHERE track_id = :t AND connector = 'yandex'",
            {"t": up_id},
        )
        assert src is not None and src["delivered_tier"] == 40
        jdone = await db.fetch_one("SELECT status FROM download_jobs WHERE id = :i", {"i": job_row["id"]})
        assert jdone is not None and jdone["status"] == "done"
    finally:
        for tid in (miss_id, up_id):
            await db.execute("DELETE FROM download_jobs WHERE track_id = :t", {"t": tid})
            await db.execute("DELETE FROM track_quality WHERE track_id = :t", {"t": tid})
            await db.execute("DELETE FROM favorites WHERE track_id = :t", {"t": tid})
            await db.execute("DELETE FROM track_sources WHERE track_id = :t", {"t": tid})
            await db.execute("DELETE FROM tracks WHERE id = :t", {"t": tid})
        await db.execute("DELETE FROM users WHERE id = :u", {"u": uid})


async def test_fast_local_search_and_personalized_genres(client, monkeypatch):
    from app.auth import create_access_token
    from app.services import search_service

    slug = uuid.uuid4().hex[:8]
    u_rows = await db.execute_returning(
        "INSERT INTO users (username, email, display_name, password_hash, role) VALUES (:u, :e, 'Genre User', 'x', 'user') RETURNING id, role",
        {"u": f"guser_{slug}", "e": f"guser_{slug}@example.com"},
    )
    uid = int(u_rows[0]["id"])
    token = create_access_token(uid, f"guser_{slug}@example.com", "user")
    headers = {"Authorization": f"Bearer {token}"}

    t1 = int((await db.execute_returning(
        "INSERT INTO tracks (title, artists, genre, genres_norm, duration_sec) "
        "VALUES (:t, ARRAY['JazzHero'], 'Jazz', ARRAY['jazz'], 180) RETURNING id",
        {"t": f"InstantLocalTrack {slug}"},
    ))[0]["id"])
    t2 = int((await db.execute_returning(
        "INSERT INTO tracks (title, artists, genre, genres_norm, duration_sec) "
        "VALUES (:t, ARRAY['Pop1'], 'Pop', ARRAY['pop'], 180) RETURNING id",
        {"t": f"PopTrackA {slug}"},
    ))[0]["id"])
    t3 = int((await db.execute_returning(
        "INSERT INTO tracks (title, artists, genre, genres_norm, duration_sec) "
        "VALUES (:t, ARRAY['Pop2'], 'Pop', ARRAY['pop'], 180) RETURNING id",
        {"t": f"PopTrackB {slug}"},
    ))[0]["id"])

    try:
        await db.execute(
            "INSERT INTO track_sources (track_id, connector, external_id, quality_tier, available) VALUES (:t, 'local', :e, 100, TRUE)",
            {"t": t1, "e": f"loc-{slug}"},
        )
        await db.execute(
            "INSERT INTO track_sources (track_id, connector, external_id, quality_tier, available) VALUES (:t, 'local', :e, 100, TRUE)",
            {"t": t2, "e": f"loc-p1-{slug}"},
        )
        await db.execute(
            "INSERT INTO track_sources (track_id, connector, external_id, quality_tier, available) VALUES (:t, 'local', :e, 100, TRUE)",
            {"t": t3, "e": f"loc-p2-{slug}"},
        )
        await db.execute("INSERT INTO favorites (user_id, track_id) VALUES (:u, :t)", {"u": uid, "t": t1})

        # Ensure mode=local NEVER triggers external connector fan-out
        async def boom(*args, **kwargs):
            raise AssertionError("connector fan-out must not run on mode=local")

        monkeypatch.setattr(search_service, "search", boom)
        sres = await client.get("/v1/search?q=InstantLocalTrack&type=tracks&mode=local", headers=headers)
        assert sres.status_code == 200
        assert [t["id"] for t in sres.json()["tracks"]] == [str(t1)]

        # Ensure /v1/recommendations/genres ranks user's liked genre ('jazz') ahead of more populous 'pop'
        gres = await client.get("/v1/recommendations/genres", headers=headers)
        assert gres.status_code == 200
        gnames = [g["id"] for g in gres.json()["items"]]
        assert "jazz" in gnames and "pop" in gnames
        assert gnames.index("jazz") < gnames.index("pop")
    finally:
        for tid in (t1, t2, t3):
            await db.execute("DELETE FROM favorites WHERE track_id = :t", {"t": tid})
            await db.execute("DELETE FROM track_sources WHERE track_id = :t", {"t": tid})
            await db.execute("DELETE FROM tracks WHERE id = :t", {"t": tid})
        await db.execute("DELETE FROM refresh_tokens WHERE user_id = :u", {"u": uid})
        await db.execute("DELETE FROM users WHERE id = :u", {"u": uid})
