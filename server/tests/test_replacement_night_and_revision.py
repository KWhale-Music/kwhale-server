"""F3 server tests: night scheduler, worker recovery, replacedTracks & censorship debounce.

Uses ONLY the isolated kwhale_test DB via tests/conftest.py.
"""

from __future__ import annotations

import dataclasses
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient

from app import db
from app.auth import ensure_seed_user, hash_password
from app.main import app
from app.replacement_worker import _claim_next_job, _recover_interrupted_jobs
from app.services.replacement import night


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


async def _user_headers(client: AsyncClient) -> dict[str, str]:
    s = uuid.uuid4().hex[:8]
    email = f"f3-{s}@example.com"
    await db.execute(
        "INSERT INTO users (username, password_hash, email, role) VALUES (:u, :p, :e, 'user')",
        {"u": f"f3-{s}", "p": hash_password("pw"), "e": email},
    )
    r = await client.post("/v1/auth/login", json={"email": email, "password": "pw"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['accessToken']}"}


async def _mk_track(title: str, dur: int = 180) -> int:
    rows = await db.execute_returning(
        "INSERT INTO tracks (title, artists, duration_sec, last_seen_at) "
        "VALUES (:t, ARRAY['F3 Artist'], :d, NOW()) RETURNING id",
        {"t": title, "d": dur},
    )
    return int(rows[0]["id"])


async def _del_tracks(ids: list[int]) -> None:
    for tid in ids:
        await db.execute("DELETE FROM tracks WHERE id = :t", {"t": int(tid)})


def test_night_window_math_msk() -> None:
    # 2026-12-22 23:00 UTC == 2026-12-23 02:00 MSK
    assert night.is_night_window(
        datetime(2026, 12, 22, 23, 0, tzinfo=UTC), start_hour=2, end_hour=7, utc_offset_hours=3
    )
    assert not night.is_night_window(
        datetime(2026, 12, 22, 22, 59, tzinfo=UTC), start_hour=2, end_hour=7, utc_offset_hours=3
    )
    assert not night.is_night_window(
        datetime(2026, 12, 23, 4, 0, tzinfo=UTC), start_hour=2, end_hour=7, utc_offset_hours=3
    )
    assert night.is_night_window(
        datetime(2026, 12, 23, 3, 59, tzinfo=UTC), start_hour=2, end_hour=7, utc_offset_hours=3
    )
    # Naive datetimes are treated as UTC
    assert night.is_night_window(
        datetime(2026, 12, 22, 23, 30), start_hour=2, end_hour=7, utc_offset_hours=3
    )
    # 22:00-00:00 MSK (wrap-around midnight window: 19:00-21:00 UTC)
    assert night.is_night_window(
        datetime(2026, 12, 22, 19, 30, tzinfo=UTC), start_hour=22, end_hour=0, utc_offset_hours=3
    )
    assert night.is_night_window(
        datetime(2026, 12, 22, 20, 59, tzinfo=UTC), start_hour=22, end_hour=0, utc_offset_hours=3
    )
    assert not night.is_night_window(
        datetime(2026, 12, 22, 21, 0, tzinfo=UTC), start_hour=22, end_hour=0, utc_offset_hours=3
    )
    assert not night.is_night_window(
        datetime(2026, 12, 22, 18, 59, tzinfo=UTC), start_hour=22, end_hour=0, utc_offset_hours=3
    )
    ws = night.current_night_start_utc(
        datetime(2026, 12, 23, 1, 0, tzinfo=UTC), start_hour=2, utc_offset_hours=3
    )
    assert ws == datetime(2026, 12, 22, 23, 0, tzinfo=UTC)


@pytest.mark.asyncio
async def test_nightly_quality_enqueue_limits_priorities_and_cooldowns(monkeypatch) -> None:
    t_ids: list[int] = []
    try:
        t1 = await _mk_track("QS T1 tier1")
        t2 = await _mk_track("QS T2 tier2")
        t3 = await _mk_track("QS T3 tier4")
        t4 = await _mk_track("QS T4 tier5")
        t5 = await _mk_track("QS T5 tier6")
        t6 = await _mk_track("QS T6 recent not_found")
        t7 = await _mk_track("QS T7 has review job")
        t_ids = [t1, t2, t3, t4, t5, t6, t7]

        for tid, tier in [(t1, 1), (t2, 2), (t3, 4), (t4, 5), (t5, 6), (t6, 2), (t7, 1)]:
            fp = f"/tmp/qs_test_{tid}.mp3"
            await db.execute(
                "INSERT INTO track_quality (track_id, file_path, tier, codec, lossless, measured_at) "
                "VALUES (:t, :fp, :tier, 'mp3', FALSE, NOW())",
                {"t": tid, "fp": fp, "tier": tier},
            )
            await db.execute(
                "INSERT INTO track_sources (track_id, connector, external_id, file_path, available) "
                "VALUES (:t, 'local', :ext, :fp, TRUE)",
                {"t": tid, "ext": f"ext-{tid}", "fp": fp},
            )

        night_now = datetime.now(UTC).replace(hour=23, minute=10, second=0, microsecond=0)  # 02:10 MSK
        t6_ts = night_now - timedelta(days=5)
        await db.execute(
            "INSERT INTO replacement_jobs (track_id, kind, state, created_at, finished_at) "
            "VALUES (:t, 'quality_scan', 'not_found', :ts, :ts)",
            {"t": t6, "ts": t6_ts},
        )
        await db.execute(
            "INSERT INTO replacement_jobs (track_id, kind, state) VALUES (:t, 'censored', 'review')",
            {"t": t7},
        )

        monkeypatch.setattr(
            night,
            "settings",
            dataclasses.replace(
                night.settings,
                replacement_night_enabled=True,
                replacement_night_start_hour=2,
                replacement_night_end_hour=7,
                replacement_night_utc_offset_hours=3.0,
                replacement_quality_night_limit=3,
                replacement_mode="shadow",
            ),
        )

        r1 = await night.enqueue_nightly_quality_jobs(now=night_now)
        assert r1["enqueued"] == 3, r1
        assert r1["shadow"] is True

        rows = await db.fetch_all(
            "SELECT id, track_id, kind, priority, shadow FROM replacement_jobs "
            "WHERE kind = 'quality_scan' AND state = 'queued' AND track_id = ANY(CAST(:ids AS bigint[]))",
            {"ids": t_ids},
        )
        assert len(rows) == 3
        sel_ids = {int(r["track_id"]) for r in rows}
        assert sel_ids.issubset({t1, t2, t3, t4})
        assert t5 not in sel_ids, "tier 6 must not be selected"
        assert t6 not in sel_ids, "30-day not_found cooldown must exclude track"
        assert t7 not in sel_ids, "track with review job must be skipped"
        assert {t1, t2}.issubset(sel_ids), "tier 1-2 tracks must be prioritized before tier 4-5"
        assert all(int(r["priority"]) == 50 and bool(r["shadow"]) for r in rows)

        # Same night again -> nightly limit already reached
        r2 = await night.enqueue_nightly_quality_jobs(now=night_now)
        assert r2["enqueued"] == 0 and r2["reason"] == "nightly_limit_reached", r2

        # Next night with a pending user ticket -> user_queue_busy
        await db.execute(
            "INSERT INTO replacement_jobs (track_id, kind, state, priority, run_after) "
            "VALUES (:t, 'bad_quality', 'queued', 10, NOW())",
            {"t": t5},
        )
        r3 = await night.enqueue_nightly_quality_jobs(now=night_now)
        # First job is still in queue from tonight's window -> created_tonight for next window is 0,
        # but user_queue_busy is checked before limit.
        assert r3["reason"] == "user_queue_busy" and r3["enqueued"] == 0, r3

        # Claim-side night gating: when allow_queued=False no queued job is claimed;
        # applying jobs still finish even outside the window.
        assert await _claim_next_job(allow_queued=False) is None
        job_no_qs = await _claim_next_job(allow_quality_scan=False)
        assert job_no_qs is None or job_no_qs["kind"] != "quality_scan"
        await db.execute(
            "INSERT INTO replacement_jobs (track_id, kind, state, priority, run_after) "
            "VALUES (:t, 'censored', 'applying', 10, NOW())",
            {"t": t5},
        )
        job_applying = await _claim_next_job(allow_queued=False)
        assert job_applying is not None and job_applying["state"] == "applying"
    finally:
        await _del_tracks(t_ids)


@pytest.mark.asyncio
async def test_worker_recovers_interrupted_jobs_but_keeps_applying() -> None:
    tid = await _mk_track("Recover test track")
    try:
        await db.execute(
            "INSERT INTO replacement_jobs (track_id, kind, state, started_at) VALUES "
            "(:t, 'censored', 'ml_processing', NOW()), "
            "(:t, 'wrong_version', 'downloading', NOW()), "
            "(:t, 'bad_quality', 'applying', NOW())",
            {"t": tid},
        )
        # First 2 conflict? kind differs per row so active_uniq is satisfied.
        n = await _recover_interrupted_jobs()
        assert n >= 2
        rows = await db.fetch_all(
            "SELECT kind, state, started_at, metrics->'recovery'->>'prev_state' AS prev "
            "FROM replacement_jobs WHERE track_id = :t ORDER BY kind",
            {"t": tid},
        )
        by_kind = {r["kind"]: r for r in rows}
        assert by_kind["censored"]["state"] == "queued"
        assert by_kind["censored"]["prev"] == "ml_processing"
        assert by_kind["censored"]["started_at"] is None
        assert by_kind["wrong_version"]["state"] == "queued"
        assert by_kind["bad_quality"]["state"] == "applying", "applying jobs must not be reset"
    finally:
        await _del_tracks([tid])


@pytest.mark.asyncio
async def test_replaced_tracks_in_library_revision_without_touching_revisions(client) -> None:
    headers = await _user_headers(client)
    ta = await _mk_track("RevRepl A")
    tb = await _mk_track("RevRepl B")
    tc = await _mk_track("RevRepl C")
    try:
        r0 = await client.get("/v1/library/revision", headers=headers)
        assert r0.status_code == 200, r0.text
        base = r0.json()
        assert "replacedTracks" in base and isinstance(base["replacedTracks"], list)

        await db.execute(
            "INSERT INTO track_versions (track_id, file_path, reason, created_at) VALUES "
            "(:ta, '/tmp/a_old.flac', 'censored', NOW() - INTERVAL '3 hours'), "
            "(:ta, '/tmp/a_new.flac', 'censored', NOW())",
            {"ta": ta},
        )
        await db.execute(
            "INSERT INTO track_versions (track_id, file_path, reason, rolled_back_at) "
            "VALUES (:tb, '/tmp/b.flac', 'censored', NOW())",
            {"tb": tb},
        )
        await db.execute(
            "INSERT INTO track_versions (track_id, file_path, reason, created_at) "
            "VALUES (:tc, '/tmp/c.flac', 'censored', NOW() - INTERVAL '40 days')",
            {"tc": tc},
        )

        r1 = await client.get("/v1/library/revision", headers=headers)
        assert r1.status_code == 200, r1.text
        body = r1.json()
        assert body["tracksRevision"] == base["tracksRevision"]
        assert body["revision"] == base["revision"]
        entries = [e for e in body["replacedTracks"] if e["trackId"] == str(ta)]
        assert len(entries) == 1, f"expected single deduped entry for track {ta}, got {entries}"
        assert not any(e["trackId"] in (str(tb), str(tc)) for e in body["replacedTracks"])
        ts = datetime.fromisoformat(entries[0]["replacedAt"].replace("Z", "+00:00"))
        assert ts.tzinfo is not None
    finally:
        await _del_tracks([ta, tb, tc])


@pytest.mark.asyncio
async def test_censorship_chip_switch_updates_queued_kind_and_no_7d_cooldown(client) -> None:
    headers = await _user_headers(client)
    tid = await _mk_track("ChipSwitch Song")
    try:
        r1 = await client.post(
            f"/v1/tracks/{tid}/censorship",
            json={"reason": "censored"},
            headers={**headers, "Idempotency-Key": str(uuid.uuid4())},
        )
        assert r1.status_code == 200, r1.text

        j1 = await db.fetch_one(
            "SELECT id, kind, state, priority FROM replacement_jobs WHERE track_id = :t AND state = 'queued'",
            {"t": tid},
        )
        assert j1 and j1["kind"] == "censored" and int(j1["priority"]) == 10

        # Switch chip to wrong_version while still in debounce (queued)
        r2 = await client.post(
            f"/v1/tracks/{tid}/censorship",
            json={"reason": "wrong_version"},
            headers={**headers, "Idempotency-Key": str(uuid.uuid4())},
        )
        assert r2.status_code == 200, r2.text

        qrows = await db.fetch_all(
            "SELECT id, kind, state FROM replacement_jobs WHERE track_id = :t AND state = 'queued'",
            {"t": tid},
        )
        assert len(qrows) == 1, f"expected exactly 1 queued job after chip switch, got {qrows}"
        assert qrows[0]["kind"] == "wrong_version"
        assert int(qrows[0]["id"]) == int(j1["id"]), "queued row should be reused, not duplicated"

        # Prior censored not_found 1 day ago must NOT trigger the unapproved 7d cooldown
        await db.execute(
            "INSERT INTO replacement_jobs (track_id, kind, state, finished_at) "
            "VALUES (:t, 'censored', 'not_found', NOW() - INTERVAL '1 day')",
            {"t": tid},
        )
        r3 = await client.post(
            f"/v1/tracks/{tid}/censorship",
            json={"reason": "censored"},
            headers={**headers, "Idempotency-Key": str(uuid.uuid4())},
        )
        assert r3.status_code == 200, r3.text
        crow = await db.fetch_one(
            "SELECT kind, (run_after > NOW() + INTERVAL '1 hour') AS long_cooldown "
            "FROM replacement_jobs WHERE track_id = :t AND state = 'queued'",
            {"t": tid},
        )
        assert crow and crow["kind"] == "censored"
        assert not bool(crow["long_cooldown"]), "user reports must not have 7-day cooldown after not_found"

        # DELETE cancels the open queued job
        rd = await client.delete(f"/v1/tracks/{tid}/censorship", headers=headers)
        assert rd.status_code == 204, rd.text
        q_after = await db.fetch_one(
            "SELECT count(*) AS n FROM replacement_jobs WHERE track_id = :t AND state = 'queued'",
            {"t": tid},
        )
        assert int(q_after["n"]) == 0
    finally:
        await _del_tracks([tid])
