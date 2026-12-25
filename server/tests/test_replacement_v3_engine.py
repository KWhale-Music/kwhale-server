"""Deterministic tests for replacement v3: connectors, metadata/ISRC, verifier, cleanup, DB rules.

Self-contained (no scratch files, no external network, no LLM). Uses only isolated
`kwhale_test` DB via tests/conftest.py.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from app import db
from app.config import settings as base_settings
from app.services import library
from app.services.replacement import connectors_v3 as C
from app.services.replacement import engine_v3 as E
from app.services.replacement import metadata_ref as M
from app.services.replacement import verifier as V

# ══════════════════════════════════════════════════════════════════════════════
# Pure pool / scoring rules
# ══════════════════════════════════════════════════════════════════════════════


def _slsk_item(username: str, filename: str, size: int = 8_000_000, dur: float = 180.0, **kw: Any) -> dict[str, Any]:
    d = {
        "source": "soulseek", "username": username, "filename": filename, "size": size,
        "length_sec": dur, "bitrate_kbps": 162, "ext": filename.rsplit(".", 1)[-1].lower(),
        "has_free_upload_slot": False, "queue_length": 5, "upload_speed": 100.0, "query": "q",
    }
    d.update(kw)
    return d


def test_soulseek_peer_grouping_and_free_slot_order() -> None:
    raw = [
        _slsk_item("busy", "Folder\\Artist - Song.mp3", size=10_000_000, has_free_upload_slot=False, queue_length=1),
        _slsk_item("free", "Folder\\Artist - Song.mp3", size=10_000_000, has_free_upload_slot=True, queue_length=9),
        _slsk_item("other_size", "Other Song.flac", size=30_000_000, length_sec=180.0, ext="flac"),
    ]
    groups = E.group_soulseek_candidates(raw)
    assert len(groups) == 2, "same byte size + ext copies must collapse into one group"
    g0 = next(g for g in groups if g["bitrate_kbps"] == 162)
    assert g0["origin"]["username"] == "free", "peer with free upload slot must be primary"
    assert len(g0["fallback_peers"]) == 1 and g0["fallback_peers"][0]["username"] == "busy"


def test_prefilter_never_blocks_low_bitrate_or_remix_words_but_blocks_previews() -> None:
    mp3_162 = {"source": "soulseek", "ext": "mp3", "duration_sec": 172.0, "bitrate_kbps": 162, "origin": {"size": 3_500_000}}
    assert E.prefilter_reason(mp3_162, 170.0, "uncensored") is None
    preview = {**mp3_162, "duration_sec": 4.0}
    assert E.prefilter_reason(preview, 170.0, "uncensored") is not None
    cens_cut = {**mp3_162, "duration_sec": 145.0}
    assert E.prefilter_reason(cens_cut, 180.0, "uncensored") is None
    assert E.prefilter_reason({**mp3_162, "duration_sec": 240.0}, 180.0, "wrong_version") is not None
    remix_c = {"source": "vk", "title": "Artist - Song (Remix)", "artists": ["Artist"], "duration_sec": 180.0, "ext": "mp3"}
    assert E.prefilter_reason(remix_c, 180.0, "uncensored") is None


def test_priority_score_uses_basename_not_directory_path_and_penalizes_clean_remix() -> None:
    clean_title = "Beggin'"
    clean_artists = ["Maneskin"]
    in_wrong_folder = {
        "source": "soulseek", "title": "some track", "ext": "mp3", "duration_sec": 180.0,
        "origin": {"filename": "Beggin Artist - Beggin\\01 - Unrelated.mp3"},
    }
    in_good_file = {
        "source": "soulseek", "title": "x", "ext": "mp3", "duration_sec": 180.0,
        "origin": {"filename": "RandomFolder\\Maneskin Beggin.mp3"},
    }
    assert E.priority_score(in_good_file, clean_title, clean_artists, 180.0, "uncensored") > E.priority_score(in_wrong_folder, clean_title, clean_artists, 180.0, "uncensored")

    clean_tag = {"source": "vk", "title": "Song (Clean / Radio Edit)", "artists": ["A"], "duration_sec": 180, "ext": "mp3"}
    explicit_tag = {"source": "vk", "title": "Song (Explicit)", "artists": ["A"], "duration_sec": 180, "ext": "mp3"}
    assert E.priority_score(explicit_tag, "Song", ["A"], 180, "uncensored") > E.priority_score(clean_tag, "Song", ["A"], 180, "uncensored")


def test_real_quality_rank_prefers_clean_lossless_over_162k_and_162k_over_fake_flac() -> None:
    ref = 180.0
    la_flac = {"verdict": "verified_clean", "codec": "flac", "bitrate_kbps": 950, "bit_depth": 16, "sample_rate": 44100}
    la_162 = {"verdict": "not_lossless", "codec": "mp3", "bitrate_kbps": 162}
    la_fake = {"verdict": "suspect_lossy_source", "codec": "flac", "bitrate_kbps": 900}
    assert E.real_quality_rank(la_flac, ref, 180) > E.real_quality_rank(la_162, ref, 180)
    assert E.real_quality_rank(la_162, ref, 180) > E.real_quality_rank(la_fake, ref, 180)


def test_round_robin_interleaves_sources() -> None:
    pool = [
        {"source": "soulseek", "external_ref": "s1"}, {"source": "soulseek", "external_ref": "s2"},
        {"source": "vk", "external_ref": "v1"}, {"source": "soundcloud", "external_ref": "c1"},
    ]
    out = E.round_robin_sources(pool)
    assert [x["external_ref"] for x in out[:3]] == ["s1", "v1", "c1"]
    assert out[3]["external_ref"] == "s2"


def test_ram_guard_blocks_low_host_or_cgroup(tmp_path: Path) -> None:
    mem = tmp_path / "meminfo"
    mem.write_text("MemAvailable:   1000000 kB\n", encoding="utf-8")
    cg = tmp_path / "memory.max"
    cg.write_text("2147483648\n", encoding="utf-8")
    blk = E.ram_guard_blocker(3200, 3500, meminfo_path=str(mem), cgroup_max_path=str(cg), cgroup_v1_max_path="/nonexistent")
    assert blk is not None and len(blk["reasons"]) == 2
    cg.write_text("6442450944\n", encoding="utf-8")
    mem.write_text("MemAvailable:   8388608 kB\n", encoding="utf-8")
    assert E.ram_guard_blocker(3200, 3500, meminfo_path=str(mem), cgroup_max_path=str(cg), cgroup_v1_max_path="/nonexistent") is None


# ══════════════════════════════════════════════════════════════════════════════
# Metadata gate & ISRC / duration rules
# ══════════════════════════════════════════════════════════════════════════════


def test_clean_title_and_metadata_gate() -> None:
    assert M.clean_title_for_search("Ту лу ла (speed up)") == "Ту лу ла"
    assert M.clean_title_for_search("Song (Explicit)") == "Song"
    track = {"title": "Ту лу ла (speed up)", "artists": ["Artist"], "duration_sec": 149, "isrc": None}
    probe = {"duration_sec": 167.4, "codec": "mp3", "bitrate_kbps": 192, "tags": {"title": "Ту лу ла", "artist": "Artist"}}
    gate = M.evaluate_metadata_gate(track, probe, [])
    assert gate["broken"] is True
    assert gate["duration_diff_sec"] > 18.0

    clean_track = {"title": "Song", "artists": ["Artist"], "duration_sec": 180, "isrc": None}
    clean_probe = {"duration_sec": 180.2, "tags": {"title": "Song", "artist": "Artist"}}
    assert M.evaluate_metadata_gate(clean_track, clean_probe, [])["broken"] is False


def test_isrc_vote_not_dominated_by_duplicate_links_and_skips_remix() -> None:
    items = {
        "deezer": [{"external_id": "d1", "title": "Song", "artists": ["A"], "isrc": "ORIG00000001", "duration_sec": 200}],
        "yandex": [{"external_id": "y1", "title": "Song", "artists": ["A"], "isrc": "ORIG00000001", "duration_sec": 200}],
        "icm": [
            *[{"external_id": f"rem{i}", "title": "Song (Speed Up)", "artists": ["A"], "isrc": "REMIX0000001", "duration_sec": 140} for i in range(15)],
        ],
    }
    winner, detail = M.vote_and_pick_isrc(items, "Song", ["A"])
    assert winner == "ORIG00000001", f"single source 15 remix duplicates must not overpower 2 catalogs: {detail['votes']}"


@pytest.mark.asyncio
async def test_resolve_reference_isrc_duration_priority_and_avg_fallback(monkeypatch) -> None:
    fake_catalog = {
        "yandex": [
            {"source": "yandex", "external_id": "y1", "title": "Song", "artists": ["A"], "album": "Alb", "duration_sec": 201.0, "isrc": "USABC1234567"},
        ],
        "deezer": [
            {"source": "deezer", "external_id": "d1", "title": "Song", "artists": ["A"], "album": "Alb", "duration_sec": 199.0, "isrc": "USABC1234567"},
        ],
        "icm": [],
    }

    async def fake_search(source_name: str, queries: list[str], limit: int = 12):
        return "ok", fake_catalog.get(source_name, []), None

    monkeypatch.setattr(M, "_search_catalog_source", fake_search)
    track = {"title": "Song", "artists": ["A"], "isrc": "USABC1234567", "duration_sec": 170, "file_path": None}
    ref = await M.resolve_reference(track, "censored", probe={"duration_sec": 170.0, "tags": {}})
    assert ref["isrc"] == "USABC1234567"
    assert ref["duration_basis"] == "isrc_median"
    assert ref["ref_duration_s"] == 200.0  # median of [201, 199]

    fake_catalog2 = {
        "yandex": [{"source": "yandex", "external_id": "y1", "title": "Song", "artists": ["A"], "album": "Alb", "duration_sec": 180.0, "isrc": None}],
        "deezer": [{"source": "deezer", "external_id": "d1", "title": "Song", "artists": ["A"], "album": "Alb", "duration_sec": 200.0, "isrc": None}],
        "icm": [{"source": "icm", "external_id": "i1", "title": "Song", "artists": ["A"], "album": "Alb", "duration_sec": 190.0, "isrc": None}],
    }

    async def fake_search2(source_name: str, queries: list[str], limit: int = 12):
        return "ok", fake_catalog2.get(source_name, []), None

    monkeypatch.setattr(M, "_search_catalog_source", fake_search2)
    track_no = {"title": "Song", "artists": ["A"], "isrc": None, "duration_sec": 175, "file_path": None}
    ref2 = await M.resolve_reference(track_no, "wrong_version", probe={"duration_sec": 175.0, "tags": {}})
    assert ref2["isrc"] is None
    assert ref2["duration_basis"] == "avg_yandex_deezer_icm"
    assert ref2["ref_duration_s"] == 190.0  # mean(180, 200, 190)


# ══════════════════════════════════════════════════════════════════════════════
# Verifier curve + bass gate + store cleanup
# ══════════════════════════════════════════════════════════════════════════════


def _synthetic_embedding_sequence(rng: np.random.Generator, seconds: float, seed_shift: float = 0.0) -> np.ndarray:
    dt = 0.04
    n_frames = int(seconds / dt)
    basis = rng.normal(size=(12, 1024)).astype(np.float32)
    t = np.linspace(0, 40 + seed_shift, n_frames)
    mix = np.stack([np.sin(0.7 * t + i) for i in range(12)], axis=1).astype(np.float32)
    frames = mix @ basis + 0.05 * rng.normal(size=(n_frames, 1024)).astype(np.float32)
    return frames / np.linalg.norm(frames, axis=1, keepdims=True)


def test_curve_caps_drop_threshold_at_014_without_false_positives() -> None:
    rng = np.random.default_rng(7)
    n = 400
    base = np.tile(np.array([1.0] + [0.0] * 127, dtype=np.float32), (n, 1))
    # Add large background jitter (~0.08 MAD) + one real dip to 0.55 around 20s-24s
    noise = rng.normal(0.0, 0.25, size=(n, 128)).astype(np.float32)
    noise[:, 0] = 0.0
    v1 = base.copy()
    cand = base + noise
    cand[100:130, 0] = 0.35
    cand[100:130, 1] = 0.9
    curve = V.compute_curve(v1, cand, dt=0.04)
    assert curve["params"]["drop_threshold_cap"] == 0.14
    assert curve["params"]["drop_threshold"] <= 0.14
    assert curve["params"]["drop_threshold_raw"] >= 0.08


def test_curve_and_decisions_distinguish_uncensored_same_censored_and_other() -> None:
    rng = np.random.default_rng(42)
    dur = 120.0
    e_v1 = _synthetic_embedding_sequence(rng, dur)
    e_unc = e_v1.copy()
    alt = _synthetic_embedding_sequence(rng, 10.0, seed_shift=3.7)
    for start_s in (40.0, 70.0):
        f0 = int(start_s / 0.04)
        span = int(3.0 / 0.04)
        e_unc[f0:f0 + span] = alt[:span]
    lag_frames = int(0.8 / 0.04)
    e_cand = np.vstack([e_v1[0:lag_frames], e_unc[:-lag_frames]])

    curve_same = V.compute_curve(e_v1, e_v1)
    c_bass = {"bass_med_cos": 0.99, "n_blocks": 50, "bass_ok": True}
    assert V.decide_uncensored(curve_same, c_bass)["passed"] is False
    assert V.decide_quality_clean(curve_same, c_bass)["passed"] is True
    assert len(curve_same["intervals"]) == 0

    curve_unc = V.compute_curve(e_v1, e_cand)
    b_ok = {"bass_med_cos": 0.95, "n_blocks": 50, "bass_ok": True}
    dec = V.decide_uncensored(curve_unc, b_ok)
    assert dec["passed"] is True, f"expected uncensored detection, got {dec} nIv={len(curve_unc['intervals'])}"
    assert V.decide_quality_clean(curve_unc, b_ok)["passed"] is False

    e_other = _synthetic_embedding_sequence(rng, dur, seed_shift=11.0)
    curve_other = V.compute_curve(e_v1, e_other)
    assert V.decide_uncensored(curve_other, b_ok)["passed"] is False
    assert V.decide_uncensored(curve_other, b_ok)["label"] == "other_version"


def test_bass_envelope_gate_rejects_different_beat() -> None:
    sr = 16000
    t = np.arange(60 * sr) / sr
    beat1 = np.sin(2 * np.pi * 55 * t) * (np.sin(2 * np.pi * 2.0 * t) > 0.3)
    mod2 = np.sin(2 * np.pi * 3.7 * t + 1.3 * np.sin(0.4 * t))
    beat2 = np.sin(2 * np.pi * 55 * t) * (mod2 > 0.0)
    c_fake = {"params": {"global_lag_s": 0.0}, "intervals": []}
    b_same = V.compute_bass_gate(beat1.astype(np.float32), beat1.astype(np.float32), c_fake)
    b_diff = V.compute_bass_gate(beat1.astype(np.float32), beat2.astype(np.float32), c_fake)
    assert b_same["bass_med_cos"] > 0.95
    assert b_diff["bass_med_cos"] < 0.75


def test_embedding_store_save_load_and_auto_cleanup(tmp_path: Path) -> None:
    store = V.EmbeddingStore(root=tmp_path)
    emb = np.random.default_rng(1).normal(size=(100, 64)).astype(np.float32)
    store.save("a" * 64, emb, 0.04, 4.0, env=np.ones(200, dtype=np.float32))
    store.save("b" * 64, emb, 0.04, 4.0, env=np.ones(200, dtype=np.float32))
    store.save("v" * 64, emb, 0.04, 4.0, env=np.ones(200, dtype=np.float32))
    loaded = store.load("a" * 64)
    assert loaded is not None and loaded["emb"].dtype == np.float32
    assert np.allclose(loaded["emb"], emb, atol=1e-3)
    assert loaded["env"] is not None and len(loaded["env"]) == 200

    res = store.cleanup_after_job({"a" * 64, "b" * 64, "v" * 64}, keep_shas={"v" * 64})
    assert res["deleted_now"] == 2
    assert not store.emb_path("a" * 64).exists()
    assert store.emb_path("v" * 64).is_file()


# ══════════════════════════════════════════════════════════════════════════════
# Soulseek adapter contract, self-healing supervisor and peer failover
# ══════════════════════════════════════════════════════════════════════════════


@pytest.fixture(autouse=True)
def _reset_slsk_rate_clock():
    C._SLSK_LAST_SEARCH_TS[0] = 0.0
    yield
    C._SLSK_LAST_SEARCH_TS[0] = 0.0


@pytest.mark.asyncio
async def test_soulseek_offline_search_returns_offline_and_triggers_reconnect() -> None:
    calls: list[tuple[str, str]] = []

    async def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        if req.url.path.endswith("/server") and req.method == "GET":
            return httpx.Response(200, json={"isLoggedIn": False, "isConnected": False, "isTransitioning": True, "state": "Disconnecting"})
        if req.method == "PUT" and req.url.path.endswith("/server"):
            return httpx.Response(205)
        return httpx.Response(500, json={"error": "unexpected"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    a = C.SoulseekAdapter(base_url="http://slsk-test:5030/api/v0", api_key="test", http_client=client, min_search_interval_s=0.0)
    try:
        res = await a.search("artist song")
        assert res.status == "offline", f"expected offline status, got {res}"
        assert res.items == []
        assert any(m == "PUT" and p.endswith("/server") for m, p in calls), f"expected reconnect PUT /server, got {calls}"
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_soulseek_health_falls_back_to_application_on_403() -> None:
    async def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/server"):
            return httpx.Response(403)
        if req.url.path.endswith("/application"):
            return httpx.Response(
                200,
                json={"server": {"isLoggedIn": True, "isConnected": True, "isTransitioning": False, "state": "Connected, LoggedIn"}},
            )
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    a = C.SoulseekAdapter(base_url="http://slsk-test:5030/api/v0", api_key="rw-key", http_client=client, min_search_interval_s=0.0)
    try:
        h = await a.health()
        assert h.status == "ok" and h.logged_in is True, h
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_soulseek_409_on_search_is_offline_not_empty_ok() -> None:
    async def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/server") and req.method == "GET":
            return httpx.Response(200, json={"isLoggedIn": True, "isConnected": True, "isTransitioning": False, "state": "Connected, LoggedIn"})
        if req.url.path.endswith("/searches") and req.method == "POST":
            return httpx.Response(409, text="not logged in")
        if req.method == "PUT" and req.url.path.endswith("/server"):
            return httpx.Response(200)
        return httpx.Response(200, json=[])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    a = C.SoulseekAdapter(base_url="http://slsk-test:5030/api/v0", api_key="test", http_client=client, min_search_interval_s=0.0)
    try:
        res = await a.search("some query")
        assert res.status == "offline" and res.error == "post_http_409"
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_soulseek_supervisor_hard_restart_uses_session_jwt(tmp_path: Path, monkeypatch) -> None:
    yml = tmp_path / "slskd.yml"
    yml.write_text("web:\n  port: 5030\n  authentication:\n    username: admin\n    password: 's3cr3t pass'\n", encoding="utf-8")
    monkeypatch.setattr(
        C, "settings",
        dataclasses.replace(base_settings, slsk_config_path=str(yml), slsk_heal_grace_s=10.0, slsk_heal_hard_after_s=30.0),
    )
    seen_auth_headers: list[str | None] = []

    async def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/server") and req.method == "GET":
            return httpx.Response(200, json={"isLoggedIn": False, "isConnected": False, "isTransitioning": True, "state": "Disconnected"})
        if path.endswith("/session") and req.method == "POST":
            body = json.loads(req.content.decode())
            assert body["username"] == "admin" and body["password"] == "s3cr3t pass"
            return httpx.Response(200, json={"token": "jwt-abc"})
        if path.endswith("/application") and req.method == "DELETE":
            seen_auth_headers.append(req.headers.get("Authorization"))
            return httpx.Response(204)
        if req.method == "PUT" and path.endswith("/server"):
            return httpx.Response(200)
        return httpx.Response(204)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    a = C.SoulseekAdapter(base_url="http://slsk-test:5030/api/v0", api_key="apikey", http_client=client, min_search_interval_s=0.0)
    try:
        a._unhealthy_since = time.monotonic() - 120.0
        a._last_put_server_mono = time.monotonic()
        res = await a.supervisor_tick(write_status=False)
        assert res["action_taken"] and res["action_taken"].startswith("hard_restart:ok"), res
        assert seen_auth_headers == ["Bearer jwt-abc"]
    finally:
        await client.aclose()


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")
@pytest.mark.asyncio
async def test_soulseek_download_failover_to_next_peer(tmp_path: Path, monkeypatch) -> None:
    wav_path = tmp_path / "dl.wav"
    sr = 16000
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        samples = (0.2 * np.sin(2 * np.pi * 220 * np.arange(sr * 25) / sr) * 32767).astype(np.int16)
        w.writeframes(samples.tobytes())

    a = C.SoulseekAdapter(base_url="http://slsk-test:5030/api/v0", api_key="test", downloads_dir=tmp_path, http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    tried: list[str] = []

    async def fake_try_peer(peer, size, budget_s):
        tried.append(peer["username"])
        if peer["username"] == "peer_dead":
            return None, "start_timeout", "no_bytes_15s"
        return wav_path, "ok", "succeeded"

    monkeypatch.setattr(a, "_try_peer", fake_try_peer)
    cand = {
        "source": "soulseek", "ext": "wav",
        "origin": {"username": "peer_dead", "filename": "Folder\\Song.wav", "size": wav_path.stat().st_size, "has_free_upload_slot": True, "queue_length": 0},
        "fallback_peers": [{"username": "peer_alive", "filename": "Folder\\Song.wav", "size": wav_path.stat().st_size, "has_free_upload_slot": True, "queue_length": 3}],
    }
    try:
        out = await a.download(cand, tmp_path / "staged")
        assert out.status == "ok" and out.sha256 and out.duration_sec and 24.0 < out.duration_sec < 26.0
        assert "peer_dead" in tried and "peer_alive" in tried and Path(out.path).is_file()
    finally:
        await a.aclose()


# ══════════════════════════════════════════════════════════════════════════════
# DB integration (isolated kwhale_test)
# ══════════════════════════════════════════════════════════════════════════════


@pytest.fixture
async def v3db():
    from app.auth import ensure_seed_user

    await db.apply_schema()
    await ensure_seed_user()
    yield
    await db.close_engine()


async def _mk_user_headers() -> dict[str, str]:
    from app.auth import hash_password
    from app.main import app

    s = uuid.uuid4().hex[:8]
    email = f"v3-{s}@example.com"
    await db.execute(
        "INSERT INTO users (username, password_hash, email, role) VALUES (:u, :p, :e, 'user')",
        {"u": f"v3-{s}", "p": hash_password("pw"), "e": email},
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post("/v1/auth/login", json={"email": email, "password": "pw"})
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['accessToken']}"}


@pytest.mark.asyncio
async def test_user_reports_no_7d_cooldown_no_review_block_and_bad_quality_merges(v3db) -> None:
    from app.main import app

    headers = await _mk_user_headers()
    rows = await db.execute_returning(
        "INSERT INTO tracks (title, artists, duration_sec, last_seen_at) VALUES ('V3 CQ Test', ARRAY['Art'], 180, NOW()) RETURNING id"
    )
    tid = int(rows[0]["id"])
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(f"/v1/tracks/{tid}/censorship", json={"reason": "bad_quality"}, headers={**headers, "Idempotency-Key": str(uuid.uuid4())})
            assert r.status_code == 200, r.text
            j = await db.fetch_one("SELECT id, kind, state FROM replacement_jobs WHERE track_id = :t AND state = 'queued'", {"t": tid})
            assert j and j["kind"] == "wrong_version", j

            await db.execute("UPDATE replacement_jobs SET state = 'review' WHERE id = :i", {"i": j["id"]})
            r2 = await client.post(f"/v1/tracks/{tid}/censorship", json={"reason": "bad_quality"}, headers={**headers, "Idempotency-Key": str(uuid.uuid4())})
            assert r2.status_code == 200
            states = await db.fetch_all("SELECT state FROM replacement_jobs WHERE track_id = :t", {"t": tid})
            st = [s["state"] for s in states]
            assert "queued" in st and st.count("review") == 0, f"review block still active: {st}"

            await db.execute("UPDATE replacement_jobs SET state = 'not_found', finished_at = NOW() - INTERVAL '1 day' WHERE track_id = :t AND state = 'queued'", {"t": tid})
            await client.post(f"/v1/tracks/{tid}/censorship", json={"reason": "bad_quality"}, headers={**headers, "Idempotency-Key": str(uuid.uuid4())})
            jq = await db.fetch_one(
                "SELECT run_after < NOW() + INTERVAL '1 hour' AS soon FROM replacement_jobs WHERE track_id = :t AND state = 'queued'", {"t": tid}
            )
            assert jq and jq["soon"] is True
    finally:
        await db.execute("DELETE FROM tracks WHERE id = :t", {"t": tid})


@pytest.mark.asyncio
async def test_schema_upgrades_legacy_checks_and_supports_noise_fake_enc_embedding(v3db) -> None:
    await db.execute("ALTER TABLE replacement_candidates DROP CONSTRAINT IF EXISTS replacement_candidates_lossless_verdict_check")
    await db.execute("ALTER TABLE replacement_candidates ADD CONSTRAINT replacement_candidates_lossless_verdict_check CHECK (lossless_verdict IN ('verified_clean','suspect_lossy_source','invalid','not_lossless'))")
    await db.execute("DELETE FROM schema_flags WHERE key = 'replacement_v3_checks_v1'")
    await db.apply_schema()
    await db.apply_schema()

    trows = await db.execute_returning("INSERT INTO tracks (title, artists, duration_sec, last_seen_at) VALUES ('Chk', ARRAY['A'], 100, NOW()) RETURNING id")
    tid = int(trows[0]["id"])
    try:
        jrows = await db.execute_returning("INSERT INTO replacement_jobs (track_id, kind, state) VALUES (:t, 'censored', 'queued') RETURNING id", {"t": tid})
        jid = int(jrows[0]["id"])
        crows = await db.execute_returning(
            "INSERT INTO replacement_candidates (job_id, source, external_ref, lossless_verdict) VALUES (:j, 'vk', 'c1', 'noise_fake') RETURNING id",
            {"j": jid},
        )
        cid = int(crows[0]["id"])
        await db.execute(
            "INSERT INTO replacement_pairs (job_id, candidate_id, pass, v1_sha, cand_sha, analysis_status) VALUES (:j, :c, 'ENC', 'v', 'c', 'ok')",
            {"j": jid, "c": cid},
        )
        await db.execute("INSERT INTO replacement_decisions (job_id, stage, verdict) VALUES (:j, 'embedding', 'ok')", {"j": jid})
        assert cid > 0
    finally:
        await db.execute("DELETE FROM tracks WHERE id = :t", {"t": tid})


@pytest.mark.asyncio
async def test_apply_v3_updates_metadata_and_rollback_restores_it(v3db, tmp_path: Path, monkeypatch) -> None:
    from app.services.identity import identity_hash

    rows = await db.execute_returning(
        "INSERT INTO tracks (title, artists, duration_sec, isrc, identity_hash, last_seen_at) "
        "VALUES ('Song (speed up)', ARRAY['Artist'], 149, NULL, 'oldhash', NOW()) RETURNING id"
    )
    tid = int(rows[0]["id"])
    other_ih = identity_hash("Чистое название", ["Artist"])

    async def fake_replace(track_id, tmp_path_arg, mime, quarantine_reason="censorship", permanent=True, job_id=None, update_duration=False, rebuild_transcodes=False):
        await db.execute("UPDATE tracks SET duration_sec = 200 WHERE id = :i", {"i": track_id})
        vr = await db.execute_returning(
            "INSERT INTO track_versions (track_id, job_id, file_path, reason) VALUES (:t, :j, :fp, :r) RETURNING id",
            {"t": track_id, "j": job_id, "fp": str(tmp_path_arg), "r": quarantine_reason},
        )
        return {"filePath": str(tmp_path_arg), "versionId": int(vr[0]["id"])}

    monkeypatch.setattr(library, "replace_track_file", fake_replace)
    monkeypatch.setattr("app.services.transcode.cleanup_track_transcodes", lambda tid: None)

    try:
        dup = await db.execute_returning(
            "INSERT INTO tracks (title, artists, duration_sec, identity_hash, last_seen_at) VALUES ('Чистое название', ARRAY['Artist'], 200, :ih, NOW()) RETURNING id",
            {"ih": other_ih},
        )
        dup_id = int(dup[0]["id"])
        await db.execute("INSERT INTO track_sources (track_id, connector, external_id, file_path, available) VALUES (:t, 'local', :e, '/tmp/nonexist', TRUE)", {"t": dup_id, "e": f"e-{dup_id}"})

        f1 = tmp_path / "cand1.mp3"
        f1.write_bytes(b"fake-audio-1" * 1000)
        m1 = {"report": {"reference": {"isrc": "USZZ00000099", "ref_duration_s": 200, "canonical": {"title": "Чистое название", "artists": ["Artist"]}}}}
        j1 = await db.execute_returning(
            "INSERT INTO replacement_jobs (track_id, kind, state, shadow, metrics) VALUES (:t, 'wrong_version', 'queued', FALSE, CAST(:m AS jsonb)) RETURNING id",
            {"t": tid, "m": json.dumps(m1)},
        )
        jid1 = int(j1[0]["id"])
        c1 = await db.execute_returning(
            "INSERT INTO replacement_candidates (job_id, source, external_ref, staging_path, download_status, lossless_verdict) VALUES (:j, 'vk', 'x1', :sp, 'ok', 'not_lossless') RETURNING id",
            {"j": jid1, "sp": str(f1)},
        )
        await db.execute("UPDATE replacement_jobs SET applied_candidate_id = :c WHERE id = :j", {"c": c1[0]["id"], "j": jid1})
        res1 = await E.apply_candidate_v3(jid1, int(c1[0]["id"]), auto=True)
        assert res1.get("review_reason") == "metadata_identity_collision", res1
        t_unchanged = await db.fetch_one("SELECT title, isrc FROM tracks WHERE id = :i", {"i": tid})
        assert t_unchanged["title"] == "Song (speed up)"
        await db.execute("DELETE FROM tracks WHERE id = :i", {"i": dup_id})
        await db.execute("UPDATE replacement_jobs SET state = 'cancelled' WHERE id = :i", {"i": jid1})

        f2 = tmp_path / "cand2.mp3"
        f2.write_bytes(b"fake-audio-2" * 1000)
        j2 = await db.execute_returning(
            "INSERT INTO replacement_jobs (track_id, kind, state, shadow, metrics) VALUES (:t, 'wrong_version', 'queued', FALSE, CAST(:m AS jsonb)) RETURNING id",
            {"t": tid, "m": json.dumps(m1)},
        )
        jid2 = int(j2[0]["id"])
        c2 = await db.execute_returning(
            "INSERT INTO replacement_candidates (job_id, source, external_ref, staging_path, download_status, lossless_verdict) VALUES (:j, 'vk', 'x2', :sp, 'ok', 'not_lossless') RETURNING id",
            {"j": jid2, "sp": str(f2)},
        )
        await db.execute("UPDATE replacement_jobs SET applied_candidate_id = :c WHERE id = :j", {"c": c2[0]["id"], "j": jid2})
        res2 = await E.apply_candidate_v3(jid2, int(c2[0]["id"]), auto=True)
        assert res2.get("applied") is True, res2
        after = await db.fetch_one("SELECT title, isrc, identity_hash FROM tracks WHERE id = :i", {"i": tid})
        assert after["title"] == "Чистое название" and after["isrc"] == "USZZ00000099"
        assert after["identity_hash"] == other_ih

        arch = tmp_path / "archived_old.mp3"
        arch.write_bytes(b"old" * 100)
        vrows = await db.execute_returning(
            "INSERT INTO track_versions (track_id, job_id, file_path, reason) VALUES (:t, :j, :fp, 'wrong_version') RETURNING id",
            {"t": tid, "j": jid2, "fp": str(arch)},
        )
        jm = await db.fetch_one("SELECT metrics->'before_metadata' AS bm FROM replacement_jobs WHERE id = :i", {"i": jid2})
        assert jm and jm["bm"] and jm["bm"]["title"] == "Song (speed up)"
        await library.rollback_track_version(int(vrows[0]["id"]), rebuild_transcodes=False)
        restored = await db.fetch_one("SELECT title, isrc FROM tracks WHERE id = :i", {"i": tid})
        assert restored["title"] == "Song (speed up)" and restored["isrc"] is None, restored
    finally:
        await db.execute("DELETE FROM tracks WHERE id = :t", {"t": tid})


@pytest.mark.asyncio
async def test_execute_pool_phase_routes_downloads_strictly_to_matching_adapter(v3db, tmp_path: Path, monkeypatch) -> None:
    """Each download worker must only pull candidates belonging to its own source adapter."""
    from types import SimpleNamespace

    from app.services.replacement.connectors_v3 import DownloadOutcome, SearchOutcome, SourceHealth

    rows = await db.execute_returning(
        "INSERT INTO tracks (title, artists, duration_sec, last_seen_at) VALUES ('Route Test', ARRAY['Art'], 150, NOW()) RETURNING id"
    )
    tid = int(rows[0]["id"])
    jrows = await db.execute_returning(
        "INSERT INTO replacement_jobs (track_id, kind, state) VALUES (:t, 'censored', 'queued') RETURNING id",
        {"t": tid},
    )
    jid = int(jrows[0]["id"])

    v1 = tmp_path / "v1.mp3"
    v1.write_bytes(b"v1-audio")
    cand_files: dict[str, Path] = {}
    for name in ("vk", "soundcloud"):
        p = tmp_path / f"{name}.mp3"
        p.write_bytes(f"{name}-audio".encode())
        cand_files[name] = p

    seen_by_adapter: dict[str, list[str]] = {"soulseek": [], "vk": [], "soundcloud": []}

    class _FakeAdapter:
        def __init__(self, name: str, kind: str, items: list[dict[str, Any]]) -> None:
            self.name = name
            self.kind = kind
            self._items = items

        async def health(self) -> SourceHealth:
            return SourceHealth(status="ok", logged_in=True, latency_ms=1)

        async def search(self, query: str, **kw: Any) -> SearchOutcome:
            return SearchOutcome(status="ok", items=self._items, raw_count=len(self._items), complete=True, elapsed_s=0.01)

        async def download(self, item: dict[str, Any], staging_dir: Path, budget_s: float = 30.0) -> DownloadOutcome:
            seen_by_adapter[self.name].append(str(item.get("source")))
            if item.get("source") != self.name:
                return DownloadOutcome(status="failed", error=f"cross_adapter:{self.name}_got_{item.get('source')}")
            p = cand_files[self.name]
            sha = f"sha-{self.name}-{item['external_ref']}"
            return DownloadOutcome(status="ok", path=str(p), sha256=sha, size_bytes=p.stat().st_size, duration_sec=150.0, bitrate_kbps=320, codec="mp3")

    class _FakeRunner:
        batch_size = 4
        stats = {"batches": 0, "computed": 0, "cache_hits": 0}

        async def get_or_encode(self, files: list[dict[str, Any]], work_dir: Path, cancel_check=None) -> dict[str, Any]:
            return {}

    class _FakeStore:
        pass

    async def _fake_analyze(path: Path, sha: str) -> Any:
        return SimpleNamespace(decode_ok=True, verdict="not_lossless", noise_fake=False, codec="mp3", bitrate_kbps=320, to_dict=lambda: {"verdict": "not_lossless"})

    adapters = [
        _FakeAdapter("soulseek", "p2p", []),
        _FakeAdapter("vk", "http_stream", [
            {"source": "vk", "external_ref": f"vk-{i}", "title": "Route Test", "artists": ["Art"], "duration_sec": 150, "ext": "mp3", "origin": {}}
            for i in range(4)
        ]),
        _FakeAdapter("soundcloud", "http_stream", [
            {"source": "soundcloud", "external_ref": f"sc-{i}", "title": "Route Test", "artists": ["Art"], "duration_sec": 150, "ext": "m4a", "origin": {}}
            for i in range(4)
        ]),
    ]

    try:
        ctx = E.V3Context(
            job={"id": jid, "batch_no": 0}, job_id=jid, track_id=tid, kind="censored", shadow=False,
            track={"id": tid, "title": "Route Test", "artists": ["Art"], "duration_sec": 150},
            v1_path=v1, v1_sha="sha-v1", work_dir=tmp_path / "work", staging_dir=tmp_path / "stage",
            store=_FakeStore(), runner=_FakeRunner(), report={},
        )
        ctx.work_dir.mkdir(parents=True, exist_ok=True)
        ctx.staging_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(ctx, "analyze_lossless", _fake_analyze)

        async def _eval(db_id, item, path, dl, la):
            return {"passed": False, "label": "same_censored", "reasons": ["test"], "already_recorded": False}

        ref = {"ref_duration_s": 150.0, "clean_query": {"artist_title_q": "Art Route Test", "title_only_q": "Route Test", "title": "Route Test", "artist": "Art"}}
        res = await E._execute_pool_phase(
            ctx, mode="uncensored", ref=ref, adapters=adapters,
            evaluate_fn=_eval, stop_rule=lambda passers: False, phase_report={}, phase_key="uncens_phase",
        )
        assert seen_by_adapter["soulseek"] == [], f"soulseek must not pull foreign items: {seen_by_adapter}"
        assert seen_by_adapter["vk"] == ["vk"] * 4, seen_by_adapter
        assert seen_by_adapter["soundcloud"] == ["soundcloud"] * 4, seen_by_adapter
        assert res["download_failed"] == 0, res
        assert res["downloaded_ok"] == 8, res
    finally:
        await db.execute("DELETE FROM tracks WHERE id = :t", {"t": tid})
