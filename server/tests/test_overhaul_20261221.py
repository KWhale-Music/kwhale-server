"""Regression tests for the 2026-12-21 overhaul (covers/AVIF, security, rec, smart shuffle, WebM Opus)."""

from __future__ import annotations

import asyncio
import io
import json
import time
import uuid
from collections import Counter
from types import SimpleNamespace

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from app import auth, db, httpcore, indexer
from app.config import settings
from app.errors import ProblemError
from app.main import app
from app.services import gc, normalize, transcode
from app.services.rec import scoring, sequencer, stats, tagger
from app.v1 import images


@pytest.fixture(autouse=True)
async def _schema():
    auth.clear_user_cache()
    images.clear_negative_cache()
    tagger.reset_llm_circuit_breaker()
    await db.apply_schema()
    await auth.ensure_seed_user()
    yield
    auth.clear_user_cache()
    images.clear_negative_cache()
    tagger.reset_llm_circuit_breaker()
    await db.close_engine()


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
async def auth_headers(client):
    r = await client.post(
        "/v1/auth/login",
        json={"email": settings.seed_email, "password": settings.seed_password},
    )
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['accessToken']}"}


def _png_bytes(size: tuple[int, int] = (200, 200), color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_cover_url_sanitization_and_itunes_bucket():
    assert httpcore.connector_for_url("https://is1-ssl.mzstatic.com/image/thumb/a.jpg") == "itunes"
    assert httpcore.connector_for_url("https://itunes.apple.com/search") == "itunes"
    assert normalize.sanitize_cover_url("/api/avatar/123") is None
    assert normalize.sanitize_cover_url("ftp://example.com/a.jpg") is None
    assert normalize.sanitize_cover_url("local-art://42") == "local-art://42"
    assert normalize.sanitize_cover_url("upload://abc123") == "upload://abc123"
    nested = (
        "https://cdn-images.dzcdn.net/images/cover/"
        "https://cdn-images.dzcdn.net/images/cover/abc/500x500-000000-80-0-0.jpg/"
        "1000x1000-000000-80-0-0.jpg"
    )
    assert (
        normalize.sanitize_cover_url(nested)
        == "https://cdn-images.dzcdn.net/images/cover/abc/500x500-000000-80-0-0.jpg"
    )
    assert (
        normalize.sanitize_cover_url("https://cdn-images.dzcdn.net/images/cover/None/500x500-000000-80-0-0.jpg")
        is None
    )


def test_avif_encode_and_resize():
    raw = _png_bytes((1400, 1400))
    enc, mime, w, h = images._normalize_stored_image(raw)
    assert w == 1000 and h == 1000
    assert mime in ("image/avif", "image/webp")
    assert len(enc) > 0
    resized, rmime, _etag = images._resize(enc, "sm")
    assert rmime in ("image/avif", "image/webp")
    with Image.open(io.BytesIO(resized)) as im:
        assert max(im.size) <= 300


@pytest.mark.asyncio
async def test_image_singleflight_negative_cache_and_fast_304(monkeypatch, client):
    url = "https://example.test/singleflight-cover.jpg"
    ref = await images.image_ref(url)
    calls = 0

    async def fake_fetch(_url: str) -> bytes:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return _png_bytes((120, 120))

    monkeypatch.setattr(images, "_fetch_cover_bytes", fake_fetch)
    r1, r2 = await asyncio.gather(images.get_image(ref.id, "sm"), images.get_image(ref.id, "sm"))
    assert calls == 1
    assert r1.status_code == 200 and r2.status_code == 200
    etag = r1.headers["ETag"]

    # Fast 304 must NOT call get_image / read BLOB bytes.
    async def boom_get(*_a, **_kw):
        raise AssertionError("get_image should not be called on 304 meta hit")

    monkeypatch.setattr("app.v1.images_router.get_image", boom_get)
    r304 = await client.get(f"/v1/images/{ref.id}?size=sm", headers={"If-None-Match": etag})
    assert r304.status_code == 304

    # First failure raises 502 and populates negative cache; second serves placeholder (max-age=60, no immutable).
    bad_ref = await images.image_ref("https://example.test/broken-cover.jpg")

    async def fail_fetch(_url: str) -> bytes:
        raise ProblemError(502, "upstream_error", "boom")

    monkeypatch.setattr(images, "_fetch_cover_bytes", fail_fetch)
    with pytest.raises(ProblemError) as exc:
        await images.get_image(bad_ref.id, "sm")
    assert exc.value.status == 502

    neg_resp = await images.get_image(bad_ref.id, "sm")
    assert neg_resp.status_code == 200
    cc = neg_resp.headers["Cache-Control"].lower()
    assert "max-age=60" in cc and "immutable" not in cc
    assert neg_resp.headers.get("X-Cover-Fallback") == "negative-cache"


@pytest.mark.asyncio
async def test_image_refs_batch_strips_whitespace():
    url = "  https://example.test/padded-cover.jpg  "
    refs = await images.image_refs_batch([url])
    assert refs[url].id == refs[url.strip()].id
    assert refs[url].id != images.PLACEHOLDER_ID


@pytest.mark.asyncio
async def test_gc_pins_playlist_and_local_art_covers():
    user = await db.fetch_one("SELECT id FROM users ORDER BY id LIMIT 1")
    assert user is not None
    pl_cover = "https://example.test/playlist-pinned.jpg"
    trows = await db.execute_returning(
        "INSERT INTO tracks (title, artists, cover_url, last_seen_at) VALUES ('PL Song', '{Art}', :c, NOW()) RETURNING id",
        {"c": pl_cover},
    )
    tid = int(trows[0]["id"])
    prows = await db.execute_returning(
        "INSERT INTO playlists (user_id, name) VALUES (:u, 'Keep Cover') RETURNING id",
        {"u": user["id"]},
    )
    await db.execute(
        "INSERT INTO playlist_tracks (playlist_id, track_id, position) VALUES (:p, :t, 0)",
        {"p": prows[0]["id"], "t": tid},
    )
    pl_iid = (await images.image_ref(pl_cover)).id
    local_art_url = f"local-art://{tid}"
    la_iid = (await images.image_ref(local_art_url)).id
    await db.execute(
        "UPDATE images SET last_accessed_at = NOW() - INTERVAL '120 days', created_at = NOW() - INTERVAL '120 days' WHERE id = ANY(:ids)",
        {"ids": [pl_iid, la_iid]},
    )
    await gc.run_gc()
    remaining = await db.fetch_all("SELECT id FROM images WHERE id = ANY(:ids)", {"ids": [pl_iid, la_iid]})
    assert {r["id"] for r in remaining} == {pl_iid, la_iid}


@pytest.mark.asyncio
async def test_atomic_refresh_and_real_client_ip(client):
    login_r = await client.post(
        "/v1/auth/login",
        json={"email": settings.seed_email, "password": settings.seed_password},
    )
    rt = login_r.json()["refreshToken"]
    r1, r2 = await asyncio.gather(
        client.post("/v1/auth/refresh", json={"refreshToken": rt}),
        client.post("/v1/auth/refresh", json={"refreshToken": rt}),
    )
    codes = sorted([r1.status_code, r2.status_code])
    assert codes == [200, 401]

    req = SimpleNamespace(
        client=SimpleNamespace(host="172.18.0.5"),
        headers={"x-forwarded-for": "1.2.3.4, 93.184.216.34, 10.0.0.2"},
    )
    assert auth.real_client_ip(req) == "93.184.216.34"
    req_ext = SimpleNamespace(
        client=SimpleNamespace(host="93.184.216.99"),
        headers={"x-forwarded-for": "9.9.9.9"},
    )
    assert auth.real_client_ip(req_ext) == "93.184.216.99"


@pytest.mark.asyncio
async def test_tagger_circuit_breaker_and_batch_embeddings(monkeypatch):
    calls = 0

    class FakeClient:
        def __init__(self, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, url, **_kw):
            nonlocal calls
            calls += 1
            req = httpx.Request("POST", url)
            if "embeddings" in url:
                return httpx.Response(
                    200,
                    json={"data": [{"index": 1, "embedding": [0.2, 0.3]}, {"index": 0, "embedding": [0.1, 0.4]}]},
                    request=req,
                )
            return httpx.Response(429, request=req)

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    old_emb_url = settings.giga_embeddings_url
    object.__setattr__(settings, "giga_embeddings_url", "http://emb.test/v1/embeddings")
    try:
        vecs = await indexer.embed_texts_batch(["a", "b"])
        assert vecs == [[0.1, 0.4], [0.2, 0.3]]
        assert calls == 1

        rows = [{"track_id": 1, "title": "Song", "artists": ["Art"]}]
        for _ in range(4):
            res = await tagger.tag_batch(rows, api_key="test-key", endpoint="http://llm.test/v1")
            assert 1 in res
        # Threshold=3 opens breaker so 4th call does not hit HTTP.
        assert calls == 4
    finally:
        object.__setattr__(settings, "giga_embeddings_url", old_emb_url)


def test_full_queue_diversify_and_sequencer_perf():
    items = []
    for i in range(600):
        artist = f"Artist {i % 15}" if i >= 30 else "Wall Artist"
        album = "Single"
        cand = scoring.Candidate(
            track_id=i + 1,
            artist=artist,
            artists=[artist],
            album=album,
            energy=0.2 + (i % 10) * 0.08,
            bpm=90.0 + (i % 50),
        )
        items.append(scoring.Scored(candidate=cand, score=1.0 - i * 0.001, reason_code="taste"))

    div = scoring.diversify(items, max_per_artist=2, max_per_album=2, max_genre_share=1.0, target_size=40)
    assert len(div) == 600
    # First 40 window should NOT have 30 Wall Artist tracks clumped together.
    first_40_wall = sum(1 for x in div[:40] if x.candidate.artist == "Wall Artist")
    assert first_40_wall < 15

    t0 = time.monotonic()
    seq = sequencer.sequence_playlist(div, arc="wave", seed=7, lookahead_window=80)
    dt = time.monotonic() - t0
    assert len(seq) == 600
    assert Counter(x.candidate.track_id for x in seq) == Counter(x.candidate.track_id for x in items)
    assert dt < 1.0


@pytest.mark.asyncio
async def test_calibrator_keeps_short_skips_and_bounds_novelty():
    user = await db.fetch_one("SELECT id FROM users ORDER BY id LIMIT 1")
    trow = await db.execute_returning(
        "INSERT INTO tracks (title, artists, last_seen_at) VALUES ('Cal', '{A}', NOW()) RETURNING id"
    )
    tid = int(trow[0]["id"])
    # Preserve custom pref_parts stored in DB.
    custom_parts = {"audio": 0.4, "text": 0.3, "cooc": 0.1, "genre": 0.1, "artist": 0.1}
    await db.execute(
        """
        INSERT INTO scoring_profiles (label, params, version, updated_at)
        VALUES ('default', CAST(:p AS jsonb), 1, NOW())
        ON CONFLICT (label) DO UPDATE SET params = EXCLUDED.params
        """,
        {"p": json.dumps({"pref_parts": custom_parts})},
    )
    for _idx in range(35):
        await db.execute(
            """
            INSERT INTO events (id, user_id, track_id, type, payload, occurred_at)
            VALUES (:eid, :u, :t, 'skip', CAST(:p AS jsonb), NOW())
            """,
            {
                "eid": str(uuid.uuid4()),
                "u": user["id"],
                "t": tid,
                "p": json.dumps({"listenedMs": 1500, "trackDurationMs": 180000, "context": {"mixId": "personal"}}),
            },
        )
    updated = await stats.calibrate_scoring_profiles(min_signals=30)
    assert updated >= 1
    row = await db.fetch_one("SELECT params FROM scoring_profiles WHERE label = 'default'")
    params = row["params"] if isinstance(row["params"], dict) else json.loads(row["params"])
    assert params["calibratedScope"] == "mix"
    assert params["positiveRate"] == 0.0
    assert params["novelty"] <= 0.32
    assert params["pref_parts"] == custom_parts


@pytest.mark.asyncio
async def test_smart_shuffle_endpoint_preserves_multiset(client, auth_headers):
    ids = []
    for i in range(6):
        row = await db.execute_returning(
            "INSERT INTO tracks (title, artists, album, last_seen_at) VALUES (:ti, :ar, 'Alb', NOW()) RETURNING id",
            {"ti": f"Track {i}", "ar": [f"Art {i % 3}"]},
        )
        ids.append(str(row[0]["id"]))
    payload_ids = [*ids, ids[0], "999999999"]
    r = await client.post(
        "/v1/recommendations/shuffle",
        headers=auth_headers,
        json={"trackIds": payload_ids, "seedTrackId": ids[1], "seed": 42},
    )
    assert r.status_code == 200
    out = r.json()["trackIds"]
    assert Counter(out) == Counter(payload_ids)


@pytest.mark.asyncio
async def test_transcode_helpers_and_edge_safe_stream_routes(client, auth_headers, tmp_path, monkeypatch):
    assert transcode.normalize_quality("160") == "high"
    assert transcode.normalize_quality("opus96") == "normal"
    assert transcode.normalize_quality("64k") == "low"
    assert transcode.normalize_quality("bogus") is None

    old_music_dir = settings.music_dir
    object.__setattr__(settings, "music_dir", tmp_path)
    try:
        row = await db.execute_returning(
            "INSERT INTO tracks (title, artists, last_seen_at) VALUES ('TC Song', '{TC}', NOW()) RETURNING id"
        )
        tid = int(row[0]["id"])
        src = tmp_path / "src.flac"
        src.write_bytes(b"fLaC" + b"0" * 512)
        await db.execute(
            """
            INSERT INTO track_sources (track_id, connector, external_id, quality_tier, mime, file_path, available)
            VALUES (:t, 'local', :e, 100, 'audio/flac', :p, TRUE)
            """,
            {"t": tid, "e": f"local::tc-{tid}.flac", "p": str(src)},
        )

        tc_file = transcode.transcode_path(tid, "high")
        tc_file.parent.mkdir(parents=True, exist_ok=True)
        tc_file.write_bytes(b"\x1a\x45\xdf\xa3" + b"w" * 200)

        r_path = await client.get(f"/v1/tracks/{tid}/stream/high", headers={**auth_headers, "Range": "bytes=0-15"})
        assert r_path.status_code == 206
        assert r_path.headers["content-type"].startswith("audio/webm")
        assert r_path.headers["x-audio-representation"] == "opus160"

        r_head = await client.head(f"/v1/tracks/{tid}/stream/high", headers=auth_headers)
        assert r_head.status_code == 200
        assert r_head.headers["x-audio-representation"] == "opus160"

        r_bad = await client.get(f"/v1/tracks/{tid}/stream/ultra", headers=auth_headers)
        assert r_bad.status_code == 400

        r_qry = await client.get(f"/v1/tracks/{tid}/stream?quality=high", headers=auth_headers)
        assert r_qry.status_code == 200
        assert "no-store" in r_qry.headers["cache-control"].lower()
        assert r_qry.headers.get("x-accel-expires") == "0"

        r_dl = await client.get(f"/v1/tracks/{tid}/download?quality=high", headers=auth_headers)
        assert r_dl.status_code == 200
        assert r_dl.headers["x-audio-representation"] == "opus160"
        assert ".webm" in r_dl.headers["content-disposition"]

        assert transcode.cleanup_track_transcodes(tid) == 1
    finally:
        object.__setattr__(settings, "music_dir", old_music_dir)
