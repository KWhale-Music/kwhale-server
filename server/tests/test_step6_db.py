"""DB regression tests for Step 6 fixes: ISRC partial conflict, cross-script merge, albums, local search."""

from __future__ import annotations

import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from app import auth, db
from app.config import settings
from app.connectors.base import AlbumMeta, ArtistMeta, TrackMeta
from app.main import app
from app.repair import clean_synthetic_artist_sources
from app.services import albums as albums_service
from app.services import entity_upsert, merge, resolve, search_service


@pytest.fixture(autouse=True)
async def _schema():
    auth.clear_user_cache()
    await db.apply_schema()
    await auth.ensure_seed_user()
    yield
    auth.clear_user_cache()
    await db.close_engine()


@pytest.mark.asyncio
async def test_upsert_track_with_isrc_partial_unique_index():
    isrc = f"RU{uuid.uuid4().hex[:10].upper()}"
    meta = TrackMeta(
        connector="icm",
        external_id=f"ext1:{isrc}",
        title="ISRC Track",
        artists=["Artist"],
        album="Album",
        duration_sec=180,
        isrc=isrc,
        quality_tier=65,
    )
    tid1 = await search_service._upsert_track(meta, [meta])
    meta2 = TrackMeta(
        connector="yandex",
        external_id=f"ext2:{isrc}",
        title="ISRC Track",
        artists=["Artist"],
        album="Album",
        duration_sec=180,
        isrc=isrc,
        quality_tier=85,
    )
    tid2 = await search_service._upsert_track(meta2, [meta2])
    assert tid1 == tid2


@pytest.mark.asyncio
async def test_entity_upsert_protects_case_and_skips_synthetic_artist_sources():
    uid = uuid.uuid4().hex[:6]
    a1 = await entity_upsert.upsert_artist(
        ArtistMeta(connector="icm", external_id=f"mb:{uid}", name="Мэйби Бэйби")
    )
    a2 = await entity_upsert.upsert_artist(
        ArtistMeta(connector="yandex", external_id=f"ym:{uid}", name="МЭЙБИ БЭЙБИ")
    )
    assert a1 == a2
    row = await db.fetch_one("SELECT name FROM artists WHERE id = :i", {"i": a1})
    assert row["name"] == "Мэйби Бэйби"

    alb_id = await entity_upsert.upsert_album(
        AlbumMeta(
            connector="yandex",
            external_id=f"alb:{uid}",
            title="BABYCORE",
            artist_name="Мэйби Бэйби",
            track_count=8,
        )
    )
    assert alb_id > 0
    bad = await db.fetch_one(
        "SELECT 1 FROM artist_sources WHERE external_id LIKE 'album:%'",
    )
    assert bad is None


@pytest.mark.asyncio
async def test_cross_script_artist_merge_and_synthetic_cleanup():
    ru_id = (
        await db.execute_returning(
            "INSERT INTO artists (name) VALUES ('Валентин Стрыкало') RETURNING id"
        )
    )[0]["id"]
    lat_id = (
        await db.execute_returning(
            "INSERT INTO artists (name, cover_url) VALUES ('Valentin Strykalo', 'https://img/v.jpg') RETURNING id"
        )
    )[0]["id"]
    await db.execute(
        "INSERT INTO artist_sources (artist_id, connector, external_id) VALUES (:a, 'yandex', 'ys_1'), (:a, 'yandex', 'album:999')",
        {"a": ru_id},
    )
    await db.execute(
        "INSERT INTO artist_sources (artist_id, connector, external_id) VALUES (:a, 'icm', 'icm_1')",
        {"a": lat_id},
    )
    # Short homonyms must not merge unless they share an album title
    m_ru = (await db.execute_returning("INSERT INTO artists (name) VALUES ('Мия') RETURNING id"))[0]["id"]
    m_lat = (await db.execute_returning("INSERT INTO artists (name) VALUES ('Mia') RETURNING id"))[0]["id"]

    cleaned = await clean_synthetic_artist_sources(dry_run=False)
    assert cleaned["deleted"] >= 1
    res = await merge.merge_duplicate_artists(dry_run=False)
    assert res["merged"] >= 1

    survivor = await db.fetch_one("SELECT id, name FROM artists WHERE id IN (:a, :b)", {"a": ru_id, "b": lat_id})
    assert survivor["name"] == "Валентин Стрыкало"
    srcs = await db.fetch_all(
        "SELECT connector, external_id FROM artist_sources WHERE artist_id = :i",
        {"i": survivor["id"]},
    )
    assert {(s["connector"], s["external_id"]) for s in srcs} == {("yandex", "ys_1"), ("icm", "icm_1")}
    assert (await db.fetch_one("SELECT COUNT(*) AS n FROM artists WHERE id IN (:a, :b)", {"a": m_ru, "b": m_lat}))["n"] == 2


@pytest.mark.asyncio
async def test_albums_multi_source_fallback_and_cross_script_resolve(monkeypatch):
    albums_service.clear_tracklist_cache()
    aid = (await db.execute_returning("INSERT INTO artists (name) VALUES ('Валентин Стрыкало') RETURNING id"))[0]["id"]
    alb = (
        await db.execute_returning(
            "INSERT INTO albums (title, artist_id, track_count) VALUES ('Смирись и расслабься!', :a, 17) RETURNING id",
            {"a": aid},
        )
    )[0]["id"]
    await db.execute(
        "INSERT INTO album_sources (album_id, connector, external_id) VALUES (:al, 'soundcloud', 'sc_dead'), (:al, 'icm', 'icm_ok')",
        {"al": alb},
    )

    class DeadSC:
        async def is_available(self):
            return True

        async def album_tracks(self, ext_id):
            raise RuntimeError("401 Unauthorized")

    class GoodICM:
        async def is_available(self):
            return True

        async def album_tracks(self, ext_id):
            return [
                TrackMeta(
                    connector="icm",
                    external_id="t1",
                    title="Кладбище самолётов",
                    artists=["Valentin Strykalo"],
                    album="Смирись и расслабься!",
                    track_number=1,
                    duration_sec=200,
                )
            ]

    monkeypatch.setattr(
        albums_service,
        "get_connector",
        lambda name: DeadSC() if name == "soundcloud" else (GoodICM() if name == "icm" else None),
    )
    monkeypatch.setattr("app.services.source_accounts.enabled_connectors", lambda: _const({"soundcloud", "icm"}))

    async def _const(v):
        return v

    res = await albums_service.get_album(alb, None)
    assert res is not None
    assert len(res["tracks"]["items"]) == 1
    assert resolve._artist_name_matches("Valentin Strykalo", "Валентин Стрыкало")


@pytest.mark.asyncio
async def test_search_mode_local_returns_albums_and_stream_link(tmp_path):
    aid = (await db.execute_returning("INSERT INTO artists (name) VALUES ('Мэйби Бэйби') RETURNING id"))[0]["id"]
    await db.execute(
        "INSERT INTO albums (title, artist_id, track_count) VALUES ('BABYCORE', :a, 8)",
        {"a": aid},
    )
    tid = (
        await db.execute_returning(
            "INSERT INTO tracks (title, artists, album, duration_sec) VALUES ('Бэм Марджера', '{\"Мэйби Бэйби\"}', 'BABYCORE', 150) RETURNING id"
        )
    )[0]["id"]

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r_login = await client.post(
            "/v1/auth/login",
            json={"email": settings.seed_email, "password": settings.seed_password},
        )
        headers = {"Authorization": f"Bearer {r_login.json()['accessToken']}"}
        r_s = await client.get("/v1/search?q=BABYCORE&type=all&mode=local", headers=headers)
        assert r_s.status_code == 200
        data = r_s.json()
        assert any(a["title"] == "BABYCORE" for a in data["albums"])

        r_link = await client.get(f"/v1/tracks/{tid}/stream-link", headers=headers)
        assert r_link.status_code == 200
        body = r_link.json()
        assert auth.verify_media_signature(body["path"], body["exp"], body["sig"])
