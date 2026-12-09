"""Pure-Python unit tests for Step 6 fixes (no live Postgres required)."""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from app import auth, db, repair
from app.connectors.base import AlbumMeta
from app.services import dto, search_service, stream_service
from app.services.normalize import (
    artist_name_quality_rank,
    safe_translit_artist_keys,
    should_prefer_artist_name,
)
from app.services.rec import tagger


def test_safe_translit_artist_keys_and_display_name_protection():
    k_ru = safe_translit_artist_keys("Валентин Стрыкало")
    k_lat = safe_translit_artist_keys("Valentin Strykalo")
    assert k_ru and k_lat and (k_ru & k_lat)

    # Short homonyms must not fold globally
    assert safe_translit_artist_keys("Мия") == set()
    assert safe_translit_artist_keys("Mia") == set()

    # Case & script protection: never overwrite "Мэйби Бэйби" -> "МЭЙБИ БЭЙБИ"
    assert not should_prefer_artist_name("Мэйби Бэйби", "МЭЙБИ БЭЙБИ")
    assert should_prefer_artist_name("МЭЙБИ БЭЙБИ", "Мэйби Бэйби")
    assert not should_prefer_artist_name("Валентин Стрыкало", "Valentin Strykalo")
    assert should_prefer_artist_name("Valentin Strykalo", "Валентин Стрыкало")
    assert artist_name_quality_rank("Валентин Стрыкало") > artist_name_quality_rank("Valentin Strykalo")


@pytest.mark.asyncio
async def test_cold_build_track_dtos_uses_batch_sql_without_full_table_scan(monkeypatch):
    dto._idx_cache.clear()
    queries: list[str] = []

    async def fake_fetch_all(sql, params=None):
        queries.append(" ".join(sql.split()))
        if "FROM tracks WHERE id IN" in sql:
            return [
                {
                    "id": 10,
                    "title": "Test",
                    "artists": ["Валентин Стрыкало"],
                    "album": "Развлечение",
                    "duration_sec": 180,
                    "year": 2013,
                    "track_number": 1,
                    "track_total": 8,
                    "disc_number": 1,
                    "disc_total": 1,
                    "explicit": False,
                    "has_lyrics": False,
                    "genre": "Rock",
                    "isrc": None,
                    "cover_url": None,
                }
            ]
        if "FROM track_sources" in sql:
            return [{"track_id": 10, "connector": "yandex", "quality_tier": 85}]
        if "FROM track_artists" in sql:
            return [{"id": 2274, "name": "Валентин Стрыкало"}]
        if "FROM artists" in sql:
            return [{"id": 2274, "name": "Валентин Стрыкало"}]
        if "FROM albums" in sql:
            return [{"id": 1848, "title": "Развлечение", "artist_name": "Валентин Стрыкало"}]
        return []

    monkeypatch.setattr(db, "fetch_all", fake_fetch_all)
    dtos = await dto.build_track_dtos([10], None)

    assert len(dtos) == 1
    assert dtos[0]["artist_ids"] == [2274]
    assert dtos[0]["album_id"] == 1848
    assert not any("LIMIT 100000" in q for q in queries)


@pytest.mark.asyncio
async def test_fast_wave_does_not_block_on_slow_connectors_or_cache_errors(monkeypatch):
    search_service._RESULT_CACHE.clear()

    class FastConn:
        async def is_available(self):
            return True

        async def search(self, q, limit):
            return []

        async def search_albums(self, q, limit):
            raise TimeoutError("slow album endpoint")

        async def search_artists(self, q, limit):
            return []

    class SlowThreadConn:
        async def is_available(self):
            return True

        async def search(self, q, limit):
            # Simulate an un-cancellable / slow call (> fast_wave_sec)
            await asyncio.sleep(3.0)
            return []

        async def search_albums(self, q, limit):
            return []

        async def search_artists(self, q, limit):
            return []

    async def fake_active():
        return {"fast": FastConn(), "ytmusic": SlowThreadConn(), "slow": SlowThreadConn()}

    async def fake_cache_get(key):
        return None

    async def fake_cache_put(*args, **kwargs):
        return None

    async def fake_persist(*args, **kwargs):
        return {
            "query": args[0],
            "tracks": {"items": [], "errors": []},
            "albums": {"items": [], "errors": []},
            "artists": {"items": [], "errors": []},
            "errors": kwargs.get("errors", []),
            "partial": kwargs.get("partial", False),
        }

    monkeypatch.setattr(search_service, "_active_connectors", fake_active)
    monkeypatch.setattr(search_service, "_cache_get", fake_cache_get)
    monkeypatch.setattr(search_service, "cache_put", fake_cache_put)
    monkeypatch.setattr(search_service, "_persist_and_format", fake_persist)

    t0 = time.monotonic()
    res = await search_service.search(
        "babycore",
        10,
        wait_all=False,
        with_dtos=False,
        sections=("tracks",),
        fast_wave_sec=0.15,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.8
    assert res["partial"] is True

    # Failed album section must mark partial=True and not poison _RESULT_CACHE
    res2 = await search_service.search(
        "babycore",
        10,
        wait_all=True,
        with_dtos=False,
        sections=("albums",),
    )
    assert res2["partial"] is True
    assert search_service._RESULT_CACHE == {}


def test_parse_llm_json_extracts_embedded_object_and_rejects_empty():
    raw = 'Reasoning:\nHere is the JSON result:\n{"tracks": [{"id": 1, "moods": ["energetic"]}]}\nDone.'
    parsed = tagger.parse_llm_json(raw)
    assert parsed["tracks"][0]["id"] == 1

    with pytest.raises(ValueError):
        tagger.parse_llm_json("   ")


@pytest.mark.asyncio
async def test_tag_batch_retries_split_halves_on_json_error(monkeypatch):
    calls: list[int] = []

    class FakeResp:
        def __init__(self, content: str):
            self._content = content

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": self._content}}]}

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

        async def post(self, url, headers=None, json=None):
            batch = json["messages"][1]["content"]
            import json as _json

            n = len(_json.loads(batch)["tracks"])
            calls.append(n)
            if n > 1:
                return FakeResp("not-json-at-all")
            tid = _json.loads(batch)["tracks"][0]["id"]
            return FakeResp(_json.dumps({"tracks": [{"id": tid, "subgenres": ["hyperpop"]}]}))

    monkeypatch.setattr(tagger.httpx, "AsyncClient", FakeClient)
    rows = [
        {"track_id": 1, "title": "A", "artists": ["X"], "genre": "pop"},
        {"track_id": 2, "title": "B", "artists": ["Y"], "genre": "pop"},
    ]
    out = await tagger.tag_batch(rows, api_key="sk-test", endpoint="https://api.example/v1")
    assert calls == [2, 1, 1]
    assert out[1]["subgenres"] == ["hyperpop"]
    assert out[2]["subgenres"] == ["hyperpop"]


@pytest.mark.asyncio
async def test_stream_resolve_timeout_and_cooldown_ordering(monkeypatch):
    stream_service._resolve_cache.clear()
    stream_service._connector_failures.clear()
    stream_service._connector_cooldown_until.clear()
    monkeypatch.setattr(stream_service, "RESOLVE_STREAM_TIMEOUT_SEC", 0.05)

    class HangConn:
        async def resolve_stream(self, external_id):
            await asyncio.sleep(1.0)
            return None

    with pytest.raises(asyncio.TimeoutError):
        await stream_service._resolve_cached("icm", HangConn(), "123")

    # 3 consecutive failures move icm to cooldown behind yandex
    for _ in range(stream_service._CONNECTOR_COOLDOWN_STREAK):
        stream_service._note_connector_failure("icm")
    assert stream_service._is_connector_degraded("icm")

    async def fake_fetch_all(sql, params=None):
        return [
            {"id": 1, "connector": "icm", "external_id": "a", "quality_tier": 65, "file_path": None, "mime": None, "available": True, "quality_error": None},
            {"id": 2, "connector": "yandex", "external_id": "b", "quality_tier": 85, "file_path": None, "mime": None, "available": True, "quality_error": None},
        ]

    async def fake_fetch_one(sql, params=None):
        return {"id": 99, "title": "Track", "artists": ["Artist"]}

    async def fake_order():
        return ["icm", "yandex"]

    monkeypatch.setattr(db, "fetch_one", fake_fetch_one)
    monkeypatch.setattr(db, "fetch_all", fake_fetch_all)
    monkeypatch.setattr("app.v1.priority.metadata_order", fake_order)

    _, ordered = await stream_service._load_track(99)
    assert [s["connector"] for s in ordered] == ["yandex", "icm"]

    stream_service._note_connector_ok("icm")
    assert not stream_service._is_connector_degraded("icm")


def test_signed_stream_link_roundtrip():
    path = "/v1/tracks/50685/stream"
    exp, sig = auth.sign_media_path(path, ttl_sec=600)
    assert auth.verify_media_signature(path, exp, sig)
    assert not auth.verify_media_signature("/v1/tracks/999/stream", exp, sig)
    assert not auth.verify_media_signature(path, int(time.time()) - 5, sig)
    # Smoke AlbumMeta unused check / import verification
    assert AlbumMeta(connector="icm", external_id="1", title="T", artist_name="A").title == "T"
    assert hasattr(repair, "clean_synthetic_artist_sources")
    assert callable(json.loads)


@pytest.mark.asyncio
async def test_vk_extension_zip_download():
    import io
    import zipfile

    from app.v1 import admin_router

    resp = await admin_router.download_vk_extension(admin={"sub": "1", "role": "admin"})
    assert resp.media_type == "application/zip"
    zf = zipfile.ZipFile(io.BytesIO(resp.body))
    names = set(zf.namelist())
    assert "kwhale-vk-sync/manifest.json" in names
    assert "kwhale-vk-sync/popup.js" in names
    assert "kwhale-vk-sync/popup.html" in names
    manifest = json.loads(zf.read("kwhale-vk-sync/manifest.json").decode("utf-8"))
    assert manifest["manifest_version"] == 3
    assert {"cookies", "storage", "scripting"} <= set(manifest["permissions"])
    assert "https://*.vk.ru/*" in manifest["host_permissions"]
    assert "https://test.dueattendant149.org/*" in manifest["host_permissions"]
    assert "https://music.dueattendant149.org/*" in manifest["host_permissions"]
    gecko = manifest["browser_specific_settings"]["gecko"]
    assert gecko["strict_min_version"] == "128.0"
    assert gecko["data_collection_permissions"] == {"required": ["none"]}


@pytest.mark.asyncio
async def test_ext_connect_route_registered_and_requires_admin():
    from app.main import app
    from app.v1 import admin_router

    paths = app.openapi()["paths"]
    assert "/ext/sources/{name}/connect" in paths
    assert "post" in paths["/ext/sources/{name}/connect"]
    ext_routes = [r for r in admin_router.ext_router.routes if getattr(r, "path", "") == "/ext/sources/{name}/connect"]
    assert ext_routes
    assert "POST" in ext_routes[0].methods
    assert any("require_admin" in repr(d.call) for d in ext_routes[0].dependant.dependencies)


@pytest.mark.asyncio
async def test_vk_extension_xpi_download():
    import io
    import zipfile

    from app.v1 import admin_router

    resp = await admin_router.download_vk_extension_xpi(admin={"sub": "1", "role": "admin"})
    assert resp.media_type == "application/x-xpinstall"
    assert 'filename="kwhale-vk-sync-firefox.xpi"' in resp.headers.get("content-disposition", "")
    zf = zipfile.ZipFile(io.BytesIO(resp.body))
    names = set(zf.namelist())
    assert {"manifest.json", "popup.js", "popup.html", "icon48.png", "icon128.png"} <= names
    assert not any(n.startswith("kwhale-vk-sync/") for n in names)
    popup_js = zf.read("popup.js").decode("utf-8")
    assert "hasBrowserApi" in popup_js
    assert "requestOriginPermissionNow" in popup_js
    assert "inPageGetWebToken" in popup_js
    assert 'world: "MAIN"' in popup_js


@pytest.mark.asyncio
async def test_stream_compat_cache_isolation_and_fmp4_flac_detection(tmp_path):
    from app.connectors.base import StreamInfo

    stream_service._resolve_cache.clear()
    seen: list[bool] = []

    class FakeYandex:
        async def resolve_stream(self, external_id: str, *, compat: bool = False):
            seen.append(compat)
            return StreamInfo(
                url=f"https://strm.example/{'mp3' if compat else 'flac-mp4'}",
                mime="audio/mpeg" if compat else "audio/mp4",
            )

    conn = FakeYandex()
    r1 = await stream_service._resolve_cached("yandex", conn, "1", compat=False)
    r2 = await stream_service._resolve_cached("yandex", conn, "1", compat=True)
    assert r1.mime == "audio/mp4" and r2.mime == "audio/mpeg"
    assert seen == [False, True]

    fmp4 = tmp_path / "yandex_flac.m4a"
    fmp4.write_bytes(b"\x00\x00\x00\x18ftypiso5...moov...trak...fLaC")
    assert stream_service._is_flac_in_mp4(fmp4) is True
    aac = tmp_path / "aac.m4a"
    aac.write_bytes(b"\x00\x00\x00\x18ftypM4A ...mp4a")
    assert stream_service._is_flac_in_mp4(aac) is False


@pytest.mark.asyncio
async def test_soundcloud_drm_filter_and_catalog_search_excludes_dead_tracks(monkeypatch):
    from app.connectors.base import TrackMeta

    drm_only = TrackMeta(
        connector="soundcloud",
        external_id="1133941132",
        title="Я банан!",
        artists=["PERFAM"],
        raw={
            "media": {
                "transcodings": [
                    {"format": {"protocol": "cbc-encrypted-hls"}, "url": "https://api-v2/1"},
                    {"format": {"protocol": "ctr-encrypted-hls"}, "url": "https://api-v2/2"},
                ]
            }
        },
    )
    playable = TrackMeta(
        connector="soundcloud",
        external_id="529934253",
        title="Я Банан",
        artists=["DJ Zina"],
        raw={
            "media": {
                "transcodings": [
                    {"format": {"protocol": "cbc-encrypted-hls"}, "url": "https://api-v2/1"},
                    {"format": {"protocol": "hls"}, "url": "https://api-v2/2"},
                ]
            }
        },
    )
    assert search_service._is_playable_search_hit(drm_only) is False
    assert search_service._is_playable_search_hit(playable) is True

    seen_sql: list[str] = []

    async def fake_fetch_all(sql, params=None):
        seen_sql.append(" ".join(sql.split()))
        return []

    monkeypatch.setattr(db, "fetch_all", fake_fetch_all)
    await search_service.search_catalog_track_ids("я банан", limit=10)
    assert any("EXISTS ( SELECT 1 FROM track_sources s WHERE s.track_id = t.id AND s.available )" in s for s in seen_sql)


@pytest.mark.asyncio
async def test_cover_sanitization_and_image_502_not_masked_as_200(monkeypatch):
    import io

    from PIL import Image

    from app.errors import ProblemError
    from app.v1 import images

    nested = (
        "https://cdns-images.dzcdn.net/images/cover/"
        "https://cdns-images.dzcdn.net/images/cover/"
        "b49dd5313b6ecf57b31ecfbdc4b77c9e/500x500-000000-80-0-0.jpg"
        "/1000x1000-000000-80-0-0.jpg"
    )
    cleaned = "https://cdns-images.dzcdn.net/images/cover/b49dd5313b6ecf57b31ecfbdc4b77c9e/500x500-000000-80-0-0.jpg"
    assert images.sanitize_cover_url(nested) == cleaned
    assert images.image_id_for_url(nested) == images.image_id_for_url(cleaned)
    assert images.sanitize_cover_url("https://cdns-images.dzcdn.net/images/cover/None/1000x1000-000000-80-0-0.jpg") is None

    # /v1/images/placeholder serves a crisp scaled vector emblem (not 6px bitmap text)
    ph = await images.get_image("placeholder", size="md")
    assert ph.status_code == 200
    assert ph.media_type == "image/png"
    with Image.open(io.BytesIO(ph.body)) as im:
        assert im.size == (600, 600)
        bright_blue = sum(1 for r, g, b in im.getdata() if b > 180 and r >= 100)
        assert bright_blue > 3000

    # Real broken upstream cover must propagate 502 instead of masking as 200 grey square
    async def fail_load(_image_id: str):
        raise ProblemError(502, "upstream_error", "image fetch failed: 404")

    monkeypatch.setattr(images, "_load", fail_load)
    with pytest.raises(ProblemError) as exc_info:
        await images.get_image("dead_hash_not_placeholder", size="md")
    assert exc_info.value.status == 502


@pytest.mark.asyncio
async def test_cross_script_strykalo_localization_and_local_first_album_collapse(monkeypatch):
    from app.connectors.base import ArtistMeta, TrackMeta
    from app.services import albums, entity_upsert, merge
    from app.services.identity import identity_hash
    from app.services.normalize import strict_artist_keys

    # 1. Cross-script identity_hash and merge._key match Latin <-> Cyrillic safely
    assert identity_hash("Ускользает", ["Валентин Стрыкало"]) == identity_hash(
        "Ускользает", ["Valentin Strykalo"]
    )
    assert merge._key("Ускользает", ["Валентин Стрыкало"]) == merge._key(
        "Ускользает", ["Valentin Strykalo"]
    )
    assert not (set(strict_artist_keys("Infinity")) & set(strict_artist_keys("Инфинити")))

    # 2. _canonical_meta / _canonical_album_meta upgrade top-priority Latin to sibling Cyrillic
    async def fake_order():
        return ["icm", "deezer", "yandex"]

    monkeypatch.setattr("app.v1.priority.metadata_order", fake_order)
    icm_t = TrackMeta(
        connector="icm",
        external_id="1",
        title="Ускользает",
        artists=["Valentin Strykalo"],
        album="Razvlechenie",
        duration_sec=210,
        cover_url="https://cdns-images.dzcdn.net/images/cover/None/1000x1000-000000-80-0-0.jpg",
    )
    dz_t = TrackMeta(
        connector="deezer",
        external_id="2",
        title="Ускользает",
        artists=["Валентин Стрыкало"],
        album="Развлечение",
        duration_sec=210,
        cover_url="https://cdns-images.dzcdn.net/images/cover/https://cdns-images.dzcdn.net/images/cover/abc/500x500-000000-80-0-0.jpg/1000x1000-000000-80-0-0.jpg",
    )
    canon = await search_service._canonical_meta([icm_t, dz_t])
    assert canon is not None
    assert canon.artists == ["Валентин Стрыкало"]
    assert canon.album == "Развлечение"
    assert canon.cover_url == "https://cdns-images.dzcdn.net/images/cover/abc/500x500-000000-80-0-0.jpg"

    alb_canon = search_service._canonical_album_meta(
        AlbumMeta(connector="icm", external_id="a1", title="Razvlechenie", artist_name="Valentin Strykalo"),
        [
            AlbumMeta(connector="icm", external_id="a1", title="Razvlechenie", artist_name="Valentin Strykalo"),
            AlbumMeta(connector="yandex", external_id="a2", title="Развлечение", artist_name="Валентин Стрыкало", cover_url="https://avatars.yandex.net/ok/1000x1000"),
        ],
    )
    assert alb_canon.title == "Развлечение"
    assert alb_canon.artist_name == "Валентин Стрыкало"
    assert alb_canon.cover_url == "https://avatars.yandex.net/ok/1000x1000"

    art_canon = search_service._canonical_artist_meta(
        ArtistMeta(connector="icm", external_id="ar1", name="Valentin Strykalo"),
        [
            ArtistMeta(connector="icm", external_id="ar1", name="Valentin Strykalo"),
            ArtistMeta(connector="yandex", external_id="ar2", name="Валентин Стрыкало"),
        ],
    )
    assert art_canon.name == "Валентин Стрыкало"

    # 3. canonicalize_artist_names rewrites "Valentin Strykalo" -> DB "Валентин Стрыкало", leaves "Infinity" alone
    dto._idx_cache.clear()
    dto._idx_cache["artists"] = (
        time.monotonic(),
        dto._build_artist_index(
            [
                {"id": 2274, "name": "Валентин Стрыкало"},
                {"id": 9001, "name": "Инфинити"},
            ]
        ),
    )

    async def fake_fetch_all_artists(sql, params=None):
        if "FROM artists" in sql:
            return [
                {"id": 2274, "name": "Валентин Стрыкало"},
                {"id": 9001, "name": "Инфинити"},
            ]
        return []

    monkeypatch.setattr(db, "fetch_all", fake_fetch_all_artists)
    assert await entity_upsert.canonicalize_artist_names(["Valentin Strykalo", "Infinity"]) == [
        "Валентин Стрыкало",
        "Infinity",
    ]
    dto._idx_cache.clear()

    # 4. Album track collapse picks local Cyrillic track over online Latin duplicate while sorting by track_number
    async def fake_local_ids(_title, _artist):
        return [101, 102]

    async def fake_tracks_for_album(sql, params=None):
        return [
            {"id": 201, "title": "Ускользает", "artists": ["Valentin Strykalo"], "track_number": 1, "duration_sec": 210, "local": False, "fav": False},
            {"id": 202, "title": "Отель «Космос»", "artists": ["Valentin Strykalo"], "track_number": 2, "duration_sec": 195, "local": False, "fav": False},
            {"id": 102, "title": "Отель «Космос»", "artists": ["Валентин Стрыкало"], "track_number": 2, "duration_sec": 195, "local": True, "fav": True},
            {"id": 101, "title": "Ускользает", "artists": ["Валентин Стрыкало"], "track_number": 1, "duration_sec": 210, "local": True, "fav": True},
        ]

    async def fake_exec(*_args, **_kwargs):
        return None

    monkeypatch.setattr(albums, "_local_track_ids", fake_local_ids)
    monkeypatch.setattr(db, "fetch_all", fake_tracks_for_album)
    monkeypatch.setattr(db, "execute", fake_exec)
    merged_ids = await albums._merge_local_and_online_ids(
        1848, "Развлечение", "Валентин Стрыкало", [201, 202], expected_track_count=2
    )
    assert merged_ids == [101, 102]
