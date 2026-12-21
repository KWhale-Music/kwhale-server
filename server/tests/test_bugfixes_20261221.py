"""Regression tests for the 2026-12-21 server bugfixes and Share resolver."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from app import db
from app.connectors.base import AlbumMeta, ArtistMeta, TrackMeta
from app.services import entity_upsert, search_service, share_service
from app.services.rec import scoring, stats


@pytest.fixture(autouse=True)
async def _schema():
    await db.apply_schema()
    search_service._RESULT_CACHE.clear()
    search_service._CB_STATE.clear()
    search_service._INFLIGHT_CONNECTOR_TASKS.clear()
    yield
    for task in list(search_service._INFLIGHT_CONNECTOR_TASKS.values()):
        task.cancel()
    search_service._INFLIGHT_CONNECTOR_TASKS.clear()
    search_service._CB_STATE.clear()
    search_service._RESULT_CACHE.clear()
    await db.close_engine()


def test_vk_handles_ugc_string_type_without_crashing():
    pytest.importorskip("app.connectors_local.vk")
    from app.connectors_local.vk import VkConnector

    assert VkConnector._is_official_album({"type": "ugc"}) is False
    assert VkConnector._is_official_album({"type": "1"}) is True
    assert VkConnector._is_official_album({"type": 1}) is True

    conn = VkConnector()
    meta = conn._album_meta(
        {
            "owner_id": "-123",
            "id": 456,
            "title": "Playlist UGC",
            "type": "ugc",
            "year": "n/a",
            "count": "many",
        }
    )
    assert meta.year is None
    assert meta.track_count is None
    assert meta.external_id == "-123_456"


@pytest.mark.asyncio
async def test_cover_pinning_for_artist_and_album():
    a_id = await entity_upsert.upsert_artist(
        ArtistMeta(
            connector="yandex",
            external_id="pin_a1",
            name="PinTest Artist",
            cover_url="https://avatars.yandex.net/get-music/first/orig",
        )
    )
    await entity_upsert.upsert_artist(
        ArtistMeta(
            connector="icm",
            external_id="pin_a2",
            name="PinTest Artist",
            cover_url="https://is1-ssl.mzstatic.com/image/second.jpg",
        )
    )
    row = await db.fetch_one("SELECT cover_url FROM artists WHERE id = :i", {"i": a_id})
    assert row["cover_url"] == "https://avatars.yandex.net/get-music/first/orig"

    await entity_upsert.upsert_artist(
        ArtistMeta(
            connector="icm",
            external_id="pin_a2",
            name="PinTest Artist",
            cover_url="https://is1-ssl.mzstatic.com/image/forced.jpg",
        ),
        force_cover=True,
    )
    row_forced = await db.fetch_one("SELECT cover_url FROM artists WHERE id = :i", {"i": a_id})
    assert row_forced["cover_url"] == "https://is1-ssl.mzstatic.com/image/forced.jpg"

    al_id = await entity_upsert.upsert_album(
        AlbumMeta(
            connector="deezer",
            external_id="pin_al1",
            title="First Light Pin",
            artist_name="PinTest Artist",
            cover_url="https://cdn-images.dzcdn.net/images/cover/stable.jpg",
        ),
        artist_id=a_id,
    )
    await entity_upsert.upsert_album(
        AlbumMeta(
            connector="icm",
            external_id="pin_al2",
            title="First Light Pin",
            artist_name="PinTest Artist",
            cover_url="https://is1-ssl.mzstatic.com/image/other.jpg",
        ),
        artist_id=a_id,
    )
    al_row = await db.fetch_one("SELECT cover_url FROM albums WHERE id = :i", {"i": al_id})
    assert al_row["cover_url"] == "https://cdn-images.dzcdn.net/images/cover/stable.jpg"


@pytest.mark.asyncio
async def test_track_upsert_pins_cover_and_backfills_isrc_with_collision_guard():
    t1 = TrackMeta(
        connector="yandex",
        external_id="cov1",
        title="Pin Track",
        artists=["Pin Singer"],
        duration_sec=180,
        cover_url="https://avatars.yandex.net/keep.jpg",
    )
    id1 = await search_service._upsert_track(t1, [t1])
    t2 = TrackMeta(
        connector="deezer",
        external_id="cov2",
        title="Pin Track",
        artists=["Pin Singer"],
        duration_sec=180,
        isrc="RUAAA2500001",
        cover_url="https://cdn-images.dzcdn.net/override.jpg",
    )
    id2 = await search_service._upsert_track(t2, [t2])
    assert id2 == id1
    row = await db.fetch_one("SELECT cover_url, isrc FROM tracks WHERE id = :i", {"i": id1})
    assert row["cover_url"] == "https://avatars.yandex.net/keep.jpg"
    assert row["isrc"] == "RUAAA2500001"

    # Local track should still receive a missing ISRC from source metadata without changing cover.
    loc_rows = await db.execute_returning(
        """
        INSERT INTO tracks (title, artists, duration_sec, cover_url, identity_hash)
        VALUES ('Local No ISRC', ARRAY['Local Artist'], 150, 'local://cover.jpg', 'ih_local_isrc_1')
        RETURNING id
        """
    )
    loc_id = loc_rows[0]["id"]
    await db.execute(
        "INSERT INTO track_sources (track_id, connector, external_id, available) VALUES (:t, 'local', 'local::x1', TRUE)",
        {"t": loc_id},
    )
    dz_src = TrackMeta(
        connector="deezer",
        external_id="dz_loc_1",
        title="Local No ISRC",
        artists=["Local Artist"],
        duration_sec=150,
        isrc="RUAAA2500002",
        cover_url="https://cdn-images.dzcdn.net/ignored.jpg",
    )
    await search_service._upsert_track(dz_src, [dz_src])
    loc_row = await db.fetch_one("SELECT cover_url, isrc FROM tracks WHERE id = :i", {"i": loc_id})
    assert loc_row["cover_url"] == "local://cover.jpg"
    assert loc_row["isrc"] == "RUAAA2500002"


@pytest.mark.asyncio
async def test_search_singleflight_does_not_cancel_pending_and_cb_opens(monkeypatch):
    calls = 0
    finished = asyncio.Event()

    async def one_conn():
        return {"slow": SimpleNamespace(search_albums=None, search_artists=None)}

    async def slow_tracks(name, conn, query, limit):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.25)
        finished.set()
        return [
            TrackMeta(
                connector="slow",
                external_id="sf1",
                title="Singleflight Hit",
                artists=["SF Artist"],
                duration_sec=120,
            )
        ]

    monkeypatch.setattr(search_service, "_active_connectors", one_conn)
    monkeypatch.setattr(search_service, "_connector_search", slow_tracks)

    res_fast = await search_service.search(
        "sf test", 5, wait_all=False, with_dtos=False, sections=("tracks",), fast_wave_sec=0.05
    )
    assert res_fast["partial"] is True
    # Follow-up wait=true must reuse the already-running singleflight task instead of starting a 2nd one.
    res_full = await search_service.search(
        "sf test", 5, wait_all=True, with_dtos=False, sections=("tracks",)
    )
    assert res_full["partial"] is False
    assert calls == 1
    assert finished.is_set()
    assert len(res_full["tracks"]["items"]) == 1

    # Circuit breaker opens after 3 consecutive failures.
    search_service._cb_record_failure("flaky")
    search_service._cb_record_failure("flaky")
    assert search_service._cb_is_open("flaky") is False
    search_service._cb_record_failure("flaky")
    assert search_service._cb_is_open("flaky") is True
    search_service._cb_record_success("flaky")
    assert search_service._cb_is_open("flaky") is False


@pytest.mark.asyncio
async def test_continuous_skip_weight_in_stats_scoring_and_mv():
    assert stats._event_skip_weight("skip", 0, 200_000) == pytest.approx(1.0)
    assert stats._event_skip_weight("skip", 100_000, 200_000) == pytest.approx(0.5**1.5)
    assert stats._event_skip_weight("skip", 170_000, 200_000) == 0.0
    assert stats._event_skip_weight("skip", 10_000, None) == pytest.approx(0.6)

    # Late skips (skip_weight=0.1) must not trigger the harsh skipped penalty at count=2.
    late_cand = scoring.Candidate(
        track_id=10,
        plays=2,
        completes=0,
        skips=2,
        skip_weight=0.1,
        genre_affinity=0.8,
        artist_affinity=0.8,
    )
    early_cand = scoring.Candidate(
        track_id=11,
        plays=2,
        completes=0,
        skips=2,
        skip_weight=1.9,
        genre_affinity=0.8,
        artist_affinity=0.8,
    )
    late_s, early_s = scoring.score_candidates(
        [late_cand, early_cand], scoring.DEFAULT_PROFILE, {"local_hour": 12}
    )
    by_id = {item.candidate.track_id: item for item in (late_s, early_s)}
    assert by_id[11].reason_code == "skipped"
    assert by_id[10].reason_code != "skipped"
    assert by_id[10].score > by_id[11].score

    mv_cols = {
        r["attname"]
        for r in await db.fetch_all(
            "SELECT attname FROM pg_attribute "
            "WHERE attrelid = 'mv_user_track_stats'::regclass AND attnum > 0"
        )
    }
    assert "skip_weight" in mv_cols


def test_share_matcher_youtube_parser_and_musicapi_parser():
    assert "spotify" in share_service.PLATFORM_ORDER
    assert "youtube" in share_service.PLATFORM_ORDER
    assert share_service.is_safe_redirect_url("spotify", "https://open.spotify.com/track/4iRg9tHDgmRPvv56IC46Pl")
    assert share_service.is_safe_redirect_url("youtube", "https://www.youtube.com/watch?v=xtxjm7ciwmc")

    assert (
        share_service._match_track_candidate(
            "Группа крови", "Кино", 285, "Группа крови", "Кино", 286, dur_tol=4
        )
        > 0.8
    )
    assert (
        share_service._match_track_candidate(
            "Группа крови", "Кино", 285, "Группа крови (slowed + reverb)", "Кино", 285, dur_tol=4
        )
        == 0.0
    )
    assert (
        share_service._match_track_candidate(
            "Группа крови", "Кино", 285, "Группа крови", "Кино", 220, dur_tol=4
        )
        == 0.0
    )

    fake_yt = (
        '<script>var ytInitialData = '
        + json.dumps(
            {
                "contents": [
                    {
                        "videoRenderer": {
                            "videoId": "xtxjm7ciwmc",
                            "title": {"runs": [{"text": "Кино — Группа крови"}]},
                            "ownerText": {"runs": [{"text": "КИНО"}]},
                            "lengthText": {"simpleText": "4:45"},
                        }
                    }
                ]
            }
        )
        + ";</script>"
    )
    vrs = share_service._extract_yt_video_renderers(fake_yt)
    assert len(vrs) == 1 and vrs[0]["videoId"] == "xtxjm7ciwmc"
    assert share_service._parse_mmss("4:45") == 285

    parsed = share_service._parse_musicapi_isrc_response(
        {
            "results": {
                "spotify": {
                    "status": "found",
                    "track": {
                        "isrc": "RUA1B2500001",
                        "url": "https://open.spotify.com/track/4iRg9tHDgmRPvv56IC46Pl",
                    },
                },
                "appleMusic": {
                    "status": "found",
                    "track": {
                        "isrc": "OTHER9999999",
                        "url": "https://music.apple.com/song/999999",
                    },
                },
            }
        },
        "RUA1B2500001",
    )
    assert parsed == {"spotify": "https://open.spotify.com/track/4iRg9tHDgmRPvv56IC46Pl"}


@pytest.mark.asyncio
async def test_share_soundcloud_uses_connector_registry(monkeypatch):
    class FakeSC:
        async def permalink_url(self, kind: str, external_id: str) -> str:
            return f"https://soundcloud.com/artist/track-{external_id}"

    monkeypatch.setattr("app.connectors.get_connector", lambda name: FakeSC() if name == "soundcloud" else None)
    url = await share_service._resolve_soundcloud_permalink("track", "99887766")
    assert url == "https://soundcloud.com/artist/track-99887766"
