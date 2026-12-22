"""Unit tests for candidate discovery fallbacks (no network)."""

from __future__ import annotations

import pytest

from app.services.replacement import providers


def _slsk_item(query: str, fname: str = "Art - Song.flac", size: int = 28_000_000) -> dict:
    """Return value shape of providers._search_soulseek (already adapted to candidate dict)."""
    return {
        "source": "soulseek",
        "external_ref": f"peerA::music/{fname}",
        "title": "",
        "artists": [],
        "duration_sec": 0.0,
        "bitrate_kbps": None,
        "ext": "flac",
        "quality_tier": 85,
        "origin": {
            "username": "peerA",
            "filename": f"music/{fname}",
            "size": size,
            "length_sec": None,
            "bitrate_kbps": None,
            "ext": "flac",
            "query": query,
            "queue_length": 0,
            "has_free_upload_slot": True,
            "upload_speed": 5000,
        },
    }


def test_build_fallback_queries() -> None:
    track = {"title": "ту лу ла (speed up)", "artists": ["Артист"]}
    q = providers.build_fallback_queries(track, "censored")
    assert q[0] == "Артист ту лу ла"
    assert "ту лу ла" in q[1]


@pytest.mark.asyncio
async def test_collect_candidates_fallback_finds_unsized_soulseek(monkeypatch) -> None:
    calls: list[tuple[str, str]] = []

    async def fake_slsk(client, query, *, kind, limit=500):
        calls.append(("slsk", query))
        if query == "Song":
            return [_slsk_item(query)]
        return []

    async def fake_conn(name, query, *, limit=15):
        calls.append((name, query))
        return []

    monkeypatch.setattr(providers, "_search_soulseek", fake_slsk)
    monkeypatch.setattr(providers, "_search_connector", fake_conn)

    track = {"title": "Song", "artists": ["Art"], "duration_sec": 180.0}
    pool = await providers.collect_candidates(track, "censored", object())

    assert len(pool) == 1
    assert pool[0]["source"] == "soulseek"
    assert pool[0]["duration_unknown"] is True


@pytest.mark.asyncio
async def test_collect_candidates_enriches_streaming_only_pool_with_soulseek(monkeypatch) -> None:
    slsk_queries: list[str] = []

    async def fake_slsk(client, query, *, kind, limit=500):
        slsk_queries.append(query)
        # Only simplified query finds Soulseek FLAC
        if query in ("Art Song Clean", "Song Clean"):
            return [_slsk_item(query, fname="Song Clean.flac")]
        return []

    async def fake_conn(name, query, *, limit=15):
        if name != "vk":
            return []
        return [
            {
                "source": "vk",
                "external_ref": "vk123",
                "title": "Song Clean",
                "artists": ["Art"],
                "duration_sec": 180.0,
                "bitrate_kbps": None,
                "ext": "mp3",
                "quality_tier": 65,
                "origin": {
                    "connector": "vk",
                    "external_id": "vk123",
                    "query": query,
                    "connector_title": "Song Clean",
                    "isrc": None,
                    "album": None,
                },
            }
        ]

    monkeypatch.setattr(providers, "_search_soulseek", fake_slsk)
    monkeypatch.setattr(providers, "_search_connector", fake_conn)

    track = {"title": "Song (Live) Clean", "artists": ["Art"], "duration_sec": 180.0}
    pool = await providers.collect_candidates(track, "censored", object())
    sources = {c["source"] for c in pool}
    assert "vk" in sources
    assert "soulseek" in sources, "Pool that initially only had streaming hits must gain Soulseek FLAC"
    assert slsk_queries[0] == "Art Song Clean"
    assert "Song Clean" in slsk_queries


@pytest.mark.asyncio
async def test_streaming_connectors_queried_with_both_base_variants(monkeypatch) -> None:
    conn_queries: list[tuple[str, str]] = []
    slsk_queries: list[str] = []

    async def fake_slsk(client, query, *, kind, limit=500):
        slsk_queries.append(query)
        return []

    async def fake_conn(name, query, *, limit=15):
        conn_queries.append((name, query))
        return []

    monkeypatch.setattr(providers, "_search_soulseek", fake_slsk)
    monkeypatch.setattr(providers, "_search_connector", fake_conn)

    track = {"title": "Безумие (feat. ЛСП)", "artists": ["Breezey Montana"], "duration_sec": 137.0}
    await providers.collect_candidates(track, "censored", object())

    vk_qs = [q for name, q in conn_queries if name == "vk"]
    assert "Безумие" in vk_qs, "VK must receive the clean title variant as in spec-test"
    assert slsk_queries[0] == "Breezey Montana Безумие"
