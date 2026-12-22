"""Unit tests for async SoulseekClient (mocked httpx, no live slskd required)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from app.services.soulseek_client import SoulseekClient, SoulseekError, locate_local_file


def test_locate_local_file_handles_brackets_and_user_subdir(tmp_path: Path) -> None:
    user_dir = tmp_path / "peer_a" / "Album [2024]"
    user_dir.mkdir(parents=True)
    target = user_dir / "01 - Track [Explicit].flac"
    target.write_bytes(b"x" * 2048)

    other_dir = tmp_path / "peer_b"
    other_dir.mkdir()
    other = other_dir / "01 - Track [Explicit].flac"
    other.write_bytes(b"y" * 2048)

    found = locate_local_file("peer_a", r"music\Album [2024]\01 - Track [Explicit].flac", 2048, tmp_path)
    assert found == target


@pytest.mark.asyncio
async def test_search_cache_single_flight_and_429_backoff() -> None:
    calls: dict[str, int] = {"post": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/searches"):
            calls["post"] += 1
            if calls["post"] == 1:
                return httpx.Response(429, json={"error": "slow down"})
            return httpx.Response(200, json={"id": "s1"})
        if request.method == "GET" and request.url.path.endswith("/searches/s1"):
            return httpx.Response(200, json={"id": "s1", "isComplete": True})
        if request.method == "GET" and request.url.path.endswith("/searches/s1/responses"):
            return httpx.Response(
                200,
                json=[
                    {
                        "username": "alice",
                        "hasFreeUploadSlot": True,
                        "queueLength": 0,
                        "files": [
                            {"filename": "Artist\\Track.flac", "size": 1000, "length": 180, "bitRate": 900, "isLocked": False},
                            {"filename": "Artist\\cover.jpg", "size": 100, "isLocked": False},
                            {"filename": "Artist\\Locked.flac", "size": 1000, "isLocked": True},
                        ],
                    }
                ],
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http:
        client = SoulseekClient(
            "http://slskd:5030/api/v0",
            "k",
            min_search_interval_s=0.0,
            backoff_429_s=(0.01,),
            zero_retry_delay_s=0.0,
            http_client=http,
        )
        r1, r2 = await asyncio.gather(
            client.search("Artist Track", timeout_s=1.0, poll_s=0.01),
            client.search("artist  track!", timeout_s=1.0, poll_s=0.01),
        )
        assert len(r1) == 1 and r1[0]["username"] == "alice"
        assert r1 == r2
        # Single-flight + 429 retry => exactly 2 POST calls total
        assert calls["post"] == 2
        # Cached hit => no extra POST
        r3 = await client.search("Artist Track", timeout_s=1.0, poll_s=0.01)
        assert r3 == r1
        assert calls["post"] == 2


@pytest.mark.asyncio
async def test_circuit_breaker_and_watchdog(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/application"):
            return httpx.Response(200, json={"server": {"isLoggedIn": False}})
        return httpx.Response(500, json={"error": "boom"})

    transport = httpx.MockTransport(fail_handler)
    async with httpx.AsyncClient(transport=transport) as http:
        client = SoulseekClient(
            "http://slskd:5030/api/v0",
            "k",
            min_search_interval_s=0.0,
            circuit_fail_threshold=2,
            circuit_open_s=30.0,
            watchdog_grace_s=0.0,
            http_client=http,
        )
        # Daemon/search-level HTTP 5xx trips the shared circuit breaker
        with pytest.raises(SoulseekError):
            await client._request("POST", "/searches", json_body={"searchText": "x"})
        with pytest.raises(SoulseekError):
            await client._request("POST", "/searches", json_body={"searchText": "x"})
        # Once circuit is open, both search and download enqueue respect it
        with pytest.raises(SoulseekError, match="circuit breaker open"):
            await client.search("x", timeout_s=0.1, poll_s=0.01, use_cache=False)
        with pytest.raises(SoulseekError, match="circuit breaker open"):
            await client.enqueue_download("u", "f.flac", 10)

        wd = await client.watchdog_tick(write_status=False)
        assert wd["status"] == "error"


@pytest.mark.asyncio
async def test_peer_enqueue_500_does_not_block_soulseek_search() -> None:
    """Live prod lesson: 5 peer P2P connect timeouts (slskd HTTP 500 on enqueue) opened
    the shared circuit breaker and blocked Soulseek searches for subsequent jobs."""

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and "/transfers/downloads/" in request.url.path:
            return httpx.Response(500, json={"error": "The wait timed out after 5000 milliseconds"})
        if request.method == "POST" and request.url.path.endswith("/searches"):
            return httpx.Response(200, json={"id": "s1"})
        if request.method == "GET" and request.url.path.endswith("/searches/s1"):
            return httpx.Response(200, json={"id": "s1", "isComplete": True})
        if request.method == "GET" and request.url.path.endswith("/searches/s1/responses"):
            return httpx.Response(
                200,
                json=[
                    {
                        "username": "peer1",
                        "hasFreeUploadSlot": True,
                        "queueLength": 0,
                        "files": [
                            {"filename": "Artist\\Song.flac", "size": 5000, "length": 180, "bitRate": 900, "isLocked": False},
                        ],
                    }
                ],
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http:
        client = SoulseekClient(
            "http://slskd:5030/api/v0",
            "k",
            min_search_interval_s=0.0,
            circuit_fail_threshold=2,
            circuit_open_s=30.0,
            http_client=http,
        )
        for i in range(5):
            with pytest.raises(SoulseekError, match="HTTP 500"):
                await client.enqueue_download(f"peer{i}", "f.flac", 5000)
        assert client._circuit_open_until == 0.0, "peer-level download 500 must not open search circuit"
        res = await client.search("Artist Song", timeout_s=1.0, poll_s=0.01, use_cache=False)
        assert len(res) == 1 and res[0]["username"] == "peer1"
