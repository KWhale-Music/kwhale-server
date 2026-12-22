"""Unit tests for bounded TeamoRouter call budgets (offline via MockTransport)."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest

from app.services.replacement import llm


def _patch_test_settings(monkeypatch) -> None:
    monkeypatch.setattr(
        llm,
        "settings",
        SimpleNamespace(
            deepseek_api_key="test-key",
            deepseek_base_url="http://teamorouter.test/v1",
            deepseek_model="deepseek-flash-1214",
            deepseek_timeout=45.0,
        ),
    )


@pytest.mark.asyncio
async def test_read_timeout_does_not_retry(monkeypatch) -> None:
    _patch_test_settings(monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("simulated stall", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        t0 = time.monotonic()
        res = await llm.call_teamorouter(
            [{"role": "user", "content": "ping"}],
            retries=2,
            http_client=client,
        )
        assert time.monotonic() - t0 < 3.0

    assert res["status"] == "error"
    assert res["error"] == "read_timeout"
    assert calls == 1, "ReadTimeout must not trigger another multi-minute read"


@pytest.mark.asyncio
async def test_overall_deadline_interrupts_slow_attempts(monkeypatch) -> None:
    _patch_test_settings(monkeypatch)

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(30)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)) as client:
        t0 = time.monotonic()
        res = await llm.call_teamorouter(
            [{"role": "user", "content": "ping"}],
            retries=2,
            deadline_s=0.3,
            http_client=client,
        )
        elapsed = time.monotonic() - t0

    assert res["status"] == "error"
    assert str(res["error"]).startswith("llm_deadline_exceeded")
    assert elapsed < 3.0, f"Overall deadline must interrupt work promptly, took {elapsed:.2f}s"


def test_image_content_encodes_compact_jpeg(tmp_path) -> None:
    import base64
    import io

    from PIL import Image

    p = tmp_path / "ov.png"
    im = Image.new("RGB", (1400, 950), (80, 40, 20))
    # Add some high-frequency noise so PNG would otherwise be large
    for x in range(0, 1400, 3):
        for y in range(0, 950, 3):
            im.putpixel((x, y), ((x * 7) % 255, (y * 13) % 255, (x * y) % 255))
    im.save(p, format="PNG")

    out = llm.image_content(p)
    url = out["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    raw_jpeg = base64.b64decode(url.split(",", 1)[1])
    back = Image.open(io.BytesIO(raw_jpeg))
    assert max(back.size) <= 1280
    assert len(raw_jpeg) < 600 * 1024
