"""Black-box streaming, Range 206, ETag parity, signed URLs, Opus quality, and Edge cache tests."""

from __future__ import annotations

import shutil
import time


def test_stream_head_get_range_signed_and_edge_headers(http, db, admin_headers, music_dir, sample_audio):
    target = music_dir / f"bb-stream{sample_audio.suffix}"
    shutil.copy2(sample_audio, target)
    raw = target.read_bytes()
    mime = "audio/mpeg" if target.suffix == ".mp3" else "audio/wav"
    tid = db.seed_track("BB Stream Song", artists=["BB Stream Artist"], duration_sec=1, local_path=target, mime=mime)

    head_full = http.head(f"/v1/tracks/{tid}/stream", headers=admin_headers)
    assert head_full.status_code == 200
    assert head_full.content == b""
    assert head_full.headers["content-length"] == str(len(raw))
    assert head_full.headers["accept-ranges"] == "bytes"
    assert "attachment" not in head_full.headers.get("content-disposition", "").lower()

    get_full = http.get(f"/v1/tracks/{tid}/stream", headers=admin_headers)
    assert get_full.status_code == 200
    assert get_full.content == raw
    assert head_full.headers.get("etag") == get_full.headers.get("etag")

    head_part = http.head(
        f"/v1/tracks/{tid}/stream",
        headers={**admin_headers, "Range": "bytes=0-127"},
    )
    assert head_part.status_code == 206
    assert head_part.headers["content-range"] == f"bytes 0-127/{len(raw)}"
    assert head_part.headers["content-length"] == "128"

    bad_range = http.head(
        f"/v1/tracks/{tid}/stream",
        headers={**admin_headers, "Range": f"bytes={len(raw) + 100}-{len(raw) + 200}"},
    )
    assert bad_range.status_code == 416

    # Signed media URL via /stream-link must work without Bearer and reject tampering/expiry.
    link = http.get(f"/v1/tracks/{tid}/stream-link", headers=admin_headers)
    assert link.status_code == 200, link.text
    signed_url = link.json()["url"]
    assert "/v1/tracks/" in signed_url

    signed_ok = http.get(signed_url, headers={"Range": "bytes=0-63"})
    assert signed_ok.status_code == 206
    assert signed_ok.content == raw[:64]
    assert "public" in signed_ok.headers.get("cache-control", "").lower()

    tampered = signed_url.rsplit("sig=", 1)[0] + "sig=0000"
    assert http.get(tampered).status_code == 401

    expired = f"/v1/tracks/{tid}/stream?exp={int(time.time()) - 10}&sig=0000"
    assert http.get(expired).status_code == 401

    # Query `?quality=high` must disable Edge caching on the shared `$uri` key.
    if shutil.which("ffmpeg"):
        q_query = http.get(
            f"/v1/tracks/{tid}/stream?quality=high",
            headers={**admin_headers, "Range": "bytes=0-63"},
        )
        assert q_query.status_code == 206, q_query.text
        cc_q = q_query.headers.get("cache-control", "").lower()
        assert "private" in cc_q and "no-store" in cc_q
        assert q_query.headers.get("x-accel-expires") == "0"

        q_path = http.get(
            f"/v1/tracks/{tid}/stream/high",
            headers={**admin_headers, "Range": "bytes=0-63"},
        )
        assert q_path.status_code == 206, q_path.text
        assert q_path.headers.get("x-audio-representation") == "opus160"

    dl = http.get(f"/v1/tracks/{tid}/download", headers=admin_headers)
    assert dl.status_code == 200
    assert "attachment" in dl.headers.get("content-disposition", "").lower()

    # Private JSON cache hygiene.
    meta = http.get(f"/v1/tracks/{tid}", headers=admin_headers)
    assert meta.status_code == 200
    cc = meta.headers.get("cache-control", "").lower()
    assert "private" in cc and "no-store" in cc
    assert "authorization" in meta.headers.get("vary", "").lower()
