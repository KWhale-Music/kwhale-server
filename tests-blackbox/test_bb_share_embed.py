"""Black-box public /share/*, Monet OG cards (1200x630), redirects, and /share/embed/* tests."""

from __future__ import annotations

import io
import shutil

from PIL import Image


def test_share_links_ssr_og_card_and_redirect_safety(http, db, admin_headers):
    tid = db.seed_track("Звёзды BB", artists=["Молчат Дома BB"], album="Этажи BB", duration_sec=230)

    assert http.get("/share/").status_code == 200
    health = http.get("/share/health")
    assert health.status_code == 200
    assert "no-store" in health.headers.get("cache-control", "").lower()

    created = http.post(
        "/v1/share",
        headers={**admin_headers, "X-Forwarded-Proto": "https", "X-Forwarded-Host": "music.example.org"},
        json={"kind": "track", "id": str(tid)},
    )
    assert created.status_code == 200, created.text
    body = created.json()
    sid = body["id"]
    assert body["shareUrl"] == f"https://music.example.org/share/s/{sid}"

    details = http.get(f"/v1/share/{sid}", headers=admin_headers)
    assert details.status_code == 200

    page = http.get(
        f"/share/s/{sid}",
        headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "music.example.org"},
    )
    assert page.status_code == 200
    assert "public" in page.headers.get("cache-control", "").lower()
    assert "https://music.example.org/share/card/" in page.text

    png = http.get(f"/share/card/{sid}.png")
    assert png.status_code == 200
    assert png.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(png.content)) as im:
        assert im.size == (1200, 630)

    jpg = http.get(f"/share/card/{sid}.jpg")
    assert jpg.status_code == 200
    assert jpg.headers["content-type"] == "image/jpeg"
    with Image.open(io.BytesIO(jpg.content)) as im:
        assert im.size == (1200, 630)

    cover = http.get(f"/share/cover/{sid}")
    assert cover.status_code == 200

    # Unknown platform / open-redirect attempt must not redirect externally.
    bad_go = http.get(f"/share/go/{sid}/evil", follow_redirects=False)
    assert bad_go.status_code in (400, 404)


def test_embed_widget_lifecycle(http, db, admin_headers, music_dir, sample_audio):
    target = music_dir / f"bb-embed{sample_audio.suffix}"
    shutil.copy2(sample_audio, target)
    mime = "audio/mpeg" if target.suffix == ".mp3" else "audio/wav"
    tid = db.seed_track("BB Embed Track", artists=["BB Embed Artist"], local_path=target, mime=mime)

    created = http.post(
        "/admin/api/embeds",
        headers=admin_headers,
        json={"kind": "track", "entityId": tid, "theme": "dark", "layout": "compact"},
    )
    assert created.status_code == 201, created.text
    wid = created.json()["item"]["id"]

    widget_html = http.get(f"/share/embed/{wid}")
    assert widget_html.status_code == 200
    assert "text/html" in widget_html.headers["content-type"]

    stream_info = http.get(f"/share/embed/{wid}/stream/{tid}")
    assert stream_info.status_code == 200, stream_info.text
    assert "/v1/tracks/" in stream_info.json()["streamUrl"]

    opened = http.get(f"/share/embed/{wid}/open", follow_redirects=False)
    assert opened.status_code in (302, 307)
    assert "/share/s/" in opened.headers.get("location", "")

    assert http.delete(f"/admin/api/embeds/{wid}", headers=admin_headers).status_code == 204
