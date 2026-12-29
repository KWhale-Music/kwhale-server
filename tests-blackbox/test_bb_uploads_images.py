"""Black-box uploads, enrichments, images (ETag/304/cache), and app-release tests."""

from __future__ import annotations


def test_upload_track_and_enrichments_endpoints(http, db, admin_headers, sample_audio):
    raw = sample_audio.read_bytes()
    r = http.post(
        "/v1/uploads/tracks",
        headers=admin_headers,
        files={"file": (sample_audio.name, raw, "audio/mpeg")},
        data={"title": "BB Uploaded Song", "artist": "BB Uploader", "album": "BB Uploads"},
    )
    assert r.status_code == 201, r.text
    tid = int(r.json()["id"])
    perm = db.fetch_val(
        "SELECT permanent FROM track_sources WHERE track_id = $1 AND connector = 'local' LIMIT 1",
        tid,
    )
    assert perm is True

    bad = http.post(
        "/v1/uploads/tracks",
        headers=admin_headers,
        files={"file": ("notes.txt", b"not audio", "text/plain")},
    )
    assert bad.status_code == 400

    enr = http.get("/v1/uploads/enrichments", headers=admin_headers)
    assert enr.status_code == 200
    assert "items" in enr.json()


def test_images_placeholder_etag_and_304(http):
    r1 = http.get("/v1/images/placeholder?size=md")
    assert r1.status_code == 200
    cc = r1.headers.get("cache-control", "").lower()
    assert "public" in cc and "immutable" in cc
    etag = r1.headers.get("etag")
    assert etag

    r2 = http.get("/v1/images/placeholder?size=md", headers={"If-None-Match": etag})
    assert r2.status_code == 304


def test_app_release_upload_latest_and_apk(http, admin_headers):
    payload = b"PK\x03\x04fake-apk-bytes-for-blackbox-test"
    up = http.post(
        "/admin/api/app-releases?versionCode=99&versionName=0.9.9&notes=bb-test",
        headers=admin_headers,
        content=payload,
    )
    assert up.status_code == 201, up.text

    latest = http.get("/v1/app-release/latest", headers=admin_headers)
    assert latest.status_code == 200
    assert latest.json()["versionCode"] == 99

    apk = http.get("/v1/app-release/apk", headers=admin_headers)
    assert apk.status_code == 200
    assert apk.content == payload
