"""Black-box playlist CRUD, Idempotency-Key, cover upload/delete, follow, and like-all tests."""

from __future__ import annotations

import uuid


def test_playlist_lifecycle_and_cover(http, db, admin_headers, user_headers, sample_png):
    tid = db.seed_track("BB Playlist Song", artists=["BB Artist"])
    idem_key = f"pl-create-{uuid.uuid4().hex}"

    created = http.post(
        "/v1/playlists",
        headers={**admin_headers, "Idempotency-Key": idem_key},
        json={"title": "BB Playlist", "visibility": "public"},
    )
    assert created.status_code == 201, created.text
    pid = created.json()["id"]

    # Idempotency replay returns the same playlist id.
    replay = http.post(
        "/v1/playlists",
        headers={**admin_headers, "Idempotency-Key": idem_key},
        json={"title": "BB Playlist", "visibility": "public"},
    )
    assert replay.status_code in (200, 201)
    assert replay.json()["id"] == pid

    listed = http.get("/v1/playlists", headers=admin_headers)
    assert listed.status_code == 200
    assert any(p["id"] == pid for p in listed.json()["items"])

    patched = http.patch(f"/v1/playlists/{pid}", headers=admin_headers, json={"title": "BB Playlist Renamed"})
    assert patched.status_code == 200
    assert patched.json()["title"] == "BB Playlist Renamed"

    added = http.post(
        f"/v1/playlists/{pid}/tracks",
        headers=admin_headers,
        json={"trackIds": [str(tid)]},
    )
    assert added.status_code == 200
    assert added.json()["trackCount"] == 1

    tracks = http.get(f"/v1/playlists/{pid}/tracks", headers=admin_headers)
    assert tracks.status_code == 200
    assert tracks.json()["items"][0]["id"] == str(tid)

    ordered = http.put(
        f"/v1/playlists/{pid}/tracks/order",
        headers=admin_headers,
        json={"trackIds": [str(tid)]},
    )
    assert ordered.status_code == 200

    like_all = http.put(f"/v1/playlists/{pid}/tracks/like", headers=admin_headers)
    assert like_all.status_code == 202
    assert like_all.json()["liked"] == 1

    cover_up = http.post(
        f"/v1/playlists/{pid}/cover",
        headers=admin_headers,
        files={"file": ("cover.png", sample_png, "image/png")},
    )
    assert cover_up.status_code == 200, cover_up.text
    assert http.delete(f"/v1/playlists/{pid}/cover", headers=admin_headers).status_code == 204

    assert http.put(f"/v1/playlists/{pid}/follow", headers=user_headers).status_code == 204
    assert http.delete(f"/v1/playlists/{pid}/follow", headers=user_headers).status_code == 204

    assert http.delete(f"/v1/playlists/{pid}/tracks/{tid}", headers=admin_headers).status_code == 204
    assert http.delete(f"/v1/playlists/{pid}", headers=admin_headers).status_code == 204
