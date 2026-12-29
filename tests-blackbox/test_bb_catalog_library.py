"""Black-box catalog, library, revision isolation, censorship, history, events, health tests."""

from __future__ import annotations

import uuid


def test_health_and_config(http):
    assert http.get("/healthz").status_code == 200
    h = http.get("/v1/health")
    assert h.status_code == 200
    assert h.json().get("status") == "ok"
    cfg = http.get("/v1/config")
    assert cfg.status_code == 200
    assert isinstance(cfg.json(), dict)


def test_track_album_artist_likes_and_library_revision(http, db, admin_headers):
    artist_row = db.fetch_one(
        "INSERT INTO artists (name, last_seen_at) VALUES ('BB Band', NOW()) RETURNING id"
    )
    artist_id = int(artist_row["id"])
    album_row = db.fetch_one(
        "INSERT INTO albums (title, artist_id, year, track_count, last_seen_at) VALUES ('BB Album', $1, 2025, 1, NOW()) RETURNING id",
        artist_id,
    )
    album_id = int(album_row["id"])
    tid = db.seed_track("BB Track One", artists=["BB Band"], album="BB Album", duration_sec=210)
    db.execute(
        "INSERT INTO track_artists (track_id, artist_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
        tid,
        artist_id,
    )

    tr = http.get(f"/v1/tracks/{tid}", headers=admin_headers)
    assert tr.status_code == 200
    tb = tr.json()
    assert tb["id"] == str(tid)
    assert tb["durationMs"] == 210_000
    assert tb["isLiked"] is False

    assert http.get(f"/v1/tracks/{tid}/info", headers=admin_headers).status_code == 200
    assert http.get(f"/v1/tracks/{tid}/lyrics", headers=admin_headers).status_code in (200, 404)

    assert http.put(f"/v1/tracks/{tid}/like", headers=admin_headers).status_code == 204
    assert http.get(f"/v1/tracks/{tid}", headers=admin_headers).json()["isLiked"] is True

    rev_before = http.get("/v1/library/revision", headers=admin_headers).json()

    # Inserting a track_versions row must surface `replacedTracks` without changing revision counters.
    db.execute(
        """
        INSERT INTO track_versions (track_id, file_path, reason, created_at)
        VALUES ($1, '/tmp/old.flac', 'quality_scan', NOW())
        """,
        tid,
    )
    rev_after = http.get("/v1/library/revision", headers=admin_headers).json()
    assert rev_after["revision"] == rev_before["revision"]
    assert rev_after["tracksRevision"] == rev_before["tracksRevision"]
    assert rev_after["collectionsRevision"] == rev_before["collectionsRevision"]
    assert any(item["trackId"] == str(tid) for item in rev_after.get("replacedTracks", []))

    assert http.put(f"/v1/tracks/{tid}/dislike", headers=admin_headers).status_code == 204
    assert http.delete(f"/v1/tracks/{tid}/dislike", headers=admin_headers).status_code == 204

    assert http.get(f"/v1/albums/{album_id}", headers=admin_headers).status_code == 200
    assert http.get(f"/v1/albums/{album_id}/tracks", headers=admin_headers).status_code == 200
    like_all = http.put(
        f"/v1/albums/{album_id}/tracks/like",
        headers={**admin_headers, "Idempotency-Key": f"alb-like-{uuid.uuid4().hex}"},
    )
    assert like_all.status_code == 202

    assert http.get(f"/v1/artists/{artist_id}", headers=admin_headers).status_code == 200
    assert http.get(f"/v1/artists/{artist_id}/albums", headers=admin_headers).status_code == 200
    assert http.get(f"/v1/artists/{artist_id}/tracks", headers=admin_headers).status_code == 200
    assert http.get(f"/v1/artists/{artist_id}/top-tracks", headers=admin_headers).status_code == 200
    assert http.put(f"/v1/artists/{artist_id}/like", headers=admin_headers).status_code == 204
    assert http.delete(f"/v1/artists/{artist_id}/like", headers=admin_headers).status_code == 204

    lib = http.get("/v1/library/tracks?limit=10&sort=added", headers=admin_headers)
    assert lib.status_code == 200
    assert "items" in lib.json()
    assert any(it["id"] == str(tid) for it in lib.json()["items"])

    order = http.put(
        "/v1/library/tracks/order",
        headers=admin_headers,
        json={"trackIds": [str(tid)]},
    )
    assert order.status_code == 200

    assert http.delete(f"/v1/tracks/{tid}/like", headers=admin_headers).status_code == 204


def test_censorship_report_maps_bad_quality_and_cancels(http, db, admin_headers):
    tid = db.seed_track("BB Censored Track", artists=["BB Band"])
    r = http.post(
        f"/v1/tracks/{tid}/censorship",
        headers=admin_headers,
        json={"reason": "bad_quality", "comment": "crackling audio"},
    )
    assert r.status_code == 200, r.text

    job = db.fetch_one(
        "SELECT kind, state FROM replacement_jobs WHERE track_id = $1 ORDER BY id DESC LIMIT 1",
        tid,
    )
    assert job is not None
    assert job["kind"] in ("wrong_metadata", "wrong_version")

    d = http.delete(f"/v1/tracks/{tid}/censorship", headers=admin_headers)
    assert d.status_code == 204
    state = db.fetch_val(
        "SELECT state FROM replacement_jobs WHERE track_id = $1 ORDER BY id DESC LIMIT 1",
        tid,
    )
    assert state == "cancelled"


def test_events_and_history(http, db, admin_headers):
    tid = db.seed_track("BB Event Track", artists=["BB Event Artist"])
    event_id = str(uuid.uuid4())
    r = http.post(
        "/v1/events",
        headers=admin_headers,
        json={
            "events": [
                {
                    "id": event_id,
                    "type": "play",
                    "trackId": str(tid),
                    "playbackId": "bb-sess-1",
                    "listenedMs": 35_000,
                    "trackDurationMs": 180_000,
                    "occurredAt": "2026-12-25T10:00:00Z",
                    "timezoneOffsetMinutes": 180,
                }
            ]
        },
    )
    assert r.status_code == 202, r.text
    row = db.fetch_one("SELECT type, payload FROM events WHERE id = $1::uuid", event_id)
    assert row is not None and row["type"] == "play"

    hist = http.get("/v1/history", headers=admin_headers)
    assert hist.status_code == 200
    assert http.delete("/v1/history", headers=admin_headers).status_code == 204
