"""Pre-shadow edge-case contract matrix for KWhale v3 (Rust release & Python oracle).

Covers:
  - Streams, HTTP Range (416 Content-Range, suffix, open-ended, If-None-Match 304, ?compat=1,
    10-way concurrent Range slice verification).
  - Auth & security (concurrent refresh token single-use race + device_id preservation,
    concurrent single-use invite registration race, path traversal, invalid/huge IDs, RBAC).
  - Unicode/Cyrillic, emoji, SQL wildcard safety, and Q9 ISRC dedup + feat synthesis via repair.
  - Replacement v3 API edge cases (`bad_quality` -> `wrong_version`, string `trackId`, invalid rollback).

Use `KWHALE_TARGET=rust|python` (defaults to `rust` when `KWHALE_BASE_URL` is set, else `python`)
so approved Q4 bug-fix assertions are enforced strictly on Rust without failing the Python oracle.
"""

from __future__ import annotations

import concurrent.futures
import os
import shutil
import subprocess
import uuid

import pytest


def _is_rust_target() -> bool:
    explicit = os.environ.get("KWHALE_TARGET", "").strip().lower()
    if explicit in ("rust", "python"):
        return explicit == "rust"
    return bool(os.environ.get("KWHALE_BASE_URL"))


def test_edge_range_416_suffix_open_and_concurrency(http, db, admin_headers, music_dir, sample_audio):
    target = music_dir / f"edge-stream-{uuid.uuid4().hex[:6]}{sample_audio.suffix}"
    shutil.copy2(sample_audio, target)
    raw = target.read_bytes()
    mime = "audio/mpeg" if target.suffix == ".mp3" else "audio/wav"
    tid = db.seed_track("Edge Stream Song", artists=["Edge Artist"], duration_sec=1, local_path=target, mime=mime)

    # 1. Out-of-bounds Range -> 416 (+ exact Content-Range on Rust per Q4 fix)
    bad = http.get(
        f"/v1/tracks/{tid}/stream",
        headers={**admin_headers, "Range": f"bytes={len(raw) + 50}-{len(raw) + 100}"},
    )
    assert bad.status_code == 416
    if _is_rust_target():
        assert bad.headers.get("content-range") == f"bytes */{len(raw)}"

    # 2. Suffix range: last 64 bytes
    suffix = http.get(
        f"/v1/tracks/{tid}/stream",
        headers={**admin_headers, "Range": "bytes=-64"},
    )
    assert suffix.status_code == 206, suffix.text
    assert suffix.content == raw[-64:]
    assert suffix.headers.get("content-range") == f"bytes {len(raw) - 64}-{len(raw) - 1}/{len(raw)}"

    # 3. Open-ended range: from byte 64 to EOF
    opened = http.get(
        f"/v1/tracks/{tid}/stream",
        headers={**admin_headers, "Range": "bytes=64-"},
    )
    assert opened.status_code == 206, opened.text
    assert opened.content == raw[64:]
    assert opened.headers.get("content-range") == f"bytes 64-{len(raw) - 1}/{len(raw)}"

    # 4. ETag present on stream; If-None-Match 304 is supported on images/share (stream returns 200 or 304)
    full = http.get(f"/v1/tracks/{tid}/stream", headers=admin_headers)
    assert full.status_code == 200
    etag = full.headers.get("etag")
    if etag:
        not_mod = http.get(
            f"/v1/tracks/{tid}/stream",
            headers={**admin_headers, "If-None-Match": etag},
        )
        assert not_mod.status_code in (200, 304)
        if not_mod.status_code == 304:
            assert not_mod.content == b""

    # 5. ?compat=1 compatibility parameter
    compat = http.get(
        f"/v1/tracks/{tid}/stream?compat=1",
        headers={**admin_headers, "Range": "bytes=0-63"},
    )
    assert compat.status_code in (200, 206), compat.text

    # 6. 10 concurrent Range requests must return exact slices with zero errors
    def _fetch_slice(i: int) -> tuple[int, bytes]:
        start = i * 64
        end = start + 63
        r = http.get(
            f"/v1/tracks/{tid}/stream",
            headers={**admin_headers, "Range": f"bytes={start}-{end}"},
        )
        return r.status_code, r.content

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(_fetch_slice, range(10)))
    for i, (code, data) in enumerate(results):
        assert code == 206, f"slice {i} returned HTTP {code}"
        assert data == raw[i * 64 : i * 64 + 64], f"slice {i} bytes corrupted"


def test_edge_refresh_token_concurrent_race_and_device_id(http, db):
    from conftest import TEST_SEED_EMAIL, TEST_SEED_PASSWORD

    login = http.post(
        "/v1/auth/login",
        json={"email": TEST_SEED_EMAIL, "password": TEST_SEED_PASSWORD, "deviceId": "dev-edge-1"},
    )
    assert login.status_code == 200, login.text
    refresh_token = login.json()["refreshToken"]

    def _refresh(_: int) -> tuple[int, dict]:
        r = http.post("/v1/auth/refresh", json={"refreshToken": refresh_token})
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        outcomes = list(ex.map(_refresh, range(6)))

    ok = [body for code, body in outcomes if code == 200]
    unauth = [code for code, _ in outcomes if code == 401]
    assert len(ok) == 1, f"expected exactly 1 winning refresh, got codes={[c for c, _ in outcomes]}"
    assert len(unauth) == 5, f"expected 5 losing refreshes (401), got codes={[c for c, _ in outcomes]}"

    if _is_rust_target():
        # Q4 fix: device_id must be preserved on rotated refresh token row
        dev_rows = db.fetch_all(
            "SELECT device_id FROM refresh_tokens WHERE revoked_at IS NULL AND device_id = 'dev-edge-1'"
        )
        assert len(dev_rows) >= 1, "rotated refresh token lost device_id"

    # Cleanup
    http.post("/v1/auth/logout", json={"refreshToken": ok[0]["refreshToken"]})


def test_edge_invite_register_concurrent_race(http, admin_headers):
    inv = http.post("/admin/api/invites", headers=admin_headers, json={"days": 7})
    assert inv.status_code == 201, inv.text
    token = inv.json()["token"]

    def _register(i: int) -> int:
        r = http.post(
            "/v1/auth/register",
            json={
                "email": f"race-{i}-{uuid.uuid4().hex[:6]}@example.com",
                "password": "race-password-123",
                "displayName": f"Race User {i}",
                "inviteToken": token,
            },
        )
        return r.status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        codes = list(ex.map(_register, range(6)))

    winners = [c for c in codes if c == 201]
    assert len(winners) == 1, f"expected exactly 1 invite winner, got codes={codes}"
    assert all(c in (201, 403, 409, 429) for c in codes), f"unexpected status in {codes}"


def test_edge_path_traversal_invalid_ids_and_rbac(http, admin_headers, user_headers):
    for bad_path in (
        "/v1/images/..%2F..%2Fetc%2Fpasswd",
        "/v1/images/../../etc/passwd",
        "/share/..%2Fetc%2Fpasswd",
    ):
        r = http.get(bad_path, headers=admin_headers)
        assert r.status_code in (400, 404), f"{bad_path} -> {r.status_code}"

    for bad_id in ("/v1/tracks/not-a-number", "/v1/tracks/999999999", "/v1/playlists/999999999"):
        r = http.get(bad_id, headers=admin_headers)
        assert r.status_code in (400, 404, 422), f"{bad_id} -> {r.status_code}"
        if r.status_code == 404 and bad_id.startswith("/v1/tracks/999"):
            assert r.headers.get("content-type", "").startswith("application/problem+json")

    for admin_route in ("/admin/api/status", "/admin/api/censorship", "/admin/api/invites"):
        unauth = http.get(admin_route)
        assert unauth.status_code == 401, f"{admin_route} unauth -> {unauth.status_code}"
        non_admin = http.get(admin_route, headers=user_headers)
        assert non_admin.status_code == 403, f"{admin_route} user -> {non_admin.status_code}"


def test_edge_cyrillic_unicode_emoji_and_sql_wildcards(http, db, admin_headers, music_dir, sample_audio):
    target = music_dir / f"edge-ru-{uuid.uuid4().hex[:6]}{sample_audio.suffix}"
    shutil.copy2(sample_audio, target)
    db.seed_track(
        "Серотонин в трехлитровых банках (feat. Друг)",
        artists=["Артист Ёж", "Друг"],
        album="Банки 100%",
        duration_sec=195,
        local_path=target,
        mime="audio/mpeg" if target.suffix == ".mp3" else "audio/wav",
    )

    pl = http.post(
        "/v1/playlists",
        headers=admin_headers,
        json={"title": "Плейлист 100%_тест 'quoted' \U0001f40b"},
    )
    assert pl.status_code == 201, pl.text
    assert "Плейлист 100%_тест" in pl.json()["title"]

    for q in ("серотонин", "ёж", "еж", "100%_"):
        r = http.get("/v1/search", headers=admin_headers, params={"q": q})
        assert r.status_code == 200, f"search q={q!r} -> {r.status_code}: {r.text[:200]}"
        if q == "серотонин":
            tracks = r.json().get("tracks") or []
            assert any("серотонин" in (t.get("title") or "").lower() for t in tracks)


def test_edge_q9_isrc_dedup_and_feat_synthesis_via_repair(http, db, admin_headers, music_dir, sample_audio):
    server_bin = os.environ.get("KWHALE_SERVER_BIN")
    if not server_bin:
        pytest.skip("KWHALE_SERVER_BIN not set (Rust repair binary check)")

    db_url = os.environ.get(
        "KWHALE_TEST_DATABASE_URL",
        "postgresql://kwhale:kwhale_v3_pg@localhost:5433/kwhale_test",
    )
    target = music_dir / f"edge-q9-{uuid.uuid4().hex[:6]}{sample_audio.suffix}"
    shutil.copy2(sample_audio, target)

    isrc = "RUQ9TEST0001"
    # Track A: local file, only 1 artist, feat hidden in title, missing album/year
    tid_a = db.seed_track(
        "серотонин в трехлитровых банках (feat. Гость)",
        artists=["Основной Артист"],
        album=None,
        duration_sec=200,
        year=None,
        isrc=isrc,
        local_path=target,
        mime="audio/mpeg" if target.suffix == ".mp3" else "audio/wav",
    )
    # Track B: duplicate ISRC discovered via track_source_metadata (tracks.isrc is UNIQUE)
    tid_b = db.seed_track(
        "Серотонин в трехлитровых банках",
        artists=["Основной Артист", "Гость"],
        album="Альбом Q9",
        duration_sec=201,
        year=2024,
        isrc=None,
    )
    db.execute(
        """
        INSERT INTO track_source_metadata (track_id, connector, external_id, title, artists, album, year, isrc, duration_sec)
        VALUES
          ($1, 'yandex', 'ym-q9-1', 'серотонин в трехлитровых банках (feat. Гость)', ARRAY['Основной Артист'], NULL, NULL, $3, 200),
          ($2, 'deezer', 'dz-q9-1', 'Серотонин в трехлитровых банках', ARRAY['Основной Артист', 'Гость'], 'Альбом Q9', 2024, $3, 201)
        ON CONFLICT DO NOTHING
        """,
        tid_a,
        tid_b,
        isrc,
    )
    me = http.get("/v1/me", headers=admin_headers).json()
    db.execute(
        "INSERT INTO favorites (user_id, track_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
        int(me["id"]),
        tid_b,
    )

    env = os.environ.copy()
    env["DATABASE_URL"] = db_url
    env["MUSIC_DIR"] = str(music_dir)

    dry = subprocess.run(
        [server_bin, "repair", "--merge-isrc", "--enrich-metadata", "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"isrc_groups_found"' in dry.stdout
    still_two = db.fetch_val("SELECT count(*) FROM tracks WHERE id IN ($1, $2)", tid_a, tid_b)
    assert still_two == 2, f"dry-run mutated DB: count={still_two}"

    real = subprocess.run(
        [server_bin, "repair", "--merge-isrc", "--enrich-metadata"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert real.returncode == 0
    rows = db.fetch_all("SELECT id, title, artists, album, year FROM tracks WHERE id IN ($1, $2)", tid_a, tid_b)
    assert len(rows) == 1, f"expected merged single track for ISRC {isrc}, got {rows}"
    survivor = rows[0]
    artists_lower = {a.lower() for a in (survivor["artists"] or [])}
    assert "основной артист" in artists_lower and "гость" in artists_lower, survivor["artists"]
    assert survivor["album"] == "Альбом Q9"
    assert survivor["year"] == 2024

    fav_count = db.fetch_val(
        "SELECT count(*) FROM favorites WHERE user_id = $1 AND track_id = $2",
        int(me["id"]),
        int(survivor["id"]),
    )
    assert fav_count == 1, "favorite was lost during ISRC merge"


def test_edge_replacement_reports_and_invalid_rollback(http, db, admin_headers, music_dir, sample_audio):
    target = music_dir / f"edge-rep-{uuid.uuid4().hex[:6]}{sample_audio.suffix}"
    shutil.copy2(sample_audio, target)
    tid = db.seed_track("Edge Report Track", artists=["Edge Rep Artist"], duration_sec=120, local_path=target)

    rep = http.post(
        f"/v1/tracks/{tid}/censorship",
        headers=admin_headers,
        json={"reason": "bad_quality", "comment": "edge quality report"},
    )
    assert rep.status_code in (200, 201), rep.text

    censor = http.get("/admin/api/censorship", headers=admin_headers)
    assert censor.status_code == 200, censor.text
    if _is_rust_target():
        payload = censor.json()
        items = payload.get("items") or payload.get("jobs") or []
        for item in items:
            if "trackId" in item and item["trackId"] is not None:
                assert isinstance(item["trackId"], str), f"expected string trackId, got {type(item['trackId'])}"

    rb = http.post("/admin/api/replacements/versions/999999999/rollback", headers=admin_headers)
    assert rb.status_code == 404, f"invalid rollback -> {rb.status_code}: {rb.text[:200]}"
    assert rb.headers.get("content-type", "").startswith("application/problem+json")
