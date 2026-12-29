"""Black-box admin API, VK extension archive, local search, recommendations, and mixes tests."""

from __future__ import annotations

import io
import uuid
import zipfile


def test_admin_endpoints_and_vk_extension_archives(http, admin_headers, user_headers):
    assert http.get("/admin").status_code == 200
    assert http.get("/admin/api/me", headers=user_headers).status_code == 403
    assert http.get("/admin/api/me", headers=admin_headers).status_code == 200
    assert http.get("/admin/api/status", headers=admin_headers).status_code == 200
    assert http.get("/admin/api/sources", headers=admin_headers).status_code == 200
    assert http.get("/admin/api/metadata-priority", headers=admin_headers).status_code == 200
    assert http.get("/admin/api/proxy", headers=admin_headers).status_code == 200
    assert http.get("/admin/api/quality/overview", headers=admin_headers).status_code == 200
    assert http.get("/admin/api/quality/tracks", headers=admin_headers).status_code == 200
    assert http.get("/admin/api/censorship", headers=admin_headers).status_code == 200
    assert http.get("/admin/api/replacements/jobs", headers=admin_headers).status_code == 200
    assert http.get("/admin/api/replacements/metrics", headers=admin_headers).status_code == 200

    for suffix in ("zip", "xpi"):
        r = http.get(f"/admin/api/sources/vk/extension.{suffix}", headers=admin_headers)
        assert r.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            names = zf.namelist()
            assert any(n.endswith("manifest.json") for n in names)

    # Admin user edit, password reset, and session revoke.
    inv = http.post("/admin/api/invites", headers=admin_headers, json={"days": 7})
    email = f"adm-edit-{uuid.uuid4().hex[:8]}@example.com"
    reg = http.post(
        "/v1/auth/register",
        json={
            "email": email,
            "password": "initial-password-123",
            "displayName": "Orig",
            "inviteToken": inv.json()["token"],
        },
    )
    assert reg.status_code == 201
    uid = reg.json()["user"]["id"]
    refresh = reg.json()["refreshToken"]

    p = http.patch(f"/admin/api/users/{uid}", headers=admin_headers, json={"displayName": "Edited"})
    assert p.status_code == 200 and p.json()["displayName"] == "Edited"

    rev = http.post(f"/admin/api/users/{uid}/sessions/revoke", headers=admin_headers)
    assert rev.status_code == 200
    assert http.post("/v1/auth/refresh", json={"refreshToken": refresh}).status_code == 401


def test_local_search_home_recommendations_and_mixes(http, db, admin_headers, music_dir, sample_audio):
    token = f"unique_{uuid.uuid4().hex[:8]}"
    tid = db.seed_track(f"BB Search {token}", artists=["BB Search Artist"], local_path=sample_audio)

    sr = http.get(f"/v1/search?q={token}", headers=admin_headers)
    assert sr.status_code == 200, sr.text
    sbody = sr.json()
    assert any(t["id"] == str(tid) for t in sbody["tracks"])
    assert "errors" not in sbody

    assert http.get("/v1/search/suggestions?q=BB", headers=admin_headers).status_code == 200
    assert http.get("/v1/search/history", headers=admin_headers).status_code == 200
    assert http.delete("/v1/search/history", headers=admin_headers).status_code == 204

    home = http.get("/v1/home", headers=admin_headers)
    assert home.status_code == 200

    assert http.get("/v1/recommendations/top-artists", headers=admin_headers).status_code == 200
    assert http.get("/v1/recommendations/genres", headers=admin_headers).status_code == 200
    assert http.get("/v1/recommendations/onboarding", headers=admin_headers).status_code == 200

    shuffle = http.post(
        "/v1/recommendations/shuffle",
        headers=admin_headers,
        json={"trackIds": [str(tid)]},
    )
    assert shuffle.status_code == 200

    mixes = http.get("/v1/mixes", headers=admin_headers)
    assert mixes.status_code == 200
    assert "items" in mixes.json()
    if mixes.json()["items"]:
        mix_id = mixes.json()["items"][0]["id"]
        mt = http.get(f"/v1/mixes/{mix_id}/tracks", headers=admin_headers)
        assert mt.status_code == 200

    pm = http.post(
        "/v1/mixes/prompt",
        headers=admin_headers,
        json={"prompt": "спокойный рок"},
    )
    assert pm.status_code == 200, pm.text
    assert http.get(f"/v1/tracks/{tid}/similar", headers=admin_headers).status_code == 200
