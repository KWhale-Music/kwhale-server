"""Black-box auth, JWT, scrypt upgrade, invites, refresh rotation, and scoring auth tests."""

from __future__ import annotations

import hashlib
import uuid

import jwt

from conftest import TEST_JWT_SECRET, TEST_SEED_EMAIL, TEST_SEED_PASSWORD


def test_login_claims_refresh_rotation_and_logout(http):
    r = http.post("/v1/auth/login", json={"email": TEST_SEED_EMAIL, "password": TEST_SEED_PASSWORD})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["tokenType"] == "Bearer"
    assert isinstance(body["expiresIn"], int) and body["expiresIn"] > 0
    assert body["user"]["id"].isdigit()

    claims = jwt.decode(body["accessToken"], TEST_JWT_SECRET, algorithms=["HS256"])
    assert claims["sub"] == body["user"]["id"]
    assert claims["email"] == TEST_SEED_EMAIL
    assert claims["role"] == "admin"
    assert "exp" in claims

    refreshed = http.post("/v1/auth/refresh", json={"refreshToken": body["refreshToken"]})
    assert refreshed.status_code == 200, refreshed.text
    new_refresh = refreshed.json()["refreshToken"]
    assert new_refresh != body["refreshToken"]

    # Single-use rotation: replaying the old refresh token must fail with RFC 7807 401.
    replay = http.post("/v1/auth/refresh", json={"refreshToken": body["refreshToken"]})
    assert replay.status_code == 401
    assert replay.headers["content-type"].startswith("application/problem+json")
    prob = replay.json()
    for field in ("type", "title", "status", "detail", "code"):
        assert field in prob

    logout = http.post("/v1/auth/logout", json={"refreshToken": new_refresh})
    assert logout.status_code == 204

    after_logout = http.post("/v1/auth/refresh", json={"refreshToken": new_refresh})
    assert after_logout.status_code == 401


def test_invalid_login_returns_problem_json(http):
    r = http.post("/v1/auth/login", json={"email": TEST_SEED_EMAIL, "password": "wrong-password"})
    assert r.status_code == 401
    assert r.headers["content-type"].startswith("application/problem+json")
    assert r.json()["status"] == 401


def test_legacy_sha256_password_upgrades_to_scrypt_on_login(http, db):
    salt = "legacysalt1234"
    pw = "legacy-secret-pass"
    legacy_hash = f"{salt}${hashlib.sha256(f'{salt}:{pw}'.encode()).hexdigest()}"
    email = f"legacy-{uuid.uuid4().hex[:8]}@example.com"
    username = f"legacy_{uuid.uuid4().hex[:8]}"
    db.execute(
        """
        INSERT INTO users (username, password_hash, email, display_name, role)
        VALUES ($1, $2, $3, 'Legacy User', 'user')
        """,
        username,
        legacy_hash,
        email,
    )

    r = http.post("/v1/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    stored = db.fetch_val("SELECT password_hash FROM users WHERE lower(email) = lower($1)", email)
    assert stored.startswith("scrypt$16384$8$1$")


def test_invite_register_conflict_and_reuse(http, admin_headers):
    inv = http.post("/admin/api/invites", headers=admin_headers, json={"days": 7})
    assert inv.status_code == 201
    token = inv.json()["token"]

    email = f"inv-{uuid.uuid4().hex[:8]}@example.com"
    reg = http.post(
        "/v1/auth/register",
        json={
            "email": email,
            "password": "strong-password-123",
            "displayName": "Invited One",
            "inviteToken": token,
        },
    )
    assert reg.status_code == 201, reg.text
    assert reg.json()["user"]["email"] == email

    reused = http.post(
        "/v1/auth/register",
        json={
            "email": f"other-{uuid.uuid4().hex[:8]}@example.com",
            "password": "strong-password-123",
            "displayName": "Other",
            "inviteToken": token,
        },
    )
    assert reused.status_code == 403

    # Duplicate email with a fresh invite returns 409.
    inv2 = http.post("/admin/api/invites", headers=admin_headers, json={"days": 7})
    dup = http.post(
        "/v1/auth/register",
        json={
            "email": email,
            "password": "strong-password-123",
            "displayName": "Dup",
            "inviteToken": inv2.json()["token"],
        },
    )
    assert dup.status_code == 409


def test_me_profile_patch_and_password_change(http, admin_headers):
    inv = http.post("/admin/api/invites", headers=admin_headers, json={"days": 7})
    email = f"me-{uuid.uuid4().hex[:8]}@example.com"
    reg = http.post(
        "/v1/auth/register",
        json={
            "email": email,
            "password": "old-password-123",
            "displayName": "Before Name",
            "inviteToken": inv.json()["token"],
        },
    )
    assert reg.status_code == 201
    hdr = {"Authorization": f"Bearer {reg.json()['accessToken']}"}

    me = http.get("/v1/me", headers=hdr)
    assert me.status_code == 200
    assert me.json()["displayName"] == "Before Name"

    patched = http.patch("/v1/me", headers=hdr, json={"displayName": "After Name"})
    assert patched.status_code == 200
    assert patched.json()["displayName"] == "After Name"

    pw = http.put("/v1/me/password", headers=hdr, json={"newPassword": "new-password-456"})
    assert pw.status_code == 204

    login_new = http.post("/v1/auth/login", json={"email": email, "password": "new-password-456"})
    assert login_new.status_code == 200


def test_scoring_profile_authorization(http, admin_headers, user_headers):
    assert http.get("/v1/scoring/profiles/personal").status_code == 401
    user_get = http.get("/v1/scoring/profiles/personal", headers=user_headers)
    assert user_get.status_code in (200, 404)

    user_put = http.put(
        "/v1/scoring/profiles/personal",
        headers=user_headers,
        json={"params": {"novelty": 0.2}},
    )
    assert user_put.status_code == 403

    admin_put = http.put(
        "/v1/scoring/profiles/personal",
        headers=admin_headers,
        json={"params": {"novelty": 0.2}},
    )
    assert admin_put.status_code == 200, admin_put.text
