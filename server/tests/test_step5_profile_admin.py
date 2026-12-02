"""Integration tests for Step 5: user self-service profile edits and admin user management."""

from __future__ import annotations

import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from app import auth, db
from app.auth import ensure_seed_user, hash_password
from app.config import settings
from app.main import app


@pytest.fixture(autouse=True)
async def _schema():
    await db.apply_schema()
    await ensure_seed_user()
    auth.clear_user_cache()
    yield
    auth.clear_user_cache()
    await db.close_engine()


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def _login(client: AsyncClient, email: str, password: str) -> dict:
    r = await client.post("/v1/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return r.json()


async def _mk_user(client: AsyncClient, role: str = "user") -> tuple[int, str, dict]:
    slug = uuid.uuid4().hex[:8]
    email = f"prof-{slug}@example.com"
    rows = await db.execute_returning(
        "INSERT INTO users (username, password_hash, email, display_name, role) "
        "VALUES (:u, :p, :e, :d, :r) RETURNING id",
        {
            "u": f"prof_{slug}",
            "p": hash_password("initialpw123"),
            "e": email,
            "d": f"Nick {slug}",
            "r": role,
        },
    )
    tokens = await _login(client, email, "initialpw123")
    return int(rows[0]["id"]), email, tokens


@pytest.mark.asyncio
async def test_user_updates_profile_and_password_without_old_password(client):
    uid, email1, tokens = await _mk_user(client)
    uid2, email2, _ = await _mk_user(client)
    headers = {"Authorization": f"Bearer {tokens['accessToken']}"}

    try:
        # Warm 30s user cache with GET /v1/me first
        me0 = await client.get("/v1/me", headers=headers)
        assert me0.status_code == 200
        assert me0.json()["email"] == email1

        # Reject invalid email & empty name
        assert (await client.patch("/v1/me", json={"email": "not-an-email"}, headers=headers)).status_code == 400
        assert (await client.patch("/v1/me", json={"displayName": "   "}, headers=headers)).status_code == 400

        # Reject duplicate email
        dup = await client.patch("/v1/me", json={"email": email2}, headers=headers)
        assert dup.status_code == 409

        # Update displayName and email (lowercased + trimmed); cache must invalidate immediately
        new_email = f"New-{uuid.uuid4().hex[:6]}@Example.com"
        upd = await client.patch(
            "/v1/me",
            json={"displayName": "Updated Nick", "email": f"  {new_email}  "},
            headers=headers,
        )
        assert upd.status_code == 200, upd.text
        assert upd.json()["displayName"] == "Updated Nick"
        assert upd.json()["email"] == new_email.lower()

        me1 = await client.get("/v1/me", headers=headers)
        assert me1.status_code == 200
        assert me1.json()["displayName"] == "Updated Nick"
        assert me1.json()["email"] == new_email.lower()

        # Change password without currentPassword
        short_pw = await client.put("/v1/me/password", json={"newPassword": "123"}, headers=headers)
        assert short_pw.status_code in (400, 422)

        ok_pw = await client.put(
            "/v1/me/password",
            json={"newPassword": "brandNewPass99"},
            headers=headers,
        )
        assert ok_pw.status_code == 204

        # Existing refresh token stays valid (session NOT revoked for self-service change)
        ref = await client.post("/v1/auth/refresh", json={"refreshToken": tokens["refreshToken"]})
        assert ref.status_code == 200

        # Old password rejected, new email + new password succeeds
        old_login = await client.post(
            "/v1/auth/login",
            json={"email": new_email.lower(), "password": "initialpw123"},
        )
        assert old_login.status_code == 401
        new_login = await client.post(
            "/v1/auth/login",
            json={"email": new_email.lower(), "password": "brandNewPass99"},
        )
        assert new_login.status_code == 200
    finally:
        await db.execute("DELETE FROM users WHERE id IN (:u1, :u2)", {"u1": uid, "u2": uid2})


@pytest.mark.asyncio
async def test_admin_edits_user_resets_password_and_revokes_sessions(client):
    uid, _, tokens = await _mk_user(client)
    uid2, email2, _ = await _mk_user(client)
    user_headers = {"Authorization": f"Bearer {tokens['accessToken']}"}
    admin_tokens = await _login(client, settings.seed_email, settings.seed_password)
    admin_headers = {"Authorization": f"Bearer {admin_tokens['accessToken']}"}

    try:
        # Non-admin blocked
        assert (
            await client.patch(f"/admin/api/users/{uid}", json={"displayName": "Hack"}, headers=user_headers)
        ).status_code == 403
        assert (
            await client.post(
                f"/admin/api/users/{uid}/password",
                json={"newPassword": "newpassword1"},
                headers=user_headers,
            )
        ).status_code == 403
        assert (
            await client.post(f"/admin/api/users/{uid}/sessions/revoke", headers=user_headers)
        ).status_code == 403

        # Duplicate email rejected
        assert (
            await client.patch(f"/admin/api/users/{uid}", json={"email": email2}, headers=admin_headers)
        ).status_code == 409

        # Admin edits email, displayName, role cleanly
        updated_email = f"adm-{uuid.uuid4().hex[:6]}@example.com"
        ed = await client.patch(
            f"/admin/api/users/{uid}",
            json={"email": updated_email, "displayName": "Admin Edited", "role": "admin"},
            headers=admin_headers,
        )
        assert ed.status_code == 200
        assert ed.json()["email"] == updated_email
        assert ed.json()["displayName"] == "Admin Edited"
        assert ed.json()["role"] == "admin"

        # Reset password revokes refresh sessions
        rst = await client.post(
            f"/admin/api/users/{uid}/password",
            json={"newPassword": "adminResetPass9"},
            headers=admin_headers,
        )
        assert rst.status_code == 200
        assert rst.json()["sessionsRevoked"] is True

        revoked_ref = await client.post("/v1/auth/refresh", json={"refreshToken": tokens["refreshToken"]})
        assert revoked_ref.status_code == 401

        # New session created on login, then explicitly revoked via /sessions/revoke
        fresh = await _login(client, updated_email, "adminResetPass9")
        rev = await client.post(f"/admin/api/users/{uid}/sessions/revoke", headers=admin_headers)
        assert rev.status_code == 200
        assert rev.json()["revoked"] >= 1
        assert (
            await client.post("/v1/auth/refresh", json={"refreshToken": fresh["refreshToken"]})
        ).status_code == 401
    finally:
        await db.execute("DELETE FROM users WHERE id IN (:u1, :u2)", {"u1": uid, "u2": uid2})
