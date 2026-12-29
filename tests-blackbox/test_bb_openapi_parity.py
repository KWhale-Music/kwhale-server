"""Black-box OpenAPI contract alignment check against `kwhale-android/api/openapi.yaml`."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

OPENAPI_PATH = Path(__file__).resolve().parent.parent.parent / "kwhale-android" / "api" / "openapi.yaml"


def test_openapi_core_routes_and_wire_shape(http, admin_headers):
    if not OPENAPI_PATH.is_file():
        pytest.skip("kwhale-android/api/openapi.yaml not present in this checkout")

    spec = yaml.safe_load(OPENAPI_PATH.read_text(encoding="utf-8"))
    paths = spec["paths"]
    assert "/health" in paths
    assert "/config" in paths
    assert "/auth/login" in paths
    assert "/library/tracks" in paths
    assert "/tracks/{trackId}/stream" in paths
    assert "/tracks/{trackId}/stream/{quality}" in paths

    # Check live responses conform to camelCase + string IDs + RFC 7807.
    me = http.get("/v1/me", headers=admin_headers)
    assert me.status_code == 200
    me_body = me.json()
    assert isinstance(me_body["id"], str)
    assert "displayName" in me_body
    assert "display_name" not in me_body

    unauth = http.get("/v1/me")
    assert unauth.status_code == 401
    assert unauth.headers["content-type"].startswith("application/problem+json")
    for k in ("type", "title", "status", "detail", "code"):
        assert k in unauth.json()
