"""Internal admin API (Bearer admin, not part of the public KWhale contract)."""

from __future__ import annotations

import io
import logging
import uuid
import zipfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile
from pydantic import BaseModel, Field

from ..auth import (
    change_user_password,
    create_invite,
    list_invites,
    list_users,
    require_admin,
    revoke_invite,
    revoke_user_sessions,
    update_user_profile,
)
from ..errors import ProblemError
from ..services import downloader, library, manual, quality, stream_service
from ..services import source_accounts as accounts
from ..services.rec import analytics as rec_analytics
from ..services.rec import llm as rec_llm
from ..services.source_accounts import SOURCE_SPECS

log = logging.getLogger("kwhale.admin")

router = APIRouter(prefix="/admin/api", tags=["admin"])
ext_router = APIRouter(prefix="/ext", tags=["ext"])


class ConnectRequest(BaseModel):
    fields: dict[str, str] = {}


class EnabledRequest(BaseModel):
    enabled: bool


class InviteRequest(BaseModel):
    days: int = 7


class AdminUserUpdateRequest(BaseModel):
    role: Literal["user", "admin"] | None = None
    email: str | None = None
    displayName: str | None = None


class AdminPasswordResetRequest(BaseModel):
    newPassword: str = Field(min_length=8, max_length=128)


class PriorityRequest(BaseModel):
    order: list[str]


class ProxySettingsRequest(BaseModel):
    enabled: bool = True
    defaultProxy: str = ""
    overrides: dict[str, str] = {}


class QualityIdsRequest(BaseModel):
    trackIds: list[int] = []


class QualityRedownloadRequest(QualityIdsRequest):
    connector: str | None = None
    externalId: str | None = None
    allowFallback: bool = True
    resetUnavailable: bool = False


class QualityBatchLimitRequest(BaseModel):
    limit: int = Field(default=500, ge=1, le=2000)


class QualityScanRequest(BaseModel):
    trackIds: list[int] | None = None
    all: bool = False
    force: bool = False
    limit: int | None = None


class EmbedCreateRequest(BaseModel):
    kind: Literal["track", "album", "artist"]
    entityId: int
    title: str | None = None
    theme: Literal["auto", "dark", "light"] = "auto"
    layout: Literal["auto", "compact", "full"] = "auto"
    allowedOrigins: list[str] | str = []
    edgeBaseUrl: str | None = None


class EmbedUpdateRequest(BaseModel):
    title: str | None = None
    theme: Literal["auto", "dark", "light"] | None = None
    layout: Literal["auto", "compact", "full"] | None = None
    allowedOrigins: list[str] | str | None = None
    edgeBaseUrl: str | None = None
    active: bool | None = None


class EmbedWarmRequest(BaseModel):
    force: bool = True


@router.get("/me")
async def me(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    return {
        "id": str(admin["id"]),
        "displayName": admin.get("display_name") or admin.get("username"),
        "email": admin.get("email"),
        "role": admin.get("role"),
    }


@router.get("/sources")
async def list_sources(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    return {"items": await accounts.admin_view()}


_VK_EXT_DIR = Path(__file__).resolve().parent.parent / "static" / "vk-helper-ext"


def _vk_extension_response(prefix: str, media_type: str, filename: str) -> Response:
    """Package the VK cookie/token helper extension as ZIP or Firefox XPI."""
    if not _VK_EXT_DIR.is_dir():
        raise ProblemError(404, "not_found", "VK helper extension files not found")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(_VK_EXT_DIR.iterdir()):
            if path.is_file():
                zf.write(path, arcname=f"{prefix}{path.name}")
    return Response(
        content=buf.getvalue(),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/sources/vk/extension.zip")
async def download_vk_extension(admin: dict = Depends(require_admin)) -> Response:
    """Package the unpacked MV3 VK cookie/token helper extension as a zip."""
    return _vk_extension_response("kwhale-vk-sync/", "application/zip", "kwhale-vk-sync.zip")


@router.get("/sources/vk/extension.xpi")
async def download_vk_extension_xpi(admin: dict = Depends(require_admin)) -> Response:
    """Package the Firefox-compatible root-level XPI for KWhale VK Sync."""
    return _vk_extension_response("", "application/x-xpinstall", "kwhale-vk-sync-firefox.xpi")


@ext_router.post("/sources/{name}/connect")
@router.post("/sources/{name}/connect")
async def connect_source(
    name: str, body: ConnectRequest, admin: dict = Depends(require_admin)
) -> dict[str, Any]:
    spec = SOURCE_SPECS.get(name)
    if spec is None:
        raise ProblemError(404, "not_found", f"unknown source {name}")
    if spec.get("auth") == "env":
        raise ProblemError(400, "validation_failed", f"{name} is configured through .env")
    fields = {k: (v or "").strip() for k, v in body.fields.items() if (v or "").strip()}
    required = list(spec.get("fields") or [])
    alt = list(spec.get("alt_fields") or [])
    opt = list(spec.get("optional_fields") or [])
    env_keys = list(spec.get("env_keys") or [])
    if required and not any(f in fields for f in required) and not (alt and any(f in fields for f in alt)):
        raise ProblemError(422, "validation_failed", f"missing fields: {'/'.join(required)}")
    if not required and opt and not fields and not env_keys:
        raise ProblemError(422, "validation_failed", f"missing fields: {'/'.join(opt)}")

    from ..connectors import get_connector

    conn = get_connector(name)
    if conn is None or not hasattr(conn, "connect"):
        raise ProblemError(501, "not_implemented", f"connector {name} has no connect flow")
    if not fields and env_keys:
        state = await conn.check_account()
    else:
        state = await conn.connect(fields)
    if not state.ok:
        raise ProblemError(422, "validation_failed", state.message or "connect failed")
    payload = {**fields, **state.payload_updates}
    await accounts.save_account(name, payload, profile=state.profile, status=state.status)
    log.info("source %s connected (%s)", name, state.profile.get("name", "?"))
    return {"ok": True, "status": state.status, "profile": state.profile}


@router.post("/sources/{name}/check")
async def check_source(name: str, admin: dict = Depends(require_admin)) -> dict[str, Any]:
    from ..connectors import get_connector

    conn = get_connector(name)
    if conn is None:
        raise ProblemError(404, "not_found", f"unknown source {name}")
    try:
        state = await conn.check_account()
    except NotImplementedError:
        avail = await conn.is_available()
        status = accounts.S_CONNECTED if avail else "disconnected"
        msg = "работает без учётной записи" if avail else "источник не настроен"
        return {"ok": avail, "status": status, "profile": {}, "message": msg}
    if state.payload_updates:
        await accounts.update_payload(name, state.payload_updates)
    await accounts.set_profile(name, profile=state.profile, status=state.status)
    return {"ok": state.ok, "status": state.status, "profile": state.profile, "message": state.message}


@router.post("/sources/{name}/enabled")
async def set_source_enabled(
    name: str, body: EnabledRequest, admin: dict = Depends(require_admin)
) -> dict[str, Any]:
    if name not in SOURCE_SPECS:
        raise ProblemError(404, "not_found", f"unknown source {name}")
    await accounts.set_enabled(name, body.enabled)
    return {"ok": True, "name": name, "enabled": body.enabled}


@router.delete("/sources/{name}")
async def disconnect_source(name: str, admin: dict = Depends(require_admin)) -> dict[str, Any]:
    if name not in SOURCE_SPECS:
        raise ProblemError(404, "not_found", f"unknown source {name}")
    await accounts.disconnect(name)
    return {"ok": True, "name": name}


@router.get("/metadata-priority")
async def get_metadata_priority(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    from .priority import priority_rows

    return {"items": await priority_rows()}


@router.put("/metadata-priority")
async def set_metadata_priority(
    body: PriorityRequest, admin: dict = Depends(require_admin)
) -> dict[str, Any]:
    from .priority import set_metadata_order

    try:
        order = await set_metadata_order(body.order)
    except ValueError as e:
        raise ProblemError(400, "validation_failed", str(e)) from e
    return {"items": [{"connector": n, "priority": (i + 1) * 10} for i, n in enumerate(order)]}


@router.get("/proxy")
async def get_proxy(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    from .. import httpcore

    return httpcore.get_proxy_settings()


@router.put("/proxy")
async def update_proxy(
    body: ProxySettingsRequest, admin: dict = Depends(require_admin)
) -> dict[str, Any]:
    from .. import httpcore

    return await httpcore.update_proxy_settings(
        enabled=body.enabled,
        default_proxy=body.defaultProxy,
        overrides=body.overrides,
    )


@router.get("/invites")
async def invites(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    return {"items": await list_invites()}


@router.post("/invites", status_code=201)
async def create_invite_endpoint(
    body: InviteRequest, admin: dict = Depends(require_admin)
) -> dict[str, Any]:
    return await create_invite(admin["id"], body.days)


@router.delete("/invites/{invite_id}", status_code=204)
async def revoke_invite_endpoint(invite_id: int, admin: dict = Depends(require_admin)) -> Response:
    if not await revoke_invite(invite_id):
        raise ProblemError(404, "not_found", "Invite not found or already used")
    return Response(status_code=204)


@router.get("/users")
async def users(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    return {"items": await list_users()}


@router.patch("/users/{user_id}")
async def update_user(
    user_id: int, body: AdminUserUpdateRequest, admin: dict = Depends(require_admin)
) -> dict[str, Any]:
    updated = await update_user_profile(
        user_id,
        display_name=body.displayName,
        email=body.email,
        role=body.role,
    )
    return {
        "ok": True,
        "id": str(updated["id"]),
        "email": updated.get("email"),
        "displayName": updated.get("display_name") or updated.get("username"),
        "role": updated.get("role") or "user",
    }


@router.post("/users/{user_id}/password")
async def reset_user_password(
    user_id: int, body: AdminPasswordResetRequest, admin: dict = Depends(require_admin)
) -> dict[str, Any]:
    await change_user_password(user_id, body.newPassword, revoke_refresh_tokens=True)
    return {"ok": True, "id": str(user_id), "sessionsRevoked": True}


@router.post("/users/{user_id}/sessions/revoke")
async def revoke_sessions_endpoint(
    user_id: int, admin: dict = Depends(require_admin)
) -> dict[str, Any]:
    revoked = await revoke_user_sessions(user_id)
    return {"ok": True, "id": str(user_id), "revoked": revoked}


@router.get("/status")
async def status(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    row = await _service_status("icm_keepalive")
    return {"icmKeepalive": row, "llm": rec_llm.llm_status()}


# ── Library audio quality ───────────────────────────────────────────────────


def _quality_ids(body: QualityIdsRequest) -> list[int]:
    return list(dict.fromkeys(int(v) for v in body.trackIds))[:500]


@router.get("/quality/overview")
async def quality_overview(
    days: int = Query(30, ge=0, le=3650),
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    return await quality.overview(days)


@router.get("/quality/tracks")
async def quality_tracks(
    days: int = Query(30, ge=0, le=3650),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    presence: Literal["local", "all", "missing", "failed", "pending"] = Query("local"),
    connector: str | None = Query(None, max_length=32),
    maxBitrate: int | None = Query(None, ge=0, le=10000),
    minBitrate: int | None = Query(None, ge=0, le=10000),
    lossless: bool | None = Query(None),
    codec: str | None = Query(None, max_length=32),
    tier: int | None = Query(None, ge=0, le=6),
    q: str | None = Query(None, max_length=200),
    played: bool | None = Query(None),
    downloaded: bool | None = Query(None),
    canUpgrade: bool | None = Query(None),
    corrupt: bool | None = Query(None),
    redownloadable: bool | None = Query(None),
    duplicates: bool | None = Query(None),
    sort: str = Query("worst"),
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    return await quality.list_tracks(
        days=days,
        limit=limit,
        offset=offset,
        presence=presence,
        connector=connector,
        max_bitrate=maxBitrate,
        min_bitrate=minBitrate,
        lossless=lossless,
        codec=codec,
        tier=tier,
        query=q,
        played=played,
        downloaded=downloaded,
        can_upgrade=canUpgrade,
        corrupt=corrupt,
        redownloadable=redownloadable,
        duplicates=duplicates,
        sort=sort,
    )


@router.get("/quality/scan")
async def quality_scan_status(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    return quality.scan_status()


@router.post("/quality/rescan")
async def quality_rescan(
    body: QualityScanRequest,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    ids = list(dict.fromkeys(int(v) for v in (body.trackIds or [])))[:500]
    if ids:
        result = await quality.scan(
            limit=body.limit,
            force=body.force,
            track_ids=ids,
        )
        return {"mode": "selected", **result}
    started = await quality.start_scan(force=body.force, limit=body.limit)
    return {"mode": "all", "started": started, **quality.scan_status()}


@router.post("/quality/redownload")
async def quality_redownload(
    body: QualityRedownloadRequest,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    return await quality.redownload(
        _quality_ids(body),
        connector=body.connector,
        external_id=body.externalId,
        allow_fallback=body.allowFallback,
        reset_unavailable=body.resetUnavailable,
    )


@router.post("/quality/reconcile")
async def quality_reconcile(
    body: QualityBatchLimitRequest | None = None,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    lim = body.limit if body else 500
    return await downloader.reconcile_missing(limit=min(lim, 1000))


@router.post("/quality/auto-upgrade")
async def quality_auto_upgrade(
    body: QualityBatchLimitRequest | None = None,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    lim = min(body.limit, 100) if body else 40
    return await quality.enqueue_auto_upgrades(limit=lim)


@router.post("/quality/delete")
async def quality_delete(
    body: QualityIdsRequest,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    return await quality.delete_local(_quality_ids(body))


_MAX_REPLACE_UPLOAD = 300 * 1024 * 1024


async def _replace_uploaded_track_audio(
    track_id: int,
    file: UploadFile,
    *,
    quarantine_reason: str,
) -> dict[str, Any]:
    if not file.filename:
        raise ProblemError(400, "validation_failed", "filename is required")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in manual._AUDIO_EXTS:
        raise ProblemError(400, "validation_failed", f"unsupported audio type: {suffix or 'none'}")

    dest_dir = library.staging_dir() / quarantine_reason / uuid.uuid4().hex[:12]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"replace{suffix}"
    total = 0
    try:
        with dest.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > _MAX_REPLACE_UPLOAD:
                    raise ProblemError(413, "upload_too_large", "file is larger than 300 MB")
                handle.write(chunk)
        mime = stream_service.mime_for_path(dest)
        return await library.replace_track_file(
            track_id, dest, mime, quarantine_reason=quarantine_reason, permanent=True
        )
    except ProblemError:
        dest.unlink(missing_ok=True)
        raise
    except ValueError as exc:
        dest.unlink(missing_ok=True)
        raise ProblemError(422, "validation_failed", str(exc)) from exc
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    finally:
        try:
            dest_dir.rmdir()
        except OSError:
            pass


@router.post("/quality/tracks/{track_id}/replace")
async def quality_replace_track(
    track_id: int,
    file: UploadFile = File(...),
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from .. import db

    track = await db.fetch_one("SELECT id FROM tracks WHERE id = :i", {"i": track_id})
    if not track:
        raise ProblemError(404, "not_found", "track not found")
    replaced = await _replace_uploaded_track_audio(
        track_id, file, quarantine_reason="quality"
    )
    return {"ok": True, "trackId": str(track_id), **replaced}


# ── Recommendations ────────────────────────────────────────────────────────


@router.get("/recommendations/overview")
async def recommendations_overview(
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    return await rec_analytics.overview()


@router.post("/recommendations/refresh")
async def recommendations_refresh(
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from ..services.rec.stats import refresh_stats

    await refresh_stats()
    return {"ok": True, "overview": await rec_analytics.overview()}


@router.post("/recommendations/weekly/run")
async def recommendations_weekly_run(
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from ..services import weekly_releases

    result = await weekly_releases.run(force=True)
    return {"ok": True, **result}


# ── Censorship review ──────────────────────────────────────────────────────


@router.get("/censorship")
async def list_censorship_reports(
    status: str = "pending",
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    """Tracks users sent for censorship review («Отправить на цензуру»)."""
    from .. import db

    rows = await db.fetch_all(
        """
        SELECT cr.id, cr.track_id, cr.reason, cr.comment, cr.position_ms,
               cr.status, cr.created_at, u.username, u.display_name, u.email,
               t.title, t.artists, t.album,
               EXISTS (
                   SELECT 1 FROM track_sources s
                   WHERE s.track_id = t.id AND s.connector = 'local' AND s.available
               ) AS has_local
        FROM censorship_reports cr
        JOIN users u ON u.id = cr.user_id
        JOIN tracks t ON t.id = cr.track_id
        WHERE (:s = 'all' OR cr.status = :s)
        ORDER BY (cr.status = 'pending') DESC, cr.created_at DESC
        LIMIT 200
        """,
        {"s": status},
    )
    pending_row = await db.fetch_one(
        "SELECT COUNT(*) AS n FROM censorship_reports WHERE status = 'pending'"
    )
    return {
        "pendingCount": int((pending_row or {}).get("n") or 0),
        "items": [
            {
                "id": r["id"],
                "trackId": r["track_id"],
                "title": r["title"],
                "artists": list(r.get("artists") or []),
                "album": r.get("album"),
                "hasLocal": bool(r.get("has_local")),
                "reason": r["reason"],
                "comment": r["comment"],
                "positionMs": r["position_ms"],
                "status": r["status"],
                "user": r.get("display_name") or r.get("email") or r["username"],
                "createdAt": r["created_at"].isoformat() if r.get("created_at") else None,
            }
            for r in rows
        ],
    }


class CensorshipResolveRequest(BaseModel):
    status: str = "resolved"


@router.post("/censorship/{report_id}/resolve")
async def resolve_censorship_report(
    report_id: int,
    body: CensorshipResolveRequest,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from .. import db

    allowed = {"resolved", "rejected", "pending"}
    new_status = body.status if body.status in allowed else "resolved"
    rows = await db.execute_returning(
        "UPDATE censorship_reports SET status = :s, updated_at = NOW() "
        "WHERE id = :i RETURNING id, track_id, status",
        {"s": new_status, "i": report_id},
    )
    if not rows:
        raise ProblemError(404, "not_found", "report not found")
    return {
        "id": rows[0]["id"],
        "trackId": rows[0]["track_id"],
        "status": rows[0]["status"],
    }


@router.post("/censorship/{report_id}/replace")
async def replace_censored_track(
    report_id: int,
    file: UploadFile = File(...),
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from .. import db

    report = await db.fetch_one(
        "SELECT id, track_id FROM censorship_reports WHERE id = :i",
        {"i": report_id},
    )
    if not report:
        raise ProblemError(404, "not_found", "report not found")
    track_id = int(report["track_id"])
    replaced = await _replace_uploaded_track_audio(
        track_id, file, quarantine_reason="censorship"
    )
    await db.execute(
        """
        UPDATE censorship_reports
        SET status = 'resolved', updated_at = NOW()
        WHERE track_id = :t AND status = 'pending'
        """,
        {"t": track_id},
    )
    return {
        "ok": True,
        "id": report_id,
        "trackId": track_id,
        "status": "resolved",
        **replaced,
    }


async def _service_status(name: str) -> dict[str, Any] | None:
    from .. import db

    row = await db.fetch_one("SELECT * FROM service_status WHERE name = :n", {"n": name})
    if not row:
        return None
    return {
        "name": row["name"],
        "status": row["status"],
        "message": row.get("message"),
        "updatedAt": row["updated_at"].isoformat() if row.get("updated_at") else None,
    }


# ── App releases (in-app updater) ──────────────────────────────────────────
# Parity input #1: upload the APK through the admin API. Input #2 is a manual
# scp into data/app-releases/inbox/ (see services/releases.py) — both feed the
# same /v1/app-release/latest endpoint.


@router.get("/app-releases")
async def list_app_releases(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    from ..services import releases

    return {"items": await releases.list_releases()}


@router.post("/app-releases", status_code=201)
async def upload_app_release(
    request: Request,
    versionCode: int = Query(...),
    versionName: str = Query(...),
    notes: str | None = Query(None),
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    """Upload a client APK. Body = raw APK bytes (curl --data-binary @app.apk)."""
    from ..services import releases

    data = await request.body()
    if not data:
        raise ProblemError(400, "validation_failed", "empty APK body")
    return await releases.store_release(data, versionCode, versionName, notes)


# ── External embed cards (Yandex-style iframe integrations) ──────────────────


@router.get("/embeds/config")
async def get_embed_config(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    from ..config import settings

    return {"edgeBaseUrl": settings.embed_edge_base_url}


@router.get("/embeds/search")
async def search_embed_entities(
    kind: Literal["track", "album", "artist"] = Query("track"),
    q: str = Query("", max_length=200),
    limit: int = Query(20, ge=1, le=50),
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from ..services import embed_service

    return {"items": await embed_service.search_entities_for_embed(kind, q, limit)}


@router.get("/embeds")
async def list_embeds(admin: dict = Depends(require_admin)) -> dict[str, Any]:
    from ..services import embed_service

    return {"items": await embed_service.list_widgets_admin()}


@router.post("/embeds", status_code=201)
async def create_embed(
    body: EmbedCreateRequest,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from ..services import embed_service

    item = await embed_service.create_widget(
        kind=body.kind,
        entity_id=body.entityId,
        admin_user_id=admin["id"],
        title_override=body.title,
        theme=body.theme,
        layout=body.layout,
        allowed_origins=body.allowedOrigins,
        edge_base_url=body.edgeBaseUrl,
    )
    return {"item": item}


@router.get("/embeds/{widget_id}")
async def get_embed(
    widget_id: str,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from ..services import embed_service

    return {"item": await embed_service.get_widget_admin(widget_id)}


@router.patch("/embeds/{widget_id}")
async def update_embed(
    widget_id: str,
    body: EmbedUpdateRequest,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from ..services import embed_service

    item = await embed_service.update_widget(
        widget_id,
        title=body.title,
        theme=body.theme,
        layout=body.layout,
        allowed_origins=body.allowedOrigins,
        edge_base_url=body.edgeBaseUrl,
        active=body.active,
    )
    return {"item": item}


@router.post("/embeds/{widget_id}/warm")
async def warm_embed(
    widget_id: str,
    body: EmbedWarmRequest | None = None,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from ..services import embed_service

    force = body.force if body is not None else True
    return {"item": await embed_service.trigger_widget_warm(widget_id, force=force)}


@router.delete("/embeds/{widget_id}", status_code=204)
async def delete_embed(
    widget_id: str,
    admin: dict = Depends(require_admin),
) -> Response:
    from ..services import embed_service

    if not await embed_service.delete_widget(widget_id):
        raise ProblemError(404, "not_found", "Интеграция не найдена")
    return Response(status_code=204)


# ── Replacement layer (uncensored, quality_scan, wrong_version, Soulseek) ────


class ReplacementApproveRequest(BaseModel):
    candidateId: int | None = None


class SoulseekDiagSearchRequest(BaseModel):
    query: str


class SoulseekHealRequest(BaseModel):
    forceHard: bool = False


def _iso_opt(val: Any) -> str | None:
    return val.isoformat() if val is not None and hasattr(val, "isoformat") else None


@router.get("/replacements/jobs")
async def list_replacement_jobs(
    state: str | None = None,
    kind: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from .. import db

    clauses = ["1=1"]
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if state:
        clauses.append("j.state = :state")
        params["state"] = state
    if kind == "wrong_version":
        clauses.append("j.kind IN ('wrong_version', 'bad_quality')")
    elif kind:
        clauses.append("j.kind = :kind")
        params["kind"] = kind
    where_sql = " AND ".join(clauses)
    rows = await db.fetch_all(
        f"""
        SELECT j.*, t.title, t.artists, t.album
        FROM replacement_jobs j
        JOIN tracks t ON t.id = j.track_id
        WHERE {where_sql}
        ORDER BY (j.state = 'review') DESC, (j.state = 'applied') DESC, j.updated_at DESC, j.id DESC
        LIMIT :limit OFFSET :offset
        """,
        params,
    )
    items_out = []
    for r in rows:
        m_rep = ((r.get("metrics") or {}).get("report") or {})
        summ = m_rep.get("summary") or {}
        items_out.append({
            "id": int(r["id"]),
            "trackId": int(r["track_id"]),
            "reportId": int(r["report_id"]) if r.get("report_id") is not None else None,
            "title": r.get("title"),
            "artists": list(r.get("artists") or []),
            "album": r.get("album"),
            "kind": r["kind"],
            "state": r["state"],
            "priority": int(r["priority"]),
            "batchNo": int(r["batch_no"]),
            "shadow": bool(r["shadow"]),
            "branch": m_rep.get("branch"),
            "autoApplied": bool(summ.get("auto_applied")) or bool(m_rep.get("night_quality_auto_applied")),
            "summaryReason": summ.get("reason") or summ.get("review_reason"),
            "soulseekWaiting": bool(m_rep.get("soulseek_wait")) and r["state"] == "queued",
            "tokensTotal": int(r.get("tokens_total") or 0),
            "costUsd": float(r.get("cost_usd") or 0.0),
            "appliedCandidateId": (
                int(r["applied_candidate_id"])
                if r.get("applied_candidate_id") is not None
                else None
            ),
            "appliedVersionId": (
                int(r["applied_version_id"])
                if r.get("applied_version_id") is not None
                else None
            ),
            "error": r.get("error"),
            "createdAt": _iso_opt(r.get("created_at")),
            "updatedAt": _iso_opt(r.get("updated_at")),
            "finishedAt": _iso_opt(r.get("finished_at")),
        })
    return {"items": items_out}


@router.get("/replacements/jobs/{job_id}")
async def get_replacement_job_detail(
    job_id: int,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from .. import db

    j = await db.fetch_one(
        """
        SELECT j.*, t.title, t.artists, t.album, t.duration_sec, t.isrc
        FROM replacement_jobs j
        JOIN tracks t ON t.id = j.track_id
        WHERE j.id = :id
        """,
        {"id": job_id},
    )
    if not j:
        raise ProblemError(404, "not_found", "replacement job not found")
    cands = await db.fetch_all(
        "SELECT * FROM replacement_candidates WHERE job_id = :id ORDER BY batch_no, id",
        {"id": job_id},
    )
    pairs = await db.fetch_all(
        "SELECT * FROM replacement_pairs WHERE job_id = :id ORDER BY id",
        {"id": job_id},
    )
    decs = await db.fetch_all(
        "SELECT * FROM replacement_decisions WHERE job_id = :id ORDER BY id",
        {"id": job_id},
    )
    vers = await db.fetch_all(
        "SELECT * FROM track_versions WHERE track_id = :t ORDER BY created_at DESC LIMIT 20",
        {"t": int(j["track_id"])},
    )
    cands_out = []
    for c in cands:
        probe = dict(c.get("probe") or {})
        la = probe.get("lossless") or {}
        origin = dict(c.get("origin") or {})
        cands_out.append({
            "id": int(c["id"]),
            "batchNo": int(c["batch_no"]),
            "source": c["source"],
            "externalRef": c["external_ref"],
            "title": c.get("title"),
            "artists": list(c.get("artists") or []),
            "durationSec": c.get("duration_sec"),
            "bitrateKbps": c.get("bitrate_kbps"),
            "codec": probe.get("ffprobe_codec") or la.get("codec"),
            "ext": c.get("ext"),
            "fallbackPeers": c.get("fallback_peers") or [],
            "priorityScore": origin.get("priority_score"),
            "peerGroupSize": origin.get("peer_group_size"),
            "queryUsed": origin.get("query"),
            "pairMedianCos": probe.get("pair_median_cos"),
            "bassMed": probe.get("bass_med"),
            "wvBranch": probe.get("wv_branch"),
            "tailRmsDb": probe.get("tail_5s_rms_db"),
            "losslessReason": la.get("reason"),
            "sha256": c.get("sha256"),
            "bytes": c.get("bytes"),
            "losslessVerdict": c.get("lossless_verdict"),
            "cutoffHz": c.get("cutoff_hz"),
            "cliffDbPerKhz": c.get("cliff_db_per_khz"),
            "hdEnergyRatio": c.get("hd_energy_ratio"),
            "flacMd5Ok": c.get("flac_md5_ok"),
            "downloadStatus": c.get("download_status"),
            "rejectReason": c.get("reject_reason"),
        })
    return {
        "job": {
            "id": int(j["id"]),
            "trackId": int(j["track_id"]),
            "reportId": int(j["report_id"]) if j.get("report_id") is not None else None,
            "title": j.get("title"),
            "artists": list(j.get("artists") or []),
            "album": j.get("album"),
            "durationSec": j.get("duration_sec"),
            "isrc": j.get("isrc"),
            "kind": j["kind"],
            "state": j["state"],
            "batchNo": int(j["batch_no"]),
            "shadow": bool(j["shadow"]),
            "tokensTotal": int(j.get("tokens_total") or 0),
            "costUsd": float(j.get("cost_usd") or 0.0),
            "metrics": j.get("metrics") or {},
            "evidence": j.get("evidence") or {},
            "appliedCandidateId": (
                int(j["applied_candidate_id"])
                if j.get("applied_candidate_id") is not None
                else None
            ),
            "appliedVersionId": (
                int(j["applied_version_id"])
                if j.get("applied_version_id") is not None
                else None
            ),
            "error": j.get("error"),
            "createdAt": _iso_opt(j.get("created_at")),
            "updatedAt": _iso_opt(j.get("updated_at")),
            "startedAt": _iso_opt(j.get("started_at")),
            "finishedAt": _iso_opt(j.get("finished_at")),
        },
        "candidates": cands_out,
        "pairs": [
            {
                "id": int(p["id"]),
                "candidateId": int(p["candidate_id"]),
                "pass": p["pass"],
                "paramsVersion": p["params_version"],
                "analysisStatus": p["analysis_status"],
                "lagSec": p.get("lag_sec"),
                "tempoDriftSec": p.get("tempo_drift_sec"),
                "globalCorr": p.get("global_corr"),
                "profile": p.get("profile") or {},
                "hasOverview": bool(p.get("overview_path")),
                "hasZoom": bool(p.get("zoom_path")),
            }
            for p in pairs
        ],
        "decisions": [
            {
                "id": int(d["id"]),
                "batchNo": int(d["batch_no"]),
                "stage": d["stage"],
                "bestCandidateId": (
                    int(d["best_candidate_id"])
                    if d.get("best_candidate_id") is not None
                    else None
                ),
                "verdict": d["verdict"],
                "confidence": d.get("confidence"),
                "events": d.get("events") or [],
                "reason": d.get("reason"),
                "model": d.get("model"),
                "tokens": d.get("tokens") or {},
                "costUsd": float(d.get("cost_usd") or 0.0),
                "elapsedS": d.get("elapsed_s"),
                "createdAt": _iso_opt(d.get("created_at")),
            }
            for d in decs
        ],
        "versions": [
            {
                "id": int(v["id"]),
                "codec": v.get("codec"),
                "bitrateKbps": v.get("bitrate_kbps"),
                "durationSec": v.get("duration_sec"),
                "reason": v["reason"],
                "hasFile": bool(v.get("file_path")),
                "createdAt": _iso_opt(v.get("created_at")),
                "rolledBackAt": _iso_opt(v.get("rolled_back_at")),
            }
            for v in vers
        ],
    }


@router.get("/replacements/jobs/{job_id}/image/{pair_id}/{kind}")
async def get_replacement_pair_image(
    job_id: int,
    pair_id: int,
    kind: Literal["overview", "zoom"],
    admin: dict = Depends(require_admin),
) -> Response:
    from pathlib import Path

    from fastapi.responses import FileResponse

    from .. import db
    from ..config import settings

    row = await db.fetch_one(
        "SELECT overview_path, zoom_path FROM replacement_pairs WHERE id = :pid AND job_id = :jid",
        {"pid": pair_id, "jid": job_id},
    )
    if not row:
        raise ProblemError(404, "not_found", "pair not found")
    raw_path = row.get("overview_path" if kind == "overview" else "zoom_path")
    if not raw_path:
        raise ProblemError(404, "not_found", "image not available")
    target = Path(str(raw_path)).resolve()
    cache_root = settings.replacement_cache_dir.resolve()
    if not target.is_relative_to(cache_root) or not target.is_file():
        raise ProblemError(404, "not_found", "image file missing or outside cache dir")
    return FileResponse(target, media_type="image/png")


@router.post("/replacements/jobs/{job_id}/approve")
async def approve_replacement_job(
    job_id: int,
    body: ReplacementApproveRequest | None = None,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from .. import db

    job = await db.fetch_one("SELECT * FROM replacement_jobs WHERE id = :id", {"id": job_id})
    if not job:
        raise ProblemError(404, "not_found", "replacement job not found")
    cid = (body.candidateId if body and body.candidateId else None) or job.get("applied_candidate_id")
    if not cid:
        raise ProblemError(400, "validation_failed", "candidateId is required")
    cand = await db.fetch_one(
        "SELECT id, download_status FROM replacement_candidates WHERE id = :cid AND job_id = :jid",
        {"cid": int(cid), "jid": job_id},
    )
    if not cand or cand.get("download_status") != "ok":
        raise ProblemError(400, "validation_failed", "candidate not available for applying")
    await db.execute(
        """
        UPDATE replacement_jobs
        SET state = 'applying',
            applied_candidate_id = :cid,
            shadow = FALSE,
            error = NULL,
            finished_at = NULL,
            updated_at = NOW()
        WHERE id = :id
        """,
        {"cid": int(cid), "id": job_id},
    )
    return {"ok": True, "id": job_id, "state": "applying", "candidateId": int(cid)}


@router.post("/replacements/jobs/{job_id}/reject")
async def reject_replacement_job(
    job_id: int,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from .. import db

    rows = await db.execute_returning(
        """
        UPDATE replacement_jobs
        SET state = 'not_found', finished_at = NOW(), updated_at = NOW()
        WHERE id = :id
        RETURNING id, state
        """,
        {"id": job_id},
    )
    if not rows:
        raise ProblemError(404, "not_found", "replacement job not found")
    return {"ok": True, "id": job_id, "state": rows[0]["state"]}


@router.post("/replacements/jobs/{job_id}/retry")
async def retry_replacement_job(
    job_id: int,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from .. import db

    rows = await db.execute_returning(
        """
        UPDATE replacement_jobs
        SET state = 'queued',
            run_after = NOW(),
            batch_no = 0,
            error = NULL,
            finished_at = NULL,
            updated_at = NOW()
        WHERE id = :id
        RETURNING id, state
        """,
        {"id": job_id},
    )
    if not rows:
        raise ProblemError(404, "not_found", "replacement job not found")
    return {"ok": True, "id": job_id, "state": rows[0]["state"]}


@router.post("/replacements/versions/{version_id}/rollback")
async def rollback_replacement_version(
    version_id: int,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from ..services import library

    try:
        return await library.rollback_track_version(version_id, rebuild_transcodes=True)
    except ValueError as exc:
        raise ProblemError(400, "validation_failed", str(exc)) from exc


@router.post("/soulseek/search")
async def diag_soulseek_search(
    body: SoulseekDiagSearchRequest,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from ..services.replacement.connectors_v3 import SoulseekAdapter

    q = body.query.strip()
    if not q:
        raise ProblemError(400, "validation_failed", "empty query")
    client = SoulseekAdapter(min_search_interval_s=0.0)
    try:
        if not client.configured():
            raise ProblemError(503, "service_unavailable", "SLSKD_URL is not configured")
        res = await client.search(q, timeout_s=15.0, limit=100)
        items = [
            {
                "username": it["username"], "filename": it["filename"], "ext": it["ext"],
                "bitrate_kbps": it.get("bitrate_kbps"), "length_sec": it.get("length_sec"),
                "has_free_upload_slot": it.get("has_free_upload_slot"), "queue_length": it.get("queue_length"),
            }
            for it in res.items
        ]
        return {"query": q, "status": res.status, "error": res.error, "count": len(items), "items": items[:50]}
    finally:
        await client.aclose()


@router.post("/soulseek/heal")
async def heal_soulseek(
    body: SoulseekHealRequest | None = None,
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from ..services.replacement.connectors_v3 import SoulseekAdapter

    client = SoulseekAdapter(min_search_interval_s=0.0)
    try:
        res = await client.heal_now(force_hard=bool(body and body.forceHard))
        return res
    finally:
        await client.aclose()


@router.get("/replacements/metrics")
async def get_replacement_metrics(
    admin: dict = Depends(require_admin),
) -> dict[str, Any]:
    from .. import db
    from ..config import settings

    state_rows = await db.fetch_all(
        "SELECT state, COUNT(*) AS n FROM replacement_jobs GROUP BY state"
    )
    src_rows = await db.fetch_all(
        """
        SELECT c.source, COUNT(*) AS n
        FROM replacement_jobs j
        JOIN replacement_candidates c ON c.id = j.applied_candidate_id
        WHERE j.state = 'applied'
        GROUP BY c.source
        """
    )
    agg = await db.fetch_one(
        """
        SELECT COALESCE(SUM(cost_usd), 0) AS total_cost,
               COALESCE(AVG(cost_usd) FILTER (WHERE tokens_total > 0), 0) AS avg_cost,
               COALESCE(SUM(tokens_total), 0) AS total_tokens
        FROM replacement_jobs
        """
    )
    rb_row = await db.fetch_one(
        "SELECT COUNT(*) AS n FROM track_versions WHERE rolled_back_at IS NOT NULL"
    )
    return {
        "mode": settings.replacement_mode,
        "mlEnabled": settings.replacement_ml_enabled,
        "nightEnabled": settings.replacement_night_enabled,
        "byState": {r["state"]: int(r["n"]) for r in state_rows},
        "appliedBySource": {r["source"]: int(r["n"]) for r in src_rows},
        "totalCostUsd": float((agg or {}).get("total_cost") or 0.0),
        "avgCostUsd": float((agg or {}).get("avg_cost") or 0.0),
        "totalTokens": int((agg or {}).get("total_tokens") or 0),
        "rollbacks": int((rb_row or {}).get("n") or 0),
        "services": {
            "slskd": await _service_status("slskd"),
            "replacement_worker": await _service_status("replacement_worker"),
        },
    }
