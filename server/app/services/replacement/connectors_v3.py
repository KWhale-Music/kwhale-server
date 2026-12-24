"""Strict source adapters for the deterministic replacement pipeline (v3).

Contract rules (independent of verification/ML):
  * connectors never decide censorship or filter by bitrate/version heuristics;
  * ``search`` never turns infrastructure failure into ``status='ok', items=[]``;
  * ``health`` and ``download`` return structured statuses with machine-readable reasons;
  * Soulseek uses one global search scheduler inside the process and actively heals
    the daemon (reconnect watchdog via ``PUT /server``, hard restart via session JWT).
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import logging
import os
import re
import shutil
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import httpx

from ...config import settings
from ...connectors import get_connector
from ..soulseek_client import locate_local_file
from .media_utils import ffprobe_info, sha256_file

log = logging.getLogger("kwhale.replacement.connectors_v3")

AUDIO_EXTS = frozenset({"flac", "mp3", "m4a", "aac", "wav", "ogg", "opus", "alac", "aiff", "wma", "ape"})
_TERMINAL_TRANSFER_TOKENS = ("Errored", "Cancelled", "Failed", "TimedOut", "Rejected", "Aborted")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _peer_sort_key(p: dict[str, Any]) -> tuple[int, int, float]:
    free = 0 if p.get("has_free_upload_slot") else 1
    ql = p.get("queue_length")
    qn = int(ql) if isinstance(ql, (int, float)) and ql >= 0 else 999999
    sp = float(p.get("upload_speed") or 0.0)
    return (free, qn, -sp)


@dataclass
class SourceHealth:
    status: str  # "ok" | "offline" | "unreachable" | "auth_error" | "disabled"
    logged_in: bool = False
    reason: str = ""
    latency_ms: int = 0
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchOutcome:
    status: str  # "ok" | "timeout" | "rate_limited" | "offline" | "auth_error" | "error"
    items: list[dict[str, Any]] = field(default_factory=list)
    raw_count: int = 0
    complete: bool = False
    error: str | None = None
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "returned_items": len(self.items),
            "raw_count": self.raw_count,
            "complete": self.complete,
            "error": self.error,
            "elapsed_s": round(self.elapsed_s, 3),
        }


@dataclass
class DownloadOutcome:
    status: str  # "ok" | "failed"
    path: str | None = None
    sha256: str | None = None
    size_bytes: int = 0
    duration_sec: float | None = None
    bitrate_kbps: int | None = None
    codec: str | None = None
    ext: str | None = None
    error: str | None = None
    tried_peers: int = 0
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["elapsed_s"] = round(self.elapsed_s, 3)
        return d


class SourceAdapter(Protocol):
    name: str
    kind: str  # "p2p" | "http_stream"

    async def health(self) -> SourceHealth: ...
    async def search(self, query: str, limit: int = 500) -> SearchOutcome: ...
    async def download(
        self, cand: dict[str, Any], dest_dir: Path, budget_s: float = 180.0
    ) -> DownloadOutcome: ...


# ══════════════════════════════════════════════════════════════════════════════
# Soulseek
# ══════════════════════════════════════════════════════════════════════════════

# Process-wide search serialization: slskd allows only one concurrent POST /searches.
_SLSK_SEARCH_LOCK = asyncio.Lock()
_SLSK_LAST_SEARCH_TS = [0.0]


def _parse_slsk_web_creds(config_path: str) -> tuple[str | None, str | None]:
    env_u = os.environ.get("SLSKD_WEB_USERNAME") or None
    env_p = os.environ.get("SLSKD_WEB_PASSWORD") or None
    if env_u and env_p:
        return env_u, env_p
    p = Path(config_path) if config_path else None
    if not p or not p.is_file():
        return env_u, env_p
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError:
        return env_u, env_p
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(raw) or {}
        auth = ((data.get("web") or {}).get("authentication") or {})
        u = env_u or auth.get("username")
        pwd = env_p or auth.get("password")
        return (str(u) if u else None), (str(pwd) if pwd else None)
    except Exception:  # noqa: BLE001 — stdlib fallback for simple nested mapping
        pass
    lines = raw.splitlines()
    in_web = in_auth = False
    u = pwd = None
    for line in lines:
        if not line.strip() or line.strip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        key_val = line.strip().split(":", 1)
        key = key_val[0].strip()
        val = key_val[1].strip().strip("'\"") if len(key_val) > 1 else ""
        if indent == 0:
            in_web = key == "web"
            in_auth = False
            continue
        if in_web and indent <= 4:
            if key == "authentication":
                in_auth = True
            elif in_auth and indent <= 4:
                in_auth = False
        if in_web and in_auth:
            if key == "username" and val:
                u = val
            elif key == "password" and val:
                pwd = val
    return env_u or u, env_p or pwd


class SoulseekAdapter:
    """Soulseek adapter over slskd HTTP API with active self-healing supervisor."""

    name = "soulseek"
    kind = "p2p"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        downloads_dir: Path | None = None,
        http_client: httpx.AsyncClient | None = None,
        min_search_interval_s: float | None = None,
    ) -> None:
        self.base_url = (base_url if base_url is not None else settings.slskd_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.slskd_api_key
        self.downloads_dir = (
            Path(downloads_dir) if downloads_dir is not None else Path(settings.slskd_downloads_dir)
        )
        self.min_search_interval_s = (
            float(min_search_interval_s)
            if min_search_interval_s is not None
            else float(settings.slsk_search_interval_s)
        )
        self._owns_client = http_client is None
        self._client = http_client
        self.events: collections.deque[dict[str, Any]] = collections.deque(maxlen=200)
        self.heal_counters = {"put_server": 0, "hard_restart": 0, "failed_heals": 0}
        self._unhealthy_since: float | None = None
        # Sentinel far in the past so monotonic uptime (e.g. freshly booted host < 240 s)
        # is never mistaken for an active cooldown since last heal.
        self._last_put_server_mono = -1e9
        self._last_hard_restart_mono = -1e9
        self._last_clear_completed_mono = 0.0
        self._health_cache: tuple[float, SourceHealth] | None = None
        self._heal_lock = asyncio.Lock()

    def configured(self) -> bool:
        return bool(self.base_url)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0))
        return self._client

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        h = dict(extra or {})
        if self.api_key:
            h["X-API-Key"] = self.api_key
        return h

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def _record_event(self, action: str, detail: str) -> None:
        self.events.append({"at": _now_iso(), "action": action, "detail": detail[:300]})

    async def _req(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        timeout: float = 15.0,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, Any]:
        client = self._get_client()
        url = f"{self.base_url}{path}"
        resp = await client.request(
            method, url, headers=self._headers(extra_headers), json=json_body, timeout=timeout
        )
        data: Any = None
        if resp.content:
            try:
                data = resp.json()
            except ValueError:
                data = resp.text[:300]
        return resp.status_code, data

    async def _server_state(self) -> tuple[str, dict[str, Any], int]:
        """Return (reachability, server_dict, latency_ms): reachability ok|unreachable.

        Note: on slskd 0.26.2 `GET /server` carries a class-level AdministratorOnly role
        attribute, so readwrite API keys receive 403 there while `GET /application` returns
        200 with the full `server` snapshot. Fall back cleanly on both 403 and 404.
        """
        t0 = time.monotonic()
        try:
            code, data = await self._req("GET", "/server", timeout=10.0)
        except Exception as exc:  # noqa: BLE001
            return "unreachable", {"error": f"{type(exc).__name__}: {exc}"}, int((time.monotonic() - t0) * 1000)
        lat = int((time.monotonic() - t0) * 1000)
        if code in (403, 404):
            try:
                code2, data2 = await self._req("GET", "/application", timeout=10.0)
                if code2 == 200 and isinstance(data2, dict):
                    return "ok", (data2.get("server") or {}), lat
            except Exception:  # noqa: BLE001
                pass
            return "unreachable", {"http_status": code}, lat
        if code >= 400 or not isinstance(data, dict):
            return "unreachable", {"http_status": code}, lat
        return "ok", data, lat

    async def health(self, use_cache: bool = False) -> SourceHealth:
        if not self.configured():
            return SourceHealth(status="disabled", reason="SLSKD_URL not configured")
        now = time.monotonic()
        if use_cache and self._health_cache and now - self._health_cache[0] < 5.0:
            return self._health_cache[1]
        reach, srv, lat = await self._server_state()
        if reach != "ok":
            h = SourceHealth(
                status="unreachable", logged_in=False, reason=str(srv.get("error") or srv.get("http_status")), latency_ms=lat
            )
        else:
            logged = bool(srv.get("isLoggedIn"))
            connected = bool(srv.get("isConnected", logged))
            transitioning = bool(srv.get("isTransitioning"))
            st_str = str(srv.get("state") or "")
            if logged and connected and not transitioning:
                h = SourceHealth(status="ok", logged_in=True, latency_ms=lat, detail={"state": st_str})
            else:
                reason = f"state={st_str or 'unknown'}"
                h = SourceHealth(
                    status="offline", logged_in=logged, reason=reason, latency_ms=lat,
                    detail={"isTransitioning": transitioning, "isConnected": connected, "state": st_str},
                )
        self._health_cache = (now, h)
        return h

    async def _put_server_reconnect(self) -> tuple[bool, str]:
        try:
            code, _ = await self._req("PUT", "/server", timeout=15.0)
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"
        if 200 <= code < 300:
            return True, f"http_{code}"
        if code == 403:
            # slskd 0.26.2 has AdministratorOnly on ServerController: retry with session JWT
            u, pwd = _parse_slsk_web_creds(settings.slsk_config_path)
            if u and pwd:
                try:
                    sc, sd = await self._req("POST", "/session", json_body={"username": u, "password": pwd}, timeout=15.0)
                    if sc == 200 and isinstance(sd, dict) and sd.get("token"):
                        c2, _ = await self._req(
                            "PUT", "/server", timeout=15.0, extra_headers={"Authorization": f"Bearer {sd['token']}"}
                        )
                        if 200 <= c2 < 300:
                            return True, f"jwt_http_{c2}"
                        return False, f"jwt_http_{c2}"
                except Exception as exc:  # noqa: BLE001
                    return False, f"jwt_exc:{type(exc).__name__}"
        return False, f"http_{code}"

    async def _hard_restart(self) -> tuple[bool, str]:
        u, pwd = _parse_slsk_web_creds(settings.slsk_config_path)
        if not u or not pwd:
            return False, "slsk_web_credentials_missing"
        try:
            code, data = await self._req(
                "POST", "/session", json_body={"username": u, "password": pwd}, timeout=15.0
            )
        except Exception as exc:  # noqa: BLE001
            return False, f"session_exc:{type(exc).__name__}"
        if code != 200 or not isinstance(data, dict) or not data.get("token"):
            return False, f"session_http_{code}"
        token = str(data["token"])
        auth = {"Authorization": f"Bearer {token}"}
        try:
            # Clean process shutdown -> Docker restart: unless-stopped brings up a fresh daemon
            code2, _ = await self._req("DELETE", "/application", timeout=15.0, extra_headers=auth)
            if code2 in (200, 202, 204):
                return True, "delete_application_shutdown"
            code3, _ = await self._req("PUT", "/application", timeout=15.0, extra_headers=auth)
            if 200 <= code3 < 300:
                return True, "put_application_restart"
            return False, f"restart_http_{code2}_{code3}"
        except Exception as exc:  # noqa: BLE001
            return False, f"restart_exc:{type(exc).__name__}"

    async def supervisor_tick(self, write_status: bool = True) -> dict[str, Any]:
        """Periodic (15-20s) supervision: reconnect on stall, hard restart on prolonged failure."""
        h = await self.health(use_cache=False)
        now = time.monotonic()
        action_taken: str | None = None
        if h.status == "ok":
            self._unhealthy_since = None
            st_status, st_msg = "ok", f"logged in ({h.latency_ms} ms)"
        else:
            if self._unhealthy_since is None:
                self._unhealthy_since = now
            down_s = now - self._unhealthy_since
            st_status = "error" if down_s >= settings.slsk_heal_hard_after_s else "warn"
            st_msg = f"soulseek {h.status}: {h.reason} ({down_s:.0f}s)"

            if (
                down_s >= settings.slsk_heal_grace_s
                and now - self._last_put_server_mono >= 45.0
            ):
                async with self._heal_lock:
                    ok, detail = await self._put_server_reconnect()
                self._last_put_server_mono = time.monotonic()
                self.heal_counters["put_server" if ok else "failed_heals"] += 1
                action_taken = f"put_server_reconnect:{'ok' if ok else 'fail'}:{detail}"
                self._record_event("reconnect", action_taken)
            elif down_s >= settings.slsk_heal_hard_after_s and now - self._last_hard_restart_mono >= 240.0:
                async with self._heal_lock:
                    ok, detail = await self._hard_restart()
                self._last_hard_restart_mono = time.monotonic()
                self._last_put_server_mono = time.monotonic()
                self.heal_counters["hard_restart" if ok else "failed_heals"] += 1
                action_taken = f"hard_restart:{'ok' if ok else 'fail'}:{detail}"
                self._record_event("hard_restart", action_taken)
                self._health_cache = None

        # Housekeeping: purge completed slskd transfer history every 10 min so lookups stay O(small)
        if now - self._last_clear_completed_mono >= 600.0:
            self._last_clear_completed_mono = now
            try:
                await self._req("DELETE", "/transfers/downloads/all/completed", timeout=10.0)
            except Exception:  # noqa: BLE001
                pass

        if write_status:
            try:
                from ... import db

                await db.execute(
                    """
                    INSERT INTO service_status (name, status, message, updated_at)
                    VALUES ('slskd', :s, :m, NOW())
                    ON CONFLICT (name) DO UPDATE
                    SET status = EXCLUDED.status, message = EXCLUDED.message, updated_at = NOW()
                    """,
                    {"s": st_status, "m": st_msg[:500]},
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("slskd service_status write failed: %s", exc)
        return {
            "health": h.to_dict(),
            "unhealthy_for_s": round(now - self._unhealthy_since, 1) if self._unhealthy_since else 0.0,
            "action_taken": action_taken,
            "heal_counters": dict(self.heal_counters),
        }

    async def heal_now(self, force_hard: bool = False) -> dict[str, Any]:
        """On-demand heal (called by jobs on offline result or by admin button)."""
        h = await self.health(use_cache=False)
        if h.status == "ok" and not force_hard:
            return {"healed": True, "already_healthy": True, "health": h.to_dict()}
        ok, detail = await self._hard_restart() if force_hard else await self._put_server_reconnect()
        self._record_event("manual_heal_hard" if force_hard else "manual_heal", f"{ok}:{detail}")
        self.heal_counters["hard_restart" if force_hard and ok else "put_server" if ok else "failed_heals"] += 1
        self._health_cache = None
        return {"healed": ok, "method": "hard_restart" if force_hard else "put_server", "detail": detail}

    def _map_slk_http_to_status(self, code: int) -> str:
        if code in (401, 403):
            return "auth_error"
        if code == 429:
            return "rate_limited"
        if code in (409, 502, 503, 504):
            return "offline"
        return "error"

    async def search(
        self, query: str, limit: int = 500, timeout_s: float | None = None
    ) -> SearchOutcome:
        t0 = time.monotonic()
        budget = float(timeout_s if timeout_s is not None else settings.slsk_search_timeout_s)
        q = re.sub(r"\s+", " ", (query or "").strip())
        if not q:
            return SearchOutcome(status="error", error="empty_query")

        h = await self.health(use_cache=False)
        if h.status != "ok":
            # Try one immediate reconnect kick if daemon responds over HTTP
            if h.status == "offline":
                await self.heal_now(force_hard=False)
            return SearchOutcome(status="offline", error=f"health:{h.status}:{h.reason}", elapsed_s=time.monotonic() - t0)

        sid: str | None = None
        try:
            async with _SLSK_SEARCH_LOCK:
                last_err = ""
                for attempt in range(3):
                    await self._wait_rate_slot_inner()
                    try:
                        code, data = await self._req("POST", "/searches", json_body={"searchText": q}, timeout=25.0)
                    except Exception as exc:  # noqa: BLE001
                        return SearchOutcome(
                            status="unreachable" if isinstance(exc, httpx.TransportError) else "error",
                            error=f"post_transport:{type(exc).__name__}:{exc}", elapsed_s=time.monotonic() - t0,
                        )
                    if code == 429:
                        last_err = "rate_limited_429"
                        if attempt < 2:
                            await asyncio.sleep(6.0 * (attempt + 1))
                            continue
                        return SearchOutcome(status="rate_limited", error=last_err, elapsed_s=time.monotonic() - t0)
                    if code >= 400:
                        st = self._map_slk_http_to_status(code)
                        if st == "offline":
                            self._record_event("search_http_offline", f"HTTP {code} on POST /searches -> reconnect")
                            await self.heal_now(force_hard=False)
                        return SearchOutcome(status=st, error=f"post_http_{code}", elapsed_s=time.monotonic() - t0)
                    sid = str((data or {}).get("id") or "") if isinstance(data, dict) else None
                    break

            if not sid:
                return SearchOutcome(status="error", error="no_search_id", elapsed_s=time.monotonic() - t0)

            deadline = time.monotonic() + budget
            complete = False
            poll_count = 0
            while time.monotonic() < deadline:
                await asyncio.sleep(1.5)
                poll_count += 1
                try:
                    code, st_data = await self._req("GET", f"/searches/{sid}", timeout=10.0)
                except Exception:  # noqa: BLE001
                    continue
                if code == 404:
                    # Some slskd versions drop completed searches quickly; try responses directly
                    break
                if code == 409:
                    self._record_event("search_poll_409", "slskd returned 409 while polling search")
                    return SearchOutcome(status="offline", error="poll_http_409", complete=False, elapsed_s=time.monotonic() - t0)
                if isinstance(st_data, dict):
                    state_str = str(st_data.get("state") or "")
                    if st_data.get("isComplete") or "Completed" in state_str:
                        complete = True
                        break

            # Fetch all collected responses (partial responses at timeout are normal on Soulseek)
            try:
                code, resp_data = await self._req("GET", f"/searches/{sid}/responses", timeout=20.0)
            except Exception as exc:  # noqa: BLE001
                return SearchOutcome(status="error", error=f"resp_transport:{type(exc).__name__}", elapsed_s=time.monotonic() - t0)
            if code == 404 and not complete:
                return SearchOutcome(status="ok", items=[], raw_count=0, complete=False, elapsed_s=time.monotonic() - t0)
            if code >= 400:
                st = self._map_slk_http_to_status(code)
                if st == "offline":
                    await self.heal_now(force_hard=False)
                return SearchOutcome(status=st, error=f"responses_http_{code}", elapsed_s=time.monotonic() - t0)

            all_items = self._flatten_responses(resp_data, q)
            items = all_items[:limit]
            raw_n = len(all_items)
            return SearchOutcome(
                status="ok", items=items, raw_count=raw_n, complete=complete, elapsed_s=time.monotonic() - t0
            )
        finally:
            if sid:
                try:
                    await self._req("DELETE", f"/searches/{sid}", timeout=8.0)
                except Exception:  # noqa: BLE001
                    pass

    async def _wait_rate_slot_inner(self) -> None:
        now = time.monotonic()
        wait = self.min_search_interval_s - (now - _SLSK_LAST_SEARCH_TS[0])
        if wait > 0 and _SLSK_LAST_SEARCH_TS[0] > 0:
            await asyncio.sleep(wait)
        _SLSK_LAST_SEARCH_TS[0] = time.monotonic()

    @staticmethod
    def _flatten_responses(resp_data: Any, query: str) -> list[dict[str, Any]]:
        if not isinstance(resp_data, list):
            return []
        out: list[dict[str, Any]] = []
        for entry in resp_data:
            if not isinstance(entry, dict):
                continue
            username = str(entry.get("username") or "")
            if not username:
                continue
            has_free = bool(entry.get("hasFreeUploadSlot"))
            queue_len = entry.get("queueLength")
            upload_speed = entry.get("uploadSpeed")
            for f in entry.get("files") or []:
                if not isinstance(f, dict) or f.get("isLocked"):
                    continue
                fname = str(f.get("filename") or "")
                if not fname:
                    continue
                ext = str(f.get("extension") or "").lstrip(".").lower()
                if not ext:
                    ext = Path(fname.replace("\\", "/")).suffix.lstrip(".").lower()
                if ext not in AUDIO_EXTS:
                    continue
                out.append(
                    {
                        "source": "soulseek",
                        "username": username,
                        "filename": fname,
                        "size": int(f.get("size") or 0),
                        "length_sec": f.get("length"),
                        "bitrate_kbps": f.get("bitRate"),
                        "ext": ext,
                        "has_free_upload_slot": has_free,
                        "queue_length": queue_len,
                        "upload_speed": upload_speed,
                        "query": query,
                    }
                )
        return out

    @staticmethod
    def _collect_transfers(obj: Any, out: list[dict[str, Any]]) -> None:
        if isinstance(obj, dict):
            if "filename" in obj and "state" in obj:
                out.append(obj)
            for v in obj.values():
                SoulseekAdapter._collect_transfers(v, out)
        elif isinstance(obj, list):
            for x in obj:
                SoulseekAdapter._collect_transfers(x, out)

    async def _cancel_transfer(self, username: str, transfer_id: str, remove: bool = False) -> None:
        enc_u = urllib.parse.quote(username, safe="")
        enc_id = urllib.parse.quote(transfer_id, safe="")
        for rm in ((str(remove).lower()), ("true" if remove else "false")):
            try:
                await self._req(
                    "DELETE", f"/transfers/downloads/{enc_u}/{enc_id}?remove={rm}", timeout=10.0
                )
                return
            except Exception:  # noqa: BLE001
                continue

    async def _try_peer(
        self, peer: dict[str, Any], size: int, budget_s: float
    ) -> tuple[Path | None, str, str]:
        """Try downloading from one peer. Returns (local_path, status, detail)."""
        t0 = time.monotonic()
        username = str(peer.get("username") or "")
        filename = str(peer.get("filename") or "")
        if not username or not filename:
            return None, "bad_peer_ref", "empty username/filename"
        enc_u = urllib.parse.quote(username, safe="")

        tid: str | None = None
        for attempt in range(3):
            try:
                code, data = await self._req(
                    "POST", f"/transfers/downloads/{enc_u}",
                    json_body=[{"filename": filename, "size": int(size)}], timeout=30.0,
                )
            except Exception as exc:  # noqa: BLE001
                return None, "enqueue_transport_error", f"{type(exc).__name__}:{exc}"[:160]
            if code == 429 and attempt < 2:
                await asyncio.sleep(4.0 * (attempt + 1))
                continue
            if code >= 400:
                st = self._map_slk_http_to_status(code)
                return None, f"enqueue_{st}", f"http_{code}"[:160]
            # Expected shape: {"enqueued": [Transfer...], "failed": [...]}
            if isinstance(data, dict):
                enq = data.get("enqueued") or data.get("Enqueued") or []
                if isinstance(enq, list) and enq and isinstance(enq[0], dict):
                    tid = str(enq[0].get("id") or "")
            if not tid:
                # Fallback: find transfer by username/filename
                try:
                    c2, d2 = await self._req("GET", f"/transfers/downloads/{enc_u}", timeout=15.0)
                    if c2 == 200:
                        found: list[dict[str, Any]] = []
                        self._collect_transfers(d2, found)
                        norm_f = filename.replace("\\", "/").split("/")[-1].lower()
                        matches = [
                            x for x in found
                            if str(x.get("filename") or "").replace("\\", "/").split("/")[-1].lower() == norm_f
                            and "Succeeded" not in str(x.get("state") or "")
                        ]
                        if matches:
                            tid = str(matches[-1].get("id") or "")
                except Exception:  # noqa: BLE001
                    pass
            break

        start_timeout = min(float(settings.slsk_peer_start_timeout_s), max(4.0, budget_s * 0.35))
        stall_timeout = float(settings.slsk_peer_stall_timeout_s)
        peer_deadline = t0 + min(float(settings.slsk_peer_total_timeout_s), max(20.0, budget_s))
        try:
            return await self._poll_peer_loop(
                username, filename, size, enc_u, tid, t0, start_timeout, stall_timeout, peer_deadline, budget_s
            )
        except asyncio.CancelledError:
            if tid:
                try:
                    await asyncio.shield(self._cancel_transfer(username, tid, remove=False))
                except Exception:  # noqa: BLE001
                    pass
            raise

    async def _poll_peer_loop(
        self,
        username: str, filename: str, size: int, enc_u: str, tid: str | None,
        t0: float, start_timeout: float, stall_timeout: float, peer_deadline: float, budget_s: float,
    ) -> tuple[Path | None, str, str]:
        last_bytes = -1
        last_progress_mono = time.monotonic()
        start_confirmed = False
        while time.monotonic() < peer_deadline:
            await asyncio.sleep(2.0)
            state_str = ""
            bytes_done = 0
            try:
                if tid:
                    code, tr = await self._req(
                        "GET", f"/transfers/downloads/{enc_u}/{urllib.parse.quote(tid, safe='')}",
                        timeout=10.0,
                    )
                    if code == 200 and isinstance(tr, dict):
                        state_str = str(tr.get("state") or "")
                        bytes_done = int(tr.get("bytesTransferred") or 0)
                else:
                    # Last-resort lookup by listing all downloads (rare fallback only)
                    code, all_tr = await self._req("GET", "/transfers/downloads", timeout=15.0)
                    found = []
                    self._collect_transfers(all_tr, found)
                    for x in found:
                        if x.get("username") == username and x.get("filename") == filename:
                            state_str = str(x.get("state") or "")
                            bytes_done = int(x.get("bytesTransferred") or 0)
                            tid = str(x.get("id") or tid or "") or None
            except Exception:  # noqa: BLE001
                continue

            if "Succeeded" in state_str:
                local = locate_local_file(username, filename, size, self.downloads_dir)
                if local is not None and local.is_file() and local.stat().st_size > 0:
                    return local, "ok", "succeeded"
                return None, "file_missing_after_success", state_str
            if any(tok in state_str for tok in _TERMINAL_TRANSFER_TOKENS):
                if tid:
                    await self._cancel_transfer(username, tid, remove=True)
                return None, "peer_terminal_state", state_str

            now_m = time.monotonic()
            if bytes_done > 0:
                if not start_confirmed:
                    start_confirmed = True
                if bytes_done != last_bytes:
                    last_bytes = bytes_done
                    last_progress_mono = now_m
                elif now_m - last_progress_mono > min(stall_timeout, max(6.0, budget_s * 0.4)):
                    if tid:
                        await self._cancel_transfer(username, tid, remove=False)
                    return None, "stall_timeout", f"no_progress_{int(now_m - last_progress_mono)}s"
            elif not start_confirmed and now_m - t0 > start_timeout:
                if tid:
                    await self._cancel_transfer(username, tid, remove=False)
                return None, "start_timeout", f"no_bytes_{int(now_m - t0)}s"

        if tid:
            await self._cancel_transfer(username, tid, remove=False)
        return None, "peer_budget_timeout", f"budget_{int(time.monotonic() - t0)}s"

    async def download(
        self, cand: dict[str, Any], dest_dir: Path, budget_s: float = 240.0
    ) -> DownloadOutcome:
        t0 = time.monotonic()
        origin = dict(cand.get("origin") or {})
        primary = {
            "username": origin.get("username"),
            "filename": origin.get("filename"),
            "size": origin.get("size") or 0,
            "has_free_upload_slot": origin.get("has_free_upload_slot"),
            "queue_length": origin.get("queue_length"),
            "upload_speed": origin.get("upload_speed"),
        }
        peers = [primary] + list(cand.get("fallback_peers") or [])
        peers.sort(key=_peer_sort_key)
        peers = peers[: int(settings.slsk_download_peers_max)]
        dest_dir.mkdir(parents=True, exist_ok=True)

        last_err = "no_peers"
        tried = 0
        for peer in peers:
            remaining = budget_s - (time.monotonic() - t0)
            if remaining < 15.0:
                break
            tried += 1
            size = int(peer.get("size") or 0)
            local, st, detail = await self._try_peer(peer, size, remaining)
            if local is None:
                last_err = f"{st}:{detail}"
                continue
            ext = local.suffix.lower() or f".{cand.get('ext') or 'flac'}"
            key = hashlib.sha1(f"{peer.get('username')}::{peer.get('filename')}".encode()).hexdigest()[:12]
            target = dest_dir / f"slsk_{key}{ext}"
            part = dest_dir / f".{target.name}.{os.getpid()}.part"
            try:
                await asyncio.to_thread(shutil.copyfile, local, part)
                os.replace(part, target)
            except OSError as exc:
                last_err = f"copy_failed:{exc}"
                continue

            probe = await asyncio.to_thread(ffprobe_info, target)
            if not probe.get("ok"):
                target.unlink(missing_ok=True)
                last_err = f"probe_failed:{probe.get('error')}"
                continue
            sha = await asyncio.to_thread(sha256_file, target)
            return DownloadOutcome(
                status="ok", path=str(target), sha256=sha, size_bytes=target.stat().st_size,
                duration_sec=probe.get("duration_sec"), bitrate_kbps=probe.get("bitrate_kbps"),
                codec=probe.get("codec"), ext=ext.lstrip("."), tried_peers=tried,
                elapsed_s=time.monotonic() - t0,
            )
        return DownloadOutcome(
            status="failed", error=last_err[:300], tried_peers=tried, elapsed_s=time.monotonic() - t0
        )


# ══════════════════════════════════════════════════════════════════════════════
# Streaming connectors (VK, SoundCloud) via public connector registry
# ══════════════════════════════════════════════════════════════════════════════


def _classify_conn_error(exc: BaseException) -> str:
    status = getattr(exc, "status", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return "auth_error"
    if status == 429:
        return "rate_limited"
    msg = str(exc).lower()
    if "429" in msg or "rate limit" in msg or "too many" in msg:
        return "rate_limited"
    if any(tok in msg for tok in ("401", "403", "auth", "token")):
        return "auth_error"
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or "timeout" in msg:
        return "timeout"
    return "error"


class ConnectorStreamAdapter:
    """Thin bounded adapter over app.connectors (VK, SoundCloud)."""

    kind = "http_stream"

    def __init__(self, connector_name: str, max_parallel: int = 3) -> None:
        self.name = connector_name
        self._sem = asyncio.Semaphore(max(1, int(max_parallel)))
        self._health_cache: tuple[float, SourceHealth] | None = None
        self._enabled_cache: tuple[float, set[str]] | None = None

    async def _enabled_connectors(self) -> set[str]:
        now = time.monotonic()
        if self._enabled_cache and now - self._enabled_cache[0] < 30.0:
            return self._enabled_cache[1]
        from .. import source_accounts

        enabled = await source_accounts.enabled_connectors()
        self._enabled_cache = (now, set(enabled or ()))
        return self._enabled_cache[1]

    async def health(self) -> SourceHealth:
        now = time.monotonic()
        if self._health_cache and now - self._health_cache[0] < 30.0:
            return self._health_cache[1]
        conn = get_connector(self.name)
        if conn is None:
            h = SourceHealth(status="disabled", reason="connector not registered")
            self._health_cache = (now, h)
            return h
        try:
            if self.name == "vk":
                enabled = await asyncio.wait_for(self._enabled_connectors(), timeout=8.0)
                if enabled and self.name not in enabled:
                    h = SourceHealth(status="disabled", reason="disabled_in_source_accounts")
                    self._health_cache = (now, h)
                    return h
        except Exception:  # noqa: BLE001 — transient DB error must not mask connector availability
            pass
        t0 = time.monotonic()
        try:
            avail = await asyncio.wait_for(conn.is_available(), timeout=10.0)
            lat = int((time.monotonic() - t0) * 1000)
            h = SourceHealth(
                status="ok" if avail else "offline", logged_in=bool(avail),
                reason="" if avail else "is_available=false", latency_ms=lat,
            )
        except Exception as exc:  # noqa: BLE001
            st = _classify_conn_error(exc)
            h = SourceHealth(
                status=st if st in ("auth_error", "rate_limited", "timeout") else "unreachable",
                reason=f"{type(exc).__name__}: {str(exc)[:120]}",
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
        self._health_cache = (now, h)
        return h

    async def search(self, query: str, limit: int = 25, timeout_s: float = 20.0) -> SearchOutcome:
        t0 = time.monotonic()
        q = re.sub(r"\s+", " ", (query or "").strip())
        if not q:
            return SearchOutcome(status="error", error="empty_query")
        h = await self.health()
        if h.status not in ("ok",):
            return SearchOutcome(
                status="offline" if h.status == "disabled" else h.status,
                error=f"health:{h.status}:{h.reason}", elapsed_s=time.monotonic() - t0,
            )
        conn = get_connector(self.name)
        assert conn is not None
        try:
            metas = await asyncio.wait_for(conn.search(q, limit=int(limit)), timeout=timeout_s)
        except Exception as exc:  # noqa: BLE001
            st = _classify_conn_error(exc)
            return SearchOutcome(
                status=st, error=f"{type(exc).__name__}: {str(exc)[:200]}", elapsed_s=time.monotonic() - t0
            )
        out: list[dict[str, Any]] = []
        for m in metas or []:
            dur = float(m.duration_sec or 0)
            out.append(
                {
                    "source": self.name,
                    "external_ref": str(m.external_id),
                    "title": str(m.title or ""),
                    "artists": list(m.artists or []),
                    "duration_sec": dur,
                    "bitrate_kbps": None,
                    "ext": "m4a" if self.name == "soundcloud" else "mp3",
                    "quality_tier": int(m.quality_tier or 0),
                    "origin": {
                        "connector": self.name,
                        "external_id": str(m.external_id),
                        "connector_title": str(m.title or ""),
                        "isrc": m.isrc,
                        "album": m.album,
                        "query": q,
                    },
                }
            )
        return SearchOutcome(
            status="ok", items=out, raw_count=len(out), complete=True, elapsed_s=time.monotonic() - t0
        )

    async def download(
        self, cand: dict[str, Any], dest_dir: Path, budget_s: float = 120.0
    ) -> DownloadOutcome:
        t0 = time.monotonic()
        conn = get_connector(self.name)
        if conn is None:
            return DownloadOutcome(status="failed", error=f"connector_missing:{self.name}", elapsed_s=0.0)
        origin = dict(cand.get("origin") or {})
        ext_id = str(origin.get("external_id") or cand.get("external_ref") or "")
        if not ext_id:
            return DownloadOutcome(status="failed", error="missing_external_id", elapsed_s=0.0)
        dest_dir.mkdir(parents=True, exist_ok=True)
        subdir = dest_dir / f"dl_{hashlib.sha1(ext_id.encode()).hexdigest()[:10]}"
        subdir.mkdir(parents=True, exist_ok=True)
        async with self._sem:
            if time.monotonic() - t0 > budget_s:
                return DownloadOutcome(status="failed", error="queue_budget_expired", elapsed_s=time.monotonic() - t0)
            try:
                got = await asyncio.wait_for(
                    conn.download(ext_id, subdir), timeout=max(15.0, budget_s - (time.monotonic() - t0))
                )
            except Exception as exc:  # noqa: BLE001
                st = _classify_conn_error(exc)
                return DownloadOutcome(
                    status="failed", error=f"download_{st}:{type(exc).__name__}",
                    elapsed_s=time.monotonic() - t0,
                )
        if not got:
            return DownloadOutcome(status="failed", error="download_returned_none", elapsed_s=time.monotonic() - t0)
        src, mime = got
        src_p = Path(src)
        if not src_p.is_file() or src_p.stat().st_size <= 0:
            return DownloadOutcome(status="failed", error="empty_downloaded_file", elapsed_s=time.monotonic() - t0)
        ext = src_p.suffix.lower() or ".mp3"
        key = hashlib.sha1(f"{self.name}::{ext_id}".encode()).hexdigest()[:12]
        target = dest_dir / f"{self.name}_{key}{ext}"
        part = dest_dir / f".{target.name}.{os.getpid()}.part"
        try:
            await asyncio.to_thread(shutil.copyfile, src_p, part)
            os.replace(part, target)
        except OSError as exc:
            return DownloadOutcome(status="failed", error=f"stage_copy:{exc}", elapsed_s=time.monotonic() - t0)
        probe = await asyncio.to_thread(ffprobe_info, target)
        if not probe.get("ok"):
            target.unlink(missing_ok=True)
            return DownloadOutcome(status="failed", error=f"probe_failed:{probe.get('error')}", elapsed_s=time.monotonic() - t0)
        sha = await asyncio.to_thread(sha256_file, target)
        return DownloadOutcome(
            status="ok", path=str(target), sha256=sha, size_bytes=target.stat().st_size,
            duration_sec=probe.get("duration_sec"), bitrate_kbps=probe.get("bitrate_kbps"),
            codec=probe.get("codec"), ext=ext.lstrip("."), elapsed_s=time.monotonic() - t0,
        )
