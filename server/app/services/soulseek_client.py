"""Async client for slskd REST API (strictly for the replacement layer).

Never implements Connector or resolve_stream: Soulseek is used only for offline
replacement searches/downloads (censored, bad_quality/quality_scan, wrong_version).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx

from ..config import settings

log = logging.getLogger("kwhale.soulseek")

AUDIO_EXT = frozenset(
    {"flac", "mp3", "m4a", "aac", "wav", "ogg", "opus", "wma", "alac", "ape", "aiff", "webm"}
)
_DONE_SEARCH_STATES = frozenset(
    {
        "Completed, TimedOut",
        "Completed, ResponseLimitReached",
        "Completed, Cancelled",
        "Completed, Rejected",
        "Completed, Aborted",
    }
)
_TERMINAL_TRANSFER_ERRORS = (
    "Errored",
    "Cancelled",
    "Failed",
    "TimedOut",
    "Rejected",
    "Aborted",
)
_RE_BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_RE_FEAT = re.compile(r"\b(?:feat|ft|prod)\.?\s+.*$", re.IGNORECASE)
_RE_NON_WORD = re.compile(r"[^\w\s]+", re.UNICODE)


def normalize_query(query: str) -> str:
    s = (query or "").lower().replace("ё", "е")
    s = _RE_NON_WORD.sub(" ", s)
    return " ".join(s.split())


def shorten_query(query: str) -> str:
    """Shorten a query for a zero-response retry (drop brackets, feat, punct)."""
    s = _RE_BRACKETS.sub(" ", query or "")
    s = _RE_FEAT.sub(" ", s)
    s = _RE_NON_WORD.sub(" ", s)
    words = s.split()
    return " ".join(words[:6])


def _collect_transfers(obj: Any, out: list[dict[str, Any]]) -> None:
    if isinstance(obj, dict):
        if {"filename", "state", "username"}.issubset(obj.keys()):
            out.append(obj)
        for val in obj.values():
            _collect_transfers(val, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_transfers(item, out)


def locate_local_file(
    username: str,
    filename: str,
    size: int | None = None,
    downloads_dir: Path | None = None,
) -> Path | None:
    """Locate a completed slskd download on disk safely (handles `[` `]` `*` `?`)."""
    root = Path(downloads_dir) if downloads_dir is not None else settings.slskd_downloads_dir
    if not root.is_dir():
        return None
    norm_remote = (filename or "").replace("\\", "/")
    base = norm_remote.split("/")[-1]
    base_low = base.lower()
    prefix_low = base_low[:40] if len(base_low) >= 40 else ""

    def _scan(scan_root: Path) -> list[Path]:
        if not scan_root.is_dir():
            return []
        exact_name: list[Path] = []
        ci_name: list[Path] = []
        prefix_size: list[Path] = []
        for dirpath, _dirnames, filenames in os.walk(scan_root):
            dp = Path(dirpath)
            for fname in filenames:
                fp = dp / fname
                if fname == base:
                    exact_name.append(fp)
                elif fname.lower() == base_low:
                    ci_name.append(fp)
                elif size is not None and prefix_low and fname.lower().startswith(prefix_low):
                    try:
                        if fp.stat().st_size == int(size):
                            prefix_size.append(fp)
                    except OSError:
                        pass
        return exact_name or ci_name or prefix_size

    # Prefer ${SOURCE_USERNAME}/ subdirectory first (matches slskd.yml destination).
    user_dir = root / (username or "") if username else None
    candidates = _scan(user_dir) if (user_dir and user_dir.is_dir()) else []
    if not candidates:
        candidates = _scan(root)
    if not candidates:
        return None

    if size is not None:
        target = int(size)
        exact = []
        for p in candidates:
            try:
                if p.stat().st_size == target:
                    exact.append(p)
            except OSError:
                continue
        if exact:
            return exact[0]
        def _dist(p: Path) -> int:
            try:
                return abs(p.stat().st_size - target)
            except OSError:
                return 1 << 60

        return min(candidates, key=_dist)
    return candidates[0]


class SoulseekError(RuntimeError):
    """Raised on slskd communication or circuit-breaker errors."""


class SoulseekClient:
    """Async client for slskd with rate limiting, single-flight cache, backoff, and watchdog."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        downloads_dir: Path | None = None,
        min_search_interval_s: float = 18.0,
        cache_ttl_s: float = 86400.0,
        backoff_429_s: tuple[float, ...] = (15.0, 30.0, 60.0),
        zero_retry_delay_s: float = 14.0,
        circuit_fail_threshold: int = 5,
        circuit_open_s: float = 60.0,
        watchdog_grace_s: float = 120.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = (base_url if base_url is not None else settings.slskd_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.slskd_api_key
        self.downloads_dir = (
            Path(downloads_dir) if downloads_dir is not None else settings.slskd_downloads_dir
        )
        self.min_search_interval_s = float(min_search_interval_s)
        self.cache_ttl_s = float(cache_ttl_s)
        self.backoff_429_s = tuple(float(x) for x in backoff_429_s)
        self.zero_retry_delay_s = float(zero_retry_delay_s)
        self.circuit_fail_threshold = int(circuit_fail_threshold)
        self.circuit_open_s = float(circuit_open_s)
        self.watchdog_grace_s = float(watchdog_grace_s)

        self._owns_client = http_client is None
        self._client: httpx.AsyncClient | None = http_client
        self._rate_lock = asyncio.Lock()
        self._last_search_ts = 0.0
        self._cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._inflight: dict[str, asyncio.Future[list[dict[str, Any]]]] = {}
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0
        self._logged_out_since: float | None = None

    def configured(self) -> bool:
        return bool(self.base_url)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["X-API-Key"] = self.api_key
            self._client = httpx.AsyncClient(
                headers=headers,
                timeout=httpx.Timeout(30.0, connect=10.0),
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def _check_circuit(self) -> None:
        now = time.monotonic()
        if self._circuit_open_until > now:
            raise SoulseekError(
                f"slskd circuit breaker open for {self._circuit_open_until - now:.1f}s"
            )

    def _record_success(self) -> None:
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    def _record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.circuit_fail_threshold:
            self._circuit_open_until = time.monotonic() + self.circuit_open_s
            log.warning(
                "slskd circuit breaker opened for %.0fs after %d consecutive failures",
                self.circuit_open_s,
                self._consecutive_failures,
            )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        timeout: float = 30.0,
        respect_circuit: bool = True,
        count_http_5xx_circuit: bool = True,
    ) -> Any:
        if not self.base_url:
            raise SoulseekError("SLSKD_URL is not configured")
        if respect_circuit:
            self._check_circuit()
        url = f"{self.base_url}{path}"
        client = self._get_client()
        try:
            resp = await client.request(
                method,
                url,
                headers=self._headers(),
                json=json_body,
                timeout=timeout,
            )
        except Exception as exc:
            if respect_circuit:
                self._record_failure()
            raise SoulseekError(f"slskd request failed ({method} {path}): {exc}") from exc

        if resp.status_code == 429:
            raise httpx.HTTPStatusError("rate limited", request=resp.request, response=resp)
        if resp.status_code >= 400:
            if respect_circuit and count_http_5xx_circuit and resp.status_code >= 500:
                self._record_failure()
            raise SoulseekError(f"slskd HTTP {resp.status_code} on {method} {path}")
        if respect_circuit:
            self._record_success()
        if not resp.content:
            return None
        try:
            return resp.json()
        except ValueError:
            return None

    async def is_logged_in(self) -> bool:
        if not self.configured():
            return False
        try:
            data = await self._request("GET", "/application", timeout=10.0, respect_circuit=False)
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(data, dict):
            return False
        server = data.get("server") or {}
        return bool(server.get("isLoggedIn"))

    async def _wait_rate_slot(self) -> None:
        async with self._rate_lock:
            now = time.monotonic()
            wait = self.min_search_interval_s - (now - self._last_search_ts)
            if wait > 0 and self._last_search_ts > 0:
                await asyncio.sleep(wait)
            self._last_search_ts = time.monotonic()

    async def _run_search_once(
        self,
        query: str,
        *,
        timeout_s: float = 15.0,
        poll_s: float = 2.0,
        limit_files: int = 500,
    ) -> list[dict[str, Any]]:
        attempt = 0
        while True:
            await self._wait_rate_slot()
            try:
                created = await self._request(
                    "POST",
                    "/searches",
                    json_body={"searchText": query},
                    timeout=30.0,
                )
                break
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429 and attempt < len(self.backoff_429_s):
                    delay = self.backoff_429_s[attempt]
                    attempt += 1
                    log.warning("slskd 429 on search %r; backing off %.1fs", query, delay)
                    await asyncio.sleep(delay)
                    continue
                self._record_failure()
                raise SoulseekError(f"slskd rate-limited search {query!r}") from exc

        sid = (created or {}).get("id") if isinstance(created, dict) else None
        if not sid:
            raise SoulseekError("slskd /searches did not return an id")

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            await asyncio.sleep(poll_s)
            try:
                st = await self._request("GET", f"/searches/{sid}", timeout=15.0)
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(st, dict):
                continue
            if st.get("isComplete") or st.get("state") in _DONE_SEARCH_STATES:
                break

        try:
            responses = await self._request(
                "GET",
                f"/searches/{sid}/responses?limit={int(limit_files)}",
                timeout=30.0,
            )
        except Exception:  # noqa: BLE001
            return []

        if not isinstance(responses, list):
            return []

        out: list[dict[str, Any]] = []
        for entry in responses:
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
                raw_ext = str(f.get("extension") or "").lstrip(".")
                if not raw_ext:
                    norm_fn = fname.replace("\\", "/")
                    raw_ext = Path(norm_fn).suffix.lstrip(".")
                ext = raw_ext.lower()
                if ext not in AUDIO_EXT:
                    continue
                out.append(
                    {
                        "username": username,
                        "filename": fname,
                        "size": int(f.get("size") or 0),
                        "length_sec": f.get("length"),
                        "bitrate_kbps": f.get("bitRate"),
                        "ext": ext,
                        "has_free_upload_slot": has_free,
                        "queue_length": queue_len,
                        "upload_speed": upload_speed,
                    }
                )
        return out

    async def search(
        self,
        query: str,
        *,
        timeout_s: float = 15.0,
        poll_s: float = 2.0,
        limit_files: int = 500,
        use_cache: bool = True,
        retry_shortened: bool = True,
    ) -> list[dict[str, Any]]:
        """Rate-limited, single-flight, 24h-cached Soulseek search."""
        key = normalize_query(query)
        if not key:
            return []

        now = time.monotonic()
        if use_cache:
            cached = self._cache.get(key)
            if cached is not None and (now - cached[0]) < self.cache_ttl_s:
                return list(cached[1])

        inflight = self._inflight.get(key)
        if inflight is not None:
            res = await asyncio.shield(inflight)
            return list(res)

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[list[dict[str, Any]]] = loop.create_future()
        self._inflight[key] = fut
        try:
            results = await self._run_search_once(
                query,
                timeout_s=timeout_s,
                poll_s=poll_s,
                limit_files=limit_files,
            )
            if not results and retry_shortened:
                short_q = shorten_query(query)
                if short_q and normalize_query(short_q) != key:
                    if self.zero_retry_delay_s > 0:
                        await asyncio.sleep(self.zero_retry_delay_s)
                    results = await self._run_search_once(
                        short_q,
                        timeout_s=timeout_s,
                        poll_s=poll_s,
                        limit_files=limit_files,
                    )
            if use_cache:
                self._cache[key] = (time.monotonic(), list(results))
            fut.set_result(results)
            return list(results)
        except Exception as exc:
            if not fut.done():
                fut.set_exception(exc)
                # Mark exception retrieved so asyncio does not warn when no waiter joined
                fut.exception()
            raise
        finally:
            self._inflight.pop(key, None)

    async def enqueue_download(self, username: str, filename: str, size: int) -> Any:
        enc_user = urllib.parse.quote(username, safe="")
        # HTTP 500 here is almost always a peer-level P2P connect timeout inside slskd
        # (daemon itself is alive); never trip the shared circuit breaker and starve
        # Soulseek searches. Transport errors to a dead daemon still count, and an
        # already-open circuit is still respected.
        return await self._request(
            "POST",
            f"/transfers/downloads/{enc_user}",
            json_body=[{"filename": filename, "size": int(size)}],
            timeout=30.0,
            respect_circuit=True,
            count_http_5xx_circuit=False,
        )

    async def cancel_download(self, username: str, transfer_id: str) -> None:
        if not username or not transfer_id:
            return
        enc_user = urllib.parse.quote(username, safe="")
        enc_id = urllib.parse.quote(transfer_id, safe="")
        try:
            await self._request(
                "DELETE",
                f"/transfers/downloads/{enc_user}/{enc_id}?remove=true",
                timeout=15.0,
                respect_circuit=False,
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("slskd cancel_download failed (%s/%s): %s", username, transfer_id, exc)

    async def all_downloads(self) -> list[dict[str, Any]]:
        try:
            data = await self._request("GET", "/transfers/downloads", timeout=20.0)
        except Exception:  # noqa: BLE001
            return []
        out: list[dict[str, Any]] = []
        _collect_transfers(data, out)
        return out

    async def find_download(self, username: str, filename: str) -> dict[str, Any] | None:
        for item in await self.all_downloads():
            if item.get("username") == username and item.get("filename") == filename:
                return item
        return None

    async def reconcile_transfers(self) -> dict[str, int]:
        """Inspect slskd download transfers on worker start."""
        transfers = await self.all_downloads()
        counts = {"total": len(transfers), "succeeded": 0, "failed": 0, "active": 0}
        for tr in transfers:
            state = str(tr.get("state") or "")
            if "Succeeded" in state:
                counts["succeeded"] += 1
            elif any(tok in state for tok in _TERMINAL_TRANSFER_ERRORS):
                counts["failed"] += 1
            else:
                counts["active"] += 1
        log.info("slskd reconcile: %s", counts)
        return counts

    async def wait_download(
        self,
        username: str,
        filename: str,
        size: int,
        *,
        timeout_s: float = 600.0,
        poll_s: float = 5.0,
    ) -> tuple[Path | None, str]:
        """Enqueue and wait for a single Soulseek transfer to complete on disk."""
        try:
            await self.enqueue_download(username, filename, size)
        except Exception as exc:  # noqa: BLE001
            return None, f"enqueue_error:{exc}"

        deadline = time.monotonic() + timeout_s
        last_id: str | None = None
        while time.monotonic() < deadline:
            await asyncio.sleep(poll_s)
            tr = await self.find_download(username, filename)
            if not tr:
                continue
            last_id = str(tr.get("id") or "") or last_id
            state = str(tr.get("state") or "")
            if "Succeeded" in state:
                local = locate_local_file(username, filename, size, self.downloads_dir)
                if local is not None:
                    try:
                        if int(size) <= 0 or local.stat().st_size == int(size):
                            return local, "ok"
                    except OSError:
                        pass
            if any(tok in state for tok in _TERMINAL_TRANSFER_ERRORS):
                return None, f"transfer_{state}"

        if last_id:
            await self.cancel_download(username, last_id)
        return None, "timeout"

    async def download_with_fallbacks(
        self,
        primary_peer: dict[str, Any],
        fallback_peers: list[dict[str, Any]] | None = None,
        *,
        timeout_s: float = 600.0,
        poll_s: float = 5.0,
    ) -> tuple[Path | None, str, dict[str, Any] | None]:
        """Try primary Soulseek peer and transparently fail over to fallback_peers."""
        peers = [primary_peer] + list(fallback_peers or [])
        last_status = "no_peers"
        for peer in peers:
            username = str(peer.get("username") or "")
            filename = str(peer.get("filename") or "")
            size = int(peer.get("size") or 0)
            if not username or not filename:
                continue
            local, status = await self.wait_download(
                username,
                filename,
                size,
                timeout_s=timeout_s,
                poll_s=poll_s,
            )
            if local is not None:
                return local, "ok", peer
            last_status = status
            log.info("slskd peer %s failed (%s); trying next fallback", username, status)
        return None, last_status, None

    async def watchdog_tick(self, *, write_status: bool = True) -> dict[str, str]:
        """Check slskd login status and update service_status('slskd')."""
        logged_in = await self.is_logged_in()
        now = time.monotonic()
        if logged_in:
            self._logged_out_since = None
            status, message = "ok", "logged in"
        else:
            if self._logged_out_since is None:
                self._logged_out_since = now
            down_for = now - self._logged_out_since
            if down_for >= self.watchdog_grace_s:
                status, message = "error", f"slskd offline/logged out for {down_for:.0f}s"
            else:
                status, message = "warn", f"slskd not logged in ({down_for:.0f}s)"
        if write_status:
            from .. import db

            await db.execute(
                """
                INSERT INTO service_status (name, status, message, updated_at)
                VALUES ('slskd', :s, :m, NOW())
                ON CONFLICT (name) DO UPDATE
                SET status = EXCLUDED.status, message = EXCLUDED.message, updated_at = NOW()
                """,
                {"s": status, "m": message},
            )
        return {"status": status, "message": message}
