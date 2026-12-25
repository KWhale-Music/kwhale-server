"""Standalone replacement worker (shadow/prod coordinator, max_concurrent=1).

Handles:
  * censorship/quality/wrong_version job polling from replacement_jobs
    (gated by the configured night window when REPLACEMENT_NIGHT_ENABLED=true)
  * startup recovery of jobs interrupted by container restarts/deploys
  * nightly quality_scan scheduling (night window, idle user queue, nightly limit)
  * slskd watchdog & startup transfer reconciliation
  * service_status heartbeats
  * graceful SIGTERM/SIGINT shutdown (closes httpx & DB pools)
"""

from __future__ import annotations

import asyncio
import logging
import signal
import time
from datetime import UTC, datetime
from typing import Any

from . import db, httpcore
from .config import settings
from .services.replacement import night, pipelines
from .services.replacement.connectors_v3 import SoulseekAdapter
from .services.soulseek_client import SoulseekClient

log = logging.getLogger("kwhale.replacement_worker")

_INTERRUPTIBLE_STATES_SQL = (
    "'collecting','downloading','gating','ml_processing','deciding','quality_check'"
)


async def _set_status(name: str, status: str, message: str = "") -> None:
    try:
        await db.execute(
            """
            INSERT INTO service_status (name, status, message, updated_at)
            VALUES (:n, :s, :m, NOW())
            ON CONFLICT (name) DO UPDATE
            SET status = EXCLUDED.status, message = EXCLUDED.message, updated_at = NOW()
            """,
            {"n": name, "s": status, "m": message[:500]},
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("service_status update failed (%s): %s", name, exc)


async def _recover_interrupted_jobs(*, max_idle_minutes: int | None = None) -> int:
    """Return interrupted non-applying jobs back to `queued` (safe: single worker process)."""
    extra = ""
    params: dict[str, Any] = {}
    if max_idle_minutes is not None:
        extra = " AND updated_at < NOW() - make_interval(mins => :idle_mins)"
        params["idle_mins"] = int(max_idle_minutes)
    rows = await db.execute_returning(
        f"""
        UPDATE replacement_jobs
        SET state = 'queued', run_after = NOW(), started_at = NULL, updated_at = NOW(),
            error = NULL,
            metrics = jsonb_set(
                COALESCE(metrics, '{{}}'::jsonb),
                '{{recovery}}',
                jsonb_build_object('prev_state', state, 'recovered_at', NOW()::text),
                true
            )
        WHERE state IN ({_INTERRUPTIBLE_STATES_SQL}){extra}
        RETURNING id
        """,
        params,
    )
    if rows:
        log.warning(
            "recovered %s interrupted replacement jobs to queued: %s",
            len(rows),
            [r["id"] for r in rows[:15]],
        )
    return len(rows)


async def _claim_next_job(
    allow_queued: bool = True,
    allow_quality_scan: bool | None = None,
) -> dict[str, Any] | None:
    # Approved / applying jobs take precedence and finish regardless of the night window
    row = await db.fetch_one(
        """
        SELECT * FROM replacement_jobs
        WHERE state = 'applying'
        ORDER BY updated_at ASC, id ASC
        LIMIT 1
        """
    )
    if row:
        return row
    if not allow_queued:
        return None
    if allow_quality_scan is None:
        allow_quality_scan = True
    return await db.fetch_one(
        """
        SELECT * FROM replacement_jobs
        WHERE state = 'queued' AND run_after <= NOW()
          AND (:allow_qs OR kind <> 'quality_scan')
        ORDER BY priority ASC, run_after ASC, id ASC
        LIMIT 1
        """,
        {"allow_qs": bool(allow_quality_scan)},
    )


async def _watchdog_loop(soul_adapter: SoulseekAdapter, stop_event: asyncio.Event) -> None:
    """Supervise Soulseek actively: reconnect stuck sessions and hard-restart wedged daemon."""
    while not stop_event.is_set():
        try:
            sup = await soul_adapter.supervisor_tick(write_status=True)
            h = (sup.get("health") or {}).get("status")
            await _set_status(
                "replacement_worker",
                "ok",
                f"mode={settings.replacement_mode} engine=v3 soulseek={h} "
                f"heals={soul_adapter.heal_counters} night={settings.replacement_night_enabled} "
                f"window={settings.replacement_night_start_hour:02d}-{settings.replacement_night_end_hour:02d}UTC+{settings.replacement_night_utc_offset_hours:g}",
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("watchdog tick error: %s", exc)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=15.0)
        except TimeoutError:
            pass


async def _night_tick() -> None:
    try:
        res = await night.enqueue_nightly_quality_jobs(now=datetime.now(UTC))
        msg = (
            f"reason={res.get('reason')} enqueued={res.get('enqueued', 0)} "
            f"tonight={res.get('created_tonight', 0)}/{res.get('limit', settings.replacement_quality_night_limit)}"
        )
        await _set_status("quality_scan", "ok", msg)
    except Exception as exc:  # noqa: BLE001
        log.warning("night quality_scan tick failed: %s", exc)
        await _set_status("quality_scan", "error", f"{type(exc).__name__}: {exc}")


async def run() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Prevent VK access tokens inside URLs from leaking into container logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    log.info(
        "starting replacement worker (mode=%s, ml=%s, night=%s, slskd=%s)",
        settings.replacement_mode,
        settings.replacement_ml_enabled,
        settings.replacement_night_enabled,
        bool(settings.slskd_url),
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    await db.apply_schema()
    await httpcore.load_proxy_settings()

    # Recover jobs left in intermediate states by a previous container restart/deploy
    await _recover_interrupted_jobs()

    slsk_client = SoulseekClient()
    if slsk_client.configured():
        try:
            await slsk_client.reconcile_transfers()
        except Exception:  # noqa: BLE001
            pass
    soul_adapter = SoulseekAdapter()
    if soul_adapter.configured():
        try:
            await soul_adapter.supervisor_tick(write_status=True)
        except Exception as exc:  # noqa: BLE001
            log.warning("initial soulseek supervision failed: %s", exc)
    await _set_status(
        "replacement_worker",
        "ok",
        f"started mode={settings.replacement_mode} engine=v3",
    )

    wd_task = asyncio.create_task(_watchdog_loop(soul_adapter, stop_event))
    last_night_check = 0.0
    last_reap_check = time.monotonic()
    try:
        while not stop_event.is_set():
            try:
                now_mono = time.monotonic()
                if now_mono - last_night_check >= 60.0:
                    last_night_check = now_mono
                    await _night_tick()
                if now_mono - last_reap_check >= 600.0:
                    last_reap_check = now_mono
                    await _recover_interrupted_jobs(max_idle_minutes=90)

                night_on = bool(settings.replacement_night_enabled)
                in_window = night.is_night_window(datetime.now(UTC)) if night_on else False
                allow_queued = in_window if night_on else True
                allow_qs = in_window if night_on else False
                job = await _claim_next_job(allow_queued=allow_queued, allow_quality_scan=allow_qs)
                if job is not None:
                    log.info(
                        "processing job id=%s track=%s kind=%s state=%s shadow=%s",
                        job["id"],
                        job["track_id"],
                        job["kind"],
                        job["state"],
                        job["shadow"],
                    )
                    await pipelines.process_job(job, slsk_client, soul_adapter=soul_adapter)
                    continue
            except Exception:  # noqa: BLE001
                log.exception("replacement worker loop error")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=settings.replacement_poll_sec)
            except TimeoutError:
                pass
    finally:
        stop_event.set()
        wd_task.cancel()
        try:
            await wd_task
        except asyncio.CancelledError:
            pass
        await _set_status("replacement_worker", "stopped", "graceful shutdown")
        await slsk_client.aclose()
        await soul_adapter.aclose()
        await httpcore.aclose_all()
        await db.close_engine()


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
