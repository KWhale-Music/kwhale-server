"""Standalone replacement worker (shadow/prod coordinator, max_concurrent=1).

Handles:
  * censorship/quality/wrong_version job polling from replacement_jobs
  * slskd watchdog & startup transfer reconciliation
  * service_status heartbeats
  * graceful SIGTERM/SIGINT shutdown (closes httpx & DB pools)
"""

from __future__ import annotations

import asyncio
import logging
import signal
from typing import Any

from . import db, httpcore
from .config import settings
from .services.replacement import pipelines
from .services.soulseek_client import SoulseekClient

log = logging.getLogger("kwhale.replacement_worker")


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


async def _claim_next_job() -> dict[str, Any] | None:
    # Approved / applying jobs take precedence over queued discovery jobs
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
    return await db.fetch_one(
        """
        SELECT * FROM replacement_jobs
        WHERE state = 'queued' AND run_after <= NOW()
        ORDER BY priority ASC, run_after ASC, id ASC
        LIMIT 1
        """
    )


async def _watchdog_loop(slsk_client: SoulseekClient, stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        try:
            await slsk_client.watchdog_tick(write_status=True)
            await _set_status(
                "replacement_worker",
                "ok",
                f"mode={settings.replacement_mode} ml={settings.replacement_ml_enabled}",
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("watchdog tick error: %s", exc)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=30.0)
        except TimeoutError:
            pass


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

    slsk_client = SoulseekClient()
    if slsk_client.configured():
        await slsk_client.reconcile_transfers()
    await _set_status(
        "replacement_worker",
        "ok",
        f"started mode={settings.replacement_mode}",
    )

    wd_task = asyncio.create_task(_watchdog_loop(slsk_client, stop_event))
    try:
        while not stop_event.is_set():
            try:
                job = await _claim_next_job()
                if job is not None:
                    log.info(
                        "processing job id=%s track=%s kind=%s state=%s shadow=%s",
                        job["id"],
                        job["track_id"],
                        job["kind"],
                        job["state"],
                        job["shadow"],
                    )
                    await pipelines.process_job(job, slsk_client)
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
        await httpcore.aclose_all()
        await db.close_engine()


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
