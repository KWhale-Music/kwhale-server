"""Nightly Soulseek quality_scan scheduler (02:00–07:00 MSK by default, 30–50 tracks/night).

Runs in `replacement_worker` only when `REPLACEMENT_NIGHT_ENABLED=true`:
  * enqueues `kind='quality_scan'` jobs (priority=50, below user tickets at priority=10)
    only when the user-ticket queue is empty and the nightly limit is not exhausted;
  * cooldowns: 30 days after `not_found` / `applied`, 7 days after `failed`, and skips
    any track that already has an active or `review` replacement job of any kind;
  * claim-side gating (`is_night_window`) prevents `quality_scan` jobs from executing
    outside the night window (user `bad_quality` jobs run anytime and preempt them).

Night hours are evaluated in an explicit UTC offset (default UTC+3 = Europe/Moscow)
because the worker container runs in UTC while the host is in MSK.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

from ... import db
from ...config import settings

log = logging.getLogger("kwhale.replacement.night")

_NIGHT_QUEUE_PRIORITY = 50
_ACTIVE_STATES_SQL = (
    "'queued','collecting','downloading','gating','ml_processing',"
    "'deciding','quality_check','applying'"
)
_ACTIVE_OR_REVIEW_STATES_SQL = _ACTIVE_STATES_SQL + ",'review'"


def _as_aware_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _local_dt(now: datetime, utc_offset_hours: float) -> datetime:
    tz = timezone(timedelta(hours=float(utc_offset_hours)))
    return _as_aware_utc(now).astimezone(tz)


def is_night_window(
    now: datetime,
    *,
    start_hour: int | None = None,
    end_hour: int | None = None,
    utc_offset_hours: float | None = None,
) -> bool:
    start_h = int(settings.replacement_night_start_hour if start_hour is None else start_hour) % 24
    end_h = int(settings.replacement_night_end_hour if end_hour is None else end_hour) % 24
    off = (
        float(settings.replacement_night_utc_offset_hours)
        if utc_offset_hours is None
        else float(utc_offset_hours)
    )
    hour = _local_dt(now, off).hour
    if start_h == end_h:
        return False
    if start_h < end_h:
        return start_h <= hour < end_h
    return hour >= start_h or hour < end_h


def current_night_start_utc(
    now: datetime,
    *,
    start_hour: int | None = None,
    utc_offset_hours: float | None = None,
) -> datetime:
    start_h = int(settings.replacement_night_start_hour if start_hour is None else start_hour) % 24
    off = (
        float(settings.replacement_night_utc_offset_hours)
        if utc_offset_hours is None
        else float(utc_offset_hours)
    )
    lt = _local_dt(now, off)
    start_local = lt.replace(hour=start_h, minute=0, second=0, microsecond=0)
    while start_local > lt:
        start_local -= timedelta(days=1)
    return start_local.astimezone(UTC)


async def user_queue_active_count() -> int:
    row = await db.fetch_one(
        f"""
        SELECT count(*) AS n
        FROM replacement_jobs
        WHERE kind <> 'quality_scan' AND state IN ({_ACTIVE_STATES_SQL})
        """
    )
    return int(row["n"]) if row else 0


async def enqueue_nightly_quality_jobs(
    *,
    now: datetime | None = None,
    shadow: bool | None = None,
) -> dict[str, Any]:
    """Enqueue a batch of `quality_scan` jobs if inside night window and user queue is idle."""
    now_dt = _as_aware_utc(now or datetime.now(UTC))
    if not settings.replacement_night_enabled:
        return {"enqueued": 0, "reason": "disabled"}
    if not is_night_window(now_dt):
        return {"enqueued": 0, "reason": "outside_window"}

    user_active = await user_queue_active_count()
    if user_active > 0:
        return {"enqueued": 0, "reason": "user_queue_busy", "user_active": user_active}

    win_start = current_night_start_utc(now_dt)
    created_row = await db.fetch_one(
        """
        SELECT count(*) AS n
        FROM replacement_jobs
        WHERE kind = 'quality_scan' AND created_at >= :ws
        """,
        {"ws": win_start},
    )
    created_tonight = int(created_row["n"]) if created_row else 0
    limit = max(1, int(settings.replacement_quality_night_limit))
    remaining = limit - created_tonight
    if remaining <= 0:
        return {
            "enqueued": 0,
            "reason": "nightly_limit_reached",
            "created_tonight": created_tonight,
            "limit": limit,
        }

    shadow_flag = (settings.replacement_mode != "prod") if shadow is None else bool(shadow)
    rows = await db.execute_returning(
        f"""
        WITH cand AS (
            SELECT q.track_id
            FROM track_quality q
            WHERE q.tier < 6
              AND q.error IS NULL
              AND q.file_path IS NOT NULL AND q.file_path <> ''
              AND EXISTS (
                  SELECT 1 FROM track_sources ts
                  WHERE ts.track_id = q.track_id
                    AND ts.connector = 'local' AND ts.available = TRUE
              )
              AND NOT EXISTS (
                  SELECT 1 FROM replacement_jobs j
                  WHERE j.track_id = q.track_id
                    AND j.state IN ({_ACTIVE_OR_REVIEW_STATES_SQL})
              )
              AND NOT EXISTS (
                  SELECT 1 FROM replacement_jobs j
                  WHERE j.track_id = q.track_id AND j.kind = 'quality_scan'
                    AND (
                        (j.state IN ('not_found', 'applied')
                         AND COALESCE(j.finished_at, j.created_at) >= NOW() - INTERVAL '30 days')
                        OR (j.state = 'failed'
                            AND COALESCE(j.finished_at, j.created_at) >= NOW() - INTERVAL '7 days')
                    )
              )
            ORDER BY
              CASE WHEN q.measured_at >= NOW() - INTERVAL '72 hours' THEN 0 ELSE 1 END ASC,
              CASE WHEN q.tier <= 2 THEN 0 ELSE 1 END ASC,
              q.tier ASC,
              q.measured_at DESC,
              q.track_id ASC
            LIMIT :lim
        ), ins AS (
            INSERT INTO replacement_jobs (track_id, kind, priority, run_after, shadow, metrics, created_at)
            SELECT track_id, 'quality_scan', :prio, NOW(), :shadow, '{{"night": true}}'::jsonb,
                   CAST(:now_ts AS timestamptz)
            FROM cand
            RETURNING id
        )
        SELECT id FROM ins
        """,
        {
            "lim": remaining,
            "prio": _NIGHT_QUEUE_PRIORITY,
            "shadow": shadow_flag,
            "now_ts": now_dt,
        },
    )
    n_enq = len(rows)
    if n_enq:
        log.info(
            "nightly quality_scan enqueued %s jobs (shadow=%s, tonight=%s/%s)",
            n_enq,
            shadow_flag,
            created_tonight + n_enq,
            limit,
        )
    return {
        "enqueued": n_enq,
        "reason": "enqueued" if n_enq else "no_eligible_tracks",
        "created_tonight": created_tonight + n_enq,
        "limit": limit,
        "shadow": shadow_flag,
    }
