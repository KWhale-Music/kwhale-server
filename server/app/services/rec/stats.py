"""Nightly and on-demand refresh of recommendation aggregates and stats."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from ... import db
from . import features as rec_features

log = logging.getLogger("kwhale.rec")

_VIEWS = ("mv_user_track_stats", "mv_user_artist_stats", "mv_item_cooccurrence")


def _event_skip_weight(ev_type: str, listened: Any, dur: Any) -> float:
    """Continuous skip penalty in [0.0, 1.0]: (1 - ratio)^1.5, 0 at >=0.85, 0.6 if duration missing."""
    if ev_type == "dislike":
        return 1.0
    if (
        isinstance(listened, (int, float))
        and isinstance(dur, (int, float))
        and dur > 0
    ):
        ratio = max(0.0, min(1.0, float(listened) / float(dur)))
        if ratio >= 0.85:
            return 0.0
        return (1.0 - ratio) ** 1.5
    return 0.6


def _preset_for_local_hour(hour: int) -> str:
    if 6 <= hour <= 11:
        return "morning"
    if 12 <= hour <= 16:
        return "focus"
    if 17 <= hour <= 21:
        return "evening_chill"
    return "night"


async def refresh_mood_profiles() -> int:
    """Learn per-user mood centroids from mood-mix events and time-of-day listens."""
    stats = await rec_features.load_corpus_stats()
    rows = await db.fetch_all(
        """
        SELECT e.user_id,
               e.type,
               e.payload,
               COALESCE(e.occurred_at, e.received_at) AS ts,
               tf.loudness_lufs, tf.dynamic_complexity, tf.bpm, tf.beat_confidence,
               tf.danceability, tf.onset_rate, tf.spectral_centroid, tf.spectral_rolloff,
               tf.spectral_flux, tf.energy, tf.valence, tf.mfcc_mean, tf.dsp_extra
        FROM events e
        JOIN track_features tf ON tf.track_id = e.track_id
        WHERE e.track_id IS NOT NULL
          AND e.type IN ('play', 'complete', 'repeat', 'like', 'skip', 'dislike')
          AND COALESCE(e.occurred_at, e.received_at) > NOW() - INTERVAL '180 days'
        ORDER BY ts DESC
        LIMIT 20000
        """
    )

    buckets: dict[tuple[int, str], dict[str, Any]] = {}
    for row in rows:
        vec = rec_features.feature_vector(row, stats)
        if vec is None:
            continue
        user_id = int(row["user_id"])
        payload = row.get("payload") or {}
        if isinstance(payload, str):
            import json

            try:
                payload = json.loads(payload)
            except ValueError:
                payload = {}

        mix_id = ((payload.get("context") or {}).get("mixId") or "").strip()
        preset: str | None = None
        explicit_mix = False
        if mix_id.startswith("mood:"):
            candidate_preset = mix_id.split(":", 1)[1].strip()
            if candidate_preset in ("morning", "focus", "evening_chill", "party", "night"):
                preset = candidate_preset
                explicit_mix = True

        if preset is None:
            tz_min = payload.get("timezoneOffsetMinutes")
            try:
                tz = int(tz_min) if tz_min is not None else 180
            except (TypeError, ValueError):
                tz = 180
            ts = row["ts"]
            if ts is None:
                continue
            local_hour = (ts.hour + (tz // 60)) % 24
            preset = _preset_for_local_hour(local_hour)

        ev_type = row["type"]
        listened = payload.get("listenedMs")
        dur = payload.get("trackDurationMs")
        is_implicit_complete = (
            ev_type in ("skip", "pause")
            and isinstance(listened, (int, float))
            and isinstance(dur, (int, float))
            and dur > 0
            and listened >= 0.85 * dur
        )

        key = (user_id, preset)
        entry = buckets.setdefault(
            key,
            {"pos_sum": [0.0] * len(vec), "pos_w": 0.0, "pos_n": 0, "neg_n": 0},
        )
        base_w = 1.5 if explicit_mix else 0.5
        if ev_type in ("complete", "like", "repeat") or is_implicit_complete:
            w = base_w * (1.4 if ev_type in ("complete", "like") else 1.0)
            for idx, v in enumerate(vec):
                entry["pos_sum"][idx] += w * v
            entry["pos_w"] += w
            entry["pos_n"] += 1
        elif ev_type == "play":
            w = base_w * 0.4
            for idx, v in enumerate(vec):
                entry["pos_sum"][idx] += w * v
            entry["pos_w"] += w
        elif ev_type in ("skip", "dislike"):
            entry["neg_n"] += 1
            if explicit_mix:
                penalty_w = 0.25 * _event_skip_weight(ev_type, listened, dur)
                for idx, v in enumerate(vec):
                    entry["pos_sum"][idx] -= penalty_w * v

    updated = 0
    for (user_id, preset), entry in buckets.items():
        if entry["pos_w"] <= 0.0 or entry["pos_n"] < 1:
            continue
        centroid = [round(v / entry["pos_w"], 6) for v in entry["pos_sum"]]
        await db.execute(
            """
            INSERT INTO user_mood_profiles (user_id, preset, audio_centroid, pos_count, neg_count, updated_at)
            VALUES (:u, :p, :c, :pn, :nn, NOW())
            ON CONFLICT (user_id, preset) DO UPDATE SET
                audio_centroid = EXCLUDED.audio_centroid,
                pos_count = EXCLUDED.pos_count,
                neg_count = EXCLUDED.neg_count,
                updated_at = NOW()
            """,
            {
                "u": user_id,
                "p": preset,
                "c": centroid,
                "pn": entry["pos_n"],
                "nn": entry["neg_n"],
            },
        )
        updated += 1
    return updated


async def calibrate_scoring_profiles(*, min_signals: int = 30) -> int:
    """Safely nudge scoring_profiles weights from bounded 60-day engagement feedback."""
    import json

    from .scoring import DEFAULT_PROFILE, PRESET_WEIGHTS

    rows = await db.fetch_all(
        """
        SELECT e.type,
               e.payload,
               COALESCE(e.occurred_at, e.received_at) AS ts
        FROM events e
        WHERE e.track_id IS NOT NULL
          AND e.type IN ('complete', 'like', 'repeat', 'skip', 'dislike')
          AND COALESCE(e.occurred_at, e.received_at) > NOW() - INTERVAL '60 days'
        ORDER BY ts DESC
        LIMIT 20000
        """
    )
    if not rows:
        return 0

    existing_rows = await db.fetch_all("SELECT label, params FROM scoring_profiles")
    existing_params: dict[str, dict[str, Any]] = {}
    for er in existing_rows:
        raw_p = er.get("params") or {}
        if isinstance(raw_p, str):
            try:
                raw_p = json.loads(raw_p)
            except ValueError:
                raw_p = {}
        if isinstance(raw_p, dict):
            existing_params[str(er["label"])] = raw_p

    mix_counts: dict[str, dict[str, float]] = {
        label: {"pos": 0.0, "neg": 0.0} for label in PRESET_WEIGHTS
    }
    all_counts: dict[str, dict[str, float]] = {
        label: {"pos": 0.0, "neg": 0.0} for label in PRESET_WEIGHTS
    }
    for row in rows:
        payload = row.get("payload") or {}
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                payload = {}
        mix_id = ((payload.get("context") or {}).get("mixId") or "").strip()
        preset: str | None = None
        if mix_id.startswith("mood:"):
            cand = mix_id.split(":", 1)[1].strip()
            if cand in PRESET_WEIGHTS and cand != "default":
                preset = cand
        if preset is None and row.get("ts") is not None:
            tz_min = payload.get("timezoneOffsetMinutes")
            try:
                tz = int(tz_min) if tz_min is not None else 180
            except (TypeError, ValueError):
                tz = 180
            local_hour = (row["ts"] + timedelta(minutes=tz)).hour
            preset = _preset_for_local_hour(local_hour)

        ev = row["type"]
        listened = payload.get("listenedMs")
        dur = payload.get("trackDurationMs")
        implicit_complete = (
            ev == "skip"
            and isinstance(listened, (int, float))
            and isinstance(dur, (int, float))
            and dur > 0
            and listened >= 0.85 * dur
        )
        # Keep short manual skips as full negative signals, tapering toward 0 at 85%.
        is_pos = ev in ("complete", "like", "repeat") or implicit_complete
        target_labels = ["default"]
        if preset and preset in all_counts and preset != "default":
            target_labels.append(preset)
        inc = 1.0 if is_pos else _event_skip_weight(ev, listened, dur)
        for lbl in target_labels:
            bucket_key = "pos" if is_pos else "neg"
            all_counts[lbl][bucket_key] += inc
            if mix_id:
                mix_counts[lbl][bucket_key] += inc

    updated = 0
    for label, (_base_pref, base_ctx, base_nov) in PRESET_WEIGHTS.items():
        mix_stat = mix_counts[label]
        all_stat = all_counts[label]
        mix_total = mix_stat["pos"] + mix_stat["neg"]
        all_total = all_stat["pos"] + all_stat["neg"]
        if mix_total >= min_signals:
            stat, total, scope = mix_stat, mix_total, "mix"
        elif all_total >= min_signals:
            stat, total, scope = all_stat, all_total, "all"
        else:
            continue
        pos_rate = stat["pos"] / total
        # High skip rate must NOT push novelty toward 0.42: tighten novelty around
        # the preset baseline and shift weight gently toward context & preference.
        nov_shift = max(-0.05, min(0.05, (pos_rate - 0.55) * 0.08))
        novelty = max(0.08, min(0.32, base_nov + nov_shift))
        skip_pressure = max(-0.06, min(0.08, (0.55 - pos_rate) * 0.14))
        ctx = max(0.15, min(0.38, base_ctx + skip_pressure * 0.6))
        pref = max(0.40, min(0.72, 1.0 - ctx - novelty))
        norm = pref + ctx + novelty

        stored = existing_params.get(label) or {}
        params = dict(DEFAULT_PROFILE)
        if isinstance(stored.get("pref_parts"), dict):
            params["pref_parts"] = dict(stored["pref_parts"])
        params.update(
            {
                "preset": label,
                "pref": round(pref / norm, 4),
                "ctx": round(ctx / norm, 4),
                "novelty": round(novelty / norm, 4),
                "calibratedSignals": total,
                "calibratedScope": scope,
                "positiveRate": round(pos_rate, 3),
            }
        )
        await db.execute(
            """
            INSERT INTO scoring_profiles (label, params, version, updated_at)
            VALUES (:l, CAST(:p AS jsonb), 1, NOW())
            ON CONFLICT (label) DO UPDATE
            SET params = EXCLUDED.params,
                version = CASE
                    WHEN scoring_profiles.params::jsonb IS DISTINCT FROM EXCLUDED.params
                    THEN scoring_profiles.version + 1
                    ELSE scoring_profiles.version
                END,
                updated_at = NOW()
            """,
            {"l": label, "p": json.dumps(params)},
        )
        updated += 1
    return updated


async def refresh_stats() -> None:
    for view in _VIEWS:
        try:
            await db.execute(f"REFRESH MATERIALIZED VIEW CONCURRENTLY {view}")
        except Exception:
            try:
                await db.execute(f"REFRESH MATERIALIZED VIEW {view}")
            except Exception:
                log.exception("refresh %s failed", view)
    try:
        await rec_features.recompute_corpus_stats()
    except Exception:
        log.exception("recompute_corpus_stats failed")
    try:
        await refresh_mood_profiles()
    except Exception:
        log.exception("refresh_mood_profiles failed")
    try:
        await calibrate_scoring_profiles()
    except Exception:
        log.exception("calibrate_scoring_profiles failed")
