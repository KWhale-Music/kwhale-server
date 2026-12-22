"""Replacement job state machine (censored, bad_quality/quality_scan, wrong_version)."""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import time
from pathlib import Path
from typing import Any

from ... import db
from ...config import settings
from .. import library, lossless
from ..soulseek_client import SoulseekClient
from . import audio, llm, providers, render, selection

log = logging.getLogger("kwhale.replacement.pipeline")

_MIME_BY_EXT = {
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
}


def _guess_mime(path: Path) -> str:
    return _MIME_BY_EXT.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "audio/mpeg"


async def _set_job(
    job_id: int,
    *,
    state: str | None = None,
    batch_no: int | None = None,
    tokens_add: int = 0,
    cost_add: float = 0.0,
    stage_metric: dict[str, Any] | None = None,
    evidence: dict[str, Any] | None = None,
    applied_candidate_id: int | None = None,
    applied_version_id: int | None = None,
    error: str | None = None,
    started: bool = False,
    finished: bool = False,
) -> None:
    sets = ["updated_at = NOW()"]
    params: dict[str, Any] = {"id": job_id}
    if state is not None:
        sets.append("state = :state")
        params["state"] = state
    if batch_no is not None:
        sets.append("batch_no = :batch_no")
        params["batch_no"] = batch_no
    if tokens_add:
        sets.append("tokens_total = tokens_total + :tadd")
        params["tadd"] = int(tokens_add)
    if cost_add:
        sets.append("cost_usd = cost_usd + :cadd")
        params["cadd"] = float(cost_add)
    if stage_metric is not None:
        stage_name = str(stage_metric.get("stage") or "unknown")
        sets.append(
            "metrics = jsonb_set(COALESCE(metrics, '{}'::jsonb), ARRAY[:mstage], CAST(:mval AS jsonb), true)"
        )
        params["mstage"] = stage_name
        params["mval"] = json.dumps(stage_metric, ensure_ascii=False)
    if evidence is not None:
        sets.append("evidence = CAST(:ev AS jsonb)")
        params["ev"] = json.dumps(evidence, ensure_ascii=False)
    if applied_candidate_id is not None:
        sets.append("applied_candidate_id = :acid")
        params["acid"] = int(applied_candidate_id)
    if applied_version_id is not None:
        sets.append("applied_version_id = :avid")
        params["avid"] = int(applied_version_id)
    if error is not None:
        sets.append("error = :err")
        params["err"] = error[:2000]
    if started:
        sets.append("started_at = COALESCE(started_at, NOW())")
    if finished:
        sets.append("finished_at = NOW()")
    sql = f"UPDATE replacement_jobs SET {', '.join(sets)} WHERE id = :id"
    await db.execute(sql, params)


async def _load_track_with_local(track_id: int) -> dict[str, Any] | None:
    return await db.fetch_one(
        """
        SELECT t.id AS track_id, t.title, t.artists, t.album, t.duration_sec, t.isrc,
               ts.file_path, ts.id AS local_source_id
        FROM tracks t
        LEFT JOIN LATERAL (
            SELECT id, file_path
            FROM track_sources
            WHERE track_id = t.id AND connector = 'local' AND available = TRUE
            ORDER BY updated_at DESC
            LIMIT 1
        ) ts ON TRUE
        WHERE t.id = :t
        """,
        {"t": track_id},
    )


async def _upsert_candidate(job_id: int, batch_no: int, cand: dict[str, Any]) -> int:
    rows = await db.execute_returning(
        """
        INSERT INTO replacement_candidates
            (job_id, batch_no, source, external_ref, title, artists, duration_sec,
             bitrate_kbps, ext, quality_tier, origin, fallback_peers, download_status)
        VALUES
            (:job_id, :batch_no, :source, :ref, :title, :artists, :dur,
             :br, :ext, :tier, CAST(:origin AS jsonb), CAST(:fps AS jsonb), 'pending')
        ON CONFLICT (job_id, source, external_ref) DO UPDATE
        SET batch_no = EXCLUDED.batch_no,
            fallback_peers = EXCLUDED.fallback_peers
        RETURNING id
        """,
        {
            "job_id": job_id,
            "batch_no": batch_no,
            "source": cand["source"],
            "ref": cand["external_ref"],
            "title": cand.get("title"),
            "artists": list(cand.get("artists") or []),
            "dur": cand.get("duration_sec"),
            "br": cand.get("bitrate_kbps"),
            "ext": cand.get("ext"),
            "tier": cand.get("quality_tier"),
            "origin": json.dumps(cand.get("origin") or {}, ensure_ascii=False),
            "fps": json.dumps(cand.get("fallback_peers") or [], ensure_ascii=False),
        },
    )
    return int(rows[0]["id"])


async def _update_candidate_result(
    cand_db_id: int,
    *,
    staging_path: str | None = None,
    sha256: str | None = None,
    size_bytes: int | None = None,
    probe: dict[str, Any] | None = None,
    lossless_info: lossless.LosslessAnalysis | None = None,
    download_status: str = "ok",
    reject_reason: str | None = None,
) -> None:
    await db.execute(
        """
        UPDATE replacement_candidates
        SET staging_path = COALESCE(:sp, staging_path),
            sha256 = COALESCE(:sha, sha256),
            bytes = COALESCE(:bytes, bytes),
            probe = COALESCE(CAST(:probe AS jsonb), probe),
            lossless_verdict = COALESCE(:lv, lossless_verdict),
            cutoff_hz = COALESCE(:cut, cutoff_hz),
            cliff_db_per_khz = COALESCE(:clf, cliff_db_per_khz),
            hd_energy_ratio = COALESCE(:hd, hd_energy_ratio),
            flac_md5_ok = COALESCE(:md5, flac_md5_ok),
            download_status = :ds,
            reject_reason = :rr
        WHERE id = :id
        """,
        {
            "id": cand_db_id,
            "sp": staging_path,
            "sha": sha256,
            "bytes": size_bytes,
            "probe": json.dumps(probe, ensure_ascii=False) if probe is not None else None,
            "lv": lossless_info.verdict if lossless_info else None,
            "cut": lossless_info.cutoff_hz if lossless_info else None,
            "clf": lossless_info.cliff_db_per_khz if lossless_info else None,
            "hd": lossless_info.hd_energy_ratio if lossless_info else None,
            "md5": lossless_info.flac_md5_ok if lossless_info else None,
            "ds": download_status,
            "rr": reject_reason,
        },
    )


async def _save_pair(
    job_id: int,
    cand_db_id: int,
    pass_name: str,
    v1_sha: str,
    cand_sha: str,
    analysis_status: str,
    profile: dict[str, Any],
    overview_path: str | None,
    zoom_path: str | None,
) -> int:
    g = profile.get("global") or {}
    rows = await db.execute_returning(
        """
        INSERT INTO replacement_pairs
            (job_id, candidate_id, pass, v1_sha, cand_sha, params_version,
             analysis_status, lag_sec, tempo_drift_sec, global_corr,
             profile, overview_path, zoom_path)
        VALUES
            (:job_id, :cid, :pass, :v1_sha, :cand_sha, :pv,
             :status, :lag, :drift, :corr,
             CAST(:profile AS jsonb), :ov, :zm)
        ON CONFLICT (job_id, candidate_id, pass, params_version) DO UPDATE
        SET analysis_status = EXCLUDED.analysis_status,
            lag_sec = EXCLUDED.lag_sec,
            tempo_drift_sec = EXCLUDED.tempo_drift_sec,
            global_corr = EXCLUDED.global_corr,
            profile = EXCLUDED.profile,
            overview_path = EXCLUDED.overview_path,
            zoom_path = EXCLUDED.zoom_path
        RETURNING id
        """,
        {
            "job_id": job_id,
            "cid": cand_db_id,
            "pass": pass_name,
            "v1_sha": v1_sha,
            "cand_sha": cand_sha,
            "pv": audio.PARAMS_VERSION,
            "status": analysis_status,
            "lag": g.get("lag_sec"),
            "drift": g.get("tempo_drift_sec"),
            "corr": g.get("global_corr"),
            "profile": json.dumps(profile, ensure_ascii=False),
            "ov": overview_path,
            "zm": zoom_path,
        },
    )
    return int(rows[0]["id"])


async def _save_decision(
    job_id: int,
    batch_no: int,
    stage: str,
    cand_db_ids: list[int],
    best_cand_db_id: int | None,
    verdict: str,
    confidence: str | None,
    events: list[dict[str, Any]],
    reason: str | None,
    model: str | None = None,
    tokens: dict[str, Any] | None = None,
    cost_usd: float = 0.0,
    elapsed_s: float | None = None,
) -> None:
    await db.execute(
        """
        INSERT INTO replacement_decisions
            (job_id, batch_no, stage, candidate_ids, best_candidate_id,
             verdict, confidence, events, reason, model, prompt_version,
             tokens, cost_usd, elapsed_s)
        VALUES
            (:job_id, :batch_no, :stage, :cids, :best_id,
             :verdict, :conf, CAST(:events AS jsonb), :reason, :model, :pv,
             CAST(:tokens AS jsonb), :cost, :elapsed)
        """,
        {
            "job_id": job_id,
            "batch_no": batch_no,
            "stage": stage,
            "cids": cand_db_ids,
            "best_id": best_cand_db_id,
            "verdict": verdict,
            "conf": confidence,
            "events": json.dumps(events or [], ensure_ascii=False),
            "reason": (reason or "")[:2000],
            "model": model,
            "pv": llm.PROMPT_VERSION,
            "tokens": json.dumps(tokens or {}, ensure_ascii=False),
            "cost": float(cost_usd or 0.0),
            "elapsed": elapsed_s,
        },
    )


async def _is_job_cancelled(job_id: int) -> bool:
    row = await db.fetch_one("SELECT state FROM replacement_jobs WHERE id = :id", {"id": job_id})
    return (not row) or row["state"] == "cancelled"


async def _has_prior_version(track_id: int) -> bool:
    row = await db.fetch_one(
        "SELECT 1 AS ok FROM track_versions WHERE track_id = :t LIMIT 1",
        {"t": track_id},
    )
    return row is not None


async def apply_job(job: dict[str, Any]) -> None:
    """Apply the selected candidate file to the library, rebuild Opus, resolve reports."""
    job_id = int(job["id"])
    track_id = int(job["track_id"])
    cand_db_id = job.get("applied_candidate_id")
    if not cand_db_id:
        await _set_job(job_id, state="failed", error="apply_without_candidate_id", finished=True)
        return
    cand = await db.fetch_one(
        "SELECT * FROM replacement_candidates WHERE id = :cid AND job_id = :jid",
        {"cid": int(cand_db_id), "jid": job_id},
    )
    if not cand or not cand.get("staging_path"):
        await _set_job(job_id, state="failed", error="candidate_staging_missing", finished=True)
        return
    staged = Path(cand["staging_path"])
    if not staged.is_file():
        await _set_job(job_id, state="failed", error=f"staged_file_missing:{staged}", finished=True)
        return

    t0 = time.monotonic()
    try:
        # Copy staged file into _incoming so staging dir stays intact for audit until GC
        tmp_incoming = library.staging_dir() / f"repl-{job_id}-{staged.name}"
        tmp_incoming.write_bytes(staged.read_bytes())
        replaced = await library.replace_track_file(
            track_id,
            tmp_incoming,
            _guess_mime(staged),
            quarantine_reason=str(job["kind"]),
            permanent=False,
            job_id=job_id,
            update_duration=(job["kind"] == "wrong_version"),
            rebuild_transcodes=True,
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("replacement apply failed for job %s", job_id)
        await _set_job(job_id, state="failed", error=f"apply_error:{exc}", finished=True)
        return

    await db.execute(
        """
        UPDATE censorship_reports
        SET status = 'resolved', updated_at = NOW()
        WHERE track_id = :t AND status = 'pending'
        """,
        {"t": track_id},
    )
    vid_raw = replaced.get("versionId")
    await _set_job(
        job_id,
        state="applied",
        applied_version_id=vid_raw if isinstance(vid_raw, int) else None,
        stage_metric={
            "stage": "applying",
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "version_id": vid_raw,
        },
        finished=True,
    )


def _analyze_pair_sync(
    v1_path: Path,
    cand_path: Path,
    img_dir: Path,
    prof_dir: Path,
    cid: str,
    title: str,
    hint_pos_s: float | None,
) -> tuple[dict[str, Any], str, str | None, str | None]:
    x = audio.preprocess(audio.decode_pcm16k(v1_path))
    y = audio.preprocess(audio.decode_pcm16k(cand_path))
    res = audio.track_features(x, y)
    prof = res["profile"]
    prof_dir.mkdir(parents=True, exist_ok=True)
    (prof_dir / f"{cid}.json").write_text(
        json.dumps(prof, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    ov_path = img_dir / f"{cid}_overview.png"
    zm_path = img_dir / f"{cid}_zoom.png"
    render.render_overview(res["arrays"], prof, ov_path, f"{title} — V1 vs {cid}", hint_position_s=hint_pos_s)
    render.render_zoom_top(res["arrays"], prof, zm_path, f"{title} — {cid}")
    return prof, str(prof.get("global", {}).get("status") or "ok"), str(ov_path), str(zm_path)


async def _process_censored_job(job: dict[str, Any], slsk_client: SoulseekClient) -> None:
    job_id = int(job["id"])
    track_id = int(job["track_id"])
    shadow = bool(job.get("shadow", True))
    track = await _load_track_with_local(track_id)
    if not track or not track.get("file_path"):
        await _set_job(job_id, state="failed", error="missing_local_v1", finished=True)
        return
    v1_path = Path(track["file_path"])
    if not v1_path.is_file():
        await _set_job(job_id, state="failed", error=f"v1_file_missing:{v1_path}", finished=True)
        return

    report_pos_ms: int | None = None
    if job.get("report_id"):
        rep = await db.fetch_one(
            "SELECT position_ms FROM censorship_reports WHERE id = :r",
            {"r": int(job["report_id"])},
        )
        if rep:
            report_pos_ms = rep.get("position_ms")

    # Stage 1: collect
    t0 = time.monotonic()
    await _set_job(job_id, state="collecting", started=True)
    pool = await providers.collect_candidates(track, "censored", slsk_client)
    batches = selection.plan_censored_batches(pool, max_batches=3, batch_size=5)
    await _set_job(
        job_id,
        stage_metric={
            "stage": "collecting",
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "pool_size": len(pool),
            "batches": len(batches),
        },
    )
    if not batches:
        await _set_job(job_id, state="not_found", error="empty_candidate_pool", finished=True)
        return

    v1_sha = await asyncio.to_thread(providers.sha256_file, v1_path)
    v1_lossless = await asyncio.to_thread(lossless.analyze_file, v1_path)

    staging_root = settings.uncensored_staging_dir / str(job_id)
    img_dir = settings.replacement_cache_dir / "images" / str(job_id)
    prof_dir = settings.replacement_cache_dir / "profiles" / str(job_id)
    hint_s = (report_pos_ms / 1000.0) if report_pos_ms else None
    track_meta = {
        "track_id": track_id,
        "title": track["title"],
        "artists": list(track.get("artists") or []),
        "position_ms": report_pos_ms,
    }

    for b_no, batch in enumerate(batches, 1):
        if await _is_job_cancelled(job_id):
            return
        await _set_job(job_id, state="downloading", batch_no=b_no)
        t_dl = time.monotonic()
        downloaded: list[dict[str, Any]] = []
        for cand in batch:
            db_id = await _upsert_candidate(job_id, b_no, cand)
            cand["db_id"] = db_id
            staged, sha, meta = await providers.download_candidate(cand, staging_root, slsk_client)
            if staged is None or sha is None:
                await _update_candidate_result(
                    db_id,
                    download_status="failed",
                    reject_reason=str(meta.get("error") or "download_failed"),
                )
                continue
            la = await asyncio.to_thread(lossless.analyze_file, staged)
            # Post-download decode & duration checks for Soulseek unknown-length items
            reject: str | None = None
            if not la.decode_ok or la.verdict == "invalid":
                reject = f"lossless_invalid:{la.reason}"
            elif cand.get("duration_unknown") or float(cand.get("duration_sec") or 0.0) <= 0:
                # Soulseek peer did not advertise length: verify real duration after download.
                actual_dur = float(la.duration_sec or 0.0)
                v1_dur = float(track.get("duration_sec") or 0.0)
                if actual_dur > 0:
                    cand["duration_sec"] = round(actual_dur, 2)
                if actual_dur > 0 and v1_dur > 0 and abs(actual_dur - v1_dur) > max(20.0, 0.20 * v1_dur):
                    reject = f"duration_mismatch_after_download:{actual_dur:.1f}s_vs_v1_{v1_dur:.1f}s"
            await _update_candidate_result(
                db_id,
                staging_path=str(staged),
                sha256=sha,
                size_bytes=int(meta.get("bytes") or staged.stat().st_size),
                probe=la.to_dict(),
                lossless_info=la,
                download_status="ok",
                reject_reason=reject,
            )
            if reject is not None:
                continue
            cand["staging_path"] = str(staged)
            cand["sha256"] = sha
            cand["lossless"] = la
            downloaded.append(cand)

        await _set_job(
            job_id,
            stage_metric={
                "stage": f"downloading_b{b_no}",
                "elapsed_ms": int((time.monotonic() - t_dl) * 1000),
                "attempted": len(batch),
                "ok": len(downloaded),
            },
        )
        if not downloaded:
            continue

        # Stage 2: fast NumPy gate + PNG rendering
        await _set_job(job_id, state="gating")
        t_gate = time.monotonic()
        survivors: list[dict[str, Any]] = []
        for cand in downloaded:
            try:
                prof, _st, ov_path, zm_path = await asyncio.to_thread(
                    _analyze_pair_sync,
                    v1_path,
                    Path(cand["staging_path"]),
                    img_dir,
                    prof_dir,
                    cand["candidate_id"],
                    f"{track['title']} ({track_id})",
                    hint_s,
                )
            except Exception as exc:  # noqa: BLE001
                await _update_candidate_result(
                    cand["db_id"],
                    download_status="ok",
                    reject_reason=f"analysis_error:{exc}",
                )
                continue

            gate_status, gate_reason = audio.gate_censored_candidate(prof, v1_sha, cand["sha256"])
            await _save_pair(
                job_id,
                cand["db_id"],
                "A",
                v1_sha,
                cand["sha256"],
                gate_status,
                prof,
                ov_path,
                zm_path,
            )
            if gate_status != "ok":
                await _update_candidate_result(cand["db_id"], reject_reason=f"gate:{gate_reason}")
                continue
            cand["profile"] = prof
            cand["overview_path"] = ov_path
            cand["zoom_path"] = zm_path
            survivors.append(cand)

        await _set_job(
            job_id,
            stage_metric={
                "stage": f"gating_b{b_no}",
                "elapsed_ms": int((time.monotonic() - t_gate) * 1000),
                "survivors": len(survivors),
            },
        )
        if not survivors:
            continue

        # Stage 3: ML (Demucs + Parakeet) — enabled in F2 when REPLACEMENT_ML_ENABLED=true
        if settings.replacement_ml_enabled:
            await _set_job(
                job_id,
                state="ml_processing",
                stage_metric={"stage": f"ml_b{b_no}", "status": "pending_f2_module"},
            )

        # Stage 4: Pass A LLM call via TeamoRouter
        await _set_job(job_id, state="deciding")
        cand_db_ids = [int(c["db_id"]) for c in survivors]
        cands_by_id = {c["candidate_id"]: c for c in survivors}

        res_a = await llm.call_llm_pass_ab(survivors, track_meta, "A_fullmix")
        parsed_a = res_a.get("parsed") if res_a.get("status") == "ok" else None
        tokens_a = res_a.get("tokens") or {}
        cost_a = float(res_a.get("cost_usd") or 0.0)
        await _save_decision(
            job_id,
            b_no,
            "A",
            cand_db_ids,
            cands_by_id[parsed_a["best_candidate_id"]]["db_id"]
            if (parsed_a and parsed_a.get("best_candidate_id") in cands_by_id)
            else None,
            str((parsed_a or {}).get("verdict") or res_a.get("error") or "no_verdict"),
            (parsed_a or {}).get("confidence"),
            list((parsed_a or {}).get("detected_events") or []),
            (parsed_a or {}).get("reason") or res_a.get("error"),
            model=res_a.get("model"),
            tokens=tokens_a,
            cost_usd=cost_a,
            elapsed_s=res_a.get("elapsed_s"),
        )
        await _set_job(
            job_id,
            tokens_add=int(tokens_a.get("total") or 0),
            cost_add=cost_a,
            stage_metric={
                "stage": f"deciding_a_b{b_no}",
                "elapsed_s": res_a.get("elapsed_s"),
                "tokens": tokens_a.get("total"),
                "cost_usd": cost_a,
                "status": res_a.get("status"),
            },
        )

        votes: dict[str, dict[str, Any]] = {}
        if parsed_a:
            votes["A"] = parsed_a
        arb = llm.arbitrate_censored_votes(votes, cands_by_id, ml_enabled=False)
        best_cid = arb.get("best_candidate_id")
        best_cand = cands_by_id.get(best_cid) if best_cid else None
        await _save_decision(
            job_id,
            b_no,
            "arbitration",
            cand_db_ids,
            int(best_cand["db_id"]) if best_cand else None,
            str(arb.get("action") or "review"),
            None,
            [],
            str(arb.get("reason") or ""),
        )

        if arb["action"] == "next_batch":
            continue

        # Stage 5: quality_check + repeat-report & shadow guards
        await _set_job(job_id, state="quality_check")
        if arb["action"] == "accept" and best_cand is not None:
            winner, q_reason = llm.select_best_quality_winner([best_cand], v1_lossless)
            if winner is None:
                await _set_job(
                    job_id,
                    state="review",
                    applied_candidate_id=int(best_cand["db_id"]),
                    evidence={"arbiter": arb, "quality": q_reason},
                    finished=True,
                )
                return
            has_prior = await _has_prior_version(track_id)
            if shadow or has_prior:
                await _set_job(
                    job_id,
                    state="review",
                    applied_candidate_id=int(winner["db_id"]),
                    evidence={
                        "arbiter": arb,
                        "quality": q_reason,
                        "shadow": shadow,
                        "repeat_report": has_prior,
                    },
                    finished=True,
                )
                return
            await _set_job(
                job_id,
                state="applying",
                applied_candidate_id=int(winner["db_id"]),
                evidence={"arbiter": arb, "quality": q_reason},
            )
            fresh = await db.fetch_one("SELECT * FROM replacement_jobs WHERE id = :id", {"id": job_id})
            if fresh:
                await apply_job(fresh)
            return

        await _set_job(
            job_id,
            state="review",
            applied_candidate_id=int(best_cand["db_id"]) if best_cand else None,
            evidence={"arbiter": arb},
            finished=True,
        )
        return

    await _set_job(job_id, state="not_found", error="batches_exhausted", finished=True)


async def _process_quality_job(job: dict[str, Any], slsk_client: SoulseekClient) -> None:
    """Soulseek-only lossless upgrade pipeline (bad_quality / quality_scan, 0 LLM tokens)."""
    job_id = int(job["id"])
    track_id = int(job["track_id"])
    shadow = bool(job.get("shadow", True))
    track = await _load_track_with_local(track_id)
    if not track or not track.get("file_path"):
        await _set_job(job_id, state="failed", error="missing_local_v1", finished=True)
        return
    v1_path = Path(track["file_path"])
    if not v1_path.is_file():
        await _set_job(job_id, state="failed", error=f"v1_file_missing:{v1_path}", finished=True)
        return

    await _set_job(job_id, state="collecting", started=True)
    pool = await providers.collect_candidates(track, str(job["kind"]), slsk_client)
    if not pool:
        await _set_job(job_id, state="not_found", error="no_lossless_on_soulseek", finished=True)
        return

    v1_sha = await asyncio.to_thread(providers.sha256_file, v1_path)
    v1_lossless = await asyncio.to_thread(lossless.analyze_file, v1_path)
    staging_root = settings.uncensored_staging_dir / str(job_id)

    for cand in pool[:3]:
        if await _is_job_cancelled(job_id):
            return
        db_id = await _upsert_candidate(job_id, 1, cand)
        staged, sha, meta = await providers.download_candidate(cand, staging_root, slsk_client)
        if staged is None or sha is None:
            await _update_candidate_result(
                db_id,
                download_status="failed",
                reject_reason=str(meta.get("error") or "download_failed"),
            )
            continue
        la = await asyncio.to_thread(lossless.analyze_file, staged)
        eff, eff_why = lossless.compare_with_v1(la, v1_lossless, mode="quality_scan")
        await _update_candidate_result(
            db_id,
            staging_path=str(staged),
            sha256=sha,
            size_bytes=int(meta.get("bytes") or staged.stat().st_size),
            probe=la.to_dict(),
            lossless_info=la,
            download_status="ok",
            reject_reason=None if eff == "verified_clean" else f"lossless:{eff_why}",
        )
        if eff != "verified_clean":
            continue
        def _prep_file(p: Path) -> Any:
            return audio.preprocess(audio.decode_pcm16k(p))

        x = await asyncio.to_thread(_prep_file, v1_path)
        y = await asyncio.to_thread(_prep_file, staged)
        tf = await asyncio.to_thread(audio.track_features, x, y)
        ok_q, q_why = audio.check_q_same_song(tf["profile"])
        await _save_pair(job_id, db_id, "Q", v1_sha, sha, "ok" if ok_q else q_why, tf["profile"], None, None)
        if not ok_q:
            await _update_candidate_result(db_id, reject_reason=f"q_gate:{q_why}")
            continue
        has_prior = await _has_prior_version(track_id)
        if shadow or has_prior:
            await _set_job(
                job_id,
                state="review",
                applied_candidate_id=db_id,
                evidence={"quality_scan": "verified_clean_upgrade", "shadow": shadow, "repeat_report": has_prior},
                finished=True,
            )
            return
        await _set_job(job_id, state="applying", applied_candidate_id=db_id)
        fresh = await db.fetch_one("SELECT * FROM replacement_jobs WHERE id = :id", {"id": job_id})
        if fresh:
            await apply_job(fresh)
        return

    await _set_job(job_id, state="not_found", error="no_verified_lossless_upgrade", finished=True)


async def _process_wrong_version_job(job: dict[str, Any], slsk_client: SoulseekClient) -> None:
    """Wrong-version pipeline using stripped query + streaming duration hints + clustering."""
    job_id = int(job["id"])
    track_id = int(job["track_id"])
    shadow = bool(job.get("shadow", True))
    track = await _load_track_with_local(track_id)
    if not track or not track.get("file_path"):
        await _set_job(job_id, state="failed", error="missing_local_v1", finished=True)
        return
    v1_dur = float(track.get("duration_sec") or 0.0)
    await _set_job(job_id, state="collecting", started=True)
    pool = await providers.collect_candidates(track, "wrong_version", slsk_client)
    hints = await providers.fetch_streaming_durations(track_id)
    adj = selection.cluster_wrong_version_candidates(pool[:15], v1_dur, hints)
    best = adj.get("original_candidate")
    if adj.get("decision") != "original_candidate_found" or not best:
        await _set_job(job_id, state="not_found", error="no_original_cluster_found", finished=True)
        return

    db_id = await _upsert_candidate(job_id, 1, best)
    staging_root = settings.uncensored_staging_dir / str(job_id)
    staged, sha, meta = await providers.download_candidate(best, staging_root, slsk_client)
    if staged is None or sha is None:
        await _update_candidate_result(db_id, download_status="failed", reject_reason=str(meta.get("error")))
        await _set_job(job_id, state="not_found", error="wrong_version_download_failed", finished=True)
        return
    la = await asyncio.to_thread(lossless.analyze_file, staged)
    w_reject: str | None = None
    if not la.decode_ok or la.verdict == "invalid":
        w_reject = f"lossless_invalid:{la.reason}"
    else:
        eff, eff_why = lossless.compare_with_v1(la, None, mode="censored")
        if eff not in ("verified_clean", "honest_lossy"):
            w_reject = f"quality_rejected:{eff}:{eff_why}"
    await _update_candidate_result(
        db_id,
        staging_path=str(staged),
        sha256=sha,
        size_bytes=int(meta.get("bytes") or staged.stat().st_size),
        probe=la.to_dict(),
        lossless_info=la,
        download_status="ok",
        reject_reason=w_reject,
    )
    if w_reject is not None:
        await _set_job(
            job_id,
            state="not_found",
            error=f"wrong_version_candidate_rejected:{w_reject}",
            finished=True,
        )
        return
    has_prior = await _has_prior_version(track_id)
    if shadow or has_prior:
        await _set_job(
            job_id,
            state="review",
            applied_candidate_id=db_id,
            evidence={"wrong_version": adj.get("version_type"), "ratio": adj.get("duration_ratio_v1_over_original")},
            finished=True,
        )
        return
    await _set_job(job_id, state="applying", applied_candidate_id=db_id)
    fresh = await db.fetch_one("SELECT * FROM replacement_jobs WHERE id = :id", {"id": job_id})
    if fresh:
        await apply_job(fresh)


async def process_job(job: dict[str, Any], slsk_client: SoulseekClient) -> None:
    """Dispatch a claimed replacement_job by state and kind."""
    state = str(job.get("state") or "")
    kind = str(job.get("kind") or "")
    job_id = int(job["id"])
    try:
        if state == "applying":
            await apply_job(job)
        elif kind == "censored":
            await _process_censored_job(job, slsk_client)
        elif kind in ("quality_scan", "bad_quality"):
            await _process_quality_job(job, slsk_client)
        elif kind == "wrong_version":
            await _process_wrong_version_job(job, slsk_client)
        else:
            await _set_job(job_id, state="failed", error=f"unknown_kind:{kind}", finished=True)
    except Exception as exc:  # noqa: BLE001
        log.exception("replacement job %s failed", job_id)
        await _set_job(job_id, state="failed", error=repr(exc)[:1000], finished=True)
