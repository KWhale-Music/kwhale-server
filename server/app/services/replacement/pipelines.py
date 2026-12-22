"""Replacement job state machine (censored, bad_quality/quality_scan, wrong_version)."""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import statistics
import time
from pathlib import Path
from typing import Any

from ... import db
from ...config import settings
from .. import library, lossless
from ..soulseek_client import SoulseekClient
from . import audio, llm, ml_subproc, providers, selection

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


async def _download_or_reuse_cand(
    job_id: int,
    cand: dict[str, Any],
    staging_root: Path,
    slsk_client: SoulseekClient,
) -> tuple[Path | None, str | None, dict[str, Any], bool]:
    """Reuse an already-downloaded candidate of this job (restart recovery), else download."""
    row = await db.fetch_one(
        """
        SELECT staging_path, sha256, bytes
        FROM replacement_candidates
        WHERE job_id = :j AND source = :s AND external_ref = :r
          AND download_status = 'ok' AND staging_path IS NOT NULL
        ORDER BY id DESC
        LIMIT 1
        """,
        {"j": job_id, "s": str(cand.get("source") or ""), "r": str(cand.get("external_ref") or "")},
    )
    if row and row.get("staging_path"):
        p = Path(str(row["staging_path"]))
        if p.is_file():
            sha = row.get("sha256")
            if not sha:
                sha = await asyncio.to_thread(providers.sha256_file, p)
            return p, str(sha), {"bytes": int(row.get("bytes") or p.stat().st_size)}, True
    staged, sha, meta = await providers.download_candidate(cand, staging_root, slsk_client)
    return staged, sha, meta, False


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


async def _defer_job_for_capacity(job_id: int, why: str) -> None:
    """Return job to queued with a 5-minute run_after delay when host RAM is tight."""
    log.info("deferring replacement job %s for host capacity: %s", job_id, why)
    await db.execute(
        """
        UPDATE replacement_jobs
        SET state = 'queued', run_after = NOW() + interval '5 minutes',
            updated_at = NOW(), started_at = NULL
        WHERE id = :id
        """,
        {"id": job_id},
    )
    await _set_job(
        job_id,
        stage_metric={"stage": "capacity_wait", "status": "deferred", "reason": why[:500]},
    )


def _job_cancel_checker(job_id: int) -> ml_subproc.CancelCheck:
    async def _check() -> bool:
        return await _is_job_cancelled(job_id)

    return _check


async def _load_cached_pair(
    job_id: int,
    cand_db_id: int,
    pass_name: str,
) -> dict[str, Any] | None:
    """Reuse a previously computed pair profile/PNGs when re-running the same job."""
    row = await db.fetch_one(
        """
        SELECT pass, analysis_status, profile, overview_path, zoom_path
        FROM replacement_pairs
        WHERE job_id = :j AND candidate_id = :c AND pass = :p AND params_version = :pv
        LIMIT 1
        """,
        {"j": job_id, "c": cand_db_id, "p": pass_name, "pv": audio.PARAMS_VERSION},
    )
    if not row or not row.get("profile"):
        return None
    ov = row.get("overview_path")
    zm = row.get("zoom_path")
    if ov and not Path(ov).is_file():
        return None
    if zm and not Path(zm).is_file():
        return None
    prof = row["profile"]
    if not isinstance(prof, dict) or not prof.get("global"):
        return None
    return {
        "profile": prof,
        "gate_status": str(row.get("analysis_status") or "ok"),
        "overview_path": ov,
        "zoom_path": zm,
        "cached": True,
    }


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


async def _run_pair_pass(
    job_id: int,
    cand_db_id: int,
    pass_name: str,
    v1_audio_path: Path,
    cand_audio_path: Path,
    *,
    v1_sha: str,
    cand_sha: str,
    prof_dir: Path,
    img_dir: Path,
    cid: str,
    title_base: str,
    hint_s: float | None,
    run_gate: bool,
    cancel_check: ml_subproc.CancelCheck,
) -> dict[str, Any]:
    """Run a pair pass in an isolated subprocess, reusing existing results on re-run."""
    cached = await _load_cached_pair(job_id, cand_db_id, pass_name)
    if cached is not None:
        cached.setdefault("gate_reason", cached["gate_status"])
        cached["rss_mb"] = 0.0
        return cached

    suffix = " — V1 vs " + cid if pass_name == "A" else " [vocals] — V1 vs " + cid
    res = await ml_subproc.analyze_pair(
        v1_audio_path,
        cand_audio_path,
        prof_path=prof_dir / f"{cid}.json",
        ov_path=img_dir / f"{cid}_overview.png",
        zm_path=img_dir / f"{cid}_zoom.png",
        title=f"{title_base}{suffix}",
        hint_s=hint_s,
        v1_sha=v1_sha,
        cand_sha=cand_sha,
        run_gate=run_gate,
        cancel_check=cancel_check,
    )
    ov_path = res.get("overview_path")
    zm_path = res.get("zm_path")
    await _save_pair(
        job_id,
        cand_db_id,
        pass_name,
        v1_sha,
        cand_sha,
        str(res["gate_status"]),
        res["profile"],
        str(ov_path) if ov_path else None,
        str(zm_path) if zm_path else None,
    )
    metrics = res.get("metrics") or {}
    return {
        "profile": res["profile"],
        "gate_status": str(res["gate_status"]),
        "gate_reason": str(res.get("gate_reason") or ""),
        "overview_path": ov_path,
        "zoom_path": zm_path,
        "rss_mb": float(metrics.get("peak_rss_mb") or 0.0),
        "cached": False,
    }


async def _collect_censored_ml_artifacts(
    job_id: int,
    b_no: int,
    track: dict[str, Any],
    survivors: list[dict[str, Any]],
    v1_path: Path,
    v1_sha: str,
    hint_s: float | None,
    cancel_check: ml_subproc.CancelCheck,
    v1_cache: dict[str, Any],
) -> dict[str, Any]:
    """Compute Demucs vocals + vocal audio-core (Pass B) + Parakeet STT (Pass C1 inputs).

    V1 vocal and V1 STT are computed at most once per job (and cached on disk by
    sha256 across jobs). Individual candidate ML failures skip only that pass for
    that candidate, never failing Pass A or turning a valid track into not_found.
    """
    t0 = time.monotonic()
    track_id = int(track["track_id"])
    title_base = f"{track['title']} ({track_id})"
    prof_root = settings.replacement_cache_dir / "profiles" / str(job_id) / "vocals"
    img_root = settings.replacement_cache_dir / "images" / str(job_id) / "vocals"

    b_profiles: dict[str, dict[str, Any]] = {}
    b_overview: dict[str, str | None] = {}
    b_zoom: dict[str, str | None] = {}
    transcripts: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    peak_rss = 0.0
    v1_demucs_status = "ok"

    # V1 vocals (once per job)
    v1_vocals: Path | None = v1_cache.get("vocals_path")
    if v1_vocals is None:
        try:
            v1_vocals, v1_dm = await ml_subproc.separate_vocals(
                v1_path, sha256=v1_sha, cancel_check=cancel_check
            )
            v1_cache["vocals_path"] = v1_vocals
            v1_cache["vocals_demucs_meta"] = v1_dm
            peak_rss = max(peak_rss, float(v1_dm.get("peak_rss_mb") or 0.0))
            v1_demucs_status = str(v1_dm.get("status") or "ok")
        except ml_subproc.MLSubprocessError as exc:
            v1_demucs_status = f"error:{exc.reason}"

    for cand in survivors:
        cid = str(cand["candidate_id"])
        if v1_vocals is None:
            break
        cand_path = Path(str(cand["staging_path"]))
        try:
            cand_voc, _c_dm = await ml_subproc.separate_vocals(
                cand_path, sha256=str(cand["sha256"]), cancel_check=cancel_check
            )
            peak_rss = max(peak_rss, float(_c_dm.get("peak_rss_mb") or 0.0))
        except ml_subproc.MLSubprocessError as exc:
            errors.append(f"{cid}:demucs:{exc.reason}")
            continue

        try:
            b_res = await _run_pair_pass(
                job_id,
                int(cand["db_id"]),
                "B",
                v1_vocals,
                cand_voc,
                v1_sha=v1_sha,
                cand_sha=str(cand["sha256"]),
                prof_dir=prof_root,
                img_dir=img_root,
                cid=cid,
                title_base=title_base,
                hint_s=hint_s,
                run_gate=False,
                cancel_check=cancel_check,
            )
            peak_rss = max(peak_rss, float(b_res.get("rss_mb") or 0.0))
            if b_res["gate_status"] == "ok":
                b_profiles[cid] = b_res["profile"]
                b_overview[cid] = b_res.get("overview_path")
                b_zoom[cid] = b_res.get("zoom_path")
        except ml_subproc.MLSubprocessError as exc:
            errors.append(f"{cid}:vocal_pair:{exc.reason}")

        try:
            tr_c, _c_stt = await ml_subproc.transcribe_vocals(
                cand_voc, cache_key_sha=str(cand["sha256"]), cancel_check=cancel_check
            )
            peak_rss = max(peak_rss, float(_c_stt.get("peak_rss_mb") or 0.0))
            transcripts[cid] = tr_c
        except ml_subproc.MLSubprocessError as exc:
            log.warning("candidate %s STT failed: %s (%s)", cid, exc.reason, exc.detail[:200])
            errors.append(f"{cid}:stt:{exc.reason}:{exc.detail[:80]}")

    # V1 STT (only needed if at least one candidate has a transcript)
    v1_tr: dict[str, Any] | None = v1_cache.get("transcript")
    if transcripts and v1_tr is None and v1_vocals is not None:
        try:
            v1_tr, v1_stt_meta = await ml_subproc.transcribe_vocals(
                v1_vocals, cache_key_sha=v1_sha, cancel_check=cancel_check
            )
            v1_cache["transcript"] = v1_tr
            peak_rss = max(peak_rss, float(v1_stt_meta.get("peak_rss_mb") or 0.0))
        except ml_subproc.MLSubprocessError as exc:
            errors.append(f"v1:stt:{exc.reason}")
            v1_tr = None

    await _set_job(
        job_id,
        stage_metric={
            "stage": f"ml_b{b_no}",
            "status": "ok",
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "v1_vocals": v1_demucs_status,
            "vocal_profiles_ok": len(b_profiles),
            "stt_ok": len(transcripts),
            "max_rss_mb": round(peak_rss, 1),
            "errors": errors[:10],
        },
    )
    return {
        "b_profiles": b_profiles,
        "b_overview": b_overview,
        "b_zoom": b_zoom,
        "transcripts": transcripts,
        "v1_transcript": v1_tr,
    }


async def _run_llm_limited(sem: asyncio.Semaphore, coro: Any) -> dict[str, Any]:
    async with sem:
        return await coro


async def _record_llm_pass(
    job_id: int,
    b_no: int,
    stage: str,
    cand_db_ids: list[int],
    cands_by_id: dict[str, dict[str, Any]],
    res: dict[str, Any],
) -> dict[str, Any] | None:
    """Persist one LLM pass (A/B/C1) into decisions, metrics, and token counters."""
    parsed = res.get("parsed") if res.get("status") == "ok" else None
    tokens = res.get("tokens") or {}
    cost = float(res.get("cost_usd") or 0.0)
    best_cid = parsed.get("best_candidate_id") if parsed else None
    best_db_id = (
        int(cands_by_id[best_cid]["db_id"])
        if best_cid and best_cid in cands_by_id and cands_by_id[best_cid].get("db_id")
        else None
    )
    await _save_decision(
        job_id,
        b_no,
        stage,
        cand_db_ids,
        best_db_id,
        str((parsed or {}).get("verdict") or res.get("error") or "no_verdict"),
        (parsed or {}).get("confidence"),
        list((parsed or {}).get("detected_events") or []),
        (parsed or {}).get("reason") or res.get("error"),
        model=res.get("model"),
        tokens=tokens,
        cost_usd=cost,
        elapsed_s=res.get("elapsed_s"),
    )
    await _set_job(
        job_id,
        tokens_add=int(tokens.get("total") or 0),
        cost_add=cost,
        stage_metric={
            "stage": f"deciding_{stage.lower()}_b{b_no}",
            "elapsed_s": res.get("elapsed_s"),
            "tokens": tokens.get("total"),
            "cost_usd": cost,
            "status": res.get("status"),
            "verdict": (parsed or {}).get("verdict"),
            "best_candidate_id": best_cid,
        },
    )
    return parsed if isinstance(parsed, dict) else None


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
    v1_lossless = await ml_subproc.analyze_lossless(
        v1_path, cache_key_sha=v1_sha, cancel_check=_job_cancel_checker(job_id)
    )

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
    cancel_check = _job_cancel_checker(job_id)
    v1_cache: dict[str, Any] = {}
    ml_enabled = bool(settings.replacement_ml_enabled)

    start_b_no = max(1, min(int(job.get("batch_no") or 1), len(batches)))
    for b_no in range(start_b_no, len(batches) + 1):
        batch = batches[b_no - 1]
        if await _is_job_cancelled(job_id):
            return
        await _set_job(job_id, state="downloading", batch_no=b_no)
        t_dl = time.monotonic()
        downloaded: list[dict[str, Any]] = []
        for cand in batch:
            db_id = await _upsert_candidate(job_id, b_no, cand)
            cand["db_id"] = db_id
            staged, sha, meta, _reused_dl = await _download_or_reuse_cand(
                job_id, cand, staging_root, slsk_client
            )
            if staged is None or sha is None:
                await _update_candidate_result(
                    db_id,
                    download_status="failed",
                    reject_reason=str(meta.get("error") or "download_failed"),
                )
                continue
            try:
                la = await ml_subproc.analyze_lossless(
                    staged, cache_key_sha=str(sha), cancel_check=_job_cancel_checker(job_id)
                )
            except ml_subproc.MLSubprocessError as exc:
                la = lossless.LosslessAnalysis(
                    verdict="invalid", decode_ok=False, reason=f"lossless_subproc:{exc.reason}"
                )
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

        # Stage 2: fast NumPy gate + PNG rendering in isolated subprocesses
        await _set_job(job_id, state="gating")
        t_gate = time.monotonic()
        survivors: list[dict[str, Any]] = []
        gate_peak_rss = 0.0
        for cand in downloaded:
            try:
                p_res = await _run_pair_pass(
                    job_id,
                    int(cand["db_id"]),
                    "A",
                    v1_path,
                    Path(cand["staging_path"]),
                    v1_sha=v1_sha,
                    cand_sha=str(cand["sha256"]),
                    prof_dir=prof_dir,
                    img_dir=img_dir,
                    cid=str(cand["candidate_id"]),
                    title_base=f"{track['title']} ({track_id})",
                    hint_s=hint_s,
                    run_gate=True,
                    cancel_check=cancel_check,
                )
            except ml_subproc.MLJobCancelled:
                return
            except ml_subproc.MLCapacityDeferred as exc:
                await _defer_job_for_capacity(job_id, str(exc))
                return
            except ml_subproc.MLSubprocessError as exc:
                await _update_candidate_result(
                    cand["db_id"],
                    download_status="ok",
                    reject_reason=f"analysis_error:{exc.reason}",
                )
                continue

            gate_peak_rss = max(gate_peak_rss, float(p_res.get("rss_mb") or 0.0))
            gate_status = str(p_res["gate_status"])
            gate_reason = str(p_res.get("gate_reason") or gate_status)
            if gate_status != "ok":
                await _update_candidate_result(cand["db_id"], reject_reason=f"gate:{gate_reason}")
                continue
            cand["profile"] = p_res["profile"]
            cand["overview_path"] = p_res.get("overview_path")
            cand["zoom_path"] = p_res.get("zoom_path")
            survivors.append(cand)

        await _set_job(
            job_id,
            stage_metric={
                "stage": f"gating_b{b_no}",
                "elapsed_ms": int((time.monotonic() - t_gate) * 1000),
                "survivors": len(survivors),
                "max_rss_mb": round(gate_peak_rss, 1),
            },
        )
        if not survivors:
            continue

        # Stage 3: ML (Demucs vocals + Parakeet STT) — isolated, sha256-cached
        ml_arts: dict[str, Any] = {}
        if ml_enabled:
            await _set_job(job_id, state="ml_processing")
            try:
                ml_arts = await _collect_censored_ml_artifacts(
                    job_id,
                    b_no,
                    track,
                    survivors,
                    v1_path,
                    v1_sha,
                    hint_s,
                    cancel_check,
                    v1_cache,
                )
            except ml_subproc.MLJobCancelled:
                return
            except ml_subproc.MLCapacityDeferred as exc:
                await _defer_job_for_capacity(job_id, str(exc))
                return

        # Stage 4: focused LLM votes (A full-mix, B vocals, C1 STT-only) via TeamoRouter
        await _set_job(job_id, state="deciding")
        cand_db_ids = [int(c["db_id"]) for c in survivors]
        cands_by_id = {c["candidate_id"]: c for c in survivors}
        votes: dict[str, dict[str, Any]] = {}

        if ml_enabled:
            b_profiles = ml_arts.get("b_profiles") or {}
            b_cands = [
                {
                    **c,
                    "profile": b_profiles[c["candidate_id"]],
                    "overview_path": (ml_arts.get("b_overview") or {}).get(c["candidate_id"]),
                    "zoom_path": (ml_arts.get("b_zoom") or {}).get(c["candidate_id"]),
                }
                for c in survivors
                if c["candidate_id"] in b_profiles
            ]
            c_trs = ml_arts.get("transcripts") or {}
            c_cands = [
                {**c, "transcript": c_trs[c["candidate_id"]]}
                for c in survivors
                if c["candidate_id"] in c_trs
            ]
            v1_tr = ml_arts.get("v1_transcript")

            llm_sem = asyncio.Semaphore(2)

            pending: list[Any] = [
                _run_llm_limited(llm_sem, llm.call_llm_pass_ab(survivors, track_meta, "A_fullmix"))
            ]
            b_cids_ids = [int(c["db_id"]) for c in b_cands]
            c_cids_ids = [int(c["db_id"]) for c in c_cands]
            has_b = bool(b_cands)
            has_c1 = bool(v1_tr and c_cands)
            if has_b:
                pending.append(_run_llm_limited(llm_sem, llm.call_llm_pass_ab(b_cands, track_meta, "B_demucs")))
            if has_c1:
                pending.append(
                    _run_llm_limited(llm_sem, llm.call_llm_pass_c1(v1_tr or {}, c_cands, track_meta))
                )

            gathered = await asyncio.gather(*pending)
            res_a = gathered[0]
            pos = 1
            res_b = gathered[pos] if has_b else None
            if has_b:
                pos += 1
            res_c1 = gathered[pos] if has_c1 else None

            parsed_a = await _record_llm_pass(job_id, b_no, "A", cand_db_ids, cands_by_id, res_a)
            if parsed_a:
                votes["A"] = parsed_a
            if res_b is not None:
                parsed_b = await _record_llm_pass(job_id, b_no, "B", b_cids_ids, cands_by_id, res_b)
                if parsed_b:
                    votes["B"] = parsed_b
            if res_c1 is not None:
                parsed_c1 = await _record_llm_pass(job_id, b_no, "C1", c_cids_ids, cands_by_id, res_c1)
                if parsed_c1:
                    votes["C1"] = parsed_c1
        else:
            res_a = await llm.call_llm_pass_ab(survivors, track_meta, "A_fullmix")
            parsed_a = await _record_llm_pass(job_id, b_no, "A", cand_db_ids, cands_by_id, res_a)
            if parsed_a:
                votes["A"] = parsed_a

        arb = llm.arbitrate_censored_votes(
            votes,
            cands_by_id,
            ml_enabled=ml_enabled,
            profiles_by_pass={"B": ml_arts.get("b_profiles") or {}} if ml_enabled else None,
        )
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
    kind = str(job["kind"])
    shadow = bool(job.get("shadow", True))
    track = await _load_track_with_local(track_id)
    if not track or not track.get("file_path"):
        await _set_job(job_id, state="failed", error="missing_local_v1", finished=True)
        return
    v1_path = Path(track["file_path"])
    if not v1_path.is_file():
        await _set_job(job_id, state="failed", error=f"v1_file_missing:{v1_path}", finished=True)
        return

    t_q0 = time.monotonic()
    await _set_job(job_id, state="collecting", started=True)
    pool = await providers.collect_candidates(track, kind, slsk_client)
    await _set_job(
        job_id,
        stage_metric={
            "stage": "collecting",
            "elapsed_ms": int((time.monotonic() - t_q0) * 1000),
            "pool_size": len(pool),
        },
    )
    if not pool:
        await _set_job(job_id, state="not_found", error="no_lossless_on_soulseek", finished=True)
        return

    v1_sha = await asyncio.to_thread(providers.sha256_file, v1_path)
    q_cancel = _job_cancel_checker(job_id)
    try:
        v1_lossless: lossless.LosslessAnalysis | None = await ml_subproc.analyze_lossless(
            v1_path, cache_key_sha=v1_sha, cancel_check=q_cancel
        )
    except ml_subproc.MLSubprocessError:
        v1_lossless = None
    staging_root = settings.uncensored_staging_dir / str(job_id)
    q_prof_dir = settings.replacement_cache_dir / "profiles" / str(job_id)

    for cand in pool[:3]:
        if await _is_job_cancelled(job_id):
            return
        db_id = await _upsert_candidate(job_id, 1, cand)
        cand["db_id"] = db_id
        staged, sha, meta, _reused = await _download_or_reuse_cand(
            job_id, cand, staging_root, slsk_client
        )
        if staged is None or sha is None:
            await _update_candidate_result(
                db_id,
                download_status="failed",
                reject_reason=str(meta.get("error") or "download_failed"),
            )
            continue
        try:
            la = await ml_subproc.analyze_lossless(staged, cache_key_sha=str(sha), cancel_check=q_cancel)
        except ml_subproc.MLSubprocessError as exc:
            la = lossless.LosslessAnalysis(
                verdict="invalid", decode_ok=False, reason=f"lossless_subproc:{exc.reason}"
            )
        eff, eff_why = lossless.compare_with_v1(la, v1_lossless, mode="quality_scan")
        dur_bad = False
        actual_dur = float(la.duration_sec or 0.0)
        v1_dur = float(track.get("duration_sec") or 0.0)
        if v1_dur > 0 and actual_dur > 0 and abs(actual_dur - v1_dur) > max(5.0, 0.04 * v1_dur):
            dur_bad = True
        reject: str | None = None
        if eff != "verified_clean":
            reject = f"lossless:{eff_why}"
        elif dur_bad:
            reject = f"q_dur_mismatch:{actual_dur:.1f}_vs_{v1_dur:.1f}"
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

        await _set_job(job_id, state="quality_check")
        try:
            q_res = await ml_subproc.analyze_pair(
                v1_path,
                staged,
                prof_path=q_prof_dir / f"q_{db_id}.json",
                ov_path=q_prof_dir / f"q_{db_id}_ov.png",
                zm_path=q_prof_dir / f"q_{db_id}_zm.png",
                title="",
                hint_s=None,
                v1_sha=v1_sha,
                cand_sha=str(sha),
                run_gate=False,
                render_images=False,
                cancel_check=q_cancel,
            )
        except ml_subproc.MLSubprocessError as exc:
            await _update_candidate_result(db_id, reject_reason=f"q_pair_subproc:{exc.reason}")
            continue
        ok_q, q_why = audio.check_q_same_song(q_res["profile"])
        await _save_pair(
            job_id, db_id, "Q", v1_sha, sha, "ok" if ok_q else q_why, q_res["profile"], None, None
        )
        if not ok_q:
            await _update_candidate_result(db_id, reject_reason=f"q_gate:{q_why}")
            continue

        has_prior = await _has_prior_version(track_id)
        # quality_scan is an automatic background improvement (not a user re-report),
        # so prior versions (e.g. earlier censored->MP3 replacement) do not force review;
        # user bad_quality re-reports still respect the repeat-report review rule.
        must_review = shadow or (kind == "bad_quality" and has_prior)
        evidence = {
            "quality_scan": "verified_clean_upgrade",
            "kind": kind,
            "lossless": eff,
            "q_gate": q_why,
            "shadow": shadow,
            "repeat_report": has_prior,
        }
        stage_metric = {
            "stage": "quality_check",
            "status": "accepted",
            "elapsed_ms": int((time.monotonic() - t_q0) * 1000),
            "q_gate": q_why,
        }
        if must_review:
            await _set_job(
                job_id,
                state="review",
                applied_candidate_id=db_id,
                evidence=evidence,
                stage_metric=stage_metric,
                finished=True,
            )
            return
        await _set_job(
            job_id,
            state="applying",
            applied_candidate_id=db_id,
            evidence=evidence,
            stage_metric=stage_metric,
        )
        fresh = await db.fetch_one("SELECT * FROM replacement_jobs WHERE id = :id", {"id": job_id})
        if fresh:
            await apply_job(fresh)
        return

    await _set_job(
        job_id,
        state="not_found",
        error="no_verified_lossless_upgrade",
        stage_metric={
            "stage": "quality_check",
            "status": "not_found",
            "elapsed_ms": int((time.monotonic() - t_q0) * 1000),
        },
        finished=True,
    )


async def _process_wrong_version_job(job: dict[str, Any], slsk_client: SoulseekClient) -> None:
    """Wrong-version pipeline: stripped query, ISRC/streaming duration hints, cluster + quality gates."""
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

    v1_dur = float(track.get("duration_sec") or 0.0)
    t_v0 = time.monotonic()
    await _set_job(job_id, state="collecting", started=True)
    pool = await providers.collect_candidates(track, "wrong_version", slsk_client)
    hints = await providers.fetch_streaming_durations(track_id)
    adj = selection.cluster_wrong_version_candidates(pool[:25], v1_dur, hints)
    ordered_cl = list(adj.get("original_candidates") or [])
    if not ordered_cl and adj.get("original_candidate"):
        ordered_cl = [adj["original_candidate"]]
    cluster_durs = [
        float(x["duration_sec"])
        for x in (adj.get("original_cluster") or ordered_cl)
        if float(x.get("duration_sec") or 0.0) > 0
    ]
    target_dur = float(statistics.median(cluster_durs)) if cluster_durs else 0.0
    cands = selection.pick_diverse_wrong_version_candidates(
        ordered_cl, pool, target_dur, limit=6
    )

    await _set_job(
        job_id,
        stage_metric={
            "stage": "collecting",
            "elapsed_ms": int((time.monotonic() - t_v0) * 1000),
            "pool_size": len(pool),
            "cluster_size": len(adj.get("original_cluster") or []),
            "target_candidates": len(cands),
            "target_duration_sec": round(target_dur, 2),
            "version_type": adj.get("version_type"),
        },
    )
    if adj.get("decision") != "original_candidate_found" or not cands:
        await _set_job(job_id, state="not_found", error="no_original_cluster_found", finished=True)
        return

    v1_sha = await asyncio.to_thread(providers.sha256_file, v1_path)
    v_cancel = _job_cancel_checker(job_id)
    staging_root = settings.uncensored_staging_dir / str(job_id)
    prof_dir = settings.replacement_cache_dir / "profiles" / str(job_id)
    tried = 0

    for idx, cand in enumerate(cands, 1):
        if await _is_job_cancelled(job_id):
            return
        tried += 1
        cand["candidate_id"] = f"c{idx:02d}"
        db_id = await _upsert_candidate(job_id, 1, cand)
        cand["db_id"] = db_id
        await _set_job(job_id, state="downloading")
        staged, sha, meta, _reused = await _download_or_reuse_cand(
            job_id, cand, staging_root, slsk_client
        )
        if staged is None or sha is None:
            await _update_candidate_result(
                db_id,
                download_status="failed",
                reject_reason=str(meta.get("error") or "download_failed"),
            )
            continue

        try:
            la = await ml_subproc.analyze_lossless(
                staged, cache_key_sha=str(sha), cancel_check=v_cancel
            )
        except ml_subproc.MLSubprocessError as exc:
            la = lossless.LosslessAnalysis(
                verdict="invalid", decode_ok=False, reason=f"lossless_subproc:{exc.reason}"
            )
        eff, eff_why = lossless.compare_with_v1(la, None, mode="censored")
        actual_dur = float(la.duration_sec or cand.get("duration_sec") or 0.0)

        w_reject: str | None = None
        if not la.decode_ok or la.verdict == "invalid":
            w_reject = f"lossless_invalid:{la.reason}"
        elif eff not in ("verified_clean", "honest_lossy"):
            w_reject = f"quality_rejected:{eff}:{eff_why}"
        elif actual_dur <= 0:
            w_reject = "duration_unknown_after_download"
        elif v1_dur > 0 and abs(actual_dur / v1_dur - 1.0) <= 0.02:
            w_reject = f"same_duration_as_v1:{actual_dur:.1f}s"
        elif target_dur > 0 and abs(actual_dur / target_dur - 1.0) > 0.04:
            w_reject = f"outside_cluster_duration:{actual_dur:.1f}_vs_{target_dur:.1f}"

        if w_reject is not None:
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
            continue

        await _set_job(job_id, state="quality_check")
        prof = None
        ok_v, why_v = False, "pair_not_run"
        try:
            q_res = await ml_subproc.analyze_pair(
                v1_path,
                staged,
                prof_path=prof_dir / f"v_{db_id}.json",
                ov_path=prof_dir / f"v_{db_id}_ov.png",
                zm_path=prof_dir / f"v_{db_id}_zm.png",
                title="",
                hint_s=None,
                v1_sha=v1_sha,
                cand_sha=str(sha),
                run_gate=False,
                render_images=False,
                cancel_check=v_cancel,
            )
            prof = q_res["profile"]
            ok_v, why_v = audio.check_version_pair(prof)
        except ml_subproc.MLSubprocessError as exc:
            why_v = f"pair_subproc:{exc.reason}"

        # If tempo differs (slowed / sped up), re-check after time-stretch alignment
        if not ok_v and v1_dur > 0 and abs(actual_dur / v1_dur - 1.0) > 0.03:
            try:
                q_res2 = await ml_subproc.analyze_pair(
                    v1_path,
                    staged,
                    prof_path=prof_dir / f"v_{db_id}_ts.json",
                    ov_path=prof_dir / f"v_{db_id}_ts_ov.png",
                    zm_path=prof_dir / f"v_{db_id}_ts_zm.png",
                    title="",
                    hint_s=None,
                    v1_sha=v1_sha,
                    cand_sha=str(sha),
                    run_gate=False,
                    render_images=False,
                    resample_ratio=(v1_dur / actual_dur),
                    cancel_check=v_cancel,
                )
                ok_v2, why_v2 = audio.check_version_pair(q_res2["profile"])
                if ok_v2:
                    ok_v, why_v, prof = True, f"tempo_aligned:{why_v2}", q_res2["profile"]
                else:
                    why_v = f"{why_v}|ts:{why_v2}"
            except ml_subproc.MLSubprocessError as exc:
                why_v = f"{why_v}|ts_err:{exc.reason}"

        if prof is not None:
            await _save_pair(
                job_id,
                db_id,
                "V",
                v1_sha,
                sha,
                "ok" if ok_v else "mismatch",
                prof,
                None,
                None,
            )
        await _update_candidate_result(
            db_id,
            staging_path=str(staged),
            sha256=sha,
            size_bytes=int(meta.get("bytes") or staged.stat().st_size),
            probe=la.to_dict(),
            lossless_info=la,
            download_status="ok",
            reject_reason=None if ok_v else f"version_gate:{why_v[:200]}",
        )
        if not ok_v:
            continue

        has_prior = await _has_prior_version(track_id)
        evidence = {
            "wrong_version": adj.get("version_type"),
            "ratio": adj.get("duration_ratio_v1_over_original"),
            "version_gate": why_v,
            "lossless": eff,
            "measured_duration_sec": round(actual_dur, 2),
            "target_duration_sec": round(target_dur, 2),
            "tried_candidates": tried,
            "shadow": shadow,
            "repeat_report": has_prior,
        }
        stage_metric = {
            "stage": "quality_check",
            "status": "accepted",
            "elapsed_ms": int((time.monotonic() - t_v0) * 1000),
            "tried_candidates": tried,
            "version_gate": why_v,
        }
        if shadow or has_prior:
            await _set_job(
                job_id,
                state="review",
                applied_candidate_id=db_id,
                evidence=evidence,
                stage_metric=stage_metric,
                finished=True,
            )
            return
        await _set_job(
            job_id,
            state="applying",
            applied_candidate_id=db_id,
            evidence=evidence,
            stage_metric=stage_metric,
        )
        fresh = await db.fetch_one("SELECT * FROM replacement_jobs WHERE id = :id", {"id": job_id})
        if fresh:
            await apply_job(fresh)
        return

    await _set_job(
        job_id,
        state="not_found",
        error="no_verified_original_candidate",
        stage_metric={
            "stage": "quality_check",
            "status": "not_found",
            "tried_candidates": tried,
            "elapsed_ms": int((time.monotonic() - t_v0) * 1000),
        },
        finished=True,
    )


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
    except ml_subproc.MLJobCancelled:
        log.info("replacement job %s cancelled during ML step", job_id)
    except ml_subproc.MLCapacityDeferred as exc:
        await _defer_job_for_capacity(job_id, str(exc))
    except Exception as exc:  # noqa: BLE001
        log.exception("replacement job %s failed", job_id)
        await _set_job(job_id, state="failed", error=repr(exc)[:1000], finished=True)
