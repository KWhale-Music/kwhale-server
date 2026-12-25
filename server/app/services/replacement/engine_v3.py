"""Deterministic replacement engine v3 (no LLM, no STT, no RoFormer).

Pipelines:
  * `censored` — wide pool from Soulseek + VK + SoundCloud, verified by GigaAM SSL
    frame-cosine curve + NumPy 30-150 Hz bass gate (`decide_uncensored`); best real
    audio quality among verified uncensored winners.
  * `wrong_version` (also receives merged `bad_quality`) — metadata consistency gate
    (DB vs file tags vs measured duration), clean title/artist -> catalog ISRC vote
    (Yandex/Deezer/ICM), duration from ISRC first (or mean of Yandex/Deezer/ICM), narrow
    ISRC-duration pool + best quality + censorship check; clean -> auto-apply with clean
    canonical tags & metadata, censorship divergence -> uncens pipeline branch.
  * `quality_scan` (night) — worst measured quality tracks searched on Soulseek, real
    clean lossless improvement + ISRC duration tolerance + no-silence-padding tail +
    zero-divergence embedding check vs V1; auto-replace with rollback quarantine.

Soulseek health is actively supervised (reconnect via `PUT /server`, hard restart via
session JWT); jobs never burn `not_found` or cooldowns while Soulseek is down. Embeddings
are cached per sha256 and auto-cleaned after each job. Full 100% report is stored in
`replacement_jobs.metrics.report` (and key summary in `evidence`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ... import db
from ...config import settings
from .. import library, lossless
from ..identity import identity_hash
from . import verifier
from .connectors_v3 import AUDIO_EXTS, ConnectorStreamAdapter, SoulseekAdapter
from .media_utils import ffprobe_info, sha256_file, tail_rms_db
from .metadata_ref import evaluate_metadata_gate, resolve_reference
from .selection import artist_sim, title_sim

log = logging.getLogger("kwhale.replacement.engine_v3")

MIME_BY_EXT = {
    ".flac": "audio/flac", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
    ".aac": "audio/aac", ".wav": "audio/wav", ".ogg": "audio/ogg",
    ".opus": "audio/opus", ".aiff": "audio/aiff",
}
_ALLOWED_LOSSLESS_DB = {"verified_clean", "suspect_lossy_source", "invalid", "not_lossless", "noise_fake"}

_TAG_PATTERNS = {
    "explicit": re.compile(r"\b(?:explicit|uncensored)\b", re.I),
    "clean": re.compile(r"\b(?:clean|radio\s*edit|censored)\b", re.I),
    "remix": re.compile(r"\b(?:remix|rework|bootleg)\b", re.I),
    "live": re.compile(r"\b(?:live|concert)\b", re.I),
    "cover": re.compile(r"\b(?:cover|karaoke)\b", re.I),
    "slowed": re.compile(r"\b(?:slowed|reverb)\b", re.I),
    "speed_up": re.compile(r"\b(?:speed\s*up|sped\s*up|spedup|nightcore)\b", re.I),
    "instrumental": re.compile(r"\b(?:instrumental|minus)\b", re.I),
    "dirty": re.compile(r"\bdirty\b", re.I),
}


# ══════════════════════════════════════════════════════════════════════════════
# Pure pool functions (unit-testable without DB or network)
# ══════════════════════════════════════════════════════════════════════════════


def slsk_basename_stem(filename: str | None) -> str:
    base = (filename or "").replace("\\", "/").split("/")[-1]
    stem = re.sub(r"\.[A-Za-z0-9]{2,5}$", "", base)
    return stem.strip()


def tags_in_text(text: str | None) -> dict[str, bool]:
    s = text or ""
    return {k: bool(rx.search(s)) for k, rx in _TAG_PATTERNS.items()}


def mode_duration_tol(mode: str) -> float:
    if mode == "quality":
        return float(settings.replacement_quality_dur_tol_s)
    return float(settings.replacement_wrong_version_dur_tol_s)


def prefilter_reason(
    cand: dict[str, Any], ref_dur: float | None, mode: str, *, ignored_sizes: set[int] | None = None
) -> str | None:
    """Only junk / duration-window drops; never bitrate or version-word bans."""
    ext = str(cand.get("ext") or "").lower().lstrip(".")
    if ext not in AUDIO_EXTS:
        return "non_audio_ext"
    dur = float(cand.get("duration_sec") or 0.0)
    if 0 < dur < 20.0:
        return f"preview_under_20s:{dur:.1f}"
    if ignored_sizes:
        sz = int((cand.get("origin") or {}).get("size") or 0)
        if sz > 0 and sz in ignored_sizes:
            return "previously_rejected_size"
    if ref_dur and ref_dur > 0 and dur > 0:
        win = max(0.25 * ref_dur, 15.0) if mode == "uncensored" else mode_duration_tol(mode)
        if abs(dur - ref_dur) > win:
            return f"declared_duration_outside_window:{dur:.1f}_vs_{ref_dur:.1f}"
    return None


def priority_score(
    cand: dict[str, Any], clean_title: str, clean_artists: list[str], ref_dur: float | None, mode: str
) -> float:
    """Priority order (never hard-drop): title/artist match on basename only + duration + tags."""
    is_slsk = cand.get("source") == "soulseek"
    basename = slsk_basename_stem((cand.get("origin") or {}).get("filename") or cand.get("title"))
    title_text = (cand.get("title") or "") if not is_slsk else basename
    t_sim = title_sim(clean_title, title_text)
    a_sim = (
        artist_sim(clean_artists, [], filename=basename)
        if is_slsk
        else artist_sim(clean_artists, list(cand.get("artists") or []), filename="")
    )

    score = 40.0 * t_sim + 25.0 * a_sim
    dur = float(cand.get("duration_sec") or 0.0)
    if ref_dur and ref_dur > 0 and dur > 0:
        win = max(0.25 * ref_dur, 15.0) if mode == "uncensored" else max(mode_duration_tol(mode) * 3.0, 8.0)
        closeness = max(0.0, 1.0 - abs(dur - ref_dur) / win)
        score += 20.0 * closeness

    tags = tags_in_text(f"{title_text} {slsk_basename_stem((cand.get('origin') or {}).get('filename'))}")
    if mode == "uncensored":
        if tags["explicit"] or tags["dirty"]:
            score += 18.0
        if tags["clean"]:
            score -= 22.0
    elif mode == "wrong_version":
        if tags["explicit"] or tags["dirty"]:
            score += 6.0
        if tags["clean"]:
            score -= 4.0
    if tags["remix"]:
        score -= 35.0 if mode != "uncensored" else 16.0
    if tags["live"]:
        score -= 35.0 if mode != "uncensored" else 14.0
    if tags["cover"]:
        score -= 40.0 if mode != "uncensored" else 14.0
    if tags["slowed"] or tags["speed_up"]:
        score -= 45.0 if mode != "uncensored" else 22.0
    if tags["instrumental"]:
        score -= 50.0

    # Small tie-break only — bitrate/lossless NEVER a pre-gate
    ext = str(cand.get("ext") or "").lower().lstrip(".")
    if ext in ("flac", "wav", "alac"):
        score += 6.0 if mode != "quality" else 14.0
    br = cand.get("bitrate_kbps")
    if isinstance(br, (int, float)) and br > 0:
        score += 3.0 * min(float(br) / 320.0, 1.2)
    return round(score, 3)


def real_quality_rank(
    la: dict[str, Any], ref_dur: float | None, measured_dur: float | None
) -> tuple[float, float, float]:
    """Rank verified candidates: clean lossless > clean high-bitrate lossy > honest MP3 > suspect lossless."""
    verdict = str(la.get("verdict") or "")
    codec = str(la.get("codec") or "").lower()
    br = float(la.get("bitrate_kbps") or 0.0)
    lossless_set = {c.lower() for c in lossless.LOSSLESS_CODECS}
    if la.get("noise_fake") or verdict in ("noise_fake", "invalid"):
        tier = 0.0
    elif verdict == "verified_clean" and codec in lossless_set:
        tier = 400.0 + min(float(la.get("bit_depth") or 16), 32.0) + min(float(la.get("sample_rate") or 44100) / 48000.0, 4.0)
    elif verdict in ("verified_clean", "not_lossless"):
        # Honest MP3 even below 192 kbps (e.g. 162 kbps VBR) ranks above fake lossless
        tier = 250.0 + min(br, 2000.0) / 10.0
    else:  # suspect_lossy_source
        tier = 60.0 + min(br, 2000.0) / 20.0
    dur_pen = -abs(float(measured_dur or 0.0) - float(ref_dur or 0.0))
    return (round(tier, 3), round(br, 1), round(dur_pen, 2))


def round_robin_sources(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Interleave candidates across sources while keeping priority order within each source."""
    order = ["soulseek", "vk", "soundcloud"]
    for c in pool:
        s = str(c.get("source") or "")
        if s not in order:
            order.append(s)
    groups: dict[str, list[dict[str, Any]]] = {s: [] for s in order}
    for c in pool:
        groups.setdefault(str(c.get("source")), []).append(c)
    out: list[dict[str, Any]] = []
    idx = 0
    while True:
        added = False
        for s in order:
            lst = groups.get(s) or []
            if idx < len(lst):
                out.append(lst[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def group_soulseek_candidates(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse identical Soulseek file copies on multiple peers into one group with fallbacks."""
    from .connectors_v3 import _peer_sort_key

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for it in raw_items:
        ext = str(it.get("ext") or "").lower().lstrip(".")
        sz = int(it.get("size") or 0)
        dur = float(it.get("length_sec") or 0.0)
        stem = slsk_basename_stem(it.get("filename"))
        key: tuple[Any, ...] = ("sz", sz, ext) if sz > 0 else ("dur", int(round(dur)), ext, stem.lower()[:35])
        groups.setdefault(key, []).append(it)

    out: list[dict[str, Any]] = []
    for key in sorted(groups.keys(), key=lambda k: str(k)):
        peers = sorted(groups[key], key=_peer_sort_key)
        prim = peers[0]
        fn = str(prim.get("filename") or "")
        stem = slsk_basename_stem(fn)
        dur = float(prim.get("length_sec") or 0.0)
        ext = str(prim.get("ext") or "flac").lower()
        fallbacks = [
            {
                "username": p.get("username"), "filename": p.get("filename"), "size": p.get("size") or 0,
                "has_free_upload_slot": p.get("has_free_upload_slot"),
                "queue_length": p.get("queue_length"), "upload_speed": p.get("upload_speed"),
            }
            for p in peers[1:11]
        ]
        gid = hashlib.sha1(str(key).encode()).hexdigest()[:12]
        out.append(
            {
                "source": "soulseek", "external_ref": f"{prim.get('username')}::{fn}#g{gid}",
                "title": stem, "artists": [],
                "duration_sec": dur if dur > 0 else None, "bitrate_kbps": prim.get("bitrate_kbps"),
                "ext": ext, "quality_tier": 85 if ext in ("flac", "wav", "alac") else 65,
                "origin": {
                    "username": prim.get("username"), "filename": fn, "size": int(prim.get("size") or 0),
                    "length_sec": prim.get("length_sec"), "bitrate_kbps": prim.get("bitrate_kbps"),
                    "has_free_upload_slot": prim.get("has_free_upload_slot"),
                    "queue_length": prim.get("queue_length"), "upload_speed": prim.get("upload_speed"),
                    "ext": ext, "query": prim.get("query"), "peer_group_size": len(peers), "group_id": gid,
                },
                "fallback_peers": fallbacks,
            }
        )
    return out


def read_ram_budget_mb(
    meminfo_path: str = "/proc/meminfo",
    cgroup_max_path: str = "/sys/fs/cgroup/memory.max",
    cgroup_v1_max_path: str = "/sys/fs/cgroup/memory/memory.limit_in_bytes",
) -> dict[str, Any]:
    """Host MemAvailable and container cgroup memory limit (MB; None = unlimited)."""
    avail_mb: float | None = None
    try:
        for line in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                avail_mb = round(int(line.split()[1]) / 1024.0, 1)
                break
    except OSError:
        pass
    cg_mb: float | None = None
    for p in (cgroup_max_path, cgroup_v1_max_path):
        try:
            raw = Path(p).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if raw == "max":
            cg_mb = None
            break
        try:
            val = int(raw)
        except ValueError:
            continue
        if val < 1_000_000_000_000:  # ignore v1 unlimited sentinel
            cg_mb = round(val / (1024 * 1024), 1)
        break
    return {"host_mem_available_mb": avail_mb, "cgroup_limit_mb": cg_mb}


def ram_guard_blocker(
    min_host_mb: float = 3200.0, min_cgroup_mb: float = 3500.0, **paths: str
) -> dict[str, Any] | None:
    info = read_ram_budget_mb(**paths) if paths else read_ram_budget_mb()
    reasons: list[str] = []
    av = info.get("host_mem_available_mb")
    cg = info.get("cgroup_limit_mb")
    if av is not None and av < min_host_mb:
        reasons.append(f"host_mem_available:{av}MB<{min_host_mb:.0f}MB")
    if cg is not None and cg < min_cgroup_mb:
        reasons.append(f"cgroup_limit:{cg}MB<{min_cgroup_mb:.0f}MB")
    if reasons:
        return {**info, "reasons": reasons, "min_host_mb": min_host_mb, "min_cgroup_mb": min_cgroup_mb}
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Job context & DB persistence
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class V3Context:
    job: dict[str, Any]
    job_id: int
    track_id: int
    kind: str
    shadow: bool
    track: dict[str, Any]
    v1_path: Path
    v1_sha: str = ""
    probe_v1: dict[str, Any] = field(default_factory=dict)
    soul: SoulseekAdapter | None = None
    runner: verifier.GigaAMRunner | None = None
    store: verifier.EmbeddingStore = field(default_factory=verifier.EmbeddingStore)
    work_dir: Path = Path("/tmp")
    staging_dir: Path = Path("/tmp")
    used_shas: set[str] = field(default_factory=set)
    la_cache: dict[str, lossless.LosslessAnalysis] = field(default_factory=dict)
    la_sem: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(1))
    wv_diverged: list[dict[str, Any]] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)
    run_seq: int = 0
    t_start: float = field(default_factory=time.monotonic)

    async def cancel_check(self) -> bool:
        row = await db.fetch_one("SELECT state FROM replacement_jobs WHERE id = :i", {"i": self.job_id})
        return (not row) or str(row.get("state")) == "cancelled"

    async def analyze_lossless(self, path: Path, sha: str) -> lossless.LosslessAnalysis:
        if sha in self.la_cache:
            return self.la_cache[sha]
        async with self.la_sem:
            la = await asyncio.to_thread(lossless.analyze_file, path)
        self.la_cache[sha] = la
        return la


async def _write_job(
    job_id: int,
    *,
    state: str | None = None,
    report: dict[str, Any] | None = None,
    report_patch: dict[str, Any] | None = None,
    error: str | None = None,
    clear_error: bool = False,
    applied_candidate_id: int | None = None,
    applied_version_id: int | None = None,
    started: bool = False,
    finished: bool | None = None,
    run_after_sql: str | None = None,
    extra_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = await db.fetch_one("SELECT metrics, evidence FROM replacement_jobs WHERE id = :i", {"i": job_id})
    metrics = dict((row or {}).get("metrics") or {})
    evidence = dict((row or {}).get("evidence") or {})
    if report is not None:
        metrics["report"] = report
        evidence["summary"] = report.get("summary") or evidence.get("summary")
        if report.get("canonical_target") is not None:
            evidence["canonical_target"] = report["canonical_target"]
        if isinstance(report.get("reference"), dict):
            evidence["isrc"] = report["reference"].get("isrc")
    if report_patch:
        cur = dict(metrics.get("report") or {})
        cur.update(report_patch)
        metrics["report"] = cur
    if extra_metrics:
        metrics.update(extra_metrics)

    sets = ["updated_at = NOW()", "metrics = CAST(:m AS jsonb)", "evidence = CAST(:ev AS jsonb)"]
    params: dict[str, Any] = {
        "i": job_id,
        "m": json.dumps(metrics, ensure_ascii=False),
        "ev": json.dumps(evidence, ensure_ascii=False),
    }
    if state is not None:
        sets.append("state = :st")
        params["st"] = state
    if error is not None:
        sets.append("error = :err")
        params["err"] = str(error)[:2000]
    elif clear_error:
        sets.append("error = NULL")
    if applied_candidate_id is not None:
        sets.append("applied_candidate_id = :acid")
        params["acid"] = int(applied_candidate_id)
    if applied_version_id is not None:
        sets.append("applied_version_id = :avid")
        params["avid"] = int(applied_version_id)
    if started:
        sets.append("started_at = COALESCE(started_at, NOW())")
    if finished is True:
        sets.append("finished_at = NOW()")
    elif finished is False:
        sets.append("finished_at = NULL")
    if run_after_sql is not None:
        sets.append(f"run_after = {run_after_sql}")
    await db.execute(f"UPDATE replacement_jobs SET {', '.join(sets)} WHERE id = :i", params)
    return metrics


def _db_lossless_verdict(la_dict: dict[str, Any]) -> str:
    v = str(la_dict.get("verdict") or "invalid")
    if la_dict.get("noise_fake") or v == "noise_fake":
        return "noise_fake"
    return v if v in _ALLOWED_LOSSLESS_DB else "invalid"


async def _insert_pool_row(
    job_id: int, batch_no: int, cand: dict[str, Any], priority: float
) -> int:
    rows = await db.execute_returning(
        """
        INSERT INTO replacement_candidates
            (job_id, batch_no, source, external_ref, title, artists, duration_sec,
             bitrate_kbps, ext, quality_tier, origin, fallback_peers, download_status, reject_reason)
        VALUES
            (:job_id, :bn, :source, :ref, :title, :artists, :dur, :br, :ext, :tier,
             CAST(:origin AS jsonb), CAST(:fps AS jsonb), 'pending', NULL)
        ON CONFLICT (job_id, source, external_ref) DO UPDATE
        SET batch_no = EXCLUDED.batch_no, origin = EXCLUDED.origin,
            fallback_peers = EXCLUDED.fallback_peers, download_status = 'pending',
            reject_reason = NULL
        RETURNING id
        """,
        {
            "job_id": job_id, "bn": batch_no, "source": cand["source"], "ref": cand["external_ref"],
            "title": str(cand.get("title") or "")[:500], "artists": list(cand.get("artists") or []),
            "dur": cand.get("duration_sec"), "br": cand.get("bitrate_kbps"), "ext": cand.get("ext"),
            "tier": cand.get("quality_tier"),
            "origin": json.dumps({**dict(cand.get("origin") or {}), "priority_score": priority}, ensure_ascii=False),
            "fps": json.dumps(cand.get("fallback_peers") or [], ensure_ascii=False),
        },
    )
    return int(rows[0]["id"])


async def _update_cand_row(
    db_id: int, *,
    download_status: str | None = None,
    staging_path: str | None = None,
    sha256: str | None = None,
    size_bytes: int | None = None,
    duration_sec: float | None = None,
    bitrate_kbps: int | None = None,
    lossless_info: lossless.LosslessAnalysis | None = None,
    extra_probe: dict[str, Any] | None = None,
    reject_reason: str | None = None,
    clear_reject: bool = False,
) -> None:
    sets: list[str] = []
    params: dict[str, Any] = {"id": db_id}
    if download_status is not None:
        sets.append("download_status = :ds")
        params["ds"] = download_status
    for col, val in (
        ("staging_path", staging_path), ("sha256", sha256), ("bytes", size_bytes),
        ("duration_sec", duration_sec), ("bitrate_kbps", bitrate_kbps),
    ):
        if val is not None:
            sets.append(f"{col} = :{col}")
            params[col] = val
    if lossless_info is not None:
        la = lossless_info.to_dict()
        sets += ["lossless_verdict = :lv", "cutoff_hz = :cut", "cliff_db_per_khz = :clf", "hd_energy_ratio = :hd", "flac_md5_ok = :md5"]
        params.update({
            "lv": _db_lossless_verdict(la), "cut": la.get("cutoff_hz"), "clf": la.get("cliff_db_per_khz"),
            "hd": la.get("hd_energy_ratio"), "md5": la.get("flac_md5_ok"),
        })
        extra_probe = {**(extra_probe or {}), "lossless": la}
    if extra_probe is not None:
        sets.append("probe = COALESCE(probe, '{}'::jsonb) || CAST(:probe AS jsonb)")
        params["probe"] = json.dumps(extra_probe, ensure_ascii=False)
    if reject_reason is not None:
        sets.append("reject_reason = :rr")
        params["rr"] = str(reject_reason)[:600]
    elif clear_reject:
        sets.append("reject_reason = NULL")
    if not sets:
        return
    await db.execute(f"UPDATE replacement_candidates SET {', '.join(sets)} WHERE id = :id", params)


async def _save_enc_pair(
    job_id: int, cand_db_id: int, v1_sha: str, cand_sha: str, cmp_payload: dict[str, Any], verdict_info: dict[str, Any]
) -> None:
    curve = cmp_payload.get("curve") or {}
    p = curve.get("params") or {}
    prof = {
        "kind": "embedding_curve", "params": p,
        "duration_v1_s": curve.get("duration_v1_s"), "duration_cand_s": curve.get("duration_cand_s"),
        "t": curve.get("t") or [], "cos": curve.get("cos") or [],
        "intervals": curve.get("intervals") or [], "bass": cmp_payload.get("bass") or {},
        "decision": verdict_info, "verdict_cache_hit": bool(cmp_payload.get("verdict_cache_hit")),
    }
    base_params = {
        "job_id": job_id, "cid": cand_db_id, "v1_sha": v1_sha, "cand_sha": cand_sha,
        "pv": verifier.PARAMS_VERSION, "status": "ok", "lag": p.get("global_lag_s"),
        "corr": p.get("median_cos"), "profile": json.dumps(prof, ensure_ascii=False),
    }
    for pass_name in ("ENC", "Q"):
        try:
            await db.execute(
                """
                INSERT INTO replacement_pairs
                    (job_id, candidate_id, pass, v1_sha, cand_sha, params_version,
                     analysis_status, lag_sec, tempo_drift_sec, global_corr, profile, overview_path, zoom_path)
                VALUES (:job_id, :cid, :pname, :v1_sha, :cand_sha, :pv, :status, :lag, 0.0, :corr, CAST(:profile AS jsonb), NULL, NULL)
                ON CONFLICT (job_id, candidate_id, pass, params_version) DO UPDATE
                SET analysis_status = EXCLUDED.analysis_status, lag_sec = EXCLUDED.lag_sec,
                    global_corr = EXCLUDED.global_corr, profile = EXCLUDED.profile
                """,
                {**base_params, "pname": pass_name},
            )
            return
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if "check" in msg or "constraint" in msg:
                continue
            raise


async def _save_decision(
    job_id: int, batch_no: int, verdict: str, best_cand_db_id: int | None,
    cand_db_ids: list[int], reason: str, elapsed_s: float,
) -> None:
    for stage in ("embedding", "Q"):
        try:
            await db.execute(
                """
                INSERT INTO replacement_decisions
                    (job_id, batch_no, stage, candidate_ids, best_candidate_id, verdict,
                     confidence, events, reason, model, prompt_version, tokens, cost_usd, elapsed_s)
                VALUES
                    (:job_id, :bn, :stg, :cids, :best, :v, 'high', '[]'::jsonb, :reason,
                     'gigaam-multilingual_v2_ssl+numpy-bass', :pv, '{}'::jsonb, 0, :elapsed)
                """,
                {
                    "job_id": job_id, "bn": batch_no, "stg": stage, "cids": list(cand_db_ids or []),
                    "best": best_cand_db_id, "v": verdict[:200], "reason": str(reason or "")[:2000],
                    "pv": verifier.PARAMS_VERSION, "elapsed": round(float(elapsed_s), 3),
                },
            )
            return
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if "check" in msg or "constraint" in msg:
                continue
            raise


# ══════════════════════════════════════════════════════════════════════════════
# Pool collection & streaming download -> verify
# ══════════════════════════════════════════════════════════════════════════════

EvalFn = Callable[[int, dict[str, Any], Path, Any, lossless.LosslessAnalysis], Awaitable[dict[str, Any]]]


async def _collect_raw_pool(
    ctx: V3Context, ref: dict[str, Any], mode: str, adapters: list[Any],
    phase_report: dict[str, Any], ignored_sizes: set[int] | None = None,
) -> list[dict[str, Any]]:
    q1 = ref["clean_query"]["artist_title_q"] or ref["clean_query"]["title_only_q"]
    q2 = ref["clean_query"]["title_only_q"]

    conn_rep: dict[str, Any] = {}
    for a in adapters:
        h = await a.health()
        conn_rep[a.name] = {
            "kind": a.kind, "health_at_start": h.to_dict(), "queries": [],
            "raw_items": 0, "prefiltered_in": 0, "drop_reasons": {},
            "download_attempts": 0, "download_ok": 0, "download_failed": 0,
            "offline_skipped": 0, "verified_checked": 0, "verified_passed": 0,
        }
    phase_report["connectors"] = conn_rep

    async def _search_one_adapter(a: Any, query: str, round_no: int) -> list[dict[str, Any]]:
        if not query:
            return []
        if a.kind == "p2p":
            res = await a.search(query, limit=600)
            slsk_items = []
            if res.status == "ok":
                for it in res.items:
                    slsk_items.append({"source": "soulseek", "_raw_slsk": it, "ext": it.get("ext"), "duration_sec": it.get("length_sec")})
            conn_rep[a.name]["queries"].append({"round": round_no, "query": query, **res.to_dict()})
            if res.status != "ok" and res.status == "offline":
                try:
                    await a.supervisor_tick(write_status=True)
                except Exception:  # noqa: BLE001
                    pass
            if res.status == "ok":
                conn_rep[a.name]["raw_items"] += int(res.raw_count or len(res.items))
            return slsk_items

        res = await a.search(query, limit=25)
        conn_rep[a.name]["queries"].append({"round": round_no, "query": query, **res.to_dict()})
        if res.status != "ok":
            return []
        conn_rep[a.name]["raw_items"] += int(res.raw_count or len(res.items))
        out = []
        for it in res.items:
            c = dict(it)
            c["origin"] = dict(it.get("origin") or {})
            out.append(c)
        return out

    async def _run_round(queries: list[str], round_no: int) -> list[dict[str, Any]]:
        results = await asyncio.gather(*(_search_one_adapter(a, q, round_no) for a in adapters for q in queries[:1]))
        return [x for sub in results for x in sub]

    round1 = await _run_round([q1], 1)
    raw_all = list(round1)
    ref_dur = ref.get("ref_duration_s")
    pre1_count = sum(1 for c in round1 if prefilter_reason(c, ref_dur, mode, ignored_sizes=ignored_sizes) is None)
    slsk1_count = sum(1 for c in round1 if c.get("source") == "soulseek")
    q2_used = False
    if (pre1_count < 20 or (mode != "quality" and slsk1_count < 8)) and q2 and q2 != q1:
        raw_all.extend(await _run_round([q2], 2))
        q2_used = True

    seen_stream: set[tuple[str, str]] = set()
    dedup_stream: list[dict[str, Any]] = []
    for c in raw_all:
        if c.get("source") == "soulseek":
            continue
        key = (str(c["source"]), str(c["external_ref"]))
        if key in seen_stream:
            continue
        seen_stream.add(key)
        dedup_stream.append(c)
    slsk_all = [x["_raw_slsk"] for x in raw_all if x.get("source") == "soulseek" and "_raw_slsk" in x]
    combined = group_soulseek_candidates(slsk_all) + dedup_stream

    clean_title = ref["clean_query"]["title"]
    clean_artists = [ref["clean_query"]["artist"]] if ref["clean_query"]["artist"] else []
    passed_prefilter: list[dict[str, Any]] = []
    for c in combined:
        why = prefilter_reason(c, ref_dur, mode, ignored_sizes=ignored_sizes)
        src = str(c["source"])
        if why:
            top_why = why.split(":")[0]
            conn_rep[src]["drop_reasons"][top_why] = conn_rep[src]["drop_reasons"].get(top_why, 0) + 1
            continue
        c["priority_score"] = priority_score(c, clean_title, clean_artists, ref_dur, mode)
        c["tags"] = tags_in_text(str(c.get("title") or "") + " " + slsk_basename_stem((c.get("origin") or {}).get("filename")))
        conn_rep[src]["prefiltered_in"] += 1
        passed_prefilter.append(c)

    per_src: dict[str, list[dict[str, Any]]] = {}
    for c in passed_prefilter:
        per_src.setdefault(str(c["source"]), []).append(c)
    for lst in per_src.values():
        lst.sort(key=lambda x: (-float(x.get("priority_score") or 0), str(x.get("external_ref"))))
    pre_sorted = [c for s in ("soulseek", "vk", "soundcloud") for c in per_src.get(s, [])]
    ordered = round_robin_sources(pre_sorted)

    max_pool = int(settings.replacement_pool_size)
    pool = ordered[:max_pool]
    phase_report["pool"] = {
        "raw_after_grouping": len(combined), "after_prefilter": len(passed_prefilter),
        "queued_pool": len(pool), "truncated_by_max_pool": max(0, len(ordered) - max_pool),
        "by_source": {s: sum(1 for c in pool if c["source"] == s) for s in ("soulseek", "vk", "soundcloud")},
        "q1": q1, "q2_used": q2_used,
    }
    return pool


async def _execute_pool_phase(
    ctx: V3Context, *,
    mode: str,  # "uncensored" | "wrong_version" | "quality"
    ref: dict[str, Any],
    adapters: list[Any],
    evaluate_fn: EvalFn,
    stop_rule: Callable[[list[dict[str, Any]]], bool],
    phase_report: dict[str, Any],
    phase_key: str,
    ignored_sizes: set[int] | None = None,
    ignored_shas: set[str] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    ctx.run_seq += 1
    batch_no = max(int(ctx.job.get("batch_no") or 0), 0) + ctx.run_seq
    ctx.report.setdefault("runs", []).append({"batch_no": batch_no, "mode": mode, "phase_key": phase_key, "started_at": datetime.now(UTC).isoformat()})

    v1_warm_task = asyncio.create_task(
        ctx.runner.get_or_encode([{"sha": ctx.v1_sha, "path": str(ctx.v1_path)}], ctx.work_dir, ctx.cancel_check)
    )
    pool: list[dict[str, Any]] = []
    try:
        pool = await _collect_raw_pool(ctx, ref, mode, adapters, phase_report, ignored_sizes=ignored_sizes)
        await v1_warm_task
    except Exception:
        v1_warm_task.cancel()
        raise
    ctx.used_shas.add(ctx.v1_sha)
    ctx.report[phase_key] = phase_report

    if not pool:
        phase_report["summary_phase"] = {"status": "empty_pool", "elapsed_s": round(time.monotonic() - t0, 2)}
        return {"passers": [], "pool_size": 0, "phase_report": phase_report}

    await _write_job(ctx.job_id, state="downloading", report=ctx.report)

    entries: list[dict[str, Any]] = []
    for item in pool:
        db_id = await _insert_pool_row(ctx.job_id, batch_no, item, float(item.get("priority_score") or 0.0))
        entries.append({"item": item, "db_id": db_id})

    dl_queues: dict[str, asyncio.Queue[dict[str, Any]]] = {a.name: asyncio.Queue() for a in adapters}
    unrouted_sources = 0
    for e in entries:
        src_name = str(e["item"].get("source") or "")
        q = dl_queues.get(src_name)
        if q is not None:
            q.put_nowait(e)
        else:
            unrouted_sources += 1
            await _update_cand_row(int(e["db_id"]), download_status="failed", reject_reason=f"no_adapter_for_source:{src_name}")
    if unrouted_sources:
        log.warning("job %s batch %s: %d pool entries had no matching download adapter", ctx.job_id, batch_no, unrouted_sources)
    ready_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=4)
    stop_dl = asyncio.Event()
    budget = int(settings.replacement_download_budget)
    budget_lock = asyncio.Lock()
    stats = {
        "download_attempts": 0, "downloaded_ok": 0, "download_failed": 0,
        "offline_skipped": 0, "verified_checked": 0, "duplicate_sha_skipped": 0,
        "duration_rejected_after_dl": 0,
    }
    conn_rep: dict[str, Any] = phase_report["connectors"]
    seen_sha_paths: set[str] = set()
    ignored_shas = ignored_shas or set()
    soul_last_heal_mono = [0.0]
    ref_dur = ref.get("ref_duration_s")
    dur_tol_post = (
        max(0.25 * ref_dur, 15.0) if (mode == "uncensored" and ref_dur) else
        (mode_duration_tol(mode) + 1.0 if mode != "uncensored" and ref_dur else None)
    )

    async def _dl_worker(a: Any) -> None:
        is_soul = getattr(a, "kind", "") == "p2p"
        my_q = dl_queues[a.name]
        while not stop_dl.is_set():
            try:
                entry = my_q.get_nowait()
            except asyncio.QueueEmpty:
                return
            item = entry["item"]
            db_id = entry["db_id"]
            src = item["source"]
            if src != a.name:
                log.error("dl_worker %s received mismatched source %s (db_id=%s)", a.name, src, db_id)
                continue
            try:
                h = await a.health()
                if h.status != "ok":
                    stats["offline_skipped"] += 1
                    conn_rep[src]["offline_skipped"] += 1
                    await _update_cand_row(db_id, download_status="failed", reject_reason=f"source_offline:{h.status}:{h.reason[:80]}")
                    if is_soul and time.monotonic() - soul_last_heal_mono[0] > 60.0:
                        soul_last_heal_mono[0] = time.monotonic()
                        try:
                            await a.supervisor_tick(write_status=True)
                        except Exception:  # noqa: BLE001
                            pass
                    continue

                async with budget_lock:
                    if stats["download_attempts"] >= budget or stop_dl.is_set():
                        continue
                    stats["download_attempts"] += 1
                    conn_rep[src]["download_attempts"] += 1
                dl_budget_s = 240.0 if is_soul else 130.0
                dl_out = await a.download(item, ctx.staging_dir, budget_s=dl_budget_s)
                if dl_out.status != "ok" or not dl_out.path:
                    stats["download_failed"] += 1
                    conn_rep[src]["download_failed"] += 1
                    await _update_cand_row(db_id, download_status="failed", reject_reason=f"download_failed:{dl_out.error}")
                    continue

                local_path = Path(dl_out.path)
                measured_dur = float(dl_out.duration_sec or 0.0)
                await _update_cand_row(
                    db_id, download_status="ok", staging_path=str(local_path),
                    sha256=dl_out.sha256, size_bytes=dl_out.size_bytes,
                    duration_sec=measured_dur or None, bitrate_kbps=dl_out.bitrate_kbps,
                    extra_probe={"ffprobe_codec": dl_out.codec, "download_meta": dl_out.to_dict()},
                )

                if dur_tol_post and ref_dur and measured_dur > 0 and abs(measured_dur - ref_dur) > dur_tol_post:
                    stats["duration_rejected_after_dl"] += 1
                    await _update_cand_row(db_id, reject_reason=f"measured_duration_outside_window:{measured_dur:.1f}_vs_{ref_dur:.1f}")
                    continue
                if not dl_out.sha256:
                    await _update_cand_row(db_id, reject_reason="missing_sha256")
                    continue
                ctx.used_shas.add(str(dl_out.sha256))
                if str(dl_out.sha256) in ignored_shas or str(dl_out.sha256) in seen_sha_paths:
                    stats["duplicate_sha_skipped"] += 1
                    why_dup = "previously_rejected_sha256_in_track_memory" if str(dl_out.sha256) in ignored_shas else "duplicate_sha256_in_job"
                    await _update_cand_row(db_id, reject_reason=why_dup)
                    continue
                seen_sha_paths.add(str(dl_out.sha256))

                stats["downloaded_ok"] += 1
                conn_rep[src]["download_ok"] += 1
                pkg = {"entry": entry, "dl": dl_out, "path": local_path}
                while not stop_dl.is_set():
                    try:
                        await asyncio.wait_for(ready_q.put(pkg), timeout=2.0)
                        break
                    except TimeoutError:
                        continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("download worker error for job %s item %s: %s", ctx.job_id, item.get("external_ref"), exc)
                await _update_cand_row(db_id, download_status="failed", reject_reason=f"download_worker_exc:{type(exc).__name__}")

    worker_counts = {a.name: (2 if getattr(a, "kind", "") == "p2p" else 3) for a in adapters}
    producer_tasks = [
        asyncio.create_task(_dl_worker(a), name=f"repl_dl_{ctx.job_id}_{a.name}_{i}")
        for a in adapters for i in range(worker_counts[a.name])
    ]

    passers: list[dict[str, Any]] = []
    stopped_early = False
    v1_file = {"sha": ctx.v1_sha, "path": str(ctx.v1_path)}
    try:
        while True:
            if await ctx.cancel_check():
                raise asyncio.CancelledError("job cancelled in DB")
            try:
                first_pkg = await asyncio.wait_for(ready_q.get(), timeout=1.5)
            except TimeoutError:
                if all(t.done() for t in producer_tasks):
                    break
                continue
            batch_pkgs = [first_pkg]
            for _ in range(max(0, (ctx.runner.batch_size if ctx.runner else 4) - 1)):
                try:
                    batch_pkgs.append(ready_q.get_nowait())
                except asyncio.QueueEmpty:
                    break

            cand_files = [{"sha": str(p["dl"].sha256), "path": str(p["path"])} for p in batch_pkgs]
            try:
                await ctx.runner.get_or_encode([v1_file, *cand_files], ctx.work_dir, ctx.cancel_check)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("batch encode failed (individual pairs still attempted): %s", exc)

            for pkg in batch_pkgs:
                entry = pkg["entry"]
                dl_out = pkg["dl"]
                local_path = pkg["path"]
                item = entry["item"]
                db_id = int(entry["db_id"])
                src = item["source"]
                try:
                    la = await ctx.analyze_lossless(local_path, str(dl_out.sha256))
                    res = await evaluate_fn(db_id, item, local_path, dl_out, la)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    log.exception("candidate evaluation error job %s db_id %s", ctx.job_id, db_id)
                    res = {"passed": False, "label": "verifier_error", "reasons": [f"{type(exc).__name__}: {str(exc)[:200]}"], "already_recorded": False}

                stats["verified_checked"] += 1
                conn_rep[src]["verified_checked"] += 1
                if res.get("passed"):
                    res["db_id"] = db_id
                    res["item"] = item
                    res["dl"] = dl_out
                    res["path"] = str(local_path)
                    passers.append(res)
                    conn_rep[src]["verified_passed"] += 1
                    await _update_cand_row(db_id, clear_reject=True)
                elif not res.get("already_recorded"):
                    reasons = "; ".join(str(x) for x in (res.get("reasons") or []))[:420]
                    lbl = str(res.get("label") or "rejected")
                    await _update_cand_row(db_id, reject_reason=f"{lbl}: {reasons}"[:560])

                phase_report["live_progress"] = {
                    **stats, "pool_size": len(pool), "passers_so_far": len(passers),
                    "last_candidate": {"db_id": db_id, "source": src, "label": res.get("label"), "passed": bool(res.get("passed"))},
                    "elapsed_s": round(time.monotonic() - t0, 1),
                }
                ctx.report[phase_key] = phase_report
                await _write_job(ctx.job_id, report_patch={phase_key: phase_report})
                if stop_rule(passers):
                    stopped_early = True
                    stop_dl.set()
                    break
            if stopped_early:
                break
    finally:
        stop_dl.set()
        for t in producer_tasks:
            t.cancel()
        await asyncio.gather(*producer_tasks, return_exceptions=True)

    stop_reason = "early_stop_after_enough_passers" if stopped_early else (
        "download_budget_exhausted" if stats["download_attempts"] >= budget else "not_reached_from_pool"
    )
    await db.execute(
        """
        UPDATE replacement_candidates SET reject_reason = COALESCE(reject_reason, :rr)
        WHERE job_id = :j AND batch_no = :bn AND download_status = 'pending'
        """,
        {"j": ctx.job_id, "bn": batch_no, "rr": stop_reason},
    )
    phase_report["summary_phase"] = {
        "status": "done", "passers": len(passers), "stopped_early": stopped_early,
        "elapsed_s": round(time.monotonic() - t0, 2), **stats,
        "encoder_stats": dict(ctx.runner.stats) if ctx.runner else {},
    }
    ctx.report[phase_key] = phase_report
    return {"passers": passers, "pool_size": len(pool), **stats, "phase_report": phase_report}


# ══════════════════════════════════════════════════════════════════════════════
# Per-candidate evaluations
# ══════════════════════════════════════════════════════════════════════════════


async def _eval_uncens_candidate(
    ctx: V3Context, ref_dur: float | None, db_id: int, item: dict[str, Any], local_path: Path, dl_out: Any, la: lossless.LosslessAnalysis
) -> dict[str, Any]:
    la_d = la.to_dict()
    if not la.decode_ok or la.verdict == "invalid" or la.noise_fake or la.verdict == "noise_fake":
        await _update_cand_row(db_id, lossless_info=la, reject_reason=f"lossless_not_usable:{la.verdict}:{la.reason}"[:500])
        return {"passed": False, "label": "lossless_invalid_or_noise", "reasons": [la.reason or la.verdict], "already_recorded": True}
    measured_dur = float(la.duration_sec or dl_out.duration_sec or 0.0)
    if ref_dur and ref_dur > 0 and measured_dur > 0 and abs(measured_dur - ref_dur) > max(0.25 * ref_dur, 15.0):
        why = f"measured_duration_far_from_isrc:{measured_dur:.1f}_vs_{ref_dur:.1f}"
        await _update_cand_row(db_id, lossless_info=la, reject_reason=why)
        return {"passed": False, "label": "duration_mismatch", "reasons": [why], "already_recorded": True}

    cmp_p = await verifier.compute_pair_comparison(
        ctx.runner, {"sha": ctx.v1_sha, "path": str(ctx.v1_path)}, {"sha": dl_out.sha256, "path": str(local_path)},
        ctx.work_dir, ctx.cancel_check,
    )
    v = verifier.decide_uncensored(cmp_p["curve"], cmp_p["bass"])
    q_rank = real_quality_rank(la_d, ref_dur, measured_dur)
    await _update_cand_row(
        db_id, lossless_info=la, duration_sec=measured_dur or None,
        bitrate_kbps=dl_out.bitrate_kbps or int(la_d.get("bitrate_kbps") or 0) or None,
        extra_probe={"pair_median_cos": cmp_p["curve"]["params"]["median_cos"], "bass_med": cmp_p["bass"].get("bass_med_cos")},
    )
    if db_id:
        await _save_enc_pair(ctx.job_id, db_id, ctx.v1_sha, str(dl_out.sha256), cmp_p, v)
    return {
        "passed": bool(v["passed"]), "label": v["label"], "reasons": v["reasons"], "q_rank": q_rank,
        "quality_summary": {
            "lossless_verdict": la_d.get("verdict"), "codec": la_d.get("codec"),
            "bitrate_kbps": dl_out.bitrate_kbps or la_d.get("bitrate_kbps"),
            "duration_sec": round(measured_dur, 2) if measured_dur else None,
            "median_cos": cmp_p["curve"]["params"]["median_cos"],
            "intervals_count": len(cmp_p["curve"]["intervals"]), "bass_med_cos": cmp_p["bass"].get("bass_med_cos"),
        },
        "already_recorded": False,
    }


async def _eval_quality_candidate(
    ctx: V3Context, ref_dur: float | None, v1_la: lossless.LosslessAnalysis, db_id: int, item: dict[str, Any], local_path: Path, dl_out: Any, la: lossless.LosslessAnalysis
) -> dict[str, Any]:
    la_d = la.to_dict()
    measured_dur = float(la.duration_sec or dl_out.duration_sec or 0.0)
    tol = float(settings.replacement_quality_dur_tol_s)
    lossless_set = {c.lower() for c in lossless.LOSSLESS_CODECS}

    if ref_dur and measured_dur > 0 and abs(measured_dur - ref_dur) > tol:
        why = f"{measured_dur:.2f}s vs ISRC {ref_dur:.2f}s (tol {tol}s)"
        await _update_cand_row(db_id, lossless_info=la, reject_reason=f"duration_outside_isrc_tol:{why}")
        return {"passed": False, "label": "duration_outside_isrc_tol", "reasons": [why], "already_recorded": True}
    if (la.codec or "").lower() not in lossless_set or la.verdict != "verified_clean" or la.noise_fake:
        why = f"{la.verdict}/{la.codec} ({la.reason})"
        await _update_cand_row(db_id, lossless_info=la, reject_reason=f"not_clean_lossless:{why}"[:400])
        return {"passed": False, "label": "not_clean_lossless", "reasons": [why], "already_recorded": True}
    v1_is_lossy = (v1_la.codec or "").lower() not in lossless_set
    if not v1_is_lossy and la.bitrate_kbps and v1_la.bitrate_kbps and la.bitrate_kbps <= v1_la.bitrate_kbps and la.sample_rate == v1_la.sample_rate:
        why = f"bitrate {la.bitrate_kbps} <= v1 {v1_la.bitrate_kbps}"
        await _update_cand_row(db_id, lossless_info=la, reject_reason=f"no_real_quality_gain:{why}")
        return {"passed": False, "label": "no_real_quality_gain", "reasons": [why], "already_recorded": True}

    tail_db = await asyncio.to_thread(tail_rms_db, local_path, 5.0, measured_dur)
    if tail_db is not None and tail_db < -50.0:
        await _update_cand_row(db_id, lossless_info=la, reject_reason=f"tail_silence_padding:{tail_db}dBFS")
        return {"passed": False, "label": "tail_silence_padding", "reasons": [f"last_5s_rms={tail_db}dBFS (< -50 dBFS)"], "already_recorded": True}

    cmp_p = await verifier.compute_pair_comparison(
        ctx.runner, {"sha": ctx.v1_sha, "path": str(ctx.v1_path)}, {"sha": dl_out.sha256, "path": str(local_path)},
        ctx.work_dir, ctx.cancel_check,
    )
    v = verifier.decide_quality_clean(cmp_p["curve"], cmp_p["bass"])
    await _update_cand_row(
        db_id, lossless_info=la, duration_sec=measured_dur or None,
        extra_probe={"pair_median_cos": cmp_p["curve"]["params"]["median_cos"], "tail_5s_rms_db": tail_db},
    )
    if db_id:
        await _save_enc_pair(ctx.job_id, db_id, ctx.v1_sha, str(dl_out.sha256), cmp_p, v)
    if not v["passed"]:
        return {**v, "already_recorded": False}
    q_rank = real_quality_rank(la_d, ref_dur, measured_dur)
    return {
        "passed": True, "label": "quality_clean_upgrade", "reasons": v["reasons"], "q_rank": q_rank,
        "quality_summary": {
            "lossless_verdict": la_d.get("verdict"), "codec": la_d.get("codec"), "bitrate_kbps": la_d.get("bitrate_kbps"),
            "sample_rate": la_d.get("sample_rate"), "bit_depth": la_d.get("bit_depth"), "duration_sec": measured_dur,
            "tail_5s_rms_db": tail_db, "median_cos": cmp_p["curve"]["params"]["median_cos"], "intervals_count": 0,
        },
        "already_recorded": False,
    }


async def _eval_wv_candidate(
    ctx: V3Context, ref_dur: float | None, db_id: int, item: dict[str, Any], local_path: Path, dl_out: Any, la: lossless.LosslessAnalysis
) -> dict[str, Any]:
    la_d = la.to_dict()
    measured_dur = float(la.duration_sec or dl_out.duration_sec or 0.0)
    tol = float(settings.replacement_wrong_version_dur_tol_s) + 1.0
    if ref_dur and measured_dur > 0 and abs(measured_dur - ref_dur) > tol:
        why = f"measured_duration_outside_isrc_tol:{measured_dur:.1f}_vs_{ref_dur:.1f}"
        await _update_cand_row(db_id, lossless_info=la, reject_reason=why)
        return {"passed": False, "label": "duration_mismatch", "reasons": [why], "already_recorded": True}
    if not la.decode_ok or la.verdict == "invalid" or la.noise_fake or la.verdict == "noise_fake":
        why = f"{la.verdict}:{la.reason}"[:300]
        await _update_cand_row(db_id, lossless_info=la, reject_reason=f"lossless_invalid_or_noise:{why}")
        return {"passed": False, "label": "lossless_invalid_or_noise", "reasons": [la.reason or la.verdict], "already_recorded": True}

    cmp_p = await verifier.compute_pair_comparison(
        ctx.runner, {"sha": ctx.v1_sha, "path": str(ctx.v1_path)}, {"sha": dl_out.sha256, "path": str(local_path)},
        ctx.work_dir, ctx.cancel_check,
    )
    v = verifier.classify_wrong_version_pair(cmp_p["curve"], cmp_p["bass"])
    q_rank = real_quality_rank(la_d, ref_dur, measured_dur)
    is_direct = v["branch"] != "uncens_pipeline"
    await _update_cand_row(
        db_id, lossless_info=la, duration_sec=measured_dur or None,
        bitrate_kbps=dl_out.bitrate_kbps or int(la_d.get("bitrate_kbps") or 0) or None,
        extra_probe={"pair_median_cos": cmp_p["curve"]["params"]["median_cos"], "bass_med": cmp_p["bass"].get("bass_med_cos"), "wv_branch": v["branch"]},
    )
    if db_id:
        await _save_enc_pair(ctx.job_id, db_id, ctx.v1_sha, str(dl_out.sha256), cmp_p, v)
    if not is_direct:
        ctx.wv_diverged.append({"db_id": db_id, "source": item["source"], "quality_summary": {"median_cos": cmp_p["curve"]["params"]["median_cos"], "intervals": len(cmp_p["curve"]["intervals"])}})
        return {"passed": False, "label": "censorship_divergence", "reasons": v["reasons"], "already_recorded": True}
    return {
        "passed": True, "label": v["branch"], "branch": v["branch"], "reasons": v["reasons"], "q_rank": q_rank,
        "quality_summary": {
            "lossless_verdict": la_d.get("verdict"), "codec": la_d.get("codec"),
            "bitrate_kbps": dl_out.bitrate_kbps or la_d.get("bitrate_kbps"),
            "duration_sec": round(measured_dur, 2) if measured_dur else None,
            "median_cos_vs_v1": cmp_p["curve"]["params"]["median_cos"], "intervals_count": len(cmp_p["curve"]["intervals"]),
        },
        "already_recorded": False,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Apply
# ══════════════════════════════════════════════════════════════════════════════


async def apply_candidate_v3(job_id: int, cand_db_id: int, *, auto: bool = False) -> dict[str, Any]:
    """Apply chosen candidate atomically, quarantine old file, write clean tags/metadata."""
    job = await db.fetch_one("SELECT * FROM replacement_jobs WHERE id = :i", {"i": job_id})
    if not job:
        return {"applied": False, "error": "job_not_found"}
    track_id = int(job["track_id"])
    kind = str(job["kind"])
    cand = await db.fetch_one(
        "SELECT * FROM replacement_candidates WHERE id = :c AND job_id = :j", {"c": int(cand_db_id), "j": job_id}
    )
    report = dict((job.get("metrics") or {}).get("report") or {})
    if not cand or not cand.get("staging_path"):
        await _write_job(job_id, state="failed", error="candidate_staging_missing", finished=True)
        return {"applied": False, "error": "candidate_staging_missing"}
    staged = Path(str(cand["staging_path"]))
    if not staged.is_file():
        await _write_job(job_id, state="failed", error=f"staged_file_missing:{staged}", finished=True)
        return {"applied": False, "error": "staged_file_missing"}

    t_row = await db.fetch_one("SELECT * FROM tracks WHERE id = :i", {"i": track_id})
    if not t_row:
        await _write_job(job_id, state="failed", error="track_not_found", finished=True)
        return {"applied": False, "error": "track_not_found"}

    before_meta = {
        "title": t_row.get("title"), "artists": list(t_row.get("artists") or []),
        "album": t_row.get("album"), "year": t_row.get("year"), "isrc": t_row.get("isrc"),
        "duration_sec": t_row.get("duration_sec"), "identity_hash": t_row.get("identity_hash"),
    }
    identity_updated = False

    if kind in ("wrong_version", "bad_quality"):
        ref_info = dict(report.get("reference") or {})
        canon = dict(ref_info.get("canonical") or (job.get("evidence") or {}).get("canonical_target") or {})
        nt = str(canon.get("title") or "").strip() or str(before_meta["title"] or "")
        na = [str(a) for a in (canon.get("artists") or before_meta["artists"] or []) if a]
        nisrc = ref_info.get("isrc") or before_meta.get("isrc")
        new_ih = identity_hash(nt, na)
        others = await db.fetch_all(
            """
            SELECT t.id, t.title, t.duration_sec, t.isrc FROM tracks t
            WHERE t.identity_hash = :h AND t.id <> :tid
              AND EXISTS (SELECT 1 FROM track_sources s WHERE s.track_id = t.id AND s.connector = 'local' AND s.available = TRUE)
            LIMIT 5
            """,
            {"h": new_ih, "tid": track_id},
        )
        ref_dur_num = float(ref_info.get("ref_duration_s") or 0.0)
        real_collision = []
        for o in others:
            od = float(o.get("duration_sec") or 0.0)
            same_isrc = bool(nisrc and o.get("isrc") and str(o.get("isrc")).upper() == str(nisrc).upper())
            dur_close = bool(ref_dur_num > 0 and od > 0 and abs(od - ref_dur_num) <= 15.0)
            if same_isrc or dur_close or not ref_dur_num:
                real_collision.append({"track_id": int(o["id"]), "title": o.get("title"), "duration_sec": o.get("duration_sec")})
        if real_collision:
            report["apply"] = {
                "applied": False, "auto": auto, "review_reason": "metadata_identity_collision",
                "collision_tracks": real_collision,
                "proposed_metadata": {"title": nt, "artists": na, "isrc": nisrc},
            }
            await _write_job(
                job_id, state="review", report=report, applied_candidate_id=int(cand_db_id),
                clear_error=True, finished=True, extra_metrics={"before_metadata": before_meta},
            )
            await _save_decision(job_id, int(job.get("batch_no") or 1), "review_identity_collision", int(cand_db_id), [int(cand_db_id)], f"Дубликат карточки: {real_collision}", 0.0)
            return report["apply"]

        await db.execute(
            """
            UPDATE tracks SET title = :t, artists = :a, album = :al, isrc = :isrc,
                year = COALESCE(:yr, year), identity_hash = :ih WHERE id = :i
            """,
            {
                "t": nt, "a": na, "al": canon.get("album") or before_meta.get("album"),
                "isrc": nisrc, "yr": canon.get("year") or before_meta.get("year"), "ih": new_ih, "i": track_id,
            },
        )
        identity_updated = True
    else:
        # quality_scan / censored: never touch title/artists/identity_hash; fill missing ISRC only
        isrc_fill = (report.get("reference") or {}).get("isrc") or before_meta.get("isrc")
        if isrc_fill and not before_meta.get("isrc"):
            await db.execute("UPDATE tracks SET isrc = :isrc WHERE id = :i", {"isrc": isrc_fill, "i": track_id})

    await _write_job(
        job_id, state="applying", applied_candidate_id=int(cand_db_id), report=report,
        extra_metrics={"before_metadata": before_meta},
    )
    t0 = time.monotonic()
    ext = staged.suffix.lower() or ".mp3"
    mime = MIME_BY_EXT.get(ext, "audio/mpeg")
    tmp_incoming = library.staging_dir() / f"repl-{job_id}-{uuid.uuid4().hex[:8]}{ext}"
    try:
        await asyncio.to_thread(shutil.copy2, staged, tmp_incoming)
        replaced = await library.replace_track_file(
            track_id, tmp_incoming, mime, quarantine_reason=kind[:32], permanent=False,
            job_id=job_id, update_duration=True, rebuild_transcodes=True,
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("apply failed for job %s", job_id)
        report["apply"] = {"applied": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}", "auto": auto}
        await _write_job(job_id, state="failed", error=f"apply_error:{exc}", report=report, finished=True)
        return report["apply"]
    finally:
        tmp_incoming.unlink(missing_ok=True)

    after_row = await db.fetch_one("SELECT title, artists, album, year, isrc, duration_sec, identity_hash FROM tracks WHERE id = :i", {"i": track_id})
    after_meta = {
        "title": after_row.get("title"), "artists": list(after_row.get("artists") or []),
        "album": after_row.get("album"), "year": after_row.get("year"), "isrc": after_row.get("isrc"),
        "duration_sec": after_row.get("duration_sec"), "identity_hash": after_row.get("identity_hash"),
    } if after_row else before_meta

    await db.execute(
        "UPDATE censorship_reports SET status = 'resolved', updated_at = NOW() WHERE track_id = :t AND status = 'pending'",
        {"t": track_id},
    )
    vid = replaced.get("versionId")
    report["apply"] = {
        "applied": True, "auto": bool(auto), "elapsed_ms": int((time.monotonic() - t0) * 1000),
        "version_id": vid, "file_path": replaced.get("filePath"), "codec": replaced.get("codec"),
        "bitrate_kbps": replaced.get("bitrateKbps"), "quarantined": replaced.get("quarantined"),
        "identity_updated": identity_updated, "before_metadata": before_meta, "after_metadata": after_meta,
        "rollback_endpoint": f"/admin/api/replacements/versions/{vid}/rollback" if vid else None,
    }
    report["summary"] = {
        "state": "applied", "auto_applied": bool(auto), "branch": report.get("branch"),
        "chosen_candidate_id": int(cand_db_id), "source": cand.get("source"),
        "version_id": vid, "isrc": after_meta.get("isrc"),
    }
    await _write_job(
        job_id, state="applied", report=report, applied_candidate_id=int(cand_db_id),
        applied_version_id=int(vid) if isinstance(vid, int) else None, finished=True, clear_error=True,
    )
    await _save_decision(
        job_id, int(job.get("batch_no") or 1), "applied_auto" if auto else "applied_manual",
        int(cand_db_id), [int(cand_db_id)], f"Заменено на кандидата #{cand_db_id} ({cand.get('source')}); version_id={vid}", time.monotonic() - t0,
    )
    return report["apply"]


# ══════════════════════════════════════════════════════════════════════════════
# Night quality reject memory (auto-night only)
# ══════════════════════════════════════════════════════════════════════════════


def _night_mem_path(track_id: int) -> Path:
    return Path(settings.replacement_cache_dir) / "night_quality_rejects" / f"{track_id}.json"


def load_night_reject_memory(track_id: int) -> dict[str, Any]:
    p = _night_mem_path(track_id)
    if not p.is_file():
        return {"shas": [], "sizes": []}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return {"shas": list(d.get("shas") or [])[-300:], "sizes": [int(x) for x in (d.get("sizes") or [])[-300:]]}
    except Exception:  # noqa: BLE001
        return {"shas": [], "sizes": []}


def save_night_reject_memory(track_id: int, shas: list[str], sizes: list[int]) -> None:
    p = _night_mem_path(track_id)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        shas_m = list(dict.fromkeys(shas))[-300:]
        sizes_m = list(dict.fromkeys(sizes))[-300:]
        p.write_text(json.dumps({"shas": shas_m, "sizes": sizes_m, "updated_at": datetime.now(UTC).isoformat()}), encoding="utf-8")
    except OSError:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline helpers & main entry
# ══════════════════════════════════════════════════════════════════════════════


async def _build_stream_adapters(include_soul: bool) -> tuple[list[Any], SoulseekAdapter | None]:
    soul = SoulseekAdapter() if include_soul else None
    adapters: list[Any] = []
    if soul is not None and soul.configured():
        adapters.append(soul)
    adapters.append(ConnectorStreamAdapter("vk", max_parallel=3))
    adapters.append(ConnectorStreamAdapter("soundcloud", max_parallel=3))
    return adapters, soul


async def _close_adapters(*adapters: Any) -> None:
    seen: set[int] = set()
    for a in adapters:
        if a is None or id(a) in seen:
            continue
        seen.add(id(a))
        close = getattr(a, "aclose", None)
        if close:
            try:
                await close()
            except Exception:  # noqa: BLE001
                pass


async def _uncens_core(
    ctx: V3Context, ref: dict[str, Any], phase_report: dict[str, Any], *, include_soul: bool = True, phase_key: str = "uncens_phase"
) -> dict[str, Any]:
    adapters, soul = await _build_stream_adapters(include_soul=include_soul)
    ref_dur = ref.get("ref_duration_s")
    lossless_set = {c.lower() for c in lossless.LOSSLESS_CODECS}
    try:
        res = await _execute_pool_phase(
            ctx, mode="uncensored", ref=ref, adapters=adapters,
            evaluate_fn=lambda db_id, item, p, dl, la: _eval_uncens_candidate(ctx, ref_dur, db_id, item, p, dl, la),
            stop_rule=lambda passers: (
                any(p["quality_summary"].get("lossless_verdict") == "verified_clean" and str(p["quality_summary"].get("codec") or "").lower() in lossless_set for p in passers)
                or len(passers) >= 2
            ),
            phase_report=phase_report, phase_key=phase_key,
        )
    finally:
        await _close_adapters(*adapters, soul)
    passers = res["passers"]
    winner = max(passers, key=lambda p: (tuple(p.get("q_rank") or (0, 0, 0)), float(p["item"].get("priority_score") or 0))) if passers else None
    phase_report["passers_summaries"] = [
        {"db_id": p["db_id"], "source": p["item"]["source"], "title": p["item"].get("title"), **p["quality_summary"]} for p in passers
    ]
    phase_report["winner_db_id"] = winner["db_id"] if winner else None
    phase_report["chosen_summary"] = winner["quality_summary"] if winner else None
    ctx.report[phase_key] = phase_report
    return {"winner": winner, "passers": passers, "phase_report": phase_report}


def _make_summary(ctx: V3Context, winner: dict[str, Any] | None, outcome: str) -> dict[str, Any]:
    return {
        "state": outcome, "branch": ctx.report.get("branch"), "engine": "v3_deterministic",
        "chosen_candidate_id": winner["db_id"] if winner else None,
        "source": winner["item"]["source"] if winner else None,
        "isrc": (ctx.report.get("reference") or {}).get("isrc"),
        "ref_duration_s": (ctx.report.get("reference") or {}).get("ref_duration_s"),
        "total_elapsed_s": round(time.monotonic() - ctx.t_start, 2),
    }


async def _finish_not_found_or_retry(ctx: V3Context, include_soul: bool, reason: str, phase_report: dict[str, Any]) -> None:
    conn_rep = (phase_report or {}).get("connectors") or {}
    any_source_ok = any(any(q.get("status") == "ok" for q in (c.get("queries") or [])) for c in conn_rep.values())
    row = await db.fetch_one("SELECT metrics FROM replacement_jobs WHERE id = :i", {"i": ctx.job_id})
    infra_retries = int(((row or {}).get("metrics") or {}).get("infra_retries") or 0)
    if not any_source_ok and infra_retries < 8:
        ctx.report["summary"] = {"state": "requeued_infra_offline", "infra_retries": infra_retries + 1, "reason": reason}
        await _write_job(
            ctx.job_id, state="queued", report=ctx.report, error="all_sources_unavailable_requeued",
            finished=False, run_after_sql="NOW() + INTERVAL '5 minutes'", extra_metrics={"infra_retries": infra_retries + 1},
        )
        return
    ctx.report["summary"] = {
        "state": "not_found", "reason": reason, "any_source_ok": any_source_ok,
        "soulseek_included": include_soul, "partial_sources": (not include_soul),
    }
    await _write_job(
        ctx.job_id, state="not_found", report=ctx.report,
        error=None if include_soul else f"{reason};soulseek_offline_bypassed", finished=True, clear_error=include_soul,
    )


async def process_job_v3(job: dict[str, Any], soul_adapter: SoulseekAdapter | None = None) -> None:
    job_id = int(job["id"])
    track_id = int(job["track_id"])
    kind = str(job.get("kind") or "")
    state = str(job.get("state") or "")

    if state == "applying":
        await apply_candidate_v3(job_id, int(job.get("applied_candidate_id") or 0), auto=False)
        return

    track = await db.fetch_one(
        """
        SELECT t.*, ts.file_path
        FROM tracks t
        LEFT JOIN LATERAL (
            SELECT file_path FROM track_sources
            WHERE track_id = t.id AND connector = 'local' AND available = TRUE
            ORDER BY updated_at DESC LIMIT 1
        ) ts ON TRUE
        WHERE t.id = :t
        """,
        {"t": track_id},
    )
    report: dict[str, Any] = {
        "engine_version": "v3_deterministic", "job_id": job_id, "track_id": track_id, "kind": kind,
        "started_at": datetime.now(UTC).isoformat(),
        "llm_used": False, "roformer_used": False, "fckcensor_used": False,
    }
    v1_file_str = (track or {}).get("file_path")
    if not track or not v1_file_str or not Path(str(v1_file_str)).is_file():
        await _write_job(job_id, state="failed", error="missing_local_v1_file", report=report, finished=True)
        return
    v1_path = Path(str(v1_file_str))

    include_soul = True
    if kind in ("censored", "wrong_version", "bad_quality", "quality_scan"):
        soul = soul_adapter or SoulseekAdapter()
        if not soul.configured():
            include_soul = False
            report["soulseek_note"] = "SLSKD_URL not configured"
        else:
            sh = await soul.health(use_cache=False)
            if sh.status != "ok":
                try:
                    await soul.supervisor_tick(write_status=True)
                except Exception:  # noqa: BLE001
                    pass
                metrics_now = dict(job.get("metrics") or {})
                sw = dict(metrics_now.get("soulseek_wait") or {})
                first_wait_iso = sw.get("first_wait_at") or datetime.now(UTC).isoformat()
                try:
                    first_dt = datetime.fromisoformat(str(first_wait_iso).replace("Z", "+00:00"))
                    waited_s = (datetime.now(UTC) - first_dt.astimezone(UTC)).total_seconds()
                except ValueError:
                    waited_s = 0.0
                sw.update({
                    "first_wait_at": first_wait_iso, "last_wait_at": datetime.now(UTC).isoformat(),
                    "cycles": int(sw.get("cycles") or 0) + 1, "last_health": sh.to_dict(), "waited_s": round(waited_s, 1),
                })
                report["soulseek_wait"] = sw
                if kind == "quality_scan":
                    await _write_job(
                        job_id, state="queued", report=report, clear_error=True, finished=False,
                        run_after_sql="NOW() + INTERVAL '20 minutes'", extra_metrics={"soulseek_wait": sw},
                    )
                    if soul is not soul_adapter:
                        await soul.aclose()
                    return
                if waited_s < float(settings.replacement_soulseek_max_wait_s):
                    await _write_job(
                        job_id, state="queued", report=report, clear_error=True, finished=False,
                        run_after_sql="NOW() + INTERVAL '20 seconds'", extra_metrics={"soulseek_wait": sw},
                    )
                    if soul is not soul_adapter:
                        await soul.aclose()
                    return
                include_soul = False
                report["soulseek_skipped_after_wait_s"] = round(waited_s, 1)
        if soul is not soul_adapter:
            await soul.aclose()

    store = verifier.EmbeddingStore()
    runner = verifier.GigaAMRunner(store=store)
    work_dir = Path(settings.replacement_cache_dir) / "tmp" / f"job_{job_id}_{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    staging_root = Path(settings.uncensored_staging_dir) / str(job_id)
    staging_root.mkdir(parents=True, exist_ok=True)

    ctx = V3Context(
        job=job, job_id=job_id, track_id=track_id, kind=kind, shadow=bool(job.get("shadow", True)),
        track=track, v1_path=v1_path, work_dir=work_dir, staging_dir=staging_root,
        store=store, runner=runner, report=report,
    )

    try:
        ctx.v1_sha = await asyncio.to_thread(sha256_file, v1_path)
        ctx.probe_v1 = await asyncio.to_thread(ffprobe_info, v1_path)
        source_meta_rows = await db.fetch_all(
            "SELECT connector, external_id, title, artists, album, isrc, duration_sec FROM track_source_metadata WHERE track_id = :t",
            {"t": track_id},
        )
        ctx.report["v1"] = {
            "sha256": ctx.v1_sha, "file_duration_sec": ctx.probe_v1.get("duration_sec"), "codec": ctx.probe_v1.get("codec"),
            "bitrate_kbps": ctx.probe_v1.get("bitrate_kbps"), "db_duration_sec": track.get("duration_sec"),
            "db_title": track.get("title"), "db_artists": list(track.get("artists") or []), "db_isrc": track.get("isrc"),
        }
        await _write_job(ctx.job_id, state="collecting", report=ctx.report, started=True, clear_error=True)

        # RAM guard: never start heavy encoder when host or container budget is too tight
        import os as _os

        min_host = float(_os.environ.get("REPLACEMENT_MIN_HOST_AVAIL_MB", "1500"))
        min_cg = float(_os.environ.get("REPLACEMENT_MIN_CGROUP_RAM_MB", "1200"))
        ram_block = ram_guard_blocker(min_host, min_cg)
        if ram_block is not None:
            ctx.report["ram_wait"] = ram_block
            await _write_job(
                ctx.job_id, state="queued", report=ctx.report, clear_error=False,
                error="ram_budget_wait", finished=False,
                run_after_sql="NOW() + INTERVAL '5 minutes'", extra_metrics={"ram_wait": ram_block},
            )
            return

        if kind == "censored":
            ref = await resolve_reference(track, "censored", probe=ctx.probe_v1, source_meta_rows=source_meta_rows)
            ctx.report["reference"] = ref
            ctx.report["branch"] = "uncens"
            ures = await _uncens_core(ctx, ref, {}, include_soul=include_soul)
            winner = ures["winner"]
            ctx.report["summary"] = _make_summary(ctx, winner, "uncens_found" if winner else "not_found")
            if winner:
                chosen_db_id = int(winner["db_id"])
                if ctx.shadow:
                    ctx.report["summary"]["state"] = "review"
                    ctx.report["summary"]["review_reason"] = "shadow_mode"
                    await _save_decision(ctx.job_id, 1, "uncensored_review_shadow", chosen_db_id, [p["db_id"] for p in ures["passers"]], "Найден uncensored кандидат (shadow → review)", time.monotonic() - ctx.t_start)
                    await _write_job(ctx.job_id, state="review", report=ctx.report, applied_candidate_id=chosen_db_id, finished=True)
                else:
                    await apply_candidate_v3(ctx.job_id, chosen_db_id, auto=True)
            else:
                await _finish_not_found_or_retry(ctx, include_soul, "no_uncensored_candidate_verified", ures["phase_report"])

        elif kind in ("wrong_version", "bad_quality"):
            meta_gate = evaluate_metadata_gate(track, ctx.probe_v1, source_meta_rows)
            ctx.report["metadata_gate"] = meta_gate
            ref = await resolve_reference(track, "wrong_version", probe=ctx.probe_v1, metadata_gate=meta_gate, source_meta_rows=source_meta_rows)
            ctx.report["reference"] = ref
            ctx.report["canonical_target"] = ref.get("canonical")
            ctx.report["branch"] = "isrc_direct"
            await _write_job(ctx.job_id, state="downloading", report=ctx.report)

            adapters, soul = await _build_stream_adapters(include_soul=include_soul)
            try:
                ref_dur = ref.get("ref_duration_s")

                def _stop_wv(passers: list[dict[str, Any]]) -> bool:
                    for p in passers:
                        qs = p.get("quality_summary") or {}
                        if qs.get("lossless_verdict") == "verified_clean" and str(qs.get("codec") or "").lower() in {c.lower() for c in lossless.LOSSLESS_CODECS}:
                            return True
                    return len(passers) >= 2

                res_wv = await _execute_pool_phase(
                    ctx, mode="wrong_version", ref=ref, adapters=adapters,
                    evaluate_fn=lambda db_id, item, p, dl, la: _eval_wv_candidate(ctx, ref_dur, db_id, item, p, dl, la),
                    stop_rule=_stop_wv, phase_report={}, phase_key="wrong_version_phase",
                )
                passers_wv = res_wv["passers"]
                wv_winner = max(passers_wv, key=lambda p: (tuple(p.get("q_rank") or (0, 0, 0)), float(p["item"].get("priority_score") or 0))) if passers_wv else None
                wv_ph = res_wv["phase_report"]
                wv_ph["winner_db_id"] = wv_winner["db_id"] if wv_winner else None
                wv_ph["chosen_summary"] = wv_winner["quality_summary"] if wv_winner else None
            finally:
                await _close_adapters(*adapters, soul)

            if wv_winner is not None:
                chosen_db_id = int(wv_winner["db_id"])
                ctx.report["summary"] = _make_summary(ctx, wv_winner, "wrong_version_found")
                ctx.report["branch"] = "isrc_direct_auto_apply" if not ctx.shadow else "isrc_direct_shadow_review"
                if ctx.shadow:
                    ctx.report["summary"]["state"] = "review"
                    await _save_decision(ctx.job_id, 1, "wrong_version_review_shadow", chosen_db_id, [p["db_id"] for p in passers_wv], "Кандидат по ISRC в shadow → review", time.monotonic() - ctx.t_start)
                    await _write_job(ctx.job_id, state="review", report=ctx.report, applied_candidate_id=chosen_db_id, finished=True)
                else:
                    await apply_candidate_v3(ctx.job_id, chosen_db_id, auto=True)
            elif ctx.wv_diverged:
                ctx.report["branch"] = "uncens_fallback"
                ctx.report["uncens_fallback_reason"] = {
                    "diverged_candidates": ctx.wv_diverged[:10],
                    "note": "Кандидаты по длине ISRC показали расхождения с V1 на том же мастере -> запуск uncens поиска",
                }
                await _write_job(ctx.job_id, state="collecting", report=ctx.report)
                ures2 = await _uncens_core(ctx, ref, {}, include_soul=include_soul, phase_key="uncens_fallback")
                winner2 = ures2["winner"]
                if winner2:
                    chosen_db_id = int(winner2["db_id"])
                    ctx.report["summary"] = _make_summary(ctx, winner2, "uncens_fallback_found")
                    if ctx.shadow:
                        ctx.report["summary"]["state"] = "review"
                        await _write_job(ctx.job_id, state="review", report=ctx.report, applied_candidate_id=chosen_db_id, finished=True)
                    else:
                        await apply_candidate_v3(ctx.job_id, chosen_db_id, auto=True)
                else:
                    await _finish_not_found_or_retry(ctx, include_soul, "no_candidate_after_uncens_fallback", ures2["phase_report"])
            else:
                ctx.report["summary"] = _make_summary(ctx, None, "not_found")
                await _finish_not_found_or_retry(ctx, include_soul, "no_isrc_matching_uncensored_candidate", wv_ph)

        elif kind == "quality_scan":
            ref = await resolve_reference(track, "quality_scan", probe=ctx.probe_v1, source_meta_rows=source_meta_rows)
            ctx.report["reference"] = ref
            ctx.report["branch"] = "night_quality_scan"
            adapters, soul = await _build_stream_adapters(include_soul=include_soul)
            q_adapters = [a for a in adapters if a.name == "soulseek"]
            if not include_soul or not q_adapters:
                # Night quality is Soulseek-only: requeue cleanly rather than use other sources or fail
                await _close_adapters(*adapters, soul)
                await _write_job(
                    ctx.job_id, state="queued", report=ctx.report, error="soulseek_required_for_quality_scan",
                    clear_error=False, finished=False, run_after_sql="NOW() + INTERVAL '20 minutes'",
                )
                return
            v1_la = await ctx.analyze_lossless(ctx.v1_path, ctx.v1_sha)
            ctx.report["v1"]["lossless"] = v1_la.to_dict()
            mem = load_night_reject_memory(track_id)
            ph_q: dict[str, Any] = {}
            try:
                ref_dur = ref.get("ref_duration_s")
                res_q = await _execute_pool_phase(
                    ctx, mode="quality", ref=ref, adapters=q_adapters,
                    evaluate_fn=lambda db_id, item, p, dl, la: _eval_quality_candidate(ctx, ref_dur, v1_la, db_id, item, p, dl, la),
                    stop_rule=lambda passers: len(passers) >= 1, phase_report=ph_q, phase_key="quality_phase",
                    ignored_sizes={int(s) for s in mem["sizes"]}, ignored_shas=set(mem["shas"]),
                )
            finally:
                await _close_adapters(*adapters, soul)
            passers_q = res_q["passers"]
            q_winner = passers_q[0] if passers_q else None
            ctx.report["quality_memory_checked"] = {"known_bad_sizes": len(mem["sizes"]), "known_bad_shas": len(mem["shas"])}
            if q_winner:
                chosen_db_id = int(q_winner["db_id"])
                ctx.report["summary"] = _make_summary(ctx, q_winner, "quality_upgrade_found")
                if ctx.shadow:
                    ctx.report["summary"]["state"] = "review"
                    await _write_job(ctx.job_id, state="review", report=ctx.report, applied_candidate_id=chosen_db_id, finished=True)
                else:
                    ctx.report["night_quality_auto_applied"] = True
                    await apply_candidate_v3(ctx.job_id, chosen_db_id, auto=True)
            else:
                c_rows = await db.fetch_all(
                    "SELECT sha256, bytes FROM replacement_candidates WHERE job_id = :j AND download_status = 'ok'", {"j": ctx.job_id}
                )
                save_night_reject_memory(
                    track_id,
                    list(mem["shas"]) + [str(r["sha256"]) for r in c_rows if r.get("sha256")],
                    list(mem["sizes"]) + [int(r["bytes"]) for r in c_rows if r.get("bytes")],
                )
                await _finish_not_found_or_retry(ctx, include_soul, "no_clean_quality_upgrade_found", res_q["phase_report"])
        else:
            await _write_job(ctx.job_id, state="failed", error=f"unknown_kind:{kind}", report=ctx.report, finished=True)
            return
    except asyncio.CancelledError:
        log.info("job %s cancelled / task cancelled", ctx.job_id)
        await _write_job(ctx.job_id, state="cancelled", report=ctx.report, error="cancelled", finished=True)
    except Exception as exc:  # noqa: BLE001
        log.exception("v3 replacement job %s failed", ctx.job_id)
        ctx.report["exception"] = f"{type(exc).__name__}: {exc}"
        ctx.report["summary"] = {"state": "failed", "error": str(exc)[:300]}
        await _write_job(ctx.job_id, state="failed", error=repr(exc), report=ctx.report, finished=True)
    finally:
        keep_shas = {ctx.v1_sha} if ctx.v1_sha else set()
        try:
            cur_local = await db.fetch_one(
                "SELECT c.sha256 FROM replacement_jobs j JOIN replacement_candidates c ON c.id = j.applied_candidate_id WHERE j.id = :j",
                {"j": ctx.job_id},
            )
            if cur_local and cur_local.get("sha256"):
                keep_shas.add(str(cur_local["sha256"]))
        except Exception:  # noqa: BLE001
            pass
        cleanup_stats = store.cleanup_after_job(ctx.used_shas, keep_shas)
        final_state_row = await db.fetch_one("SELECT state, applied_candidate_id FROM replacement_jobs WHERE id = :i", {"i": ctx.job_id})
        keep_files: set[str] = set()
        st_now = str((final_state_row or {}).get("state") or "")
        if st_now in ("review", "applying") and (final_state_row or {}).get("applied_candidate_id"):
            keep_c = await db.fetch_one("SELECT staging_path FROM replacement_candidates WHERE id = :c", {"c": final_state_row["applied_candidate_id"]})
            if keep_c and keep_c.get("staging_path"):
                keep_files.add(str(Path(str(keep_c["staging_path"])).resolve()))
        freed_staging_mb = 0
        if staging_root.is_dir():
            for fp in list(staging_root.rglob("*")):
                try:
                    if fp.is_file() and str(fp.resolve()) not in keep_files:
                        freed_staging_mb += fp.stat().st_size / (1024 * 1024)
                        fp.unlink(missing_ok=True)
                except OSError:
                    pass
            for dp in sorted([p for p in staging_root.rglob("*") if p.is_dir()], reverse=True):
                try:
                    dp.rmdir()
                except OSError:
                    pass
        cleanup_stats["freed_staging_mb"] = round(freed_staging_mb, 1)
        ctx.report["post_job_cleanup"] = cleanup_stats
        ctx.report["total_elapsed_s"] = round(time.monotonic() - ctx.t_start, 2)
        try:
            await _write_job(ctx.job_id, report=ctx.report)
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(work_dir, ignore_errors=True)
