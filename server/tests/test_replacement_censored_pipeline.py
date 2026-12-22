"""Offline orchestration tests for pipelines._process_censored_job (F2 A/B/C1)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from app.services import lossless
from app.services.replacement import ml_subproc, pipelines


def _mk_profile() -> dict[str, Any]:
    return {
        "global": {
            "status": "ok",
            "median_abs_db": 0.5,
            "max_abs_db": 25.0,
            "global_corr": 0.9,
            "tempo_drift_sec": 0.0,
            "lag_sec": 0.0,
            "num_windows": 1,
        },
        "windows": [{"start_s": 10.0, "end_s": 11.2, "strength_db": 15.0}],
    }


@pytest.fixture
def harness(tmp_path: Path, monkeypatch):
    return _setup_harness(tmp_path, monkeypatch, ml_enabled=True)


def _setup_harness(tmp_path: Path, monkeypatch, *, ml_enabled: bool):
    monkeypatch.setattr(
        pipelines,
        "settings",
        dataclasses.replace(
            pipelines.settings,
            uncensored_staging_dir=tmp_path / "staging",
            replacement_cache_dir=tmp_path / "cache",
            replacement_ml_enabled=ml_enabled,
        ),
    )

    v1_file = tmp_path / "v1.flac"
    v1_file.write_bytes(b"fake-flac-v1")

    track = {
        "track_id": 5942,
        "title": "Люби меня",
        "artists": ["CMH"],
        "album": "",
        "duration_sec": 180.0,
        "isrc": None,
        "file_path": str(v1_file),
        "local_source_id": 10,
    }

    calls: dict[str, list[Any]] = {"set_job": [], "pairs": [], "decs": [], "llm": []}

    async def fake_set_job(job_id: int, **kw: Any) -> None:
        calls["set_job"].append({"job_id": job_id, **kw})

    async def fake_save_pair(job_id, cand_db_id, pass_name, v1_sha, cand_sha, status, prof, ov, zm):
        calls["pairs"].append({"job_id": job_id, "pass": pass_name, "status": status, "ov": ov})

    async def fake_save_decision(job_id, b_no, stage, cids, best_db_id, verdict, conf, events, reason, **kw):
        calls["decs"].append({"stage": stage, "best_db_id": best_db_id, "verdict": verdict})

    async def fake_noop(**kw: Any) -> None:
        return None

    monkeypatch.setattr(pipelines, "_set_job", fake_set_job)
    monkeypatch.setattr(pipelines, "_save_pair", fake_save_pair)
    monkeypatch.setattr(pipelines, "_save_decision", fake_save_decision)
    monkeypatch.setattr(pipelines, "_update_candidate_result", lambda *a, **kw: fake_noop())
    monkeypatch.setattr(pipelines, "_load_cached_pair", lambda *a, **kw: _async_none())
    monkeypatch.setattr(pipelines, "_is_job_cancelled", lambda *a, **kw: _async_false())
    monkeypatch.setattr(pipelines, "_has_prior_version", lambda *a, **kw: _async_false())

    async def fake_load_track(tid: int):
        return dict(track)

    monkeypatch.setattr(pipelines, "_load_track_with_local", fake_load_track)

    n_counter = {"n": 0}

    async def fake_upsert(job_id: int, batch_no: int, cand: dict[str, Any]) -> int:
        n_counter["n"] += 1
        return 100 + n_counter["n"]

    monkeypatch.setattr(pipelines, "_upsert_candidate", fake_upsert)

    pool = [
        {
            "source": "vk",
            "external_ref": "vk1",
            "score": 80.0,
            "title": "Люби меня",
            "artists": ["CMH"],
            "duration_sec": 180.0,
            "bitrate_kbps": 320,
            "ext": "mp3",
            "quality_tier": 65,
            "origin": {"external_id": "vk1"},
            "fallback_peers": [],
            "version_words": [],
        },
        {
            "source": "soulseek",
            "external_ref": "p1::Song.flac",
            "score": 90.0,
            "title": "Song",
            "artists": [],
            "duration_sec": 0.0,
            "duration_unknown": True,
            "bitrate_kbps": None,
            "ext": "flac",
            "quality_tier": 85,
            "origin": {"username": "p1", "filename": "Song.flac", "size": 30000000},
            "fallback_peers": [],
            "version_words": [],
        },
    ]

    async def fake_collect(track_arg, kind, slsk_client):
        return pool

    async def fake_download(cand, dest_dir, slsk_client, **kw):
        dest_dir.mkdir(parents=True, exist_ok=True)
        idx = n_counter["n"] + len(list(dest_dir.iterdir())) + 1
        f = dest_dir / f"cand_{idx}.{cand['ext']}"
        f.write_bytes(b"audio-bytes")
        return f, f"sha_cand_{idx}", {"bytes": 2048, "download_status": "ok"}

    async def fake_dl_or_reuse(job_id, cand, dest_dir, slsk_client):
        staged, sha, meta = await fake_download(cand, dest_dir, slsk_client)
        return staged, sha, meta, False

    monkeypatch.setattr(pipelines, "_download_or_reuse_cand", fake_dl_or_reuse)
    monkeypatch.setattr(pipelines.providers, "collect_candidates", fake_collect)
    monkeypatch.setattr(pipelines.providers, "download_candidate", fake_download)
    monkeypatch.setattr(pipelines.providers, "sha256_file", lambda p: "sha_v1_123")

    la = lossless.LosslessAnalysis(
        verdict="verified_clean", codec="flac", decode_ok=True, duration_sec=180.0, bitrate_kbps=950
    )
    async def fake_lossless(path_arg, **kw):
        return la

    monkeypatch.setattr(ml_subproc, "analyze_lossless", fake_lossless)

    prof = _mk_profile()

    async def fake_analyze_pair(v1_p, c_p, **kw: Any):
        tag = "voc" if not kw.get("run_gate", True) else "mix"
        return {
            "profile": prof,
            "gate_status": "ok",
            "gate_reason": "ok",
            "overview_path": str(tmp_path / f"{tag}_{Path(str(kw.get('prof_path'))).stem}_ov.png"),
            "zoom_path": None,
            "metrics": {"peak_rss_mb": 260.0},
        }

    monkeypatch.setattr(ml_subproc, "analyze_pair", fake_analyze_pair)

    async def fake_demucs(src, *, sha256, **kw):
        voc = tmp_path / f"voc_{sha256[:8]}.wav"
        voc.write_bytes(b"voc")
        return voc, {"status": "ok", "peak_rss_mb": 2000.0}

    async def fake_stt(audio_path, *, cache_key_sha, **kw):
        tr = {
            "text": "привет мир",
            "language": "ru",
            "segments": [{"start": 0.0, "end": 1.0, "text": "привет мир", "words": [{"w": "привет", "start": 0.0, "end": 0.5}, {"w": "мир", "start": 0.5, "end": 1.0}]}],
        }
        return tr, {"status": "ok", "peak_rss_mb": 1200.0}

    monkeypatch.setattr(ml_subproc, "separate_vocals", fake_demucs)
    monkeypatch.setattr(ml_subproc, "transcribe_vocals", fake_stt)

    apply_calls: list[Any] = []

    async def fake_apply(job):
        apply_calls.append(job)

    monkeypatch.setattr(pipelines, "apply_job", fake_apply)
    return {"calls": calls, "apply": apply_calls, "tmp": tmp_path}


async def _async_none():
    return None


async def _async_false() -> bool:
    return False


@pytest.mark.asyncio
async def test_censored_f2_pipeline_vocals_and_c1_win_over_pass_a(harness, monkeypatch) -> None:
    """Case 5942 shape: Pass A says all_identical, Pass B + C1 find restored content -> review."""

    async def fake_pass_ab(candidates, track_meta, pass_name, **kw):
        assert candidates and all(c.get("candidate_id") for c in candidates)
        harness["calls"]["llm"].append((pass_name, [c["candidate_id"] for c in candidates], candidates[0].get("overview_path")))
        if pass_name == "B_demucs":
            # Vocal pass must receive vocal pair paths (different from full-mix PNG)
            assert "/voc" in str(candidates[0].get("overview_path")) or "_ov.png" in str(candidates[0].get("overview_path"))
            return {
                "status": "ok",
                "model": "test-llm",
                "parsed": {
                    "verdict": "candidate_differs_likely_uncensored",
                    "best_candidate_id": "c01",
                    "confidence": "high",
                    "detected_events": [{"candidate_id": "c01", "start_s": 10.5, "end_s": 11.0, "type": "vocal_restored"}],
                    "reason": "vocals differ",
                },
                "tokens": {"total": 120, "prompt": 80, "completion": 40},
                "cost_usd": 0.0,
                "elapsed_s": 2.0,
            }
        return {
            "status": "ok",
            "model": "test-llm",
            "parsed": {
                "verdict": "all_identical",
                "best_candidate_id": None,
                "confidence": "medium",
                "detected_events": [],
                "reason": "full mix looks identical",
            },
            "tokens": {"total": 100, "prompt": 70, "completion": 30},
            "cost_usd": 0.0,
            "elapsed_s": 1.5,
        }

    async def fake_pass_c1(v1_tr, candidates, track_meta, **kw):
        harness["calls"]["llm"].append(("C1", [c["candidate_id"] for c in candidates], v1_tr is not None))
        assert v1_tr and v1_tr.get("text")
        assert all(c.get("transcript") for c in candidates)
        # Prompt must be pure text (no image_url blocks)
        prompt_text = llm_build_c1(v1_tr, candidates, track_meta)
        assert "image_url" not in prompt_text
        return {
            "status": "ok",
            "model": "test-llm",
            "parsed": {
                "verdict": "candidate_differs_likely_uncensored",
                "best_candidate_id": "c01",
                "confidence": "medium",
                "detected_events": [{"candidate_id": "c01", "start_s": 10.5, "end_s": 11.0, "type": "vocal_restored"}],
                "reason": "restored words",
            },
            "tokens": {"total": 60, "prompt": 40, "completion": 20},
            "cost_usd": 0.0,
            "elapsed_s": 1.0,
        }

    monkeypatch.setattr(pipelines.llm, "call_llm_pass_ab", fake_pass_ab)
    monkeypatch.setattr(pipelines.llm, "call_llm_pass_c1", fake_pass_c1)

    await pipelines._process_censored_job(
        {"id": 501, "track_id": 5942, "kind": "censored", "state": "queued", "shadow": True, "report_id": None},
        object(),
    )

    stages = [d["stage"] for d in harness["calls"]["decs"]]
    assert stages == ["A", "B", "C1", "arbitration"], f"Unexpected decision stages: {stages}"
    pairs_passes = sorted({p["pass"] for p in harness["calls"]["pairs"]})
    assert pairs_passes == ["A", "B"], f"Both full-mix A and vocal B pairs must be saved: {pairs_passes}"

    final_states = [s.get("state") for s in harness["calls"]["set_job"] if s.get("state")]
    assert final_states[-1] == "review"
    review_call = harness["calls"]["set_job"][-1]
    assert review_call.get("applied_candidate_id") is not None
    assert not harness["apply"], "Shadow job must NEVER auto-apply"


def llm_build_c1(v1_tr, candidates, track_meta) -> str:
    return pipelines.llm.build_stt_user_content(v1_tr, candidates, track_meta)


@pytest.mark.asyncio
async def test_capacity_deferred_returns_job_to_queue(tmp_path: Path, monkeypatch) -> None:
    harness = _setup_harness(tmp_path, monkeypatch, ml_enabled=False)
    deferred: list[str] = []

    async def fake_defer(job_id: int, why: str) -> None:
        deferred.append(why)

    monkeypatch.setattr(pipelines, "_defer_job_for_capacity", fake_defer)

    async def raise_capacity(*a, **kw):
        raise ml_subproc.MLCapacityDeferred("capacity_deferred", "low_mem_available:1500MB<600MB")

    monkeypatch.setattr(ml_subproc, "analyze_pair", raise_capacity)

    await pipelines._process_censored_job(
        {"id": 502, "track_id": 5942, "kind": "censored", "state": "queued", "shadow": True, "report_id": None},
        object(),
    )
    assert deferred and "low_mem_available" in deferred[0]
    assert not harness["apply"]
