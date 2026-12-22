"""Offline tests for F3 pipelines (wrong_version, quality_scan) and audio helpers."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from app.services import lossless
from app.services.replacement import audio, ml_subproc, pipelines


def _vprofile(corr: float = 0.95, lag: float = 0.0, env: float = 0.97, stft: float = 0.93) -> dict[str, Any]:
    return {
        "global": {
            "status": "ok",
            "global_corr": corr,
            "global_corr_abs": abs(corr),
            "envelope_corr": env,
            "stft_mag_corr": stft,
            "lag_sec": lag,
            "tempo_drift_sec": 0.0,
            "dur_diff_pct": 20.0,
        },
        "windows": [],
    }


def _lossless_ok(dur: float = 180.0, codec: str = "flac") -> lossless.LosslessAnalysis:
    return lossless.LosslessAnalysis(
        verdict="verified_clean",
        codec=codec,
        duration_sec=dur,
        bitrate_kbps=900 if codec == "flac" else 320,
        decode_ok=True,
        reason="ok",
    )


def test_check_version_pair_thresholds() -> None:
    # dur_diff_pct is high (20%) — allowed for arrangement edits (missing verse)
    ok, _ = audio.check_version_pair(_vprofile(corr=0.9))
    assert ok
    ok2, _ = audio.check_version_pair(_vprofile(corr=0.3, env=0.92, stft=0.86))
    assert ok2
    ok3, why3 = audio.check_version_pair(_vprofile(corr=0.2, env=0.4, stft=0.3))
    assert not ok3 and "low_similarity" in why3
    ok4, why4 = audio.check_version_pair(_vprofile(corr=0.95, lag=5.0))
    assert not ok4 and why4 == "lag_too_large"


def test_pick_diverse_wrong_version_interleaves_sources_and_supplements_pool() -> None:
    from app.services.replacement.selection import pick_diverse_wrong_version_candidates

    slsk = [
        {"source": "soulseek", "external_ref": f"sl{i}", "ext": "flac", "bitrate_kbps": 1000, "duration_sec": 215.0, "title": "Beggin"}
        for i in range(8)
    ]
    vk = [
        {"source": "vk", "external_ref": f"vk{i}", "ext": "mp3", "bitrate_kbps": 320, "duration_sec": 214.5, "title": "Beggin", "origin": {"isrc": "x"}}
        for i in range(3)
    ]
    sc = [{"source": "soundcloud", "external_ref": "sc0", "ext": "mp3", "bitrate_kbps": 128, "duration_sec": 216.0, "title": "Beggin"}]
    pool = slsk + vk + sc
    # Pure quality order puts all Soulseek first
    pure_order = sorted(pool, key=lambda c: (100 if c["ext"] == "flac" else 60), reverse=True)
    picked = pick_diverse_wrong_version_candidates(pure_order, pool, target_dur=215.0, limit=6)
    assert len(picked) == 6
    assert [c["source"] for c in picked[:3]] == ["soulseek", "vk", "soundcloud"]
    assert {c["source"] for c in picked} == {"soulseek", "vk", "soundcloud"}

    # Supplement from pool when cluster itself only had Soulseek items
    picked2 = pick_diverse_wrong_version_candidates(slsk[:2], pool, target_dur=215.0, limit=4)
    assert any(c["source"] in ("vk", "soundcloud") for c in picked2)


def test_resample_time_stretch_matches_tempo_shift() -> None:
    import numpy as np

    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sig = np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    # A slowed version of sig is played 2x slower (duration doubled)
    slowed = ml_subproc.resample_time_stretch(sig, 2.0)
    assert abs(len(slowed) - 2 * sr) <= 2
    # Time-stretching slowed by 0.5 recovers original waveform
    restored = ml_subproc.resample_time_stretch(slowed, 0.5)
    n = min(len(sig), len(restored))
    corr = float(np.corrcoef(sig[:n], restored[:n])[0, 1])
    assert corr > 0.98


@pytest.fixture
def vharness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(
        pipelines,
        "settings",
        dataclasses.replace(
            pipelines.settings,
            uncensored_staging_dir=tmp_path / "staging",
            replacement_cache_dir=tmp_path / "cache",
            replacement_ml_enabled=True,
        ),
    )
    v1_file = tmp_path / "v1.flac"
    v1_file.write_bytes(b"fake-v1")

    track = {
        "track_id": 777,
        "title": "Song (Slowed + Reverb)",
        "artists": ["Artist"],
        "album": "",
        "duration_sec": 210.0,
        "isrc": "USABC1234567",
        "file_path": str(v1_file),
        "local_source_id": 1,
    }
    st: dict[str, Any] = {
        "track": track,
        "set_job": [],
        "pairs": [],
        "upd_cand": [],
        "dl_calls": [],
        "pair_calls": [],
        "apply_calls": [],
        "has_prior": False,
        "fail_dl_refs": set(),
        "ts_pass": False,
    }

    async def fake_set_job(job_id: int, **kw: Any) -> None:
        st["set_job"].append({"job_id": job_id, **kw})

    async def fake_save_pair(job_id, cand_db_id, pass_name, v1_sha, cand_sha, status, prof, ov, zm):
        st["pairs"].append(
            {"cand_db_id": cand_db_id, "pass": pass_name, "status": status, "prof": prof}
        )

    async def fake_upd(cand_db_id: int, **kw: Any) -> None:
        st["upd_cand"].append({"cand_db_id": cand_db_id, **kw})

    n_counter = {"n": 0}

    async def fake_upsert(job_id: int, batch_no: int, cand: dict[str, Any]) -> int:
        n_counter["n"] += 1
        cand.setdefault("db_id", 500 + n_counter["n"])
        return int(cand["db_id"])

    async def fake_dl_or_reuse(job_id: int, cand: dict[str, Any], root: Path, slsk):
        st["dl_calls"].append(cand["external_ref"])
        if cand["external_ref"] in st["fail_dl_refs"]:
            return None, None, {"error": "download_returned_none"}, False
        p = tmp_path / f"{cand['external_ref']}.flac"
        p.write_bytes(b"cand-audio")
        return p, f"sha-{cand['external_ref']}", {"bytes": 1000}, False

    async def fake_lossless(path: Path, *, cache_key_sha: str, cancel_check=None):
        # V1 is 210s; candidate duration comes from matching ext/ref marker if set
        dur = 180.0
        if "dur=" in str(path):
            dur = float(str(path).split("dur=")[1].split(".flac")[0])
        return _lossless_ok(dur=dur)

    async def fake_pair(v1p, cp, **kw: Any):
        st["pair_calls"].append(kw)
        if kw.get("resample_ratio") is not None:
            prof = _vprofile(corr=0.95) if st["ts_pass"] else _vprofile(corr=0.15, env=0.3, stft=0.3)
        else:
            prof = _vprofile(corr=0.15, env=0.3, stft=0.3) if st.get("raw_low_corr") else _vprofile(corr=0.95)
        return {"profile": prof, "metrics": {}}

    async def fake_apply(job: dict[str, Any]) -> None:
        st["apply_calls"].append(job)

    async def fake_cancel(jid: int) -> bool:
        return False

    async def fake_prior(tid: int) -> bool:
        return bool(st["has_prior"])

    async def fake_load_track(tid: int):
        return dict(st["track"])

    monkeypatch.setattr(pipelines, "_set_job", fake_set_job)
    monkeypatch.setattr(pipelines, "_save_pair", fake_save_pair)
    monkeypatch.setattr(pipelines, "_update_candidate_result", fake_upd)
    monkeypatch.setattr(pipelines, "_upsert_candidate", fake_upsert)
    monkeypatch.setattr(pipelines, "_download_or_reuse_cand", fake_dl_or_reuse)
    monkeypatch.setattr(pipelines.ml_subproc, "analyze_lossless", fake_lossless)
    monkeypatch.setattr(pipelines.ml_subproc, "analyze_pair", fake_pair)
    monkeypatch.setattr(pipelines, "apply_job", fake_apply)
    monkeypatch.setattr(pipelines, "_is_job_cancelled", fake_cancel)
    monkeypatch.setattr(pipelines, "_has_prior_version", fake_prior)
    monkeypatch.setattr(pipelines, "_load_track_with_local", fake_load_track)
    monkeypatch.setattr(pipelines.db, "fetch_one", lambda *a, **kw: _areturn({"id": 1, "kind": "wrong_version"}))

    pool = [
        {
            "source": "soulseek",
            "external_ref": "p1",
            "score": 90.0,
            "title": "Artist Song",
            "artists": [],
            "duration_sec": 180.0,
            "bitrate_kbps": 1000,
            "ext": "flac",
            "quality_tier": 85,
            "origin": {"username": "u1", "filename": "a.flac"},
            "fallback_peers": [],
        },
        {
            "source": "soulseek",
            "external_ref": "p2",
            "score": 80.0,
            "title": "Artist Song",
            "artists": [],
            "duration_sec": 181.0,
            "bitrate_kbps": 900,
            "ext": "flac",
            "quality_tier": 85,
            "origin": {"username": "u2", "filename": "b.flac"},
            "fallback_peers": [],
        },
    ]

    async def fake_collect(tr, kind, slsk):
        return [dict(c) for c in pool]

    async def fake_hints(tid):
        return [180.0, 180.5]

    monkeypatch.setattr(pipelines.providers, "collect_candidates", fake_collect)
    monkeypatch.setattr(pipelines.providers, "fetch_streaming_durations", fake_hints)
    return st


async def _areturn(val: Any) -> Any:
    return val


@pytest.mark.asyncio
async def test_wrong_version_tries_next_cluster_candidate_after_download_failure(vharness) -> None:
    vharness["fail_dl_refs"].add("p1")
    # Make p1 rank higher than p2 via lossless size so it is tried first
    job = {"id": 91, "track_id": 777, "kind": "wrong_version", "shadow": True}
    await pipelines._process_wrong_version_job(job, object())

    assert "p1" in vharness["dl_calls"] and "p2" in vharness["dl_calls"], (
        "first cluster candidate failed download -> must try next cluster candidate"
    )
    assert vharness["dl_calls"].index("p2") > vharness["dl_calls"].index("p1")
    review_calls = [c for c in vharness["set_job"] if c.get("state") == "review"]
    assert review_calls, f"expected review state, got {vharness['set_job']}"
    assert review_calls[-1]["evidence"]["tried_candidates"] >= 2
    assert any(p["pass"] == "V" for p in vharness["pairs"])


@pytest.mark.asyncio
async def test_wrong_version_tempo_aligned_resample_passes(vharness, monkeypatch) -> None:
    vharness["raw_low_corr"] = True
    vharness["ts_pass"] = True

    async def one_cand(tr, kind, slsk):
        return [
            {
                "source": "soulseek",
                "external_ref": "slow1",
                "score": 95.0,
                "title": "Song",
                "artists": ["Artist"],
                "duration_sec": 180.0,
                "bitrate_kbps": 1000,
                "ext": "flac",
                "quality_tier": 85,
                "origin": {"username": "u", "filename": "song.flac"},
            }
        ]

    monkeypatch.setattr(pipelines.providers, "collect_candidates", one_cand)
    job = {"id": 92, "track_id": 777, "kind": "wrong_version", "shadow": True}
    await pipelines._process_wrong_version_job(job, object())

    ratios = [c.get("resample_ratio") for c in vharness["pair_calls"]]
    assert ratios[0] is None
    assert any(r is not None and abs(r - (210.0 / 180.0)) < 0.01 for r in ratios), ratios
    review_calls = [c for c in vharness["set_job"] if c.get("state") == "review"]
    assert review_calls
    assert review_calls[-1]["evidence"]["version_gate"].startswith("tempo_aligned:")


@pytest.mark.asyncio
async def test_wrong_version_shadow_false_applies_and_repeat_goes_review(vharness, monkeypatch) -> None:
    async def one_cand(tr, kind, slsk):
        return [
            {
                "source": "soulseek",
                "external_ref": "orig1",
                "score": 95.0,
                "title": "Song",
                "artists": ["Artist"],
                "duration_sec": 180.0,
                "bitrate_kbps": 1000,
                "ext": "flac",
                "quality_tier": 85,
                "origin": {"username": "u", "filename": "song.flac"},
            }
        ]

    monkeypatch.setattr(pipelines.providers, "collect_candidates", one_cand)
    job = {"id": 93, "track_id": 777, "kind": "wrong_version", "shadow": False}
    await pipelines._process_wrong_version_job(job, object())
    assert len(vharness["apply_calls"]) == 1, "first-time wrong_version in prod mode auto-applies"

    vharness["apply_calls"].clear()
    vharness["has_prior"] = True
    await pipelines._process_wrong_version_job(job, object())
    assert vharness["apply_calls"] == [], "repeat version must go to review, not auto-apply"
    assert any(c.get("state") == "review" for c in vharness["set_job"][-5:])
