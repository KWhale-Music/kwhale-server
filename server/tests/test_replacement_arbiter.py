"""Unit tests for LLM event verification, vote arbitration, and quality winner policy."""

from __future__ import annotations

from app.services import lossless
from app.services.replacement import llm


def _cand(cid: str, sha: str, *, median_db: float = 0.8, windows=None, la=None):
    return {
        "candidate_id": cid,
        "sha256": sha,
        "profile": {
            "global": {"median_abs_db": median_db},
            "windows": windows if windows is not None else [{"start_s": 10.0, "end_s": 11.2, "strength_db": 18.0}],
        },
        "lossless": la,
    }


def test_verify_llm_events_checks_timecodes_and_mastering() -> None:
    c = _cand("c01", "s1")
    ok, reasons = llm.verify_llm_events(
        {
            "best_candidate_id": "c01",
            "detected_events": [{"candidate_id": "c01", "start_s": 10.8, "end_s": 12.0, "type": "mute"}],
        },
        {"c01": c},
    )
    assert ok is True, reasons

    ok_bad, reasons_bad = llm.verify_llm_events(
        {
            "best_candidate_id": "c01",
            "detected_events": [{"candidate_id": "c01", "start_s": 55.0, "end_s": 56.0, "type": "mute"}],
        },
        {"c01": c},
    )
    assert ok_bad is False
    assert "hallucinated_events_outside_numpy_windows" in reasons_bad

    c_master = _cand("c02", "s2", median_db=3.8)
    ok_m, reasons_m = llm.verify_llm_events({"best_candidate_id": "c02", "detected_events": []}, {"c02": c_master})
    assert ok_m is False
    assert any("different_mastering" in r for r in reasons_m)


def test_arbitrate_majority_conflict_and_case_35206() -> None:
    cands = {"c01": _cand("c01", "sha_a"), "c02": _cand("c02", "sha_b")}

    # 2 of 3 agree -> accept
    res = llm.arbitrate_censored_votes(
        {
            "A": {"verdict": "all_identical", "best_candidate_id": None, "confidence": "high"},
            "B": {"verdict": "candidate_differs_likely_uncensored", "best_candidate_id": "c01", "confidence": "high", "detected_events": []},
            "C1": {"verdict": "candidate_differs_likely_uncensored", "best_candidate_id": "c01", "confidence": "medium", "detected_events": []},
        },
        cands,
        ml_enabled=True,
    )
    assert res["action"] == "accept" and res["best_candidate_id"] == "c01"

    # Conflict on different candidates -> review
    res_conf = llm.arbitrate_censored_votes(
        {
            "A": {"verdict": "candidate_differs_likely_uncensored", "best_candidate_id": "c01", "confidence": "high"},
            "B": {"verdict": "candidate_differs_likely_uncensored", "best_candidate_id": "c02", "confidence": "high"},
            "C1": {"verdict": "all_identical", "best_candidate_id": None, "confidence": "medium"},
        },
        cands,
        ml_enabled=True,
    )
    assert res_conf["action"] == "review"

    # Case 35206: A/B all_identical, C1 high with restored words -> accept
    res_35206 = llm.arbitrate_censored_votes(
        {
            "A": {"verdict": "all_identical", "best_candidate_id": None, "confidence": "medium"},
            "B": {"verdict": "all_identical", "best_candidate_id": None, "confidence": "medium"},
            "C1": {"verdict": "candidate_differs_likely_uncensored", "best_candidate_id": "c02", "confidence": "high", "detected_events": []},
        },
        cands,
        ml_enabled=True,
    )
    assert res_35206["action"] == "accept" and res_35206["best_candidate_id"] == "c02"


def test_quality_policy_honest_mp3_320_replaces_censored_flac() -> None:
    v1_flac = lossless.LosslessAnalysis(verdict="verified_clean", codec="flac", decode_ok=True, sample_rate=44100, bitrate_kbps=950)
    fake_flac = lossless.LosslessAnalysis(verdict="suspect_lossy_source", codec="flac", decode_ok=True, cutoff_hz=16500.0, cliff_db_per_khz=110.0)
    mp3_128 = lossless.LosslessAnalysis(verdict="not_lossless", codec="mp3", decode_ok=True, bitrate_kbps=128, cutoff_hz=16200.0)
    mp3_320 = lossless.LosslessAnalysis(verdict="not_lossless", codec="mp3", decode_ok=True, bitrate_kbps=320, cutoff_hz=20100.0)

    cands = [
        _cand("c01", "s1", la=fake_flac),
        _cand("c02", "s2", la=mp3_128),
        _cand("c03", "s3", la=mp3_320),
    ]
    winner, why = llm.select_best_quality_winner(cands, v1_flac)
    assert winner is not None and winner["candidate_id"] == "c03"
    assert why == "honest_lossy"

    # Verified clean FLAC beats honest MP3 320
    clean_flac = lossless.LosslessAnalysis(verdict="verified_clean", codec="flac", decode_ok=True, sample_rate=44100, bitrate_kbps=1000)
    winner2, why2 = llm.select_best_quality_winner(cands + [_cand("c04", "s4", la=clean_flac)], v1_flac)
    assert winner2 is not None and winner2["candidate_id"] == "c04"
    assert why2 == "verified_clean_lossless"


def test_arbitrate_uses_pass_specific_windows_but_fullmix_mastering() -> None:
    # Full-mix windows at 10s; vocal-stem windows at 40s (different timing grid).
    c1 = _cand("c01", "sha_a", median_db=0.4, windows=[{"start_s": 10.0, "end_s": 11.0, "strength_db": 12.0}])
    cands = {"c01": c1}
    votes = {
        "A": {
            "verdict": "candidate_differs_likely_uncensored",
            "best_candidate_id": "c01",
            "confidence": "high",
            "detected_events": [{"candidate_id": "c01", "start_s": 10.5, "end_s": 11.0, "type": "mute"}],
        },
        "B": {
            "verdict": "candidate_differs_likely_uncensored",
            "best_candidate_id": "c01",
            "confidence": "high",
            "detected_events": [{"candidate_id": "c01", "start_s": 40.2, "end_s": 40.9, "type": "vocal_restored"}],
        },
        "C1": {"verdict": "all_identical", "best_candidate_id": None, "confidence": "medium"},
    }
    b_vocal_prof = {
        "global": {"median_abs_db": 99.0},  # vocal stem median differs from mix — must NOT trigger mastering reject
        "windows": [{"start_s": 40.0, "end_s": 41.0, "strength_db": 22.0}],
    }

    # Without vocal windows profile, B's 40s event falls outside full-mix 10s windows -> review
    res_no = llm.arbitrate_censored_votes(votes, cands, ml_enabled=True)
    assert res_no["action"] == "review"

    # With vocal windows profile, B checks against vocal windows while mastering uses full-mix -> accept
    res_yes = llm.arbitrate_censored_votes(
        votes,
        cands,
        ml_enabled=True,
        profiles_by_pass={"B": {"c01": b_vocal_prof}},
    )
    assert res_yes["action"] == "accept" and res_yes["best_candidate_id"] == "c01"
