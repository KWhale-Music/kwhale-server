"""Unit tests for replacement audio analysis, gating, and Q same-song check."""

from __future__ import annotations

import numpy as np

from app.services.replacement import audio

SR = audio.SR


def _make_harmonic_signal(dur_s: float = 10.0, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * dur_s), dtype=np.float32) / SR
    sig = (
        0.25 * np.sin(2 * np.pi * 440 * t)
        + 0.2 * np.sin(2 * np.pi * 880 * t)
        + 0.1 * np.sin(2 * np.pi * 1760 * t)
        + 0.08 * rng.standard_normal(t.size).astype(np.float32)
    )
    # Amplitude modulation so cross-correlation has a sharp unique peak
    mod = 0.4 + 0.6 * np.abs(np.sin(2 * np.pi * 1.3 * t + 0.3 * np.sin(2 * np.pi * 0.25 * t)))
    return (sig * mod).astype(np.float32)


def test_mute_detection_and_dominant_hz_no_index_error() -> None:
    v2 = _make_harmonic_signal(dur_s=10.0, seed=11)
    v1 = v2.copy()
    # Inject a 0.8 s mute censorship dropout
    v1[int(4.0 * SR) : int(4.8 * SR)] = 0.0

    x = audio.preprocess(v1)
    y = audio.preprocess(v2)
    res = audio.track_features(x, y)
    prof = res["profile"]
    wins = prof["windows"]
    assert wins, f"expected window at mute dropout, got {prof['global']}"
    assert any(3.5 <= w["start_s"] <= 4.5 for w in wins)
    assert all(0.0 <= w["dominant_hz_v1"] <= audio.FMAX for w in wins)
    assert all(0.0 <= w["dominant_hz_v2"] <= audio.FMAX for w in wins)


def test_phase_inversion_uses_abs_corr_and_passes_q() -> None:
    v1 = _make_harmonic_signal(dur_s=10.0, seed=17)
    v2 = -v1  # 180-degree phase inversion
    x = audio.preprocess(v1)
    y = audio.preprocess(v2)
    res = audio.track_features(x, y)
    g = res["profile"]["global"]
    assert g["global_corr"] < -0.9
    assert g["global_corr_abs"] > 0.9
    assert g["envelope_corr"] > 0.99
    assert g["stft_mag_corr"] > 0.99
    ok, why = audio.check_q_same_song(res["profile"])
    assert ok is True, why


def test_zero_windows_with_diff_is_not_gated_out() -> None:
    # Cases 5942, 30708, 35206 invariant: wins == 0 must STILL pass gate if max_abs_db >= 1.0
    prof = {
        "global": {
            "status": "ok",
            "max_abs_db": 21.69,
            "global_corr": 1.0,
            "global_corr_abs": 1.0,
            "envelope_corr": 1.0,
            "num_windows": 0,
        },
        "windows": [],
    }
    st, why = audio.gate_censored_candidate(prof, "sha_v1", "sha_v2")
    assert st == "ok", why

    st_same, _ = audio.gate_censored_candidate(prof, "sha_same", "sha_same")
    assert st_same == "identical"

    prof_flat = {**prof, "global": {**prof["global"], "max_abs_db": 0.5}}
    st_flat, _ = audio.gate_censored_candidate(prof_flat, "sha_v1", "sha_v2")
    assert st_flat == "identical"


def test_q_anti_censor_guard_allows_weak_windows_blocks_deep_drop() -> None:
    weak = {
        "global": {
            "tempo_drift_sec": 0.0,
            "lag_sec": 0.0,
            "dur_diff_pct": 0.0,
            "global_corr_abs": 0.99,
            "envelope_corr": 0.999,
            "stft_mag_corr": 0.96,
        },
        "windows": [{"start_s": 10.0, "strength_db": 4.2, "vocal_delta_db": 2.1}],
    }
    assert audio.check_q_same_song(weak)[0] is True

    deep = {
        **weak,
        "windows": [{"start_s": 42.0, "strength_db": 18.5, "vocal_delta_db": -14.2}],
    }
    ok, why = audio.check_q_same_song(deep)
    assert ok is False
    assert "anti_censor" in why
