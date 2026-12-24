"""Unit tests for app.services.lossless (no DB dependency)."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from app.services import lossless

SR = lossless.PSD_SR
HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _write_wav(path: Path, samples: np.ndarray, sr: int = SR, channels: int = 2) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    if channels == 2 and pcm16.ndim == 1:
        pcm16 = np.column_stack([pcm16, pcm16]).ravel()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _make_noise_signal(duration_s: float = 6.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(SR * duration_s)
    base = rng.standard_normal(n)
    t = np.arange(n) / SR
    # Music-like loudness dynamics: a constant-level noise signal would now be
    # flagged as noise_fake (intended for real degenerate uploads).
    env = 0.35 + 0.65 * np.abs(np.sin(2 * np.pi * 0.23 * t + 0.4))
    return (base * env * 0.12).astype(np.float32)


def _apply_fft_filter(x: np.ndarray, gain_fn) -> np.ndarray:
    spec = np.fft.rfft(x.astype(np.float64))
    freqs = np.fft.rfftfreq(x.size, 1.0 / SR)
    spec *= gain_fn(freqs)
    y = np.fft.irfft(spec, n=x.size)
    peak = float(np.max(np.abs(y)))
    if peak > 0.9:
        y *= 0.9 / peak
    return y.astype(np.float32)


def test_full_band_signal_is_verified_clean() -> None:
    x = _make_noise_signal()
    feats = lossless.measure_spectral_features(x, sr=SR)
    assert feats["cutoff_hz"] is None
    assert feats["hd_energy_ratio"] is not None and feats["hd_energy_ratio"] > 0.01
    verdict, _ = lossless.classify_lossless_features(
        cutoff_hz=feats["cutoff_hz"],
        cliff_db_per_khz=feats["cliff_db_per_khz"],
        hd_energy_ratio=feats["hd_energy_ratio"],
        sample_rate=SR,
    )
    assert verdict == "verified_clean"


def test_dark_lofi_smooth_rolloff_is_not_flagged() -> None:
    # Smooth 12 dB/oct roll-off starting at 4 kHz simulates dark rap / vinyl / lo-fi.
    base = _make_noise_signal(duration_s=8.0, seed=11)

    def gentle_rolloff(f: np.ndarray) -> np.ndarray:
        return 1.0 / np.power(1.0 + np.square(f / 4000.0), 1.5)

    dark = _apply_fft_filter(base, gentle_rolloff)
    feats = lossless.measure_spectral_features(dark, sr=SR)
    verdict, _ = lossless.classify_lossless_features(
        cutoff_hz=feats["cutoff_hz"],
        cliff_db_per_khz=feats["cliff_db_per_khz"],
        hd_energy_ratio=feats["hd_energy_ratio"],
        sample_rate=SR,
    )
    assert verdict == "verified_clean", f"False positive on smooth rolloff: {feats}"


def test_vintage_gentle_rolloff_below_60db_is_not_flagged() -> None:
    # Mimics vintage jazz / vinyl (e.g. Nat King Cole - Love): PSD falls below
    # -60 dB already around 10 kHz, but with a gentle slope (~6-10 dB/kHz).
    base = _make_noise_signal(duration_s=8.0, seed=13)

    def soft_vinyl(f: np.ndarray) -> np.ndarray:
        return np.maximum(1e-3, np.exp(-np.square(f / 4200.0) * 0.6))

    vinyl = _apply_fft_filter(base, soft_vinyl)
    feats = lossless.measure_spectral_features(vinyl, sr=SR)
    verdict, _ = lossless.classify_lossless_features(
        cutoff_hz=feats["cutoff_hz"],
        cliff_db_per_khz=feats["cliff_db_per_khz"],
        hd_energy_ratio=feats["hd_energy_ratio"],
        sample_rate=SR,
    )
    assert verdict == "verified_clean", f"False positive on vintage rolloff: {feats}"


def test_loud_floor_shelf_cutoff_is_detected() -> None:
    # Mimics loud/dithered 24-bit MP3 128/192->FLAC where quantization noise
    # sits on a flat -47 dB shelf above 16 kHz instead of <= -60 dB.
    base = _make_noise_signal(duration_s=8.0, seed=29)
    rng = np.random.default_rng(33)

    def cut16(f: np.ndarray) -> np.ndarray:
        return np.where(f <= 16500.0, 1.0, 1e-4)

    sig = _apply_fft_filter(base, cut16) + (rng.standard_normal(base.size) * 4e-4).astype(np.float32)
    feats = lossless.measure_spectral_features(sig, sr=SR)
    assert feats["cutoff_hz"] is not None
    assert 15800.0 <= feats["cutoff_hz"] <= 17500.0
    verdict, _ = lossless.classify_lossless_features(
        cutoff_hz=feats["cutoff_hz"],
        cliff_db_per_khz=feats["cliff_db_per_khz"],
        hd_energy_ratio=feats["hd_energy_ratio"],
        sample_rate=SR,
    )
    assert verdict == "suspect_lossy_source", feats


@pytest.mark.parametrize("cutoff", [16000.0, 18000.0])
def test_brickwall_cutoff_is_detected(cutoff: float) -> None:
    base = _make_noise_signal(duration_s=8.0, seed=19)

    def brickwall(f: np.ndarray) -> np.ndarray:
        # Sharp low-pass leaving only -90 dB above cutoff
        return np.where(f <= cutoff, 1.0, 1e-4)

    sig = _apply_fft_filter(base, brickwall)
    feats = lossless.measure_spectral_features(sig, sr=SR)
    assert feats["cutoff_hz"] is not None
    assert abs(feats["cutoff_hz"] - cutoff) <= 400.0
    assert feats["cliff_db_per_khz"] is not None and feats["cliff_db_per_khz"] >= 30.0
    verdict, _ = lossless.classify_lossless_features(
        cutoff_hz=feats["cutoff_hz"],
        cliff_db_per_khz=feats["cliff_db_per_khz"],
        hd_energy_ratio=feats["hd_energy_ratio"],
        sample_rate=SR,
    )
    assert verdict == "suspect_lossy_source"


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_ffmpeg_clean_flac_and_mp3_transcodes(tmp_path: Path) -> None:
    wav_path = tmp_path / "clean.wav"
    clean_flac = tmp_path / "clean.flac"
    _write_wav(wav_path, _make_noise_signal(duration_s=6.0, seed=23))

    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(wav_path), "-c:a", "flac", str(clean_flac)],
        check=True,
    )
    res_clean = lossless.analyze_file(clean_flac)
    assert res_clean.decode_ok is True
    assert res_clean.verdict == "verified_clean", res_clean.to_dict()
    if shutil.which("flac"):
        assert res_clean.flac_md5_ok is True

    # MP3 128 and 192 roundtrips -> FLAC must be flagged as suspect_lossy_source
    for kbps in (128, 192):
        mp3_path = tmp_path / f"src_{kbps}.mp3"
        fake_flac = tmp_path / f"fake_{kbps}.flac"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(wav_path),
                "-c:a",
                "libmp3lame",
                "-b:a",
                f"{kbps}k",
                str(mp3_path),
            ],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(mp3_path), "-c:a", "flac", str(fake_flac)],
            check=True,
        )
        res_fake = lossless.analyze_file(fake_flac)
        assert res_fake.decode_ok is True
        assert res_fake.verdict == "suspect_lossy_source", f"{kbps}k->{res_fake.to_dict()}"

    # Direct MP3 320 is honest lossy; direct MP3 128 is rejected
    mp3_320 = tmp_path / "direct_320.mp3"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(wav_path),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "320k",
            str(mp3_320),
        ],
        check=True,
    )
    res_320 = lossless.analyze_file(mp3_320)
    assert res_320.verdict == "not_lossless"
    ok_320, _ = lossless.is_honest_lossy(res_320)
    assert ok_320 is True, res_320.to_dict()

    res_128 = lossless.analyze_file(tmp_path / "src_128.mp3")
    assert res_128.verdict == "not_lossless"
    ok_128, _ = lossless.is_honest_lossy(res_128)
    assert ok_128 is False, res_128.to_dict()


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_m4a_wrapped_flac_is_verified_clean(tmp_path: Path) -> None:
    wav_path = tmp_path / "clean.wav"
    m4a_flac = tmp_path / "wrapped.m4a"
    _write_wav(wav_path, _make_noise_signal(duration_s=6.0, seed=41))
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(wav_path),
            "-c:a",
            "flac",
            "-strict",
            "-2",
            "-f",
            "mp4",
            str(m4a_flac),
        ],
        check=True,
    )
    res = lossless.analyze_file(m4a_flac)
    assert res.codec == "flac"
    assert res.container is not None and "flac" not in res.container.lower()
    assert res.decode_ok is True, res.to_dict()
    assert res.flac_md5_ok is None
    assert res.verdict == "verified_clean", res.to_dict()


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_corrupt_flac_is_invalid(tmp_path: Path) -> None:
    wav_path = tmp_path / "src.wav"
    flac_path = tmp_path / "src.flac"
    broken_path = tmp_path / "broken.flac"
    _write_wav(wav_path, _make_noise_signal(duration_s=5.0, seed=31))
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(wav_path), "-c:a", "flac", str(flac_path)],
        check=True,
    )
    data = flac_path.read_bytes()
    broken_path.write_bytes(data[: max(100, len(data) // 2)])

    res = lossless.analyze_file(broken_path)
    assert res.verdict == "invalid"
    assert res.decode_ok is False


@pytest.mark.skipif(not HAS_FFMPEG or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe not installed")
def test_constant_clipped_noise_is_flagged_noise_fake(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n = SR * 4
    fake = np.clip(rng.standard_normal(n) * 2.0, -1.0, 1.0).astype(np.float32)
    wav_path = tmp_path / "fake.wav"
    _write_wav(wav_path, fake)

    res = lossless.analyze_file(wav_path)
    assert res.verdict == "noise_fake", res.to_dict()
    assert res.noise_fake is True
    assert res.decode_ok is True
    assert res.flatness is not None and res.flatness >= lossless.NOISE_FAKE_MIN_FLATNESS
    assert res.dyn_range_db is not None and res.dyn_range_db <= lossless.NOISE_FAKE_MAX_DYN_RANGE_DB

    v, why = lossless.compare_with_v1(res, None, mode="censored")
    assert (v, why.startswith("noise_fake")) == ("noise_fake", True)
    v2, _ = lossless.compare_with_v1(res, None, mode="quality_scan")
    assert v2 == "noise_fake"
    ok, _ = lossless.is_honest_lossy(res)
    assert ok is False


def test_dynamic_music_like_signal_is_not_noise_fake() -> None:
    x = _make_noise_signal()
    feats = lossless.measure_spectral_features(x, sr=SR)
    assert feats["flatness"] is not None
    assert feats["dyn_range_db"] is not None and feats["dyn_range_db"] > lossless.NOISE_FAKE_MAX_DYN_RANGE_DB
    assert feats["noise_fake"] is False


def test_compare_with_v1_modes() -> None:
    clean_v1 = lossless.LosslessAnalysis(
        verdict="verified_clean", codec="flac", decode_ok=True, cutoff_hz=None
    )
    cutoff_v1 = lossless.LosslessAnalysis(
        verdict="suspect_lossy_source",
        codec="flac",
        decode_ok=True,
        cutoff_hz=17500.0,
        cliff_db_per_khz=35.0,
    )
    cutoff_cand = lossless.LosslessAnalysis(
        verdict="suspect_lossy_source",
        codec="flac",
        decode_ok=True,
        cutoff_hz=17600.0,
        cliff_db_per_khz=36.0,
    )

    # Candidate with brickwall vs clean V1 is always rejected
    v, _ = lossless.compare_with_v1(cutoff_cand, clean_v1, mode="quality_scan")
    assert v == "suspect_lossy_source"
    v, _ = lossless.compare_with_v1(cutoff_cand, clean_v1, mode="censored")
    assert v == "suspect_lossy_source"

    # Same brickwall master: quality_scan rejects (no upgrade), censored allows
    v, why = lossless.compare_with_v1(cutoff_cand, cutoff_v1, mode="quality_scan")
    assert v == "suspect_lossy_source"
    assert "not_an_upgrade" in why
    v, why = lossless.compare_with_v1(cutoff_cand, cutoff_v1, mode="censored")
    assert v == "verified_clean"
    assert "same_master" in why
