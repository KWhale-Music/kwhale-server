"""Unit & isolation tests for ml_subproc.py (no torch/onnxruntime required)."""

from __future__ import annotations

import asyncio
import math
import os
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.services.replacement import ml_subproc


def _make_wav(path: Path, seconds: float = 4.0, freq: float = 440.0, sr: int = 16000) -> None:
    n = int(seconds * sr)
    samples = bytearray()
    for i in range(n):
        t = i / sr
        val = int(12000 * math.sin(2 * math.pi * freq * t))
        samples += struct.pack("<h", val)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(samples))


def test_read_host_mem_available_and_load(tmp_path: Path) -> None:
    mi = tmp_path / "meminfo"
    mi.write_text("MemTotal: 16777216 kB\nMemAvailable: 4096000 kB\n", encoding="utf-8")
    assert ml_subproc.read_host_mem_available_mb(mi) == pytest.approx(4000.0)
    la = tmp_path / "loadavg"
    la.write_text("0.85 0.66 0.65 3/1800 12345\n", encoding="utf-8")
    assert ml_subproc.read_host_load1(la) == pytest.approx(0.85)
    assert ml_subproc.read_host_mem_available_mb(tmp_path / "missing") is None


def test_read_pid_rss_mb(tmp_path: Path) -> None:
    pdir = tmp_path / "4242"
    pdir.mkdir()
    (pdir / "status").write_text("Name:\tx\nVmRSS:\t204800 kB\n", encoding="utf-8")
    assert ml_subproc.read_pid_rss_mb(4242, tmp_path) == pytest.approx(200.0)
    assert ml_subproc.read_pid_rss_mb(999999, tmp_path) is None


def test_check_host_capacity_thresholds(monkeypatch) -> None:
    monkeypatch.delenv("REPLACEMENT_ML_MAX_LOAD1", raising=False)
    ok_ml_low, _ = ml_subproc.check_host_capacity("demucs", mem_available_mb=2500)
    assert ok_ml_low is False
    ok_ml_high, _ = ml_subproc.check_host_capacity("stt", mem_available_mb=4200)
    assert ok_ml_high is True
    ok_pair, _ = ml_subproc.check_host_capacity("pair", mem_available_mb=1200)
    assert ok_pair is True
    ok_pair_low, _ = ml_subproc.check_host_capacity("pair", mem_available_mb=400)
    assert ok_pair_low is False

    monkeypatch.setenv("REPLACEMENT_ML_MAX_LOAD1", "10")
    ok_load, why_load = ml_subproc.check_host_capacity("demucs", mem_available_mb=5000, load1=15.0)
    assert ok_load is False and "high_load1" in why_load


def test_onnx_result_to_transcript_builds_words() -> None:
    r = SimpleNamespace(
        tokens=["\u2581При", "вет", "\u2581мир"],
        timestamps=[0.0, 0.2, 1.0],
        end_timestamps=[0.2, 0.4, 1.4],
        text="Привет мир",
    )
    tr = ml_subproc.onnx_result_to_transcript(r)
    words = tr["segments"][0]["words"]
    assert [w["w"] for w in words] == ["Привет", "мир"]
    assert words[0]["start"] == 0.0 and words[1]["end"] == 1.4
    assert tr["text"] == "Привет мир"
    assert ml_subproc.guess_script_language("Привет мир") == "ru"


def test_build_chunk_transcript_no_overlap_duplicates() -> None:
    p1 = {
        "text": "раз два три",
        "segments": [
            {
                "words": [
                    {"w": "раз", "start": 0.0, "end": 0.6},
                    {"w": "два", "start": 28.2, "end": 29.0},
                    {"w": "три", "start": 29.1, "end": 29.9},
                ]
            }
        ],
    }
    p2 = {
        "text": "три четыре",
        "segments": [
            {
                "words": [
                    {"w": "три", "start": 0.1, "end": 0.9},  # abs 29.1..29.9, mid 29.5 -> belongs to chunk 2
                    {"w": "четыре", "start": 2.0, "end": 2.8},
                ]
            }
        ],
    }
    merged = ml_subproc.build_chunk_transcript([(0.0, p1), (29.0, p2)], overlap_s=1.0, duration_sec=33.0)
    assert merged["text"] == "раз два три четыре"
    all_words = [w["w"] for s in merged["segments"] for w in s["words"]]
    assert all_words == ["раз", "два", "три", "четыре"]


@pytest.mark.asyncio
async def test_isolated_subprocess_normal_and_timeout(tmp_path: Path) -> None:
    res = await ml_subproc._execute_isolated(
        [sys.executable, "-c", "print('hello')"],
        kind="pair",
        work_dir=tmp_path,
        timeout_s=15.0,
        rss_limit_mb=800,
        poll_s=0.2,
        skip_capacity_check=True,
    )
    assert res["returncode"] == 0

    t0 = asyncio.get_running_loop().time()
    with pytest.raises(ml_subproc.MLSubprocessError) as ei:
        await ml_subproc._execute_isolated(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            kind="pair",
            work_dir=tmp_path,
            timeout_s=1.0,
            rss_limit_mb=800,
            poll_s=0.2,
            skip_capacity_check=True,
        )
    assert ei.value.reason == "timeout"
    assert asyncio.get_running_loop().time() - t0 < 10.0


@pytest.mark.asyncio
async def test_isolated_subprocess_rss_watchdog_and_cancel(tmp_path: Path) -> None:
    code = (
        "x = bytearray(300*1024*1024)\n"
        "for i in range(0, len(x), 4096): x[i] = 1\n"
        "import time; time.sleep(30)\n"
    )
    with pytest.raises(ml_subproc.MLSubprocessError) as ei:
        await ml_subproc._execute_isolated(
            [sys.executable, "-c", code],
            kind="pair",
            work_dir=tmp_path,
            timeout_s=25.0,
            rss_limit_mb=140.0,
            poll_s=0.3,
            skip_capacity_check=True,
        )
    assert ei.value.reason == "rss_limit_exceeded"

    async def _cancel_true() -> bool:
        return True

    with pytest.raises(ml_subproc.MLJobCancelled):
        await ml_subproc._execute_isolated(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            kind="pair",
            work_dir=tmp_path,
            timeout_s=30.0,
            rss_limit_mb=800,
            cancel_check=_cancel_true,
            poll_s=0.2,
            skip_capacity_check=True,
        )


@pytest.mark.asyncio
async def test_capacity_deferred_raises_before_spawning(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ml_subproc, "check_host_capacity", lambda kind: (False, "low_mem_available:test"))
    with pytest.raises(ml_subproc.MLCapacityDeferred):
        await ml_subproc._execute_isolated(
            [sys.executable, "-c", "print(1)"],
            kind="demucs",
            work_dir=tmp_path,
            timeout_s=10,
            rss_limit_mb=500,
        )


@pytest.mark.asyncio
async def test_analyze_pair_isolated_does_not_grow_parent_rss(tmp_path: Path) -> None:
    """Real child run of audio-core + PNG render via subprocess, not in-process thread."""
    pytest.importorskip("matplotlib")
    v1 = tmp_path / "v1.wav"
    c1 = tmp_path / "c1.wav"
    _make_wav(v1, seconds=3.0, freq=440.0)
    _make_wav(c1, seconds=3.0, freq=520.0)

    parent_rss_before = ml_subproc.read_pid_rss_mb(os.getpid()) or 0.0
    res = await ml_subproc.analyze_pair(
        v1,
        c1,
        prof_path=tmp_path / "out" / "prof.json",
        ov_path=tmp_path / "out" / "ov.png",
        zm_path=tmp_path / "out" / "zm.png",
        title="Test pair",
        hint_s=1.0,
        v1_sha="sha_v1",
        cand_sha="sha_c1",
        run_gate=True,
    )
    parent_rss_after = ml_subproc.read_pid_rss_mb(os.getpid()) or 0.0

    assert (tmp_path / "out" / "prof.json").is_file()
    assert (tmp_path / "out" / "ov.png").is_file()
    assert Path(str(res["overview_path"])).is_file()
    assert isinstance(res["profile"], dict) and "global" in res["profile"]
    # Parent RSS must not absorb numpy/matplotlib working set (< 15 MiB delta allowed)
    assert parent_rss_after - parent_rss_before < 15.0, (
        f"parent RSS grew by {parent_rss_after - parent_rss_before:.1f} MiB — work leaked into coordinator"
    )


def test_cpu_vnni_detection_and_model_paths(tmp_path: Path, monkeypatch) -> None:
    ci_vnni = tmp_path / "cpuinfo_vnni"
    ci_vnni.write_text("processor : 0\nflags : fpu fma avx avx2 avx_vnni\n", encoding="utf-8")
    ci_no = tmp_path / "cpuinfo_no_vnni"
    ci_no.write_text("processor : 0\nflags : fpu fma avx avx2\n", encoding="utf-8")

    assert ml_subproc.cpu_has_vnni(ci_vnni) is True
    assert ml_subproc.cpu_has_vnni(ci_no) is False

    monkeypatch.setattr(ml_subproc, "cpu_has_vnni", lambda path="/proc/cpuinfo": True)
    src, active = ml_subproc.stt_model_paths(tmp_path / "models")
    assert src == active and src.name == "parakeet-onnx"

    monkeypatch.setattr(ml_subproc, "cpu_has_vnni", lambda path="/proc/cpuinfo": False)
    src, active = ml_subproc.stt_model_paths(tmp_path / "models")
    assert active.name == "parakeet-onnx-safe" and src != active

    arg = ml_subproc._local_model_arg(Path("/data/replacement-cache/models/parakeet-onnx-safe"))
    assert arg.startswith("./")


@pytest.mark.asyncio
async def test_transcribe_vocals_chunk_default_and_fallback(tmp_path: Path, monkeypatch) -> None:
    import dataclasses

    monkeypatch.setattr(
        ml_subproc,
        "settings",
        dataclasses.replace(ml_subproc.settings, replacement_cache_dir=tmp_path / "cache"),
    )
    monkeypatch.setattr(ml_subproc, "check_host_capacity", lambda kind: (True, "ok"))
    calls: list[float] = []

    async def fake_ensure(cancel_check=None):
        return tmp_path / "parakeet-onnx-safe"

    async def fake_once(audio_path, *, model_dir, mode, chunk_s, timeout_s, cancel_check):
        calls.append(chunk_s)
        assert mode == "chunk"
        if len(calls) == 1:
            raise ml_subproc.MLSubprocessError("rss_limit_exceeded", "simulated")
        return {"transcript": {"text": "текст", "segments": [{"words": [{"w": "текст", "start": 0, "end": 1}]}]}, "metrics": {"peak_rss_mb": 1400.0}}

    monkeypatch.setattr(ml_subproc, "ensure_stt_model_dir", fake_ensure)
    monkeypatch.setattr(ml_subproc, "_run_stt_once", fake_once)

    audio = tmp_path / "voc.wav"
    audio.write_bytes(b"x")
    tr, meta = await ml_subproc.transcribe_vocals(audio, cache_key_sha="abc123")
    assert tr["text"] == "текст"
    assert calls == [30.0, 20.0], f"Expected 30s default then 20s fallback, got {calls}"
    assert meta["retried_smaller_chunk"] is True

    # Second call hits sha256 disk cache without spawning
    calls.clear()
    tr2, meta2 = await ml_subproc.transcribe_vocals(audio, cache_key_sha="abc123")
    assert tr2["text"] == "текст" and meta2["status"] == "cached" and calls == []
