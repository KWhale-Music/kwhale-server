"""Unit tests for replacement candidate selection, peer dedup, batching, and clustering."""

from __future__ import annotations

from app.services.replacement import selection


def test_dedupe_preserves_soulseek_fallback_peers() -> None:
    cands = [
        {
            "source": "soulseek",
            "external_ref": "peer1::music/Track.flac",
            "score": 95.0,
            "title": "Track",
            "artists": ["Artist"],
            "duration_sec": 200.0,
            "ext": "flac",
            "origin": {
                "username": "peer1",
                "filename": "music/Track.flac",
                "size": 30_000_000,
                "has_free_upload_slot": True,
                "queue_length": 0,
                "upload_speed": 1000,
            },
        },
        {
            "source": "soulseek",
            "external_ref": "peer2::flac/Track.flac",
            "score": 90.0,
            "title": "Track",
            "artists": ["Artist"],
            "duration_sec": 200.2,
            "ext": "flac",
            "origin": {
                "username": "peer2",
                "filename": "flac/Track.flac",
                "size": 30_000_000,
                "has_free_upload_slot": False,
                "queue_length": 12,
                "upload_speed": 500,
            },
        },
        {
            "source": "soulseek",
            "external_ref": "peer3::lib/Track.flac",
            "score": 88.0,
            "title": "Track",
            "artists": ["Artist"],
            "duration_sec": 199.9,
            "ext": "flac",
            "origin": {
                "username": "peer3",
                "filename": "lib/Track.flac",
                "size": 30_000_000,
                "has_free_upload_slot": True,
                "queue_length": 3,
                "upload_speed": 800,
            },
        },
    ]
    out = selection.dedupe_and_group_peers(cands)
    assert len(out) == 1
    fps = out[0]["fallback_peers"]
    assert len(fps) == 2
    # Peer with free slot is sorted ahead of queued peer
    assert fps[0]["username"] == "peer3"
    assert fps[1]["username"] == "peer2"


def test_isrc_filter_drops_matching_streaming_only() -> None:
    track = {"title": "Song", "artists": ["Art"], "duration_sec": 180.0, "isrc": "USRC17607839"}
    raw = [
        {
            "source": "vk",
            "external_ref": "vk1",
            "title": "Song",
            "artists": ["Art"],
            "duration_sec": 180.0,
            "ext": "mp3",
            "origin": {"external_id": "vk1", "isrc": "USRC17607839"},
        },
        {
            "source": "vk",
            "external_ref": "vk2",
            "title": "Song",
            "artists": ["Art"],
            "duration_sec": 180.0,
            "ext": "mp3",
            "origin": {"external_id": "vk2", "isrc": "USRC17609999"},
        },
        {
            "source": "soulseek",
            "external_ref": "u1::Song.flac",
            "title": "Song",
            "artists": ["Art"],
            "duration_sec": 180.0,
            "ext": "flac",
            "origin": {"username": "u1", "filename": "Song.flac", "size": 25000000, "isrc": "USRC17607839"},
        },
    ]
    out = selection.score_and_filter_candidates(track, raw, kind="censored")
    refs = {c["external_ref"] for c in out}
    assert "vk1" not in refs
    assert "vk2" in refs
    assert "u1::Song.flac" in refs


def test_variant_a_batching_3_1_1_and_backfill() -> None:
    pool = []
    for i in range(5):
        pool.append({"source": "soulseek", "external_ref": f"s{i}", "score": 90 - i, "version_words": []})
    for i in range(3):
        pool.append({"source": "vk", "external_ref": f"v{i}", "score": 80 - i, "version_words": []})
    for i in range(3):
        pool.append({"source": "soundcloud", "external_ref": f"sc{i}", "score": 75 - i, "version_words": []})
    batches = selection.plan_censored_batches(pool, max_batches=3, batch_size=5)
    assert len(batches) == 3
    b1_sources = [c["source"] for c in batches[0]]
    assert b1_sources.count("soulseek") == 3
    assert b1_sources.count("vk") == 1
    assert b1_sources.count("soundcloud") == 1
    all_refs = [c["external_ref"] for b in batches for c in b]
    assert len(all_refs) == len(set(all_refs)) == 11


def test_strip_version_words() -> None:
    assert selection.strip_version_words("Song Name (Slowed + Reverb)") == "Song Name"
    assert selection.strip_version_words("My Track - Nightcore Remix") == "My Track"
    assert selection.strip_version_words("Demo [Sped Up]") == "Demo"


def test_soulseek_unknown_duration_kept_but_streaming_dropped() -> None:
    track = {"title": "Song", "artists": ["Art"], "duration_sec": 180.0}
    raw = [
        {
            "source": "soulseek",
            "external_ref": "u1::Song.flac",
            "duration_sec": 0.0,
            "ext": "flac",
            "origin": {"username": "u1", "filename": "Art - Song.flac", "size": 28_000_000},
        },
        {
            "source": "soulseek",
            "external_ref": "u2::SongExact.flac",
            "duration_sec": 180.1,
            "ext": "flac",
            "origin": {"username": "u2", "filename": "Art - SongExact.flac", "size": 28_000_000},
        },
        {
            "source": "vk",
            "external_ref": "vk_zero",
            "title": "Song",
            "artists": ["Art"],
            "duration_sec": 0.0,
            "ext": "mp3",
            "origin": {"external_id": "vk_zero"},
        },
    ]
    out = selection.score_and_filter_candidates(track, raw, kind="censored")
    by_ref = {c["external_ref"]: c for c in out}
    assert "u1::Song.flac" in by_ref, "Soulseek FLAC without length_sec must survive pre-download filter"
    assert "vk_zero" not in by_ref, "Streaming candidate with zero duration is still dropped"
    assert by_ref["u1::Song.flac"]["duration_unknown"] is True
    assert by_ref["u1::Song.flac"]["score"] < by_ref["u2::SongExact.flac"]["score"]


def test_dedupe_does_not_merge_unsized_unknown_length_files() -> None:
    base = {
        "source": "soulseek",
        "score": 50.0,
        "title": "Song",
        "duration_sec": 0.0,
        "duration_unknown": True,
        "ext": "flac",
    }
    cands = [
        {**base, "external_ref": "p1::a/Song.flac", "origin": {"username": "p1", "filename": "a/Song.flac", "size": None}},
        {**base, "external_ref": "p2::b/Song.flac", "origin": {"username": "p2", "filename": "b/Song.flac", "size": 0}},
    ]
    out = selection.dedupe_and_group_peers(cands)
    assert len(out) == 2, "Different paths without size/length must not collapse into one peer group"


def test_title_sim_numeric_symbolic_title() -> None:
    assert selection.title_sim("<3 (Censored Version)", "Lida - <3.flac") >= 0.7
    assert selection.title_sim("<3 (Censored Version)", "Artist - Completely Different Song.flac") < 0.45


def test_wrong_version_clustering() -> None:
    cands = [
        {"source": "soulseek", "external_ref": "a", "title": "Song", "ext": "flac", "bitrate_kbps": 900, "duration_sec": 180.0},
        {"source": "yandex", "external_ref": "b", "title": "Song", "ext": "mp3", "bitrate_kbps": 320, "duration_sec": 181.0},
        {"source": "soundcloud", "external_ref": "c", "title": "Song (slowed)", "ext": "m4a", "bitrate_kbps": 128, "duration_sec": 225.0},
    ]
    res = selection.cluster_wrong_version_candidates(cands, v1_dur_sec=224.0, streaming_durations=[180.5])
    assert res["decision"] == "original_candidate_found"
    assert res["original_candidate"]["external_ref"] == "a"
    assert res["duration_ratio_v1_over_original"] > 1.2
