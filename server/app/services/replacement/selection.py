"""Candidate normalization, scoring, peer-preserving dedup, batching, and version clustering."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

VERSION_WORDS = (
    "slowed",
    "reverb",
    "nightcore",
    "sped up",
    "speed up",
    "speedup",
    "remix",
    "rmx",
    "live",
    "cover",
    "instrumental",
    "karaoke",
    "8d",
    "bass boost",
    "bassboost",
    "extended",
    "edit",
    "mashup",
    "acapella",
    "acappella",
    "bootleg",
    "flip",
    "hardstyle",
    "dj mix",
    "mixed",
    "mix",
    "dub",
    "tiktok",
    "tik tok",
    "chipmunk",
    "daycore",
    "overslowed",
    "ultra slowed",
    "reverb slowed",
)
_SORTED_VERSION_WORDS = tuple(sorted(VERSION_WORDS, key=len, reverse=True))

STOP = frozenset(
    {
        "feat",
        "ft",
        "prod",
        "by",
        "the",
        "and",
        "a",
        "an",
        "of",
        "in",
        "on",
        "for",
        "with",
        "vs",
        "x",
        "p",
        "official",
        "video",
        "audio",
        "lyrics",
        "lyric",
        "hd",
        "hq",
        "music",
    }
)
_RE_BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_RE_NON_WORD = re.compile(r"[^\w\s]+", re.UNICODE)
_RE_LEADING_TRACK_NO = re.compile(r"^\d{1,3}\s*[-._)]\s*")
_RE_EXT = re.compile(r"\.\w{2,5}$")
_RE_TRAIL_SEP = re.compile(r"[\s\-|+/,]+$")

BATCH1_QUOTAS = {"soulseek": 3, "vk": 1, "soundcloud": 1}
MAX_FALLBACK_PEERS = 8


def raw_norm(s: str | None) -> str:
    t = (s or "").lower().replace("ё", "е")
    t = _RE_NON_WORD.sub(" ", t)
    return " ".join(t.split())


def norm_tokens(s: str | None) -> set[str]:
    t = (s or "").lower().replace("ё", "е")
    t = _RE_BRACKETS.sub(" ", t)
    t = _RE_NON_WORD.sub(" ", t)
    return {w for w in t.split() if w and w not in STOP and not w.isdigit()}


def has_version_word(text: str | None) -> list[str]:
    norm = f" {raw_norm(text)} "
    return [w for w in _SORTED_VERSION_WORDS if f" {w} " in norm]


def strip_version_words(title: str | None) -> str:
    """Strip bracketed qualifiers and bare version suffixes for wrong_version search."""
    s = _RE_BRACKETS.sub(" ", title or "")
    s = re.sub(r"\s+", " ", s).strip()
    changed = True
    while changed and s:
        changed = False
        low = s.lower().replace("ё", "е")
        for vw in _SORTED_VERSION_WORDS:
            pat = re.compile(rf"(?:^|\s|[-|+/,]){re.escape(vw)}(?:\s|$|[-|+/,])", re.IGNORECASE)
            if pat.search(low):
                new_s = pat.sub(" ", s)
                new_s = re.sub(r"\s+", " ", new_s).strip()
                new_s = _RE_TRAIL_SEP.sub("", new_s).strip(" -|+/,")
                if new_s and new_s != s:
                    s = new_s
                    changed = True
                    break
    return s or (title or "").strip()


def title_sim(v1_title: str, cand_title: str) -> float:
    a = norm_tokens(v1_title)
    b = norm_tokens(cand_title)
    if not a or not b:
        # Symbolic/numeric titles like "<3", "7", "808" lose all tokens to isdigit filter;
        # fall back to normalized substring match on a word boundary.
        v1_clean = raw_norm(_RE_BRACKETS.sub(" ", v1_title))
        c_clean = raw_norm(_RE_BRACKETS.sub(" ", cand_title))
        if v1_clean and c_clean and f" {v1_clean} " in f" {c_clean} ":
            return 0.75
        return 0.0
    score = len(a & b) / max(1, min(len(a), len(b)))
    rn1 = raw_norm(v1_title)
    rn2 = raw_norm(cand_title)
    if rn1 and rn1 in rn2:
        score = max(score, 0.85)
    return float(score)


def artist_sim(v1_artists: list[str], cand_artists: list[str], filename: str = "") -> float:
    v_tokens = norm_tokens(" ".join(v1_artists))
    if not v_tokens:
        return 0.5
    c_tokens = norm_tokens(" ".join(cand_artists) + " " + filename)
    if not c_tokens:
        return 0.0
    return float(min(1.0, len(v_tokens & c_tokens) / max(1, min(len(v_tokens), 3))))


def quality_points_for(ext: str | None, bitrate_kbps: int | None, tier: int | None) -> float:
    e = (ext or "").lower().lstrip(".")
    br = int(bitrate_kbps or 0)
    tr = int(tier or 0)
    if e in ("flac", "wav", "alac", "ape", "aiff"):
        return 15.0
    if br >= 320 or tr >= 65:
        return 12.0
    if br >= 192:
        return 8.0
    if br >= 128:
        return 5.0
    return 7.0


def _peer_sort_key(peer: dict[str, Any]) -> tuple[int, int, int]:
    qlen = peer.get("queue_length")
    return (
        0 if peer.get("has_free_upload_slot") else 1,
        int(qlen) if qlen is not None else 999999,
        -int(peer.get("upload_speed") or 0),
    )


def _slsk_title_guess(filename: str) -> str:
    base = Path((filename or "").replace("\\", "/")).name
    base = _RE_EXT.sub("", base)
    return _RE_LEADING_TRACK_NO.sub("", base).strip()


def score_and_filter_candidates(
    track: dict[str, Any],
    raw_items: list[dict[str, Any]],
    *,
    kind: str = "censored",
) -> list[dict[str, Any]]:
    """Score raw candidates from Soulseek/VK/SoundCloud and drop obvious mismatches."""
    v1_title = str(track.get("title") or "")
    v1_artists = list(track.get("artists") or [])
    v1_dur = float(track.get("duration_sec") or 0.0)
    v1_isrc = (str(track.get("isrc") or "")).strip().upper()

    is_wrong_ver = kind == "wrong_version"
    dur_tol = (
        max(60.0, 0.65 * v1_dur)
        if is_wrong_ver
        else max(12.0, 0.10 * v1_dur)
        if v1_dur > 0
        else 9999.0
    )

    out: list[dict[str, Any]] = []
    for item in raw_items:
        source = str(item.get("source") or "")
        origin = dict(item.get("origin") or {})
        dur = float(item.get("duration_sec") or 0.0)
        dur_unknown = dur <= 0
        # Soulseek peers frequently omit length tags for FLAC; keep them for
        # post-download duration verification instead of dropping pre-download.
        if dur_unknown and source != "soulseek":
            continue

        filename = str(origin.get("filename") or "")
        title = str(item.get("title") or "") or _slsk_title_guess(filename)
        artists = list(item.get("artists") or [])
        ext = str(item.get("ext") or "").lower().lstrip(".")
        bitrate = item.get("bitrate_kbps")
        tier = item.get("quality_tier")

        # ISRC filter for censored: reject identical streaming masters
        if kind == "censored" and source != "soulseek" and v1_isrc:
            cand_isrc = (str(origin.get("isrc") or "")).strip().upper()
            if cand_isrc and cand_isrc == v1_isrc:
                continue

        # Quality scan / bad_quality only accepts lossless formats from Soulseek
        if kind in ("quality_scan", "bad_quality") and ext not in ("flac", "wav", "alac"):
            continue

        sim = title_sim(v1_title, f"{title} {filename}")
        if sim < 0.45:
            continue
        ddiff = abs(dur - v1_dur) if (v1_dur > 0 and not dur_unknown) else 0.0
        if v1_dur > 0 and not dur_unknown and ddiff > dur_tol:
            continue

        asim = artist_sim(v1_artists, artists, filename)
        dur_score = 12.5 if dur_unknown else 25.0 * max(0.0, 1.0 - ddiff / max(dur_tol, 1.0))
        score = (
            35.0 * sim
            + 20.0 * asim
            + dur_score
            + quality_points_for(ext, bitrate, tier)
        )
        vw = has_version_word(f"{title} {filename}")
        v1_vw = set(has_version_word(v1_title))
        # Don't penalize words already present in the canonical track title
        extra_vw = [w for w in vw if w not in v1_vw]
        if extra_vw:
            score -= 60.0 if is_wrong_ver else 30.0

        text_low = f"{title} {filename}".lower()
        if any(tok in text_low for tok in ("explicit", "uncensored", "original", "album version", "dirty")):
            score += 5.0
        if source == "soulseek":
            if origin.get("has_free_upload_slot"):
                score += 3.0
            qlen = origin.get("queue_length")
            if qlen is not None and int(qlen) < 50:
                score += 2.0

        external_ref = str(
            item.get("external_ref")
            or (
                f"{origin.get('username', '')}::{filename}"
                if source == "soulseek"
                else origin.get("external_id", "")
            )
        )
        out.append(
            {
                "source": source,
                "external_ref": external_ref,
                "score": round(score, 2),
                "title": title,
                "artists": artists,
                "duration_sec": round(dur, 2),
                "bitrate_kbps": int(bitrate) if bitrate else None,
                "ext": ext or None,
                "quality_tier": int(tier) if tier is not None else None,
                "origin": origin,
                "fallback_peers": list(item.get("fallback_peers") or []),
                "title_sim": round(sim, 3),
                "artist_sim": round(asim, 3),
                "version_words": extra_vw,
                "duration_diff_sec": round(ddiff, 2),
                "duration_unknown": dur_unknown,
            }
        )
    return out


def dedupe_and_group_peers(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Dedupe candidates while preserving alternate Soulseek peers in `fallback_peers`."""
    ordered = sorted(candidates, key=lambda c: -float(c.get("score") or 0.0))

    # Stage 1: exact ref dedup
    seen_exact: set[tuple[str, str]] = set()
    stage1: list[dict[str, Any]] = []
    for c in ordered:
        key = (str(c.get("source") or ""), str(c.get("external_ref") or ""))
        if key in seen_exact:
            continue
        seen_exact.add(key)
        stage1.append(dict(c))

    # Stage 2: collapse identical Soulseek files across peers, keeping backups
    slsk_by_sig: dict[tuple[Any, ...], dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    for c in stage1:
        if c.get("source") != "soulseek":
            out.append(c)
            continue
        origin = dict(c.get("origin") or {})
        dur_val = float(c.get("duration_sec") or 0.0)
        size_val = origin.get("size")
        sig: tuple[Any, ...]
        if dur_val <= 0 and not size_val:
            # Without size or duration only the exact file path identifies the item.
            sig = ("fname", str(origin.get("filename") or c.get("external_ref") or ""))
        else:
            sig = (
                "meta",
                raw_norm(c.get("title")),
                round(dur_val),
                size_val,
            )
        winner = slsk_by_sig.get(sig)
        if winner is None:
            c.setdefault("fallback_peers", [])
            slsk_by_sig[sig] = c
            out.append(c)
            continue
        peer_info = {
            "username": origin.get("username"),
            "filename": origin.get("filename"),
            "size": origin.get("size"),
            "queue_length": origin.get("queue_length"),
            "has_free_upload_slot": origin.get("has_free_upload_slot"),
            "upload_speed": origin.get("upload_speed"),
        }
        fps = list(winner.get("fallback_peers") or [])
        if peer_info.get("username") and peer_info not in fps:
            fps.append(peer_info)
            fps.sort(key=_peer_sort_key)
            winner["fallback_peers"] = fps[:MAX_FALLBACK_PEERS]
    return out


def plan_censored_batches(
    pool: list[dict[str, Any]],
    *,
    max_batches: int = 3,
    batch_size: int = 5,
    batch1_quotas: dict[str, int] | None = None,
) -> list[list[dict[str, Any]]]:
    """Build up to 3 batches of 5 unique candidates (Variant A mix in Batch 1)."""
    if not pool:
        return []
    quotas = dict(batch1_quotas or BATCH1_QUOTAS)
    ordered = sorted(pool, key=lambda c: -float(c.get("score") or 0.0))

    # Prefer clean candidates without extra version words; fall back only if pool is empty
    clean = [c for c in ordered if not c.get("version_words")]
    working = clean if clean else ordered

    picked_indices: set[int] = set()
    batch1: list[dict[str, Any]] = []

    for src, quota in quotas.items():
        taken = 0
        for idx, c in enumerate(working):
            if idx in picked_indices or len(batch1) >= batch_size:
                continue
            if c.get("source") == src and taken < quota:
                picked_indices.add(idx)
                batch1.append(c)
                taken += 1

    # Backfill Batch 1 to batch_size with highest-scoring remaining candidates
    for idx, c in enumerate(working):
        if len(batch1) >= batch_size:
            break
        if idx not in picked_indices:
            picked_indices.add(idx)
            batch1.append(c)

    remaining = [c for idx, c in enumerate(working) if idx not in picked_indices]
    batches: list[list[dict[str, Any]]] = [batch1] if batch1 else []
    for start in range(0, len(remaining), batch_size):
        if len(batches) >= max_batches:
            break
        batches.append(remaining[start : start + batch_size])

    # Assign sequential candidate_id (c01..c15) across batches
    cid = 1
    for b_no, batch in enumerate(batches, 1):
        for c in batch:
            c["candidate_id"] = f"c{cid:02d}"
            c["batch_no"] = b_no
            cid += 1
    return batches


def _qscore_for_version(cand: dict[str, Any]) -> float:
    ext = str(cand.get("ext") or "").lower().lstrip(".")
    fmt_pts = (
        100.0
        if ext in ("flac", "wav", "alac", "aiff", "ape")
        else 60.0
        if ext == "mp3"
        else 50.0
        if ext == "m4a"
        else 45.0
        if ext == "aac"
        else 30.0
    )
    br = min(int(cand.get("bitrate_kbps") or 0), 320) / 8.0
    src = str(cand.get("source") or "")
    src_pts = 15.0 if src in ("yandex", "ytmusic", "icm") else 10.0 if src == "soulseek" else 0.0
    return fmt_pts + br + src_pts


def pick_diverse_wrong_version_candidates(
    ordered_cluster: list[dict[str, Any]],
    pool: list[dict[str, Any]],
    target_dur: float,
    *,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Interleave top candidates across Soulseek, VK and SoundCloud.

    Pure quality sorting tends to put 5+ Soulseek FLAC first; if those peers are
    unreachable over P2P (5s connect timeout inside slskd), all slots would be wasted
    without ever trying VK/SoundCloud originals. Round-robin across source buckets
    keeps quality priority inside each source while guaranteeing source diversity.
    """
    seen_refs = {
        str(c.get("external_ref") or "")
        for c in ordered_cluster
        if c.get("external_ref")
    }
    combined = list(ordered_cluster)
    extra = [
        c for c in pool
        if str(c.get("external_ref") or "") not in seen_refs
        and target_dur > 0
        and float(c.get("duration_sec") or 0.0) > 0
        and abs(float(c["duration_sec"]) / target_dur - 1.0) <= 0.03
    ]
    extra.sort(key=_qscore_for_version, reverse=True)
    for c in extra:
        if len(combined) >= max(limit * 3, 18):
            break
        combined.append(c)
        if c.get("external_ref"):
            seen_refs.add(str(c["external_ref"]))

    buckets: dict[str, list[dict[str, Any]]] = {"soulseek": [], "vk": [], "soundcloud": []}
    other: list[dict[str, Any]] = []
    for c in combined:
        src = str(c.get("source") or "")
        if src in buckets:
            buckets[src].append(c)
        else:
            other.append(c)
    for b in buckets.values():
        b.sort(key=_qscore_for_version, reverse=True)
    other.sort(key=_qscore_for_version, reverse=True)

    ordered_sources = [b for b in (buckets["soulseek"], buckets["vk"], buckets["soundcloud"]) if b]
    out: list[dict[str, Any]] = []
    round_idx = 0
    while len(out) < limit:
        added_any = False
        for b in ordered_sources:
            if round_idx < len(b) and len(out) < limit:
                out.append(b[round_idx])
                added_any = True
        if not added_any:
            break
        round_idx += 1
    for c in other:
        if len(out) >= limit:
            break
        out.append(c)
    return out


def cluster_wrong_version_candidates(
    candidates: list[dict[str, Any]],
    v1_dur_sec: float,
    streaming_durations: list[float] | None = None,
    *,
    same_tol: float = 0.03,
    cluster_tol: float = 0.016,
) -> dict[str, Any]:
    """Port of case2_adjudicate.py: cluster candidate durations excluding +/-3% of V1."""
    hints = [
        float(d)
        for d in (streaming_durations or [])
        if d and (v1_dur_sec <= 0 or abs(float(d) / v1_dur_sec - 1.0) > same_tol)
    ]
    same_ver: list[dict[str, Any]] = []
    non_same: list[dict[str, Any]] = []
    for c in candidates:
        dur = float(c.get("duration_sec") or 0.0)
        if dur <= 0:
            continue
        if v1_dur_sec > 0 and abs(dur / v1_dur_sec - 1.0) <= same_tol:
            same_ver.append(c)
        else:
            non_same.append(c)

    non_same.sort(key=lambda c: float(c.get("duration_sec") or 0.0))
    clusters: list[list[dict[str, Any]]] = []
    for c in non_same:
        dur = float(c["duration_sec"])
        placed = False
        for cl in clusters:
            base = float(cl[0]["duration_sec"])
            if base > 0 and abs(dur - base) / base <= cluster_tol:
                cl.append(c)
                placed = True
                break
        if not placed:
            clusters.append([c])

    if not clusters:
        return {
            "decision": "no_original_found",
            "original_candidate": None,
            "original_cluster": [],
            "original_candidates": [],
            "same_version_candidates": same_ver,
            "streaming_durations": hints,
            "duration_ratio_v1_over_original": None,
            "version_type": None,
        }

    def _cl_score(cl: list[dict[str, Any]]) -> float:
        mean_dur = sum(float(x["duration_sec"]) for x in cl) / len(cl)
        hint_bonus = 0.0
        if hints:
            min_dist = min(abs(mean_dur - h) for h in hints)
            hint_bonus = max(0.0, 15.0 - min_dist * 3.0)
        return len(cl) * 10.0 + hint_bonus

    best_cl = max(clusters, key=_cl_score)
    ordered_cl = sorted(best_cl, key=_qscore_for_version, reverse=True)
    best_cand = ordered_cl[0]
    ratio = round(v1_dur_sec / float(best_cand["duration_sec"]), 3) if v1_dur_sec > 0 else None
    t_low = str(best_cand.get("title") or "").lower()
    if ratio is None:
        vtype = "alternate_version"
    elif ratio > 1.25:
        vtype = "slowed_reverb" if ("slowed" in t_low or "reverb" in t_low) else "extended_or_remix_128plus"
    elif ratio > 1.03:
        vtype = "slowed_reverb" if ("slowed" in t_low or "reverb" in t_low) else "slowed_or_longer_version"
    elif ratio < 0.97:
        vtype = "shortened_without_verse"
    else:
        vtype = "alternate_version"

    return {
        "decision": "original_candidate_found",
        "original_candidate": best_cand,
        "original_cluster": best_cl,
        "original_candidates": ordered_cl,
        "same_version_candidates": same_ver,
        "streaming_durations": hints,
        "duration_ratio_v1_over_original": ratio,
        "version_type": vtype,
    }
