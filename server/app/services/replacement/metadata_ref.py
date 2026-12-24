"""Metadata consistency gate, query cleaning, ISRC resolution and reference duration.

Priority of reference duration (user rule):
  1. Duration from the chosen ISRC (median across independent catalog cards for that ISRC);
  2. If no ISRC (or no duration under ISRC) — average duration from Yandex, Deezer and ICM;
  3. Fallback — measured duration of the local file V1.

Catalog searches are queried via the public connector registry (``yandex``, ``deezer``,
``icm``); per-source statuses and raw duration samples are always kept for the report.
"""

from __future__ import annotations

import asyncio
import logging
import re
import statistics
import time
from collections import defaultdict
from typing import Any

from ...connectors import get_connector
from .media_utils import ffprobe_info
from .selection import raw_norm, strip_version_words

log = logging.getLogger("kwhale.replacement.metadata_ref")

CATALOG_SOURCES = ("yandex", "deezer", "icm")

_VERSION_ARTIFACT_RE = re.compile(
    r"(?:\s*[-–—|]\s*|\s+|\(|\[)"
    r"(?:speed\s*up|sped\s*up|spedup|slowed(?:\s*\+?\s*reverb)?|reverb|nightcore|"
    r"explicit|clean|dirty|uncensored|radio\s*edit|lyrics?|official\s*(?:audio|video)?|audio|hq)"
    r"(?:\s*\)|\])?(?=\s*[-–—|]|\s*$)",
    re.IGNORECASE,
)
_BRACKETS_VERSION_RE = re.compile(
    r"[\(\[][^\]\)]*(?:speed\s*up|sped\s*up|slowed|reverb|nightcore|remix|cover|live|explicit|radio\s*edit)[^\]\)]*[\)\]]",
    re.IGNORECASE,
)
_BAD_VERSION_VOTE_RE = re.compile(
    r"\b(?:remix|remixes|slowed|speed\s*up|sped\s*up|spedup|nightcore|reverb|cover|karaoke|instrumental|"
    r"acoustic\s*version|live)\b",
    re.IGNORECASE,
)


def clean_title_for_search(title: str | None) -> str:
    """Strip version artifacts and qualifiers from a title for clean catalog search."""
    s = (title or "").strip()
    s = _BRACKETS_VERSION_RE.sub(" ", s)
    s = strip_version_words(s)
    prev = None
    while prev != s:
        prev = s
        s = _VERSION_ARTIFACT_RE.sub("", s)
    # Remove remaining bracketed explicit/remaster tags and collapse whitespace
    s = re.sub(r"\(\s*(?:explicit|clean|dirty)\s*\)", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\[\s*(?:explicit|clean|dirty)\s*\]", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" -–—|/,")
    return s or (title or "").strip()


def normalize_isrc(val: Any) -> str | None:
    s = re.sub(r"[^A-Za-z0-9]", "", str(val or "")).upper()
    return s if len(s) == 12 else None


def title_artist_match_score(
    title: str | None, artists: list[str] | None,
    ref_title: str | None, ref_artists: list[str] | None,
) -> float:
    """Lightweight token similarity to filter catalog search results to the same song."""
    t1 = raw_norm(clean_title_for_search(title))
    t2 = raw_norm(clean_title_for_search(ref_title))
    if not t1 or not t2:
        return 0.0
    if t1 == t2:
        tscore = 1.0
    elif f" {t1} " in f" {t2} " or f" {t2} " in f" {t1} ":
        tscore = 0.85
    else:
        w1 = set(t1.split())
        w2 = set(t2.split())
        tscore = len(w1 & w2) / max(1, max(len(w1), len(w2)))
    a1 = " ".join(sorted(raw_norm(a) for a in (artists or []) if a))
    a2 = " ".join(sorted(raw_norm(a) for a in (ref_artists or []) if a))
    if a1 and a2:
        ascore = 1.0 if (a1 == a2 or a1 in a2 or a2 in a1) else (
            len(set(a1.split()) & set(a2.split())) / max(1, len(set(a1.split()) | set(a2.split())))
        )
    else:
        ascore = 0.5
    return round(0.65 * tscore + 0.35 * ascore, 4)


def evaluate_metadata_gate(
    track_row: dict[str, Any],
    probe: dict[str, Any],
    source_meta_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare DB metadata vs embedded file tags and measured duration."""
    db_title = str(track_row.get("title") or "")
    db_artists = list(track_row.get("artists") or [])
    db_dur = float(track_row.get("duration_sec") or 0.0)
    tags = (probe or {}).get("tags") or {}
    tag_title = str(tags.get("title") or "").strip()
    tag_artist_str = str(tags.get("artist") or "").strip()
    tag_artists = [a.strip() for a in re.split(r"[,;/&]|feat\.", tag_artist_str) if a.strip()] if tag_artist_str else []
    file_dur = float(probe.get("duration_sec") or 0.0)
    tag_isrc = normalize_isrc(tags.get("isrc"))

    reasons: list[str] = []
    dur_diff = abs(db_dur - file_dur) if (db_dur > 0 and file_dur > 0) else 0.0
    if db_dur > 0 and file_dur > 0 and dur_diff > 3.0:
        reasons.append(f"duration_db_vs_file_diff:{dur_diff:.2f}s(db={db_dur:.0f},file={file_dur:.1f})")

    clean_db_t = raw_norm(clean_title_for_search(db_title))
    clean_tag_t = raw_norm(clean_title_for_search(tag_title))
    raw_title_diff = bool(tag_title and raw_norm(db_title) != raw_norm(tag_title))
    hard_title_diff = bool(
        tag_title and clean_db_t and clean_tag_t and clean_db_t != clean_tag_t
        and clean_db_t not in clean_tag_t and clean_tag_t not in clean_db_t
    )
    if raw_title_diff:
        reasons.append("title_db_vs_file_tag_differs")

    db_a = raw_norm(db_artists[0] if db_artists else "")
    tag_a = raw_norm(tag_artists[0] if tag_artists else "")
    artist_diff = bool(db_a and tag_a and db_a != tag_a and db_a not in tag_a and tag_a not in db_a)
    if artist_diff:
        reasons.append("artist_db_vs_file_tag_differs")

    # Also check source metadata snapshots disagreeing wildly on duration/title
    other_titles: set[str] = set()
    other_isrcs: set[str] = set()
    for m in source_meta_rows or []:
        mt = clean_title_for_search(m.get("title"))
        if mt and title_artist_match_score(mt, m.get("artists"), db_title, db_artists) < 0.45:
            other_titles.add(str(m.get("connector")))
        mi = normalize_isrc(m.get("isrc"))
        if mi:
            other_isrcs.add(mi)
    if other_titles and not hard_title_diff:
        reasons.append(f"source_metadata_titles_differ:{sorted(other_titles)[:4]}")

    # "broken metadata" when DB title/duration do not agree with the file itself
    broken = bool(dur_diff > 3.0 or (tag_title and hard_title_diff) or artist_diff)
    db_isrc = normalize_isrc(track_row.get("isrc"))
    if db_isrc and tag_isrc and db_isrc != tag_isrc:
        broken = True
        reasons.append(f"isrc_db_vs_file_tag_differs:{db_isrc}!={tag_isrc}")

    return {
        "broken": broken,
        "reasons": reasons,
        "db": {"title": db_title, "artists": db_artists, "duration_sec": db_dur or None, "isrc": db_isrc},
        "file": {
            "title": tag_title or None, "artists": tag_artists, "duration_sec": file_dur or None,
            "isrc": tag_isrc, "codec": (probe or {}).get("codec"),
            "bitrate_kbps": (probe or {}).get("bitrate_kbps"),
        },
        "duration_diff_sec": round(dur_diff, 3),
        "has_hard_title_conflict": hard_title_diff,
        "distinct_tag_isrcs": sorted(other_isrcs),
    }


async def _search_catalog_source(
    source_name: str, queries: list[str], limit: int = 12
) -> tuple[str, list[dict[str, Any]], str | None]:
    """Query one catalog connector across queries (dedup by external_id). Returns (status, items, err)."""
    conn = get_connector(source_name)
    if conn is None:
        return "disabled", [], "connector_not_registered"
    try:
        if not await asyncio.wait_for(conn.is_available(), timeout=8.0):
            return "offline", [], "is_available_false"
    except Exception as exc:  # noqa: BLE001
        return "error", [], f"availability:{type(exc).__name__}"

    seen: dict[str, dict[str, Any]] = {}
    statuses: list[str] = []
    last_err: str | None = None
    for q in queries:
        if not q:
            continue
        try:
            metas = await asyncio.wait_for(conn.search(q, limit=limit), timeout=12.0)
            statuses.append("ok")
            for m in metas or []:
                key = str(m.external_id)
                if key not in seen:
                    seen[key] = {
                        "source": source_name,
                        "external_id": key,
                        "title": str(m.title or ""),
                        "artists": list(m.artists or []),
                        "album": m.album or "",
                        "duration_sec": float(m.duration_sec or 0.0),
                        "isrc": normalize_isrc(m.isrc),
                        "quality_tier": int(m.quality_tier or 0),
                        "year": m.year,
                    }
        except Exception as exc:  # noqa: BLE001
            st = "timeout" if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) else "error"
            statuses.append(st)
            last_err = f"{type(exc).__name__}: {str(exc)[:140]}"
    status = "ok" if "ok" in statuses else (statuses[0] if statuses else "error")
    return status, list(seen.values()), last_err


def _card_is_version_junk(card: dict[str, Any], target_clean_title: str) -> bool:
    t = str(card.get("title") or "")
    al = str(card.get("album") or "")
    # Only treat version tag as disqualifying when the target's own clean title doesn't carry it
    for label, text in (("title", t), ("album", al)):
        m = _BAD_VERSION_VOTE_RE.search(text or "")
        if m and raw_norm(m.group(0)) not in raw_norm(target_clean_title):
            # Album name "Greatest Hits Remix"? Keep title strict; album check looser
            if label == "title":
                return True
    return False


def vote_and_pick_isrc(
    catalog_items: dict[str, list[dict[str, Any]]],
    query_title: str,
    query_artists: list[str],
    existing_isrc: str | None = None,
    track_source_meta: list[dict[str, Any]] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Pick ISRC by independent-catalog weighted vote (not by duplicate link count)."""
    weights: dict[str, float] = defaultdict(float)
    support_sources: dict[str, set[str]] = defaultdict(set)
    examples: dict[str, list[str]] = defaultdict(list)

    for src, items in catalog_items.items():
        per_isrc_best: dict[str, float] = {}
        for it in items[:10]:
            isrc = normalize_isrc(it.get("isrc"))
            if not isrc:
                continue
            sim = title_artist_match_score(it.get("title"), it.get("artists"), query_title, query_artists)
            if sim < 0.55:
                continue
            penalty = 0.25 if _card_is_version_junk(it, query_title) else 1.0
            sc = sim * penalty
            per_isrc_best[isrc] = max(per_isrc_best.get(isrc, 0.0), sc)
        for isrc, sc in per_isrc_best.items():
            weights[isrc] += sc
            support_sources[isrc].add(src)
            if len(examples[isrc]) < 5:
                for it in items:
                    if normalize_isrc(it.get("isrc")) == isrc:
                        examples[isrc].append(f"{it.get('title')} / {', '.join(it.get('artists') or [])}")
                        break

    # Supplement with already stored metadata ISRC snapshots from catalogs
    meta_weights: dict[str, float] = defaultdict(float)
    for m in track_source_meta or []:
        mi = normalize_isrc(m.get("isrc"))
        if not mi or m.get("connector") not in CATALOG_SOURCES:
            continue
        sim = title_artist_match_score(m.get("title"), m.get("artists"), query_title, query_artists)
        if sim >= 0.55:
            meta_weights[mi] = max(meta_weights[mi], 0.5 * sim)
    for mi, w in meta_weights.items():
        weights[mi] += w

    if existing_isrc:
        # Existing track ISRC gets one anchor vote (normalized to catalog weight scale)
        weights[existing_isrc] += 1.0
        support_sources[existing_isrc].add("tracks_db")

    detail = {
        "votes": {k: round(v, 3) for k, v in sorted(weights.items(), key=lambda kv: -kv[1])[:10]},
        "support_by_isrc": {k: sorted(v) for k, v in support_sources.items()},
        "examples": dict(examples),
    }
    if not weights:
        return None, detail
    # Deterministic tie-break: highest score, then more independent sources, then lexicographic ISRC
    max_score = max(weights.values())
    top = [k for k, v in weights.items() if v >= max_score - 1e-6]
    top.sort(key=lambda k: (-len(support_sources.get(k, ())), k))
    winner = top[0]
    detail["winner"] = winner
    return winner, detail


async def resolve_reference(
    track_row: dict[str, Any],
    kind: str,
    probe: dict[str, Any] | None = None,
    metadata_gate: dict[str, Any] | None = None,
    source_meta_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve reference ISRC, duration, canonical card and clean search terms."""
    t0 = time.monotonic()
    if probe is None:
        probe = await asyncio.to_thread(ffprobe_info, str(track_row.get("file_path") or "")) if track_row.get("file_path") else {}
    if metadata_gate is None and track_row.get("file_path"):
        metadata_gate = evaluate_metadata_gate(track_row, probe, source_meta_rows)
    gate = metadata_gate or {"broken": False, "file": {}, "db": {}}

    db_title = str(track_row.get("title") or "")
    db_artists = [str(a) for a in (track_row.get("artists") or []) if a]
    ft = ((gate.get("file") or {}).get("title"))
    fa = ((gate.get("file") or {}).get("artists")) or []

    clean_db_title = clean_title_for_search(db_title)
    clean_tag_title = clean_title_for_search(ft) if ft else ""

    # Candidate (title, artists) pairs to try in catalogs: broken metadata prefers whichever yields ISRC consensus
    query_pairs: list[tuple[str, list[str]]] = []
    if not gate.get("broken") or not clean_tag_title:
        query_pairs.append((clean_db_title, db_artists))
        if clean_tag_title and (clean_tag_title.lower() != clean_db_title.lower() or (fa and fa != db_artists)):
            query_pairs.append((clean_tag_title, fa or db_artists))
    else:
        query_pairs.append((clean_tag_title, fa or db_artists))
        query_pairs.append((clean_db_title, db_artists))

    # Run catalog search on primary pair (and second pair if primary is metadata-broken or yields no ISRC)
    sources_status: dict[str, str] = {}
    sources_error: dict[str, str | None] = {}
    catalog_items: dict[str, list[dict[str, Any]]] = {}
    used_pair = query_pairs[0]
    isrc_queries: dict[str, list[dict[str, Any]]] = {}

    for pair_idx, (qt, qa) in enumerate(query_pairs[:2]):
        qs = [f"{qa[0]} {qt}".strip() if qa else qt, qt] if qt else []
        results = await asyncio.gather(
            *(_search_catalog_source(s, qs, limit=12) for s in CATALOG_SOURCES)
        )
        pair_items: dict[str, list[dict[str, Any]]] = {}
        for (st, items, err), src in zip(results, CATALOG_SOURCES, strict=True):
            pair_items[src] = items
            if pair_idx == 0:
                sources_status[src] = st
                sources_error[src] = err
        primary_winner, _ = vote_and_pick_isrc(pair_items, qt, qa, None, source_meta_rows if pair_idx == 0 else None)
        if pair_idx == 0:
            catalog_items = pair_items
            used_pair = (qt, qa)
        if primary_winner or gate.get("broken") is False or pair_idx == len(query_pairs[:2]) - 1:
            if pair_idx > 0:
                # Merge pair-2 extra catalog items into catalog_items (dedup by external_id per source)
                for src, lst in pair_items.items():
                    have = {x["external_id"] for x in catalog_items.get(src, [])}
                    catalog_items.setdefault(src, []).extend(x for x in lst if x["external_id"] not in have)
                used_pair = (qt, qa)
            break

    qt, qa = used_pair
    existing_isrc = normalize_isrc(track_row.get("isrc"))
    if kind == "quality_scan":
        existing_isrc = existing_isrc or normalize_isrc((gate.get("file") or {}).get("isrc"))

    winner_isrc, isrc_vote_detail = vote_and_pick_isrc(
        catalog_items, qt, qa, existing_isrc, source_meta_rows
    )
    if existing_isrc and normalize_isrc((gate.get("file") or {}).get("isrc")) == existing_isrc:
        # File tag ISRC confirms track ISRC strongly
        isrc_vote_detail["file_tag_isrc_confirms_db"] = True

    # Fetch exact ISRC cards (by direct ISRC query) for the winner and DB ISRC so duration/metadata come from that ISRC
    isrcs_to_fetch = list(dict.fromkeys(x for x in (winner_isrc, existing_isrc) if x))
    for isrc in isrcs_to_fetch[:2]:
        if isrc in isrc_queries:
            continue
        res = await asyncio.gather(*(_search_catalog_source(s, [isrc], limit=5) for s in CATALOG_SOURCES))
        merged_exact: list[dict[str, Any]] = []
        for (_st, items, _err), _src in zip(res, CATALOG_SOURCES, strict=True):
            for it in items:
                if normalize_isrc(it.get("isrc")) == isrc:
                    merged_exact.append(it)
        isrc_queries[isrc] = merged_exact

    target_isrc = winner_isrc
    chosen_cards: list[dict[str, Any]] = []
    durations_by_source: dict[str, list[float]] = {s: [] for s in CATALOG_SOURCES}

    def _collect_cards_for_isrc(isrc: str | None) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
        cards: list[dict[str, Any]] = []
        durs: dict[str, list[float]] = {s: [] for s in CATALOG_SOURCES}
        if not isrc:
            return cards, durs
        seen_ids: set[tuple[str, str]] = set()
        pool_lists = list(isrc_queries.get(isrc, []))
        for lst in catalog_items.values():
            pool_lists.extend(lst)
        for m in source_meta_rows or []:
            if normalize_isrc(m.get("isrc")) == isrc:
                pool_lists.append({
                    "source": str(m.get("connector") or "meta"), "external_id": f"meta_{m.get('connector')}",
                    "title": m.get("title") or "", "artists": m.get("artists") or [],
                    "album": m.get("album") or "", "duration_sec": float(m.get("duration_sec") or 0.0),
                    "isrc": isrc,
                })
        for c in pool_lists:
            if normalize_isrc(c.get("isrc")) != isrc:
                continue
            key = (str(c.get("source")), str(c.get("external_id")))
            if key in seen_ids:
                continue
            seen_ids.add(key)
            cards.append(c)
            dsec = float(c.get("duration_sec") or 0.0)
            if dsec > 0 and c.get("source") in durs:
                durs[c["source"]].append(round(dsec, 3))
        return cards, durs

    ref_duration_s: float | None = None
    duration_basis = ""
    duration_values_used: list[float] = []
    if target_isrc:
        chosen_cards, durations_by_source = _collect_cards_for_isrc(target_isrc)
        all_isrc_durs = [float(c["duration_sec"]) for c in chosen_cards if float(c.get("duration_sec") or 0) > 0]
        if all_isrc_durs:
            ref_duration_s = round(float(statistics.median(all_isrc_durs)), 2)
            duration_values_used = sorted(set(all_isrc_durs))
            duration_basis = "isrc_median"

    # If no ISRC or no duration under ISRC -> average duration from Yandex, Deezer and ICM (user rule)
    avg_yandex_deezer_icm: dict[str, Any] | None = None
    if ref_duration_s is None:
        avg_sources: dict[str, float] = {}
        for src in CATALOG_SOURCES:
            src_items = catalog_items.get(src, [])
            matched_durs: list[float] = []
            for it in src_items:
                sim = title_artist_match_score(it.get("title"), it.get("artists"), qt, qa)
                if sim >= 0.65 and not _card_is_version_junk(it, qt) and float(it.get("duration_sec") or 0) > 0:
                    matched_durs.append(float(it["duration_sec"]))
            # One duration per catalog source (median within that source so one catalog can't bias mean)
            if matched_durs:
                avg_sources[src] = round(float(statistics.median(matched_durs)), 3)
                durations_by_source[src] = sorted(set(durations_by_source.get(src, []) + [round(d, 3) for d in matched_durs]))
        avg_vals = list(avg_sources.values())
        avg_yandex_deezer_icm = {
            "per_source_duration": avg_sources,
            "values_averaged": avg_vals,
            "mean": round(sum(avg_vals) / len(avg_vals), 2) if avg_vals else None,
        }
        if avg_vals:
            ref_duration_s = round(sum(avg_vals) / len(avg_vals), 2)
            duration_values_used = avg_vals
            duration_basis = "avg_yandex_deezer_icm"
        else:
            v1d = float(probe.get("duration_sec") or track_row.get("duration_sec") or 0.0)
            if v1d > 0:
                ref_duration_s = round(v1d, 2)
                duration_values_used = [ref_duration_s]
                duration_basis = "v1_file_fallback"

    # Canonical metadata from chosen ISRC cards (preferred source order yandex -> deezer -> icm) or clean query pair
    src_priority = {"deezer": 3, "yandex": 2, "icm": 1, "meta": 0}
    ordered_cards = sorted(chosen_cards, key=lambda c: -src_priority.get(str(c.get("source")), 0))
    canon_title = qt or clean_db_title
    canon_artists = qa or db_artists
    canon_album = ""
    canon_year: int | None = None
    if target_isrc and ordered_cards:
        # Pick card from best-priority source with non-empty title/artists and non-junk version name
        best_card = next(
            (c for c in ordered_cards if c.get("title") and c.get("artists") and not _card_is_version_junk(c, qt)),
            next((c for c in ordered_cards if c.get("title") and c.get("artists")), None),
        )
        if best_card:
            canon_title = str(best_card["title"])
            canon_artists = list(best_card["artists"])
            canon_album = str(best_card.get("album") or "")
            canon_year = best_card.get("year")
    else:
        # Use best matching non-junk catalog card title/artists to drop (speed up) / artifact suffixes
        best_match: tuple[float, dict[str, Any]] | None = None
        for src in CATALOG_SOURCES:
            for it in catalog_items.get(src, [])[:6]:
                if _card_is_version_junk(it, qt):
                    continue
                sim = title_artist_match_score(it.get("title"), it.get("artists"), qt, qa)
                if sim >= 0.65 and (best_match is None or sim > best_match[0]):
                    best_match = (sim, it)
        if best_match:
            c = best_match[1]
            canon_title = str(c["title"]) or canon_title
            canon_artists = list(c["artists"]) or canon_artists
            canon_album = str(c.get("album") or "")

    # Clean title/artists for audio search (Soulseek/VK/SC)
    search_title_clean = clean_title_for_search(canon_title) or clean_db_title
    search_artist_clean = str(canon_artists[0] if canon_artists else (db_artists[0] if db_artists else "")).strip()

    return {
        "isrc": target_isrc,
        "isrc_in_db": existing_isrc,
        "isrc_votes": isrc_vote_detail,
        "ref_duration_s": ref_duration_s,
        "duration_basis": duration_basis,
        "duration_values_used": duration_values_used,
        "durations_by_source": durations_by_source,
        "avg_yandex_deezer_icm": avg_yandex_deezer_icm,
        "canonical": {
            "title": canon_title, "artists": canon_artists, "album": canon_album, "year": canon_year,
        },
        "clean_query": {
            "title": search_title_clean, "artist": search_artist_clean,
            "artist_title_q": f"{search_artist_clean} {search_title_clean}".strip(),
            "title_only_q": search_title_clean,
        },
        "sources_status": sources_status,
        "sources_error": sources_error,
        "isrc_exact_card_count": len(chosen_cards),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
