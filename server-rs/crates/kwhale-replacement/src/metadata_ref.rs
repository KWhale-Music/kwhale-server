//! Metadata consistency gate, query cleaning, ISRC resolution, and reference duration.
//!
//! Native Rust port of `app/services/replacement/metadata_ref.py`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use kwhale_connectors::ConnectorRegistry;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::media_utils::ProbeInfo;
use crate::selection::{raw_norm, strip_version_words};

pub const CATALOG_SOURCES: &[&str] = &["yandex", "deezer", "icm"];

fn re_version_artifact() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\s*[-–—|]\s*|\s+|\(|\[)(?:speed\s*up|sped\s*up|spedup|slowed(?:\s*\+?\s*reverb)?|reverb|nightcore|explicit|clean|dirty|uncensored|radio\s*edit|lyrics?|official\s*(?:audio|video)?|audio|hq)(?:\s*\)|\])?(\s*[-–—|]|\s*$)",
        )
        .unwrap()
    })
}

fn re_brackets_version() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)[\(\[][^\]\)]*(?:speed\s*up|sped\s*up|slowed|reverb|nightcore|remix|cover|live|explicit|radio\s*edit)[^\]\)]*[\)\]]",
        )
        .unwrap()
    })
}

fn re_bad_version_vote() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:remix|remixes|slowed|speed\s*up|sped\s*up|spedup|nightcore|reverb|cover|karaoke|instrumental|acoustic\s*version|live)\b",
        )
        .unwrap()
    })
}

fn re_explicit_paren() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)[\(\[]\s*(?:explicit|clean|dirty)\s*[\)\]]").unwrap())
}

fn re_artist_split() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[,;/&]|feat\.").unwrap())
}

fn re_ws() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\s+").unwrap())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CatalogCard {
    pub source: String,
    pub external_id: String,
    pub title: String,
    #[serde(default)]
    pub artists: Vec<String>,
    #[serde(default)]
    pub album: String,
    pub duration_sec: f64,
    pub isrc: Option<String>,
    #[serde(default)]
    pub quality_tier: i32,
    pub year: Option<i32>,
    #[serde(default)]
    pub cover_url: Option<String>,
    #[serde(default)]
    pub genre: Option<String>,
    #[serde(default)]
    pub track_number: Option<i32>,
    #[serde(default)]
    pub disc_number: Option<i32>,
    #[serde(default)]
    pub explicit: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrackInput {
    pub title: String,
    #[serde(default)]
    pub artists: Vec<String>,
    pub duration_sec: Option<f64>,
    pub isrc: Option<String>,
    pub file_path: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SourceMetaRow {
    pub connector: String,
    pub external_id: String,
    pub title: String,
    #[serde(default)]
    pub artists: Vec<String>,
    #[serde(default)]
    pub album: String,
    pub isrc: Option<String>,
    pub duration_sec: Option<f64>,
}

#[async_trait]
pub trait CatalogSearcher: Send + Sync {
    async fn search_catalog(
        &self,
        source_name: &str,
        queries: &[String],
        limit: usize,
    ) -> (String, Vec<CatalogCard>, Option<String>);
}

pub struct RegistryCatalogSearcher(pub Arc<ConnectorRegistry>);

#[async_trait]
impl CatalogSearcher for RegistryCatalogSearcher {
    async fn search_catalog(
        &self,
        source_name: &str,
        queries: &[String],
        limit: usize,
    ) -> (String, Vec<CatalogCard>, Option<String>) {
        let Some(conn) = self.0.get(source_name) else {
            return (
                "disabled".to_owned(),
                Vec::new(),
                Some("connector_not_registered".to_owned()),
            );
        };
        match tokio::time::timeout(Duration::from_secs(8), conn.is_available()).await {
            Ok(true) => {}
            Ok(false) => {
                return (
                    "offline".to_owned(),
                    Vec::new(),
                    Some("is_available_false".to_owned()),
                );
            }
            Err(_) => {
                return (
                    "error".to_owned(),
                    Vec::new(),
                    Some("availability:timeout".to_owned()),
                );
            }
        }

        let mut seen_ids = HashSet::<String>::new();
        let mut cards = Vec::<CatalogCard>::new();
        let mut statuses = Vec::new();
        let mut last_err: Option<String> = None;
        for q in queries {
            if q.is_empty() {
                continue;
            }
            match tokio::time::timeout(Duration::from_secs(12), conn.search(q, limit)).await {
                Ok(Ok(metas)) => {
                    statuses.push("ok");
                    for m in metas {
                        let key = m.external_id.clone();
                        if seen_ids.insert(key.clone()) {
                            cards.push(CatalogCard {
                                source: source_name.to_owned(),
                                external_id: key,
                                title: m.title,
                                artists: m.artists,
                                album: m.album.unwrap_or_default(),
                                duration_sec: m.duration_sec.unwrap_or(0) as f64,
                                isrc: m.isrc.as_deref().and_then(normalize_isrc),
                                quality_tier: m.quality_tier,
                                year: m.year,
                                cover_url: m.cover_url,
                                genre: m.genre,
                                track_number: m.track_number,
                                disc_number: m.disc_number,
                                explicit: m.explicit,
                            });
                        }
                    }
                }
                Ok(Err(e)) => {
                    statuses.push("error");
                    let msg = e.to_string();
                    last_err = Some(kwhale_core::text::head_chars(&msg, 140).to_owned());
                }
                Err(_) => {
                    statuses.push("timeout");
                    last_err = Some("timeout".to_owned());
                }
            }
        }
        let status = if statuses.contains(&"ok") {
            "ok"
        } else {
            statuses.first().copied().unwrap_or("error")
        };
        (status.to_owned(), cards, last_err)
    }
}

pub fn clean_title_for_search(title: &str) -> String {
    let mut s = re_brackets_version()
        .replace_all(title.trim(), " ")
        .into_owned();
    s = strip_version_words(&s);
    loop {
        let next = re_version_artifact().replace_all(&s, "$1").into_owned();
        if next == s {
            break;
        }
        s = next;
    }
    s = re_explicit_paren().replace_all(&s, " ").into_owned();
    s = re_ws()
        .replace_all(&s, " ")
        .trim_matches(|c: char| matches!(c, ' ' | '-' | '–' | '—' | '|' | '/' | ','))
        .to_owned();
    if s.is_empty() {
        title.trim().to_owned()
    } else {
        s
    }
}

pub fn normalize_isrc(val: &str) -> Option<String> {
    let s: String = val
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    (s.len() == 12).then_some(s)
}

pub fn title_artist_match_score(
    title: &str,
    artists: &[String],
    ref_title: &str,
    ref_artists: &[String],
) -> f64 {
    let t1 = raw_norm(&clean_title_for_search(title));
    let t2 = raw_norm(&clean_title_for_search(ref_title));
    if t1.is_empty() || t2.is_empty() {
        return 0.0;
    }
    let tscore = if t1 == t2 {
        1.0
    } else if format!(" {t2} ").contains(&format!(" {t1} "))
        || format!(" {t1} ").contains(&format!(" {t2} "))
    {
        0.85
    } else {
        let w1: HashSet<&str> = t1.split_whitespace().collect();
        let w2: HashSet<&str> = t2.split_whitespace().collect();
        w1.intersection(&w2).count() as f64 / w1.len().max(w2.len()).max(1) as f64
    };

    let mut a1_parts: Vec<String> = artists
        .iter()
        .filter(|a| !a.is_empty())
        .map(|a| raw_norm(a))
        .collect();
    a1_parts.sort();
    let mut a2_parts: Vec<String> = ref_artists
        .iter()
        .filter(|a| !a.is_empty())
        .map(|a| raw_norm(a))
        .collect();
    a2_parts.sort();
    let a1 = a1_parts.join(" ");
    let a2 = a2_parts.join(" ");

    let ascore = if !a1.is_empty() && !a2.is_empty() {
        if a1 == a2 || a2.contains(&a1) || a1.contains(&a2) {
            1.0
        } else {
            let s1: HashSet<&str> = a1.split_whitespace().collect();
            let s2: HashSet<&str> = a2.split_whitespace().collect();
            s1.intersection(&s2).count() as f64 / s1.union(&s2).count().max(1) as f64
        }
    } else {
        0.5
    };
    ((0.65 * tscore + 0.35 * ascore) * 10_000.0).round() / 10_000.0
}

pub fn evaluate_metadata_gate(
    track: &TrackInput,
    probe: &ProbeInfo,
    source_meta_rows: &[SourceMetaRow],
) -> Value {
    let db_title = &track.title;
    let db_artists = &track.artists;
    let db_dur = track.duration_sec.unwrap_or(0.0);
    let tag_title = probe
        .tags
        .get("title")
        .map(|s| s.trim().to_owned())
        .unwrap_or_default();
    let tag_artist_str = probe.tags.get("artist").map(|s| s.trim()).unwrap_or("");
    let tag_artists: Vec<String> = if tag_artist_str.is_empty() {
        Vec::new()
    } else {
        re_artist_split()
            .split(tag_artist_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    };
    let file_dur = probe.duration_sec.unwrap_or(0.0);
    let tag_isrc = probe.tags.get("isrc").and_then(|s| normalize_isrc(s));

    let mut reasons = Vec::new();
    let dur_diff = if db_dur > 0.0 && file_dur > 0.0 {
        (db_dur - file_dur).abs()
    } else {
        0.0
    };
    if db_dur > 0.0 && file_dur > 0.0 && dur_diff > 3.0 {
        reasons.push(format!(
            "duration_db_vs_file_diff:{dur_diff:.2}s(db={db_dur:.0},file={file_dur:.1})"
        ));
    }

    let clean_db_t = raw_norm(&clean_title_for_search(db_title));
    let clean_tag_t = raw_norm(&clean_title_for_search(&tag_title));
    let raw_title_diff = !tag_title.is_empty() && raw_norm(db_title) != raw_norm(&tag_title);
    let hard_title_diff = !tag_title.is_empty()
        && !clean_db_t.is_empty()
        && !clean_tag_t.is_empty()
        && clean_db_t != clean_tag_t
        && !clean_tag_t.contains(&clean_db_t)
        && !clean_db_t.contains(&clean_tag_t);
    if raw_title_diff {
        reasons.push("title_db_vs_file_tag_differs".to_owned());
    }

    let db_a = raw_norm(db_artists.first().map(String::as_str).unwrap_or(""));
    let tag_a = raw_norm(tag_artists.first().map(String::as_str).unwrap_or(""));
    let artist_diff = !db_a.is_empty()
        && !tag_a.is_empty()
        && db_a != tag_a
        && !tag_a.contains(&db_a)
        && !db_a.contains(&tag_a);
    if artist_diff {
        reasons.push("artist_db_vs_file_tag_differs".to_owned());
    }

    let mut other_titles = BTreeSet::new();
    let mut other_isrcs = BTreeSet::new();
    for m in source_meta_rows {
        let mt = clean_title_for_search(&m.title);
        if !mt.is_empty() && title_artist_match_score(&mt, &m.artists, db_title, db_artists) < 0.45
        {
            other_titles.insert(m.connector.clone());
        }
        if let Some(mi) = m.isrc.as_deref().and_then(normalize_isrc) {
            other_isrcs.insert(mi);
        }
    }
    if !other_titles.is_empty() && !hard_title_diff {
        let list: Vec<String> = other_titles.into_iter().take(4).collect();
        reasons.push(format!("source_metadata_titles_differ:{list:?}"));
    }

    let mut broken = dur_diff > 3.0 || (!tag_title.is_empty() && hard_title_diff) || artist_diff;
    let db_isrc = track.isrc.as_deref().and_then(normalize_isrc);
    if let (Some(di), Some(ti)) = (db_isrc.as_deref(), tag_isrc.as_deref())
        && di != ti
    {
        broken = true;
        reasons.push(format!("isrc_db_vs_file_tag_differs:{di}!={ti}"));
    }

    json!({
        "broken": broken,
        "reasons": reasons,
        "db": {
            "title": db_title,
            "artists": db_artists,
            "duration_sec": (db_dur > 0.0).then_some(db_dur),
            "isrc": db_isrc,
        },
        "file": {
            "title": (!tag_title.is_empty()).then_some(tag_title),
            "artists": tag_artists,
            "duration_sec": (file_dur > 0.0).then_some(file_dur),
            "isrc": tag_isrc,
            "codec": probe.codec,
            "bitrate_kbps": probe.bitrate_kbps,
        },
        "duration_diff_sec": (dur_diff * 1000.0).round() / 1000.0,
        "has_hard_title_conflict": hard_title_diff,
        "distinct_tag_isrcs": other_isrcs.into_iter().collect::<Vec<_>>(),
    })
}

fn card_is_version_junk(card: &CatalogCard, target_clean_title: &str) -> bool {
    if let Some(m) = re_bad_version_vote().find(&card.title) {
        let target_norm = raw_norm(target_clean_title);
        if !target_norm.contains(&raw_norm(m.as_str())) {
            return true;
        }
    }
    false
}

pub fn vote_and_pick_isrc(
    catalog_items: &BTreeMap<String, Vec<CatalogCard>>,
    query_title: &str,
    query_artists: &[String],
    existing_isrc: Option<&str>,
    source_meta_rows: &[SourceMetaRow],
) -> (Option<String>, Value) {
    let mut weights = BTreeMap::<String, f64>::new();
    let mut support_sources = BTreeMap::<String, BTreeSet<String>>::new();
    let mut examples = BTreeMap::<String, Vec<String>>::new();

    for (src, items) in catalog_items {
        let mut per_isrc_best = HashMap::<String, f64>::new();
        for it in items.iter().take(10) {
            let Some(isrc) = it.isrc.as_deref().and_then(normalize_isrc) else {
                continue;
            };
            let sim = title_artist_match_score(&it.title, &it.artists, query_title, query_artists);
            if sim < 0.55 {
                continue;
            }
            let penalty = if card_is_version_junk(it, query_title) {
                0.25
            } else {
                1.0
            };
            let sc = sim * penalty;
            let entry = per_isrc_best.entry(isrc).or_insert(0.0);
            if sc > *entry {
                *entry = sc;
            }
        }
        for (isrc, sc) in per_isrc_best {
            *weights.entry(isrc.clone()).or_insert(0.0) += sc;
            support_sources
                .entry(isrc.clone())
                .or_default()
                .insert(src.clone());
            let ex = examples.entry(isrc.clone()).or_default();
            if ex.len() < 5
                && let Some(it) = items
                    .iter()
                    .find(|x| x.isrc.as_deref().and_then(normalize_isrc).as_deref() == Some(&isrc))
            {
                ex.push(format!("{} / {}", it.title, it.artists.join(", ")));
            }
        }
    }

    let mut meta_weights = HashMap::<String, f64>::new();
    for m in source_meta_rows {
        if !CATALOG_SOURCES.contains(&m.connector.as_str()) {
            continue;
        }
        let Some(mi) = m.isrc.as_deref().and_then(normalize_isrc) else {
            continue;
        };
        let sim = title_artist_match_score(&m.title, &m.artists, query_title, query_artists);
        if sim >= 0.55 {
            let e = meta_weights.entry(mi).or_insert(0.0);
            if 0.5 * sim > *e {
                *e = 0.5 * sim;
            }
        }
    }
    for (mi, w) in meta_weights {
        *weights.entry(mi).or_insert(0.0) += w;
    }

    if let Some(ex_i) = existing_isrc.and_then(normalize_isrc) {
        *weights.entry(ex_i.clone()).or_insert(0.0) += 1.0;
        support_sources
            .entry(ex_i)
            .or_default()
            .insert("tracks_db".to_owned());
    }

    let mut votes_sorted: Vec<(String, f64)> = weights
        .iter()
        .map(|(k, &v)| (k.clone(), (v * 1000.0).round() / 1000.0))
        .collect();
    votes_sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut votes_map = serde_json::Map::new();
    for (k, v) in votes_sorted.into_iter().take(10) {
        votes_map.insert(k, json!(v));
    }
    let support_map: BTreeMap<String, Vec<String>> = support_sources
        .iter()
        .map(|(k, set)| (k.clone(), set.iter().cloned().collect()))
        .collect();

    if weights.is_empty() {
        return (
            None,
            json!({
                "votes": votes_map,
                "support_by_isrc": support_map,
                "examples": examples,
            }),
        );
    }

    let max_score = weights.values().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut top: Vec<String> = weights
        .iter()
        .filter(|(_, v)| **v >= max_score - 1e-6)
        .map(|(k, _)| k.clone())
        .collect();
    top.sort_by(|a, b| {
        let sa = support_sources.get(a).map_or(0, BTreeSet::len);
        let sb = support_sources.get(b).map_or(0, BTreeSet::len);
        sb.cmp(&sa).then_with(|| a.cmp(b))
    });
    let winner = top[0].clone();
    let detail = json!({
        "votes": votes_map,
        "support_by_isrc": support_map,
        "examples": examples,
        "winner": winner,
    });
    (Some(winner), detail)
}

fn median_f64(vals: &[f64]) -> f64 {
    let mut tmp = vals.to_vec();
    tmp.sort_by(|a, b| a.total_cmp(b));
    let m = tmp.len() / 2;
    if tmp.len() % 2 == 1 {
        tmp[m]
    } else {
        0.5 * (tmp[m - 1] + tmp[m])
    }
}

pub async fn resolve_reference(
    searcher: &dyn CatalogSearcher,
    track: &TrackInput,
    kind: &str,
    probe: &ProbeInfo,
    metadata_gate: Option<&Value>,
    source_meta_rows: &[SourceMetaRow],
) -> Value {
    let t0 = Instant::now();
    let owned_gate;
    let gate = match metadata_gate {
        Some(g) => g,
        None => {
            owned_gate = if track.file_path.is_some() {
                evaluate_metadata_gate(track, probe, source_meta_rows)
            } else {
                json!({ "broken": false, "file": {}, "db": {} })
            };
            &owned_gate
        }
    };

    let db_title = &track.title;
    let db_artists: Vec<String> = track
        .artists
        .iter()
        .filter(|a| !a.is_empty())
        .cloned()
        .collect();
    let ft = gate
        .pointer("/file/title")
        .and_then(Value::as_str)
        .unwrap_or("");
    let fa: Vec<String> = gate
        .pointer("/file/artists")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let clean_db_title = clean_title_for_search(db_title);
    let clean_tag_title = if ft.is_empty() {
        String::new()
    } else {
        clean_title_for_search(ft)
    };
    let gate_broken = gate.get("broken").and_then(Value::as_bool).unwrap_or(false);

    let mut query_pairs: Vec<(String, Vec<String>)> = Vec::new();
    if !gate_broken || clean_tag_title.is_empty() {
        query_pairs.push((clean_db_title.clone(), db_artists.clone()));
        if !clean_tag_title.is_empty()
            && (clean_tag_title.to_lowercase() != clean_db_title.to_lowercase()
                || (!fa.is_empty() && fa != db_artists))
        {
            query_pairs.push((
                clean_tag_title,
                if fa.is_empty() {
                    db_artists.clone()
                } else {
                    fa
                },
            ));
        }
    } else {
        query_pairs.push((
            clean_tag_title,
            if fa.is_empty() {
                db_artists.clone()
            } else {
                fa
            },
        ));
        query_pairs.push((clean_db_title.clone(), db_artists.clone()));
    }

    let mut sources_status = BTreeMap::<String, String>::new();
    let mut sources_error = BTreeMap::<String, Option<String>>::new();
    let mut catalog_items = BTreeMap::<String, Vec<CatalogCard>>::new();
    let mut used_pair = query_pairs[0].clone();

    let limit_pairs = query_pairs.len().min(2);
    for (pair_idx, (qt, qa)) in query_pairs.iter().take(limit_pairs).enumerate() {
        let qs: Vec<String> = if qt.is_empty() {
            Vec::new()
        } else {
            let first = qa
                .first()
                .map(|a| format!("{a} {qt}").trim().to_owned())
                .unwrap_or_else(|| qt.clone());
            vec![first, qt.clone()]
        };
        let (r0, r1, r2) = tokio::join!(
            searcher.search_catalog(CATALOG_SOURCES[0], &qs, 12),
            searcher.search_catalog(CATALOG_SOURCES[1], &qs, 12),
            searcher.search_catalog(CATALOG_SOURCES[2], &qs, 12),
        );
        let mut pair_items = BTreeMap::new();
        for ((st, items, err), &src) in [r0, r1, r2].into_iter().zip(CATALOG_SOURCES.iter()) {
            pair_items.insert(src.to_owned(), items);
            if pair_idx == 0 {
                sources_status.insert(src.to_owned(), st);
                sources_error.insert(src.to_owned(), err);
            }
        }
        let (primary_winner, _) = vote_and_pick_isrc(
            &pair_items,
            qt,
            qa,
            None,
            if pair_idx == 0 { source_meta_rows } else { &[] },
        );
        if pair_idx == 0 {
            catalog_items = pair_items;
            used_pair = (qt.clone(), qa.clone());
        } else if primary_winner.is_some() || pair_idx + 1 == limit_pairs {
            for (src, lst) in pair_items {
                let entry = catalog_items.entry(src).or_default();
                let have: HashSet<String> = entry.iter().map(|c| c.external_id.clone()).collect();
                for card in lst {
                    if !have.contains(&card.external_id) {
                        entry.push(card);
                    }
                }
            }
            used_pair = (qt.clone(), qa.clone());
        }
        if primary_winner.is_some() || !gate_broken {
            break;
        }
    }

    let (qt, qa) = used_pair;
    let mut existing_isrc = track.isrc.as_deref().and_then(normalize_isrc);
    if kind == "quality_scan" && existing_isrc.is_none() {
        existing_isrc = gate
            .pointer("/file/isrc")
            .and_then(Value::as_str)
            .and_then(normalize_isrc);
    }

    let (winner_isrc, mut isrc_vote_detail) = vote_and_pick_isrc(
        &catalog_items,
        &qt,
        &qa,
        existing_isrc.as_deref(),
        source_meta_rows,
    );
    if let Some(ex) = existing_isrc.as_deref()
        && gate
            .pointer("/file/isrc")
            .and_then(Value::as_str)
            .and_then(normalize_isrc)
            .as_deref()
            == Some(ex)
        && let Some(obj) = isrc_vote_detail.as_object_mut()
    {
        obj.insert("file_tag_isrc_confirms_db".to_owned(), json!(true));
    }

    let mut isrcs_to_fetch = Vec::new();
    for cand_i in [winner_isrc.clone(), existing_isrc.clone()]
        .into_iter()
        .flatten()
    {
        if !isrcs_to_fetch.contains(&cand_i) {
            isrcs_to_fetch.push(cand_i);
        }
    }
    let mut isrc_queries = HashMap::<String, Vec<CatalogCard>>::new();
    for isrc in isrcs_to_fetch.into_iter().take(2) {
        let qs = vec![isrc.clone()];
        let (r0, r1, r2) = tokio::join!(
            searcher.search_catalog(CATALOG_SOURCES[0], &qs, 5),
            searcher.search_catalog(CATALOG_SOURCES[1], &qs, 5),
            searcher.search_catalog(CATALOG_SOURCES[2], &qs, 5),
        );
        let mut exact = Vec::new();
        for (_, items, _) in [r0, r1, r2] {
            for it in items {
                if it.isrc.as_deref().and_then(normalize_isrc).as_deref() == Some(&isrc) {
                    exact.push(it);
                }
            }
        }
        isrc_queries.insert(isrc, exact);
    }

    let mut chosen_cards = Vec::new();
    let mut durations_by_source: BTreeMap<String, Vec<f64>> = CATALOG_SOURCES
        .iter()
        .map(|&s| (s.to_owned(), Vec::new()))
        .collect();
    let mut ref_duration_s: Option<f64> = None;
    let mut duration_basis = String::new();
    let mut duration_values_used: Vec<f64> = Vec::new();

    if let Some(target_isrc) = winner_isrc.as_deref() {
        let mut seen_ids = HashSet::<(String, String)>::new();
        let mut pool_lists: Vec<CatalogCard> =
            isrc_queries.get(target_isrc).cloned().unwrap_or_default();
        for lst in catalog_items.values() {
            pool_lists.extend(lst.iter().cloned());
        }
        for m in source_meta_rows {
            if m.isrc.as_deref().and_then(normalize_isrc).as_deref() == Some(target_isrc) {
                pool_lists.push(CatalogCard {
                    source: m.connector.clone(),
                    external_id: format!("meta_{}", m.connector),
                    title: m.title.clone(),
                    artists: m.artists.clone(),
                    album: m.album.clone(),
                    duration_sec: m.duration_sec.unwrap_or(0.0),
                    isrc: Some(target_isrc.to_owned()),
                    quality_tier: 0,
                    year: None,
                    ..CatalogCard::default()
                });
            }
        }
        let mut all_isrc_durs = Vec::new();
        for c in pool_lists {
            if c.isrc.as_deref().and_then(normalize_isrc).as_deref() != Some(target_isrc) {
                continue;
            }
            if !seen_ids.insert((c.source.clone(), c.external_id.clone())) {
                continue;
            }
            if c.duration_sec > 0.0 {
                all_isrc_durs.push(c.duration_sec);
                if let Some(durs) = durations_by_source.get_mut(&c.source) {
                    durs.push((c.duration_sec * 1000.0).round() / 1000.0);
                }
            }
            chosen_cards.push(c);
        }
        if !all_isrc_durs.is_empty() {
            ref_duration_s = Some((median_f64(&all_isrc_durs) * 100.0).round() / 100.0);
            all_isrc_durs.sort_by(|a, b| a.total_cmp(b));
            all_isrc_durs.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
            duration_values_used = all_isrc_durs;
            duration_basis = "isrc_median".to_owned();
        }
    }

    let mut avg_block = Value::Null;
    if ref_duration_s.is_none() {
        let mut per_source = BTreeMap::<String, f64>::new();
        let mut avg_vals = Vec::new();
        for &src in CATALOG_SOURCES {
            let mut matched = Vec::new();
            if let Some(src_items) = catalog_items.get(src) {
                for it in src_items {
                    let sim = title_artist_match_score(&it.title, &it.artists, &qt, &qa);
                    if sim >= 0.65 && !card_is_version_junk(it, &qt) && it.duration_sec > 0.0 {
                        matched.push(it.duration_sec);
                    }
                }
            }
            if !matched.is_empty() {
                let med = (median_f64(&matched) * 1000.0).round() / 1000.0;
                per_source.insert(src.to_owned(), med);
                avg_vals.push(med);
                if let Some(durs) = durations_by_source.get_mut(src) {
                    for d in matched {
                        durs.push((d * 1000.0).round() / 1000.0);
                    }
                    durs.sort_by(|a, b| a.total_cmp(b));
                    durs.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
                }
            }
        }
        let mean = if avg_vals.is_empty() {
            None
        } else {
            Some(((avg_vals.iter().sum::<f64>() / avg_vals.len() as f64) * 100.0).round() / 100.0)
        };
        avg_block = json!({
            "per_source_duration": per_source,
            "values_averaged": avg_vals,
            "mean": mean,
        });
        if let Some(m) = mean {
            ref_duration_s = Some(m);
            duration_values_used = avg_vals;
            duration_basis = "avg_yandex_deezer_icm".to_owned();
        } else {
            let v1d = probe.duration_sec.or(track.duration_sec).unwrap_or(0.0);
            if v1d > 0.0 {
                let r = (v1d * 100.0).round() / 100.0;
                ref_duration_s = Some(r);
                duration_values_used = vec![r];
                duration_basis = "v1_file_fallback".to_owned();
            }
        }
    }

    let mut canon_title = if !qt.is_empty() {
        qt.clone()
    } else {
        clean_db_title.clone()
    };
    let mut canon_artists = if !qa.is_empty() {
        qa.clone()
    } else {
        db_artists.clone()
    };
    let mut canon_album = String::new();
    let mut canon_year: Option<i32> = None;

    if winner_isrc.is_some() && !chosen_cards.is_empty() {
        let mut ordered = chosen_cards.clone();
        ordered.sort_by_key(|c| match c.source.as_str() {
            "deezer" => 0,
            "yandex" => 1,
            "icm" => 2,
            _ => 3,
        });
        let best = ordered
            .iter()
            .find(|c| !c.title.is_empty() && !c.artists.is_empty() && !card_is_version_junk(c, &qt))
            .or_else(|| {
                ordered
                    .iter()
                    .find(|c| !c.title.is_empty() && !c.artists.is_empty())
            });
        if let Some(c) = best {
            canon_title = c.title.clone();
            canon_artists = c.artists.clone();
            canon_album = c.album.clone();
            canon_year = c.year;
        }
    } else {
        let mut best_match: Option<(f64, &CatalogCard)> = None;
        for &src in CATALOG_SOURCES {
            if let Some(items) = catalog_items.get(src) {
                for it in items.iter().take(6) {
                    if card_is_version_junk(it, &qt) {
                        continue;
                    }
                    let sim = title_artist_match_score(&it.title, &it.artists, &qt, &qa);
                    if sim >= 0.65 && best_match.is_none_or(|(bs, _)| sim > bs) {
                        best_match = Some((sim, it));
                    }
                }
            }
        }
        if let Some((_, c)) = best_match {
            if !c.title.is_empty() {
                canon_title = c.title.clone();
            }
            if !c.artists.is_empty() {
                canon_artists = c.artists.clone();
            }
            canon_album = c.album.clone();
        }
    }

    let search_title = clean_title_for_search(&canon_title);
    let search_title_clean = if search_title.is_empty() {
        clean_db_title
    } else {
        search_title
    };
    let search_artist_clean = canon_artists
        .first()
        .or_else(|| db_artists.first())
        .map(|s| s.trim().to_owned())
        .unwrap_or_default();
    let artist_title_q = format!("{search_artist_clean} {search_title_clean}")
        .trim()
        .to_owned();

    json!({
        "isrc": winner_isrc,
        "isrc_in_db": existing_isrc,
        "isrc_votes": isrc_vote_detail,
        "ref_duration_s": ref_duration_s,
        "duration_basis": duration_basis,
        "duration_values_used": duration_values_used,
        "durations_by_source": durations_by_source,
        "avg_yandex_deezer_icm": avg_block,
        "canonical": {
            "title": canon_title,
            "artists": canon_artists,
            "album": canon_album,
            "year": canon_year,
        },
        "clean_query": {
            "title": search_title_clean,
            "artist": search_artist_clean,
            "artist_title_q": artist_title_q,
            "title_only_q": search_title_clean,
        },
        "sources_status": sources_status,
        "sources_error": sources_error,
        "isrc_exact_card_count": chosen_cards.len(),
        "elapsed_s": (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockCatalog(HashMap<String, Vec<CatalogCard>>);

    #[async_trait]
    impl CatalogSearcher for MockCatalog {
        async fn search_catalog(
            &self,
            source_name: &str,
            _queries: &[String],
            _limit: usize,
        ) -> (String, Vec<CatalogCard>, Option<String>) {
            (
                "ok".to_owned(),
                self.0.get(source_name).cloned().unwrap_or_default(),
                None,
            )
        }
    }

    #[test]
    fn clean_title_and_metadata_gate() {
        assert_eq!(clean_title_for_search("Ту лу ла (speed up)"), "Ту лу ла");
        assert_eq!(clean_title_for_search("Song (Explicit)"), "Song");

        let track = TrackInput {
            title: "Ту лу ла (speed up)".to_owned(),
            artists: vec!["Artist".to_owned()],
            duration_sec: Some(149.0),
            isrc: None,
            file_path: None,
        };
        let mut tags = BTreeMap::new();
        tags.insert("title".to_owned(), "Ту лу ла".to_owned());
        tags.insert("artist".to_owned(), "Artist".to_owned());
        let probe = ProbeInfo {
            ok: true,
            duration_sec: Some(167.4),
            codec: Some("mp3".to_owned()),
            bitrate_kbps: Some(192),
            tags,
            ..ProbeInfo::default()
        };
        let gate = evaluate_metadata_gate(&track, &probe, &[]);
        assert_eq!(gate.get("broken").and_then(Value::as_bool), Some(true));
        assert!(
            gate.get("duration_diff_sec")
                .and_then(Value::as_f64)
                .unwrap_or(0.0)
                > 18.0
        );

        let clean_track = TrackInput {
            title: "Song".to_owned(),
            artists: vec!["Artist".to_owned()],
            duration_sec: Some(180.0),
            ..TrackInput::default()
        };
        let mut ctags = BTreeMap::new();
        ctags.insert("title".to_owned(), "Song".to_owned());
        ctags.insert("artist".to_owned(), "Artist".to_owned());
        let clean_probe = ProbeInfo {
            ok: true,
            duration_sec: Some(180.2),
            tags: ctags,
            ..ProbeInfo::default()
        };
        let cgate = evaluate_metadata_gate(&clean_track, &clean_probe, &[]);
        assert_eq!(cgate.get("broken").and_then(Value::as_bool), Some(false));
    }

    #[test]
    fn isrc_vote_not_dominated_by_duplicate_links_and_skips_remix() {
        let mut items = BTreeMap::new();
        items.insert(
            "deezer".to_owned(),
            vec![CatalogCard {
                source: "deezer".to_owned(),
                external_id: "d1".to_owned(),
                title: "Song".to_owned(),
                artists: vec!["A".to_owned()],
                duration_sec: 200.0,
                isrc: Some("ORIG00000001".to_owned()),
                ..CatalogCard::default()
            }],
        );
        items.insert(
            "yandex".to_owned(),
            vec![CatalogCard {
                source: "yandex".to_owned(),
                external_id: "y1".to_owned(),
                title: "Song".to_owned(),
                artists: vec!["A".to_owned()],
                duration_sec: 200.0,
                isrc: Some("ORIG00000001".to_owned()),
                ..CatalogCard::default()
            }],
        );
        items.insert(
            "icm".to_owned(),
            (0..15)
                .map(|i| CatalogCard {
                    source: "icm".to_owned(),
                    external_id: format!("rem{i}"),
                    title: "Song (Speed Up)".to_owned(),
                    artists: vec!["A".to_owned()],
                    duration_sec: 140.0,
                    isrc: Some("REMIX0000001".to_owned()),
                    ..CatalogCard::default()
                })
                .collect(),
        );
        let (winner, detail) = vote_and_pick_isrc(&items, "Song", &["A".to_owned()], None, &[]);
        assert_eq!(winner.as_deref(), Some("ORIG00000001"), "{detail}");
    }

    #[tokio::test]
    async fn resolve_reference_isrc_duration_priority_and_avg_fallback() {
        let mut cat1 = HashMap::new();
        cat1.insert(
            "yandex".to_owned(),
            vec![CatalogCard {
                source: "yandex".to_owned(),
                external_id: "y1".to_owned(),
                title: "Song".to_owned(),
                artists: vec!["A".to_owned()],
                album: "Alb".to_owned(),
                duration_sec: 201.0,
                isrc: Some("USABC1234567".to_owned()),
                ..CatalogCard::default()
            }],
        );
        cat1.insert(
            "deezer".to_owned(),
            vec![CatalogCard {
                source: "deezer".to_owned(),
                external_id: "d1".to_owned(),
                title: "Song".to_owned(),
                artists: vec!["A".to_owned()],
                album: "Alb".to_owned(),
                duration_sec: 199.0,
                isrc: Some("USABC1234567".to_owned()),
                ..CatalogCard::default()
            }],
        );
        let track1 = TrackInput {
            title: "Song".to_owned(),
            artists: vec!["A".to_owned()],
            isrc: Some("USABC1234567".to_owned()),
            duration_sec: Some(170.0),
            file_path: None,
        };
        let p1 = ProbeInfo {
            duration_sec: Some(170.0),
            ..ProbeInfo::default()
        };
        let ref1 = resolve_reference(&MockCatalog(cat1), &track1, "censored", &p1, None, &[]).await;
        assert_eq!(
            ref1.get("isrc").and_then(Value::as_str),
            Some("USABC1234567")
        );
        assert_eq!(
            ref1.get("duration_basis").and_then(Value::as_str),
            Some("isrc_median")
        );
        assert_eq!(
            ref1.get("ref_duration_s").and_then(Value::as_f64),
            Some(200.0)
        );

        let mut cat2 = HashMap::new();
        for (src, dur) in [("yandex", 180.0), ("deezer", 200.0), ("icm", 190.0)] {
            cat2.insert(
                src.to_owned(),
                vec![CatalogCard {
                    source: src.to_owned(),
                    external_id: format!("{src}1"),
                    title: "Song".to_owned(),
                    artists: vec!["A".to_owned()],
                    album: "Alb".to_owned(),
                    duration_sec: dur,
                    isrc: None,
                    ..CatalogCard::default()
                }],
            );
        }
        let track2 = TrackInput {
            title: "Song".to_owned(),
            artists: vec!["A".to_owned()],
            isrc: None,
            duration_sec: Some(175.0),
            file_path: None,
        };
        let p2 = ProbeInfo {
            duration_sec: Some(175.0),
            ..ProbeInfo::default()
        };
        let ref2 =
            resolve_reference(&MockCatalog(cat2), &track2, "wrong_version", &p2, None, &[]).await;
        assert!(ref2.get("isrc").is_none_or(Value::is_null));
        assert_eq!(
            ref2.get("duration_basis").and_then(Value::as_str),
            Some("avg_yandex_deezer_icm")
        );
        assert_eq!(
            ref2.get("ref_duration_s").and_then(Value::as_f64),
            Some(190.0)
        );
    }
}
