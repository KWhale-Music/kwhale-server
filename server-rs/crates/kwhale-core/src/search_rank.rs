//! Search relevance ranking and response-level deduplication matching `server/app/services/search_rank.py`.

use std::collections::{HashMap, HashSet};

use crate::dedup::{duration_close, track_identity_key};
use crate::normalize::{
    album_title_key, artists_compatible, compact_artist_key, dedup_artist_key, dedup_title_key,
    split_uploader_title,
};

/// Exact Ratcliff/Obershelp similarity ratio matching Python `difflib.SequenceMatcher(None, a, b).ratio()`.
pub fn sequence_matcher_ratio(a: &str, b: &str) -> f64 {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let total = ac.len() + bc.len();
    if total == 0 {
        return 1.0;
    }
    if ac.is_empty() || bc.is_empty() {
        return 0.0;
    }

    let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
    for (j, &ch) in bc.iter().enumerate() {
        b2j.entry(ch).or_default().push(j);
    }

    let mut queue: Vec<(usize, usize, usize, usize)> = vec![(0, ac.len(), 0, bc.len())];
    let mut matches = 0usize;

    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = find_longest_match(&ac, &bc, &b2j, alo, ahi, blo, bhi);
        if k > 0 {
            matches += k;
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    (2.0 * matches as f64) / total as f64
}

fn find_longest_match(
    a: &[char],
    _b: &[char],
    b2j: &HashMap<char, Vec<usize>>,
    alo: usize,
    ahi: usize,
    blo: usize,
    bhi: usize,
) -> (usize, usize, usize) {
    let mut besti = alo;
    let mut bestj = blo;
    let mut bestsize = 0usize;
    let mut j2len: HashMap<usize, usize> = HashMap::new();

    for (i, &ch) in a.iter().enumerate().take(ahi).skip(alo) {
        let mut newj2len: HashMap<usize, usize> = HashMap::new();
        if let Some(positions) = b2j.get(&ch) {
            for &j in positions {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let k = j2len.get(&j.wrapping_sub(1)).copied().unwrap_or(0) + 1;
                newj2len.insert(j, k);
                if k > bestsize {
                    besti = i + 1 - k;
                    bestj = j + 1 - k;
                    bestsize = k;
                }
            }
        }
        j2len = newj2len;
    }
    (besti, bestj, bestsize)
}

fn field_key(text: &str) -> String {
    dedup_title_key(text)
}

fn artist_key(text: &str) -> String {
    dedup_artist_key(text)
}

fn log_norm(value: f64, maximum: f64) -> f64 {
    if maximum <= 0.0 {
        0.0
    } else {
        (value.max(0.0)).ln_1p() / maximum.ln_1p()
    }
}

/// 0..1 relevance of a query against one or more entity fields.
pub fn match_score(query: &str, fields: &[&str]) -> f64 {
    let q = field_key(query);
    if q.is_empty() {
        return 0.0;
    }
    let q_tokens: Vec<&str> = q.split_whitespace().collect();
    let mut best = 0.0_f64;
    let mut matched_fields = 0usize;

    for &field in fields {
        let f = field_key(field);
        if f.is_empty() {
            continue;
        }
        let score = if f == q {
            1.0
        } else if f.starts_with(&q) || q.starts_with(&f) {
            0.88
        } else {
            let f_tokens: HashSet<&str> = f.split_whitespace().collect();
            if !q_tokens.is_empty() && q_tokens.iter().all(|t| f_tokens.contains(t)) {
                0.78
            } else if q_tokens.iter().any(|t| f_tokens.contains(t)) {
                0.62
            } else if f.contains(&q) {
                0.55
            } else {
                0.5 * sequence_matcher_ratio(&q, &f)
            }
        };
        if score >= 0.78 {
            matched_fields += 1;
        }
        best = best.max(score);
    }

    if matched_fields >= 2 {
        best = (best + 0.05).min(1.0);
    }
    best
}

fn artist_exact(query: &str, artists: &[String]) -> bool {
    let q = artist_key(query);
    !q.is_empty() && artists.iter().any(|a| artist_key(a) == q)
}

/// Minimal entity view for scoring & `pick_top`.
#[derive(Debug, Clone, Default)]
pub struct RankTrack {
    pub id: String,
    pub title: String,
    pub artists: Vec<String>,
    pub duration_sec: i32,
    pub year: i32,
    pub is_favorite: bool,
    pub is_downloaded: bool,
    pub source_count: usize,
    pub has_cover: bool,
}

#[derive(Debug, Clone, Default)]
pub struct RankAlbum {
    pub id: String,
    pub title: String,
    pub artists: Vec<String>,
    pub year: i32,
    pub track_count: i32,
    pub is_favorite: bool,
    pub has_cover: bool,
}

#[derive(Debug, Clone, Default)]
pub struct RankArtist {
    pub id: String,
    pub name: String,
    pub album_count: i32,
    pub is_favorite: bool,
    pub has_cover: bool,
}

#[derive(Debug, Clone, Default)]
pub struct RankPlaylist {
    pub id: String,
    pub title: String,
    pub track_count: i32,
}

pub fn track_score(query: &str, item: &RankTrack) -> f64 {
    let mut fields: Vec<&str> = Vec::with_capacity(1 + item.artists.len());
    fields.push(&item.title);
    for a in &item.artists {
        fields.push(a);
    }
    let mut score = match_score(query, &fields);
    if artist_exact(query, &item.artists) {
        score += 0.15;
    }
    if item.is_favorite {
        score += 0.03;
    }
    if item.is_downloaded {
        score += 0.02;
    }
    score
}

pub fn album_score(query: &str, item: &RankAlbum) -> f64 {
    let mut fields: Vec<&str> = Vec::with_capacity(1 + item.artists.len());
    fields.push(&item.title);
    for a in &item.artists {
        fields.push(a);
    }
    let mut score = match_score(query, &fields);
    let qk = field_key(query);
    if !qk.is_empty() && qk == field_key(&item.title) {
        score += 0.1;
    }
    if artist_exact(query, &item.artists) {
        score += 0.12;
    }
    if item.is_favorite {
        score += 0.03;
    }
    score + 0.03 * log_norm(item.track_count as f64, 50.0)
}

pub fn artist_score(query: &str, item: &RankArtist) -> f64 {
    let mut score = match_score(query, &[&item.name]);
    if artist_key(query) == artist_key(&item.name) {
        score += 0.2;
    }
    if item.is_favorite {
        score += 0.03;
    }
    score + 0.05 * log_norm(item.album_count as f64, 30.0)
}

pub fn playlist_score(query: &str, item: &RankPlaylist) -> f64 {
    match_score(query, &[&item.title]) + 0.02 * log_norm(item.track_count as f64, 200.0)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TopResult {
    Artist(String),
    Album(String),
    Track(String),
    Playlist(String),
}

pub fn pick_top(
    query: &str,
    tracks: &[RankTrack],
    albums: &[RankAlbum],
    artists: &[RankArtist],
    playlists: &[RankPlaylist],
    popularity: &HashMap<String, f64>,
) -> Option<TopResult> {
    let pop = |kind: &str, id: &str| -> f64 {
        popularity
            .get(&format!("{kind}:{id}"))
            .copied()
            .unwrap_or(0.0)
    };

    let mut best: Option<(f64, u8, i32, i64, TopResult)> = None;
    let mut consider = |score: f64, prio: u8, year: i32, id: &str, res: TopResult| {
        let id_num = id.parse::<i64>().unwrap_or(0);
        let replace = match &best {
            None => true,
            Some((bs, bp, by, bid, _)) => {
                (
                    score.partial_cmp(bs).unwrap_or(std::cmp::Ordering::Equal),
                    prio,
                    year,
                    id_num,
                ) > (std::cmp::Ordering::Equal, *bp, *by, *bid)
            }
        };
        if replace {
            best = Some((score, prio, year, id_num, res));
        }
    };

    for item in artists.iter().take(5) {
        consider(
            artist_score(query, item) + 0.15 * pop("artist", &item.id),
            4,
            0,
            &item.id,
            TopResult::Artist(item.id.clone()),
        );
    }
    for item in albums.iter().take(5) {
        consider(
            album_score(query, item) + 0.15 * pop("album", &item.id),
            3,
            item.year,
            &item.id,
            TopResult::Album(item.id.clone()),
        );
    }
    for item in tracks.iter().take(8) {
        consider(
            track_score(query, item) + 0.1 * pop("track", &item.id),
            2,
            item.year,
            &item.id,
            TopResult::Track(item.id.clone()),
        );
    }
    for item in playlists.iter().take(5) {
        consider(
            playlist_score(query, item),
            1,
            0,
            &item.id,
            TopResult::Playlist(item.id.clone()),
        );
    }

    match best {
        Some((score, _, _, _, res)) if score >= 0.55 => Some(res),
        _ => None,
    }
}

fn track_richness(item: &RankTrack) -> (u8, u8, usize, u8, u8) {
    (
        u8::from(item.is_downloaded),
        u8::from(item.is_favorite),
        item.source_count,
        u8::from(item.has_cover),
        u8::from(item.duration_sec > 0),
    )
}

pub fn dedupe_tracks(items: Vec<RankTrack>) -> Vec<RankTrack> {
    let mut out: Vec<RankTrack> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut by_title: HashMap<String, Vec<usize>> = HashMap::new();
    let mut by_split_right: HashMap<String, Vec<(usize, String)>> = HashMap::new();

    for item in items {
        if !item.id.is_empty() && !seen_ids.insert(item.id.clone()) {
            continue;
        }
        let dur = item.duration_sec;
        let (tkey, t_parts, _) = track_identity_key(Some(&item.title), &item.artists, Some(dur));
        let mut alt_pairs: Vec<(String, Vec<String>)> = Vec::new();
        if let Some((left, right)) = split_uploader_title(&item.title) {
            let (rtkey, rparts, _) =
                track_identity_key(Some(&right), std::slice::from_ref(&left), Some(dur));
            if !rtkey.is_empty() {
                let parts = if rparts.is_empty() {
                    vec![left]
                } else {
                    rparts
                };
                alt_pairs.push((rtkey, parts));
            }
        }
        if item.artists.len() == 1 && (item.title.contains(',') || item.title.contains('&')) {
            let (stkey, sparts, _) = track_identity_key(
                Some(&item.artists[0]),
                std::slice::from_ref(&item.title),
                Some(dur),
            );
            if !stkey.is_empty() {
                let parts = if sparts.is_empty() {
                    vec![item.title.clone()]
                } else {
                    sparts
                };
                alt_pairs.push((stkey, parts));
            }
        }

        let probe_artists = if item.artists.is_empty() {
            &t_parts
        } else {
            &item.artists
        };

        let mut matched_pos: Option<usize> = None;
        if let Some(idxs) = by_title.get(&tkey) {
            for &idx in idxs {
                let prev = &out[idx];
                if duration_close(dur, prev.duration_sec, None)
                    && artists_compatible(probe_artists, &prev.artists, true)
                {
                    matched_pos = Some(idx);
                    break;
                }
            }
        }
        if matched_pos.is_none() {
            'outer: for (alt_tkey, alt_artists) in &alt_pairs {
                if let Some(idxs) = by_title.get(alt_tkey) {
                    for &idx in idxs {
                        let prev = &out[idx];
                        if duration_close(dur, prev.duration_sec, None)
                            && artists_compatible(alt_artists, &prev.artists, true)
                        {
                            matched_pos = Some(idx);
                            break 'outer;
                        }
                    }
                }
            }
        }
        if matched_pos.is_none()
            && let Some(entries) = by_split_right.get(&tkey)
        {
            for (idx, prev_left) in entries {
                let prev = &out[*idx];
                if duration_close(dur, prev.duration_sec, None)
                    && artists_compatible(probe_artists, std::slice::from_ref(prev_left), true)
                {
                    matched_pos = Some(*idx);
                    break;
                }
            }
        }

        if let Some(idx) = matched_pos {
            if track_richness(&item) > track_richness(&out[idx]) {
                let (pos_key, _, _) =
                    track_identity_key(Some(&item.title), &item.artists, Some(dur));
                out[idx] = item;
                if !pos_key.is_empty() {
                    let list = by_title.entry(pos_key).or_default();
                    if !list.contains(&idx) {
                        list.push(idx);
                    }
                }
            }
            continue;
        }

        let pos = out.len();
        out.push(item);
        if !tkey.is_empty() {
            by_title.entry(tkey).or_default().push(pos);
        }
        for (alt_tkey, alt_artists) in alt_pairs {
            if !alt_tkey.is_empty() && !alt_artists.is_empty() {
                by_split_right
                    .entry(alt_tkey)
                    .or_default()
                    .push((pos, alt_artists.join(", ")));
            }
        }
    }
    out
}

pub fn dedupe_artists(items: Vec<RankArtist>) -> Vec<RankArtist> {
    dedupe_by_key(
        items,
        |a| a.id.clone(),
        |a| {
            let c = compact_artist_key(&a.name);
            if c.is_empty() { artist_key(&a.name) } else { c }
        },
        |a| {
            (
                u8::from(a.has_cover),
                a.album_count,
                u8::from(a.is_favorite),
            )
        },
    )
}

pub fn dedupe_albums(items: Vec<RankAlbum>) -> Vec<RankAlbum> {
    dedupe_by_key(
        items,
        |a| a.id.clone(),
        |a| {
            let mut raw_title = a.title.clone();
            if let Some((left, right)) = split_uploader_title(&raw_title)
                && !a.artists.is_empty()
                && artists_compatible(&[left], &a.artists, true)
            {
                raw_title = right;
            }
            let tkey = album_title_key(Some(&raw_title));
            let mut akeys: Vec<String> = a
                .artists
                .iter()
                .map(|x| {
                    let c = compact_artist_key(x);
                    if c.is_empty() { artist_key(x) } else { c }
                })
                .filter(|k| !k.is_empty())
                .collect();
            akeys.sort();
            akeys.dedup();
            format!("{}|{tkey}", akeys.join(","))
        },
        |a| {
            (
                u8::from(a.has_cover),
                a.track_count,
                u8::from(a.is_favorite),
            )
        },
    )
}

fn dedupe_by_key<T, R: Ord>(
    items: Vec<T>,
    id_key: impl Fn(&T) -> String,
    name_key: impl Fn(&T) -> String,
    richness: impl Fn(&T) -> R,
) -> Vec<T> {
    let mut out: Vec<T> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut seen_ids: HashSet<String> = HashSet::new();

    for item in items {
        let id = id_key(&item);
        if !id.is_empty() && !seen_ids.insert(id) {
            continue;
        }
        let key = name_key(&item);
        if key.is_empty() {
            out.push(item);
            continue;
        }
        if let Some(&pos) = index.get(&key) {
            if richness(&item) > richness(&out[pos]) {
                out[pos] = item;
            }
        } else {
            index.insert(key, out.len());
            out.push(item);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_all_python_golden_sequence_matcher_ratios() {
        let cases: &[(&str, &str, f64)] = &[
            ("hello world", "hello world", 1.0),
            ("nirvana", "nirvana smells like teen spirit", 0.3684210526),
            ("абвгд", "абгед", 0.8),
            (
                "серотонин в трехлитровых банках",
                "серотонин в трёхлитровых банках",
                0.9677419355,
            ),
            ("abc", "xyz", 0.0),
            ("abxcd", "abycd", 0.8),
        ];
        for &(a, b, expected) in cases {
            let got = sequence_matcher_ratio(a, b);
            assert!(
                (got - expected).abs() < 1e-9,
                "ratio({a:?}, {b:?}): got {got:.10}, expected {expected:.10}"
            );
        }
    }

    #[test]
    fn pick_top_prefers_exact_artist_over_track() {
        let artists = vec![RankArtist {
            id: "1".into(),
            name: "Nirvana".into(),
            album_count: 5,
            ..Default::default()
        }];
        let tracks = vec![RankTrack {
            id: "2".into(),
            title: "Nirvana".into(),
            artists: vec!["Other".into()],
            ..Default::default()
        }];
        assert_eq!(
            pick_top("Nirvana", &tracks, &[], &artists, &[], &HashMap::new()),
            Some(TopResult::Artist("1".into()))
        );
    }
}
