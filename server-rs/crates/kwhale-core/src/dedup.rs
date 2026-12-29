//! Two-pass track, album, and artist deduplication matching `server/app/services/dedup.py`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::normalize::{
    album_title_key, artist_identity_keys, artists_compatible, compact_artist_key,
    dedup_artist_key, dedup_title_key, extract_featured_artists, flatten_artist_names,
    split_artists, split_uploader_title, translit_ru_to_lat,
};

const PREVIEW_MAX_SEC: i32 = 35;
const FULL_TRACK_MIN_SEC: i32 = 65;

/// Minimal track metadata needed for core deduplication (decoupled from connectors).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrackCandidate {
    pub connector: String,
    pub external_id: String,
    pub title: String,
    pub artists: Vec<String>,
    pub duration_sec: i32,
    pub isrc: Option<String>,
    pub quality_tier: i32,
    pub explicit: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AlbumCandidate {
    pub connector: String,
    pub external_id: String,
    pub title: String,
    pub artist_name: String,
    pub year: Option<i32>,
    pub track_count: Option<i32>,
    pub cover_url: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArtistCandidate {
    pub connector: String,
    pub external_id: String,
    pub name: String,
    pub cover_url: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DedupGroup<T> {
    pub winner: T,
    pub sources: Vec<T>,
}

pub fn normalize_title(text: &str) -> String {
    dedup_title_key(text)
}

pub fn normalize_artist(text: &str) -> String {
    dedup_artist_key(text)
}

pub fn normalize_title_or_raw(text: &str) -> String {
    let t = normalize_title(text);
    if t.is_empty() {
        text.trim().to_lowercase()
    } else {
        t
    }
}

pub fn track_identity_key(
    title: Option<&str>,
    artists: &[String],
    duration_sec: Option<i32>,
) -> (String, Vec<String>, i32) {
    let (clean_title, featured) = extract_featured_artists(title.unwrap_or(""));
    let mut norm_set = BTreeSet::new();
    for a in artists.iter().chain(featured.iter()) {
        let parts = split_artists(a);
        if parts.is_empty() {
            let n = normalize_artist(a);
            if !n.is_empty() {
                norm_set.insert(n);
            }
        } else {
            for p in parts {
                let n = normalize_artist(&p);
                if !n.is_empty() {
                    norm_set.insert(n);
                }
            }
        }
    }
    (
        normalize_title_or_raw(&clean_title),
        norm_set.into_iter().collect(),
        duration_sec.unwrap_or(0),
    )
}

pub fn duration_close(a: i32, b: i32, tolerance: Option<i32>) -> bool {
    if a == 0 || b == 0 {
        return true;
    }
    if (a <= PREVIEW_MAX_SEC && b >= FULL_TRACK_MIN_SEC)
        || (b <= PREVIEW_MAX_SEC && a >= FULL_TRACK_MIN_SEC)
    {
        return false;
    }
    match tolerance {
        Some(tol) => (a - b).abs() <= tol,
        None => {
            let tol = ((a.min(b) as f64) * 0.12).round() as i32;
            let clamped = tol.clamp(4, 15);
            (a - b).abs() <= clamped
        }
    }
}

fn track_participants(title: &str, artists: &[String]) -> (String, Vec<String>) {
    let mut raw_title = title.to_owned();
    let raw_artists: Vec<String> = artists
        .iter()
        .filter(|a| !a.trim().is_empty())
        .cloned()
        .collect();
    if let Some((left, right)) = split_uploader_title(&raw_title)
        && !raw_artists.is_empty()
        && artists_compatible(&flatten_artist_names(&[left], false), &raw_artists, true)
    {
        raw_title = right;
    }
    let (stripped_title, featured) = extract_featured_artists(&raw_title);
    let mut participants = flatten_artist_names(&raw_artists, false);
    let mut existing_keys: Vec<BTreeSet<String>> = participants
        .iter()
        .map(|p| artist_identity_keys(p, true))
        .collect();
    for f in featured {
        let fkeys = artist_identity_keys(&f, true);
        if !existing_keys.iter().any(|ek| !ek.is_disjoint(&fkeys)) {
            participants.push(f);
            existing_keys.push(fkeys);
        }
    }
    (normalize_title_or_raw(&stripped_title), participants)
}

fn title_lookup_keys(norm_title: &str) -> Vec<String> {
    if norm_title.is_empty() {
        return Vec::new();
    }
    let mut keys = vec![norm_title.to_owned()];
    let tr = translit_ru_to_lat(norm_title);
    if !tr.is_empty() && tr != norm_title && tr.replace(' ', "").chars().count() >= 4 {
        keys.push(format!("tr:{tr}"));
    }
    keys
}

/// Interleave dedup groups across winner connectors before truncation.
pub fn round_robin<T>(
    groups: Vec<DedupGroup<T>>,
    limit: usize,
    connector_of: impl Fn(&T) -> &str,
) -> Vec<DedupGroup<T>> {
    let mut order = Vec::new();
    let mut buckets: HashMap<String, Vec<DedupGroup<T>>> = HashMap::new();
    for g in groups {
        let name = connector_of(&g.winner).to_owned();
        if !buckets.contains_key(&name) {
            order.push(name.clone());
        }
        buckets.entry(name).or_default().push(g);
    }
    let mut out = Vec::new();
    let mut cursors: BTreeMap<String, usize> = BTreeMap::new();
    while out.len() < limit {
        let mut progressed = false;
        for name in &order {
            if let Some(bucket) = buckets.get_mut(name) {
                let idx = *cursors.get(name).unwrap_or(&0);
                if idx < bucket.len() {
                    // Swap-safe placeholder not needed when draining via drain/remove(0) or reversing.
                    let _ = idx;
                }
            }
        }
        // Drain one item from the front of each non-empty bucket in insertion order.
        for name in &order {
            if let Some(bucket) = buckets.get_mut(name)
                && !bucket.is_empty()
            {
                out.push(bucket.remove(0));
                progressed = true;
                if out.len() >= limit {
                    break;
                }
            }
        }
        if !progressed {
            break;
        }
        let _ = &mut cursors;
    }
    out
}

type TitleClusterMap = HashMap<String, Vec<(Vec<String>, Vec<i32>)>>;

/// Collapse pre-sorted track rows into unique recording clusters (`tolerance` sec).
pub fn collapse_track_rows<T>(
    rows: Vec<T>,
    tolerance: i32,
    extract: impl Fn(&T) -> (&str, &[String], i32),
) -> Vec<T> {
    let mut by_title: TitleClusterMap = HashMap::new();
    let mut out = Vec::new();
    let mut deferred = Vec::new();

    let try_place = |by_title: &mut TitleClusterMap,
                     t_key: &str,
                     participants: &[String],
                     dur: i32,
                     register: bool|
     -> bool {
        for bkey in title_lookup_keys(t_key) {
            if let Some(entries) = by_title.get_mut(&bkey) {
                for (known_parts, known_durs) in entries.iter_mut() {
                    if !artists_compatible(known_parts, participants, true) {
                        continue;
                    }
                    if dur != 0
                        && !known_durs.is_empty()
                        && !known_durs
                            .iter()
                            .all(|&d| duration_close(d, dur, Some(tolerance)))
                    {
                        continue;
                    }
                    if dur != 0 && !known_durs.contains(&dur) {
                        known_durs.push(dur);
                    }
                    return true;
                }
            }
        }
        if register {
            let durs = if dur != 0 { vec![dur] } else { Vec::new() };
            for bkey in title_lookup_keys(t_key) {
                by_title
                    .entry(bkey)
                    .or_default()
                    .push((participants.to_vec(), durs.clone()));
            }
        }
        false
    };

    for row in rows {
        let (title, artists, dur) = extract(&row);
        let (t_key, participants) = track_participants(title, artists);
        if t_key.is_empty() {
            out.push(row);
            continue;
        }
        if try_place(&mut by_title, &t_key, &participants, dur, false) {
            continue;
        }
        if let Some((left, _)) = split_uploader_title(title)
            && !artists_compatible(&flatten_artist_names(&[left], false), artists, true)
        {
            deferred.push(row);
            continue;
        }
        try_place(&mut by_title, &t_key, &participants, dur, true);
        out.push(row);
    }

    for row in deferred {
        let (title, artists, dur) = extract(&row);
        let mut matched = false;
        if let Some((left, right)) = split_uploader_title(title) {
            let (inf_title, inf_parts) = track_participants(&right, &[left]);
            if !inf_title.is_empty() && !inf_parts.is_empty() {
                matched = try_place(&mut by_title, &inf_title, &inf_parts, dur, false);
            }
        }
        if !matched {
            let (t_key, participants) = track_participants(title, artists);
            if !try_place(&mut by_title, &t_key, &participants, dur, true) {
                out.push(row);
            }
        }
    }
    out
}

struct TrackGroupState {
    winner: TrackCandidate,
    members: Vec<TrackCandidate>,
    title_key: String,
    participants: Vec<String>,
    durations: Vec<i32>,
    isrcs: BTreeSet<String>,
}

impl TrackGroupState {
    fn new(primary: TrackCandidate, title_key: String, participants: Vec<String>) -> Self {
        let durations = if primary.duration_sec > 0 {
            vec![primary.duration_sec]
        } else {
            Vec::new()
        };
        let mut isrcs = BTreeSet::new();
        if let Some(ref isrc) = primary.isrc
            && !isrc.is_empty()
        {
            isrcs.insert(isrc.clone());
        }
        Self {
            members: vec![primary.clone()],
            winner: primary,
            title_key,
            participants,
            durations,
            isrcs,
        }
    }

    fn duration_compatible(&self, dur: i32) -> bool {
        if dur <= 0 || self.durations.is_empty() {
            return true;
        }
        self.durations.iter().all(|&d| duration_close(d, dur, None))
    }

    fn add(&mut self, meta: TrackCandidate, participants: &[String]) {
        if meta.duration_sec > 0 && !self.durations.contains(&meta.duration_sec) {
            self.durations.push(meta.duration_sec);
        }
        if let Some(ref isrc) = meta.isrc
            && !isrc.is_empty()
        {
            self.isrcs.insert(isrc.clone());
        }
        for p in participants {
            if !self.participants.contains(p) {
                self.participants.push(p.clone());
            }
        }
        let any_exp = meta.explicit || self.winner.explicit;
        let promote = (meta.connector == "icm" && self.winner.connector != "icm")
            || (self.winner.connector != "icm"
                && (meta.quality_tier, meta.explicit)
                    > (self.winner.quality_tier, self.winner.explicit));
        if promote {
            self.winner = meta.clone();
        }
        self.winner.explicit = any_exp;
        self.members.push(meta);
    }
}

/// Two-pass track deduplication matching Python `dedup.dedup_tracks`.
pub fn dedup_tracks(metas: Vec<TrackCandidate>) -> Vec<DedupGroup<TrackCandidate>> {
    let mut groups: Vec<TrackGroupState> = Vec::new();
    let mut by_isrc: HashMap<String, usize> = HashMap::new();
    let mut by_title: HashMap<String, Vec<usize>> = HashMap::new();
    let mut deferred: Vec<TrackCandidate> = Vec::new();

    let find_match = |groups: &[TrackGroupState],
                      by_title: &HashMap<String, Vec<usize>>,
                      t_key: &str,
                      participants: &[String],
                      dur: i32,
                      isrc: Option<&str>,
                      is_reupload: bool|
     -> Option<usize> {
        for bkey in title_lookup_keys(t_key) {
            if let Some(idxs) = by_title.get(&bkey) {
                for &idx in idxs {
                    let g = &groups[idx];
                    if let Some(code) = isrc
                        && !g.isrcs.is_empty()
                        && !g.isrcs.contains(code)
                    {
                        continue;
                    }
                    if !artists_compatible(&g.participants, participants, true) {
                        continue;
                    }
                    if !g.duration_compatible(dur) {
                        continue;
                    }
                    if is_reupload
                        && bkey != g.title_key
                        && translit_ru_to_lat(t_key) != translit_ru_to_lat(&g.title_key)
                    {
                        continue;
                    }
                    return Some(idx);
                }
            }
        }
        None
    };

    for m in metas {
        let (t_key, participants) = track_participants(&m.title, &m.artists);
        let has_isrc = m.isrc.as_deref().is_some_and(|s| !s.is_empty());
        if t_key.is_empty() && !has_isrc {
            continue;
        }
        let dur = m.duration_sec;

        if let Some(ref isrc) = m.isrc
            && let Some(&gidx) = by_isrc.get(isrc)
            && groups[gidx].duration_compatible(dur)
        {
            groups[gidx].add(m, &participants);
            continue;
        }

        if !has_isrc
            && let Some((left, _)) = split_uploader_title(&m.title)
            && !m.artists.is_empty()
            && !artists_compatible(&flatten_artist_names(&[left], false), &m.artists, true)
        {
            deferred.push(m);
            continue;
        }
        if !has_isrc
            && m.artists.len() == 1
            && (m.title.contains(',') || m.title.contains('&'))
            && !m.artists[0].contains(',')
            && !m.artists[0].contains('&')
        {
            deferred.push(m);
            continue;
        }

        let matched = if !t_key.is_empty() {
            find_match(
                &groups,
                &by_title,
                &t_key,
                &participants,
                dur,
                m.isrc.as_deref(),
                false,
            )
        } else {
            None
        };
        if let Some(idx) = matched {
            let isrc_opt = m.isrc.clone();
            groups[idx].add(m, &participants);
            if let Some(code) = isrc_opt
                && !code.is_empty()
            {
                by_isrc.entry(code).or_insert(idx);
            }
        } else {
            let idx = groups.len();
            let g = TrackGroupState::new(m, t_key.clone(), participants);
            for code in &g.isrcs {
                by_isrc.entry(code.clone()).or_insert(idx);
            }
            for bkey in title_lookup_keys(&g.title_key) {
                by_title.entry(bkey).or_default().push(idx);
            }
            groups.push(g);
        }
    }

    for m in deferred {
        let dur = m.duration_sec;
        let mut matched = None;
        if let Some((left, right)) = split_uploader_title(&m.title) {
            let (inf_title, inf_parts) = track_participants(&right, &[left]);
            if !inf_title.is_empty() && !inf_parts.is_empty() {
                matched = find_match(
                    &groups,
                    &by_title,
                    &inf_title,
                    &inf_parts,
                    dur,
                    m.isrc.as_deref(),
                    true,
                );
            }
        }
        if matched.is_none()
            && m.artists.len() == 1
            && (m.title.contains(',') || m.title.contains('&'))
        {
            let (swap_title, swap_parts) =
                track_participants(&m.artists[0], std::slice::from_ref(&m.title));
            if !swap_title.is_empty() && !swap_parts.is_empty() {
                matched = find_match(
                    &groups,
                    &by_title,
                    &swap_title,
                    &swap_parts,
                    dur,
                    m.isrc.as_deref(),
                    true,
                );
            }
        }
        if let Some(idx) = matched {
            let existing_parts = groups[idx].participants.clone();
            groups[idx].add(m, &existing_parts);
            continue;
        }
        let (t_key, participants) = track_participants(&m.title, &m.artists);
        if t_key.is_empty() {
            continue;
        }
        if let Some(idx) = find_match(
            &groups,
            &by_title,
            &t_key,
            &participants,
            dur,
            m.isrc.as_deref(),
            false,
        ) {
            groups[idx].add(m, &participants);
        } else {
            let idx = groups.len();
            let g = TrackGroupState::new(m, t_key, participants);
            for bkey in title_lookup_keys(&g.title_key) {
                by_title.entry(bkey).or_default().push(idx);
            }
            groups.push(g);
        }
    }

    groups
        .into_iter()
        .map(|g| DedupGroup {
            winner: g.winner,
            sources: g.members,
        })
        .collect()
}

fn album_years_compatible(a: &AlbumCandidate, b: &AlbumCandidate) -> bool {
    let (Some(y1), Some(y2)) = (a.year, b.year) else {
        return true;
    };
    if y1 == y2 {
        return true;
    }
    if !a.connector.is_empty()
        && !b.connector.is_empty()
        && a.connector != b.connector
        && (y1 - y2).abs() <= 1
    {
        if let (Some(tc1), Some(tc2)) = (a.track_count, b.track_count)
            && (tc1 - tc2).abs() > 2
        {
            return false;
        }
        return true;
    }
    false
}

struct AlbumGroupState {
    members: Vec<AlbumCandidate>,
    participants: Vec<String>,
}

pub fn dedup_albums(metas: Vec<AlbumCandidate>) -> Vec<DedupGroup<AlbumCandidate>> {
    let mut groups: Vec<AlbumGroupState> = Vec::new();
    let mut by_title: HashMap<String, Vec<usize>> = HashMap::new();
    let mut deferred = Vec::new();

    let find_album = |groups: &[AlbumGroupState],
                      by_title: &HashMap<String, Vec<usize>>,
                      t_key: &str,
                      parts: &[String],
                      meta: &AlbumCandidate|
     -> Option<usize> {
        for bkey in title_lookup_keys(t_key) {
            if let Some(idxs) = by_title.get(&bkey) {
                for &idx in idxs {
                    let g = &groups[idx];
                    if artists_compatible(&g.participants, parts, true)
                        && g.members.iter().all(|ex| album_years_compatible(ex, meta))
                    {
                        return Some(idx);
                    }
                }
            }
        }
        None
    };

    for m in metas {
        let m_artists = if m.artist_name.is_empty() {
            Vec::new()
        } else {
            flatten_artist_names(std::slice::from_ref(&m.artist_name), false)
        };
        if let Some((left, _)) = split_uploader_title(&m.title)
            && !m_artists.is_empty()
            && !artists_compatible(&flatten_artist_names(&[left], false), &m_artists, true)
        {
            deferred.push(m);
            continue;
        }
        let t_key = album_title_key(Some(&m.title));
        if t_key.is_empty() {
            continue;
        }
        if let Some(idx) = find_album(&groups, &by_title, &t_key, &m_artists, &m) {
            for p in m_artists {
                if !groups[idx].participants.contains(&p) {
                    groups[idx].participants.push(p);
                }
            }
            groups[idx].members.push(m);
        } else {
            let idx = groups.len();
            for bkey in title_lookup_keys(&t_key) {
                by_title.entry(bkey).or_default().push(idx);
            }
            groups.push(AlbumGroupState {
                members: vec![m],
                participants: m_artists,
            });
        }
    }

    for m in deferred {
        let mut matched = None;
        if let Some((left, right)) = split_uploader_title(&m.title) {
            let inf_title = album_title_key(Some(&right));
            let inf_artists = flatten_artist_names(&[left], false);
            if !inf_title.is_empty() && !inf_artists.is_empty() {
                matched = find_album(&groups, &by_title, &inf_title, &inf_artists, &m);
            }
        }
        if let Some(idx) = matched {
            groups[idx].members.push(m);
            continue;
        }
        let t_key = album_title_key(Some(&m.title));
        if t_key.is_empty() {
            continue;
        }
        let m_artists = if m.artist_name.is_empty() {
            Vec::new()
        } else {
            flatten_artist_names(std::slice::from_ref(&m.artist_name), false)
        };
        if let Some(idx) = find_album(&groups, &by_title, &t_key, &m_artists, &m) {
            groups[idx].members.push(m);
        } else {
            let idx = groups.len();
            for bkey in title_lookup_keys(&t_key) {
                by_title.entry(bkey).or_default().push(idx);
            }
            groups.push(AlbumGroupState {
                members: vec![m],
                participants: m_artists,
            });
        }
    }

    groups
        .into_iter()
        .map(|g| {
            let winner = g
                .members
                .iter()
                .min_by_key(|x| {
                    (
                        x.connector != "icm",
                        x.cover_url.as_deref().unwrap_or("").is_empty(),
                        x.connector.clone(),
                    )
                })
                .cloned()
                .expect("album group non-empty");
            DedupGroup {
                winner,
                sources: g.members,
            }
        })
        .collect()
}

fn artist_winner_rank(meta: &ArtistCandidate) -> (bool, bool, u8, &str) {
    let has_decor = !(compact_artist_key(&meta.name)
        == dedup_artist_key(&meta.name).replace(' ', "")
        && !meta.name.contains('('));
    (
        meta.connector != "icm",
        meta.cover_url.as_deref().unwrap_or("").is_empty(),
        u8::from(has_decor),
        meta.connector.as_str(),
    )
}

pub fn dedup_artists(metas: Vec<ArtistCandidate>) -> Vec<DedupGroup<ArtistCandidate>> {
    let mut groups: Vec<(ArtistCandidate, Vec<ArtistCandidate>)> = Vec::new();
    let mut key_index: HashMap<String, usize> = HashMap::new();

    for m in metas {
        if compact_artist_key(&m.name).is_empty() {
            continue;
        }
        let keys = artist_identity_keys(&m.name, true);
        let matched = keys.iter().find_map(|k| key_index.get(k).copied());
        if let Some(idx) = matched {
            if artist_winner_rank(&m) < artist_winner_rank(&groups[idx].0) {
                groups[idx].0 = m.clone();
            }
            groups[idx].1.push(m);
            for k in keys {
                key_index.entry(k).or_insert(idx);
            }
        } else {
            let idx = groups.len();
            for k in keys {
                key_index.insert(k, idx);
            }
            groups.push((m.clone(), vec![m]));
        }
    }

    groups
        .into_iter()
        .map(|(winner, sources)| DedupGroup { winner, sources })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_tracks_merges_isrc_and_guards_previews() {
        let a = TrackCandidate {
            connector: "yandex".into(),
            external_id: "1".into(),
            title: "Song".into(),
            artists: vec!["Artist".into()],
            duration_sec: 200,
            isrc: Some("US1234567890".into()),
            quality_tier: 85,
            explicit: false,
        };
        let b = TrackCandidate {
            connector: "icm".into(),
            external_id: "2".into(),
            title: "Song (feat. Guest)".into(),
            artists: vec!["Artist".into()],
            duration_sec: 201,
            isrc: Some("US1234567890".into()),
            quality_tier: 65,
            explicit: true,
        };
        let preview = TrackCandidate {
            connector: "deezer".into(),
            external_id: "3".into(),
            title: "Song".into(),
            artists: vec!["Artist".into()],
            duration_sec: 30,
            isrc: Some("US1234567890".into()),
            quality_tier: 65,
            explicit: false,
        };
        let groups = dedup_tracks(vec![a, b, preview]);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].winner.connector, "icm");
        assert!(groups[0].winner.explicit);
        assert_eq!(groups[0].sources.len(), 2);
        assert_eq!(groups[1].sources[0].connector, "deezer");
    }

    #[test]
    fn dedup_tracks_pass2_handles_uploader_dash_and_round_robin() {
        let canon = TrackCandidate {
            connector: "yandex".into(),
            external_id: "1".into(),
            title: "Ночь".into(),
            artists: vec!["Кино".into()],
            duration_sec: 210,
            ..TrackCandidate::default()
        };
        let reupload = TrackCandidate {
            connector: "soundcloud".into(),
            external_id: "2".into(),
            title: "Кино — Ночь".into(),
            artists: vec!["Random Channel".into()],
            duration_sec: 212,
            ..TrackCandidate::default()
        };
        let g = dedup_tracks(vec![canon, reupload]);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].sources.len(), 2);

        let rr_in = vec![
            DedupGroup {
                winner: TrackCandidate {
                    connector: "a".into(),
                    ..Default::default()
                },
                sources: vec![],
            },
            DedupGroup {
                winner: TrackCandidate {
                    connector: "a".into(),
                    ..Default::default()
                },
                sources: vec![],
            },
            DedupGroup {
                winner: TrackCandidate {
                    connector: "b".into(),
                    ..Default::default()
                },
                sources: vec![],
            },
        ];
        let rr_out = round_robin(rr_in, 3, |t| &t.connector);
        let order: Vec<&str> = rr_out.iter().map(|g| g.winner.connector.as_str()).collect();
        assert_eq!(order, vec!["a", "b", "a"]);
    }

    #[test]
    fn dedup_albums_allows_cross_connector_one_year_drift() {
        let y = AlbumCandidate {
            connector: "yandex".into(),
            external_id: "1".into(),
            title: "WILD EA$T".into(),
            artist_name: "SALUKI".into(),
            year: Some(2023),
            track_count: Some(25),
            cover_url: Some("https://img".into()),
        };
        let d = AlbumCandidate {
            connector: "deezer".into(),
            external_id: "2".into(),
            title: "WILD EA$T (Deluxe)".into(),
            artist_name: "SALUKI".into(),
            year: Some(2024),
            track_count: Some(25),
            cover_url: None,
        };
        let g = dedup_albums(vec![y, d]);
        assert_eq!(g.len(), 1);
    }
}
