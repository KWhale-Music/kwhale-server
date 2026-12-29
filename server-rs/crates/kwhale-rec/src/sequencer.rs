//! Playlist sequencing: artist/album spacing and smooth energy/BPM arc ordering.

use std::collections::HashSet;
use std::f64::consts::PI;

use crate::features::cosine;
use crate::scoring::{Scored, octave_bpm_diff};

fn arc_energy(progress: f64, arc: &str, prev_energy: f64) -> f64 {
    match arc {
        "build_up" => 0.40 + 0.50 * progress,
        "wind_down" => 0.72 - 0.45 * progress,
        "wave" => 0.54 + 0.20 * (progress * PI * 2.5).sin(),
        _ => prev_energy,
    }
}

fn artists_of(item: &Scored) -> HashSet<String> {
    let cand = &item.candidate;
    if !cand.artists.is_empty() {
        let out: HashSet<String> = cand
            .artists
            .iter()
            .map(|a| a.trim().to_lowercase())
            .filter(|a| !a.is_empty())
            .collect();
        if !out.is_empty() {
            return out;
        }
    }
    if let Some(ref a) = cand.artist {
        let low = a.trim().to_lowercase();
        if !low.is_empty() {
            let mut s = HashSet::new();
            s.insert(low);
            return s;
        }
    }
    HashSet::new()
}

pub fn sequence_playlist(
    items: Vec<Scored>,
    arc: &str,
    seed: usize,
    artist_window: usize,
    album_window: usize,
    lookahead_window: usize,
) -> Vec<Scored> {
    let n = items.len();
    if n <= 2 {
        return items;
    }
    let mut pool = items;
    let top_k = n.min(3);
    let top_score = pool[0].score;
    let close_top: Vec<usize> = (0..top_k)
        .filter(|&i| top_score - pool[i].score <= 0.04)
        .collect();
    let opener_idx = if close_top.len() > 1 {
        close_top[seed % close_top.len()]
    } else {
        0
    };

    let mut ordered = Vec::with_capacity(n);
    ordered.push(pool.remove(opener_idx));
    let scan_limit = lookahead_window.max(1);

    while !pool.is_empty() {
        let pos = ordered.len();
        let progress = pos as f64 / (n.saturating_sub(1)).max(1) as f64;
        let prev = ordered.last().expect("non-empty");
        let prev_energy = prev.candidate.energy.unwrap_or(0.52);
        let prev_bpm = prev.candidate.bpm;
        let target_e = arc_energy(progress, arc, prev_energy);

        let art_start = ordered.len().saturating_sub(artist_window);
        let recent_artists: Vec<HashSet<String>> =
            ordered[art_start..].iter().map(artists_of).collect();
        let alb_start = ordered.len().saturating_sub(album_window);
        let recent_albums: Vec<String> = ordered[alb_start..]
            .iter()
            .filter_map(|x| {
                x.candidate
                    .album
                    .as_deref()
                    .map(|s| s.trim().to_lowercase())
                    .filter(|s| !s.is_empty())
            })
            .collect();

        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (idx, item) in pool.iter().take(scan_limit).enumerate() {
            let c_artists = artists_of(item);
            let c_album = item
                .candidate
                .album
                .as_deref()
                .map(|s| s.trim().to_lowercase())
                .unwrap_or_default();
            let mut val = 0.85 * item.score;

            for (back_i, prev_set) in recent_artists.iter().rev().enumerate() {
                if c_artists.iter().any(|a| prev_set.contains(a)) {
                    let dist = back_i + 1;
                    val -= if dist == 1 { 50.0 } else { 12.0 / dist as f64 };
                    break;
                }
            }
            if !c_album.is_empty() && recent_albums.contains(&c_album) {
                val -= 4.0;
            }
            if let Some(e) = item.candidate.energy {
                val -= 0.45 * (e - prev_energy).abs();
                val -= 0.35 * (e - target_e).abs();
            }
            if let (Some(pb), Some(cb)) = (prev_bpm, item.candidate.bpm) {
                let diff = octave_bpm_diff(cb, pb);
                if diff > 15.0 {
                    val -= 0.25 * ((diff - 15.0) / 45.0).min(1.0);
                }
            }
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        ordered.push(pool.remove(best_idx));
    }
    ordered
}

fn pick_closest_bridge(
    anchor: &Scored,
    pool: &[Scored],
    recent_artists: &[HashSet<String>],
    recent_albums: &[String],
) -> usize {
    let prev_vec = anchor.candidate.vec.as_deref();
    let prev_e = anchor.candidate.energy.unwrap_or(0.52);
    let prev_bpm = anchor.candidate.bpm;

    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (idx, item) in pool.iter().take(60).enumerate() {
        let mut val = 0.65 * item.score;
        if let (Some(pv), Some(cv)) = (prev_vec, item.candidate.vec.as_deref())
            && let Some(cos) = cosine(pv, cv)
        {
            val += 0.55 * cos;
        }
        if let Some(e) = item.candidate.energy {
            val -= 0.35 * (e - prev_e).abs();
        }
        if let (Some(pb), Some(cb)) = (prev_bpm, item.candidate.bpm) {
            let diff = octave_bpm_diff(cb, pb);
            if diff > 15.0 {
                val -= 0.20 * ((diff - 15.0) / 45.0).min(1.0);
            }
        }
        let c_arts = artists_of(item);
        for (back_i, prev_set) in recent_artists.iter().rev().enumerate() {
            if c_arts.iter().any(|a| prev_set.contains(a)) {
                val -= if back_i == 0 {
                    40.0
                } else {
                    10.0 / (back_i + 1) as f64
                };
                break;
            }
        }
        if let Some(ref alb) = item.candidate.album {
            let al = alb.trim().to_lowercase();
            if !al.is_empty() && recent_albums.contains(&al) {
                val -= 3.5;
            }
        }
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

/// Interleave familiar anchor tracks with fresh discovery tracks using cosine bridges.
pub fn sequence_discovery(items: Vec<Scored>, recent_tail: Vec<Scored>) -> Vec<Scored> {
    if items.len() <= 3 {
        let mut out = items;
        out.extend(recent_tail);
        return out;
    }
    let mut anchors = Vec::new();
    let mut discoveries = Vec::new();
    for it in items {
        if it.candidate.liked || it.candidate.completes > 0 || it.candidate.plays >= 2 {
            anchors.push(it);
        } else {
            discoveries.push(it);
        }
    }
    if anchors.is_empty() || discoveries.is_empty() {
        let mut all = if anchors.is_empty() {
            discoveries
        } else {
            anchors
        };
        let mut out = sequence_playlist(std::mem::take(&mut all), "wave", 0, 3, 2, 80);
        out.extend(recent_tail);
        return out;
    }

    let mut ordered = Vec::with_capacity(anchors.len() + discoveries.len() + recent_tail.len());
    ordered.push(anchors.remove(0));

    let mut pick_discovery = true;
    while !discoveries.is_empty() || !anchors.is_empty() {
        let art_start = ordered.len().saturating_sub(3);
        let recent_arts: Vec<HashSet<String>> =
            ordered[art_start..].iter().map(artists_of).collect();
        let alb_start = ordered.len().saturating_sub(2);
        let recent_albs: Vec<String> = ordered[alb_start..]
            .iter()
            .filter_map(|x| {
                x.candidate
                    .album
                    .as_deref()
                    .map(|s| s.trim().to_lowercase())
            })
            .collect();
        let prev = ordered.last().expect("non-empty").clone();

        if pick_discovery && !discoveries.is_empty() {
            let idx = pick_closest_bridge(&prev, &discoveries, &recent_arts, &recent_albs);
            ordered.push(discoveries.remove(idx));
        } else if !anchors.is_empty() {
            let idx = pick_closest_bridge(&prev, &anchors, &recent_arts, &recent_albs);
            ordered.push(anchors.remove(idx));
        } else if !discoveries.is_empty() {
            let idx = pick_closest_bridge(&prev, &discoveries, &recent_arts, &recent_albs);
            ordered.push(discoveries.remove(idx));
        }
        pick_discovery = !pick_discovery;
    }
    ordered.extend(recent_tail);
    ordered
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::Candidate;
    use std::collections::HashMap;

    #[test]
    fn sequence_playlist_separates_adjacent_same_artist() {
        let mk = |id: i64, art: &str, e: f64| Scored {
            candidate: Candidate {
                track_id: id,
                artists: vec![art.to_owned()],
                energy: Some(e),
                ..Default::default()
            },
            score: 0.9 - (id as f64) * 0.01,
            reason_code: "genre_match".to_owned(),
            breakdown: HashMap::new(),
        };
        let seq = sequence_playlist(
            vec![mk(1, "X", 0.5), mk(2, "X", 0.5), mk(3, "Y", 0.5)],
            "steady",
            0,
            3,
            2,
            80,
        );
        assert_eq!(seq[0].candidate.artists[0], "X");
        assert_eq!(seq[1].candidate.artists[0], "Y");
        assert_eq!(seq[2].candidate.artists[0], "X");
    }
}
