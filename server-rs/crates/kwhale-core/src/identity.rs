//! Track identity matching `server/app/services/identity.py`.
//!
//! `identity_hash = sha1(normalized_clean_title | canonical_primary_artist)[:32]`

use sha1::{Digest, Sha1};

use crate::dedup::{duration_close as dedup_duration_close, normalize_title_or_raw};
use crate::normalize::{
    artists_compatible, canonical_artist_match_key, extract_featured_artists, flatten_artist_names,
    split_uploader_title,
};

pub const DURATION_TOLERANCE_SEC: i32 = 15;

pub fn clean_title_and_participants(
    title: Option<&str>,
    artists: &[String],
) -> (String, Vec<String>) {
    let mut raw_title = title.unwrap_or("").to_owned();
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
    let (clean_title, featured) = extract_featured_artists(&raw_title);
    let mut participants = flatten_artist_names(&raw_artists, false);
    for f in featured {
        if !participants.contains(&f) {
            participants.push(f);
        }
    }
    (normalize_title_or_raw(&clean_title), participants)
}

pub fn primary_artist_key(artists: &[String]) -> String {
    let flat = flatten_artist_names(artists, false);
    flat.first()
        .map(|a| canonical_artist_match_key(Some(a)))
        .unwrap_or_default()
}

pub fn identity_hash(title: Option<&str>, artists: &[String]) -> String {
    let (title_key, participants) = clean_title_and_participants(title, artists);
    let artist_key = participants
        .first()
        .map(|a| canonical_artist_match_key(Some(a)))
        .unwrap_or_default();
    let raw = format!("{title_key}|{artist_key}");
    let mut hasher = Sha1::new();
    hasher.update(raw.as_bytes());
    hex::encode(hasher.finalize())[..32].to_owned()
}

pub fn duration_close(a: Option<i32>, b: Option<i32>, tolerance: i32) -> bool {
    dedup_duration_close(a.unwrap_or(0), b.unwrap_or(0), Some(tolerance))
}

pub fn same_recording(
    title_a: Option<&str>,
    artists_a: &[String],
    duration_a: Option<i32>,
    title_b: Option<&str>,
    artists_b: &[String],
    duration_b: Option<i32>,
) -> bool {
    let (tk_a, parts_a) = clean_title_and_participants(title_a, artists_a);
    let (tk_b, parts_b) = clean_title_and_participants(title_b, artists_b);
    if tk_a.is_empty() || tk_a != tk_b {
        return false;
    }
    if !artists_compatible(&parts_a, &parts_b, true) {
        return false;
    }
    duration_close(duration_a, duration_b, DURATION_TOLERANCE_SEC)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_all_python_golden_identity_hashes() {
        let cases: &[(&str, &[&str], &str)] = &[
            (
                "Серотонин в трехлитровых банках (feat. Друг)",
                &["Артист"],
                "5b589f08f8405ce9984ab3b07fe8ed07",
            ),
            (
                "Группа крови",
                &["Кино"],
                "24acf8342c0f6077f649f4166d7f01f7",
            ),
            (
                "Мashа Hima — Ночь (2011 Remaster)",
                &["Masha Hima"],
                "0b0b49132eccf30124fa5391065ccde7",
            ),
            (
                "Track (Explicit) [Official Audio]",
                &["SALUKI & тёмный принц"],
                "56c52b9eaa9ec54fe7a5d7471e8da8ec",
            ),
            (
                "Track",
                &["Тимати,MOT,ЕГОР КРИД"],
                "e9a1352c98cd22c8dc7962d2058e7a84",
            ),
            ("†", &["IC3PEAK"], "4949317293ef68e1ea0dd7fc8b79fd42"),
            (
                "Slowed & Reverb Rmx",
                &["MONSTA X"],
                "b9b4bedbfaec01edd2b5255a3aa55b77",
            ),
            (
                "Title feat. B & C",
                &["A"],
                "6589837297c24c7d4c15606019bcaabf",
            ),
            (
                "Beyoncé",
                &["Майор Гром"],
                "5393a60db63a37907a0be658d66ba81b",
            ),
            (
                "TOMORROW X TOGETHER",
                &["TOMORROW X TOGETHER"],
                "8ad9f01d3d67673b78b94957de2813a9",
            ),
            (
                "Artist — Song (feat. Guest)",
                &["Uploader"],
                "f071cd684cd12a1badbab4f2c0042625",
            ),
        ];
        for &(title, artists, expected) in cases {
            let owned: Vec<String> = artists.iter().map(|s| (*s).to_owned()).collect();
            assert_eq!(
                identity_hash(Some(title), &owned),
                expected,
                "identity_hash mismatch for {title:?} / {artists:?}"
            );
        }
    }

    #[test]
    fn same_recording_handles_feat_and_blocks_preview_merge() {
        assert!(same_recording(
            Some("Серотонин в трехлитровых банках (feat. Друг)"),
            &["Артист".to_owned()],
            Some(190),
            Some("Серотонин в трехлитровых банках"),
            &["Артист".to_owned(), "Друг".to_owned()],
            Some(192),
        ));
        assert!(!same_recording(
            Some("Track"),
            &["Artist".to_owned()],
            Some(30),
            Some("Track"),
            &["Artist".to_owned()],
            Some(200),
        ));
    }
}
