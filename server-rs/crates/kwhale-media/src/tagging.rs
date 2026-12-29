//! Canonical audio metadata tagging and managed-tree path generation.
//!
//! Pure Rust port of `server/app/services/tagging.py` using `lofty` (+ `id3` for MP3 `SYLT`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use id3::TagLike as _;
use id3::frame::{SynchronisedLyrics, SynchronisedLyricsType, TimestampFormat};
use lofty::config::WriteOptions;
use lofty::file::TaggedFileExt as _;
use lofty::picture::{MimeType, Picture, PictureType};
use lofty::probe::Probe;
use lofty::tag::{Accessor as _, ItemKey, Tag, TagExt as _};
use md5::{Digest as _, Md5};
use regex::Regex;
use thiserror::Error;
use unicode_normalization::UnicodeNormalization as _;

static UNSAFE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[\\/:*?"<>|\x00-\x1f]"#).unwrap());
static SPACES_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());

#[derive(Debug, Error)]
pub enum TaggingError {
    #[error("lofty error: {0}")]
    Lofty(#[from] lofty::error::LoftyError),
    #[error("id3 error: {0}")]
    Id3(#[from] id3::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("audio file has no writable tag container")]
    MissingTag,
}

/// Sanitize a single path segment (artist/album/title) matching `tagging.sanitize_segment`.
pub fn sanitize_segment(name: &str, max_len: usize) -> String {
    let nfkd: String = name.nfkd().collect();
    let replaced = UNSAFE_RE.replace_all(&nfkd, "_");
    let collapsed = SPACES_RE.replace_all(&replaced, " ");
    let trimmed = collapsed.trim_matches(['.', '_', ' ']);
    let nfc: String = trimmed.nfc().collect();
    if nfc.chars().count() > max_len {
        let cut: String = nfc.chars().take(max_len).collect();
        cut.trim_end_matches(['.', '_', ' ']).to_owned()
    } else {
        nfc
    }
}

/// Short 8-hex-char track hash matching `library._short_hash` (`md5(str(track_id))[:8]`).
pub fn short_track_hash(track_id: i64) -> String {
    let mut hasher = Md5::new();
    hasher.update(track_id.to_string().as_bytes());
    hex::encode(hasher.finalize())[..8].to_owned()
}

/// Canonical metadata for one track (DB row -> audio file tags & managed path).
#[derive(Debug, Clone, Default)]
pub struct Canonical {
    pub title: String,
    pub artists: Vec<String>,
    pub album: Option<String>,
    pub year: Option<i32>,
    pub track_number: Option<i32>,
    pub track_total: Option<i32>,
    pub disc_number: Option<i32>,
    pub disc_total: Option<i32>,
    pub genre: Option<String>,
    pub cover_url: Option<String>,
    pub isrc: Option<String>,
    pub explicit: Option<bool>,
    pub lyrics: Option<String>,
    pub lyrics_lrc: Option<String>,
    pub track_id_hash: String,
}

impl Canonical {
    pub fn album_artist(&self) -> &str {
        self.artists
            .first()
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("Unknown Artist")
    }

    /// Managed-tree relative path matching `Canonical.file_path`.
    pub fn file_path(
        &self,
        ext: &str,
        existing: Option<&HashSet<String>>,
        suffix_override: Option<&str>,
    ) -> PathBuf {
        let artist_seg = sanitize_segment(self.album_artist(), 80);
        let artist = if artist_seg.is_empty() {
            "Unknown Artist".to_owned()
        } else {
            artist_seg
        };

        let safe_album = self
            .album
            .as_deref()
            .map(|a| sanitize_segment(a, 100))
            .unwrap_or_default();
        let album = if !safe_album.is_empty() {
            match self.year {
                Some(y) if y > 0 => format!("{safe_album} ({y})"),
                _ => safe_album,
            }
        } else {
            "_Singles".to_owned()
        };

        let title = sanitize_segment(&self.title, 100);
        let prefix = match self.track_number {
            Some(n) if n > 0 => format!("{n:02} - "),
            _ => String::new(),
        };
        let raw_stem = format!("{prefix}{title}");
        let stem = raw_stem.trim();
        let stem = if stem.is_empty() {
            "Unknown Title"
        } else {
            stem
        };

        let clean_ext = ext.trim_start_matches('.');
        let mut rel = format!("{artist}/{album}/{stem}.{clean_ext}");
        if let Some(sfx) = suffix_override {
            rel = format!("{artist}/{album}/{stem} {sfx}.{clean_ext}");
        } else if let Some(set) = existing
            && set.contains(&rel.to_lowercase())
        {
            rel = format!(
                "{artist}/{album}/{stem} [{}].{clean_ext}",
                self.track_id_hash
            );
        }
        PathBuf::from(rel)
    }
}

/// Parse synced LRC lines (including multi-timestamp lines `[00:10.00][01:20.00]text`) into `(ms, text)` pairs.
pub fn parse_lrc_times(lrc: &str) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    for raw in lrc.lines() {
        let mut rest = raw.trim();
        let mut times = Vec::new();
        while let Some(stripped) = rest.strip_prefix('[')
            && let Some((tag, after)) = stripped.split_once(']')
        {
            if let Some((mm, ss)) = tag.split_once(':')
                && let (Ok(mins), Ok(secs)) = (mm.parse::<f64>(), ss.parse::<f64>())
            {
                times.push(((mins * 60.0 + secs) * 1000.0).max(0.0) as u32);
                rest = after;
                continue;
            }
            break;
        }
        let text = rest.trim();
        for ms in times {
            out.push((ms, text.to_owned()));
        }
    }
    out.sort_by_key(|(ms, _)| *ms);
    out
}

/// Detect audio MIME type from magic bytes with file-extension fallback.
pub fn detect_audio_mime(path: &Path, header: &[u8]) -> &'static str {
    if header.len() >= 4 && &header[..4] == b"fLaC" {
        return "audio/flac";
    }
    if header.len() >= 3 && &header[..3] == b"ID3" {
        return "audio/mpeg";
    }
    if header.len() >= 2 && header[0] == 0xFF && (header[1] & 0xE0) == 0xE0 {
        return "audio/mpeg";
    }
    if header.len() >= 12 && &header[4..8] == b"ftyp" {
        return "audio/mp4";
    }
    if header.len() >= 4 && &header[..4] == b"OggS" {
        if header.len() >= 36 && header[28..36].starts_with(b"OpusHead") {
            return "audio/opus";
        }
        return "audio/ogg";
    }
    if header.len() >= 12 && &header[..4] == b"RIFF" && &header[8..12] == b"WAVE" {
        return "audio/wav";
    }

    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("flac") => "audio/flac",
        Some("m4a") | Some("mp4") => "audio/mp4",
        Some("ogg") => "audio/ogg",
        Some("opus") => "audio/opus",
        Some("wav") => "audio/wav",
        Some("aac") => "audio/aac",
        _ => "audio/mpeg",
    }
}

fn detect_image_mime(bytes: &[u8]) -> MimeType {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        MimeType::Png
    } else if bytes.starts_with(b"GIF8") {
        MimeType::Gif
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        MimeType::Unknown("image/webp".to_owned())
    } else {
        MimeType::Jpeg
    }
}

/// Write canonical tags (and optional embedded front cover + MP3 `SYLT`) to `path`.
pub fn write_tags(
    path: &Path,
    canonical: &Canonical,
    cover: Option<&[u8]>,
) -> Result<(), TaggingError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let mut tagged_file = Probe::open(path)?.read()?;
    let tag_type = tagged_file.primary_tag_type();
    if tagged_file.tag(tag_type).is_none() {
        tagged_file.insert_tag(Tag::new(tag_type));
    }
    let tag = tagged_file
        .tag_mut(tag_type)
        .ok_or(TaggingError::MissingTag)?;

    let title = if canonical.title.is_empty() {
        "Unknown Title"
    } else {
        &canonical.title
    };
    let artist = if canonical.artists.is_empty() {
        "Unknown Artist".to_owned()
    } else {
        canonical.artists.join(", ")
    };

    tag.set_title(title.to_owned());
    tag.set_artist(artist);
    tag.insert_text(ItemKey::AlbumArtist, canonical.album_artist().to_owned());

    if let Some(album) = canonical.album.as_deref().filter(|s| !s.is_empty()) {
        tag.set_album(album.to_owned());
    }
    if let Some(year) = canonical.year.filter(|&y| y > 0) {
        tag.set_year(year as u32);
    }
    if let Some(tn) = canonical.track_number.filter(|&n| n > 0) {
        tag.set_track(tn as u32);
    }
    if let Some(tt) = canonical.track_total.filter(|&n| n > 0) {
        tag.set_track_total(tt as u32);
    }
    if let Some(dn) = canonical.disc_number.filter(|&n| n > 0) {
        tag.set_disk(dn as u32);
    }
    if let Some(dt) = canonical.disc_total.filter(|&n| n > 0) {
        tag.set_disk_total(dt as u32);
    }
    if let Some(genre) = canonical.genre.as_deref().filter(|s| !s.is_empty()) {
        tag.set_genre(genre.to_owned());
    }
    if let Some(isrc) = canonical.isrc.as_deref().filter(|s| !s.is_empty()) {
        tag.insert_text(ItemKey::Isrc, isrc.to_owned());
    }
    if let Some(lyrics) = canonical
        .lyrics_lrc
        .as_deref()
        .filter(|s| !s.is_empty() && ext != "mp3")
        .or_else(|| canonical.lyrics.as_deref().filter(|s| !s.is_empty()))
    {
        tag.insert_text(ItemKey::Lyrics, lyrics.to_owned());
    }
    if let Some(bytes) = cover.filter(|b| !b.is_empty()) {
        let mut pic = Picture::new_unchecked(
            PictureType::CoverFront,
            Some(detect_image_mime(bytes)),
            None,
            bytes.to_vec(),
        );
        pic.set_pic_type(PictureType::CoverFront);
        tag.set_picture(0, pic);
    }

    tag.save_to_path(path, WriteOptions::default())?;

    if ext == "mp3"
        && let Some(lrc) = canonical.lyrics_lrc.as_deref()
    {
        let lines = parse_lrc_times(lrc);
        if !lines.is_empty() {
            let mut id3_tag = id3::Tag::read_from_path(path).unwrap_or_default();
            let sylt = SynchronisedLyrics {
                lang: "und".to_owned(),
                timestamp_format: TimestampFormat::Ms,
                content_type: SynchronisedLyricsType::Lyrics,
                description: String::new(),
                content: lines,
            };
            id3_tag.add_frame(sylt);
            id3_tag.write_to_path(path, id3::Version::Id3v24)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_and_file_path_match_python_layout() {
        assert_eq!(sanitize_segment("  A/B:C*?  ", 120), "A_B_C");
        assert_eq!(sanitize_segment("...foo...", 120), "foo");

        let c = Canonical {
            title: "My Song".to_owned(),
            artists: vec!["Band".to_owned(), "Guest".to_owned()],
            album: Some("Debut".to_owned()),
            year: Some(2024),
            track_number: Some(3),
            track_id_hash: short_track_hash(42),
            ..Default::default()
        };
        let p = c.file_path("flac", None, None);
        assert_eq!(p, PathBuf::from("Band/Debut (2024)/03 - My Song.flac"));

        let mut existing = HashSet::new();
        existing.insert("band/debut (2024)/03 - my song.flac".to_owned());
        let p_coll = c.file_path("flac", Some(&existing), None);
        assert_eq!(
            p_coll,
            PathBuf::from(format!(
                "Band/Debut (2024)/03 - My Song [{}].flac",
                short_track_hash(42)
            ))
        );

        let single = Canonical {
            title: "Solo".to_owned(),
            ..Default::default()
        };
        assert_eq!(
            single.file_path("mp3", None, None),
            PathBuf::from("Unknown Artist/_Singles/Solo.mp3")
        );
    }

    #[test]
    fn detect_mime_from_magic_bytes() {
        assert_eq!(
            detect_audio_mime(Path::new("x.bin"), b"fLaC\x00\x00\x00\x22"),
            "audio/flac"
        );
        assert_eq!(
            detect_audio_mime(Path::new("x.bin"), b"ID3\x04\x00\x00"),
            "audio/mpeg"
        );
        assert_eq!(
            detect_audio_mime(Path::new("x.bin"), b"\x00\x00\x00\x18ftypM4A "),
            "audio/mp4"
        );
        assert_eq!(
            detect_audio_mime(Path::new("x.bin"), b"RIFF\x24\x00\x00\x00WAVEfmt "),
            "audio/wav"
        );
        let mut ogg_opus = vec![0u8; 36];
        ogg_opus[..4].copy_from_slice(b"OggS");
        ogg_opus[28..36].copy_from_slice(b"OpusHead");
        assert_eq!(
            detect_audio_mime(Path::new("x.bin"), &ogg_opus),
            "audio/opus"
        );
        assert_eq!(detect_audio_mime(Path::new("track.m4a"), b""), "audio/mp4");
    }

    #[test]
    fn parses_synced_lrc_lines() {
        let lines = parse_lrc_times("[00:12.50] Hello\n[01:02] World\ninvalid");
        assert_eq!(
            lines,
            vec![(12_500, "Hello".to_owned()), (62_000, "World".to_owned())]
        );
    }
}
