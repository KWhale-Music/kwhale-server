//! Live subset of `app/services/replacement/selection.py` (per Q1):
//! `raw_norm`, `norm_tokens`, `has_version_word`, `strip_version_words`, `title_sim`, `artist_sim`.

use std::collections::HashSet;
use std::sync::OnceLock;

use regex::Regex;

pub const VERSION_WORDS: &[&str] = &[
    "reverb slowed",
    "ultra slowed",
    "bass boost",
    "overslowed",
    "instrumental",
    "bassboost",
    "acappella",
    "nightcore",
    "hardstyle",
    "speed up",
    "extended",
    "acapella",
    "chipmunk",
    "speedup",
    "sped up",
    "karaoke",
    "bootleg",
    "daycore",
    "tik tok",
    "slowed",
    "reverb",
    "mashup",
    "dj mix",
    "tiktok",
    "remix",
    "cover",
    "mixed",
    "edit",
    "flip",
    "live",
    "rmx",
    "mix",
    "dub",
    "8d",
];

const STOP_WORDS: &[&str] = &[
    "feat", "ft", "prod", "by", "the", "and", "a", "an", "of", "in", "on", "for", "with", "vs",
    "x", "p", "official", "video", "audio", "lyrics", "lyric", "hd", "hq", "music",
];

fn re_brackets() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\([^)]*\)|\[[^\]]*\]").unwrap())
}

fn re_non_word() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^\p{L}\p{N}_\s]+").unwrap())
}

fn re_ws() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\s+").unwrap())
}

fn re_trail_sep() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\s\-|+/,]+$").unwrap())
}

fn vw_regexes() -> &'static Vec<(&'static str, Regex)> {
    static LIST: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    LIST.get_or_init(|| {
        VERSION_WORDS
            .iter()
            .map(|&vw| {
                let pat = format!(r"(?i)(?:^|\s|[-|+/,]){}(?:\s|$|[-|+/,])", regex::escape(vw));
                (vw, Regex::new(&pat).unwrap())
            })
            .collect()
    })
}

pub fn raw_norm(s: &str) -> String {
    let low = s.to_lowercase().replace('ё', "е");
    let cleaned = re_non_word().replace_all(&low, " ");
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn norm_tokens(s: &str) -> HashSet<String> {
    let low = s.to_lowercase().replace('ё', "е");
    let no_br = re_brackets().replace_all(&low, " ");
    let cleaned = re_non_word().replace_all(&no_br, " ");
    cleaned
        .split_whitespace()
        .filter(|w| {
            !w.is_empty() && !STOP_WORDS.contains(w) && !w.chars().all(|c| c.is_ascii_digit())
        })
        .map(ToOwned::to_owned)
        .collect()
}

pub fn has_version_word(text: &str) -> Vec<&'static str> {
    let norm = format!(" {} ", raw_norm(text));
    VERSION_WORDS
        .iter()
        .copied()
        .filter(|vw| norm.contains(&format!(" {vw} ")))
        .collect()
}

/// Strip bracketed qualifiers and bare version suffixes for `wrong_version` search.
pub fn strip_version_words(title: &str) -> String {
    let mut s = re_brackets().replace_all(title, " ").into_owned();
    s = re_ws().replace_all(&s, " ").trim().to_owned();

    let mut changed = true;
    while changed && !s.is_empty() {
        changed = false;
        let low = s.to_lowercase().replace('ё', "е");
        for (_, rx) in vw_regexes() {
            if rx.is_match(&low) {
                let replaced = rx.replace_all(&s, " ").into_owned();
                let collapsed = re_ws().replace_all(&replaced, " ").trim().to_owned();
                let stripped = re_trail_sep()
                    .replace(&collapsed, "")
                    .trim_matches(|c: char| matches!(c, ' ' | '-' | '|' | '+' | '/' | ','))
                    .to_owned();
                if !stripped.is_empty() && stripped != s {
                    s = stripped;
                    changed = true;
                    break;
                }
            }
        }
    }
    if s.is_empty() {
        title.trim().to_owned()
    } else {
        s
    }
}

pub fn title_sim(v1_title: &str, cand_title: &str) -> f64 {
    let a = norm_tokens(v1_title);
    let b = norm_tokens(cand_title);
    if a.is_empty() || b.is_empty() {
        let v1_clean = raw_norm(&re_brackets().replace_all(v1_title, " "));
        let c_clean = raw_norm(&re_brackets().replace_all(cand_title, " "));
        if !v1_clean.is_empty()
            && !c_clean.is_empty()
            && format!(" {c_clean} ").contains(&format!(" {v1_clean} "))
        {
            return 0.75;
        }
        return 0.0;
    }
    let inter = a.intersection(&b).count() as f64;
    let mut score = inter / a.len().min(b.len()).max(1) as f64;
    let rn1 = raw_norm(v1_title);
    let rn2 = raw_norm(cand_title);
    if !rn1.is_empty() && rn2.contains(&rn1) {
        score = score.max(0.85);
    }
    score
}

pub fn artist_sim(v1_artists: &[String], cand_artists: &[String], filename: &str) -> f64 {
    let v_tokens = norm_tokens(&v1_artists.join(" "));
    if v_tokens.is_empty() {
        return 0.5;
    }
    let mut combined = cand_artists.join(" ");
    if !filename.is_empty() {
        combined.push(' ');
        combined.push_str(filename);
    }
    let c_tokens = norm_tokens(&combined);
    if c_tokens.is_empty() {
        return 0.0;
    }
    let inter = v_tokens.intersection(&c_tokens).count() as f64;
    let denom = v_tokens.len().clamp(1, 3) as f64;
    (inter / denom).min(1.0)
}
