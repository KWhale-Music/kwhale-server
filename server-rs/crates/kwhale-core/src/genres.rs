//! Canonical genre families (faithful port of `server/app/services/genres.py`).

use std::collections::HashSet;

pub const FAMILY_KEYS: &[&str] = &[
    "rap",
    "pop",
    "rock",
    "electronic",
    "jazz",
    "classical",
    "folk",
    "rnb",
    "reggae",
    "soundtrack",
    "experimental",
    "instrumental",
];

pub const GENRE_FAMILIES: &[(&str, &[&str])] = &[
    (
        "rap",
        &[
            "rap",
            "хип-хоп",
            "хип хоп",
            "hip-hop",
            "hip hop",
            "hiphop",
            "rusrap",
            "рэп",
            "trap",
            "трэп",
            "drill",
            "дриллинг",
            "grime",
            "грайм",
            "phonk",
            "фонк",
            "boom bap",
            "cloud rap",
        ],
    ),
    (
        "pop",
        &[
            "pop",
            "поп",
            "попса",
            "ruspop",
            "kpop",
            "jpop",
            "dance-pop",
            "electropop",
            "synth-pop",
            "synthpop",
            "k-pop",
            "j-pop",
            "britpop",
            "dream pop",
            "indie pop",
            "эстрада",
        ],
    ),
    (
        "rock",
        &[
            "rock",
            "рок",
            "rusrock",
            "alt-rock",
            "alt rock",
            "alternative",
            "альтернатив",
            "indie",
            "инди",
            "punk",
            "панк",
            "metal",
            "метал",
            "grunge",
            "гранж",
            "shoegaze",
            "шугейз",
            "пост-панк",
            "post-punk",
            "new wave",
        ],
    ),
    (
        "electronic",
        &[
            "electronic",
            "электрон",
            "house",
            "хаус",
            "techno",
            "техно",
            "trance",
            "транс",
            "drum and bass",
            "drum & bass",
            "dnb",
            "dubstep",
            "дабстеп",
            "idm",
            "ambient",
            "эмбиент",
            "edm",
            "breakbeat",
            "synthwave",
            "синтвейв",
            "retrowave",
            "downtempo",
            "trip-hop",
            "трип-хоп",
            "uk garage",
            "chillout",
        ],
    ),
    (
        "jazz",
        &[
            "jazz",
            "джаз",
            "bebop",
            "swing",
            "свинг",
            "bossa nova",
            "босса",
            "blues",
            "блюз",
            "lounge",
            "nu-jazz",
            "acid jazz",
        ],
    ),
    (
        "classical",
        &[
            "classical",
            "классик",
            "orchestra",
            "opera",
            "baroque",
            "симфон",
            "неоклассик",
        ],
    ),
    (
        "folk",
        &[
            "folk",
            "фолк",
            "шансон",
            "chanson",
            "bard",
            "бард",
            "country",
            "кантри",
            "ethnic",
            "этно",
        ],
    ),
    (
        "rnb",
        &[
            "rnb", "r'n'b", "r&b", "рнб", "soul", "соул", "funk", "фанк", "neo-soul",
        ],
    ),
    ("reggae", &["reggae", "регги", "ska", "dub", "даб"]),
    (
        "soundtrack",
        &["soundtrack", "score", "ost", "саундтрек", "anime"],
    ),
    (
        "experimental",
        &[
            "experimental",
            "эксперимент",
            "noise",
            "industrial",
            "avant",
        ],
    ),
    (
        "instrumental",
        &[
            "instrumental",
            "инструментал",
            "lo-fi",
            "lofi",
            "лоу-фай",
            "beats",
            "chillhop",
        ],
    ),
];

const WORD_BOUNDARY_TOKENS: &[&str] = &[
    "dub", "ska", "ost", "edm", "idm", "rap", "pop", "rock", "rnb", "trap",
];

#[inline]
fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || ('а'..='я').contains(&c) || c == 'ё'
}

fn contains_word_bounded(haystack_lower: &str, token: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel) = haystack_lower[start..].find(token) {
        let abs = start + rel;
        let end = abs + token.len();
        let before_ok = haystack_lower[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !is_token_char(c));
        let after_ok = haystack_lower[end..]
            .chars()
            .next()
            .is_none_or(|c| !is_token_char(c));
        if before_ok && after_ok {
            return true;
        }
        start = abs + token.chars().next().map_or(1, char::len_utf8);
    }
    false
}

#[inline]
fn matches_token(text_lower: &str, token: &str) -> bool {
    if WORD_BOUNDARY_TOKENS.contains(&token) {
        contains_word_bounded(text_lower, token)
    } else {
        text_lower.contains(token)
    }
}

/// Canonical genre families for one raw genre string (may be empty).
pub fn genre_families(raw: &str) -> Vec<&'static str> {
    let text = raw.trim().to_lowercase();
    if text.is_empty() {
        return Vec::new();
    }
    GENRE_FAMILIES
        .iter()
        .filter(|(_, tokens)| tokens.iter().any(|tok| matches_token(&text, tok)))
        .map(|(fam, _)| *fam)
        .collect()
}

/// Union of canonical families over several raw genre strings, order preserved.
pub fn normalize_genres(values: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for val in values {
        for fam in genre_families(val) {
            if !out.iter().any(|x| x == fam) {
                out.push(fam.to_owned());
            }
        }
    }
    out
}

/// Set of canonical families referenced by a phrase list (`["русский рэп"] -> {"rap"}`).
pub fn family_set(raw_values: &[String]) -> HashSet<String> {
    let mut out = HashSet::new();
    for val in raw_values {
        for fam in genre_families(val) {
            out.insert(fam.to_owned());
        }
    }
    out
}

/// URL/ID slug matching `serializers._slug(name)` (`re.sub(r"[^a-z0-9а-яё]+", "-", ...)`).
pub fn genre_slug(raw: &str) -> String {
    let lower = raw.trim().to_lowercase();
    let mut out = String::with_capacity(lower.len());
    let mut prev_dash = false;
    for ch in lower.chars() {
        if is_token_char(ch) {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "unknown".to_owned()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn respects_word_boundaries_for_short_tokens() {
        assert_eq!(genre_families("dubstep"), vec!["electronic"]);
        assert_eq!(genre_families("post-punk"), vec!["rock"]);
        assert!(genre_families("skazka").is_empty());
        assert!(genre_families("trapezoid").is_empty());
        assert_eq!(genre_families("dub"), vec!["reggae"]);
        assert_eq!(genre_families("OST"), vec!["soundtrack"]);
    }

    #[test]
    fn maps_russian_and_mixed_genre_strings() {
        assert_eq!(genre_families("русский рэп"), vec!["rap"]);
        assert_eq!(genre_families("Hip-Hop & Rap"), vec!["rap"]);
        assert_eq!(genre_families("Indie Pop"), vec!["pop", "rock"]);
        assert_eq!(
            normalize_genres(&["rusrap".into(), "хип-хоп".into(), "ambient".into()]),
            vec!["rap", "electronic"]
        );
        assert_eq!(genre_slug("Hip-Hop & Rap"), "hip-hop-rap");
        assert_eq!(genre_slug("Русский Рэп"), "русский-рэп");
    }
}
