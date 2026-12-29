//! Shared text/artist/title normalization matching `server/app/services/normalize.py`.
//!
//! Pure Rust implementation with zero lookaround regex crates: the two Python lookarounds
//! (`(?<=\S{2})\s+[x×х]\s+(?=\S{2})` and `prod` negative lookahead for `type beat`)
//! are implemented directly over char indices.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use regex::Regex;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

static SPACES_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static DZCDN_NESTED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^https?://(?:cdn-images|cdns-images|e-cdns-images)\.dzcdn\.net/images/(?:cover|artist)/(https?://.+?)(?:/\d+x\d+(?:-\d+){2,}\.[a-z0-9]+)?$",
    )
    .unwrap()
});
static DZCDN_EMPTY_HASH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^https?://(?:cdn-images|cdns-images|e-cdns-images)\.dzcdn\.net/images/(?:cover|artist)/(?:None|null|placeholder|undefined)?(?:/\d+x\d+[^/?#]*)?$",
    )
    .unwrap()
});

static FEAT_PAREN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\s*[\(\[]\s*(?:(?:feat|ft|featuring|with|w/)\.?|(?:при\s+уч(?:астии)?|уч|п\.у)\.?)[\s.:/-]+([^\)\]]+)[\)\]]\s*",
    )
    .unwrap()
});
static FEAT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\s*[\(\[]\s*(?:(?:feat|ft|featuring)\b|(?:при\s+уч(?:астии)?|уч|п\.у)\b\.?|(?:with|w/)\s+)[^\)\]]*[\)\]]\s*",
    )
    .unwrap()
});
static FEAT_INLINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\s+(?:(?:feat|ft|featuring)\.?|(?:при\s+уч(?:астии)?|п\.у)\.?)\s+\S.*$")
        .unwrap()
});
static FEAT_INLINE_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:(?:feat|ft|featuring)\.?|(?:при\s+уч(?:астии)?|п\.у)\.?)\s*").unwrap()
});

static PROD_PAREN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\s*[\(\[]\s*(?:prod\.?(?:\s+by)?|produced\s+by|music\s+by|prod\s+by)\b[^\)\]]*[\)\]]\s*",
    )
    .unwrap()
});
static PROD_TAIL_PREFIX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\s+(?:prod\.?\s+by|produced\s+by|prod\.?)\s+").unwrap());
static TYPE_BEAT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\btype\s+beat\b").unwrap());

static VERSION_JUNK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\s*[\(\[]\s*(?:explicit|clean|dirty|album\s+version|single\s+version|original\s+mix|original\s+version|bonus\s+track\s*\d*|official\s+(?:music\s+)?(?:audio|video|lyric\s+video|visualizer)|lyric\s+video|visualizer|lyrics|audio|текст\w*\s+вшит\w*)\s*[\)\]]",
    )
    .unwrap()
});
static VERSION_TAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\s*[-–—]\s*(?:explicit|clean|dirty|album\s+version|single\s+version|original\s+mix)\s*$",
    )
    .unwrap()
});
static SLOWED_REVERB_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bslowed\s*(?:&|\+|and|n)?\s*(?:&amp;)?\s*reverb\b").unwrap()
});
static SPED_UP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bspe+d\s*[-– ]?\s*up(?:\s+ver(?:sion)?\.?)?\b").unwrap());
static RMX_WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\brmx\b").unwrap());

static ARTIST_SPLIT_BASE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\s*(?:,|&|\bvs\b\.?|\bfeaturing\b|\bfeat\b\.?|\bft\b\.?|\bпри\s+уч\.?|\bпри\s+участии\b)\s*",
    )
    .unwrap()
});
static X_SEP_CAND_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\s+[x×х]\s+").unwrap());

static HAS_FEAT_MARKER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\b(?:feat|ft|featuring)\b\.?|\bпри\s+уч\.?|\bпри\s+участии\b)").unwrap()
});
static COMMA_EPITHET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[^,]+,\s*(?:the|jr\.?|sr\.?|co\.?|inc\.?|llc|esq\.?)\b").unwrap()
});
static ARTIST_PROFILE_NOISE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\s*[\(\[]\s*(?:official(?:\s+audio|\s+channel|\s+page)?|music)\s*[\)\]]\s*$")
        .unwrap()
});
static NON_TITLE_DASH_RIGHT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^(?:single|ep|lp|explicit|clean|dirty|deluxe(?:\s+edition)?|remaster(?:ed)?(?:\s+\d{4})?|\d{4}\s+remaster(?:ed)?|live(?:\s+at\s+.+)?|acoustic(?:\s+version)?|instrumental|radio\s+edit|extended\s+mix|club\s+mix|original\s+mix|bonus\s+track.*)$",
    )
    .unwrap()
});
static UPLOADER_DASH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(.+?)\s+[—–-]\s+(.+)$").unwrap());
static NON_WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\w]").unwrap());
static NON_WORD_SPACE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\w\s]").unwrap());
static CYRILLIC_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)[а-яё]").unwrap());
static LATIN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)[a-z]").unwrap());
static X_RUN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"x+").unwrap());
static ALBUM_TYPE_HINT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\(\s*(?:single|ep)\s*\)|[-–—]\s*(?:single|ep)\s*$)").unwrap()
});
static ALBUM_EP_HINT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:\(\s*ep\s*\)|[-–—]\s*ep\s*$)").unwrap());
static RELEASE_TAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\s*[-–—]\s*(?:single|ep|lp|deluxe(?:\s+edition)?|expanded(?:\s+edition)?)\s*$")
        .unwrap()
});
static ALBUM_EDITION_PARENS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\s*[\(\[]\s*(?:deluxe|expanded|special|collector'?s?|\d+(?:st|nd|rd|th)\s+anniversary|anniversary)(?:\s+(?:edition|version))?\s*[\)\]]",
    )
    .unwrap()
});
static SOUNDTRACK_PARENS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\s*[\(\[]\s*original\s+(?:motion\s+picture\s+)?soundtrack\s*[\)\]]").unwrap()
});

const QUOTE_CHARS: &[char] = &['"', '\'', '“', '”', '‘', '’', '«', '»', ' '];
const ALLOWED_COVER_SCHEMES: &[&str] = &["http://", "https://", "upload://", "local-art://"];

const NO_SPLIT_ARTIST_KEYS: &[&str] = &[
    "tomorrowxtogether",
    "hunterxhunter",
    "spxfamily",
    "spyxfamily",
    "asperxstudio",
    "icexfire",
    "vxvprince",
    "monstax",
    "lilnasx",
    "tylerthecreator",
    "simongarfunkel",
    "earthwindfire",
    "crosbystillsnash",
    "emersonlakepalmer",
    "bloodsweattears",
    "hallandoates",
    "hallocates",
    "heavenhell",
    "tomjame",
    "чижco",
    "theчижco",
];

/// Collapse malformed nested Deezer CDN URLs and reject invalid/placeholder paths.
pub fn sanitize_cover_url(url: Option<&str>) -> Option<String> {
    let mut cleaned = url?.trim().to_owned();
    if cleaned.is_empty() {
        return None;
    }
    for _ in 0..3 {
        if let Some(caps) = DZCDN_NESTED_RE.captures(&cleaned) {
            cleaned = caps[1].trim().to_owned();
        } else {
            break;
        }
    }
    if DZCDN_EMPTY_HASH_RE.is_match(&cleaned) {
        return None;
    }
    let lower = cleaned.to_ascii_lowercase();
    if !ALLOWED_COVER_SCHEMES.iter().any(|s| lower.starts_with(s)) {
        return None;
    }
    Some(cleaned)
}

fn fold_homoglyph_char(c: char) -> char {
    match c {
        'А' => 'A',
        'В' => 'B',
        'Е' => 'E',
        'К' => 'K',
        'М' => 'M',
        'Н' => 'H',
        'О' => 'O',
        'Р' => 'P',
        'С' => 'C',
        'Т' => 'T',
        'У' => 'Y',
        'Х' => 'X',
        'І' => 'I',
        'Ј' => 'J',
        'Ѕ' => 'S',
        'а' => 'a',
        'в' => 'b',
        'е' => 'e',
        'к' => 'k',
        'м' => 'm',
        'н' => 'h',
        'о' => 'o',
        'р' => 'p',
        'с' => 'c',
        'т' => 't',
        'у' => 'y',
        'х' => 'x',
        'і' => 'i',
        'ј' => 'j',
        'ѕ' => 's',
        'ё' => 'e',
        'Ё' => 'E',
        other => other,
    }
}

fn fold_homoglyphs(text: &str) -> String {
    text.chars().map(fold_homoglyph_char).collect()
}

fn fold_latin_ext_char(c: char) -> char {
    match c {
        'ø' => 'o',
        'Ø' => 'O',
        'ł' => 'l',
        'Ł' => 'L',
        'đ' => 'd',
        'Đ' => 'D',
        'й' => 'и',
        'Й' => 'И',
        other => other,
    }
}

fn strip_accents_and_fold(text: &str) -> String {
    text.nfkd()
        .filter(|&c| get_general_category(c) != GeneralCategory::NonspacingMark)
        .map(fold_latin_ext_char)
        .collect()
}

fn collapse_spaces(text: &str) -> String {
    SPACES_RE.replace_all(text, " ").into_owned()
}

/// NFKC + whitespace collapse + quote trim (display-level cleanup).
pub fn normalize_text(text: &str) -> String {
    let nfkc: String = text.nfkc().collect();
    let collapsed = collapse_spaces(&nfkc);
    collapsed
        .trim()
        .trim_matches(|c| QUOTE_CHARS.contains(&c))
        .to_owned()
}

fn is_valid_x_collab_bounds(text: &str, start_byte: usize, end_byte: usize) -> bool {
    let before_ok = text[..start_byte].chars().rev().take(2).collect::<Vec<_>>();
    let after_ok = text[end_byte..].chars().take(2).collect::<Vec<_>>();
    before_ok.len() == 2
        && after_ok.len() == 2
        && before_ok.iter().all(|c| !c.is_whitespace())
        && after_ok.iter().all(|c| !c.is_whitespace())
}

fn has_x_collab_sep(text: &str) -> bool {
    X_SEP_CAND_RE
        .find_iter(text)
        .any(|m| is_valid_x_collab_bounds(text, m.start(), m.end()))
}

fn split_x_collab_spans(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut last = 0;
    for m in X_SEP_CAND_RE.find_iter(text) {
        if is_valid_x_collab_bounds(text, m.start(), m.end()) {
            out.push(text[last..m.start()].to_owned());
            last = m.end();
        }
    }
    out.push(text[last..].to_owned());
    out
}

fn strip_prod_tail(text: &str) -> String {
    for m in PROD_TAIL_PREFIX_RE.find_iter(text) {
        let rest = &text[m.end()..];
        let starts_non_ws = rest.chars().next().is_some_and(|c| !c.is_whitespace());
        if starts_non_ws && !TYPE_BEAT_RE.is_match(rest) {
            return text[..m.start()].to_owned();
        }
    }
    text.to_owned()
}

fn split_artist_parts_raw(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for seg in split_x_collab_spans(text) {
        for part in ARTIST_SPLIT_BASE_RE.split(&seg) {
            out.push(part.to_owned());
        }
    }
    out
}

/// Pull featured collaborators out of a title before stripping the clause.
pub fn extract_featured_artists(title: &str) -> (String, Vec<String>) {
    let mut out = normalize_text(title);
    let mut featured: Vec<String> = Vec::new();

    let replaced = FEAT_PAREN_RE.replace_all(&out, |caps: &regex::Captures<'_>| {
        let raw = &caps[1];
        for part in split_artists_strict(raw) {
            if !part.is_empty() && !featured.contains(&part) {
                featured.push(part);
            }
        }
        " "
    });
    out = replaced.into_owned();

    if !out.contains(" (")
        && !out.contains(" [")
        && let Some(m) = FEAT_INLINE_RE.find(&out)
    {
        let raw_inline = FEAT_INLINE_PREFIX_RE.replace(m.as_str(), "");
        for part in split_artists_strict(&raw_inline) {
            if !part.is_empty() && !featured.contains(&part) {
                featured.push(part);
            }
        }
        out = out[..m.start()].to_owned();
    }

    (normalize_text(&out), featured)
}

/// Drop feat-clauses, prod-credits, and explicit/upload noise (dedup identity).
pub fn strip_version_junk(title: &str) -> String {
    let mut out = normalize_text(title);
    out = FEAT_RE.replace_all(&out, " ").into_owned();
    if !out.contains(" (") && !out.contains(" [") {
        out = FEAT_INLINE_RE.replace(&out, "").into_owned();
    }
    for _ in 0..3 {
        let c1 = VERSION_JUNK_RE.replace_all(&out, "");
        let c2 = PROD_PAREN_RE.replace_all(&c1, " ");
        let c3 = strip_prod_tail(&c2);
        let c4 = VERSION_TAIL_RE.replace(&c3, "");
        let stripped = normalize_text(&c4);
        if stripped == out {
            break;
        }
        out = stripped;
    }
    normalize_text(&out)
}

/// `"A feat. B & C"` -> `["A", "B", "C"]`; empty parts dropped, order kept.
pub fn split_artists(text: &str) -> Vec<String> {
    let norm = normalize_text(text);
    if norm.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for part in split_artist_parts_raw(&norm) {
        let p = normalize_text(&part);
        if !p.is_empty() && !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

fn protected_key(text: &str) -> String {
    let folded = fold_homoglyphs(&normalize_text(text)).to_lowercase();
    NON_WORD_RE.replace_all(&folded, "").into_owned()
}

pub fn is_protected_compound_artist(text: Option<&str>) -> bool {
    let key = protected_key(text.unwrap_or(""));
    !key.is_empty() && NO_SPLIT_ARTIST_KEYS.contains(&key.as_str())
}

pub fn is_unambiguous_collab(text: Option<&str>, parts: Option<&[String]>) -> bool {
    let raw = normalize_text(text.unwrap_or(""));
    if raw.is_empty() || is_protected_compound_artist(Some(&raw)) {
        return false;
    }
    let owned;
    let split_parts: &[String] = match parts {
        Some(p) => p,
        None => {
            owned = split_artists_strict(&raw);
            &owned
        }
    };
    if split_parts.len() <= 1 {
        return false;
    }
    if HAS_FEAT_MARKER_RE.is_match(&raw) || has_x_collab_sep(&raw) {
        return true;
    }
    raw.contains(',')
        && !raw.contains('&')
        && !COMMA_EPITHET_RE.is_match(&raw)
        && split_parts.len() >= 3
}

pub fn can_split_comma_collab(text: Option<&str>, parts: &[String], existing_count: usize) -> bool {
    let raw = normalize_text(text.unwrap_or(""));
    if raw.is_empty() || !raw.contains(',') || raw.contains('&') {
        return false;
    }
    if is_protected_compound_artist(Some(&raw)) || COMMA_EPITHET_RE.is_match(&raw) {
        return false;
    }
    parts.len() >= 3 || existing_count >= 1
}

/// `"A feat. B & C"` -> `["A","B","C"]`; protected bands stay whole.
pub fn split_artists_strict(text: &str) -> Vec<String> {
    let norm = normalize_text(text);
    if norm.is_empty() {
        return Vec::new();
    }
    if is_protected_compound_artist(Some(&norm)) {
        return vec![norm];
    }
    let mut out = Vec::new();
    for part in split_artist_parts_raw(&norm) {
        let p = normalize_text(&part);
        if !p.is_empty() && !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

pub fn split_connector_artists(text: Option<&str>) -> Vec<String> {
    let raw = normalize_text(text.unwrap_or(""));
    if raw.is_empty() {
        return Vec::new();
    }
    let parts = split_artists_strict(&raw);
    if parts.len() <= 1 {
        return vec![raw];
    }
    if is_unambiguous_collab(Some(&raw), Some(&parts)) {
        return parts;
    }
    if raw.contains(',')
        && !raw.contains('&')
        && !COMMA_EPITHET_RE.is_match(&raw)
        && parts.iter().all(|p| p.chars().count() >= 2)
    {
        return parts;
    }
    vec![raw]
}

pub fn flatten_artist_names(artists: &[String], loose: bool) -> Vec<String> {
    let mut out = Vec::new();
    for a in artists {
        let parts = if loose {
            split_artists(a)
        } else {
            split_artists_strict(a)
        };
        for part in parts {
            if !out.contains(&part) {
                out.push(part);
            }
        }
    }
    out
}

pub fn dedup_artist_key(text: &str) -> String {
    let mut joined = fold_homoglyphs(&normalize_text(text));
    joined = FEAT_RE.replace_all(&joined, " ").into_owned();
    joined = FEAT_INLINE_RE.replace(&joined, "").into_owned();
    joined = strip_accents_and_fold(&joined);
    let lowered = joined.to_lowercase();
    let cleaned = NON_WORD_SPACE_RE.replace_all(&lowered, " ");
    collapse_spaces(&cleaned).trim().to_owned()
}

/// Space-stripped artist identity matching SQL `public.artist_norm_imm(name)`.
pub fn compact_artist_key(text: &str) -> String {
    let norm = normalize_text(text);
    let cleaned = ARTIST_PROFILE_NOISE_RE.replace(&norm, "");
    dedup_artist_key(&cleaned).replace(' ', "")
}

fn ru_translit_str(c: char) -> Option<&'static str> {
    match c {
        'а' => Some("a"),
        'б' => Some("b"),
        'в' => Some("v"),
        'г' => Some("g"),
        'д' => Some("d"),
        'е' => Some("e"),
        'ё' => Some("e"),
        'ж' => Some("zh"),
        'з' => Some("z"),
        'и' => Some("i"),
        'й' => Some("i"),
        'к' => Some("k"),
        'л' => Some("l"),
        'м' => Some("m"),
        'н' => Some("n"),
        'о' => Some("o"),
        'п' => Some("p"),
        'р' => Some("r"),
        'с' => Some("s"),
        'т' => Some("t"),
        'у' => Some("u"),
        'ф' => Some("f"),
        'х' => Some("h"),
        'ц' => Some("ts"),
        'ч' => Some("ch"),
        'ш' => Some("sh"),
        'щ' => Some("shch"),
        'ъ' => Some(""),
        'ы' => Some("y"),
        'ь' => Some(""),
        'э' => Some("e"),
        'ю' => Some("yu"),
        'я' => Some("ya"),
        _ => None,
    }
}

pub fn translit_ru_to_lat(text: &str) -> String {
    let folded = strip_accents_and_fold(&normalize_text(text)).to_lowercase();
    let mut out = String::with_capacity(folded.len());
    for ch in folded.chars() {
        if let Some(rep) = ru_translit_str(ch) {
            out.push_str(rep);
        } else if ch.is_ascii_lowercase() || ch.is_alphanumeric() || ch.is_whitespace() {
            out.push(ch);
        } else {
            out.push(' ');
        }
    }
    collapse_spaces(&out).trim().to_owned()
}

fn phonetic_translit_skeleton(text: &str) -> String {
    let mut lat = translit_ru_to_lat(text).replace(' ', "");
    lat = X_RUN_RE.replace_all(&lat, "ks").into_owned();
    lat = lat
        .replace("shch", "sch")
        .replace("kh", "h")
        .replace("yu", "iu")
        .replace("ya", "ia")
        .replace('y', "i");
    if lat.chars().count() >= 7 && lat.ends_with('e') {
        lat.pop();
    }
    let mut deduped = String::with_capacity(lat.len());
    let mut prev: Option<char> = None;
    for ch in lat.chars() {
        if prev != Some(ch) {
            deduped.push(ch);
            prev = Some(ch);
        }
    }
    deduped
}

pub fn artist_identity_keys(text: &str, allow_translit: bool) -> BTreeSet<String> {
    let norm = normalize_text(text);
    let raw = ARTIST_PROFILE_NOISE_RE.replace(&norm, "");
    if raw.is_empty() {
        return BTreeSet::new();
    }
    let mut keys = BTreeSet::new();
    let base = compact_artist_key(&raw);
    if !base.is_empty() {
        keys.insert(base.clone());
    }
    let has_cyr = CYRILLIC_RE.is_match(&raw);
    let has_lat = LATIN_RE.is_match(&raw);
    if has_cyr && has_lat {
        let tlat = translit_ru_to_lat(&raw).replace(' ', "");
        if !tlat.is_empty() {
            keys.insert(format!("tr:{tlat}"));
            keys.insert(format!("ph:{}", phonetic_translit_skeleton(&raw)));
        }
    }
    if allow_translit && base.chars().count() >= 4 {
        let tlat = translit_ru_to_lat(&raw).replace(' ', "");
        if tlat.chars().count() >= 4 {
            keys.insert(format!("tr:{tlat}"));
        }
        let skel = phonetic_translit_skeleton(&raw);
        if skel.chars().count() >= 6 {
            keys.insert(format!("ph:{skel}"));
        }
    }
    keys
}

pub fn safe_translit_artist_keys(text: &str) -> BTreeSet<String> {
    let norm = normalize_text(text);
    let raw = ARTIST_PROFILE_NOISE_RE.replace(&norm, "");
    if raw.is_empty() {
        return BTreeSet::new();
    }
    let has_cyr = CYRILLIC_RE.is_match(&raw);
    let has_lat = LATIN_RE.is_match(&raw);
    let tlat_spaced = translit_ru_to_lat(&raw);
    let tlat = tlat_spaced.replace(' ', "");
    if tlat.is_empty() {
        return BTreeSet::new();
    }
    let word_count = tlat_spaced.split(' ').filter(|w| !w.is_empty()).count();
    let tlat_len = tlat.chars().count();
    let is_safe = (has_cyr && has_lat) || (word_count >= 2 && tlat_len >= 6) || tlat_len >= 7;
    if !is_safe {
        return BTreeSet::new();
    }
    let mut keys = BTreeSet::new();
    keys.insert(format!("tr:{tlat}"));
    let skel = phonetic_translit_skeleton(&raw);
    if skel.chars().count() >= 7 || (has_cyr && has_lat && !skel.is_empty()) {
        keys.insert(format!("ph:{skel}"));
    }
    keys
}

pub fn strict_translit_artist_keys(text: &str) -> BTreeSet<String> {
    safe_translit_artist_keys(text)
        .into_iter()
        .filter(|k| k.starts_with("tr:"))
        .collect()
}

pub fn strict_artist_keys(text: Option<&str>) -> Vec<String> {
    let raw = text.unwrap_or("");
    let mut keys = Vec::new();
    for k in [dedup_artist_key(raw), compact_artist_key(raw)]
        .into_iter()
        .chain(strict_translit_artist_keys(raw))
    {
        if !k.is_empty() && !keys.contains(&k) {
            keys.push(k);
        }
    }
    keys
}

pub fn canonical_artist_match_key(text: Option<&str>) -> String {
    let raw = normalize_text(text.unwrap_or(""));
    if raw.is_empty() {
        return String::new();
    }
    let tr_keys = strict_translit_artist_keys(&raw);
    if let Some(first) = tr_keys.into_iter().next() {
        return first;
    }
    let compact = compact_artist_key(&raw);
    if !compact.is_empty() {
        compact
    } else {
        dedup_artist_key(&raw)
    }
}

fn is_all_upper(text: &str) -> bool {
    let mut has_alpha = false;
    for ch in text.chars().filter(|c| c.is_alphabetic()) {
        has_alpha = true;
        if !ch.is_uppercase() {
            return false;
        }
    }
    has_alpha
}

fn is_all_lower(text: &str) -> bool {
    let mut has_alpha = false;
    for ch in text.chars().filter(|c| c.is_alphabetic()) {
        has_alpha = true;
        if !ch.is_lowercase() {
            return false;
        }
    }
    has_alpha
}

fn has_mixed_case(text: &str) -> bool {
    let has_up = text.chars().any(|c| c.is_alphabetic() && c.is_uppercase());
    let has_lo = text.chars().any(|c| c.is_alphabetic() && c.is_lowercase());
    has_up && has_lo
}

pub fn artist_name_quality_rank(name: &str) -> (u8, u8, usize) {
    let clean = normalize_text(name);
    let has_cyr = u8::from(CYRILLIC_RE.is_match(&clean));
    let case_rank = if has_mixed_case(&clean) {
        2
    } else if is_all_lower(&clean) || is_all_upper(&clean) {
        0
    } else {
        1
    };
    (has_cyr, case_rank, clean.chars().count())
}

pub fn pick_better_artist_name(candidates: &[String]) -> Option<String> {
    candidates
        .iter()
        .map(|c| normalize_text(c))
        .filter(|c| !c.is_empty())
        .max_by_key(|c| artist_name_quality_rank(c))
}

pub fn should_prefer_artist_name(current: Option<&str>, candidate: Option<&str>) -> bool {
    let cur = normalize_text(current.unwrap_or(""));
    let cand = normalize_text(candidate.unwrap_or(""));
    if cand.is_empty() {
        return false;
    }
    if cur.is_empty() {
        return true;
    }
    let cur_cyr = CYRILLIC_RE.is_match(&cur);
    let cand_cyr = CYRILLIC_RE.is_match(&cand);
    if cur_cyr && !cand_cyr {
        return false;
    }
    if cand_cyr && !cur_cyr {
        return true;
    }
    if has_mixed_case(&cur) && (is_all_upper(&cand) || is_all_lower(&cand)) {
        return false;
    }
    if (is_all_upper(&cur) || is_all_lower(&cur)) && has_mixed_case(&cand) {
        return true;
    }
    false
}

pub fn artists_compatible(artists_a: &[String], artists_b: &[String], allow_subset: bool) -> bool {
    let flat_a = flatten_artist_names(artists_a, true);
    let flat_b = flatten_artist_names(artists_b, true);
    if flat_a.is_empty() && flat_b.is_empty() {
        return true;
    }
    if flat_a.is_empty() || flat_b.is_empty() {
        return false;
    }
    let sets_a: Vec<BTreeSet<String>> = flat_a
        .iter()
        .map(|a| artist_identity_keys(a, true))
        .filter(|s| !s.is_empty())
        .collect();
    let sets_b: Vec<BTreeSet<String>> = flat_b
        .iter()
        .map(|b| artist_identity_keys(b, true))
        .filter(|s| !s.is_empty())
        .collect();
    if sets_a.is_empty() || sets_b.is_empty() {
        return false;
    }
    if !sets_a[0].is_disjoint(&sets_b[0]) {
        return true;
    }
    if allow_subset {
        let (smaller, larger) = if sets_a.len() <= sets_b.len() {
            (&sets_a, &sets_b)
        } else {
            (&sets_b, &sets_a)
        };
        smaller
            .iter()
            .all(|sa| larger.iter().any(|sb| !sa.is_disjoint(sb)))
    } else {
        sets_a.len() == sets_b.len()
            && sets_a
                .iter()
                .all(|sa| sets_b.iter().any(|sb| !sa.is_disjoint(sb)))
    }
}

pub fn split_uploader_title(title: &str) -> Option<(String, String)> {
    let text = normalize_text(title);
    let caps = UPLOADER_DASH_RE.captures(&text)?;
    let left = caps[1].trim();
    let right = caps[2].trim();
    if left.is_empty() || right.is_empty() || NON_TITLE_DASH_RIGHT_RE.is_match(right) {
        return None;
    }
    Some((left.to_owned(), right.to_owned()))
}

pub fn dedup_title_key(text: &str) -> String {
    let mut cleaned = fold_homoglyphs(&strip_version_junk(text));
    cleaned = SLOWED_REVERB_RE
        .replace_all(&cleaned, "slowed reverb")
        .into_owned();
    cleaned = SPED_UP_RE.replace_all(&cleaned, "sped up").into_owned();
    cleaned = RMX_WORD_RE.replace_all(&cleaned, "remix").into_owned();
    cleaned = strip_accents_and_fold(&cleaned);
    let lowered = cleaned.to_lowercase();
    let no_punct = NON_WORD_SPACE_RE.replace_all(&lowered, " ");
    let result = collapse_spaces(&no_punct).trim().to_owned();
    if result.is_empty() {
        text.trim().to_lowercase()
    } else {
        result
    }
}

pub fn derive_album_type(
    title: Option<&str>,
    track_count: Option<i32>,
    explicit: Option<&str>,
) -> &'static str {
    if let Some(exp) = explicit {
        match exp.trim().to_ascii_lowercase().as_str() {
            "single" => return "single",
            "ep" => return "ep",
            "album" => return "album",
            "compilation" | "compile" => return "compilation",
            "live" => return "live",
            _ => {}
        }
    }
    if let Some(t) = title
        && ALBUM_TYPE_HINT_RE.is_match(t)
    {
        return if ALBUM_EP_HINT_RE.is_match(t) {
            "ep"
        } else {
            "single"
        };
    }
    if let Some(tc) = track_count {
        if tc <= 2 {
            return "single";
        }
        if tc <= 6 {
            return "ep";
        }
        return "album";
    }
    "album"
}

pub fn album_title_key(title: Option<&str>) -> String {
    let mut out = strip_version_junk(title.unwrap_or(""));
    out = SOUNDTRACK_PARENS_RE.replace_all(&out, "").into_owned();
    out = ALBUM_EDITION_PARENS_RE.replace_all(&out, "").into_owned();
    for _ in 0..2 {
        let s1 = normalize_text(&RELEASE_TAIL_RE.replace(&out, ""));
        let s2 = normalize_text(&ALBUM_EDITION_PARENS_RE.replace_all(&s1, ""));
        if s2 == out {
            break;
        }
        out = s2;
    }
    dedup_title_key(&out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_all_python_golden_normalize_vectors() {
        #[allow(clippy::type_complexity)]
        let cases: &[(&str, &str, &str, &str, &str, &str, &[&str], &[&str])] = &[
            (
                "Тёмный Принц",
                "temhыипpиhц",
                "temhыи пpиhц",
                "temhыи пpиhц",
                "tr:temnyiprints",
                "Тёмный Принц",
                &[],
                &["Тёмный Принц"],
            ),
            (
                "Мashа Hima",
                "mashahima",
                "masha hima",
                "masha hima",
                "tr:mashahima",
                "Мashа Hima",
                &[],
                &["Мashа Hima"],
            ),
            (
                "Майор Гром",
                "maиopгpom",
                "maиop гpom",
                "maиop гpom",
                "tr:maiorgrom",
                "Майор Гром",
                &[],
                &["Майор Гром"],
            ),
            (
                "Beyoncé",
                "beyonce",
                "beyonce",
                "beyonce",
                "tr:beyonce",
                "Beyoncé",
                &[],
                &["Beyoncé"],
            ),
            (
                "100 gecs",
                "100gecs",
                "100 gecs",
                "100 gecs",
                "tr:100gecs",
                "100 gecs",
                &[],
                &["100 gecs"],
            ),
            (
                "MONSTA X",
                "monstax",
                "monsta x",
                "monsta x",
                "tr:monstax",
                "MONSTA X",
                &[],
                &["MONSTA X"],
            ),
            (
                "TOMORROW X TOGETHER",
                "tomorrowxtogether",
                "tomorrow x together",
                "tomorrow x together",
                "tr:tomorrowxtogether",
                "TOMORROW X TOGETHER",
                &[],
                &["TOMORROW X TOGETHER"],
            ),
            (
                "Tyler, The Creator",
                "tylerthecreator",
                "tyler the creator",
                "tyler the creator",
                "tr:tylerthecreator",
                "Tyler, The Creator",
                &[],
                &["Tyler, The Creator"],
            ),
            (
                "B O X B O X",
                "boxbox",
                "b o x b o x",
                "b o x b o x",
                "tr:boxbox",
                "B O X B O X",
                &[],
                &["B O X B O X"],
            ),
            (
                "V $ X V PRiNCE",
                "vxvprince",
                "v x v prince",
                "v x v prince",
                "tr:vxvprince",
                "V $ X V PRiNCE",
                &[],
                &["V $ X V PRiNCE"],
            ),
            (
                "SALUKI & тёмный принц",
                "salukitemhыипpиhц",
                "saluki temhыи пpиhц",
                "saluki temhыи пpиhц",
                "tr:salukitemnyiprints",
                "SALUKI & тёмный принц",
                &[],
                &["SALUKI", "тёмный принц"],
            ),
            (
                "Молчат Дома",
                "moлчatдoma",
                "moлчat дoma",
                "moлчat дoma",
                "tr:molchatdoma",
                "Молчат Дома",
                &[],
                &["Молчат Дома"],
            ),
            (
                "Oxxxymiron",
                "oxxxymiron",
                "oxxxymiron",
                "oxxxymiron",
                "tr:oxxxymiron",
                "Oxxxymiron",
                &[],
                &["Oxxxymiron"],
            ),
            (
                "Скриптонит",
                "ckpипtohиt",
                "ckpипtohиt",
                "ckpипtohиt",
                "tr:skriptonit",
                "Скриптонит",
                &[],
                &["Скриптонит"],
            ),
            (
                "Чиж & Co",
                "чижco",
                "чиж co",
                "чиж co",
                "tr:chizhco",
                "Чиж & Co",
                &[],
                &["Чиж & Co"],
            ),
            (
                "Lil Nas X",
                "lilnasx",
                "lil nas x",
                "lil nas x",
                "tr:lilnasx",
                "Lil Nas X",
                &[],
                &["Lil Nas X"],
            ),
            (
                "Zемфира",
                "zemфиpa",
                "zemфиpa",
                "zemфиpa",
                "tr:zemfira",
                "Zемфира",
                &[],
                &["Zемфира"],
            ),
            ("†", "", "", "†", "", "†", &[], &["†"]),
            (
                "A (feat. B, C) [Official Audio] (Explicit)",
                "aofficialaudioexplicit",
                "a official audio explicit",
                "a",
                "tr:afeatbcofficialaudioexplicit",
                "A [Official Audio] (Explicit)",
                &["B", "C"],
                &["A (", "B", "C) [Official Audio] (Explicit)"],
            ),
            (
                "Track (prod. by Beatmaker) [Clean]",
                "trackprodbybeatmakerclean",
                "track prod by beatmaker clean",
                "track",
                "tr:trackprodbybeatmakerclean",
                "Track (prod. by Beatmaker) [Clean]",
                &[],
                &["Track (prod. by Beatmaker) [Clean]"],
            ),
            (
                "Dark Type Beat prod. by Beats",
                "darktypebeatprodbybeats",
                "dark type beat prod by beats",
                "dark type beat",
                "tr:darktypebeatprodbybeats",
                "Dark Type Beat prod. by Beats",
                &[],
                &["Dark Type Beat prod. by Beats"],
            ),
            (
                "Artist — Song - Radio Edit",
                "artistsongradioedit",
                "artist song radio edit",
                "artist song radio edit",
                "tr:artistsongradioedit",
                "Artist — Song - Radio Edit",
                &[],
                &["Artist — Song - Radio Edit"],
            ),
            (
                "Łódź Øresund Đurić",
                "lodzoresundduric",
                "lodz oresund duric",
                "lodz oresund duric",
                "tr:lodzoresundduric",
                "Łódź Øresund Đurić",
                &[],
                &["Łódź Øresund Đurić"],
            ),
        ];

        for &(input, compact, dedup_a, dedup_t, canon, ext_title, ext_feats, split_s) in cases {
            assert_eq!(
                compact_artist_key(input),
                compact,
                "compact mismatch for {input:?}"
            );
            assert_eq!(
                dedup_artist_key(input),
                dedup_a,
                "dedup_a mismatch for {input:?}"
            );
            assert_eq!(
                dedup_title_key(input),
                dedup_t,
                "dedup_t mismatch for {input:?}"
            );
            assert_eq!(
                canonical_artist_match_key(Some(input)),
                canon,
                "canon mismatch for {input:?}"
            );
            let (got_t, got_f) = extract_featured_artists(input);
            assert_eq!(got_t, ext_title, "extract title mismatch for {input:?}");
            assert_eq!(got_f, ext_feats, "extract feats mismatch for {input:?}");
            assert_eq!(
                split_artists_strict(input),
                split_s,
                "split_strict mismatch for {input:?}"
            );
        }
    }

    #[test]
    fn handles_cover_url_sanitization_and_uploader_dash() {
        let nested = "https://e-cdns-images.dzcdn.net/images/cover/https://avatars.yandex.net/x.jpg/500x500-000000-80-0-0.jpg";
        assert_eq!(
            sanitize_cover_url(Some(nested)).as_deref(),
            Some("https://avatars.yandex.net/x.jpg")
        );
        assert_eq!(
            sanitize_cover_url(Some(
                "https://cdn-images.dzcdn.net/images/cover/placeholder/500x500.jpg"
            )),
            None
        );
        assert_eq!(split_uploader_title("Track - Radio Edit"), None);
        assert_eq!(
            split_uploader_title("Kino — Gruppa Krovi"),
            Some(("Kino".to_owned(), "Gruppa Krovi".to_owned()))
        );
    }

    #[test]
    fn artist_name_quality_and_compatibility() {
        assert!(should_prefer_artist_name(
            Some("Valentin Strykalo"),
            Some("Валентин Стрыкало")
        ));
        assert!(!should_prefer_artist_name(
            Some("Мэйби Бэйби"),
            Some("МЭЙБИ БЭЙБИ")
        ));
        assert!(artists_compatible(
            &["SALUKI & тёмный принц".to_owned()],
            &["SALUKI".to_owned(), "тёмный принц".to_owned()],
            true
        ));
    }
}
