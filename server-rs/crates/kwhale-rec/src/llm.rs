//! Structured prompt -> `QueryPlan` planner (OpenAI-compatible LLM + rich deterministic fallback).
//!
//! Includes Q4 fix #3: `"веёл"` -> `"весё"` in `plan_from_prompt_fallback`.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::sync::{LazyLock, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use kwhale_core::config::Settings;
use kwhale_core::genres::family_set;
use lru::LruCache;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::{PgPool, Row as _};

const PLAN_CACHE_TTL: Duration = Duration::from_secs(3600);
const PLAN_CACHE_MAX: usize = 512;
const VOCAB_CACHE_TTL: Duration = Duration::from_secs(600);

pub fn preset_weights(preset: &str) -> (f64, f64, f64) {
    match preset {
        "morning" => (0.55, 0.30, 0.15),
        "focus" => (0.50, 0.15, 0.35),
        "evening_chill" => (0.45, 0.35, 0.20),
        "party" => (0.60, 0.25, 0.15),
        "night" => (0.50, 0.30, 0.20),
        "drive" => (0.55, 0.30, 0.15),
        _ => (0.65, 0.20, 0.15),
    }
}

pub fn preset_weights_map(preset: &str) -> BTreeMap<String, f64> {
    let (pref, ctx, novelty) = preset_weights(preset);
    let mut m = BTreeMap::new();
    m.insert("pref".to_owned(), pref);
    m.insert("ctx".to_owned(), ctx);
    m.insert("novelty".to_owned(), novelty);
    m
}

#[derive(Debug, Clone, Default)]
pub struct LlmOverrides {
    pub api_key: Option<String>,
    pub endpoint: Option<String>,
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryPlan {
    pub intent: String,
    pub preset: String,
    pub semantic_query: String,
    pub include_genres: Vec<String>,
    pub exclude_genres: Vec<String>,
    pub target_subgenres: Vec<String>,
    pub exclude_subgenres: Vec<String>,
    pub target_moods: Vec<String>,
    pub exclude_moods: Vec<String>,
    pub target_textures: Vec<String>,
    pub exclude_textures: Vec<String>,
    pub target_scenes: Vec<String>,
    pub target_language: Option<String>,
    pub year_min: Option<i32>,
    pub year_max: Option<i32>,
    pub reference_artists: Vec<String>,
    pub exclude_artists: Vec<String>,
    pub audio_target: BTreeMap<String, f64>,
    pub axis_weights: BTreeMap<String, f64>,
    pub hard_bounds: BTreeMap<String, f64>,
    pub taste_blend: f64,
    pub arc: String,
    pub exploration: f64,
    pub size: usize,
    pub weights: BTreeMap<String, f64>,
    pub source: String,
}

impl Default for QueryPlan {
    fn default() -> Self {
        Self {
            intent: "hybrid".to_owned(),
            preset: "default".to_owned(),
            semantic_query: String::new(),
            include_genres: Vec::new(),
            exclude_genres: Vec::new(),
            target_subgenres: Vec::new(),
            exclude_subgenres: Vec::new(),
            target_moods: Vec::new(),
            exclude_moods: Vec::new(),
            target_textures: Vec::new(),
            exclude_textures: Vec::new(),
            target_scenes: Vec::new(),
            target_language: None,
            year_min: None,
            year_max: None,
            reference_artists: Vec::new(),
            exclude_artists: Vec::new(),
            audio_target: BTreeMap::new(),
            axis_weights: BTreeMap::new(),
            hard_bounds: BTreeMap::new(),
            taste_blend: 0.25,
            arc: "wave".to_owned(),
            exploration: 0.15,
            size: 30,
            weights: preset_weights_map("default"),
            source: "fallback".to_owned(),
        }
    }
}

pub fn llm_status(settings: &Settings) -> Value {
    let configured = !settings.deepseek_api_key.trim().is_empty();
    json!({
        "configured": configured,
        "provider": if configured { "deepseek" } else { "fallback" },
        "model": if configured { settings.deepseek_model.as_str() } else { "" },
        "baseUrl": if configured { settings.deepseek_base_url.as_str() } else { "" },
    })
}

pub fn preset_for_prompt(prompt: &str) -> &'static str {
    let low = prompt.to_lowercase();
    const RULES: &[(&str, &[&str])] = &[
        ("morning", &["утро", "утрен", "бодр", "зарядк", "morning"]),
        (
            "focus",
            &[
                "работ",
                "фокус",
                "концентрац",
                "учеб",
                "код",
                "focus",
                "study",
            ],
        ),
        (
            "evening_chill",
            &[
                "вечер",
                "спокой",
                "чилл",
                "расслаб",
                "тих",
                "медитац",
                "chill",
                "evening",
            ],
        ),
        (
            "party",
            &["вечеринк", "танц", "клуб", "party", "движ", "тусов"],
        ),
        ("night", &["ноч", "сон", "засып", "ночн", "night"]),
        (
            "drive",
            &[
                "дорог",
                "машин",
                "рул",
                "трасс",
                "поездк",
                "путешеств",
                "drive",
                "road",
                "car",
                "commute",
            ],
        ),
    ];
    for &(preset, kws) in RULES {
        if kws.iter().any(|k| low.contains(k)) {
            return preset;
        }
    }
    "default"
}

pub fn plan_for_mood(preset: &str) -> QueryPlan {
    let mut p = QueryPlan {
        intent: "mood".to_owned(),
        preset: preset.to_owned(),
        weights: preset_weights_map(preset),
        source: "mood".to_owned(),
        ..Default::default()
    };
    match preset {
        "morning" => {
            p.semantic_query =
                "бодрое светлое утро, свежая позитивная музыка, тёплый инди-поп, лёгкий грув, uplifting bright fresh morning".to_owned();
            p.target_moods = vec!["uplifting", "bright", "warm", "happy", "energetic"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.exclude_moods = vec!["dark", "sad", "aggressive"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.target_scenes = vec!["morning", "walk"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.audio_target.extend([
                ("energy".to_owned(), 0.62),
                ("valence".to_owned(), 0.68),
                ("bpm".to_owned(), 114.0),
                ("danceability".to_owned(), 0.58),
            ]);
            p.axis_weights.extend([
                ("energy".to_owned(), 0.75),
                ("valence".to_owned(), 0.85),
                ("bpm".to_owned(), 0.45),
                ("danceability".to_owned(), 0.50),
            ]);
            p.hard_bounds.extend([
                ("energy_min".to_owned(), 0.38),
                ("valence_min".to_owned(), 0.42),
            ]);
            p.taste_blend = 0.40;
            p.arc = "build_up".to_owned();
        }
        "focus" => {
            p.semantic_query =
                "спокойная ровная музыка для фокуса, работы и концентрации, мягкий эмбиент, инструментал, focus study ambient".to_owned();
            p.target_moods = vec!["calm", "chill", "atmospheric", "warm"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.exclude_moods = vec!["aggressive", "intense"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.target_scenes = vec!["focus", "study", "work"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.audio_target.extend([
                ("energy".to_owned(), 0.36),
                ("bpm".to_owned(), 94.0),
                ("acousticness".to_owned(), 0.45),
            ]);
            p.axis_weights.extend([
                ("energy".to_owned(), 0.85),
                ("bpm".to_owned(), 0.45),
                ("acousticness".to_owned(), 0.35),
            ]);
            p.hard_bounds.extend([
                ("energy_max".to_owned(), 0.62),
                ("bpm_max".to_owned(), 126.0),
            ]);
            p.taste_blend = 0.35;
            p.arc = "steady".to_owned();
        }
        "evening_chill" => {
            p.semantic_query =
                "расслабленный вечерний чилл, тёплая атмосферная музыка, мягкий вокал, закат, chill evening dreamy warm".to_owned();
            p.target_moods = vec!["chill", "calm", "warm", "dreamy", "atmospheric"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.exclude_moods = vec!["aggressive", "intense"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.target_scenes = vec!["evening", "sunset", "relax"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.audio_target.extend([
                ("energy".to_owned(), 0.38),
                ("valence".to_owned(), 0.46),
                ("bpm".to_owned(), 92.0),
            ]);
            p.axis_weights
                .extend([("energy".to_owned(), 0.85), ("bpm".to_owned(), 0.45)]);
            p.hard_bounds.insert("energy_max".to_owned(), 0.64);
            p.taste_blend = 0.45;
            p.arc = "wind_down".to_owned();
        }
        "party" => {
            p.semantic_query =
                "энергичная танцевальная вечеринка, драйв, высокий грув, клуб, dance party upbeat energetic".to_owned();
            p.target_moods = vec!["energetic", "uplifting", "happy"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.exclude_moods = vec!["sad", "calm"].into_iter().map(str::to_owned).collect();
            p.target_scenes = vec!["party", "club", "workout"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.audio_target.extend([
                ("energy".to_owned(), 0.80),
                ("danceability".to_owned(), 0.72),
                ("bpm".to_owned(), 126.0),
            ]);
            p.axis_weights.extend([
                ("energy".to_owned(), 0.90),
                ("danceability".to_owned(), 0.70),
                ("bpm".to_owned(), 0.55),
            ]);
            p.hard_bounds.extend([
                ("energy_min".to_owned(), 0.55),
                ("bpm_min".to_owned(), 102.0),
            ]);
            p.taste_blend = 0.45;
            p.arc = "build_up".to_owned();
        }
        "night" => {
            p.semantic_query =
                "глубокая ночная атмосфера, тёмный мягкий звук, ночная дорога, late night nocturnal dark ambient".to_owned();
            p.target_moods = vec!["nocturnal", "atmospheric", "dark", "chill", "dreamy"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.target_scenes = vec!["late_night", "night_drive"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.audio_target.extend([
                ("energy".to_owned(), 0.40),
                ("valence".to_owned(), 0.34),
                ("bpm".to_owned(), 96.0),
            ]);
            p.axis_weights
                .extend([("energy".to_owned(), 0.70), ("valence".to_owned(), 0.55)]);
            p.hard_bounds.insert("energy_max".to_owned(), 0.68);
            p.taste_blend = 0.45;
            p.arc = "wind_down".to_owned();
        }
        "drive" => {
            p.semantic_query =
                "музыка в дорогу, ночная трасса, поездка за рулём, уверенный ровный ритм, инди-рок, синтвейв, мелодичный драйв, road trip driving commute steady groove".to_owned();
            p.target_moods = vec!["energetic", "uplifting", "atmospheric", "warm", "nostalgic"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.exclude_moods = vec!["sleepy", "ambient", "harsh"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.target_scenes = vec!["drive", "road", "walk", "commute"]
                .into_iter()
                .map(str::to_owned)
                .collect();
            p.audio_target.extend([
                ("energy".to_owned(), 0.68),
                ("bpm".to_owned(), 118.0),
                ("danceability".to_owned(), 0.60),
                ("valence".to_owned(), 0.55),
            ]);
            p.axis_weights.extend([
                ("energy".to_owned(), 0.80),
                ("bpm".to_owned(), 0.60),
                ("danceability".to_owned(), 0.45),
                ("valence".to_owned(), 0.40),
            ]);
            p.hard_bounds.extend([
                ("energy_min".to_owned(), 0.42),
                ("bpm_min".to_owned(), 92.0),
                ("bpm_max".to_owned(), 152.0),
            ]);
            p.taste_blend = 0.45;
            p.arc = "wave".to_owned();
        }
        _ => {}
    }
    p
}

fn ref_artist_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:как|похоже на|в духе)\s+([a-zа-яё0-9 .\-&]{2,35})")
            .expect("ref artist regex")
    })
}

fn year_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(19[6-9]\d|20[0-2]\d)\b").expect("year regex"))
}

fn explicit_genre_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:жанр[а-я]*|в стиле|genre)\s*[:\-]?\s*([a-zа-яё\- ]{2,30})")
            .expect("explicit genre regex")
    })
}

fn excl_split_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\s+(?:и|and)\s+").expect("excl split regex"))
}

/// Extract «без / кроме / without / no <X>» clauses without regex lookarounds.
fn extract_exclusions(text: &str) -> (String, Vec<String>, Vec<String>, Vec<String>, Vec<String>) {
    let mut exc_genres = BTreeSet::new();
    let mut exc_subgenres = Vec::new();
    let mut exc_moods = Vec::new();
    let mut exc_artists = Vec::new();

    let mut positive_parts = Vec::new();
    let mut chunks = Vec::new();

    // Split on punctuation first so exclusions end at clause boundaries cleanly.
    for seg in text.split([',', ';', '.', '!', '?', '\n']) {
        let low = seg.to_lowercase();
        let markers = ["без ", "кроме ", "without ", "no "];
        let mut found: Option<(usize, usize)> = None;
        for marker in markers {
            if let Some(pos) = low.find(marker) {
                let before_ok = low[..pos]
                    .chars()
                    .next_back()
                    .is_none_or(|c| c.is_whitespace());
                if before_ok && found.is_none_or(|(p, _)| pos < p) {
                    found = Some((pos, pos + marker.len()));
                }
            }
        }
        if let Some((start, body_start)) = found {
            let before = seg[..start].trim();
            if !before.is_empty() {
                positive_parts.push(before.to_owned());
            }
            let tail = &seg[body_start..];
            // Stop exclusion tail at preposition boundaries like " на ", " для ", " под ", " как ".
            let tail_low = tail.to_lowercase();
            let mut end_idx = tail.len();
            for stop in [
                " на ",
                " для ",
                " под ",
                " по ",
                " из ",
                " как ",
                " в духе ",
                " в стиле ",
                " похоже ",
            ] {
                if let Some(p) = tail_low.find(stop) {
                    end_idx = end_idx.min(p);
                }
            }
            let chunk = tail[..end_idx].trim();
            if !chunk.is_empty() {
                chunks.push(chunk.to_owned());
            }
            let after = tail[end_idx..].trim();
            if !after.is_empty() {
                positive_parts.push(after.to_owned());
            }
        } else {
            let s = seg.trim();
            if !s.is_empty() {
                positive_parts.push(s.to_owned());
            }
        }
    }

    for chunk in chunks {
        for sub in excl_split_re().split(&chunk) {
            let low = sub.trim().to_lowercase();
            if low.is_empty() {
                continue;
            }
            let fams = family_set(std::slice::from_ref(&low));
            if !fams.is_empty() {
                let has_rap = fams.contains("rap");
                for f in fams {
                    exc_genres.insert(f);
                }
                if has_rap {
                    for s in ["rap", "russian_rap", "trap", "drill", "phonk"] {
                        exc_subgenres.push(s.to_owned());
                    }
                }
                continue;
            }
            if ["агресс", "жест", "жёст"].iter().any(|w| low.contains(w)) {
                exc_moods.push("aggressive".to_owned());
                exc_moods.push("intense".to_owned());
            } else if ["груст", "меланх", "печал"].iter().any(|w| low.contains(w)) {
                exc_moods.push("sad".to_owned());
                exc_moods.push("melancholic".to_owned());
            } else if ["слов", "вокал", "текст", "lyric", "vocal"]
                .iter()
                .any(|w| low.contains(w))
            {
                exc_moods.push("vocal_heavy".to_owned());
            } else {
                exc_artists.push(low);
            }
        }
    }

    (
        positive_parts.join(" "),
        exc_genres.into_iter().collect(),
        exc_subgenres,
        exc_moods,
        exc_artists,
    )
}

fn push_unique(vec: &mut Vec<String>, item: &str) {
    if !vec.iter().any(|x| x == item) {
        vec.push(item.to_owned());
    }
}

/// Deterministic `QueryPlan` builder used when LLM is unconfigured or fails.
pub fn plan_from_prompt_fallback(prompt: &str) -> QueryPlan {
    let raw_text = prompt.trim();
    let text = raw_text.to_lowercase();
    let preset = preset_for_prompt(&text);
    let (positive_text, mut exc_genres, exc_subgenres, exc_moods, exc_artists) =
        extract_exclusions(&text);

    let target_language = if ["без слов", "без вокал", "without lyrics", "no vocals"]
        .iter()
        .any(|p| text.contains(p))
    {
        Some("instrumental".to_owned())
    } else if ["русск", "russian", "русс", "ru "]
        .iter()
        .any(|w| positive_text.contains(w))
    {
        Some("ru".to_owned())
    } else if ["англ", "english", "зарубеж", "иностран"]
        .iter()
        .any(|w| positive_text.contains(w))
    {
        Some("en".to_owned())
    } else if ["инструментал", "instrumental"]
        .iter()
        .any(|w| positive_text.contains(w))
    {
        Some("instrumental".to_owned())
    } else {
        None
    };

    let mut inc_genres = BTreeSet::new();
    let mut subgenres = Vec::new();
    let mut moods = Vec::new();
    let mut textures = Vec::new();
    let mut scenes = Vec::new();
    let mut audio_target = BTreeMap::new();
    let mut axis_weights = BTreeMap::new();
    let mut hard_bounds = BTreeMap::new();
    let mut ref_artists = Vec::new();
    let mut arc = "wave".to_owned();

    for cap in ref_artist_re().captures_iter(&positive_text) {
        if let Some(m) = cap.get(1) {
            let cand = m.as_str().trim();
            if !cand.is_empty() && family_set(&[cand.to_owned()]).is_empty() {
                push_unique(&mut ref_artists, cand);
            }
        }
    }

    let (year_min, year_max) = year_re()
        .captures(&positive_text)
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<i32>().ok())
        .map_or((None, None), |y| (Some(y - 2), Some(y + 2)));

    let has_rap = ["рэп", "rap", "хип-хоп", "хип хоп", "hip-hop", "hiphop"]
        .iter()
        .any(|w| positive_text.contains(w));
    let has_jazz = ["джаз", "jazz"].iter().any(|w| positive_text.contains(w));
    let has_acoustic = ["акуст", "acoustic", "гитар", "guitar", "unplugged"]
        .iter()
        .any(|w| positive_text.contains(w));
    let has_phonk = ["фонк", "phonk"].iter().any(|w| positive_text.contains(w));

    if has_rap
        && has_jazz
        && ["сэмпл", "sample", "инструмент"]
            .iter()
            .any(|w| positive_text.contains(w))
    {
        inc_genres.insert("rap".to_owned());
        for s in ["jazz_rap", "boom_bap", "chillhop"] {
            push_unique(&mut subgenres, s);
        }
        for t in ["jazz_samples", "saxophone", "piano", "vinyl"] {
            push_unique(&mut textures, t);
        }
        audio_target.insert("acousticness".to_owned(), 0.50);
        axis_weights.insert("acousticness".to_owned(), 0.50);
    } else if has_rap && has_acoustic {
        inc_genres.insert("rap".to_owned());
        for s in ["acoustic_rap", "melodic_rap"] {
            push_unique(&mut subgenres, s);
        }
        for t in ["acoustic_guitar", "acoustic"] {
            push_unique(&mut textures, t);
        }
        audio_target.insert("acousticness".to_owned(), 0.78);
        audio_target.insert("energy".to_owned(), 0.44);
        axis_weights.insert("acousticness".to_owned(), 0.85);
        axis_weights.insert("energy".to_owned(), 0.60);
        hard_bounds.insert("energy_max".to_owned(), 0.72);
    } else if has_phonk {
        inc_genres.insert("rap".to_owned());
        for s in ["phonk", "dark_phonk"] {
            push_unique(&mut subgenres, s);
        }
        for t in ["heavy_bass", "808_bass", "distorted", "lo_fi"] {
            push_unique(&mut textures, t);
        }
        for m in ["dark", "nocturnal", "intense"] {
            push_unique(&mut moods, m);
        }
        audio_target.insert("energy".to_owned(), 0.78);
        audio_target.insert("valence".to_owned(), 0.28);
        audio_target.insert("bpm".to_owned(), 130.0);
        axis_weights.insert("energy".to_owned(), 0.75);
        axis_weights.insert("valence".to_owned(), 0.60);
        axis_weights.insert("bpm".to_owned(), 0.45);
    } else {
        let explicit: Vec<String> = explicit_genre_re()
            .captures_iter(&positive_text)
            .filter_map(|c| c.get(1).map(|m| m.as_str().trim().to_owned()))
            .collect();
        let fams = if !explicit.is_empty() {
            family_set(&explicit)
        } else {
            family_set(std::slice::from_ref(&positive_text))
        };
        for f in fams {
            inc_genres.insert(f);
        }
        if has_acoustic {
            push_unique(&mut textures, "acoustic_guitar");
            push_unique(&mut textures, "acoustic");
            push_unique(&mut moods, "warm");
            push_unique(&mut moods, "tender");
            audio_target.insert("acousticness".to_owned(), 0.84);
            axis_weights.insert("acousticness".to_owned(), 0.85);
            if !has_rap && !inc_genres.contains("rap") {
                push_unique(&mut exc_genres, "rap");
            }
        }
        if has_jazz {
            inc_genres.insert("jazz".to_owned());
            for s in ["jazz", "nu_jazz", "jazz_rap"] {
                push_unique(&mut subgenres, s);
            }
            for t in ["jazz_samples", "piano", "saxophone"] {
                push_unique(&mut textures, t);
            }
        }
    }

    if [
        "жёстк",
        "жестк",
        "агрессив",
        "тяжел",
        "тяжёл",
        "злой",
        "разрыв",
        "hard",
        "aggressive",
    ]
    .iter()
    .any(|w| positive_text.contains(w))
    {
        for m in ["aggressive", "intense", "dark"] {
            push_unique(&mut moods, m);
        }
        audio_target.insert("energy".to_owned(), 0.85);
        audio_target.insert("valence".to_owned(), 0.30);
        axis_weights.insert("energy".to_owned(), 0.90);
        axis_weights.insert("valence".to_owned(), 0.50);
        hard_bounds.insert("energy_min".to_owned(), 0.55);
        arc = "build_up".to_owned();
    }
    if [
        "спокой",
        "тих",
        "чилл",
        "медитац",
        "сон",
        "нежн",
        "мягк",
        "calm",
        "chill",
        "tender",
    ]
    .iter()
    .any(|w| positive_text.contains(w))
    {
        for m in ["calm", "chill", "tender", "warm"] {
            push_unique(&mut moods, m);
        }
        audio_target.insert("energy".to_owned(), 0.34);
        audio_target.insert("bpm".to_owned(), 90.0);
        axis_weights.insert("energy".to_owned(), 0.90);
        axis_weights.insert("bpm".to_owned(), 0.50);
        hard_bounds.insert("energy_max".to_owned(), 0.60);
        hard_bounds.insert("bpm_max".to_owned(), 122.0);
        arc = "wind_down".to_owned();
    }
    if [
        "энерг",
        "бодр",
        "танц",
        "трениров",
        "бег",
        "зал",
        "party",
        "workout",
    ]
    .iter()
    .any(|w| positive_text.contains(w))
    {
        push_unique(&mut moods, "energetic");
        push_unique(&mut moods, "uplifting");
        push_unique(&mut scenes, "workout");
        push_unique(&mut scenes, "party");
        audio_target.insert("energy".to_owned(), 0.82);
        audio_target.insert("danceability".to_owned(), 0.70);
        audio_target.insert("bpm".to_owned(), 128.0);
        axis_weights.insert("energy".to_owned(), 0.90);
        axis_weights.insert("danceability".to_owned(), 0.65);
        axis_weights.insert("bpm".to_owned(), 0.55);
        hard_bounds.insert("energy_min".to_owned(), 0.60);
        arc = "build_up".to_owned();
    }
    if ["груст", "меланхол", "печал", "sad", "melanch"]
        .iter()
        .any(|w| positive_text.contains(w))
    {
        push_unique(&mut moods, "melancholic");
        push_unique(&mut moods, "sad");
        audio_target.insert("valence".to_owned(), 0.25);
        axis_weights.insert("valence".to_owned(), 0.80);
        hard_bounds.insert("valence_max".to_owned(), 0.50);
    }
    if ["тёмн", "темн", "мрач", "dark"]
        .iter()
        .any(|w| positive_text.contains(w))
    {
        push_unique(&mut moods, "dark");
        push_unique(&mut moods, "nocturnal");
        let cur_v: f64 = audio_target.get("valence").copied().unwrap_or(0.30);
        audio_target.insert("valence".to_owned(), cur_v.min(0.30));
        let cur_w: f64 = axis_weights.get("valence").copied().unwrap_or(0.0);
        axis_weights.insert("valence".to_owned(), cur_w.max(0.70));
        let cur_b: f64 = hard_bounds.get("valence_max").copied().unwrap_or(0.55);
        hard_bounds.insert("valence_max".to_owned(), cur_b.min(0.55));
    }
    // Q4 fix #3: fixed Python typo "веёл" -> "весё".
    if ["весел", "весё", "радост", "позитив", "happy"]
        .iter()
        .any(|w| positive_text.contains(w))
    {
        for m in ["happy", "uplifting", "bright"] {
            push_unique(&mut moods, m);
        }
        audio_target.insert("valence".to_owned(), 0.78);
        axis_weights.insert("valence".to_owned(), 0.85);
        hard_bounds.insert("valence_min".to_owned(), 0.52);
    }
    if ["дожд", "rain"].iter().any(|w| positive_text.contains(w)) {
        push_unique(&mut scenes, "rainy");
        for m in ["atmospheric", "melancholic", "warm"] {
            push_unique(&mut moods, m);
        }
    }
    if ["закат", "sunset"]
        .iter()
        .any(|w| positive_text.contains(w))
    {
        push_unique(&mut scenes, "sunset");
        for m in ["dreamy", "warm", "nostalgic"] {
            push_unique(&mut moods, m);
        }
    }
    if ["трасс", "дорог", "машин", "ехать", "drive"]
        .iter()
        .any(|w| positive_text.contains(w))
    {
        push_unique(&mut scenes, "night_drive");
        push_unique(&mut scenes, "road_trip");
        push_unique(&mut moods, "atmospheric");
    }

    let intent = if !ref_artists.is_empty() {
        "similar_to"
    } else if !inc_genres.is_empty() && moods.is_empty() {
        "genre_style"
    } else if !scenes.is_empty() && moods.is_empty() {
        "activity_scene"
    } else if !moods.is_empty() && inc_genres.is_empty() {
        "mood"
    } else {
        "hybrid"
    };

    let taste_blend = if !inc_genres.is_empty() { 0.15 } else { 0.25 };
    QueryPlan {
        intent: intent.to_owned(),
        preset: preset.to_owned(),
        semantic_query: raw_text.to_owned(),
        include_genres: inc_genres.into_iter().collect(),
        exclude_genres: exc_genres,
        target_subgenres: subgenres,
        exclude_subgenres: exc_subgenres,
        target_moods: moods,
        exclude_moods: exc_moods,
        target_textures: textures,
        exclude_textures: Vec::new(),
        target_scenes: scenes,
        target_language,
        year_min,
        year_max,
        reference_artists: ref_artists,
        exclude_artists: exc_artists,
        audio_target,
        axis_weights,
        hard_bounds,
        taste_blend,
        arc,
        exploration: 0.15,
        size: 30,
        weights: preset_weights_map(preset),
        source: "fallback".to_owned(),
    }
}

fn clamp_f64(val: f64, lo: f64, hi: f64) -> f64 {
    val.clamp(lo, hi)
}

fn arr_strings(val: Option<&Value>, max_n: usize) -> Vec<String> {
    let Some(Value::Array(items)) = val else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        if let Some(s) = item.as_str() {
            let clean = s.trim().to_lowercase();
            if !clean.is_empty() && !out.contains(&clean) {
                out.push(clean);
                if out.len() >= max_n {
                    break;
                }
            }
        }
    }
    out
}

pub fn validate_plan(raw: &Value, fallback_prompt: &str) -> QueryPlan {
    let fb = plan_from_prompt_fallback(fallback_prompt);
    let Some(obj) = raw.as_object() else {
        return fb;
    };
    let intent = obj
        .get("intent")
        .and_then(Value::as_str)
        .filter(|s| {
            matches!(
                *s,
                "personal"
                    | "discovery"
                    | "mood"
                    | "genre_style"
                    | "activity_scene"
                    | "similar_to"
                    | "hybrid"
            )
        })
        .unwrap_or(&fb.intent)
        .to_owned();
    let preset = obj
        .get("preset")
        .and_then(Value::as_str)
        .filter(|s| {
            matches!(
                *s,
                "default" | "morning" | "focus" | "evening_chill" | "party" | "night" | "drive"
            )
        })
        .unwrap_or(&fb.preset)
        .to_owned();
    let arc = obj
        .get("arc")
        .and_then(Value::as_str)
        .filter(|s| matches!(*s, "wave" | "build_up" | "wind_down" | "steady"))
        .unwrap_or(&fb.arc)
        .to_owned();

    let mut audio_target = BTreeMap::new();
    if let Some(Value::Object(m)) = obj.get("audio_target") {
        for (k, (lo, hi)) in [
            ("energy", (0.0, 1.0)),
            ("valence", (0.0, 1.0)),
            ("bpm", (40.0, 220.0)),
            ("danceability", (0.0, 1.0)),
            ("acousticness", (0.0, 1.0)),
            ("instrumentalness", (0.0, 1.0)),
        ] {
            if let Some(v) = m.get(k).and_then(Value::as_f64).filter(|x| x.is_finite()) {
                audio_target.insert(k.to_owned(), clamp_f64(v, lo, hi));
            }
        }
    }
    let mut axis_weights = BTreeMap::new();
    if let Some(Value::Object(m)) = obj.get("axis_weights") {
        for (k, v) in m {
            if let Some(f) = v.as_f64().filter(|x| x.is_finite()) {
                axis_weights.insert(k.clone(), clamp_f64(f, 0.0, 1.0));
            }
        }
    }
    let mut hard_bounds = BTreeMap::new();
    if let Some(Value::Object(m)) = obj.get("hard_bounds") {
        for (k, (lo, hi)) in [
            ("energy_min", (0.0, 1.0)),
            ("energy_max", (0.0, 1.0)),
            ("valence_min", (0.0, 1.0)),
            ("valence_max", (0.0, 1.0)),
            ("bpm_min", (40.0, 220.0)),
            ("bpm_max", (40.0, 220.0)),
        ] {
            if let Some(v) = m.get(k).and_then(Value::as_f64).filter(|x| x.is_finite()) {
                hard_bounds.insert(k.to_owned(), clamp_f64(v, lo, hi));
            }
        }
    }

    let taste_blend = obj
        .get("taste_blend")
        .and_then(Value::as_f64)
        .map_or(fb.taste_blend, |v| clamp_f64(v, 0.0, 0.8));
    let exploration = obj
        .get("exploration")
        .and_then(Value::as_f64)
        .map_or(fb.exploration, |v| clamp_f64(v, 0.0, 0.5));
    let size = obj
        .get("size")
        .and_then(Value::as_u64)
        .map_or(fb.size, |n| n.clamp(10, 100) as usize);

    let semantic_query = obj
        .get("semantic_query")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or(fb.semantic_query, str::to_owned);

    let inc = arr_strings(obj.get("include_genres"), 6);
    let exc = arr_strings(obj.get("exclude_genres"), 8);
    QueryPlan {
        intent,
        preset: preset.clone(),
        semantic_query,
        include_genres: if inc.is_empty() {
            fb.include_genres
        } else {
            family_set(&inc).into_iter().collect()
        },
        exclude_genres: if exc.is_empty() {
            fb.exclude_genres
        } else {
            family_set(&exc).into_iter().collect()
        },
        target_subgenres: arr_strings(obj.get("target_subgenres"), 10),
        exclude_subgenres: arr_strings(obj.get("exclude_subgenres"), 10),
        target_moods: arr_strings(obj.get("target_moods"), 10),
        exclude_moods: arr_strings(obj.get("exclude_moods"), 10),
        target_textures: arr_strings(obj.get("target_textures"), 10),
        exclude_textures: arr_strings(obj.get("exclude_textures"), 10),
        target_scenes: arr_strings(obj.get("target_scenes"), 8),
        target_language: obj
            .get("target_language")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase)
            .or(fb.target_language),
        year_min: obj
            .get("year_min")
            .and_then(Value::as_i64)
            .map(|y| y as i32)
            .or(fb.year_min),
        year_max: obj
            .get("year_max")
            .and_then(Value::as_i64)
            .map(|y| y as i32)
            .or(fb.year_max),
        reference_artists: arr_strings(obj.get("reference_artists"), 6),
        exclude_artists: arr_strings(obj.get("exclude_artists"), 10),
        audio_target: if audio_target.is_empty() {
            fb.audio_target
        } else {
            audio_target
        },
        axis_weights: if axis_weights.is_empty() {
            fb.axis_weights
        } else {
            axis_weights
        },
        hard_bounds: if hard_bounds.is_empty() {
            fb.hard_bounds
        } else {
            hard_bounds
        },
        taste_blend,
        arc,
        exploration,
        size,
        weights: preset_weights_map(&preset),
        source: "llm".to_owned(),
    }
}

static VOCAB_CACHE: LazyLock<RwLock<Option<(Instant, String)>>> =
    LazyLock::new(|| RwLock::new(None));
static PLAN_CACHE: LazyLock<Mutex<LruCache<String, (Instant, QueryPlan)>>> = LazyLock::new(|| {
    Mutex::new(LruCache::new(
        NonZeroUsize::new(PLAN_CACHE_MAX).expect("non-zero"),
    ))
});

pub async fn library_vocabulary(pool: &PgPool) -> String {
    if let Ok(g) = VOCAB_CACHE.read()
        && let Some((ts, ref txt)) = *g
        && ts.elapsed() < VOCAB_CACHE_TTL
    {
        return txt.clone();
    }
    let rows = sqlx::query(
        r#"
        SELECT unnest(genres_norm) AS g, COUNT(*) AS n
        FROM tracks
        WHERE EXISTS (
            SELECT 1 FROM track_sources s
            WHERE s.track_id = tracks.id AND s.connector = 'local' AND s.available
        )
        GROUP BY 1 ORDER BY n DESC LIMIT 20
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    let genres: Vec<String> = rows
        .into_iter()
        .filter_map(|r| r.try_get::<String, _>("g").ok())
        .collect();
    let txt = format!("genres: {}", genres.join(", "));
    if let Ok(mut g) = VOCAB_CACHE.write() {
        *g = Some((Instant::now(), txt.clone()));
    }
    txt
}

const PLAN_SYSTEM_PROMPT: &str = r#"You are a music recommendation architect and playlist query parser.
Return ONLY strict JSON matching QueryPlan:
intent, preset (default|morning|focus|evening_chill|party|night|drive), semantic_query,
include_genres, exclude_genres (canonical families: rap,pop,rock,electronic,jazz,classical,folk,rnb,reggae,soundtrack,experimental,instrumental),
target_subgenres, exclude_subgenres, target_moods, exclude_moods, target_textures, exclude_textures,
target_scenes, target_language (ru|en|instrumental|null), year_min, year_max,
reference_artists, exclude_artists, audio_target ({energy,valence,bpm,danceability,acousticness}),
axis_weights, hard_bounds, taste_blend (0..0.8), arc (wave|build_up|wind_down|steady), exploration (0..0.5), size (10..100)."#;

pub fn parse_json_object(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed)
        && v.is_object()
    {
        return Some(v);
    }
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    if end > start {
        serde_json::from_str::<Value>(&trimmed[start..=end])
            .ok()
            .filter(Value::is_object)
    } else {
        None
    }
}

pub async fn plan_from_llm(
    pool: &PgPool,
    settings: &Settings,
    http: &reqwest::Client,
    prompt: &str,
    overrides: &LlmOverrides,
) -> Option<QueryPlan> {
    let api_key = overrides
        .api_key
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(settings.deepseek_api_key.as_str())
        .trim();
    if api_key.is_empty() {
        return None;
    }
    let base = overrides
        .endpoint
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(settings.deepseek_base_url.as_str())
        .trim()
        .trim_end_matches('/');
    let url = if base.ends_with("/chat/completions") {
        base.to_owned()
    } else {
        format!("{base}/chat/completions")
    };
    let model = overrides
        .model
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(settings.deepseek_model.as_str())
        .trim();
    let vocab = library_vocabulary(pool).await;
    let body = json!({
        "model": model,
        "temperature": 0.1,
        "response_format": { "type": "json_object" },
        "messages": [
            { "role": "system", "content": format!("{PLAN_SYSTEM_PROMPT}\nLibrary {vocab}") },
            { "role": "user", "content": prompt.trim() }
        ]
    });
    let timeout = Duration::from_secs_f64(settings.deepseek_timeout.clamp(3.0, 60.0));
    let resp = http
        .post(&url)
        .bearer_auth(api_key)
        .timeout(timeout)
        .json(&body)
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let json_val: Value = resp.json().await.ok()?;
    let content = json_val
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)?;
    let parsed = parse_json_object(content)?;
    Some(validate_plan(&parsed, prompt))
}

pub async fn plan_for(
    pool: &PgPool,
    settings: &Settings,
    http: &reqwest::Client,
    prompt: &str,
    overrides: &LlmOverrides,
) -> QueryPlan {
    let key = format!(
        "{}|{}|{}",
        prompt.trim().to_lowercase(),
        overrides.endpoint.as_deref().unwrap_or(""),
        overrides.model.as_deref().unwrap_or("")
    );
    let has_custom_key = overrides
        .api_key
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    if !has_custom_key
        && let Ok(mut guard) = PLAN_CACHE.lock()
        && let Some((ts, cached)) = guard.get(&key)
        && ts.elapsed() < PLAN_CACHE_TTL
    {
        return cached.clone();
    }

    let plan = match plan_from_llm(pool, settings, http, prompt, overrides).await {
        Some(p) => p,
        None => {
            tracing::debug!(
                prompt,
                "LLM planner unavailable; using deterministic fallback (not cached)"
            );
            plan_from_prompt_fallback(prompt)
        }
    };
    if !has_custom_key
        && plan.source == "llm"
        && let Ok(mut guard) = PLAN_CACHE.lock()
    {
        guard.put(key, (Instant::now(), plan.clone()));
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_parses_joyful_fixed_typo_and_chill_rock() {
        let joyful = plan_from_prompt_fallback("весёлый рок");
        assert!(joyful.target_moods.iter().any(|m| m == "happy"));
        assert!(joyful.include_genres.iter().any(|g| g == "rock"));
        assert_eq!(joyful.hard_bounds.get("valence_min").copied(), Some(0.52));

        let chill = plan_from_prompt_fallback("спокойный рок");
        assert!(chill.target_moods.iter().any(|m| m == "calm"));
        assert!(chill.include_genres.iter().any(|g| g == "rock"));
        assert_eq!(chill.arc, "wind_down");
    }

    #[test]
    fn fallback_parses_exclusions_and_reference_artists() {
        let no_rap = plan_from_prompt_fallback("вечерний джаз без рэпа");
        assert!(no_rap.exclude_genres.iter().any(|g| g == "rap"));
        assert!(no_rap.include_genres.iter().any(|g| g == "jazz"));

        let like_art = plan_from_prompt_fallback("музыка как Nujabes");
        assert!(
            like_art
                .reference_artists
                .iter()
                .any(|a| a.contains("nujabes"))
        );
    }
}
