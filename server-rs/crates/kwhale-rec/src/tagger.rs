//! Semantic track tagging (LLM batch enrichment + deterministic DSP/metadata fallback).

use std::collections::HashSet;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use kwhale_core::config::Settings;
use kwhale_core::genres::genre_families;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::llm::parse_json_object;

pub const TAGS_VERSION: &str = "tags-v1";
const LLM_FAILURE_THRESHOLD: usize = 3;
const LLM_COOLDOWN: Duration = Duration::from_secs(120);

#[derive(Debug, Default)]
struct BreakerState {
    failures: usize,
    opened_at: Option<Instant>,
}

static BREAKER: LazyLock<Mutex<BreakerState>> =
    LazyLock::new(|| Mutex::new(BreakerState::default()));

pub fn reset_llm_circuit_breaker() {
    if let Ok(mut b) = BREAKER.lock() {
        *b = BreakerState::default();
    }
}

fn breaker_allows() -> bool {
    let Ok(mut b) = BREAKER.lock() else {
        return true;
    };
    if let Some(ts) = b.opened_at {
        if ts.elapsed() >= LLM_COOLDOWN {
            b.opened_at = None;
            b.failures = 0;
            return true;
        }
        return false;
    }
    true
}

fn breaker_record(ok: bool) {
    if let Ok(mut b) = BREAKER.lock() {
        if ok {
            b.failures = 0;
            b.opened_at = None;
        } else {
            b.failures += 1;
            if b.failures >= LLM_FAILURE_THRESHOLD {
                b.opened_at = Some(Instant::now());
            }
        }
    }
}

const TAG_ALIASES: &[(&str, &str)] = &[
    ("темный", "dark"),
    ("тёмный", "dark"),
    ("мрачный", "dark"),
    ("gloomy", "dark"),
    ("агрессивный", "aggressive"),
    ("жесткий", "aggressive"),
    ("жёсткий", "aggressive"),
    ("hard", "aggressive"),
    ("грустный", "sad"),
    ("печальный", "sad"),
    ("меланхоличный", "melancholic"),
    ("ностальгический", "nostalgic"),
    ("теплый", "warm"),
    ("тёплый", "warm"),
    ("нежный", "tender"),
    ("мягкий", "tender"),
    ("dream", "dreamy"),
    ("мечтательный", "dreamy"),
    ("атмосферный", "atmospheric"),
    ("спокойный", "calm"),
    ("тихий", "calm"),
    ("расслабленный", "chill"),
    ("чилл", "chill"),
    ("веселый", "happy"),
    ("весёлый", "happy"),
    ("радостный", "happy"),
    ("позитивный", "uplifting"),
    ("бодрый", "uplifting"),
    ("энергичный", "energetic"),
    ("драйвовый", "energetic"),
    ("романтичный", "romantic"),
    ("ночной", "nocturnal"),
    ("акустическая гитара", "acoustic_guitar"),
    ("гитара", "acoustic_guitar"),
    ("guitar", "acoustic_guitar"),
    ("акустика", "acoustic"),
    ("unplugged", "acoustic"),
    ("электрогитара", "electric_guitar"),
    ("пианино", "piano"),
    ("рояль", "piano"),
    ("фортепиано", "piano"),
    ("клавишные", "keys"),
    ("джазовые сэмплы", "jazz_samples"),
    ("джазовый сэмпл", "jazz_samples"),
    ("саксофон", "saxophone"),
    ("духовые", "brass"),
    ("труба", "brass"),
    ("струнные", "strings"),
    ("скрипка", "strings"),
    ("808", "808_bass"),
    ("бас", "heavy_bass"),
    ("тяжелый бас", "heavy_bass"),
    ("тяжёлый бас", "heavy_bass"),
    ("синт", "synth"),
    ("синтезатор", "synth"),
    ("лоу-фай", "lo_fi"),
    ("lofi", "lo_fi"),
    ("lo-fi", "lo_fi"),
    ("перегруз", "distorted"),
    ("дисторшн", "distorted"),
    ("чистый вокал", "clean_vocals"),
    ("автотюн", "autotune"),
    ("живые барабаны", "live_drums"),
    ("ночная поездка", "night_drive"),
    ("поездка", "road_trip"),
    ("трасса", "road_trip"),
    ("дорога", "road_trip"),
    ("drive", "night_drive"),
    ("дождь", "rainy"),
    ("закат", "sunset"),
    ("вечер", "evening"),
    ("поздняя ночь", "late_night"),
    ("утро", "morning"),
    ("тренировка", "workout"),
    ("спорт", "workout"),
    ("бег", "running"),
    ("фокус", "focus"),
    ("учеба", "focus"),
    ("работа", "focus"),
    ("вечеринка", "party"),
    ("клуб", "club"),
    ("отдых", "relax"),
    ("русский рэп", "russian_rap"),
    ("rusrap", "russian_rap"),
    ("фонк", "phonk"),
    ("темный фонк", "dark_phonk"),
    ("тёмный фонк", "dark_phonk"),
    ("трэп", "trap"),
    ("бум-бэп", "boom_bap"),
    ("бум бэп", "boom_bap"),
    ("джаз рэп", "jazz_rap"),
    ("джаз-рэп", "jazz_rap"),
    ("акустический рэп", "acoustic_rap"),
    ("инди рок", "indie_rock"),
    ("инди-рок", "indie_rock"),
    ("пост-панк", "post_punk"),
    ("синтвейв", "synthwave"),
    ("эмбиент", "ambient"),
    ("шансон", "chanson"),
    ("фолк", "folk"),
    ("джаз", "jazz"),
];

pub fn normalize_tag(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .to_lowercase()
        .chars()
        .map(|c| {
            if c == '-' || c.is_whitespace() {
                ' '
            } else {
                c
            }
        })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return String::new();
    }
    if let Some(&(_, alias)) = TAG_ALIASES.iter().find(|&&(k, _)| k == collapsed) {
        return alias.to_owned();
    }
    let mut slug = String::with_capacity(collapsed.len());
    let mut prev_u = false;
    for ch in collapsed.chars() {
        if ch.is_alphanumeric() {
            slug.push(ch);
            prev_u = false;
        } else if !prev_u && !slug.is_empty() {
            slug.push('_');
            prev_u = true;
        }
    }
    let slug = slug.trim_matches('_').to_owned();
    if let Some(&(_, alias)) = TAG_ALIASES.iter().find(|&&(k, _)| k == slug) {
        alias.to_owned()
    } else {
        slug
    }
}

pub fn normalize_tag_list(val: Option<&Value>, limit: usize) -> Vec<String> {
    let Some(Value::Array(items)) = val else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in items {
        if let Some(s) = item.as_str() {
            let norm = normalize_tag(s);
            if !norm.is_empty() && seen.insert(norm.clone()) {
                out.push(norm);
                if out.len() >= limit {
                    break;
                }
            }
        }
    }
    out
}

pub fn detect_language(title: &str, artists: &[String], lyrics: Option<&str>) -> Option<String> {
    let mut sample = String::new();
    sample.push_str(title);
    sample.push(' ');
    for a in artists {
        sample.push_str(a);
        sample.push(' ');
    }
    if let Some(l) = lyrics {
        sample.extend(l.chars().take(400));
    }
    let mut cyr = 0usize;
    let mut lat = 0usize;
    for c in sample.chars() {
        if ('а'..='я').contains(&c) || ('А'..='Я').contains(&c) || c == 'ё' || c == 'Ё' {
            cyr += 1;
        } else if c.is_ascii_alphabetic() {
            lat += 1;
        }
    }
    if cyr >= 3 && cyr >= lat / 2 {
        Some("ru".to_owned())
    } else if lat >= 4 {
        Some("en".to_owned())
    } else {
        None
    }
}

pub fn era_from_year(year: Option<i32>) -> Option<String> {
    let y = year?;
    if !(1900..=2100).contains(&y) {
        return None;
    }
    Some(format!("{}s", (y / 10) * 10))
}

#[derive(Debug, Clone)]
pub struct TaggerInput {
    pub track_id: i64,
    pub title: String,
    pub artists: Vec<String>,
    pub album: Option<String>,
    pub year: Option<i32>,
    pub genre: Option<String>,
    pub lyrics: Option<String>,
    pub bpm: Option<f32>,
    pub energy: Option<f32>,
    pub valence: Option<f32>,
    pub danceability: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackTags {
    pub subgenres: Vec<String>,
    pub moods: Vec<String>,
    pub textures: Vec<String>,
    pub scenes: Vec<String>,
    pub language: Option<String>,
    pub era: Option<String>,
    pub vibe_summary: String,
    pub semantic_energy: Option<f32>,
    pub semantic_valence: Option<f32>,
    pub acousticness: Option<f32>,
    pub instrumentalness: Option<f32>,
    pub tags_source: String,
}

pub fn heuristic_tags(row: &TaggerInput) -> TrackTags {
    let mut subgenres = Vec::new();
    let mut moods = Vec::new();
    let mut textures = Vec::new();
    let mut scenes = Vec::new();

    if let Some(ref g) = row.genre {
        let low = g.to_lowercase();
        let norm_g = normalize_tag(g);
        if !norm_g.is_empty() {
            subgenres.push(norm_g);
        }
        for fam in genre_families(&low) {
            if !subgenres.iter().any(|s| s == fam) {
                subgenres.push(fam.to_owned());
            }
        }
    }

    let e = row.energy.unwrap_or(0.5);
    let v = row.valence.unwrap_or(0.5);
    let bpm = row.bpm.unwrap_or(115.0);
    if e >= 0.72 {
        moods.push("energetic".to_owned());
        scenes.push("workout".to_owned());
    } else if e <= 0.38 {
        moods.push("calm".to_owned());
        moods.push("chill".to_owned());
        scenes.push("relax".to_owned());
        scenes.push("evening".to_owned());
    }
    if v >= 0.65 {
        moods.push("uplifting".to_owned());
        moods.push("happy".to_owned());
    } else if v <= 0.35 {
        moods.push("melancholic".to_owned());
        moods.push("dark".to_owned());
    }
    if bpm >= 122.0 && e >= 0.6 {
        scenes.push("party".to_owned());
    } else if bpm <= 98.0 {
        scenes.push("late_night".to_owned());
    }

    let low_title = row.title.to_lowercase();
    if low_title.contains("acoustic") || low_title.contains("акуст") {
        textures.push("acoustic".to_owned());
        textures.push("acoustic_guitar".to_owned());
    }
    let language = detect_language(&row.title, &row.artists, row.lyrics.as_deref());
    let era = era_from_year(row.year);
    let summary_parts = [
        row.artists.join(", "),
        row.title.clone(),
        row.genre.clone().unwrap_or_default(),
        moods.join(", "),
    ];
    let vibe_summary = summary_parts
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" — ");

    let acousticness = if textures.iter().any(|t| t.contains("acoustic")) {
        Some(0.8)
    } else {
        None
    };
    TrackTags {
        subgenres,
        moods,
        textures,
        scenes,
        language,
        era,
        vibe_summary,
        semantic_energy: row.energy,
        semantic_valence: row.valence,
        acousticness,
        instrumentalness: None,
        tags_source: "heuristic".to_owned(),
    }
}

fn clamp01(val: Option<&Value>) -> Option<f32> {
    let f = val?.as_f64()? as f32;
    f.is_finite().then(|| f.clamp(0.0, 1.0))
}

fn merge_llm_with_heuristic(item: &Value, base: &TrackTags) -> TrackTags {
    let subgenres = normalize_tag_list(item.get("subgenres"), 8);
    let moods = normalize_tag_list(item.get("moods"), 8);
    let textures = normalize_tag_list(item.get("textures"), 8);
    let scenes = normalize_tag_list(item.get("scenes"), 6);
    let vibe = item
        .get("vibe_summary")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| base.vibe_summary.clone());

    TrackTags {
        subgenres: if subgenres.is_empty() {
            base.subgenres.clone()
        } else {
            subgenres
        },
        moods: if moods.is_empty() {
            base.moods.clone()
        } else {
            moods
        },
        textures: if textures.is_empty() {
            base.textures.clone()
        } else {
            textures
        },
        scenes: if scenes.is_empty() {
            base.scenes.clone()
        } else {
            scenes
        },
        language: item
            .get("language")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .or_else(|| base.language.clone()),
        era: item
            .get("era")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .or_else(|| base.era.clone()),
        vibe_summary: vibe,
        semantic_energy: clamp01(item.get("energy")).or(base.semantic_energy),
        semantic_valence: clamp01(item.get("valence")).or(base.semantic_valence),
        acousticness: clamp01(item.get("acousticness")).or(base.acousticness),
        instrumentalness: clamp01(item.get("instrumentalness")).or(base.instrumentalness),
        tags_source: "llm".to_owned(),
    }
}

pub fn build_tags_json(tagged: &TrackTags) -> Value {
    json!({
        "version": TAGS_VERSION,
        "source": tagged.tags_source,
        "subgenres": tagged.subgenres,
        "moods": tagged.moods,
        "textures": tagged.textures,
        "scenes": tagged.scenes,
        "language": tagged.language,
        "era": tagged.era,
        "vibe_summary": tagged.vibe_summary,
    })
}

const TAGGER_SYSTEM_PROMPT: &str = r#"You are an expert music cataloguer.
Given a JSON array of tracks, return ONLY JSON: {"items": [{"id": <int>, "subgenres": [...], "moods": [...], "textures": [...], "scenes": [...], "language": "ru|en|instrumental", "era": "2020s", "energy": 0..1, "valence": 0..1, "acousticness": 0..1, "instrumentalness": 0..1, "vibe_summary": "..."}]}."#;

pub async fn tag_batch(
    settings: &Settings,
    http: &reqwest::Client,
    rows: &[TaggerInput],
) -> Vec<(i64, TrackTags)> {
    let bases: Vec<TrackTags> = rows.iter().map(heuristic_tags).collect();
    if settings.deepseek_api_key.trim().is_empty() || rows.is_empty() || !breaker_allows() {
        return rows
            .iter()
            .zip(bases)
            .map(|(r, b)| (r.track_id, b))
            .collect();
    }

    let items_payload: Vec<Value> = rows
        .iter()
        .map(|r| {
            json!({
                "id": r.track_id,
                "title": r.title,
                "artists": r.artists,
                "album": r.album,
                "year": r.year,
                "genre": r.genre,
                "bpm": r.bpm,
                "energy": r.energy,
                "valence": r.valence,
                "danceability": r.danceability,
            })
        })
        .collect();
    let base = settings.deepseek_base_url.trim().trim_end_matches('/');
    let url = if base.ends_with("/chat/completions") {
        base.to_owned()
    } else {
        format!("{base}/chat/completions")
    };
    let req_body = json!({
        "model": settings.deepseek_model,
        "temperature": 0.1,
        "response_format": { "type": "json_object" },
        "messages": [
            { "role": "system", "content": TAGGER_SYSTEM_PROMPT },
            { "role": "user", "content": serde_json::to_string(&items_payload).unwrap_or_default() }
        ]
    });
    let timeout = Duration::from_secs_f64(settings.deepseek_timeout.clamp(3.0, 60.0));
    let res = http
        .post(&url)
        .bearer_auth(settings.deepseek_api_key.trim())
        .timeout(timeout)
        .json(&req_body)
        .send()
        .await;

    let parsed = match res {
        Ok(resp) if resp.status().is_success() => {
            if let Ok(v) = resp.json::<Value>().await
                && let Some(content) = v
                    .pointer("/choices/0/message/content")
                    .and_then(Value::as_str)
                && let Some(obj) = parse_json_object(content)
            {
                breaker_record(true);
                Some(obj)
            } else {
                breaker_record(false);
                None
            }
        }
        _ => {
            breaker_record(false);
            None
        }
    };

    let Some(obj) = parsed else {
        return rows
            .iter()
            .zip(bases)
            .map(|(r, b)| (r.track_id, b))
            .collect();
    };
    let llm_items = obj
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    rows.iter()
        .zip(bases)
        .map(|(r, base_tags)| {
            if let Some(found) = llm_items
                .iter()
                .find(|it| it.get("id").and_then(Value::as_i64) == Some(r.track_id))
            {
                (r.track_id, merge_llm_with_heuristic(found, &base_tags))
            } else {
                (r.track_id, base_tags)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_russian_aliases_and_heuristic_tags() {
        assert_eq!(normalize_tag("тёмный фонк"), "dark_phonk");
        assert_eq!(normalize_tag("акустическая гитара"), "acoustic_guitar");
        assert_eq!(era_from_year(Some(2019)), Some("2010s".to_owned()));
        assert_eq!(
            detect_language("Звёзды", &["Молчат Дома".into()], None),
            Some("ru".to_owned())
        );

        let inp = TaggerInput {
            track_id: 1,
            title: "Спокойная гитара".into(),
            artists: vec!["Кино".into()],
            album: None,
            year: Some(1988),
            genre: Some("Русский рок".into()),
            lyrics: None,
            bpm: Some(92.0),
            energy: Some(0.32),
            valence: Some(0.30),
            danceability: Some(0.4),
        };
        let tags = heuristic_tags(&inp);
        assert!(tags.moods.iter().any(|m| m == "calm"));
        assert_eq!(tags.language.as_deref(), Some("ru"));
        assert_eq!(tags.era.as_deref(), Some("1980s"));
    }
}
