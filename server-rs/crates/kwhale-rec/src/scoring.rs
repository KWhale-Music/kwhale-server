//! Pure recommendation scoring core (taste-first + query-driven hybrid + diversification).

use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Utc};
use kwhale_core::genres::{family_set, genre_families};
use serde_json::{Value, json};
use sqlx::PgPool;

use crate::llm::QueryPlan;
use crate::profile::UserContext;

pub fn default_profile_params() -> Value {
    json!({
        "pref": 0.65,
        "ctx": 0.20,
        "novelty": 0.15,
        "pref_parts": {
            "artist": 0.30,
            "genre": 0.20,
            "cooc": 0.15,
            "audio": 0.25,
            "text": 0.05,
            "engagement": 0.05
        },
        "max_per_artist": 2,
        "max_genre_share": 0.6,
        "exploration": 0.2
    })
}

pub const PRESET_WEIGHTS: &[(&str, f64, f64, f64)] = &[
    ("default", 0.65, 0.20, 0.15),
    ("morning", 0.55, 0.30, 0.15),
    ("focus", 0.50, 0.15, 0.35),
    ("evening_chill", 0.45, 0.35, 0.20),
    ("party", 0.60, 0.25, 0.15),
    ("night", 0.50, 0.30, 0.20),
    ("drive", 0.55, 0.30, 0.15),
];

/// Idempotently seed built-in `scoring_profiles` rows.
pub async fn seed_profiles(pool: &PgPool) -> Result<u64, sqlx::Error> {
    let mut created = 0u64;
    for &(label, pref, ctx, novelty) in PRESET_WEIGHTS {
        let mut params = default_profile_params();
        if let Some(obj) = params.as_object_mut() {
            obj.insert("preset".to_owned(), json!(label));
            obj.insert("pref".to_owned(), json!(pref));
            obj.insert("ctx".to_owned(), json!(ctx));
            obj.insert("novelty".to_owned(), json!(novelty));
        }
        let res = sqlx::query(
            r#"
            INSERT INTO scoring_profiles (label, params, version, updated_at)
            VALUES ($1, $2, 1, NOW())
            ON CONFLICT (label) DO NOTHING
            "#,
        )
        .bind(label)
        .bind(params)
        .execute(pool)
        .await?;
        created += res.rows_affected();
    }
    Ok(created)
}

#[derive(Debug, Clone, Default)]
pub struct Candidate {
    pub track_id: i64,
    pub artist: Option<String>,
    pub artists: Vec<String>,
    pub album: Option<String>,
    pub year: Option<i32>,
    pub genre: Option<String>,
    pub genres: Vec<String>,
    pub vec: Option<Vec<f32>>,
    pub energy: Option<f64>,
    pub valence: Option<f64>,
    pub bpm: Option<f64>,
    pub danceability: Option<f64>,
    pub acousticness: Option<f64>,
    pub instrumentalness: Option<f64>,
    pub subgenres: Vec<String>,
    pub moods: Vec<String>,
    pub textures: Vec<String>,
    pub scenes: Vec<String>,
    pub language: Option<String>,
    pub vibe_summary: Option<String>,
    pub has_features: bool,
    pub plays: i64,
    pub completes: i64,
    pub skips: i64,
    pub skip_weight: Option<f64>,
    pub repeats: i64,
    pub liked: bool,
    pub last_played: Option<DateTime<Utc>>,
    pub artist_affinity: Option<f64>,
    pub genre_affinity: Option<f64>,
    pub cooc: Option<f64>,
    pub sim_audio: Option<f64>,
    pub sim_text: Option<f64>,
    pub skip_sim: Option<f64>,
    pub sem_query_sim: Option<f64>,
    pub mood_pack_sim: Option<f64>,
    pub ref_sim: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Scored {
    pub candidate: Candidate,
    pub score: f64,
    pub reason_code: String,
    pub breakdown: HashMap<String, f64>,
}

fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

fn cosine_to_unit(v: f64) -> f64 {
    clamp01((v + 1.0) * 0.5)
}

pub fn octave_bpm_diff(bpm: f64, target: f64) -> f64 {
    if bpm <= 0.0 || target <= 0.0 {
        return (bpm - target).abs();
    }
    let d1 = (bpm - target).abs();
    let d2 = (bpm * 2.0 - target).abs();
    let d3 = (bpm * 0.5 - target).abs();
    d1.min(d2).min(d3)
}

pub fn candidate_families(cand: &Candidate) -> HashSet<String> {
    if !cand.genres.is_empty() {
        cand.genres.iter().cloned().collect()
    } else if let Some(ref g) = cand.genre {
        genre_families(g).into_iter().map(str::to_owned).collect()
    } else {
        HashSet::new()
    }
}

pub fn candidate_artists(cand: &Candidate) -> Vec<String> {
    if !cand.artists.is_empty() {
        cand.artists
            .iter()
            .map(|a| a.trim().to_lowercase())
            .filter(|a| !a.is_empty())
            .collect()
    } else if let Some(ref a) = cand.artist {
        let low = a.trim().to_lowercase();
        if low.is_empty() {
            Vec::new()
        } else {
            vec![low]
        }
    } else {
        Vec::new()
    }
}

pub fn days_since_play(cand: &Candidate, now: DateTime<Utc>) -> Option<f64> {
    cand.last_played
        .map(|ts| ((now - ts).num_milliseconds() as f64 / 86_400_000.0).max(0.0))
}

fn reason_for_term(term: &str) -> &'static str {
    match term {
        "artist" | "engagement" => "liked_artist",
        "genre" => "genre_match",
        "cooc" => "rediscover",
        "audio" => "similar_sound",
        "text" => "similar_lyrics",
        _ => "new_for_you",
    }
}

pub fn pref_terms(cand: &Candidate) -> HashMap<&'static str, f64> {
    let mut t = HashMap::new();
    if let Some(v) = cand.artist_affinity {
        t.insert("artist", clamp01(v));
    }
    if let Some(v) = cand.genre_affinity {
        t.insert("genre", clamp01(v));
    }
    if let Some(v) = cand.cooc {
        t.insert("cooc", clamp01(v));
    }
    if let Some(v) = cand.sim_audio {
        t.insert("audio", cosine_to_unit(v));
    }
    if let Some(v) = cand.sim_text {
        t.insert("text", cosine_to_unit(v));
    }
    if cand.plays > 0 || cand.completes > 0 || cand.liked || cand.repeats > 0 {
        let num = cand.completes as f64
            + 0.7 * cand.repeats as f64
            + if cand.liked { 0.9 } else { 0.0 }
            + 0.15 * (cand.plays.min(4) as f64);
        let sk_w = cand.skip_weight.unwrap_or(cand.skips as f64);
        let den = cand.plays as f64 + 2.5 + 1.5 * sk_w;
        t.insert("engagement", clamp01((num / den) * 1.4));
    }
    t
}

pub fn pref_score(cand: &Candidate, parts: &HashMap<String, f64>) -> (f64, &'static str) {
    let terms = pref_terms(cand);
    if terms.is_empty() {
        return (0.0, "new_for_you");
    }
    let mut total_w = 0.0_f64;
    let mut acc = 0.0_f64;
    let mut best_term = "";
    let mut best_contrib = 0.0_f64;
    for (name, val) in terms {
        let w = parts.get(name).copied().unwrap_or(0.0).max(0.0);
        if w <= 0.0 {
            continue;
        }
        let contrib = w * val;
        acc += contrib;
        total_w += w;
        if contrib > best_contrib {
            best_contrib = contrib;
            best_term = name;
        }
    }
    if total_w <= 0.0 || best_term.is_empty() {
        (0.0, "new_for_you")
    } else {
        (acc / total_w, reason_for_term(best_term))
    }
}

pub fn context_score(cand: &Candidate, ctx: &UserContext) -> f64 {
    let mut matches = Vec::new();
    if let (Some(t), Some(v)) = (ctx.energy, cand.energy) {
        matches.push(1.0 - (v - t).abs());
    }
    if let (Some(t), Some(v)) = (ctx.valence, cand.valence) {
        matches.push(1.0 - (v - t).abs());
    }
    if let (Some(t), Some(v)) = (ctx.bpm, cand.bpm) {
        let diff = octave_bpm_diff(v, t);
        matches.push((-(diff / 30.0).powi(2)).exp());
    }
    if matches.is_empty() {
        0.5
    } else {
        clamp01(matches.iter().sum::<f64>() / matches.len() as f64)
    }
}

pub fn discovery_cutoff(history_days: f64) -> f64 {
    (0.55 * history_days.max(1.0)).clamp(7.0, 30.0)
}

pub fn novelty_score(cand: &Candidate, now: DateTime<Utc>, discovery_mode: bool) -> f64 {
    let Some(days) = days_since_play(cand, now) else {
        return 1.0;
    };
    if discovery_mode {
        clamp01(days / 30.0)
    } else {
        let base = if days < 1.0 {
            0.15
        } else {
            clamp01(0.25 + 0.75 * (days / 14.0).min(1.0))
        };
        let repeat_penalty = if cand.plays > 8 { 0.1 } else { 0.0 };
        clamp01(base - repeat_penalty)
    }
}

fn tag_overlap_score(cand: &Candidate, plan: &QueryPlan) -> (Option<f64>, Option<&'static str>) {
    let mut hits = 0.0_f64;
    let mut weight = 0.0_f64;
    let mut reason: Option<&'static str> = None;

    let check = |cand_tags: &[String], target: &[String], w: f64| -> (f64, bool) {
        if target.is_empty() {
            return (0.0, false);
        }
        let hit = target
            .iter()
            .filter(|t| cand_tags.iter().any(|c| c.eq_ignore_ascii_case(t)))
            .count();
        (w * (hit as f64 / target.len() as f64), hit > 0)
    };

    if !plan.target_subgenres.is_empty() {
        let (h, ok) = check(&cand.subgenres, &plan.target_subgenres, 1.0);
        hits += h;
        weight += 1.0;
        if ok {
            reason = Some("genre_match");
        }
    }
    if !plan.target_moods.is_empty() {
        let (h, ok) = check(&cand.moods, &plan.target_moods, 0.9);
        hits += h;
        weight += 0.9;
        if ok && reason.is_none() {
            reason = Some("mood_match");
        }
    }
    if !plan.target_textures.is_empty() {
        let (h, ok) = check(&cand.textures, &plan.target_textures, 0.8);
        hits += h;
        weight += 0.8;
        if ok && reason.is_none() {
            reason = Some("similar_sound");
        }
    }
    if !plan.target_scenes.is_empty() {
        let (h, ok) = check(&cand.scenes, &plan.target_scenes, 0.7);
        hits += h;
        weight += 0.7;
        if ok && reason.is_none() {
            reason = Some("mood_match");
        }
    }
    if !plan.include_genres.is_empty() {
        let fams = candidate_families(cand);
        let target_fams = family_set(&plan.include_genres);
        let matched = fams.iter().any(|f| target_fams.contains(f));
        hits += if matched { 1.1 } else { 0.0 };
        weight += 1.1;
        if matched && reason.is_none() {
            reason = Some("genre_match");
        }
    }

    if weight > 0.0 {
        (Some(clamp01(hits / weight)), reason)
    } else {
        (None, None)
    }
}

fn audio_target_score(cand: &Candidate, plan: &QueryPlan) -> Option<f64> {
    if plan.audio_target.is_empty() {
        return None;
    }
    let mut acc = 0.0_f64;
    let mut total_w = 0.0_f64;
    for (k, &target) in &plan.audio_target {
        let w = plan.axis_weights.get(k).copied().unwrap_or(0.5);
        let sim = match k.as_str() {
            "energy" => cand.energy.map(|v| 1.0 - (v - target).abs()),
            "valence" => cand.valence.map(|v| 1.0 - (v - target).abs()),
            "danceability" => cand.danceability.map(|v| 1.0 - (v - target).abs()),
            "acousticness" => cand.acousticness.map(|v| 1.0 - (v - target).abs()),
            "instrumentalness" => cand.instrumentalness.map(|v| 1.0 - (v - target).abs()),
            "bpm" => cand
                .bpm
                .map(|v| (-((octave_bpm_diff(v, target) / 30.0).powi(2))).exp()),
            _ => None,
        };
        if let Some(s) = sim {
            acc += w * clamp01(s);
            total_w += w;
        }
    }
    (total_w > 0.0).then_some(clamp01(acc / total_w))
}

pub fn query_relevance_score(cand: &Candidate, plan: &QueryPlan) -> (f64, &'static str) {
    let mut acc = 0.0_f64;
    let mut total_w = 0.0_f64;
    let mut reason = "prompt_match";

    let (tag_s, tag_r) = tag_overlap_score(cand, plan);
    if let Some(ts) = tag_s {
        acc += 1.4 * ts;
        total_w += 1.4;
        if let Some(r) = tag_r {
            reason = r;
        }
    }
    if let Some(as_) = audio_target_score(cand, plan) {
        acc += 1.1 * as_;
        total_w += 1.1;
    }
    if let Some(sem) = cand.sem_query_sim {
        acc += 1.3 * cosine_to_unit(sem);
        total_w += 1.3;
    }
    if let Some(rs) = cand.ref_sim {
        acc += 1.6 * clamp01(rs);
        total_w += 1.6;
        if rs >= 0.7 {
            reason = "similar_sound";
        }
    }
    if let Some(ref lang) = plan.target_language
        && let Some(ref cl) = cand.language
    {
        acc += if cl.eq_ignore_ascii_case(lang) {
            0.5
        } else {
            0.0
        };
        total_w += 0.5;
    }

    let base = if total_w > 0.0 {
        clamp01(acc / total_w)
    } else {
        0.5
    };
    let mut penalty = 0.0_f64;
    if let Some(min_e) = plan.hard_bounds.get("energy_min")
        && let Some(e) = cand.energy
        && e < *min_e
    {
        penalty += 0.25;
    }
    if let Some(max_e) = plan.hard_bounds.get("energy_max")
        && let Some(e) = cand.energy
        && e > *max_e
    {
        penalty += 0.25;
    }
    if let Some(min_v) = plan.hard_bounds.get("valence_min")
        && let Some(v) = cand.valence
        && v < *min_v
    {
        penalty += 0.22;
    }
    if let Some(max_v) = plan.hard_bounds.get("valence_max")
        && let Some(v) = cand.valence
        && v > *max_v
    {
        penalty += 0.22;
    }
    (clamp01(base - penalty), reason)
}

#[derive(Debug, Clone)]
pub struct ScoreParams {
    pub pref: f64,
    pub ctx: f64,
    pub novelty: f64,
    pub pref_parts: HashMap<String, f64>,
    pub max_per_artist: usize,
    pub max_genre_share: f64,
    pub exploration: f64,
}

impl Default for ScoreParams {
    fn default() -> Self {
        let mut pref_parts = HashMap::new();
        pref_parts.insert("artist".to_owned(), 0.30);
        pref_parts.insert("genre".to_owned(), 0.20);
        pref_parts.insert("cooc".to_owned(), 0.15);
        pref_parts.insert("audio".to_owned(), 0.25);
        pref_parts.insert("text".to_owned(), 0.05);
        pref_parts.insert("engagement".to_owned(), 0.05);
        Self {
            pref: 0.65,
            ctx: 0.20,
            novelty: 0.15,
            pref_parts,
            max_per_artist: 2,
            max_genre_share: 0.6,
            exploration: 0.2,
        }
    }
}

impl ScoreParams {
    pub fn from_json(val: &Value) -> Self {
        let mut p = Self::default();
        if let Some(obj) = val.as_object() {
            let w_obj = obj.get("weights").and_then(Value::as_object);
            let get_w = |k: &str| {
                w_obj
                    .and_then(|w| w.get(k))
                    .or_else(|| obj.get(k))
                    .and_then(Value::as_f64)
            };
            if let Some(v) = get_w("pref") {
                p.pref = v;
            }
            if let Some(v) = get_w("ctx") {
                p.ctx = v;
            }
            if let Some(v) = get_w("novelty") {
                p.novelty = v;
            }
            if let Some(v) = obj.get("max_per_artist").and_then(Value::as_u64) {
                p.max_per_artist = (v as usize).max(1);
            }
            if let Some(v) = obj.get("max_genre_share").and_then(Value::as_f64) {
                p.max_genre_share = v.clamp(0.1, 1.0);
            }
            if let Some(v) = obj.get("exploration").and_then(Value::as_f64) {
                p.exploration = v.clamp(0.0, 0.5);
            }
            if let Some(Value::Object(parts)) = obj.get("pref_parts") {
                for (k, v) in parts {
                    if let Some(f) = v.as_f64() {
                        p.pref_parts.insert(k.clone(), f);
                    }
                }
            }
        }
        p
    }
}

pub fn score_candidates(
    candidates: Vec<Candidate>,
    ctx: &UserContext,
    params: &ScoreParams,
    plan: Option<&QueryPlan>,
    discovery_mode: bool,
) -> Vec<Scored> {
    let now = Utc::now();
    let mut out = Vec::with_capacity(candidates.len());
    for cand in candidates {
        let (pref, pref_reason) = pref_score(&cand, &params.pref_parts);
        let ctx_s = context_score(&cand, ctx);
        let nov_s = novelty_score(&cand, now, discovery_mode);
        let taste_score = clamp01(params.pref * pref + params.ctx * ctx_s + params.novelty * nov_s);

        let (final_score, reason_code, q_rel) = if let Some(p) = plan {
            let (rel, q_reason) = query_relevance_score(&cand, p);
            let tb = p.taste_blend.clamp(0.0, 0.8);
            let blended = clamp01((1.0 - tb) * rel + tb * taste_score);
            (blended, q_reason, Some(rel))
        } else {
            (taste_score, pref_reason, None)
        };

        let skip_pen = match cand.skip_sim {
            Some(s) if s > 0.92 => 0.45,
            Some(s) => (s - 0.65).max(0.0) * 0.35,
            None => 0.0,
        };
        let adjusted = clamp01(final_score - skip_pen);

        let mut breakdown = HashMap::new();
        breakdown.insert("pref".to_owned(), pref);
        breakdown.insert("ctx".to_owned(), ctx_s);
        breakdown.insert("novelty".to_owned(), nov_s);
        if let Some(qr) = q_rel {
            breakdown.insert("query_rel".to_owned(), qr);
        }

        out.push(Scored {
            candidate: cand,
            score: (adjusted * 10_000.0).round() / 10_000.0,
            reason_code: reason_code.to_owned(),
            breakdown,
        });
    }
    out.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.candidate.track_id.cmp(&b.candidate.track_id))
    });
    out
}

/// Tiered hard-exclusion & numeric-bounds filter matching Python `mixes.py:396-554`.
pub fn filter_plan_candidates(
    items: Vec<Scored>,
    plan: &QueryPlan,
    min_keep: usize,
) -> Vec<Scored> {
    let exc_genres = family_set(&plan.exclude_genres);
    let exc_sub: HashSet<String> = plan
        .exclude_subgenres
        .iter()
        .map(|s| s.to_lowercase())
        .collect();
    let exc_moods: HashSet<String> = plan
        .exclude_moods
        .iter()
        .map(|s| s.to_lowercase())
        .collect();
    let exc_tex: HashSet<String> = plan
        .exclude_textures
        .iter()
        .map(|s| s.to_lowercase())
        .collect();
    let exc_arts: Vec<String> = plan
        .exclude_artists
        .iter()
        .map(|s| s.to_lowercase())
        .collect();

    let passes_exclusions = |c: &Candidate| -> bool {
        if !exc_genres.is_empty() && candidate_families(c).iter().any(|f| exc_genres.contains(f)) {
            return false;
        }
        if !exc_sub.is_empty()
            && c.subgenres
                .iter()
                .any(|s| exc_sub.contains(&s.to_lowercase()))
        {
            return false;
        }
        if !exc_moods.is_empty()
            && c.moods
                .iter()
                .any(|m| exc_moods.contains(&m.to_lowercase()))
        {
            return false;
        }
        if !exc_tex.is_empty()
            && c.textures
                .iter()
                .any(|t| exc_tex.contains(&t.to_lowercase()))
        {
            return false;
        }
        if !exc_arts.is_empty() {
            let ca = candidate_artists(c);
            if ca.iter().any(|a| exc_arts.iter().any(|ex| a.contains(ex))) {
                return false;
            }
        }
        true
    };

    let passes_bounds = |c: &Candidate| -> bool {
        if let (Some(ymin), Some(y)) = (plan.year_min, c.year)
            && y < ymin
        {
            return false;
        }
        if let (Some(ymax), Some(y)) = (plan.year_max, c.year)
            && y > ymax
        {
            return false;
        }
        if let (Some(&bmin), Some(b)) = (plan.hard_bounds.get("bpm_min"), c.bpm)
            && b < bmin
        {
            return false;
        }
        if let (Some(&bmax), Some(b)) = (plan.hard_bounds.get("bpm_max"), c.bpm)
            && b > bmax
        {
            return false;
        }
        if let (Some(&emin), Some(e)) = (plan.hard_bounds.get("energy_min"), c.energy)
            && e < emin
        {
            return false;
        }
        if let (Some(&emax), Some(e)) = (plan.hard_bounds.get("energy_max"), c.energy)
            && e > emax
        {
            return false;
        }
        if let (Some(&vmin), Some(v)) = (plan.hard_bounds.get("valence_min"), c.valence)
            && v < vmin
        {
            return false;
        }
        if let (Some(&vmax), Some(v)) = (plan.hard_bounds.get("valence_max"), c.valence)
            && v > vmax
        {
            return false;
        }
        if let (Some(&amin), Some(a)) = (plan.hard_bounds.get("acousticness_min"), c.acousticness)
            && a < amin
        {
            return false;
        }
        if let (Some(&imin), Some(i)) = (
            plan.hard_bounds.get("instrumentalness_min"),
            c.instrumentalness,
        ) && i < imin
        {
            return false;
        }
        true
    };

    let strict: Vec<Scored> = items
        .iter()
        .filter(|it| passes_exclusions(&it.candidate) && passes_bounds(&it.candidate))
        .cloned()
        .collect();
    if strict.len() >= min_keep {
        return strict;
    }
    let excl_only: Vec<Scored> = items
        .iter()
        .filter(|it| passes_exclusions(&it.candidate))
        .cloned()
        .collect();
    if excl_only.len() >= min_keep {
        return excl_only;
    }
    items
}

pub fn enforce_relevance_floor(items: Vec<Scored>, floor: f64, min_keep: usize) -> Vec<Scored> {
    let kept: Vec<Scored> = items
        .iter()
        .filter(|it| {
            it.breakdown
                .get("query_rel")
                .is_none_or(|&rel| rel >= floor)
        })
        .cloned()
        .collect();
    if kept.len() >= min_keep || items.len() <= min_keep {
        kept
    } else {
        items.into_iter().take(min_keep).collect()
    }
}

pub fn diversify(
    items: Vec<Scored>,
    size: usize,
    max_per_artist: usize,
    max_genre_share: f64,
) -> Vec<Scored> {
    if size == 0 || items.is_empty() {
        return Vec::new();
    }
    let genre_cap = ((size as f64) * max_genre_share).ceil().max(1.0) as usize;
    let mut artist_counts: HashMap<String, usize> = HashMap::new();
    let mut genre_counts: HashMap<String, usize> = HashMap::new();
    let mut selected = Vec::with_capacity(size.min(items.len()));
    let mut deferred = Vec::new();

    for it in items {
        if selected.len() >= size {
            break;
        }
        let arts = candidate_artists(&it.candidate);
        let artist_ok = arts
            .iter()
            .all(|a| artist_counts.get(a).copied().unwrap_or(0) < max_per_artist);
        let fams = candidate_families(&it.candidate);
        let genre_ok = fams.is_empty()
            || fams
                .iter()
                .all(|f| genre_counts.get(f).copied().unwrap_or(0) < genre_cap);

        if artist_ok && genre_ok {
            for a in arts {
                *artist_counts.entry(a).or_insert(0) += 1;
            }
            for f in fams {
                *genre_counts.entry(f).or_insert(0) += 1;
            }
            selected.push(it);
        } else {
            deferred.push(it);
        }
    }

    for it in deferred {
        if selected.len() >= size {
            break;
        }
        selected.push(it);
    }
    selected
}

/// Deterministic SplitMix64 PRNG (zero extra crate dependencies).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

pub fn probabilistic_rerank(mut items: Vec<Scored>, seed: u64, jitter: f64) -> Vec<Scored> {
    if items.len() <= 1 || jitter <= 0.0 {
        return items;
    }
    let mut rng = SplitMix64(seed);
    let mut keyed: Vec<(f64, Scored)> = items
        .drain(..)
        .map(|it| {
            let noise = (rng.next_f64() - 0.5) * 2.0 * jitter;
            (it.score + noise, it)
        })
        .collect();
    keyed.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    keyed.into_iter().map(|(_, it)| it).collect()
}

pub fn apply_exploration(mut items: Vec<Scored>, exploration: f64, seed: u64) -> Vec<Scored> {
    if exploration <= 0.0 || items.len() <= 4 {
        return items;
    }
    let jitter = (exploration * 0.25).min(0.12);
    items = probabilistic_rerank(items, seed, jitter);
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diversify_caps_artist_and_octave_bpm_handles_halftime() {
        assert!((octave_bpm_diff(160.0, 80.0)).abs() < 1e-6);
        let mk = |id: i64, art: &str, score: f64| Scored {
            candidate: Candidate {
                track_id: id,
                artists: vec![art.to_owned()],
                genres: vec!["rock".to_owned()],
                ..Default::default()
            },
            score,
            reason_code: "genre_match".to_owned(),
            breakdown: HashMap::new(),
        };
        let items = vec![
            mk(1, "A", 0.9),
            mk(2, "A", 0.88),
            mk(3, "A", 0.86),
            mk(4, "B", 0.8),
        ];
        let out = diversify(items, 3, 2, 1.0);
        let ids: Vec<i64> = out.iter().map(|x| x.candidate.track_id).collect();
        assert_eq!(ids, vec![1, 2, 4]);
    }

    #[test]
    fn context_score_bpm_uses_gaussian_and_reads_nested_weights() {
        let p = ScoreParams::from_json(&json!({
            "weights": { "pref": 0.40, "ctx": 0.45, "novelty": 0.15 }
        }));
        assert!((p.pref - 0.40).abs() < 1e-6);
        assert!((p.ctx - 0.45).abs() < 1e-6);

        let ctx = UserContext {
            bpm: Some(120.0),
            ..Default::default()
        };
        let exact = Candidate {
            bpm: Some(120.0),
            ..Default::default()
        };
        let far = Candidate {
            bpm: Some(180.0),
            ..Default::default()
        };
        assert!((context_score(&exact, &ctx) - 1.0).abs() < 1e-6);
        // 180 BPM half-time (90) is 30 BPM away from 120 -> exp(-(30/30)^2) = exp(-1).
        assert!((context_score(&far, &ctx) - (-1.0_f64).exp()).abs() < 1e-6);
    }
}
