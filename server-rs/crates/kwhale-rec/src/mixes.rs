//! Mix assembly, prompt playlists, similar tracks, smart shuffle & bounded LRU caches.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use kwhale_core::config::Settings;
use lru::LruCache;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use sqlx::{PgPool, Row as _};
use uuid::Uuid;

use crate::candidates::{
    audio_neighbours, collect, collect_for_request, cooc_neighbours_with_weight, hydrate,
    same_artist_or_genre, text_neighbours_with_sim,
};
use crate::features::cosine;
use crate::llm::{LlmOverrides, plan_for, plan_for_mood};
use crate::profile::load_profile;
use crate::scoring::{
    Candidate, ScoreParams, Scored, apply_exploration, diversify, enforce_relevance_floor,
    filter_plan_candidates, octave_bpm_diff, score_candidates,
};
use crate::sequencer::{sequence_discovery, sequence_playlist};

const CACHE_TTL: Duration = Duration::from_secs(900);
const CACHE_MAX: usize = 128;
const COUNTS_MAX: usize = 512;
const QEMB_CACHE_TTL: Duration = Duration::from_secs(3600);
const QEMB_CACHE_MAX: usize = 512;

pub const MOOD_TITLES: &[(&str, &str)] = &[
    ("morning", "Утро"),
    ("focus", "Фокус"),
    ("evening_chill", "Вечер"),
    ("party", "Вечеринка"),
    ("night", "Ночь"),
    ("drive", "В дорогу"),
];

#[derive(Debug, Clone)]
pub struct MixMeta {
    pub id: String,
    pub title: String,
    pub subtitle: Option<String>,
    pub kind: String,
    pub track_count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnknownMix;

impl std::fmt::Display for UnknownMix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("unknown mix")
    }
}

impl std::error::Error for UnknownMix {}

type TimedCache<T> = Arc<Mutex<LruCache<String, (Instant, T)>>>;

/// Stateful recommendation engine with bounded LRU caches.
#[derive(Clone)]
pub struct RecEngine {
    mix_cache: TimedCache<Vec<Scored>>,
    counts: Arc<Mutex<LruCache<String, i64>>>,
    qemb_cache: TimedCache<Vec<f32>>,
}

impl Default for RecEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl RecEngine {
    pub fn new() -> Self {
        Self {
            mix_cache: Arc::new(Mutex::new(LruCache::new(
                NonZeroUsize::new(CACHE_MAX).expect("non-zero"),
            ))),
            counts: Arc::new(Mutex::new(LruCache::new(
                NonZeroUsize::new(COUNTS_MAX).expect("non-zero"),
            ))),
            qemb_cache: Arc::new(Mutex::new(LruCache::new(
                NonZeroUsize::new(QEMB_CACHE_MAX).expect("non-zero"),
            ))),
        }
    }

    pub fn clear_cache(&self) {
        if let Ok(mut g) = self.mix_cache.lock() {
            g.clear();
        }
        if let Ok(mut g) = self.counts.lock() {
            g.clear();
        }
        if let Ok(mut g) = self.qemb_cache.lock() {
            g.clear();
        }
    }

    fn cache_get(&self, key: &str) -> Option<Vec<Scored>> {
        let mut g = self.mix_cache.lock().ok()?;
        let (ts, items) = g.get(key)?;
        if ts.elapsed() < CACHE_TTL {
            Some(items.clone())
        } else {
            g.pop(key);
            None
        }
    }

    fn cache_set(&self, key: String, items: Vec<Scored>) {
        if let Ok(mut g) = self.mix_cache.lock() {
            g.put(key, (Instant::now(), items));
        }
    }

    fn count_get(&self, user_id: i32, mix_id: &str) -> Option<i64> {
        let key = format!("{user_id}:{mix_id}");
        self.counts.lock().ok()?.get(&key).copied()
    }

    fn count_set(&self, user_id: i32, mix_id: &str, count: i64) {
        let key = format!("{user_id}:{mix_id}");
        if let Ok(mut g) = self.counts.lock() {
            g.put(key, count);
        }
    }

    async fn embed_query(
        &self,
        settings: &Settings,
        http: &reqwest::Client,
        text: &str,
    ) -> Option<Vec<f32>> {
        let clean = text.trim();
        let url = settings.giga_embeddings_url.trim();
        if clean.is_empty() || url.is_empty() {
            return None;
        }
        let key = clean.to_lowercase();
        if let Ok(mut g) = self.qemb_cache.lock()
            && let Some((ts, vec)) = g.get(&key)
            && ts.elapsed() < QEMB_CACHE_TTL
        {
            return Some(vec.clone());
        }
        let timeout = Duration::from_secs_f64(settings.giga_embeddings_timeout.clamp(0.5, 3.0));
        let resp = http
            .post(url)
            .timeout(timeout)
            .json(&json!({ "input": [clean] }))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let body: Value = resp.json().await.ok()?;
        let arr = body.pointer("/data/0/embedding")?.as_array()?;
        let vec: Vec<f32> = arr
            .iter()
            .filter_map(|v| v.as_f64().map(|f| f as f32))
            .collect();
        if vec.is_empty() {
            return None;
        }
        if let Ok(mut g) = self.qemb_cache.lock() {
            g.put(key, (Instant::now(), vec.clone()));
        }
        Some(vec)
    }

    pub async fn list_mixes(&self, pool: &PgPool, user_id: i32) -> Vec<MixMeta> {
        let profile = load_profile(pool, user_id).await;
        let mut items = vec![
            MixMeta {
                id: "personal".to_owned(),
                title: "Для тебя".to_owned(),
                subtitle: Some("По твоим прослушиваниям".to_owned()),
                kind: "personal".to_owned(),
                track_count: 40,
            },
            MixMeta {
                id: "discovery".to_owned(),
                title: "Открытия".to_owned(),
                subtitle: Some("То, что ты давно не слушал".to_owned()),
                kind: "discovery".to_owned(),
                track_count: 40,
            },
        ];

        for &(preset, title) in MOOD_TITLES {
            items.push(MixMeta {
                id: format!("mood:{preset}"),
                title: title.to_owned(),
                subtitle: Some("Плейлист настроения".to_owned()),
                kind: "mood".to_owned(),
                track_count: 30,
            });
        }

        let local_genres: HashSet<String> = sqlx::query_scalar::<_, String>(
            r#"
            SELECT unnest(t.genres_norm) AS fam
            FROM tracks t
            WHERE EXISTS (
                SELECT 1 FROM track_sources s
                WHERE s.track_id = t.id AND s.connector = 'local' AND s.available
            )
            GROUP BY 1
            HAVING COUNT(DISTINCT t.id) >= 3
            "#,
        )
        .fetch_all(pool)
        .await
        .unwrap_or_default()
        .into_iter()
        .collect();

        let mut top_genres: Vec<(&String, &f64)> = profile.genres.iter().collect();
        top_genres.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (g, _) in top_genres
            .into_iter()
            .filter(|(g, _)| local_genres.is_empty() || local_genres.contains(*g))
            .take(3)
        {
            items.push(MixMeta {
                id: format!("genre:{g}"),
                title: title_case(g),
                subtitle: Some("Твой жанр".to_owned()),
                kind: "genre".to_owned(),
                track_count: 30,
            });
        }

        let mut top_artists: Vec<(&String, &f64)> = profile.artists.iter().collect();
        top_artists.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
        let art_names: Vec<String> = top_artists
            .into_iter()
            .take(8)
            .map(|(n, _)| n.clone())
            .collect();
        if !art_names.is_empty() {
            let rows = sqlx::query(
                r#"
                SELECT a.id, lower(a.name) AS lname
                FROM artists a
                JOIN track_artists ta ON ta.artist_id = a.id
                JOIN tracks t ON t.id = ta.track_id
                WHERE lower(a.name) = ANY($1)
                  AND EXISTS (
                      SELECT 1 FROM track_sources s
                      WHERE s.track_id = t.id AND s.connector = 'local' AND s.available
                  )
                GROUP BY a.id, lower(a.name)
                HAVING COUNT(DISTINCT t.id) >= 2
                "#,
            )
            .bind(&art_names)
            .fetch_all(pool)
            .await
            .unwrap_or_default();
            let mut by_name: HashMap<String, i64> = HashMap::new();
            for r in rows {
                if let (Ok(id), Ok(ln)) =
                    (r.try_get::<i64, _>("id"), r.try_get::<String, _>("lname"))
                {
                    by_name.insert(ln, id);
                }
            }
            let mut added = 0usize;
            for name in &art_names {
                if let Some(&aid) = by_name.get(name) {
                    items.push(MixMeta {
                        id: format!("artist:{aid}"),
                        title: title_case(name),
                        subtitle: Some("Любимый артист".to_owned()),
                        kind: "artist".to_owned(),
                        track_count: 30,
                    });
                    added += 1;
                    if added >= 3 {
                        break;
                    }
                }
            }
        }

        for it in &mut items {
            if let Some(c) = self.count_get(user_id, &it.id) {
                it.track_count = c;
            }
        }
        items
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn build(
        &self,
        pool: &PgPool,
        settings: &Settings,
        http: &reqwest::Client,
        user_id: i32,
        mix_id: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<Scored>, UnknownMix> {
        let day_key = Utc::now().format("%Y-%m-%d").to_string();
        let cache_key = format!("{user_id}:{mix_id}:{day_key}");
        let all = if let Some(cached) = self.cache_get(&cache_key) {
            cached
        } else {
            let built = self.assemble(pool, settings, http, user_id, mix_id).await?;
            self.count_set(user_id, mix_id, built.len() as i64);
            self.cache_set(cache_key, built.clone());
            built
        };
        let start = offset.min(all.len());
        let end = (start + limit).min(all.len());
        Ok(all[start..end].to_vec())
    }

    async fn assemble(
        &self,
        pool: &PgPool,
        settings: &Settings,
        http: &reqwest::Client,
        user_id: i32,
        mix_id: &str,
    ) -> Result<Vec<Scored>, UnknownMix> {
        let (kind, arg) = match mix_id.split_once(':') {
            Some((k, a)) => (k, Some(a)),
            None => (mix_id, None),
        };
        let profile = load_profile(pool, user_id).await;
        let seed = stable_seed(&format!(
            "{user_id}:{mix_id}:{}",
            Utc::now().format("%Y-%m-%d")
        ));

        match kind {
            "personal" => {
                let params = load_profile_params(pool, "default").await;
                let cands = collect(pool, user_id, &profile, 400)
                    .await
                    .unwrap_or_default();
                let scored = score_candidates(cands, &profile.context, &params, None, false);
                let explored = apply_exploration(scored, params.exploration, seed);
                let picked = diversify(explored, 40, params.max_per_artist, params.max_genre_share);
                Ok(sequence_playlist(picked, "wave", seed as usize, 3, 2, 80))
            }
            "discovery" => {
                let params = load_profile_params(pool, "default").await;
                let cands = collect(pool, user_id, &profile, 450)
                    .await
                    .unwrap_or_default();
                let scored = score_candidates(cands, &profile.context, &params, None, true);
                let picked = diversify(scored, 40, params.max_per_artist, params.max_genre_share);
                Ok(sequence_discovery(picked, Vec::new()))
            }
            "mood" => {
                let preset = arg.ok_or(UnknownMix)?;
                if !MOOD_TITLES.iter().any(|&(p, _)| p == preset) {
                    return Err(UnknownMix);
                }
                let plan = plan_for_mood(preset);
                let params = load_profile_params(pool, preset).await;
                let qv = self.embed_query(settings, http, &plan.semantic_query).await;
                let cands = collect_for_request(pool, user_id, &profile, &plan, qv.as_deref(), 400)
                    .await
                    .unwrap_or_default();
                let scored = score_candidates(cands, &profile.context, &params, Some(&plan), false);
                let filtered = enforce_relevance_floor(scored, 0.25, 10);
                let picked = diversify(filtered, 30, params.max_per_artist, 1.0);
                Ok(sequence_playlist(
                    picked,
                    &plan.arc,
                    seed as usize,
                    3,
                    2,
                    80,
                ))
            }
            "genre" => {
                let slug = arg.ok_or(UnknownMix)?.trim().to_lowercase();
                if slug.is_empty() {
                    return Err(UnknownMix);
                }
                let mut plan = crate::llm::QueryPlan {
                    intent: "genre_style".to_owned(),
                    include_genres: vec![slug.clone()],
                    taste_blend: 0.35,
                    ..Default::default()
                };
                plan.semantic_query = slug;
                let params = load_profile_params(pool, "default").await;
                let cands = collect_for_request(pool, user_id, &profile, &plan, None, 350)
                    .await
                    .unwrap_or_default();
                let scored = score_candidates(cands, &profile.context, &params, Some(&plan), false);
                let picked = diversify(scored, 30, params.max_per_artist, 1.0);
                Ok(sequence_playlist(picked, "wave", seed as usize, 3, 2, 80))
            }
            "artist" => {
                let aid: i64 = arg.ok_or(UnknownMix)?.parse().map_err(|_| UnknownMix)?;
                let artist_name: Option<String> =
                    sqlx::query_scalar("SELECT name FROM artists WHERE id = $1")
                        .bind(aid)
                        .fetch_optional(pool)
                        .await
                        .ok()
                        .flatten();
                let Some(name) = artist_name else {
                    return Err(UnknownMix);
                };
                let plan = crate::llm::QueryPlan {
                    intent: "similar_to".to_owned(),
                    reference_artists: vec![name],
                    taste_blend: 0.25,
                    ..Default::default()
                };
                let params = load_profile_params(pool, "default").await;
                let cands = collect_for_request(pool, user_id, &profile, &plan, None, 300)
                    .await
                    .unwrap_or_default();
                let scored = score_candidates(cands, &profile.context, &params, Some(&plan), false);
                let picked = diversify(scored, 30, 4, 1.0);
                Ok(sequence_playlist(picked, "wave", seed as usize, 2, 2, 80))
            }
            "radio" => {
                let tid: i64 = arg.ok_or(UnknownMix)?.parse().map_err(|_| UnknownMix)?;
                Ok(self.similar(pool, user_id, tid, 40).await)
            }
            _ => Err(UnknownMix),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn prompt_mix_with_plan(
        &self,
        pool: &PgPool,
        settings: &Settings,
        http: &reqwest::Client,
        user_id: i32,
        prompt: &str,
        size: usize,
        plan: &crate::llm::QueryPlan,
    ) -> Vec<Scored> {
        let requested = if size == 0 { plan.size } else { size };
        let cap = requested.clamp(1, 100);
        let profile = load_profile(pool, user_id).await;
        let qv = self.embed_query(settings, http, &plan.semantic_query).await;
        let params = load_profile_params(pool, &plan.preset).await;
        let cands = collect_for_request(pool, user_id, &profile, plan, qv.as_deref(), 450)
            .await
            .unwrap_or_default();
        let scored = score_candidates(cands, &profile.context, &params, Some(plan), false);
        let constrained = filter_plan_candidates(scored, plan, cap.min(8));
        let filtered = enforce_relevance_floor(constrained, 0.20, cap.min(8));
        let day = Utc::now().format("%Y-%m-%d");
        let seed = stable_seed(&format!("{user_id}:prompt:{prompt}:{day}"));
        let picked = diversify(filtered, cap, params.max_per_artist, params.max_genre_share);
        sequence_playlist(picked, &plan.arc, seed as usize, 3, 2, 80)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn prompt_mix(
        &self,
        pool: &PgPool,
        settings: &Settings,
        http: &reqwest::Client,
        user_id: i32,
        prompt: &str,
        size: usize,
        overrides: &LlmOverrides,
    ) -> Vec<Scored> {
        let plan = plan_for(pool, settings, http, prompt, overrides).await;
        self.prompt_mix_with_plan(pool, settings, http, user_id, prompt, size, &plan)
            .await
    }

    /// Explain how a prompt is planned and scored (used by admin `/recommendations/explain-prompt`).
    #[allow(clippy::too_many_arguments)]
    pub async fn explain_prompt(
        &self,
        pool: &PgPool,
        settings: &Settings,
        http: &reqwest::Client,
        user_id: i32,
        prompt: &str,
        size: usize,
        overrides: &LlmOverrides,
    ) -> Value {
        let plan = plan_for(pool, settings, http, prompt, overrides).await;
        let items = self
            .prompt_mix_with_plan(pool, settings, http, user_id, prompt, size, &plan)
            .await;
        let preview: Vec<Value> = items
            .iter()
            .take(25)
            .map(|it| {
                json!({
                    "trackId": it.candidate.track_id.to_string(),
                    "artist": it.candidate.artist,
                    "genre": it.candidate.genre,
                    "score": it.score,
                    "reasonCode": it.reason_code,
                    "reason": reason_text(it),
                    "breakdown": it.breakdown,
                })
            })
            .collect();
        json!({
            "prompt": prompt,
            "plan": plan,
            "count": items.len(),
            "items": preview,
        })
    }

    pub async fn similar(
        &self,
        pool: &PgPool,
        user_id: i32,
        track_id: i64,
        limit: usize,
    ) -> Vec<Scored> {
        let profile = load_profile(pool, user_id).await;
        let mut ids = Vec::new();
        let mut seen = HashSet::new();

        let cooc = cooc_neighbours_with_weight(pool, user_id, &[track_id], 80).await;
        for id in cooc.keys() {
            if *id != track_id && seen.insert(*id) {
                ids.push(*id);
            }
        }
        for id in audio_neighbours(pool, user_id, track_id, 100).await {
            if id != track_id && seen.insert(id) {
                ids.push(id);
            }
        }
        let text_sims = text_neighbours_with_sim(pool, user_id, track_id, 100).await;
        for id in text_sims.keys() {
            if *id != track_id && seen.insert(*id) {
                ids.push(*id);
            }
        }
        for id in same_artist_or_genre(pool, user_id, track_id, 100).await {
            if id != track_id && seen.insert(id) {
                ids.push(id);
            }
        }
        if ids.is_empty() {
            return Vec::new();
        }
        let mut cands = hydrate(
            pool,
            user_id,
            &profile,
            &ids,
            &HashMap::new(),
            &HashMap::new(),
        )
        .await
        .unwrap_or_default();
        let seed_cand = hydrate(
            pool,
            user_id,
            &profile,
            &[track_id],
            &HashMap::new(),
            &HashMap::new(),
        )
        .await
        .unwrap_or_default()
        .into_iter()
        .next();
        for c in &mut cands {
            if let Some(&cw) = cooc.get(&c.track_id) {
                c.cooc = Some(cw);
            }
            if let Some(&ts) = text_sims.get(&c.track_id) {
                c.sim_text = Some(ts);
            }
            if let (Some(sc), Some(cv)) = (
                seed_cand.as_ref().and_then(|s| s.vec.as_deref()),
                c.vec.as_deref(),
            ) {
                c.sim_audio = cosine(sc, cv);
            }
        }
        let params = load_profile_params(pool, "default").await;
        let scored = score_candidates(cands, &profile.context, &params, None, false);
        diversify(scored, limit, params.max_per_artist, 1.0)
    }

    /// Recommendation-aware shuffle preserving the exact input multiset.
    /// `smartness` in `0..=10`: `0` = pure unbiased random (Fisher-Yates),
    /// `10` = full seeded smart shuffle (strongly anchors first 10 tracks to seed
    /// and smoothly decays across 11..=18 into personalized shuffle).
    pub async fn smart_shuffle(
        &self,
        pool: &PgPool,
        user_id: i32,
        track_ids: &[i64],
        seed_track_id: Option<i64>,
        seed: Option<i64>,
        smartness: u8,
    ) -> Vec<i64> {
        if track_ids.len() <= 2 {
            return track_ids.to_vec();
        }
        let smartness = smartness.min(10);
        let eff_seed: u64 = seed
            .map(|s| s as u64)
            .unwrap_or_else(|| stable_seed(&Uuid::new_v4().to_string()));
        if smartness == 0 {
            return fisher_yates_shuffle(track_ids, eff_seed);
        }
        let profile = load_profile(pool, user_id).await;
        let params = load_profile_params(pool, "default").await;

        let mut unique_ids = Vec::new();
        let mut counts_by_id: HashMap<i64, usize> = HashMap::new();
        for &tid in track_ids {
            let entry = counts_by_id.entry(tid).or_insert(0);
            if *entry == 0 {
                unique_ids.push(tid);
            }
            *entry += 1;
        }

        // Always hydrate seed_track_id even when omitted from `track_ids`.
        let mut hydrate_ids = unique_ids.clone();
        if let Some(stid) = seed_track_id
            && !counts_by_id.contains_key(&stid)
        {
            hydrate_ids.push(stid);
        }

        let hydrated = hydrate(
            pool,
            user_id,
            &profile,
            &hydrate_ids,
            &HashMap::new(),
            &HashMap::new(),
        )
        .await
        .unwrap_or_default();
        let mut by_id: HashMap<i64, Candidate> =
            hydrated.into_iter().map(|c| (c.track_id, c)).collect();

        let (seed_cand, audio_nbr_score, text_nbr_sim, cooc_sim) = match seed_track_id {
            Some(stid) => {
                let sc = by_id.get(&stid).cloned();
                let audio_nbrs = audio_neighbours(pool, user_id, stid, 80).await;
                let a_len = audio_nbrs.len().max(1) as f64;
                let a_map: HashMap<i64, f64> = audio_nbrs
                    .into_iter()
                    .enumerate()
                    .map(|(idx, id)| (id, (1.0 - idx as f64 / a_len).clamp(0.15, 1.0)))
                    .collect();
                let t_map = text_neighbours_with_sim(pool, user_id, stid, 80).await;
                let c_raw = cooc_neighbours_with_weight(pool, user_id, &[stid], 80).await;
                let c_max = c_raw.values().copied().fold(0.0_f64, f64::max).max(1.0);
                let c_map: HashMap<i64, f64> = c_raw
                    .into_iter()
                    .map(|(id, w)| (id, (w / c_max).clamp(0.0, 1.0)))
                    .collect();
                (sc, a_map, t_map, c_map)
            }
            None => (None, HashMap::new(), HashMap::new(), HashMap::new()),
        };

        let mut cands = Vec::with_capacity(unique_ids.len());
        for &tid in &unique_ids {
            let mut c = by_id.remove(&tid).unwrap_or(Candidate {
                track_id: tid,
                has_features: false,
                ..Default::default()
            });
            if let (Some(sc), Some(cv)) = (
                seed_cand.as_ref().and_then(|s| s.vec.as_deref()),
                c.vec.as_deref(),
            ) {
                c.sim_audio = cosine(sc, cv);
            }
            cands.push(c);
        }

        let ordered = rank_seeded_shuffle(
            cands,
            seed_cand.as_ref(),
            &profile.context,
            &params,
            &audio_nbr_score,
            &text_nbr_sim,
            &cooc_sim,
            eff_seed,
            smartness,
        );

        let mut out = Vec::with_capacity(track_ids.len());
        for item in ordered {
            let n = counts_by_id.remove(&item.candidate.track_id).unwrap_or(1);
            for _ in 0..n {
                out.push(item.candidate.track_id);
            }
        }
        out
    }
}

fn composite_seed_similarity(
    cand: &Candidate,
    seed: &Candidate,
    audio_nbr_score: &HashMap<i64, f64>,
    text_nbr_sim: &HashMap<i64, f64>,
    cooc_sim: &HashMap<i64, f64>,
) -> f64 {
    if cand.track_id == seed.track_id {
        return 1.0;
    }
    let mut acc = 0.0_f64;
    let mut w_sum = 0.0_f64;

    // 1. Audio vector similarity or neighbor rank
    let audio_sim = match (seed.vec.as_deref(), cand.vec.as_deref()) {
        (Some(sv), Some(cv)) if !sv.is_empty() && sv.len() == cv.len() => {
            cosine(sv, cv).map(|v| ((v + 1.0) * 0.5).clamp(0.0, 1.0))
        }
        _ => audio_nbr_score.get(&cand.track_id).copied(),
    };
    if let Some(a) = audio_sim {
        acc += 0.35 * a;
        w_sum += 0.35;
    }

    // 2. Semantic text neighbor similarity
    if let Some(&ts) = text_nbr_sim.get(&cand.track_id) {
        acc += 0.20 * ((ts + 1.0) * 0.5).clamp(0.0, 1.0);
        w_sum += 0.20;
    }

    // 3. Co-occurrence similarity
    if let Some(&cs) = cooc_sim.get(&cand.track_id) {
        acc += 0.20 * cs.clamp(0.0, 1.0);
        w_sum += 0.20;
    }

    // 4. Shared genre / mood / artist affinity
    let mut tag_hits = 0.0_f64;
    let mut tag_checks = 0.0_f64;
    if !seed.genres.is_empty() {
        tag_checks += 1.0;
        let hit = cand
            .genres
            .iter()
            .any(|g| seed.genres.iter().any(|sg| sg.eq_ignore_ascii_case(g)));
        if hit {
            tag_hits += 1.0;
        }
    }
    if !seed.moods.is_empty() {
        tag_checks += 1.0;
        let overlap = cand
            .moods
            .iter()
            .filter(|m| seed.moods.iter().any(|sm| sm.eq_ignore_ascii_case(m)))
            .count();
        tag_hits += (overlap as f64 / seed.moods.len() as f64).clamp(0.0, 1.0);
    }
    if tag_checks > 0.0 {
        acc += 0.15 * (tag_hits / tag_checks);
        w_sum += 0.15;
    }
    if !seed.artists.is_empty()
        && cand
            .artists
            .iter()
            .any(|a| seed.artists.iter().any(|sa| sa.eq_ignore_ascii_case(a)))
    {
        acc += 0.12;
        w_sum += 0.12;
    }

    // 5. BPM & energy proximity
    if let (Some(sb), Some(cb)) = (seed.bpm, cand.bpm) {
        let diff = octave_bpm_diff(cb, sb);
        acc += 0.08 * (-(diff / 30.0).powi(2)).exp();
        w_sum += 0.08;
    }
    if let (Some(se), Some(ce)) = (seed.energy, cand.energy) {
        acc += 0.08 * (1.0 - (ce - se).abs()).clamp(0.0, 1.0);
        w_sum += 0.08;
    }

    if w_sum > 0.0 {
        (acc / w_sum).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn deterministic_jitter(seed: u64, track_id: i64) -> f64 {
    let mut x = seed ^ (track_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x as f64) / (u64::MAX as f64)
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn fisher_yates_shuffle(track_ids: &[i64], seed: u64) -> Vec<i64> {
    let mut out = track_ids.to_vec();
    let mut st = seed;
    for i in (1..out.len()).rev() {
        let j = (splitmix64_next(&mut st) % ((i + 1) as u64)) as usize;
        out.swap(i, j);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn rank_seeded_shuffle(
    cands: Vec<Candidate>,
    seed_cand: Option<&Candidate>,
    ctx: &crate::profile::UserContext,
    params: &ScoreParams,
    audio_nbr_score: &HashMap<i64, f64>,
    text_nbr_sim: &HashMap<i64, f64>,
    cooc_sim: &HashMap<i64, f64>,
    eff_seed: u64,
    smartness: u8,
) -> Vec<Scored> {
    let smartness = smartness.min(10);
    let s = (smartness as f64) / 10.0;
    let base_exploration = params.exploration.max(0.25);
    let eff_exploration = if smartness == 10 {
        base_exploration
    } else {
        (base_exploration * s + 0.95 * (1.0 - s)).clamp(0.25, 0.95)
    };

    let scored = score_candidates(cands, ctx, params, None, false);
    if smartness == 0 {
        let mut out = scored;
        let mut st = eff_seed;
        for i in (1..out.len()).rev() {
            let j = (splitmix64_next(&mut st) % ((i + 1) as u64)) as usize;
            out.swap(i, j);
        }
        return out;
    }
    let Some(sc) = seed_cand else {
        let explored = apply_exploration(scored, eff_exploration, eff_seed);
        return sequence_playlist(explored, "wave", eff_seed as usize, 3, 2, 80);
    };

    const CORE_LEN: usize = 10;
    const BRIDGE_LEN: usize = 8;

    let mut remaining: Vec<(Scored, f64, f64)> = scored
        .into_iter()
        .map(|it| {
            let sim = composite_seed_similarity(
                &it.candidate,
                sc,
                audio_nbr_score,
                text_nbr_sim,
                cooc_sim,
            );
            let jit = deterministic_jitter(eff_seed, it.candidate.track_id);
            (it, sim, jit)
        })
        .collect();

    let mut picked: Vec<Scored> = Vec::with_capacity(remaining.len());
    let mut prev_artist: Option<String> = sc.artists.first().map(|s| s.to_lowercase());
    let mut prev_energy: Option<f64> = sc.energy;
    let mut prev_tid: Option<i64> = Some(sc.track_id);

    // Phase 1: slots 0..10 (strongly anchored to seed track) + Phase 2: slots 10..18 (smooth bridge).
    let guided_slots = (CORE_LEN + BRIDGE_LEN).min(remaining.len());
    for slot in 0..guided_slots {
        let (w_seed, w_taste, w_jit) = if slot < CORE_LEN {
            let ws = 0.75 * s;
            let wt = 0.20 * s;
            (ws, wt, 1.0 - ws - wt)
        } else {
            let t = (slot - CORE_LEN) as f64 / (BRIDGE_LEN as f64);
            let ws_base = 0.40 * (1.0 - t) + 0.05 * t;
            let ws = ws_base * s;
            let wt = (1.0 - ws_base) * 0.75 * s;
            (ws, wt, 1.0 - ws - wt)
        };

        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (i, (it, sim, jit)) in remaining.iter().enumerate() {
            if prev_tid == Some(it.candidate.track_id) && remaining.len() > 1 {
                continue;
            }
            let art = it.candidate.artists.first().map(|s| s.to_lowercase());
            let art_pen = if prev_artist.is_some() && prev_artist == art && remaining.len() > 2 {
                0.18
            } else {
                0.0
            };
            let energy_bonus = match (prev_energy, it.candidate.energy) {
                (Some(pe), Some(ce)) => 0.04 * (1.0 - (ce - pe).abs()),
                _ => 0.0,
            };
            let val = w_seed * sim + w_taste * it.score + w_jit * jit + energy_bonus - art_pen;
            if val > best_val {
                best_val = val;
                best_idx = i;
            }
        }
        let (chosen, _, _) = remaining.swap_remove(best_idx);
        prev_artist = chosen.candidate.artists.first().map(|s| s.to_lowercase());
        prev_energy = chosen.candidate.energy.or(prev_energy);
        prev_tid = Some(chosen.candidate.track_id);
        picked.push(chosen);
    }

    // Phase 3: remaining tail via personalized Gumbel-Top-K shuffle.
    if !remaining.is_empty() {
        let tail_scored: Vec<Scored> = remaining.into_iter().map(|(it, _, _)| it).collect();
        let explored = apply_exploration(tail_scored, eff_exploration, eff_seed);
        let sequenced = sequence_playlist(explored, "wave", eff_seed as usize, 3, 2, 80);
        picked.extend(sequenced);
    }
    picked
}

async fn load_profile_params(pool: &PgPool, label: &str) -> ScoreParams {
    let raw: Option<Value> =
        sqlx::query_scalar("SELECT params FROM scoring_profiles WHERE label = $1")
            .bind(label)
            .fetch_optional(pool)
            .await
            .ok()
            .flatten();
    match raw {
        Some(v) => ScoreParams::from_json(&v),
        None => ScoreParams::default(),
    }
}

pub fn reason_text(item: &Scored) -> String {
    let cand = &item.candidate;
    match item.reason_code.as_str() {
        "query_match" | "prompt_match" => {
            if let Some(ref vs) = cand.vibe_summary {
                let short = vs.split('|').next().unwrap_or("").trim();
                if !short.is_empty() {
                    let trunc: String = short.chars().take(65).collect();
                    return format!("По запросу · {trunc}");
                }
            }
            "Точное попадание в запрос".to_owned()
        }
        "mood_match" | "vibe_match" => "Подходит по темпу и настроению".to_owned(),
        "liked_artist" => match cand.artist.as_deref() {
            Some(a) if !a.is_empty() => format!("Потому что ты слушаешь {a}"),
            _ => "От любимого исполнителя".to_owned(),
        },
        "genre_match" => match cand.genre.as_deref() {
            Some(g) if !g.is_empty() => format!("Жанр: {g}"),
            _ => "Близкий жанр".to_owned(),
        },
        "rediscover" => {
            if cand.plays > 0 {
                "Давно не слушал".to_owned()
            } else {
                "Из твоих плейлистов".to_owned()
            }
        }
        "similar_sound" => "Похоже по звучанию".to_owned(),
        "similar_lyrics" => "Похоже по смыслу и настроению".to_owned(),
        "explore" => "В тему из каталога".to_owned(),
        _ => "Новое для тебя".to_owned(),
    }
}

fn stable_seed(input: &str) -> u64 {
    let digest = Sha256::digest(input.as_bytes());
    u64::from_le_bytes(digest[..8].try_into().expect("8 bytes"))
}

fn title_case(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::preset_for_prompt;

    #[test]
    fn mood_titles_includes_drive() {
        assert_eq!(MOOD_TITLES.len(), 6);
        assert!(
            MOOD_TITLES
                .iter()
                .any(|&(k, v)| k == "drive" && v == "В дорогу")
        );
        assert_eq!(preset_for_prompt("музыка в дорогу на трассу"), "drive");
        let p = plan_for_mood("drive");
        assert_eq!(p.preset, "drive");
        assert_eq!(p.hard_bounds.get("energy_min").copied(), Some(0.42));
    }

    #[test]
    fn seeded_smart_shuffle_anchors_first_ten_tracks_even_when_seed_absent() {
        let seed_track = Candidate {
            track_id: 999,
            artists: vec!["SeedArtist".to_owned()],
            genres: vec!["synthwave".to_owned()],
            moods: vec!["nocturnal".to_owned(), "energetic".to_owned()],
            bpm: Some(120.0),
            energy: Some(0.75),
            vec: Some(vec![1.0, 0.0, 0.0, 0.0]),
            ..Default::default()
        };
        let mut pool = Vec::new();
        // 10 tracks closely matching seed (IDs 1..=10), 15 orthogonal tracks (IDs 101..=115)
        for i in 1..=10 {
            pool.push(Candidate {
                track_id: i,
                artists: vec![format!("CloseArt{i}")],
                genres: vec!["synthwave".to_owned()],
                moods: vec!["nocturnal".to_owned(), "energetic".to_owned()],
                bpm: Some(118.0 + (i as f64) * 0.4),
                energy: Some(0.74),
                vec: Some(vec![0.98, 0.1, 0.0, 0.0]),
                ..Default::default()
            });
        }
        for i in 101..=115 {
            pool.push(Candidate {
                track_id: i,
                artists: vec![format!("FarArt{i}")],
                genres: vec!["classical".to_owned()],
                moods: vec!["calm".to_owned()],
                bpm: Some(65.0),
                energy: Some(0.15),
                vec: Some(vec![0.0, 1.0, 0.0, 0.0]),
                ..Default::default()
            });
        }

        let ordered = rank_seeded_shuffle(
            pool,
            Some(&seed_track),
            &crate::profile::UserContext::default(),
            &ScoreParams::default(),
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            42,
            10,
        );
        assert_eq!(ordered.len(), 25);
        let first_10_close = ordered
            .iter()
            .take(10)
            .filter(|s| s.candidate.track_id <= 10)
            .count();
        assert_eq!(
            first_10_close, 10,
            "all first 10 tracks should match seed cluster"
        );
        for win in ordered.windows(2) {
            assert_ne!(win[0].candidate.track_id, win[1].candidate.track_id);
        }
    }

    #[test]
    fn shuffle_smartness_zero_is_unbiased_and_preserves_multiset() {
        let input: Vec<i64> = (1..=30).chain([5, 5, 12]).collect();
        let a = fisher_yates_shuffle(&input, 1);
        let b = fisher_yates_shuffle(&input, 2);
        assert_ne!(a, b);
        assert_ne!(a, input);
        let mut sorted_in = input.clone();
        let mut sorted_a = a.clone();
        sorted_in.sort_unstable();
        sorted_a.sort_unstable();
        assert_eq!(sorted_in, sorted_a);
    }

    #[test]
    fn shuffle_smartness_five_mixes_close_and_far_tracks() {
        let seed_track = Candidate {
            track_id: 999,
            artists: vec!["SeedArtist".to_owned()],
            genres: vec!["synthwave".to_owned()],
            moods: vec!["nocturnal".to_owned()],
            bpm: Some(120.0),
            energy: Some(0.75),
            vec: Some(vec![1.0, 0.0, 0.0, 0.0]),
            ..Default::default()
        };
        let make_pool = || {
            let mut pool = Vec::new();
            for i in 1..=10 {
                pool.push(Candidate {
                    track_id: i,
                    artists: vec![format!("CloseArt{i}")],
                    genres: vec!["synthwave".to_owned()],
                    moods: vec!["nocturnal".to_owned()],
                    bpm: Some(120.0),
                    energy: Some(0.75),
                    vec: Some(vec![0.99, 0.05, 0.0, 0.0]),
                    ..Default::default()
                });
            }
            for i in 101..=130 {
                pool.push(Candidate {
                    track_id: i,
                    artists: vec![format!("FarArt{i}")],
                    genres: vec!["classical".to_owned()],
                    moods: vec!["calm".to_owned()],
                    bpm: Some(65.0),
                    energy: Some(0.15),
                    vec: Some(vec![0.0, 1.0, 0.0, 0.0]),
                    ..Default::default()
                });
            }
            pool
        };

        let mut seen_far_in_top10 = false;
        let mut top10_sets = std::collections::HashSet::new();
        for seed in 1..=8 {
            let ordered = rank_seeded_shuffle(
                make_pool(),
                Some(&seed_track),
                &crate::profile::UserContext::default(),
                &ScoreParams::default(),
                &HashMap::new(),
                &HashMap::new(),
                &HashMap::new(),
                seed,
                5,
            );
            assert_eq!(ordered.len(), 40);
            let top10: Vec<i64> = ordered
                .iter()
                .take(10)
                .map(|s| s.candidate.track_id)
                .collect();
            if top10.iter().any(|&id| id > 100) {
                seen_far_in_top10 = true;
            }
            top10_sets.insert(top10);
        }
        assert!(
            seen_far_in_top10,
            "smartness=5 should allow occasional far tracks into top 10"
        );
        assert!(
            top10_sets.len() >= 4,
            "smartness=5 should vary top 10 across seeds, got {} unique",
            top10_sets.len()
        );
    }
}
