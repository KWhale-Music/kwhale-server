//! Offline recommendation quality metrics and benchmark CLI (`kwhale-server eval-rec`).

use std::collections::HashSet;

use kwhale_core::config::Settings;
use serde_json::{Value, json};
use sqlx::{PgPool, Row as _};

use crate::llm::LlmOverrides;
use crate::mixes::RecEngine;

pub fn hit_rate(holdout_ids: &[i64], ranked_ids: &[i64], k: usize) -> f64 {
    if holdout_ids.is_empty() {
        return 0.0;
    }
    let top: HashSet<i64> = ranked_ids.iter().copied().take(k).collect();
    let hits = holdout_ids.iter().filter(|id| top.contains(id)).count();
    hits as f64 / holdout_ids.len() as f64
}

pub fn mean_percentile(holdout_ids: &[i64], ranked_ids: &[i64]) -> Option<f64> {
    if holdout_ids.is_empty() || ranked_ids.is_empty() {
        return None;
    }
    let n = ranked_ids.len() as f64;
    let mut vals = Vec::new();
    for hid in holdout_ids {
        if let Some(pos) = ranked_ids.iter().position(|x| x == hid) {
            vals.push(1.0 - (pos as f64 / n));
        }
    }
    (!vals.is_empty()).then(|| vals.iter().sum::<f64>() / vals.len() as f64)
}

pub fn jaccard(a: &[i64], b: &[i64]) -> f64 {
    let sa: HashSet<i64> = a.iter().copied().collect();
    let sb: HashSet<i64> = b.iter().copied().collect();
    let union = sa.union(&sb).count();
    if union == 0 {
        return 0.0;
    }
    sa.intersection(&sb).count() as f64 / union as f64
}

pub async fn event_metrics(pool: &PgPool, days: i32) -> Result<Value, sqlx::Error> {
    let rows = sqlx::query(
        r#"
        SELECT type, COUNT(*)::bigint AS n
        FROM events
        WHERE COALESCE(occurred_at, received_at) > NOW() - make_interval(days => $1)
        GROUP BY type
        "#,
    )
    .bind(days.max(1))
    .fetch_all(pool)
    .await?;
    let mut by_type = serde_json::Map::new();
    for r in rows {
        if let Ok(t) = r.try_get::<String, _>("type") {
            by_type.insert(t, json!(r.try_get::<i64, _>("n").unwrap_or(0)));
        }
    }
    Ok(json!({ "days": days, "events": by_type }))
}

pub async fn prompt_relevance(
    pool: &PgPool,
    settings: &Settings,
    http: &reqwest::Client,
    engine: &RecEngine,
    user_id: i32,
    prompt: &str,
    size: usize,
) -> Value {
    let items = engine
        .prompt_mix(
            pool,
            settings,
            http,
            user_id,
            prompt,
            size,
            &LlmOverrides::default(),
        )
        .await;
    let avg_rel = {
        let vals: Vec<f64> = items
            .iter()
            .filter_map(|x| x.breakdown.get("query_rel").copied())
            .collect();
        if vals.is_empty() {
            0.0
        } else {
            vals.iter().sum::<f64>() / vals.len() as f64
        }
    };
    let artists: HashSet<String> = items
        .iter()
        .filter_map(|x| x.candidate.artist.clone())
        .collect();
    json!({
        "prompt": prompt,
        "count": items.len(),
        "uniqueArtists": artists.len(),
        "avgQueryRelevance": (avg_rel * 10_000.0).round() / 10_000.0,
    })
}

pub async fn holdout(
    pool: &PgPool,
    settings: &Settings,
    http: &reqwest::Client,
    engine: &RecEngine,
    user_id: i32,
    k: usize,
) -> Value {
    let favs: Vec<i64> = sqlx::query_scalar(
        "SELECT track_id FROM favorites WHERE user_id = $1 ORDER BY created_at DESC LIMIT 20",
    )
    .bind(user_id)
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    let ranked: Vec<i64> = engine
        .build(pool, settings, http, user_id, "personal", 100, 0)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.candidate.track_id)
        .collect();
    json!({
        "holdoutSize": favs.len(),
        "rankedSize": ranked.len(),
        "hitRateAtK": hit_rate(&favs, &ranked, k),
        "meanPercentile": mean_percentile(&favs, &ranked),
    })
}

pub async fn benchmark_suite(
    pool: &PgPool,
    settings: &Settings,
    http: &reqwest::Client,
    engine: &RecEngine,
    user_id: i32,
) -> Value {
    let prompts = [
        "жёсткий русский рэп",
        "спокойный рок",
        "весёлый инди поп",
        "вечерний джаз без рэпа",
    ];
    let mut results = Vec::new();
    for p in prompts {
        results.push(prompt_relevance(pool, settings, http, engine, user_id, p, 20).await);
    }
    json!({
        "prompts": results,
        "holdout": holdout(pool, settings, http, engine, user_id, 20).await,
    })
}

pub async fn run_cli(
    pool: &PgPool,
    settings: &Settings,
    user: Option<i32>,
    prompt: Option<&str>,
    benchmark: bool,
    days: i32,
) -> Result<Value, sqlx::Error> {
    let http = reqwest::Client::new();
    let engine = RecEngine::new();
    let mut out = serde_json::Map::new();
    out.insert("events".to_owned(), event_metrics(pool, days).await?);
    if let Some(uid) = user {
        if let Some(p) = prompt {
            out.insert(
                "prompt".to_owned(),
                prompt_relevance(pool, settings, &http, &engine, uid, p, 20).await,
            );
        }
        if benchmark {
            out.insert(
                "benchmark".to_owned(),
                benchmark_suite(pool, settings, &http, &engine, uid).await,
            );
        } else {
            out.insert(
                "holdout".to_owned(),
                holdout(pool, settings, &http, &engine, uid, 20).await,
            );
        }
    }
    Ok(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_compute_expected_values() {
        assert!((hit_rate(&[1, 2], &[3, 1, 4], 2) - 0.5).abs() < 1e-6);
        assert!((jaccard(&[1, 2], &[2, 3]) - (1.0 / 3.0)).abs() < 1e-6);
        assert!(mean_percentile(&[1], &[1, 2, 3, 4]).unwrap() > 0.9);
    }
}
