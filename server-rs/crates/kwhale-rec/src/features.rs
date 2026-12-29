//! Audio-feature vectors and corpus Z-score normalization for the recommender.

use std::collections::HashMap;
use std::sync::{LazyLock, RwLock};

use serde_json::{Map, Value, json};
use sqlx::postgres::PgRow;
use sqlx::{PgPool, Row as _};

pub const MIN_KNOWN: usize = 4;
pub const STATS_ID: &str = "dsp_zscore_v2";
const Z_CLIP: f64 = 3.5;

/// Ordered feature specs: `(name, fallback_mean, fallback_std)`.
pub const FEATURE_SPECS: &[(&str, f64, f64)] = &[
    ("loudness_lufs", -10.5, 4.5),
    ("dynamic_complexity", 4.2, 2.0),
    ("bpm", 120.0, 26.0),
    ("beat_confidence", 0.65, 0.35),
    ("danceability", 0.45, 0.16),
    ("onset_rate", 3.5, 1.8),
    ("spectral_centroid", 2000.0, 900.0),
    ("spectral_rolloff", 4200.0, 2000.0),
    ("spectral_flux_log", 1.2, 0.8),
    ("spectral_flatness", 0.08, 0.08),
    ("spectral_contrast", 0.55, 0.18),
    ("zero_crossing_rate", 0.06, 0.04),
    ("dissonance", 0.40, 0.12),
    ("pitch_salience", 0.55, 0.15),
    ("bass_ratio", 0.35, 0.18),
    ("mid_ratio", 0.45, 0.15),
    ("energy", 0.55, 0.22),
    ("valence", 0.48, 0.22),
    ("mfcc_1", 45.0, 30.0),
    ("mfcc_2", -10.0, 22.0),
    ("mfcc_3", 10.0, 16.0),
    ("mfcc_4", -5.0, 14.0),
];

pub type CorpusStats = HashMap<String, (f64, f64)>;

static CORPUS_STATS_CACHE: LazyLock<RwLock<Option<CorpusStats>>> =
    LazyLock::new(|| RwLock::new(None));

pub fn default_stats() -> CorpusStats {
    FEATURE_SPECS
        .iter()
        .map(|&(name, mean, std)| (name.to_owned(), (mean, std)))
        .collect()
}

pub fn set_cached_stats(stats: Option<CorpusStats>) {
    if let Ok(mut g) = CORPUS_STATS_CACHE.write() {
        *g = stats;
    }
}

pub fn get_cached_stats() -> CorpusStats {
    if let Ok(g) = CORPUS_STATS_CACHE.read()
        && let Some(ref stats) = *g
    {
        return stats.clone();
    }
    default_stats()
}

/// Raw numeric DSP dimensions extracted from one `track_features` row.
#[derive(Debug, Clone, Default)]
pub struct RawDspRow {
    pub loudness_lufs: Option<f32>,
    pub dynamic_complexity: Option<f32>,
    pub bpm: Option<f32>,
    pub beat_confidence: Option<f32>,
    pub danceability: Option<f32>,
    pub onset_rate: Option<f32>,
    pub spectral_centroid: Option<f32>,
    pub spectral_rolloff: Option<f32>,
    pub spectral_flux: Option<f32>,
    pub energy: Option<f32>,
    pub valence: Option<f32>,
    pub mfcc_mean: Option<Vec<f32>>,
    pub dsp_extra: Option<Value>,
}

impl RawDspRow {
    pub fn from_pg_row(row: &PgRow) -> Self {
        Self {
            loudness_lufs: row.try_get("loudness_lufs").ok().flatten(),
            dynamic_complexity: row.try_get("dynamic_complexity").ok().flatten(),
            bpm: row.try_get("bpm").ok().flatten(),
            beat_confidence: row.try_get("beat_confidence").ok().flatten(),
            danceability: row.try_get("danceability").ok().flatten(),
            onset_rate: row.try_get("onset_rate").ok().flatten(),
            spectral_centroid: row.try_get("spectral_centroid").ok().flatten(),
            spectral_rolloff: row.try_get("spectral_rolloff").ok().flatten(),
            spectral_flux: row.try_get("spectral_flux").ok().flatten(),
            energy: row.try_get("energy").ok().flatten(),
            valence: row.try_get("valence").ok().flatten(),
            mfcc_mean: row.try_get("mfcc_mean").ok().flatten(),
            dsp_extra: row.try_get("dsp_extra").ok().flatten(),
        }
    }
}

fn json_f64(val: Option<&Value>) -> Option<f64> {
    let v = val?;
    let f = match v {
        Value::Number(n) => n.as_f64()?,
        Value::String(s) => s.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    f.is_finite().then_some(f)
}

pub fn extract_raw_dims(row: &RawDspRow) -> HashMap<&'static str, f64> {
    let mut out = HashMap::with_capacity(FEATURE_SPECS.len());
    let mut put = |k: &'static str, v: Option<f32>| {
        if let Some(x) = v {
            let f = f64::from(x);
            if f.is_finite() {
                out.insert(k, f);
            }
        }
    };

    put("loudness_lufs", row.loudness_lufs);
    put("dynamic_complexity", row.dynamic_complexity);
    put("bpm", row.bpm);
    put("beat_confidence", row.beat_confidence);
    put("danceability", row.danceability);
    put("onset_rate", row.onset_rate);
    put("spectral_centroid", row.spectral_centroid);
    put("spectral_rolloff", row.spectral_rolloff);
    put("energy", row.energy);
    put("valence", row.valence);

    if let Some(flux) = row.spectral_flux {
        let f = f64::from(flux);
        if f.is_finite() {
            out.insert("spectral_flux_log", f.max(0.0).ln_1p());
        }
    }

    if let Some(Value::Object(extra)) = row.dsp_extra.as_ref() {
        for key in [
            "spectral_flatness",
            "spectral_contrast",
            "zero_crossing_rate",
            "dissonance",
            "pitch_salience",
            "bass_ratio",
            "mid_ratio",
        ] {
            if let Some(f) = json_f64(extra.get(key)) {
                out.insert(key, f);
            }
        }
    }

    if let Some(ref mfcc) = row.mfcc_mean {
        let keys = ["mfcc_1", "mfcc_2", "mfcc_3", "mfcc_4"];
        for (i, &k) in keys.iter().enumerate() {
            let idx = i + 1; // skip mfcc[0]
            if let Some(&val) = mfcc.get(idx) {
                let f = f64::from(val);
                if f.is_finite() {
                    out.insert(k, f);
                }
            }
        }
    }

    out
}

/// Load Z-score stats from `rec_feature_stats`, falling back to domain priors.
pub async fn load_corpus_stats(pool: &PgPool) -> Result<CorpusStats, sqlx::Error> {
    let row = sqlx::query("SELECT stats FROM rec_feature_stats WHERE id = $1")
        .bind(STATS_ID)
        .fetch_optional(pool)
        .await?;
    let Some(r) = row else {
        return Ok(default_stats());
    };
    let stats_val: Option<Value> = r.try_get("stats").ok().flatten();
    let Some(Value::Object(raw)) = stats_val else {
        return Ok(default_stats());
    };
    let means = raw.get("means").and_then(Value::as_object);
    let stds = raw.get("stds").and_then(Value::as_object);
    let mut merged = default_stats();
    if let (Some(m_map), Some(s_map)) = (means, stds) {
        for &(name, _, _) in FEATURE_SPECS {
            if let (Some(m), Some(s)) = (json_f64(m_map.get(name)), json_f64(s_map.get(name)))
                && s > 1e-6
            {
                merged.insert(name.to_owned(), (m, s));
            }
        }
    }
    set_cached_stats(Some(merged.clone()));
    Ok(merged)
}

/// Compute corpus mean/std across all indexed tracks and persist to `rec_feature_stats`.
pub async fn recompute_corpus_stats(
    pool: &PgPool,
    min_rows: usize,
) -> Result<CorpusStats, sqlx::Error> {
    let rows = sqlx::query(
        r#"
        SELECT loudness_lufs, dynamic_complexity, bpm, beat_confidence, danceability,
               onset_rate, spectral_centroid, spectral_rolloff, spectral_flux,
               energy, valence, mfcc_mean, dsp_extra
        FROM track_features
        "#,
    )
    .fetch_all(pool)
    .await?;

    let mut buckets: HashMap<&'static str, Vec<f64>> = FEATURE_SPECS
        .iter()
        .map(|&(name, _, _)| (name, Vec::new()))
        .collect();
    for r in &rows {
        let dims = extract_raw_dims(&RawDspRow::from_pg_row(r));
        for (name, val) in dims {
            if let Some(b) = buckets.get_mut(name) {
                b.push(val);
            }
        }
    }

    let mut stats = default_stats();
    let mut means_json = Map::new();
    let mut stds_json = Map::new();
    for &(name, fb_mean, fb_std) in FEATURE_SPECS {
        let vals = buckets.get(name).map(Vec::as_slice).unwrap_or(&[]);
        if vals.len() >= min_rows {
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
            let std = var.sqrt();
            if std > 1e-6 {
                stats.insert(name.to_owned(), (mean, std));
                means_json.insert(name.to_owned(), json!((mean * 1e6).round() / 1e6));
                stds_json.insert(name.to_owned(), json!((std * 1e6).round() / 1e6));
                continue;
            }
        }
        means_json.insert(name.to_owned(), json!(fb_mean));
        stds_json.insert(name.to_owned(), json!(fb_std));
    }

    let payload = json!({
        "count": rows.len(),
        "means": means_json,
        "stds": stds_json,
    });
    sqlx::query(
        r#"
        INSERT INTO rec_feature_stats (id, stats, updated_at)
        VALUES ($1, $2, NOW())
        ON CONFLICT (id) DO UPDATE SET stats = EXCLUDED.stats, updated_at = NOW()
        "#,
    )
    .bind(STATS_ID)
    .bind(payload)
    .execute(pool)
    .await?;

    set_cached_stats(Some(stats.clone()));
    Ok(stats)
}

/// Z-score standardized, L2-normalized 22-dim audio vector; `None` if fewer than `MIN_KNOWN` dims exist.
pub fn feature_vector(row: &RawDspRow, stats: Option<&CorpusStats>) -> Option<Vec<f32>> {
    let dims = extract_raw_dims(row);
    if dims.len() < MIN_KNOWN {
        return None;
    }
    let fallback_owned;
    let active_stats = match stats {
        Some(s) => s,
        None => {
            fallback_owned = get_cached_stats();
            &fallback_owned
        }
    };

    let mut vec = Vec::with_capacity(FEATURE_SPECS.len());
    for &(name, fb_mean, fb_std) in FEATURE_SPECS {
        let Some(&val) = dims.get(name) else {
            vec.push(0.0_f64);
            continue;
        };
        let (mean, raw_std) = active_stats.get(name).copied().unwrap_or((fb_mean, fb_std));
        let std = if raw_std > 1e-6 { raw_std } else { fb_std };
        let z = ((val - mean) / std).clamp(-Z_CLIP, Z_CLIP);
        vec.push(z);
    }

    let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm <= 1e-9 {
        return None;
    }
    Some(
        vec.into_iter()
            .map(|v| (((v / norm) * 1e6).round() / 1e6) as f32)
            .collect(),
    )
}

/// Cosine similarity in `[-1, 1]`; `None` when empty or mismatched lengths.
pub fn cosine(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    if na == 0.0 || nb == 0.0 {
        return None;
    }
    Some(dot / (na.sqrt() * nb.sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_row_returns_none_and_populated_row_normalizes() {
        let sparse = RawDspRow {
            bpm: Some(120.0),
            ..Default::default()
        };
        assert!(feature_vector(&sparse, None).is_none());

        let populated = RawDspRow {
            loudness_lufs: Some(-8.0),
            bpm: Some(140.0),
            energy: Some(0.85),
            valence: Some(0.65),
            danceability: Some(0.70),
            mfcc_mean: Some(vec![-200.0, 60.0, -5.0, 15.0, 2.0]),
            dsp_extra: Some(json!({"bass_ratio": 0.52, "mid_ratio": 0.35})),
            ..Default::default()
        };
        let v = feature_vector(&populated, Some(&default_stats())).expect("vector");
        assert_eq!(v.len(), 22);
        let norm: f64 = v
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-3);
        assert!((cosine(&v, &v).unwrap() - 1.0).abs() < 1e-4);
    }
}
