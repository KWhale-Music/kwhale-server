//! Audio embedding helpers for `track_emb_audio` (`vector(512)`).

use crate::features::{CorpusStats, RawDspRow, feature_vector};

pub const EMBED_DIM: usize = 512;

/// Compute the default `dsp-zscore-v2` 22-dim normalized vector.
pub fn embed_dsp_zscore(features: &RawDspRow, stats: Option<&CorpusStats>) -> Option<Vec<f32>> {
    feature_vector(features, stats)
}

/// Zero-pad a vector to `EMBED_DIM` (512); cosine distance is invariant under zero-padding.
pub fn pad_to_column(mut vec: Vec<f32>) -> Result<Vec<f32>, String> {
    if vec.len() > EMBED_DIM {
        return Err(format!(
            "audio embedding has {} dims, column holds {EMBED_DIM}",
            vec.len()
        ));
    }
    vec.resize(EMBED_DIM, 0.0);
    Ok(vec)
}

/// Format a float vector as a pgvector SQL literal (`"[0.1,0.2,...]"`).
pub fn vec_literal(vec: &[f32]) -> String {
    let mut out = String::with_capacity(vec.len() * 8 + 2);
    out.push('[');
    for (i, &v) in vec.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let clean = if v.is_finite() { v } else { 0.0 };
        out.push_str(&format!("{clean:.6}"));
    }
    out.push(']');
    out
}

/// Parse a pgvector `vec::text` string (`"[0.1,0.2,...]"`) into `Vec<f32>`.
pub fn parse_vec_text(raw: &str) -> Option<Vec<f32>> {
    let trimmed = raw.trim().strip_prefix('[')?.strip_suffix(']')?;
    if trimmed.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let v = part.trim().parse::<f32>().ok()?;
        out.push(if v.is_finite() { v } else { 0.0 });
    }
    Some(out)
}
