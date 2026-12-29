//! Deterministic replacement engine v3 (no LLM, no STT, no RoFormer).
//!
//! Native Rust port of `app/services/replacement/engine_v3.py`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use kwhale_connectors::ConnectorRegistry;
use kwhale_core::config::Settings;
use kwhale_core::identity::identity_hash;
use kwhale_media::library;
use kwhale_media::lossless::{self, LOSSLESS_CODECS, LosslessAnalysis};
use regex::Regex;
use serde_json::{Value, json};
use sha1::{Digest as _, Sha1};
use sqlx::{PgPool, Row as _};
use tokio::sync::{Mutex, Semaphore, mpsc};
use uuid::Uuid;

use crate::connectors_v3::{
    ConnectorStreamAdapter, DownloadOutcome, SoulseekAdapter, SourceAdapter, is_audio_ext_no_dot,
    peer_sort_key,
};
use crate::media_utils::{ProbeInfo, ffprobe_info, sha256_file, tail_rms_db};
use crate::metadata_ref::{
    RegistryCatalogSearcher, SourceMetaRow, TrackInput, evaluate_metadata_gate, resolve_reference,
};
use crate::selection::{artist_sim, title_sim};
use crate::verifier::{self, AudioInputFile, EmbeddingStore, GigaAMRunner, VerifierConfig};

// Note: all valid DB lossless verdict values are mapped explicitly in `db_lossless_verdict`.

pub fn mime_by_ext(ext: &str) -> &'static str {
    match ext {
        ".flac" => "audio/flac",
        ".mp3" => "audio/mpeg",
        ".m4a" => "audio/mp4",
        ".aac" => "audio/aac",
        ".wav" => "audio/wav",
        ".ogg" => "audio/ogg",
        ".opus" => "audio/opus",
        ".aiff" => "audio/aiff",
        _ => "audio/mpeg",
    }
}

fn is_lossless_codec_str(codec: &str) -> bool {
    let low = codec.to_ascii_lowercase();
    LOSSLESS_CODECS.iter().any(|c| c.eq_ignore_ascii_case(&low))
}

fn tag_regexes() -> &'static [(&'static str, Regex)] {
    static LIST: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    LIST.get_or_init(|| {
        vec![
            (
                "explicit",
                Regex::new(r"(?i)\b(?:explicit|uncensored)\b").unwrap(),
            ),
            (
                "clean",
                Regex::new(r"(?i)\b(?:clean|radio\s*edit|censored)\b").unwrap(),
            ),
            (
                "remix",
                Regex::new(r"(?i)\b(?:remix|rework|bootleg)\b").unwrap(),
            ),
            ("live", Regex::new(r"(?i)\b(?:live|concert)\b").unwrap()),
            ("cover", Regex::new(r"(?i)\b(?:cover|karaoke)\b").unwrap()),
            ("slowed", Regex::new(r"(?i)\b(?:slowed|reverb)\b").unwrap()),
            (
                "speed_up",
                Regex::new(r"(?i)\b(?:speed\s*up|sped\s*up|spedup|nightcore)\b").unwrap(),
            ),
            (
                "instrumental",
                Regex::new(r"(?i)\b(?:instrumental|minus)\b").unwrap(),
            ),
            ("dirty", Regex::new(r"(?i)\bdirty\b").unwrap()),
        ]
    })
}

fn re_ext() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\.[A-Za-z0-9]{2,5}$").unwrap())
}

// ══════════════════════════════════════════════════════════════════════════════
// Pure pool functions (unit-testable without DB or network)
// ══════════════════════════════════════════════════════════════════════════════

pub fn slsk_basename_stem(filename: &str) -> String {
    let norm = filename.replace('\\', "/");
    let base = norm.rsplit('/').next().unwrap_or("");
    re_ext().replace(base, "").trim().to_owned()
}

pub fn tags_in_text(text: &str) -> HashMap<&'static str, bool> {
    tag_regexes()
        .iter()
        .map(|(k, rx)| (*k, rx.is_match(text)))
        .collect()
}

pub fn mode_duration_tol(mode: &str, settings: Option<&Settings>) -> f64 {
    match (mode, settings) {
        ("quality", Some(s)) => s.replacement_quality_dur_tol_s,
        ("quality", None) => 3.0,
        (_, Some(s)) => s.replacement_wrong_version_dur_tol_s,
        (_, None) => 5.0,
    }
}

pub fn prefilter_reason(
    cand: &Value,
    ref_dur: Option<f64>,
    mode: &str,
    ignored_sizes: Option<&HashSet<u64>>,
    settings: Option<&Settings>,
) -> Option<String> {
    let ext = cand.get("ext").and_then(Value::as_str).unwrap_or("");
    if !is_audio_ext_no_dot(ext) {
        return Some("non_audio_ext".to_owned());
    }
    let dur = cand
        .get("duration_sec")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    if dur > 0.0 && dur < 20.0 {
        return Some(format!("preview_under_20s:{dur:.1}"));
    }
    if let Some(ign) = ignored_sizes {
        let sz = cand
            .pointer("/origin/size")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if sz > 0 && ign.contains(&sz) {
            return Some("previously_rejected_size".to_owned());
        }
    }
    if let Some(rd) = ref_dur
        && rd > 0.0
        && dur > 0.0
    {
        let win = if mode == "uncensored" {
            (0.25 * rd).max(15.0)
        } else {
            mode_duration_tol(mode, settings)
        };
        if (dur - rd).abs() > win {
            return Some(format!(
                "declared_duration_outside_window:{dur:.1}_vs_{rd:.1}"
            ));
        }
    }
    None
}

pub fn priority_score(
    cand: &Value,
    clean_title: &str,
    clean_artists: &[String],
    ref_dur: Option<f64>,
    mode: &str,
    settings: Option<&Settings>,
) -> f64 {
    let is_slsk = cand.get("source").and_then(Value::as_str) == Some("soulseek");
    let origin_fn = cand
        .pointer("/origin/filename")
        .and_then(Value::as_str)
        .or_else(|| cand.get("title").and_then(Value::as_str))
        .unwrap_or("");
    let basename = slsk_basename_stem(origin_fn);
    let cand_title = cand.get("title").and_then(Value::as_str).unwrap_or("");
    let title_text = if is_slsk {
        basename.as_str()
    } else {
        cand_title
    };

    let t_sim = title_sim(clean_title, title_text);
    let a_sim = if is_slsk {
        artist_sim(clean_artists, &[], &basename)
    } else {
        let artists: Vec<String> = cand
            .get("artists")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        artist_sim(clean_artists, &artists, "")
    };

    let mut score = 40.0 * t_sim + 25.0 * a_sim;
    let dur = cand
        .get("duration_sec")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    if let Some(rd) = ref_dur
        && rd > 0.0
        && dur > 0.0
    {
        let win = if mode == "uncensored" {
            (0.25 * rd).max(15.0)
        } else {
            (mode_duration_tol(mode, settings) * 3.0).max(8.0)
        };
        let closeness = (1.0 - (dur - rd).abs() / win).max(0.0);
        score += 20.0 * closeness;
    }

    let orig_stem = slsk_basename_stem(
        cand.pointer("/origin/filename")
            .and_then(Value::as_str)
            .unwrap_or(""),
    );
    let tags = tags_in_text(&format!("{title_text} {orig_stem}"));
    let has = |k: &str| tags.get(k).copied().unwrap_or(false);

    if mode == "uncensored" {
        if has("explicit") || has("dirty") {
            score += 18.0;
        }
        if has("clean") {
            score -= 22.0;
        }
    } else if mode == "wrong_version" {
        if has("explicit") || has("dirty") {
            score += 6.0;
        }
        if has("clean") {
            score -= 4.0;
        }
    }
    if has("remix") {
        score -= if mode != "uncensored" { 35.0 } else { 16.0 };
    }
    if has("live") {
        score -= if mode != "uncensored" { 35.0 } else { 14.0 };
    }
    if has("cover") {
        score -= if mode != "uncensored" { 40.0 } else { 14.0 };
    }
    if has("slowed") || has("speed_up") {
        score -= if mode != "uncensored" { 45.0 } else { 22.0 };
    }
    if has("instrumental") {
        score -= 50.0;
    }

    let ext = cand
        .get("ext")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim_start_matches('.')
        .to_ascii_lowercase();
    if matches!(ext.as_str(), "flac" | "wav" | "alac") {
        score += if mode != "quality" { 6.0 } else { 14.0 };
    }
    if let Some(br) = cand.get("bitrate_kbps").and_then(Value::as_f64)
        && br > 0.0
    {
        score += 3.0 * (br / 320.0).min(1.2);
    }
    (score * 1000.0).round() / 1000.0
}

pub fn real_quality_rank(
    la: &Value,
    ref_dur: Option<f64>,
    measured_dur: Option<f64>,
) -> (f64, f64, f64) {
    let verdict = la.get("verdict").and_then(Value::as_str).unwrap_or("");
    let codec = la.get("codec").and_then(Value::as_str).unwrap_or("");
    let br = la
        .get("bitrate_kbps")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let noise_fake = la
        .get("noise_fake")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let tier = if noise_fake || verdict == "noise_fake" || verdict == "invalid" {
        0.0
    } else if verdict == "verified_clean" && is_lossless_codec_str(codec) {
        let bd = la
            .get("bit_depth")
            .and_then(Value::as_f64)
            .unwrap_or(16.0)
            .min(32.0);
        let sr = la
            .get("sample_rate")
            .and_then(Value::as_f64)
            .unwrap_or(44_100.0);
        400.0 + bd + (sr / 48_000.0).min(4.0)
    } else if verdict == "verified_clean" || verdict == "not_lossless" {
        250.0 + br.min(2000.0) / 10.0
    } else {
        60.0 + br.min(2000.0) / 20.0
    };
    let dur_pen = -(measured_dur.unwrap_or(0.0) - ref_dur.unwrap_or(0.0)).abs();
    (
        (tier * 1000.0).round() / 1000.0,
        (br * 10.0).round() / 10.0,
        (dur_pen * 100.0).round() / 100.0,
    )
}

pub fn round_robin_sources(pool: &[Value]) -> Vec<Value> {
    let mut order = vec![
        "soulseek".to_owned(),
        "vk".to_owned(),
        "soundcloud".to_owned(),
    ];
    for c in pool {
        let s = c.get("source").and_then(Value::as_str).unwrap_or("");
        if !order.iter().any(|x| x == s) {
            order.push(s.to_owned());
        }
    }
    let mut groups: HashMap<String, Vec<Value>> = HashMap::new();
    for c in pool {
        let s = c
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        groups.entry(s).or_default().push(c.clone());
    }
    let mut out = Vec::with_capacity(pool.len());
    let mut idx = 0usize;
    loop {
        let mut added = false;
        for s in &order {
            if let Some(lst) = groups.get(s)
                && idx < lst.len()
            {
                out.push(lst[idx].clone());
                added = true;
            }
        }
        if !added {
            break;
        }
        idx += 1;
    }
    out
}

pub fn group_soulseek_candidates(raw_items: &[Value]) -> Vec<Value> {
    let mut groups: HashMap<String, Vec<Value>> = HashMap::new();
    for it in raw_items {
        let ext = it
            .get("ext")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim_start_matches('.')
            .to_ascii_lowercase();
        let sz = it.get("size").and_then(Value::as_u64).unwrap_or(0);
        let dur = it.get("length_sec").and_then(Value::as_f64).unwrap_or(0.0);
        let stem = slsk_basename_stem(it.get("filename").and_then(Value::as_str).unwrap_or(""));
        let key = if sz > 0 {
            format!("sz:{sz}:{ext}")
        } else {
            let pfx: String = stem.to_lowercase().chars().take(35).collect();
            format!("dur:{}:{ext}:{pfx}", dur.round() as i64)
        };
        groups.entry(key).or_default().push(it.clone());
    }

    let mut keys: Vec<String> = groups.keys().cloned().collect();
    keys.sort();

    let mut out = Vec::with_capacity(keys.len());
    for key in keys {
        let mut peers = groups.remove(&key).unwrap();
        peers.sort_by_key(peer_sort_key);
        let prim = &peers[0];
        let fn_s = prim.get("filename").and_then(Value::as_str).unwrap_or("");
        let stem = slsk_basename_stem(fn_s);
        let dur = prim
            .get("length_sec")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let ext = prim
            .get("ext")
            .and_then(Value::as_str)
            .unwrap_or("flac")
            .to_ascii_lowercase();
        let fallbacks: Vec<Value> = peers
            .iter()
            .skip(1)
            .take(10)
            .map(|p| {
                json!({
                    "username": p.get("username"),
                    "filename": p.get("filename"),
                    "size": p.get("size").and_then(Value::as_u64).unwrap_or(0),
                    "has_free_upload_slot": p.get("has_free_upload_slot"),
                    "queue_length": p.get("queue_length"),
                    "upload_speed": p.get("upload_speed"),
                })
            })
            .collect();
        let gid = hex::encode(Sha1::digest(key.as_bytes()))[..12].to_owned();
        let u = prim.get("username").and_then(Value::as_str).unwrap_or("");
        let tier = if matches!(ext.as_str(), "flac" | "wav" | "alac") {
            85
        } else {
            65
        };
        out.push(json!({
            "source": "soulseek",
            "external_ref": format!("{u}::{fn_s}#g{gid}"),
            "title": stem,
            "artists": [],
            "duration_sec": (dur > 0.0).then_some(dur),
            "bitrate_kbps": prim.get("bitrate_kbps").cloned().unwrap_or(Value::Null),
            "ext": ext,
            "quality_tier": tier,
            "origin": {
                "username": u,
                "filename": fn_s,
                "size": prim.get("size").and_then(Value::as_u64).unwrap_or(0),
                "length_sec": prim.get("length_sec").cloned().unwrap_or(Value::Null),
                "bitrate_kbps": prim.get("bitrate_kbps").cloned().unwrap_or(Value::Null),
                "has_free_upload_slot": prim.get("has_free_upload_slot").cloned().unwrap_or(Value::Null),
                "queue_length": prim.get("queue_length").cloned().unwrap_or(Value::Null),
                "upload_speed": prim.get("upload_speed").cloned().unwrap_or(Value::Null),
                "ext": ext,
                "query": prim.get("query").cloned().unwrap_or(Value::Null),
                "peer_group_size": peers.len(),
                "group_id": gid,
            },
            "fallback_peers": fallbacks,
        }));
    }
    out
}

pub fn read_ram_budget_mb(
    meminfo_path: &str,
    cgroup_max_path: &str,
    cgroup_v1_max_path: &str,
) -> (Option<f64>, Option<f64>) {
    let mut avail_mb: Option<f64> = None;
    if let Ok(txt) = std::fs::read_to_string(meminfo_path) {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:")
                && let Some(kb_s) = rest.split_whitespace().next()
                && let Ok(kb) = kb_s.parse::<f64>()
            {
                avail_mb = Some(((kb / 1024.0) * 10.0).round() / 10.0);
                break;
            }
        }
    }
    let mut cg_mb: Option<f64> = None;
    for path in [cgroup_max_path, cgroup_v1_max_path] {
        let Ok(raw) = std::fs::read_to_string(path) else {
            continue;
        };
        let t = raw.trim();
        if t == "max" {
            cg_mb = None;
            break;
        }
        if let Ok(bytes) = t.parse::<u64>()
            && bytes < 1_000_000_000_000
        {
            cg_mb = Some((((bytes as f64) / (1024.0 * 1024.0)) * 10.0).round() / 10.0);
        }
        break;
    }
    (avail_mb, cg_mb)
}

pub fn ram_guard_blocker(
    min_host_mb: f64,
    min_cgroup_mb: f64,
    meminfo_path: &str,
    cgroup_max_path: &str,
    cgroup_v1_max_path: &str,
) -> Option<Value> {
    let (avail_mb, cg_mb) = read_ram_budget_mb(meminfo_path, cgroup_max_path, cgroup_v1_max_path);
    let mut reasons = Vec::new();
    if let Some(av) = avail_mb
        && av < min_host_mb
    {
        reasons.push(format!("host_mem_available:{av}MB<{min_host_mb:.0}MB"));
    }
    if let Some(cg) = cg_mb
        && cg < min_cgroup_mb
    {
        reasons.push(format!("cgroup_limit:{cg}MB<{min_cgroup_mb:.0}MB"));
    }
    if reasons.is_empty() {
        None
    } else {
        Some(json!({
            "host_mem_available_mb": avail_mb,
            "cgroup_limit_mb": cg_mb,
            "reasons": reasons,
            "min_host_mb": min_host_mb,
            "min_cgroup_mb": min_cgroup_mb,
        }))
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Night quality reject memory
// ══════════════════════════════════════════════════════════════════════════════

fn night_mem_path(cache_dir: &Path, track_id: i64) -> PathBuf {
    cache_dir
        .join("night_quality_rejects")
        .join(format!("{track_id}.json"))
}

pub fn load_night_reject_memory(cache_dir: &Path, track_id: i64) -> (Vec<String>, Vec<u64>) {
    let p = night_mem_path(cache_dir, track_id);
    let Ok(raw) = std::fs::read_to_string(&p) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return (Vec::new(), Vec::new());
    };
    let mut shas: Vec<String> = val
        .get("shas")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();
    if shas.len() > 300 {
        shas = shas.split_off(shas.len() - 300);
    }
    let mut sizes: Vec<u64> = val
        .get("sizes")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    if sizes.len() > 300 {
        sizes = sizes.split_off(sizes.len() - 300);
    }
    (shas, sizes)
}

pub fn save_night_reject_memory(cache_dir: &Path, track_id: i64, shas: &[String], sizes: &[u64]) {
    let p = night_mem_path(cache_dir, track_id);
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut seen_shas = HashSet::new();
    let mut dedup_shas: Vec<String> = shas
        .iter()
        .filter(|s| seen_shas.insert(s.as_str()))
        .cloned()
        .collect();
    if dedup_shas.len() > 300 {
        dedup_shas = dedup_shas.split_off(dedup_shas.len() - 300);
    }
    let mut seen_sz = HashSet::new();
    let mut dedup_sizes: Vec<u64> = sizes
        .iter()
        .copied()
        .filter(|x| seen_sz.insert(*x))
        .collect();
    if dedup_sizes.len() > 300 {
        dedup_sizes = dedup_sizes.split_off(dedup_sizes.len() - 300);
    }
    let body = json!({
        "shas": dedup_shas,
        "sizes": dedup_sizes,
        "updated_at": Utc::now().to_rfc3339(),
    });
    if let Ok(s) = serde_json::to_string(&body) {
        let _ = std::fs::write(&p, s);
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Job context & DB persistence
// ══════════════════════════════════════════════════════════════════════════════

pub type LosslessAnalyzerFn = Arc<dyn Fn(&Path, &str) -> LosslessAnalysis + Send + Sync>;

pub struct V3Context {
    pub pool: PgPool,
    pub settings: Settings,
    pub job_id: i64,
    pub batch_no: i32,
    pub track_id: i64,
    pub kind: String,
    pub shadow: bool,
    pub v1_path: PathBuf,
    pub v1_sha: String,
    pub probe_v1: ProbeInfo,
    pub runner: Option<Arc<Mutex<GigaAMRunner>>>,
    pub store: EmbeddingStore,
    pub work_dir: PathBuf,
    pub staging_dir: PathBuf,
    pub used_shas: Mutex<HashSet<String>>,
    pub la_cache: Mutex<HashMap<String, LosslessAnalysis>>,
    pub la_sem: Arc<Semaphore>,
    pub custom_analyzer: Option<LosslessAnalyzerFn>,
    pub wv_diverged: Mutex<Vec<Value>>,
    pub report: Mutex<Value>,
    pub run_seq: Mutex<i32>,
    pub t_start: Instant,
}

impl V3Context {
    pub async fn cancel_check(&self) -> Result<bool, sqlx::Error> {
        let st =
            sqlx::query_scalar::<_, String>("SELECT state FROM replacement_jobs WHERE id = $1")
                .bind(self.job_id)
                .fetch_optional(&self.pool)
                .await?;
        Ok(matches!(st.as_deref(), Some("cancelled")))
    }

    pub async fn analyze_lossless(&self, path: &Path, sha: &str) -> LosslessAnalysis {
        if let Some(cached) = self.la_cache.lock().await.get(sha).cloned() {
            return cached;
        }
        let _permit = self.la_sem.acquire().await;
        let la = if let Some(custom) = &self.custom_analyzer {
            custom(path, sha)
        } else {
            let p = path.to_path_buf();
            tokio::task::spawn_blocking(move || lossless::analyze_file(&p))
                .await
                .unwrap_or_else(|e| LosslessAnalysis {
                    verdict: "invalid".to_owned(),
                    reason: format!("analyze_join_error:{e}"),
                    ..LosslessAnalysis::default()
                })
        };
        self.la_cache
            .lock()
            .await
            .insert(sha.to_owned(), la.clone());
        la
    }
}

fn db_lossless_verdict(la: &LosslessAnalysis) -> &'static str {
    if la.noise_fake || la.verdict == "noise_fake" {
        return "noise_fake";
    }
    match la.verdict.as_str() {
        "verified_clean" => "verified_clean",
        "suspect_lossy_source" => "suspect_lossy_source",
        "not_lossless" => "not_lossless",
        "noise_fake" => "noise_fake",
        _ => "invalid",
    }
}

#[derive(Default)]
pub struct JobPatch {
    pub state: Option<String>,
    pub report: Option<Value>,
    pub report_patch: Option<Value>,
    pub error: Option<String>,
    pub clear_error: bool,
    pub applied_candidate_id: Option<i64>,
    pub applied_version_id: Option<i64>,
    pub started: bool,
    pub finished: Option<bool>,
    pub run_after_interval: Option<&'static str>,
    pub extra_metrics: Option<serde_json::Map<String, Value>>,
}

pub async fn write_job(pool: &PgPool, job_id: i64, patch: JobPatch) -> Result<(), sqlx::Error> {
    let mut tx = pool.begin().await?;
    let row = sqlx::query(
        "SELECT state, metrics, evidence FROM replacement_jobs WHERE id = $1 FOR UPDATE",
    )
    .bind(job_id)
    .fetch_optional(&mut *tx)
    .await?;
    let Some(row) = row else {
        tx.commit().await?;
        return Ok(());
    };
    let cur_state: String = row.try_get("state").unwrap_or_default();
    if cur_state == "cancelled" && patch.state.as_deref() != Some("cancelled") {
        // Never overwrite a cancelled job with another state.
        tx.commit().await?;
        return Ok(());
    }
    let mut metrics = row
        .try_get::<sqlx::types::Json<Value>, _>("metrics")
        .ok()
        .map(|j| j.0)
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    let mut evidence = row
        .try_get::<sqlx::types::Json<Value>, _>("evidence")
        .ok()
        .map(|j| j.0)
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    if let Some(rep) = patch.report {
        if let Some(summary) = rep.get("summary") {
            evidence.insert("summary".to_owned(), summary.clone());
        }
        if let Some(ct) = rep.get("canonical_target").filter(|v| !v.is_null()) {
            evidence.insert("canonical_target".to_owned(), ct.clone());
        }
        if let Some(isrc) = rep.pointer("/reference/isrc") {
            evidence.insert("isrc".to_owned(), isrc.clone());
        }
        metrics.insert("report".to_owned(), rep);
    }
    if let Some(Value::Object(rp)) = patch.report_patch {
        let mut cur = metrics
            .get("report")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        for (k, v) in rp {
            cur.insert(k, v);
        }
        metrics.insert("report".to_owned(), Value::Object(cur));
    }
    if let Some(extra) = patch.extra_metrics {
        for (k, v) in extra {
            metrics.insert(k, v);
        }
    }

    let m_val = Value::Object(metrics);
    let ev_val = Value::Object(evidence);
    let run_after_secs: Option<f64> = patch.run_after_interval.map(|iv| match iv {
        "20 seconds" => 20.0,
        "20 minutes" => 1200.0,
        "6 hours" => 21600.0,
        _ => 300.0,
    });

    sqlx::query(
        r#"
        UPDATE replacement_jobs
        SET updated_at = NOW(),
            metrics = $2,
            evidence = $3,
            state = COALESCE($4, state),
            error = CASE WHEN $5::boolean THEN NULL WHEN $6::text IS NOT NULL THEN $6 ELSE error END,
            applied_candidate_id = COALESCE($7, applied_candidate_id),
            applied_version_id = COALESCE($8, applied_version_id),
            started_at = CASE WHEN $9::boolean THEN COALESCE(started_at, NOW()) ELSE started_at END,
            finished_at = CASE
                WHEN $10::boolean IS TRUE THEN NOW()
                WHEN $10::boolean IS FALSE THEN NULL
                ELSE finished_at
            END,
            run_after = CASE
                WHEN $11::double precision IS NOT NULL THEN NOW() + make_interval(secs => $11::double precision)
                ELSE run_after
            END
        WHERE id = $1
          AND (state <> 'cancelled' OR $4 = 'cancelled')
        "#,
    )
    .bind(job_id)
    .bind(sqlx::types::Json(m_val))
    .bind(sqlx::types::Json(ev_val))
    .bind(patch.state)
    .bind(patch.clear_error)
    .bind(patch.error.map(|s| s.chars().take(2000).collect::<String>()))
    .bind(patch.applied_candidate_id)
    .bind(patch.applied_version_id)
    .bind(patch.started)
    .bind(patch.finished)
    .bind(run_after_secs)
    .execute(&mut *tx)
    .await?;

    tx.commit().await?;
    Ok(())
}

async fn insert_pool_row(
    pool: &PgPool,
    job_id: i64,
    batch_no: i32,
    cand: &Value,
    priority: f64,
) -> Result<i64, sqlx::Error> {
    let source = cand.get("source").and_then(Value::as_str).unwrap_or("");
    let ext_ref = cand
        .get("external_ref")
        .and_then(Value::as_str)
        .unwrap_or("");
    let title: String = cand
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .chars()
        .take(500)
        .collect();
    let artists: Vec<String> = cand
        .get("artists")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let dur = cand.get("duration_sec").and_then(Value::as_f64);
    let br = cand
        .get("bitrate_kbps")
        .and_then(Value::as_i64)
        .map(|x| x as i32);
    let ext = cand
        .get("ext")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let tier = cand
        .get("quality_tier")
        .and_then(Value::as_i64)
        .map(|x| x as i32);
    let mut origin = cand
        .get("origin")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    origin.insert("priority_score".to_owned(), json!(priority));
    let fallbacks = cand
        .get("fallback_peers")
        .cloned()
        .unwrap_or_else(|| json!([]));

    sqlx::query_scalar::<_, i64>(
        r#"
        INSERT INTO replacement_candidates
            (job_id, batch_no, source, external_ref, title, artists, duration_sec,
             bitrate_kbps, ext, quality_tier, origin, fallback_peers, download_status, reject_reason)
        VALUES
            ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, 'pending', NULL)
        ON CONFLICT (job_id, source, external_ref) DO UPDATE
        SET batch_no = EXCLUDED.batch_no,
            origin = EXCLUDED.origin,
            fallback_peers = EXCLUDED.fallback_peers,
            download_status = 'pending',
            reject_reason = NULL
        RETURNING id
        "#,
    )
    .bind(job_id)
    .bind(batch_no)
    .bind(source)
    .bind(ext_ref)
    .bind(title)
    .bind(&artists)
    .bind(dur)
    .bind(br)
    .bind(ext)
    .bind(tier)
    .bind(sqlx::types::Json(Value::Object(origin)))
    .bind(sqlx::types::Json(fallbacks))
    .fetch_one(pool)
    .await
}

#[derive(Default)]
struct CandUpdate<'a> {
    download_status: Option<&'a str>,
    staging_path: Option<&'a str>,
    sha256: Option<&'a str>,
    size_bytes: Option<i64>,
    duration_sec: Option<f64>,
    bitrate_kbps: Option<i32>,
    lossless_info: Option<&'a LosslessAnalysis>,
    extra_probe: Option<Value>,
    reject_reason: Option<String>,
    clear_reject: bool,
}

async fn update_cand_row(pool: &PgPool, db_id: i64, upd: CandUpdate<'_>) {
    let mut probe_map = upd
        .extra_probe
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    let (lv, cut, clf, hd, md5) = if let Some(la) = upd.lossless_info {
        probe_map.insert(
            "lossless".to_owned(),
            serde_json::to_value(la).unwrap_or(Value::Null),
        );
        (
            Some(db_lossless_verdict(la)),
            la.cutoff_hz,
            la.cliff_db_per_khz,
            la.hd_energy_ratio,
            la.flac_md5_ok,
        )
    } else {
        (None, None, None, None, None)
    };
    let probe_json = (!probe_map.is_empty()).then_some(sqlx::types::Json(Value::Object(probe_map)));
    let rr = upd
        .reject_reason
        .map(|s| s.chars().take(600).collect::<String>());

    let _ = sqlx::query(
        r#"
        UPDATE replacement_candidates
        SET download_status = COALESCE($2, download_status),
            staging_path = COALESCE($3, staging_path),
            sha256 = COALESCE($4, sha256),
            bytes = COALESCE($5, bytes),
            duration_sec = COALESCE($6, duration_sec),
            bitrate_kbps = COALESCE($7, bitrate_kbps),
            lossless_verdict = COALESCE($8, lossless_verdict),
            cutoff_hz = COALESCE($9, cutoff_hz),
            cliff_db_per_khz = COALESCE($10, cliff_db_per_khz),
            hd_energy_ratio = COALESCE($11, hd_energy_ratio),
            flac_md5_ok = COALESCE($12, flac_md5_ok),
            probe = CASE WHEN $13::jsonb IS NOT NULL THEN COALESCE(probe, '{}'::jsonb) || $13::jsonb ELSE probe END,
            reject_reason = CASE WHEN $14::boolean THEN NULL WHEN $15::text IS NOT NULL THEN $15 ELSE reject_reason END
        WHERE id = $1
        "#,
    )
    .bind(db_id)
    .bind(upd.download_status)
    .bind(upd.staging_path)
    .bind(upd.sha256)
    .bind(upd.size_bytes)
    .bind(upd.duration_sec)
    .bind(upd.bitrate_kbps)
    .bind(lv)
    .bind(cut)
    .bind(clf)
    .bind(hd)
    .bind(md5)
    .bind(probe_json)
    .bind(upd.clear_reject)
    .bind(rr)
    .execute(pool)
    .await;
}

async fn save_enc_pair(
    pool: &PgPool,
    job_id: i64,
    cand_db_id: i64,
    v1_sha: &str,
    cand_sha: &str,
    cmp_payload: &verifier::PairComparison,
    decision_json: &Value,
) {
    let p = &cmp_payload.curve.params;
    let prof = json!({
        "kind": "embedding_curve",
        "params": p,
        "duration_v1_s": cmp_payload.curve.duration_v1_s,
        "duration_cand_s": cmp_payload.curve.duration_cand_s,
        "t": cmp_payload.curve.t,
        "cos": cmp_payload.curve.cos,
        "intervals": cmp_payload.curve.intervals,
        "bass": cmp_payload.bass,
        "decision": decision_json,
        "verdict_cache_hit": cmp_payload.verdict_cache_hit,
    });
    for pass_name in ["ENC", "Q"] {
        let res = sqlx::query(
            r#"
            INSERT INTO replacement_pairs
                (job_id, candidate_id, pass, v1_sha, cand_sha, params_version,
                 analysis_status, lag_sec, tempo_drift_sec, global_corr, profile, overview_path, zoom_path)
            VALUES ($1, $2, $3, $4, $5, $6, 'ok', $7, 0.0, $8, $9, NULL, NULL)
            ON CONFLICT (job_id, candidate_id, pass, params_version) DO UPDATE
            SET analysis_status = EXCLUDED.analysis_status,
                lag_sec = EXCLUDED.lag_sec,
                global_corr = EXCLUDED.global_corr,
                profile = EXCLUDED.profile
            "#,
        )
        .bind(job_id)
        .bind(cand_db_id)
        .bind(pass_name)
        .bind(v1_sha)
        .bind(cand_sha)
        .bind(verifier::PARAMS_VERSION)
        .bind(p.global_lag_s)
        .bind(p.median_cos)
        .bind(sqlx::types::Json(prof.clone()))
        .execute(pool)
        .await;
        if res.is_ok() {
            return;
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn save_decision(
    pool: &PgPool,
    job_id: i64,
    batch_no: i32,
    verdict: &str,
    best_cand_db_id: Option<i64>,
    cand_db_ids: &[i64],
    reason: &str,
    elapsed_s: f64,
) {
    let v_short: String = verdict.chars().take(200).collect();
    let r_short: String = reason.chars().take(2000).collect();
    for stage in ["embedding", "Q"] {
        let res = sqlx::query(
            r#"
            INSERT INTO replacement_decisions
                (job_id, batch_no, stage, candidate_ids, best_candidate_id, verdict,
                 confidence, events, reason, model, prompt_version, tokens, cost_usd, elapsed_s)
            VALUES ($1, $2, $3, $4, $5, $6, 'high', '[]'::jsonb, $7,
                    'gigaam-multilingual_v2_ssl+numpy-bass', $8, '{}'::jsonb, 0, $9)
            "#,
        )
        .bind(job_id)
        .bind(batch_no)
        .bind(stage)
        .bind(cand_db_ids)
        .bind(best_cand_db_id)
        .bind(&v_short)
        .bind(&r_short)
        .bind(verifier::PARAMS_VERSION)
        .bind((elapsed_s * 1000.0).round() / 1000.0)
        .execute(pool)
        .await;
        if res.is_ok() {
            return;
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Pool collection & strict per-adapter download -> verify phase
// ══════════════════════════════════════════════════════════════════════════════

pub type EvalFuture<'a> = Pin<Box<dyn Future<Output = Value> + Send + 'a>>;
pub type EvalCallback = Arc<
    dyn Fn(i64, Value, PathBuf, DownloadOutcome, LosslessAnalysis) -> EvalFuture<'static>
        + Send
        + Sync,
>;
pub type StopRuleFn = Arc<dyn Fn(&[Value]) -> bool + Send + Sync>;

#[derive(Clone)]
struct PoolEntry {
    item: Value,
    db_id: i64,
}

struct ReadyPkg {
    entry: PoolEntry,
    dl: DownloadOutcome,
    path: PathBuf,
}

async fn run_search_round(
    pool: &PgPool,
    adapters: &[Arc<dyn SourceAdapter>],
    query: &str,
    round_no: u32,
    conn_rep: &mut serde_json::Map<String, Value>,
) -> Vec<Value> {
    let mut round_items = Vec::new();
    for a in adapters {
        if query.is_empty() {
            continue;
        }
        let is_p2p = a.kind() == "p2p";
        let limit = if is_p2p { 600 } else { 25 };
        let res = a.search(query, limit).await;
        if let Some(cobj) = conn_rep.get_mut(a.name()).and_then(Value::as_object_mut) {
            if let Some(qs) = cobj.get_mut("queries").and_then(Value::as_array_mut) {
                let mut qlog = res.summary_json();
                if let Some(o) = qlog.as_object_mut() {
                    o.insert("round".to_owned(), json!(round_no));
                    o.insert("query".to_owned(), json!(query));
                }
                qs.push(qlog);
            }
            if res.status == "ok" {
                let prev = cobj.get("raw_items").and_then(Value::as_u64).unwrap_or(0);
                cobj.insert("raw_items".to_owned(), json!(prev + res.raw_count as u64));
            }
        }
        if is_p2p && res.status == "offline" {
            let _ = a.supervisor_tick(Some(pool)).await;
        }
        if res.status == "ok" {
            if is_p2p {
                for it in res.items {
                    round_items.push(json!({
                        "source": "soulseek",
                        "_raw_slsk": it,
                        "ext": it.get("ext"),
                        "duration_sec": it.get("length_sec"),
                    }));
                }
            } else {
                round_items.extend(res.items);
            }
        }
    }
    round_items
}

async fn collect_raw_pool(
    ctx: &V3Context,
    ref_info: &Value,
    mode: &str,
    adapters: &[Arc<dyn SourceAdapter>],
    phase_report: &mut serde_json::Map<String, Value>,
    ignored_sizes: Option<&HashSet<u64>>,
) -> Vec<Value> {
    let q1 = ref_info
        .pointer("/clean_query/artist_title_q")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            ref_info
                .pointer("/clean_query/title_only_q")
                .and_then(Value::as_str)
        })
        .unwrap_or("")
        .to_owned();
    let q2 = ref_info
        .pointer("/clean_query/title_only_q")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();

    let mut conn_rep = serde_json::Map::new();
    for a in adapters {
        let h = a.health().await;
        conn_rep.insert(
            a.name().to_owned(),
            json!({
                "kind": a.kind(),
                "health_at_start": h,
                "queries": [],
                "raw_items": 0,
                "prefiltered_in": 0,
                "drop_reasons": {},
                "download_attempts": 0,
                "download_ok": 0,
                "download_failed": 0,
                "offline_skipped": 0,
                "verified_checked": 0,
                "verified_passed": 0,
            }),
        );
    }

    let round1 = run_search_round(&ctx.pool, adapters, &q1, 1, &mut conn_rep).await;
    let ref_dur = ref_info.get("ref_duration_s").and_then(Value::as_f64);
    let pre1_count = round1
        .iter()
        .filter(|c| {
            prefilter_reason(c, ref_dur, mode, ignored_sizes, Some(&ctx.settings)).is_none()
        })
        .count();
    let slsk1_count = round1
        .iter()
        .filter(|c| c.get("source").and_then(Value::as_str) == Some("soulseek"))
        .count();

    let mut raw_all = round1;
    let mut q2_used = false;
    if (pre1_count < 20 || (mode != "quality" && slsk1_count < 8)) && !q2.is_empty() && q2 != q1 {
        raw_all.extend(run_search_round(&ctx.pool, adapters, &q2, 2, &mut conn_rep).await);
        q2_used = true;
    }

    let mut seen_stream = HashSet::<(String, String)>::new();
    let mut dedup_stream = Vec::new();
    let mut slsk_raw = Vec::new();
    for c in raw_all {
        if c.get("source").and_then(Value::as_str) == Some("soulseek") {
            if let Some(raw) = c.get("_raw_slsk") {
                slsk_raw.push(raw.clone());
            }
        } else {
            let src = c
                .get("source")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let eref = c
                .get("external_ref")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if seen_stream.insert((src, eref)) {
                dedup_stream.push(c);
            }
        }
    }
    let mut combined = group_soulseek_candidates(&slsk_raw);
    combined.extend(dedup_stream);

    let clean_title = ref_info
        .pointer("/clean_query/title")
        .and_then(Value::as_str)
        .unwrap_or("");
    let clean_artists: Vec<String> = ref_info
        .pointer("/clean_query/artist")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|s| vec![s.to_owned()])
        .unwrap_or_default();

    let mut passed = Vec::new();
    for mut c in combined.clone() {
        let src = c
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if let Some(why) = prefilter_reason(&c, ref_dur, mode, ignored_sizes, Some(&ctx.settings)) {
            let top = why.split(':').next().unwrap_or("dropped").to_owned();
            if let Some(dr) = conn_rep
                .get_mut(&src)
                .and_then(|v| v.get_mut("drop_reasons"))
                .and_then(Value::as_object_mut)
            {
                let cur = dr.get(&top).and_then(Value::as_u64).unwrap_or(0);
                dr.insert(top, json!(cur + 1));
            }
            continue;
        }
        let prio = priority_score(
            &c,
            clean_title,
            &clean_artists,
            ref_dur,
            mode,
            Some(&ctx.settings),
        );
        if let Some(obj) = c.as_object_mut() {
            obj.insert("priority_score".to_owned(), json!(prio));
        }
        if let Some(cobj) = conn_rep.get_mut(&src).and_then(Value::as_object_mut) {
            let cur = cobj
                .get("prefiltered_in")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            cobj.insert("prefiltered_in".to_owned(), json!(cur + 1));
        }
        passed.push(c);
    }

    let mut per_src: HashMap<String, Vec<Value>> = HashMap::new();
    for c in &passed {
        let s = c
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        per_src.entry(s).or_default().push(c.clone());
    }
    for lst in per_src.values_mut() {
        lst.sort_by(|a, b| {
            let pa = a
                .get("priority_score")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let pb = b
                .get("priority_score")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            pb.total_cmp(&pa).then_with(|| {
                let ra = a.get("external_ref").and_then(Value::as_str).unwrap_or("");
                let rb = b.get("external_ref").and_then(Value::as_str).unwrap_or("");
                ra.cmp(rb)
            })
        });
    }
    let mut pre_sorted = Vec::new();
    for s in ["soulseek", "vk", "soundcloud"] {
        if let Some(lst) = per_src.remove(s) {
            pre_sorted.extend(lst);
        }
    }
    for (_, lst) in per_src {
        pre_sorted.extend(lst);
    }
    let ordered = round_robin_sources(&pre_sorted);
    let max_pool = ctx.settings.replacement_pool_size.max(1);
    let pool: Vec<Value> = ordered.iter().take(max_pool).cloned().collect();

    phase_report.insert("connectors".to_owned(), Value::Object(conn_rep));
    phase_report.insert(
        "pool".to_owned(),
        json!({
            "raw_after_grouping": combined.len(),
            "after_prefilter": passed.len(),
            "queued_pool": pool.len(),
            "truncated_by_max_pool": ordered.len().saturating_sub(max_pool),
            "by_source": {
                "soulseek": pool.iter().filter(|c| c.get("source").and_then(Value::as_str) == Some("soulseek")).count(),
                "vk": pool.iter().filter(|c| c.get("source").and_then(Value::as_str) == Some("vk")).count(),
                "soundcloud": pool.iter().filter(|c| c.get("source").and_then(Value::as_str) == Some("soundcloud")).count(),
            },
            "q1": q1,
            "q2_used": q2_used,
        }),
    );
    pool
}

#[allow(clippy::too_many_arguments)]
pub async fn execute_pool_phase(
    ctx: Arc<V3Context>,
    mode: &str,
    ref_info: &Value,
    adapters: &[Arc<dyn SourceAdapter>],
    evaluate_fn: EvalCallback,
    stop_rule: StopRuleFn,
    phase_key: &str,
    ignored_sizes: Option<&HashSet<u64>>,
    ignored_shas: Option<&HashSet<String>>,
) -> Value {
    let t0 = Instant::now();
    let batch_no = {
        let mut seq = ctx.run_seq.lock().await;
        *seq += 1;
        ctx.batch_no.max(0) + *seq
    };

    if let Some(obj) = ctx.report.lock().await.as_object_mut() {
        let runs = obj.entry("runs").or_insert_with(|| json!([]));
        if let Some(arr) = runs.as_array_mut() {
            arr.push(json!({
                "batch_no": batch_no,
                "mode": mode,
                "phase_key": phase_key,
                "started_at": Utc::now().to_rfc3339(),
            }));
        }
    }

    // Warm V1 embedding in parallel with pool discovery when runner is present.
    let v1_warm = ctx.runner.as_ref().map(|runner_arc| {
        let runner_c = Arc::clone(runner_arc);
        let v1_file = AudioInputFile {
            sha: ctx.v1_sha.clone(),
            path: ctx.v1_path.clone(),
        };
        let work_dir = ctx.work_dir.clone();
        tokio::spawn(async move {
            let _ = runner_c
                .lock()
                .await
                .get_or_encode(&[v1_file], &work_dir, None)
                .await;
        })
    });

    let mut phase_report = serde_json::Map::new();
    let pool = collect_raw_pool(
        &ctx,
        ref_info,
        mode,
        adapters,
        &mut phase_report,
        ignored_sizes,
    )
    .await;
    if let Some(h) = v1_warm {
        let _ = h.await;
    }
    ctx.used_shas.lock().await.insert(ctx.v1_sha.clone());

    if pool.is_empty() {
        phase_report.insert(
            "summary_phase".to_owned(),
            json!({
                "status": "empty_pool",
                "elapsed_s": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            }),
        );
        let pr_val = Value::Object(phase_report);
        if let Some(obj) = ctx.report.lock().await.as_object_mut() {
            obj.insert(phase_key.to_owned(), pr_val.clone());
        }
        return json!({ "passers": [], "pool_size": 0, "phase_report": pr_val });
    }

    let rep_snapshot = ctx.report.lock().await.clone();
    let _ = write_job(
        &ctx.pool,
        ctx.job_id,
        JobPatch {
            state: Some("downloading".to_owned()),
            report: Some(rep_snapshot),
            ..JobPatch::default()
        },
    )
    .await;

    let mut entries = Vec::with_capacity(pool.len());
    for item in pool {
        let prio = item
            .get("priority_score")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if let Ok(db_id) = insert_pool_row(&ctx.pool, ctx.job_id, batch_no, &item, prio).await {
            entries.push(PoolEntry { item, db_id });
        }
    }
    let pool_len = entries.len();

    // Strict per-source download queues: each worker ONLY pulls its own adapter's items.
    let mut dl_queues: HashMap<String, Arc<Mutex<VecDeque<PoolEntry>>>> = HashMap::new();
    for a in adapters {
        dl_queues.insert(a.name().to_owned(), Arc::new(Mutex::new(VecDeque::new())));
    }
    for e in entries {
        let src = e.item.get("source").and_then(Value::as_str).unwrap_or("");
        if let Some(q) = dl_queues.get(src) {
            q.lock().await.push_back(e);
        } else {
            update_cand_row(
                &ctx.pool,
                e.db_id,
                CandUpdate {
                    download_status: Some("failed"),
                    reject_reason: Some(format!("no_adapter_for_source:{src}")),
                    ..CandUpdate::default()
                },
            )
            .await;
        }
    }

    let (ready_tx, mut ready_rx) = mpsc::channel::<ReadyPkg>(4);
    let stop_dl = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let budget = ctx.settings.replacement_download_budget.max(1);
    let stats = Arc::new(Mutex::new(HashMap::<&'static str, usize>::from([
        ("download_attempts", 0),
        ("downloaded_ok", 0),
        ("download_failed", 0),
        ("offline_skipped", 0),
        ("verified_checked", 0),
        ("duplicate_sha_skipped", 0),
        ("duration_rejected_after_dl", 0),
    ])));
    let seen_shas = Arc::new(Mutex::new(HashSet::<String>::new()));
    let ignored_shas_arc = Arc::new(ignored_shas.cloned().unwrap_or_default());
    let ref_dur = ref_info.get("ref_duration_s").and_then(Value::as_f64);
    let dur_tol_post = ref_dur.map(|rd| {
        if mode == "uncensored" {
            (0.25 * rd).max(15.0)
        } else {
            mode_duration_tol(mode, Some(&ctx.settings)) + 1.0
        }
    });

    let mut producer_handles = Vec::new();
    for a in adapters {
        let workers = if a.kind() == "p2p" { 2 } else { 3 };
        let my_q = Arc::clone(dl_queues.get(a.name()).unwrap());
        for _ in 0..workers {
            let a_c = Arc::clone(a);
            let q_c = Arc::clone(&my_q);
            let tx_c = ready_tx.clone();
            let stop_c = Arc::clone(&stop_dl);
            let stats_c = Arc::clone(&stats);
            let seen_c = Arc::clone(&seen_shas);
            let ign_c = Arc::clone(&ignored_shas_arc);
            let ctx_c = Arc::clone(&ctx);
            producer_handles.push(tokio::spawn(async move {
                let is_soul = a_c.kind() == "p2p";
                let mut last_heal = Instant::now()
                    .checked_sub(Duration::from_secs(120))
                    .unwrap_or_else(Instant::now);
                while !stop_c.load(std::sync::atomic::Ordering::Relaxed) {
                    let entry_opt = q_c.lock().await.pop_front();
                    let Some(entry) = entry_opt else {
                        return;
                    };
                    let src = entry
                        .item
                        .get("source")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if src != a_c.name() {
                        tracing::error!(
                            adapter = a_c.name(),
                            got = src,
                            "cross-adapter queue violation"
                        );
                        continue;
                    }
                    let h = a_c.health().await;
                    if h.status != "ok" {
                        *stats_c.lock().await.entry("offline_skipped").or_default() += 1;
                        let r_short: String = h.reason.chars().take(80).collect();
                        update_cand_row(
                            &ctx_c.pool,
                            entry.db_id,
                            CandUpdate {
                                download_status: Some("failed"),
                                reject_reason: Some(format!(
                                    "source_offline:{}:{r_short}",
                                    h.status
                                )),
                                ..CandUpdate::default()
                            },
                        )
                        .await;
                        if is_soul && last_heal.elapsed() > Duration::from_secs(60) {
                            last_heal = Instant::now();
                            let _ = a_c.supervisor_tick(Some(&ctx_c.pool)).await;
                        }
                        continue;
                    }

                    let can_attempt = {
                        let mut st = stats_c.lock().await;
                        let cur = st.get("download_attempts").copied().unwrap_or(0);
                        if cur >= budget || stop_c.load(std::sync::atomic::Ordering::Relaxed) {
                            false
                        } else {
                            st.insert("download_attempts", cur + 1);
                            true
                        }
                    };
                    if !can_attempt {
                        continue;
                    }

                    let dl_budget = if is_soul { 240.0 } else { 130.0 };
                    let dl_out = a_c
                        .download(&entry.item, &ctx_c.staging_dir, dl_budget)
                        .await;
                    if dl_out.status != "ok" || dl_out.path.is_none() {
                        *stats_c.lock().await.entry("download_failed").or_default() += 1;
                        let err_s = dl_out.error.as_deref().unwrap_or("unknown");
                        update_cand_row(
                            &ctx_c.pool,
                            entry.db_id,
                            CandUpdate {
                                download_status: Some("failed"),
                                reject_reason: Some(format!("download_failed:{err_s}")),
                                ..CandUpdate::default()
                            },
                        )
                        .await;
                        continue;
                    }

                    let local_path = PathBuf::from(dl_out.path.as_deref().unwrap());
                    let measured_dur = dl_out.duration_sec.unwrap_or(0.0);
                    update_cand_row(
                        &ctx_c.pool,
                        entry.db_id,
                        CandUpdate {
                            download_status: Some("ok"),
                            staging_path: dl_out.path.as_deref(),
                            sha256: dl_out.sha256.as_deref(),
                            size_bytes: Some(dl_out.size_bytes as i64),
                            duration_sec: (measured_dur > 0.0).then_some(measured_dur),
                            bitrate_kbps: dl_out.bitrate_kbps,
                            extra_probe: Some(json!({
                                "ffprobe_codec": dl_out.codec,
                                "download_meta": dl_out.to_json(),
                            })),
                            ..CandUpdate::default()
                        },
                    )
                    .await;

                    if let (Some(tol), Some(rd)) = (dur_tol_post, ref_dur)
                        && measured_dur > 0.0
                        && (measured_dur - rd).abs() > tol
                    {
                        *stats_c
                            .lock()
                            .await
                            .entry("duration_rejected_after_dl")
                            .or_default() += 1;
                        update_cand_row(
                            &ctx_c.pool,
                            entry.db_id,
                            CandUpdate {
                                reject_reason: Some(format!(
                                    "measured_duration_outside_window:{measured_dur:.1}_vs_{rd:.1}"
                                )),
                                ..CandUpdate::default()
                            },
                        )
                        .await;
                        continue;
                    }

                    let Some(sha) = dl_out.sha256.clone() else {
                        update_cand_row(
                            &ctx_c.pool,
                            entry.db_id,
                            CandUpdate {
                                reject_reason: Some("missing_sha256".to_owned()),
                                ..CandUpdate::default()
                            },
                        )
                        .await;
                        continue;
                    };
                    ctx_c.used_shas.lock().await.insert(sha.clone());
                    let is_dup = ign_c.contains(&sha) || !seen_c.lock().await.insert(sha.clone());
                    if is_dup {
                        *stats_c
                            .lock()
                            .await
                            .entry("duplicate_sha_skipped")
                            .or_default() += 1;
                        let why = if ign_c.contains(&sha) {
                            "previously_rejected_sha256_in_track_memory"
                        } else {
                            "duplicate_sha256_in_job"
                        };
                        update_cand_row(
                            &ctx_c.pool,
                            entry.db_id,
                            CandUpdate {
                                reject_reason: Some(why.to_owned()),
                                ..CandUpdate::default()
                            },
                        )
                        .await;
                        continue;
                    }

                    *stats_c.lock().await.entry("downloaded_ok").or_default() += 1;
                    let pkg = ReadyPkg {
                        entry,
                        dl: dl_out,
                        path: local_path,
                    };
                    if tx_c.send(pkg).await.is_err() {
                        return;
                    }
                }
            }));
        }
    }
    drop(ready_tx);

    let mut passers: Vec<Value> = Vec::new();
    let mut stopped_early = false;
    let mut cancelled = false;
    let batch_sz = ctx
        .runner
        .as_ref()
        .map(|_| ctx.settings.gigaam_batch_size.max(1))
        .unwrap_or(4);

    while !stopped_early {
        match ctx.cancel_check().await {
            Ok(true) => {
                cancelled = true;
                break;
            }
            Ok(false) => {}
            Err(e) => {
                tracing::warn!(job_id = ctx.job_id, error = %e, "cancel_check DB error; continuing");
            }
        }
        let first = match tokio::time::timeout(Duration::from_millis(1500), ready_rx.recv()).await {
            Ok(Some(pkg)) => pkg,
            Ok(None) => break,
            Err(_) => {
                if producer_handles.iter().all(|h| h.is_finished()) {
                    break;
                }
                continue;
            }
        };
        let mut batch_pkgs = vec![first];
        while batch_pkgs.len() < batch_sz {
            match ready_rx.try_recv() {
                Ok(p) => batch_pkgs.push(p),
                Err(_) => break,
            }
        }

        if let Some(runner_arc) = &ctx.runner {
            let mut files = vec![AudioInputFile {
                sha: ctx.v1_sha.clone(),
                path: ctx.v1_path.clone(),
            }];
            for pkg in &batch_pkgs {
                if let Some(sha) = &pkg.dl.sha256 {
                    files.push(AudioInputFile {
                        sha: sha.clone(),
                        path: pkg.path.clone(),
                    });
                }
            }
            if let Err(err) = runner_arc
                .lock()
                .await
                .get_or_encode(&files, &ctx.work_dir, None)
                .await
            {
                tracing::warn!(job_id = ctx.job_id, error = %err, "batch encode failed");
            }
        }

        for pkg in batch_pkgs {
            let sha = pkg.dl.sha256.as_deref().unwrap_or("");
            let la = ctx.analyze_lossless(&pkg.path, sha).await;
            let mut res = evaluate_fn(
                pkg.entry.db_id,
                pkg.entry.item.clone(),
                pkg.path.clone(),
                pkg.dl.clone(),
                la,
            )
            .await;

            *stats.lock().await.entry("verified_checked").or_default() += 1;
            let passed = res.get("passed").and_then(Value::as_bool).unwrap_or(false);
            if passed {
                if let Some(obj) = res.as_object_mut() {
                    obj.insert("db_id".to_owned(), json!(pkg.entry.db_id));
                    obj.insert("item".to_owned(), pkg.entry.item);
                    obj.insert("path".to_owned(), json!(pkg.path.to_string_lossy()));
                }
                passers.push(res);
                update_cand_row(
                    &ctx.pool,
                    pkg.entry.db_id,
                    CandUpdate {
                        clear_reject: true,
                        ..CandUpdate::default()
                    },
                )
                .await;
            } else if res.get("already_recorded").and_then(Value::as_bool) != Some(true) {
                let lbl = res
                    .get("label")
                    .and_then(Value::as_str)
                    .unwrap_or("rejected");
                let reasons: Vec<String> = res
                    .get("reasons")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(ToOwned::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                let r_join = reasons.join("; ");
                let end = r_join.floor_char_boundary(420);
                update_cand_row(
                    &ctx.pool,
                    pkg.entry.db_id,
                    CandUpdate {
                        reject_reason: Some(format!("{lbl}: {}", &r_join[..end])),
                        ..CandUpdate::default()
                    },
                )
                .await;
            }

            if stop_rule(&passers) {
                stopped_early = true;
                stop_dl.store(true, std::sync::atomic::Ordering::Relaxed);
                break;
            }
        }
    }

    stop_dl.store(true, std::sync::atomic::Ordering::Relaxed);
    for h in producer_handles {
        h.abort();
        let _ = h.await;
    }

    let st_snap = stats.lock().await.clone();
    let dl_attempts = st_snap.get("download_attempts").copied().unwrap_or(0);
    let stop_reason = if stopped_early {
        "early_stop_after_enough_passers"
    } else if dl_attempts >= budget {
        "download_budget_exhausted"
    } else {
        "not_reached_from_pool"
    };
    let _ = sqlx::query(
        r#"
        UPDATE replacement_candidates
        SET reject_reason = COALESCE(reject_reason, $3)
        WHERE job_id = $1 AND batch_no = $2 AND download_status = 'pending'
        "#,
    )
    .bind(ctx.job_id)
    .bind(batch_no)
    .bind(stop_reason)
    .execute(&ctx.pool)
    .await;

    let enc_stats = match &ctx.runner {
        Some(r) => serde_json::to_value(&r.lock().await.stats).unwrap_or(Value::Null),
        None => json!({}),
    };
    phase_report.insert(
        "summary_phase".to_owned(),
        json!({
            "status": "done",
            "passers": passers.len(),
            "stopped_early": stopped_early,
            "elapsed_s": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            "download_attempts": dl_attempts,
            "downloaded_ok": st_snap.get("downloaded_ok").copied().unwrap_or(0),
            "download_failed": st_snap.get("download_failed").copied().unwrap_or(0),
            "offline_skipped": st_snap.get("offline_skipped").copied().unwrap_or(0),
            "verified_checked": st_snap.get("verified_checked").copied().unwrap_or(0),
            "duplicate_sha_skipped": st_snap.get("duplicate_sha_skipped").copied().unwrap_or(0),
            "duration_rejected_after_dl": st_snap.get("duration_rejected_after_dl").copied().unwrap_or(0),
            "encoder_stats": enc_stats,
        }),
    );
    let pr_val = Value::Object(phase_report);
    if let Some(obj) = ctx.report.lock().await.as_object_mut() {
        obj.insert(phase_key.to_owned(), pr_val.clone());
    }

    json!({
        "passers": passers,
        "pool_size": pool_len,
        "download_attempts": dl_attempts,
        "downloaded_ok": st_snap.get("downloaded_ok").copied().unwrap_or(0),
        "download_failed": st_snap.get("download_failed").copied().unwrap_or(0),
        "offline_skipped": st_snap.get("offline_skipped").copied().unwrap_or(0),
        "verified_checked": st_snap.get("verified_checked").copied().unwrap_or(0),
        "cancelled": cancelled,
        "phase_report": pr_val,
    })
}

// ══════════════════════════════════════════════════════════════════════════════
// Per-candidate evaluations
// ══════════════════════════════════════════════════════════════════════════════

async fn eval_uncens_candidate(
    ctx: Arc<V3Context>,
    ref_dur: Option<f64>,
    db_id: i64,
    local_path: PathBuf,
    dl_out: DownloadOutcome,
    la: LosslessAnalysis,
) -> Value {
    let la_v = serde_json::to_value(&la).unwrap_or_else(|_| json!({}));
    if !la.decode_ok || la.verdict == "invalid" || la.noise_fake || la.verdict == "noise_fake" {
        update_cand_row(
            &ctx.pool,
            db_id,
            CandUpdate {
                lossless_info: Some(&la),
                reject_reason: Some(format!("lossless_not_usable:{}:{}", la.verdict, la.reason)),
                ..CandUpdate::default()
            },
        )
        .await;
        return json!({
            "passed": false,
            "label": "lossless_invalid_or_noise",
            "reasons": [if la.reason.is_empty() { la.verdict } else { la.reason }],
            "already_recorded": true,
        });
    }
    let measured_dur = la.duration_sec.or(dl_out.duration_sec).unwrap_or(0.0);
    if let Some(rd) = ref_dur
        && rd > 0.0
        && measured_dur > 0.0
        && (measured_dur - rd).abs() > (0.25 * rd).max(15.0)
    {
        let why = format!("measured_duration_far_from_isrc:{measured_dur:.1}_vs_{rd:.1}");
        update_cand_row(
            &ctx.pool,
            db_id,
            CandUpdate {
                lossless_info: Some(&la),
                reject_reason: Some(why.clone()),
                ..CandUpdate::default()
            },
        )
        .await;
        return json!({ "passed": false, "label": "duration_mismatch", "reasons": [why], "already_recorded": true });
    }

    let Some(runner_arc) = &ctx.runner else {
        return json!({ "passed": false, "label": "verifier_error", "reasons": ["runner_missing"], "already_recorded": false });
    };
    let cand_sha = dl_out.sha256.clone().unwrap_or_default();
    let cmp_p = match verifier::compute_pair_comparison(
        &mut *runner_arc.lock().await,
        &AudioInputFile {
            sha: ctx.v1_sha.clone(),
            path: ctx.v1_path.clone(),
        },
        &AudioInputFile {
            sha: cand_sha.clone(),
            path: local_path,
        },
        &ctx.work_dir,
        None,
    )
    .await
    {
        Ok(c) => c,
        Err(e) => {
            return json!({ "passed": false, "label": "verifier_error", "reasons": [e.to_string()], "already_recorded": false });
        }
    };
    let v = verifier::decide_uncensored(
        &cmp_p.curve,
        &cmp_p.bass,
        Some(ctx.settings.gigaam_min_bg_cos),
        Some(ctx.settings.gigaam_min_bass_corr),
    );
    let q_rank = real_quality_rank(&la_v, ref_dur, Some(measured_dur));
    let br = dl_out.bitrate_kbps.or(la.bitrate_kbps.map(|b| b as i32));
    update_cand_row(
        &ctx.pool,
        db_id,
        CandUpdate {
            lossless_info: Some(&la),
            duration_sec: (measured_dur > 0.0).then_some(measured_dur),
            bitrate_kbps: br,
            extra_probe: Some(json!({
                "pair_median_cos": cmp_p.curve.params.median_cos,
                "bass_med": cmp_p.bass.bass_med_cos,
            })),
            ..CandUpdate::default()
        },
    )
    .await;
    let v_json = serde_json::to_value(&v).unwrap_or_else(|_| json!({}));
    save_enc_pair(
        &ctx.pool,
        ctx.job_id,
        db_id,
        &ctx.v1_sha,
        &cand_sha,
        &cmp_p,
        &v_json,
    )
    .await;

    json!({
        "passed": v.passed,
        "label": v.label,
        "reasons": v.reasons,
        "q_rank": [q_rank.0, q_rank.1, q_rank.2],
        "quality_summary": {
            "lossless_verdict": la.verdict,
            "codec": la.codec,
            "bitrate_kbps": br,
            "duration_sec": (measured_dur > 0.0).then_some((measured_dur * 100.0).round() / 100.0),
            "median_cos": cmp_p.curve.params.median_cos,
            "intervals_count": cmp_p.curve.intervals.len(),
            "bass_med_cos": cmp_p.bass.bass_med_cos,
        },
        "already_recorded": false,
    })
}

async fn eval_quality_candidate(
    ctx: Arc<V3Context>,
    ref_dur: Option<f64>,
    v1_la: LosslessAnalysis,
    db_id: i64,
    local_path: PathBuf,
    dl_out: DownloadOutcome,
    la: LosslessAnalysis,
) -> Value {
    let la_v = serde_json::to_value(&la).unwrap_or_else(|_| json!({}));
    let measured_dur = la.duration_sec.or(dl_out.duration_sec).unwrap_or(0.0);
    let tol = ctx.settings.replacement_quality_dur_tol_s;

    if let Some(rd) = ref_dur
        && measured_dur > 0.0
        && (measured_dur - rd).abs() > tol
    {
        let why = format!("{measured_dur:.2}s vs ISRC {rd:.2}s (tol {tol}s)");
        update_cand_row(
            &ctx.pool,
            db_id,
            CandUpdate {
                lossless_info: Some(&la),
                reject_reason: Some(format!("duration_outside_isrc_tol:{why}")),
                ..CandUpdate::default()
            },
        )
        .await;
        return json!({ "passed": false, "label": "duration_outside_isrc_tol", "reasons": [why], "already_recorded": true });
    }
    let codec = la.codec.as_deref().unwrap_or("");
    if !is_lossless_codec_str(codec) || la.verdict != "verified_clean" || la.noise_fake {
        let why = format!("{}/{codec} ({})", la.verdict, la.reason);
        update_cand_row(
            &ctx.pool,
            db_id,
            CandUpdate {
                lossless_info: Some(&la),
                reject_reason: Some(format!("not_clean_lossless:{why}")),
                ..CandUpdate::default()
            },
        )
        .await;
        return json!({ "passed": false, "label": "not_clean_lossless", "reasons": [why], "already_recorded": true });
    }
    let v1_is_lossy = !is_lossless_codec_str(v1_la.codec.as_deref().unwrap_or(""));
    if !v1_is_lossy
        && let (Some(cbr), Some(vbr)) = (la.bitrate_kbps, v1_la.bitrate_kbps)
        && cbr <= vbr
        && la.sample_rate == v1_la.sample_rate
    {
        let why = format!("bitrate {cbr} <= v1 {vbr}");
        update_cand_row(
            &ctx.pool,
            db_id,
            CandUpdate {
                lossless_info: Some(&la),
                reject_reason: Some(format!("no_real_quality_gain:{why}")),
                ..CandUpdate::default()
            },
        )
        .await;
        return json!({ "passed": false, "label": "no_real_quality_gain", "reasons": [why], "already_recorded": true });
    }

    let tail_p = local_path.clone();
    let tail_db =
        tokio::task::spawn_blocking(move || tail_rms_db(&tail_p, 5.0, Some(measured_dur)))
            .await
            .ok()
            .flatten();
    if let Some(tdb) = tail_db
        && tdb < -50.0
    {
        update_cand_row(
            &ctx.pool,
            db_id,
            CandUpdate {
                lossless_info: Some(&la),
                reject_reason: Some(format!("tail_silence_padding:{tdb}dBFS")),
                ..CandUpdate::default()
            },
        )
        .await;
        return json!({
            "passed": false,
            "label": "tail_silence_padding",
            "reasons": [format!("last_5s_rms={tdb}dBFS (< -50 dBFS)")],
            "already_recorded": true,
        });
    }

    let Some(runner_arc) = &ctx.runner else {
        return json!({ "passed": false, "label": "verifier_error", "reasons": ["runner_missing"], "already_recorded": false });
    };
    let cand_sha = dl_out.sha256.clone().unwrap_or_default();
    let cmp_p = match verifier::compute_pair_comparison(
        &mut *runner_arc.lock().await,
        &AudioInputFile {
            sha: ctx.v1_sha.clone(),
            path: ctx.v1_path.clone(),
        },
        &AudioInputFile {
            sha: cand_sha.clone(),
            path: local_path,
        },
        &ctx.work_dir,
        None,
    )
    .await
    {
        Ok(c) => c,
        Err(e) => {
            return json!({ "passed": false, "label": "verifier_error", "reasons": [e.to_string()], "already_recorded": false });
        }
    };
    let v = verifier::decide_quality_clean(
        &cmp_p.curve,
        &cmp_p.bass,
        Some(ctx.settings.gigaam_quality_min_bg_cos),
        Some(ctx.settings.gigaam_min_bass_corr),
    );
    update_cand_row(
        &ctx.pool,
        db_id,
        CandUpdate {
            lossless_info: Some(&la),
            duration_sec: (measured_dur > 0.0).then_some(measured_dur),
            extra_probe: Some(json!({
                "pair_median_cos": cmp_p.curve.params.median_cos,
                "tail_5s_rms_db": tail_db,
            })),
            ..CandUpdate::default()
        },
    )
    .await;
    let v_json = serde_json::to_value(&v).unwrap_or_else(|_| json!({}));
    save_enc_pair(
        &ctx.pool,
        ctx.job_id,
        db_id,
        &ctx.v1_sha,
        &cand_sha,
        &cmp_p,
        &v_json,
    )
    .await;

    if !v.passed {
        return json!({
            "passed": false,
            "label": v.label,
            "reasons": v.reasons,
            "already_recorded": false,
        });
    }
    let q_rank = real_quality_rank(&la_v, ref_dur, Some(measured_dur));
    json!({
        "passed": true,
        "label": "quality_clean_upgrade",
        "reasons": v.reasons,
        "q_rank": [q_rank.0, q_rank.1, q_rank.2],
        "quality_summary": {
            "lossless_verdict": la.verdict,
            "codec": la.codec,
            "bitrate_kbps": la.bitrate_kbps,
            "sample_rate": la.sample_rate,
            "bit_depth": la.bit_depth,
            "duration_sec": measured_dur,
            "tail_5s_rms_db": tail_db,
            "median_cos": cmp_p.curve.params.median_cos,
            "intervals_count": 0,
        },
        "already_recorded": false,
    })
}

async fn eval_wv_candidate(
    ctx: Arc<V3Context>,
    ref_dur: Option<f64>,
    db_id: i64,
    item: Value,
    local_path: PathBuf,
    dl_out: DownloadOutcome,
    la: LosslessAnalysis,
) -> Value {
    let la_v = serde_json::to_value(&la).unwrap_or_else(|_| json!({}));
    let measured_dur = la.duration_sec.or(dl_out.duration_sec).unwrap_or(0.0);
    let tol = ctx.settings.replacement_wrong_version_dur_tol_s + 1.0;
    if let Some(rd) = ref_dur
        && measured_dur > 0.0
        && (measured_dur - rd).abs() > tol
    {
        let why = format!("measured_duration_outside_isrc_tol:{measured_dur:.1}_vs_{rd:.1}");
        update_cand_row(
            &ctx.pool,
            db_id,
            CandUpdate {
                lossless_info: Some(&la),
                reject_reason: Some(why.clone()),
                ..CandUpdate::default()
            },
        )
        .await;
        return json!({ "passed": false, "label": "duration_mismatch", "reasons": [why], "already_recorded": true });
    }
    if !la.decode_ok || la.verdict == "invalid" || la.noise_fake || la.verdict == "noise_fake" {
        let why = format!("{}:{}", la.verdict, la.reason);
        update_cand_row(
            &ctx.pool,
            db_id,
            CandUpdate {
                lossless_info: Some(&la),
                reject_reason: Some(format!("lossless_invalid_or_noise:{why}")),
                ..CandUpdate::default()
            },
        )
        .await;
        return json!({
            "passed": false,
            "label": "lossless_invalid_or_noise",
            "reasons": [if la.reason.is_empty() { la.verdict } else { la.reason }],
            "already_recorded": true,
        });
    }

    let Some(runner_arc) = &ctx.runner else {
        return json!({ "passed": false, "label": "verifier_error", "reasons": ["runner_missing"], "already_recorded": false });
    };
    let cand_sha = dl_out.sha256.clone().unwrap_or_default();
    let cmp_p = match verifier::compute_pair_comparison(
        &mut *runner_arc.lock().await,
        &AudioInputFile {
            sha: ctx.v1_sha.clone(),
            path: ctx.v1_path.clone(),
        },
        &AudioInputFile {
            sha: cand_sha.clone(),
            path: local_path,
        },
        &ctx.work_dir,
        None,
    )
    .await
    {
        Ok(c) => c,
        Err(e) => {
            return json!({ "passed": false, "label": "verifier_error", "reasons": [e.to_string()], "already_recorded": false });
        }
    };
    let v = verifier::classify_wrong_version_pair(
        &cmp_p.curve,
        &cmp_p.bass,
        Some(ctx.settings.gigaam_min_bg_cos),
        Some(ctx.settings.gigaam_min_bass_corr),
    );
    let q_rank = real_quality_rank(&la_v, ref_dur, Some(measured_dur));
    let is_direct = v.branch != "uncens_pipeline";
    let br = dl_out.bitrate_kbps.or(la.bitrate_kbps.map(|b| b as i32));
    update_cand_row(
        &ctx.pool,
        db_id,
        CandUpdate {
            lossless_info: Some(&la),
            duration_sec: (measured_dur > 0.0).then_some(measured_dur),
            bitrate_kbps: br,
            extra_probe: Some(json!({
                "pair_median_cos": cmp_p.curve.params.median_cos,
                "bass_med": cmp_p.bass.bass_med_cos,
                "wv_branch": v.branch,
            })),
            ..CandUpdate::default()
        },
    )
    .await;
    let v_json = serde_json::to_value(&v).unwrap_or_else(|_| json!({}));
    save_enc_pair(
        &ctx.pool,
        ctx.job_id,
        db_id,
        &ctx.v1_sha,
        &cand_sha,
        &cmp_p,
        &v_json,
    )
    .await;

    if !is_direct {
        ctx.wv_diverged.lock().await.push(json!({
            "db_id": db_id,
            "source": item.get("source"),
            "quality_summary": {
                "median_cos": cmp_p.curve.params.median_cos,
                "intervals": cmp_p.curve.intervals.len(),
            },
        }));
        return json!({
            "passed": false,
            "label": "censorship_divergence",
            "reasons": v.reasons,
            "already_recorded": true,
        });
    }
    json!({
        "passed": true,
        "label": v.branch,
        "branch": v.branch,
        "reasons": v.reasons,
        "q_rank": [q_rank.0, q_rank.1, q_rank.2],
        "quality_summary": {
            "lossless_verdict": la.verdict,
            "codec": la.codec,
            "bitrate_kbps": br,
            "duration_sec": (measured_dur > 0.0).then_some((measured_dur * 100.0).round() / 100.0),
            "median_cos_vs_v1": cmp_p.curve.params.median_cos,
            "intervals_count": cmp_p.curve.intervals.len(),
        },
        "already_recorded": false,
    })
}

// ══════════════════════════════════════════════════════════════════════════════
// Apply chosen candidate atomically
// ══════════════════════════════════════════════════════════════════════════════

pub async fn apply_candidate_v3(
    pool: &PgPool,
    settings: &Settings,
    job_id: i64,
    cand_db_id: i64,
    auto: bool,
    rebuild_transcodes: bool,
) -> Value {
    let job_row = match sqlx::query(
        "SELECT id, track_id, kind, batch_no, metrics, evidence FROM replacement_jobs WHERE id = $1",
    )
    .bind(job_id)
    .fetch_optional(pool)
    .await
    {
        Ok(Some(r)) => r,
        _ => return json!({ "applied": false, "error": "job_not_found" }),
    };
    let track_id: i64 = job_row.try_get("track_id").unwrap_or(0);
    let kind: String = job_row.try_get("kind").unwrap_or_default();
    let batch_no: i32 = job_row.try_get("batch_no").unwrap_or(1);
    let metrics = job_row
        .try_get::<sqlx::types::Json<Value>, _>("metrics")
        .map(|j| j.0)
        .unwrap_or_else(|_| json!({}));
    let evidence = job_row
        .try_get::<sqlx::types::Json<Value>, _>("evidence")
        .map(|j| j.0)
        .unwrap_or_else(|_| json!({}));
    let mut report = metrics
        .get("report")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    let cand_row = match sqlx::query(
        "SELECT id, source, staging_path FROM replacement_candidates WHERE id = $1 AND job_id = $2",
    )
    .bind(cand_db_id)
    .bind(job_id)
    .fetch_optional(pool)
    .await
    {
        Ok(Some(r)) => r,
        _ => {
            let _ = write_job(
                pool,
                job_id,
                JobPatch {
                    state: Some("failed".to_owned()),
                    error: Some("candidate_staging_missing".to_owned()),
                    finished: Some(true),
                    ..JobPatch::default()
                },
            )
            .await;
            return json!({ "applied": false, "error": "candidate_staging_missing" });
        }
    };
    let cand_source: String = cand_row.try_get("source").unwrap_or_default();
    let staging_path_str: String = cand_row
        .try_get::<Option<String>, _>("staging_path")
        .ok()
        .flatten()
        .unwrap_or_default();
    if staging_path_str.is_empty() {
        let _ = write_job(
            pool,
            job_id,
            JobPatch {
                state: Some("failed".to_owned()),
                error: Some("candidate_staging_missing".to_owned()),
                finished: Some(true),
                ..JobPatch::default()
            },
        )
        .await;
        return json!({ "applied": false, "error": "candidate_staging_missing" });
    }
    let staged = PathBuf::from(&staging_path_str);
    if !staged.is_file() {
        let _ = write_job(
            pool,
            job_id,
            JobPatch {
                state: Some("failed".to_owned()),
                error: Some(format!("staged_file_missing:{staging_path_str}")),
                finished: Some(true),
                ..JobPatch::default()
            },
        )
        .await;
        return json!({ "applied": false, "error": "staged_file_missing" });
    }

    let t_row = match sqlx::query(
        "SELECT title, artists, album, year, isrc, duration_sec, identity_hash FROM tracks WHERE id = $1",
    )
    .bind(track_id)
    .fetch_optional(pool)
    .await
    {
        Ok(Some(r)) => r,
        _ => {
            let _ = write_job(
                pool,
                job_id,
                JobPatch {
                    state: Some("failed".to_owned()),
                    error: Some("track_not_found".to_owned()),
                    finished: Some(true),
                    ..JobPatch::default()
                },
            )
            .await;
            return json!({ "applied": false, "error": "track_not_found" });
        }
    };
    let before_title: String = t_row.try_get("title").unwrap_or_default();
    let before_artists: Vec<String> = t_row.try_get("artists").unwrap_or_default();
    let before_album: Option<String> = t_row.try_get("album").ok().flatten();
    let before_year: Option<i32> = t_row.try_get("year").ok().flatten();
    let before_isrc: Option<String> = t_row.try_get("isrc").ok().flatten();
    let before_dur: Option<i32> = t_row.try_get("duration_sec").ok().flatten();
    let before_ih: Option<String> = t_row.try_get("identity_hash").ok().flatten();

    let before_meta = json!({
        "title": before_title,
        "artists": before_artists,
        "album": before_album,
        "year": before_year,
        "isrc": before_isrc,
        "duration_sec": before_dur,
        "identity_hash": before_ih,
    });

    let is_cancelled_pre =
        sqlx::query_scalar::<_, String>("SELECT state FROM replacement_jobs WHERE id = $1")
            .bind(job_id)
            .fetch_optional(pool)
            .await
            .ok()
            .flatten()
            .is_some_and(|st| st == "cancelled");
    if is_cancelled_pre {
        return json!({ "applied": false, "cancelled": true });
    }

    let existing_ver: Option<i64> = sqlx::query_scalar(
        "SELECT id FROM track_versions WHERE track_id = $1 AND job_id = $2 ORDER BY id DESC LIMIT 1",
    )
    .bind(track_id)
    .bind(job_id)
    .fetch_optional(pool)
    .await
    .ok()
    .flatten();
    if let Some(vid) = existing_ver {
        let _ = write_job(
            pool,
            job_id,
            JobPatch {
                state: Some("applied".to_owned()),
                applied_candidate_id: Some(cand_db_id),
                applied_version_id: Some(vid),
                finished: Some(true),
                clear_error: true,
                ..JobPatch::default()
            },
        )
        .await;
        return json!({ "applied": true, "idempotent": true, "version_id": vid });
    }

    let mut identity_updated = false;
    struct PendingMetaUpdate {
        title: String,
        artists: Vec<String>,
        album: Option<String>,
        year: Option<i32>,
        isrc: Option<String>,
        identity_hash: String,
    }
    let mut pending_meta_update: Option<PendingMetaUpdate> = None;
    let mut pending_isrc_fill: Option<String> = None;
    if kind == "wrong_version" || kind == "bad_quality" {
        let ref_info = report
            .get("reference")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let canon = ref_info
            .get("canonical")
            .or_else(|| evidence.get("canonical_target"))
            .cloned()
            .unwrap_or_else(|| json!({}));
        let nt = canon
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&before_title)
            .to_owned();
        let na: Vec<String> = canon
            .get("artists")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .filter(|v: &Vec<String>| !v.is_empty())
            .unwrap_or_else(|| before_artists.clone());
        let nisrc = ref_info
            .get("isrc")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| before_isrc.clone());
        let new_ih = identity_hash(Some(&nt), &na);

        // Check BOTH identity_hash and ISRC collisions without swallowing DB errors.
        let others = match sqlx::query(
            r#"
            SELECT t.id, t.title, t.duration_sec, t.isrc
            FROM tracks t
            WHERE t.id <> $2
              AND (
                  (t.identity_hash = $1 AND EXISTS (
                      SELECT 1 FROM track_sources s
                      WHERE s.track_id = t.id AND s.connector = 'local' AND s.available = TRUE
                  ))
                  OR ($3::text IS NOT NULL AND UPPER(t.isrc) = UPPER($3))
              )
            LIMIT 5
            "#,
        )
        .bind(&new_ih)
        .bind(track_id)
        .bind(&nisrc)
        .fetch_all(pool)
        .await
        {
            Ok(rows) => rows,
            Err(e) => {
                tracing::error!(job_id, error = %e, "collision check query failed");
                return json!({ "applied": false, "error": format!("collision_check_db:{e}") });
            }
        };

        let ref_dur_num = ref_info
            .get("ref_duration_s")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let mut real_collision = Vec::new();
        for o in others {
            let oid: i64 = o.try_get("id").unwrap_or(0);
            let otitle: String = o.try_get("title").unwrap_or_default();
            let odur: Option<i32> = o.try_get("duration_sec").ok().flatten();
            let oisrc: Option<String> = o.try_get("isrc").ok().flatten();
            let same_isrc = match (&nisrc, &oisrc) {
                (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
                _ => false,
            };
            let dur_close = ref_dur_num > 0.0
                && odur.is_some_and(|d| d > 0 && (d as f64 - ref_dur_num).abs() <= 15.0);
            if same_isrc || dur_close || ref_dur_num == 0.0 {
                real_collision.push(json!({
                    "track_id": oid,
                    "title": otitle,
                    "duration_sec": odur,
                    "isrc": oisrc,
                    "reason": if same_isrc { "isrc_collision" } else { "identity_collision" },
                }));
            }
        }
        if !real_collision.is_empty() {
            let apply_val = json!({
                "applied": false,
                "auto": auto,
                "review_reason": "metadata_identity_collision",
                "collision_tracks": real_collision,
                "proposed_metadata": { "title": nt, "artists": na, "isrc": nisrc },
            });
            report.insert("apply".to_owned(), apply_val.clone());
            let mut extra = serde_json::Map::new();
            extra.insert("before_metadata".to_owned(), before_meta);
            if let Err(e) = write_job(
                pool,
                job_id,
                JobPatch {
                    state: Some("review".to_owned()),
                    report: Some(Value::Object(report)),
                    applied_candidate_id: Some(cand_db_id),
                    clear_error: true,
                    finished: Some(true),
                    extra_metrics: Some(extra),
                    ..JobPatch::default()
                },
            )
            .await
            {
                tracing::error!(job_id, error = %e, "failed to move colliding job to review");
                return json!({ "applied": false, "error": e.to_string() });
            }
            save_decision(
                pool,
                job_id,
                batch_no.max(1),
                "review_identity_collision",
                Some(cand_db_id),
                &[cand_db_id],
                &format!("Duplicate card/ISRC collision: {real_collision:?}"),
                0.0,
            )
            .await;
            return apply_val;
        }

        let new_album = canon
            .get("album")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| before_album.clone());
        let new_year = canon
            .get("year")
            .and_then(Value::as_i64)
            .map(|y| y as i32)
            .or(before_year);
        pending_meta_update = Some(PendingMetaUpdate {
            title: nt,
            artists: na,
            album: new_album,
            year: new_year,
            isrc: nisrc,
            identity_hash: new_ih,
        });
    } else if before_isrc.is_none()
        && let Some(isrc_fill) = report
            .get("reference")
            .and_then(|r| r.get("isrc"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        // Only fill missing ISRC if no other track already owns it (prevents tracks_isrc_key crash).
        let isrc_conflict: Option<i64> = sqlx::query_scalar(
            "SELECT id FROM tracks WHERE UPPER(isrc) = UPPER($1) AND id <> $2 LIMIT 1",
        )
        .bind(isrc_fill)
        .bind(track_id)
        .fetch_optional(pool)
        .await
        .ok()
        .flatten();
        if let Some(conflict_id) = isrc_conflict {
            tracing::warn!(
                job_id,
                track_id,
                conflict_id,
                isrc = isrc_fill,
                "skipping ISRC fill due to existing duplicate track"
            );
            report.insert(
                "isrc_collision_skipped".to_owned(),
                json!({ "isrc": isrc_fill, "conflictTrackId": conflict_id }),
            );
        } else {
            pending_isrc_fill = Some(isrc_fill.to_owned());
        }
    }

    let mut extra = serde_json::Map::new();
    extra.insert("before_metadata".to_owned(), before_meta.clone());
    if let Err(e) = write_job(
        pool,
        job_id,
        JobPatch {
            state: Some("applying".to_owned()),
            applied_candidate_id: Some(cand_db_id),
            report: Some(Value::Object(report.clone())),
            extra_metrics: Some(extra),
            ..JobPatch::default()
        },
    )
    .await
    {
        tracing::error!(job_id, error = %e, "failed to persist applying state");
        return json!({ "applied": false, "error": e.to_string() });
    }

    let t0 = Instant::now();
    let ext = staged
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| format!(".{}", s.to_ascii_lowercase()))
        .unwrap_or_else(|| ".mp3".to_owned());
    let mime = mime_by_ext(&ext);
    let tmp_incoming = library::staging_dir(settings).join(format!(
        "repl-{job_id}-{}{ext}",
        &Uuid::new_v4().simple().to_string()[..8]
    ));
    let reason_trunc: String = kind.chars().take(32).collect();
    let copy_src = staged.clone();
    let copy_dst = tmp_incoming.clone();
    let copy_res = tokio::task::spawn_blocking(move || std::fs::copy(&copy_src, &copy_dst)).await;
    let replaced = match copy_res {
        Ok(Ok(_)) => {
            let res = library::replace_track_file(
                pool,
                settings,
                track_id,
                &tmp_incoming,
                mime,
                &reason_trunc,
                false,
                Some(job_id),
                true,
                rebuild_transcodes,
            )
            .await;
            let _ = tokio::fs::remove_file(&tmp_incoming).await;
            res
        }
        Ok(Err(e)) => Err(library::LibraryError::Io(e)),
        Err(e) => Err(library::LibraryError::Io(std::io::Error::other(e))),
    };

    let replaced = match replaced {
        Ok(r) => r,
        Err(err) => {
            tracing::error!(job_id, error = %err, "apply_candidate_v3 failed");
            let apply_val = json!({ "applied": false, "error": err.to_string(), "auto": auto });
            report.insert("apply".to_owned(), apply_val.clone());
            let _ = write_job(
                pool,
                job_id,
                JobPatch {
                    state: Some("failed".to_owned()),
                    error: Some(format!("apply_error:{err}")),
                    report: Some(Value::Object(report)),
                    finished: Some(true),
                    ..JobPatch::default()
                },
            )
            .await;
            return apply_val;
        }
    };

    // Apply metadata update strictly AFTER replace_track_file succeeds (prevents metadata/file split-brain).
    if let Some(pm) = pending_meta_update {
        match sqlx::query(
            r#"
            UPDATE tracks
            SET title = $1, artists = $2, album = $3, isrc = $4, year = COALESCE($5, year), identity_hash = $6
            WHERE id = $7
            "#,
        )
        .bind(&pm.title)
        .bind(&pm.artists)
        .bind(&pm.album)
        .bind(&pm.isrc)
        .bind(pm.year)
        .bind(&pm.identity_hash)
        .bind(track_id)
        .execute(pool)
        .await
        {
            Ok(_) => identity_updated = true,
            Err(e) => {
                tracing::error!(job_id, track_id, error = %e, "post-swap metadata UPDATE failed");
                report.insert("metadata_update_error".to_owned(), json!(e.to_string()));
            }
        }
    } else if let Some(isrc_fill) = pending_isrc_fill
        && let Err(e) = sqlx::query("UPDATE tracks SET isrc = $1 WHERE id = $2")
            .bind(&isrc_fill)
            .bind(track_id)
            .execute(pool)
            .await
    {
        tracing::warn!(job_id, track_id, error = %e, "isrc fill UPDATE skipped");
    }

    let after_meta = sqlx::query(
        "SELECT title, artists, album, year, isrc, duration_sec, identity_hash FROM tracks WHERE id = $1",
    )
    .bind(track_id)
    .fetch_optional(pool)
    .await
    .ok()
    .flatten()
    .map(|r| {
        json!({
            "title": r.try_get::<String, _>("title").unwrap_or_default(),
            "artists": r.try_get::<Vec<String>, _>("artists").unwrap_or_default(),
            "album": r.try_get::<Option<String>, _>("album").ok().flatten(),
            "year": r.try_get::<Option<i32>, _>("year").ok().flatten(),
            "isrc": r.try_get::<Option<String>, _>("isrc").ok().flatten(),
            "duration_sec": r.try_get::<Option<i32>, _>("duration_sec").ok().flatten(),
            "identity_hash": r.try_get::<Option<String>, _>("identity_hash").ok().flatten(),
        })
    })
    .unwrap_or(before_meta.clone());

    if kind == "censored" {
        let _ = sqlx::query(
            "UPDATE censorship_reports SET status = 'resolved', updated_at = NOW() WHERE track_id = $1 AND status = 'pending' AND reason = 'censored'",
        )
        .bind(track_id)
        .execute(pool)
        .await;
    }

    let vid = replaced.version_id;
    let apply_val = json!({
        "applied": true,
        "auto": auto,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
        "version_id": vid,
        "file_path": replaced.file_path,
        "codec": replaced.codec,
        "bitrate_kbps": replaced.bitrate_kbps,
        "quarantined": replaced.quarantined,
        "identity_updated": identity_updated,
        "before_metadata": before_meta,
        "after_metadata": after_meta,
        "rollback_endpoint": vid.map(|v| format!("/admin/api/replacements/versions/{v}/rollback")),
    });
    report.insert("apply".to_owned(), apply_val.clone());
    report.insert(
        "summary".to_owned(),
        json!({
            "state": "applied",
            "auto_applied": auto,
            "branch": report.get("branch"),
            "chosen_candidate_id": cand_db_id,
            "source": cand_source,
            "version_id": vid,
            "isrc": after_meta.get("isrc"),
        }),
    );

    if let Err(e) = write_job(
        pool,
        job_id,
        JobPatch {
            state: Some("applied".to_owned()),
            report: Some(Value::Object(report)),
            applied_candidate_id: Some(cand_db_id),
            applied_version_id: vid,
            finished: Some(true),
            clear_error: true,
            ..JobPatch::default()
        },
    )
    .await
    {
        tracing::error!(job_id, error = %e, "failed to persist applied state");
        return json!({ "applied": false, "error": e.to_string() });
    }
    save_decision(
        pool,
        job_id,
        batch_no.max(1),
        if auto {
            "applied_auto"
        } else {
            "applied_manual"
        },
        Some(cand_db_id),
        &[cand_db_id],
        &format!("Replaced with candidate #{cand_db_id} ({cand_source}); version_id={vid:?}"),
        t0.elapsed().as_secs_f64(),
    )
    .await;
    apply_val
}

// ══════════════════════════════════════════════════════════════════════════════
// Main job coordinator
// ══════════════════════════════════════════════════════════════════════════════

fn build_stream_adapters(
    settings: &Settings,
    registry: Arc<ConnectorRegistry>,
    pool: PgPool,
    include_soul: bool,
    shared_soul: Option<Arc<SoulseekAdapter>>,
) -> Vec<Arc<dyn SourceAdapter>> {
    let mut adapters: Vec<Arc<dyn SourceAdapter>> = Vec::new();
    if include_soul {
        let soul =
            shared_soul.unwrap_or_else(|| Arc::new(SoulseekAdapter::from_settings(settings)));
        if soul.configured() {
            adapters.push(soul);
        }
    }
    adapters.push(Arc::new(ConnectorStreamAdapter::new(
        "vk",
        Arc::clone(&registry),
        Some(pool.clone()),
        3,
    )));
    adapters.push(Arc::new(ConnectorStreamAdapter::new(
        "soundcloud",
        registry,
        Some(pool),
        3,
    )));
    adapters
}

fn pick_best_passer(passers: &[Value]) -> Option<Value> {
    passers
        .iter()
        .max_by(|a, b| {
            let qa = a.get("q_rank").and_then(Value::as_array);
            let qb = b.get("q_rank").and_then(Value::as_array);
            let key = |arr: Option<&Vec<Value>>, v: &Value| {
                let g = |i: usize| {
                    arr.and_then(|x| x.get(i))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0)
                };
                let p = v
                    .pointer("/item/priority_score")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                (g(0), g(1), g(2), p)
            };
            let ka = key(qa, a);
            let kb = key(qb, b);
            ka.0.total_cmp(&kb.0)
                .then_with(|| ka.1.total_cmp(&kb.1))
                .then_with(|| ka.2.total_cmp(&kb.2))
                .then_with(|| ka.3.total_cmp(&kb.3))
        })
        .cloned()
}

fn make_summary(
    ctx: &V3Context,
    branch: Option<&Value>,
    ref_info: &Value,
    winner: Option<&Value>,
    outcome: &str,
) -> Value {
    json!({
        "state": outcome,
        "branch": branch,
        "engine": "v3_deterministic",
        "chosen_candidate_id": winner.and_then(|w| w.get("db_id")),
        "source": winner.and_then(|w| w.pointer("/item/source")),
        "isrc": ref_info.get("isrc"),
        "ref_duration_s": ref_info.get("ref_duration_s"),
        "total_elapsed_s": (ctx.t_start.elapsed().as_secs_f64() * 100.0).round() / 100.0,
    })
}

async fn finish_not_found_or_retry(
    ctx: &V3Context,
    include_soul: bool,
    reason: &str,
    phase_report: &Value,
) {
    let any_source_ok = phase_report
        .get("connectors")
        .and_then(Value::as_object)
        .is_some_and(|conns| {
            conns.values().any(|c| {
                c.get("queries")
                    .and_then(Value::as_array)
                    .is_some_and(|qs| {
                        qs.iter()
                            .any(|q| q.get("status").and_then(Value::as_str) == Some("ok"))
                    })
            })
        });
    let metrics = sqlx::query_scalar::<_, sqlx::types::Json<Value>>(
        "SELECT metrics FROM replacement_jobs WHERE id = $1",
    )
    .bind(ctx.job_id)
    .fetch_optional(&ctx.pool)
    .await
    .ok()
    .flatten()
    .map(|j| j.0)
    .unwrap_or_else(|| json!({}));
    let infra_retries = metrics
        .get("infra_retries")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if !any_source_ok && infra_retries < 8 {
        if let Some(obj) = ctx.report.lock().await.as_object_mut() {
            obj.insert(
                "summary".to_owned(),
                json!({
                    "state": "requeued_infra_offline",
                    "infra_retries": infra_retries + 1,
                    "reason": reason,
                }),
            );
        }
        let mut extra = serde_json::Map::new();
        extra.insert("infra_retries".to_owned(), json!(infra_retries + 1));
        let _ = write_job(
            &ctx.pool,
            ctx.job_id,
            JobPatch {
                state: Some("queued".to_owned()),
                report: Some(ctx.report.lock().await.clone()),
                error: Some("all_sources_unavailable_requeued".to_owned()),
                finished: Some(false),
                run_after_interval: Some("5 minutes"),
                extra_metrics: Some(extra),
                ..JobPatch::default()
            },
        )
        .await;
        return;
    }

    if let Some(obj) = ctx.report.lock().await.as_object_mut() {
        obj.insert(
            "summary".to_owned(),
            json!({
                "state": "not_found",
                "reason": reason,
                "any_source_ok": any_source_ok,
                "soulseek_included": include_soul,
                "partial_sources": !include_soul,
            }),
        );
    }
    let _ = write_job(
        &ctx.pool,
        ctx.job_id,
        JobPatch {
            state: Some("not_found".to_owned()),
            report: Some(ctx.report.lock().await.clone()),
            error: if include_soul {
                None
            } else {
                Some(format!("{reason};soulseek_offline_bypassed"))
            },
            clear_error: include_soul,
            finished: Some(true),
            ..JobPatch::default()
        },
    )
    .await;
}

#[derive(Debug, Clone)]
pub struct ClaimedJob {
    pub id: i64,
    pub track_id: i64,
    pub kind: String,
    pub state: String,
    pub batch_no: i32,
    pub shadow: bool,
    pub applied_candidate_id: Option<i64>,
    pub metrics: Value,
}

pub async fn process_job_v3(
    pool: &PgPool,
    settings: &Settings,
    registry: Arc<ConnectorRegistry>,
    job: &ClaimedJob,
    soul_adapter: Option<Arc<SoulseekAdapter>>,
) {
    if job.kind == "wrong_metadata" {
        if job.state == "applying" {
            let _ = apply_wrong_metadata_from_job(pool, job.id, job.track_id).await;
        } else {
            process_wrong_metadata_job(pool, settings, registry, job).await;
        }
        return;
    }
    if job.state == "applying" {
        let cid = job.applied_candidate_id.unwrap_or(0);
        let _ = apply_candidate_v3(pool, settings, job.id, cid, false, true).await;
        return;
    }

    let track_row = sqlx::query(
        r#"
        SELECT t.title, t.artists, t.duration_sec, t.isrc, ts.file_path
        FROM tracks t
        LEFT JOIN LATERAL (
            SELECT file_path FROM track_sources
            WHERE track_id = t.id AND connector = 'local' AND available = TRUE
            ORDER BY updated_at DESC LIMIT 1
        ) ts ON TRUE
        WHERE t.id = $1
        "#,
    )
    .bind(job.track_id)
    .fetch_optional(pool)
    .await
    .ok()
    .flatten();

    let mut report = json!({
        "engine_version": "v3_deterministic",
        "job_id": job.id,
        "track_id": job.track_id,
        "kind": job.kind,
        "started_at": Utc::now().to_rfc3339(),
        "llm_used": false,
        "roformer_used": false,
        "fckcensor_used": false,
    });

    let Some(trow) = track_row else {
        let _ = write_job(
            pool,
            job.id,
            JobPatch {
                state: Some("failed".to_owned()),
                error: Some("missing_local_v1_file".to_owned()),
                report: Some(report),
                finished: Some(true),
                ..JobPatch::default()
            },
        )
        .await;
        return;
    };
    let v1_path_str: String = trow
        .try_get::<Option<String>, _>("file_path")
        .ok()
        .flatten()
        .unwrap_or_default();
    let v1_path = PathBuf::from(&v1_path_str);
    if v1_path_str.is_empty() || !v1_path.is_file() {
        let _ = write_job(
            pool,
            job.id,
            JobPatch {
                state: Some("failed".to_owned()),
                error: Some("missing_local_v1_file".to_owned()),
                report: Some(report),
                finished: Some(true),
                ..JobPatch::default()
            },
        )
        .await;
        return;
    }

    let mut include_soul = true;
    let soul_check = soul_adapter
        .clone()
        .unwrap_or_else(|| Arc::new(SoulseekAdapter::from_settings(settings)));
    if !soul_check.configured() {
        include_soul = false;
        report["soulseek_note"] = json!("SLSKD_URL not configured");
        if job.kind == "quality_scan" {
            let _ = write_job(
                pool,
                job.id,
                JobPatch {
                    state: Some("queued".to_owned()),
                    report: Some(report),
                    error: Some("soulseek_unconfigured".to_owned()),
                    finished: Some(false),
                    run_after_interval: Some("6 hours"),
                    ..JobPatch::default()
                },
            )
            .await;
            return;
        }
    } else {
        let sh = soul_check.health_checked(false).await;
        if sh.status != "ok" {
            let _ = soul_check.supervisor_tick_full(Some(pool)).await;
            let mut sw = job
                .metrics
                .get("soulseek_wait")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let now_iso = Utc::now().to_rfc3339();
            let first_iso = sw
                .get("first_wait_at")
                .and_then(Value::as_str)
                .unwrap_or(&now_iso)
                .to_owned();
            let waited_s = DateTime::parse_from_rfc3339(&first_iso)
                .map(|dt| (Utc::now() - dt.with_timezone(&Utc)).num_seconds().max(0) as f64)
                .unwrap_or(0.0);
            let cycles = sw.get("cycles").and_then(Value::as_u64).unwrap_or(0) + 1;
            sw.insert("first_wait_at".to_owned(), json!(first_iso));
            sw.insert("last_wait_at".to_owned(), json!(now_iso));
            sw.insert("cycles".to_owned(), json!(cycles));
            sw.insert(
                "last_health".to_owned(),
                serde_json::to_value(&sh).unwrap_or(Value::Null),
            );
            sw.insert(
                "waited_s".to_owned(),
                json!((waited_s * 10.0).round() / 10.0),
            );
            let sw_val = Value::Object(sw);
            report["soulseek_wait"] = sw_val.clone();

            if job.kind == "quality_scan" {
                let mut extra = serde_json::Map::new();
                extra.insert("soulseek_wait".to_owned(), sw_val);
                let _ = write_job(
                    pool,
                    job.id,
                    JobPatch {
                        state: Some("queued".to_owned()),
                        report: Some(report),
                        clear_error: true,
                        finished: Some(false),
                        run_after_interval: Some("20 minutes"),
                        extra_metrics: Some(extra),
                        ..JobPatch::default()
                    },
                )
                .await;
                return;
            }
            if waited_s < settings.replacement_soulseek_max_wait_s {
                let mut extra = serde_json::Map::new();
                extra.insert("soulseek_wait".to_owned(), sw_val);
                let _ = write_job(
                    pool,
                    job.id,
                    JobPatch {
                        state: Some("queued".to_owned()),
                        report: Some(report),
                        clear_error: true,
                        finished: Some(false),
                        run_after_interval: Some("20 seconds"),
                        extra_metrics: Some(extra),
                        ..JobPatch::default()
                    },
                )
                .await;
                return;
            }
            include_soul = false;
            report["soulseek_skipped_after_wait_s"] = json!((waited_s * 10.0).round() / 10.0);
        }
    }

    let store = EmbeddingStore::new(&settings.replacement_cache_dir);
    let runner = Arc::new(Mutex::new(GigaAMRunner::new(
        store.clone(),
        VerifierConfig::from_settings(settings),
    )));
    let work_dir = settings.replacement_cache_dir.join("tmp").join(format!(
        "job_{}_{}",
        job.id,
        &Uuid::new_v4().simple().to_string()[..8]
    ));
    let _ = std::fs::create_dir_all(&work_dir);
    let staging_root = settings.uncensored_staging_dir.join(job.id.to_string());
    let _ = std::fs::create_dir_all(&staging_root);

    let v1_sha = {
        let p = v1_path.clone();
        tokio::task::spawn_blocking(move || sha256_file(&p))
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default()
    };
    let probe_v1 = {
        let p = v1_path.clone();
        tokio::task::spawn_blocking(move || ffprobe_info(&p, 25))
            .await
            .unwrap_or_default()
    };

    let t_title: String = trow.try_get("title").unwrap_or_default();
    let t_artists: Vec<String> = trow.try_get("artists").unwrap_or_default();
    let t_dur: Option<i32> = trow.try_get("duration_sec").ok().flatten();
    let t_isrc: Option<String> = trow.try_get("isrc").ok().flatten();
    let track_input = TrackInput {
        title: t_title.clone(),
        artists: t_artists.clone(),
        duration_sec: t_dur.map(|d| d as f64),
        isrc: t_isrc.clone(),
        file_path: Some(v1_path_str.clone()),
    };

    let source_meta_rows: Vec<SourceMetaRow> = sqlx::query(
        "SELECT connector, external_id, title, artists, album, isrc, duration_sec FROM track_source_metadata WHERE track_id = $1",
    )
    .bind(job.track_id)
    .fetch_all(pool)
    .await
    .unwrap_or_default()
    .into_iter()
    .map(|r| SourceMetaRow {
        connector: r.try_get("connector").unwrap_or_default(),
        external_id: r.try_get("external_id").unwrap_or_default(),
        title: r.try_get("title").unwrap_or_default(),
        artists: r.try_get("artists").unwrap_or_default(),
        album: r.try_get::<Option<String>, _>("album").ok().flatten().unwrap_or_default(),
        isrc: r.try_get::<Option<String>, _>("isrc").ok().flatten(),
        duration_sec: r.try_get::<Option<i32>, _>("duration_sec").ok().flatten().map(|d| d as f64),
    })
    .collect();

    report["v1"] = json!({
        "sha256": v1_sha,
        "file_duration_sec": probe_v1.duration_sec,
        "codec": probe_v1.codec,
        "bitrate_kbps": probe_v1.bitrate_kbps,
        "db_duration_sec": t_dur,
        "db_title": t_title,
        "db_artists": t_artists,
        "db_isrc": t_isrc,
    });

    let ctx = Arc::new(V3Context {
        pool: pool.clone(),
        settings: settings.clone(),
        job_id: job.id,
        batch_no: job.batch_no,
        track_id: job.track_id,
        kind: job.kind.clone(),
        shadow: job.shadow,
        v1_path: v1_path.clone(),
        v1_sha: v1_sha.clone(),
        probe_v1: probe_v1.clone(),
        runner: Some(runner),
        store: store.clone(),
        work_dir: work_dir.clone(),
        staging_dir: staging_root.clone(),
        used_shas: Mutex::new(HashSet::new()),
        la_cache: Mutex::new(HashMap::new()),
        la_sem: Arc::new(Semaphore::new(1)),
        custom_analyzer: None,
        wv_diverged: Mutex::new(Vec::new()),
        report: Mutex::new(report),
        run_seq: Mutex::new(0),
        t_start: Instant::now(),
    });

    let _ = write_job(
        pool,
        job.id,
        JobPatch {
            state: Some("collecting".to_owned()),
            report: Some(ctx.report.lock().await.clone()),
            started: true,
            clear_error: true,
            ..JobPatch::default()
        },
    )
    .await;

    let min_host: f64 = std::env::var("REPLACEMENT_MIN_HOST_AVAIL_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1500.0);
    let min_cg: f64 = std::env::var("REPLACEMENT_MIN_CGROUP_RAM_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1200.0);
    if let Some(ram_block) = ram_guard_blocker(
        min_host,
        min_cg,
        "/proc/meminfo",
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ) {
        if let Some(obj) = ctx.report.lock().await.as_object_mut() {
            obj.insert("ram_wait".to_owned(), ram_block.clone());
        }
        let mut extra = serde_json::Map::new();
        extra.insert("ram_wait".to_owned(), ram_block);
        let _ = write_job(
            pool,
            job.id,
            JobPatch {
                state: Some("queued".to_owned()),
                report: Some(ctx.report.lock().await.clone()),
                error: Some("ram_budget_wait".to_owned()),
                finished: Some(false),
                run_after_interval: Some("5 minutes"),
                extra_metrics: Some(extra),
                ..JobPatch::default()
            },
        )
        .await;
        let _ = std::fs::remove_dir_all(&work_dir);
        return;
    }

    let searcher = RegistryCatalogSearcher(Arc::clone(&registry));
    let adapters =
        build_stream_adapters(settings, registry, pool.clone(), include_soul, soul_adapter);

    match job.kind.as_str() {
        "censored" => {
            let ref_info = resolve_reference(
                &searcher,
                &track_input,
                "censored",
                &probe_v1,
                None,
                &source_meta_rows,
            )
            .await;
            let ref_dur = ref_info.get("ref_duration_s").and_then(Value::as_f64);
            if let Some(obj) = ctx.report.lock().await.as_object_mut() {
                obj.insert("reference".to_owned(), ref_info.clone());
                obj.insert("branch".to_owned(), json!("uncens"));
            }
            let ctx_eval = Arc::clone(&ctx);
            let eval_cb: EvalCallback = Arc::new(move |db_id, _item, path, dl, la| {
                let c = Arc::clone(&ctx_eval);
                Box::pin(
                    async move { eval_uncens_candidate(c, ref_dur, db_id, path, dl, la).await },
                )
            });
            let stop_cb: StopRuleFn = Arc::new(|passers| {
                passers.iter().any(|p| {
                    p.pointer("/quality_summary/lossless_verdict")
                        .and_then(Value::as_str)
                        == Some("verified_clean")
                        && is_lossless_codec_str(
                            p.pointer("/quality_summary/codec")
                                .and_then(Value::as_str)
                                .unwrap_or(""),
                        )
                }) || passers.len() >= 2
            });
            let res = execute_pool_phase(
                Arc::clone(&ctx),
                "uncensored",
                &ref_info,
                &adapters,
                eval_cb,
                stop_cb,
                "uncens_phase",
                None,
                None,
            )
            .await;
            if res.get("cancelled").and_then(Value::as_bool) == Some(true) {
                return;
            }
            let passers = res
                .get("passers")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let winner = pick_best_passer(&passers);
            let summary = make_summary(
                &ctx,
                Some(&json!("uncens")),
                &ref_info,
                winner.as_ref(),
                if winner.is_some() {
                    "uncens_found"
                } else {
                    "not_found"
                },
            );
            if let Some(obj) = ctx.report.lock().await.as_object_mut() {
                obj.insert("summary".to_owned(), summary);
            }
            if let Some(w) = winner {
                let cid = w.get("db_id").and_then(Value::as_i64).unwrap_or(0);
                if ctx.shadow {
                    let ids: Vec<i64> = passers
                        .iter()
                        .filter_map(|p| p.get("db_id").and_then(Value::as_i64))
                        .collect();
                    save_decision(
                        pool,
                        job.id,
                        1,
                        "uncensored_review_shadow",
                        Some(cid),
                        &ids,
                        "Found uncensored candidate (shadow -> review)",
                        ctx.t_start.elapsed().as_secs_f64(),
                    )
                    .await;
                    let _ = write_job(
                        pool,
                        job.id,
                        JobPatch {
                            state: Some("review".to_owned()),
                            report: Some(ctx.report.lock().await.clone()),
                            applied_candidate_id: Some(cid),
                            finished: Some(true),
                            ..JobPatch::default()
                        },
                    )
                    .await;
                } else {
                    let _ = write_job(
                        pool,
                        job.id,
                        JobPatch {
                            report: Some(ctx.report.lock().await.clone()),
                            ..JobPatch::default()
                        },
                    )
                    .await;
                    let _ = apply_candidate_v3(pool, settings, job.id, cid, true, true).await;
                }
            } else {
                let ph = res
                    .get("phase_report")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                finish_not_found_or_retry(
                    &ctx,
                    include_soul,
                    "no_uncensored_candidate_verified",
                    &ph,
                )
                .await;
            }
        }
        "wrong_version" | "bad_quality" => {
            let meta_gate = evaluate_metadata_gate(&track_input, &probe_v1, &source_meta_rows);
            let ref_info = resolve_reference(
                &searcher,
                &track_input,
                "wrong_version",
                &probe_v1,
                Some(&meta_gate),
                &source_meta_rows,
            )
            .await;
            let ref_dur = ref_info.get("ref_duration_s").and_then(Value::as_f64);
            if let Some(obj) = ctx.report.lock().await.as_object_mut() {
                obj.insert("metadata_gate".to_owned(), meta_gate);
                obj.insert("reference".to_owned(), ref_info.clone());
                if let Some(ct) = ref_info.get("canonical") {
                    obj.insert("canonical_target".to_owned(), ct.clone());
                }
                obj.insert("branch".to_owned(), json!("isrc_direct"));
            }
            let _ = write_job(
                pool,
                job.id,
                JobPatch {
                    state: Some("downloading".to_owned()),
                    report: Some(ctx.report.lock().await.clone()),
                    ..JobPatch::default()
                },
            )
            .await;

            let ctx_eval = Arc::clone(&ctx);
            let eval_cb: EvalCallback = Arc::new(move |db_id, item, path, dl, la| {
                let c = Arc::clone(&ctx_eval);
                Box::pin(
                    async move { eval_wv_candidate(c, ref_dur, db_id, item, path, dl, la).await },
                )
            });
            let stop_cb: StopRuleFn = Arc::new(|passers| {
                passers.iter().any(|p| {
                    p.pointer("/quality_summary/lossless_verdict")
                        .and_then(Value::as_str)
                        == Some("verified_clean")
                        && is_lossless_codec_str(
                            p.pointer("/quality_summary/codec")
                                .and_then(Value::as_str)
                                .unwrap_or(""),
                        )
                }) || passers.len() >= 2
            });
            let res_wv = execute_pool_phase(
                Arc::clone(&ctx),
                "wrong_version",
                &ref_info,
                &adapters,
                eval_cb,
                stop_cb.clone(),
                "wrong_version_phase",
                None,
                None,
            )
            .await;
            if res_wv.get("cancelled").and_then(Value::as_bool) == Some(true) {
                return;
            }
            let passers_wv = res_wv
                .get("passers")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if let Some(w) = pick_best_passer(&passers_wv) {
                let cid = w.get("db_id").and_then(Value::as_i64).unwrap_or(0);
                let branch = if ctx.shadow {
                    "isrc_direct_shadow_review"
                } else {
                    "isrc_direct_auto_apply"
                };
                if let Some(obj) = ctx.report.lock().await.as_object_mut() {
                    obj.insert("branch".to_owned(), json!(branch));
                    obj.insert(
                        "summary".to_owned(),
                        make_summary(
                            &ctx,
                            Some(&json!(branch)),
                            &ref_info,
                            Some(&w),
                            "wrong_version_found",
                        ),
                    );
                }
                if ctx.shadow {
                    let ids: Vec<i64> = passers_wv
                        .iter()
                        .filter_map(|p| p.get("db_id").and_then(Value::as_i64))
                        .collect();
                    save_decision(
                        pool,
                        job.id,
                        1,
                        "wrong_version_review_shadow",
                        Some(cid),
                        &ids,
                        "ISRC candidate in shadow -> review",
                        ctx.t_start.elapsed().as_secs_f64(),
                    )
                    .await;
                    let _ = write_job(
                        pool,
                        job.id,
                        JobPatch {
                            state: Some("review".to_owned()),
                            report: Some(ctx.report.lock().await.clone()),
                            applied_candidate_id: Some(cid),
                            finished: Some(true),
                            ..JobPatch::default()
                        },
                    )
                    .await;
                } else {
                    let _ = write_job(
                        pool,
                        job.id,
                        JobPatch {
                            report: Some(ctx.report.lock().await.clone()),
                            ..JobPatch::default()
                        },
                    )
                    .await;
                    let _ = apply_candidate_v3(pool, settings, job.id, cid, true, true).await;
                }
            } else if !ctx.wv_diverged.lock().await.is_empty() {
                if let Some(obj) = ctx.report.lock().await.as_object_mut() {
                    obj.insert("branch".to_owned(), json!("uncens_fallback"));
                }
                let _ = write_job(
                    pool,
                    job.id,
                    JobPatch {
                        state: Some("collecting".to_owned()),
                        report: Some(ctx.report.lock().await.clone()),
                        ..JobPatch::default()
                    },
                )
                .await;
                let ctx_eval2 = Arc::clone(&ctx);
                let eval_cb2: EvalCallback = Arc::new(move |db_id, _item, path, dl, la| {
                    let c = Arc::clone(&ctx_eval2);
                    Box::pin(
                        async move { eval_uncens_candidate(c, ref_dur, db_id, path, dl, la).await },
                    )
                });
                let res2 = execute_pool_phase(
                    Arc::clone(&ctx),
                    "uncensored",
                    &ref_info,
                    &adapters,
                    eval_cb2,
                    stop_cb,
                    "uncens_fallback",
                    None,
                    None,
                )
                .await;
                if res2.get("cancelled").and_then(Value::as_bool) == Some(true) {
                    return;
                }
                let passers2 = res2
                    .get("passers")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                if let Some(w2) = pick_best_passer(&passers2) {
                    let cid = w2.get("db_id").and_then(Value::as_i64).unwrap_or(0);
                    if ctx.shadow {
                        let _ = write_job(
                            pool,
                            job.id,
                            JobPatch {
                                state: Some("review".to_owned()),
                                report: Some(ctx.report.lock().await.clone()),
                                applied_candidate_id: Some(cid),
                                finished: Some(true),
                                ..JobPatch::default()
                            },
                        )
                        .await;
                    } else {
                        let _ = write_job(
                            pool,
                            job.id,
                            JobPatch {
                                report: Some(ctx.report.lock().await.clone()),
                                ..JobPatch::default()
                            },
                        )
                        .await;
                        let _ = apply_candidate_v3(pool, settings, job.id, cid, true, true).await;
                    }
                } else {
                    let ph2 = res2
                        .get("phase_report")
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    finish_not_found_or_retry(
                        &ctx,
                        include_soul,
                        "no_candidate_after_uncens_fallback",
                        &ph2,
                    )
                    .await;
                }
            } else {
                let ph = res_wv
                    .get("phase_report")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                finish_not_found_or_retry(
                    &ctx,
                    include_soul,
                    "no_isrc_matching_uncensored_candidate",
                    &ph,
                )
                .await;
            }
        }
        "quality_scan" => {
            let ref_info = resolve_reference(
                &searcher,
                &track_input,
                "quality_scan",
                &probe_v1,
                None,
                &source_meta_rows,
            )
            .await;
            let ref_dur = ref_info.get("ref_duration_s").and_then(Value::as_f64);
            let q_adapters: Vec<Arc<dyn SourceAdapter>> = adapters
                .into_iter()
                .filter(|a| a.name() == "soulseek")
                .collect();
            if !include_soul || q_adapters.is_empty() {
                let _ = write_job(
                    pool,
                    job.id,
                    JobPatch {
                        state: Some("queued".to_owned()),
                        report: Some(ctx.report.lock().await.clone()),
                        error: Some("soulseek_required_for_quality_scan".to_owned()),
                        finished: Some(false),
                        run_after_interval: Some("6 hours"),
                        ..JobPatch::default()
                    },
                )
                .await;
                let _ = std::fs::remove_dir_all(&work_dir);
                return;
            }
            let v1_la = ctx.analyze_lossless(&v1_path, &v1_sha).await;
            if let Some(obj) = ctx.report.lock().await.as_object_mut() {
                obj.insert("reference".to_owned(), ref_info.clone());
                obj.insert("branch".to_owned(), json!("night_quality_scan"));
                if let Some(v1obj) = obj.get_mut("v1").and_then(Value::as_object_mut) {
                    v1obj.insert(
                        "lossless".to_owned(),
                        serde_json::to_value(&v1_la).unwrap_or(Value::Null),
                    );
                }
            }
            let (mem_shas, mem_sizes) =
                load_night_reject_memory(&settings.replacement_cache_dir, job.track_id);
            let ign_shas: HashSet<String> = mem_shas.iter().cloned().collect();
            let ign_sizes: HashSet<u64> = mem_sizes.iter().copied().collect();
            let ctx_eval = Arc::clone(&ctx);
            let eval_cb: EvalCallback = Arc::new(move |db_id, _item, path, dl, la| {
                let c = Arc::clone(&ctx_eval);
                let v1l = v1_la.clone();
                Box::pin(async move {
                    eval_quality_candidate(c, ref_dur, v1l, db_id, path, dl, la).await
                })
            });
            let stop_cb: StopRuleFn = Arc::new(|passers| !passers.is_empty());
            let res_q = execute_pool_phase(
                Arc::clone(&ctx),
                "quality",
                &ref_info,
                &q_adapters,
                eval_cb,
                stop_cb,
                "quality_phase",
                Some(&ign_sizes),
                Some(&ign_shas),
            )
            .await;
            if res_q.get("cancelled").and_then(Value::as_bool) == Some(true) {
                return;
            }
            let passers_q = res_q
                .get("passers")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if let Some(w) = passers_q.first() {
                let cid = w.get("db_id").and_then(Value::as_i64).unwrap_or(0);
                if ctx.shadow {
                    let _ = write_job(
                        pool,
                        job.id,
                        JobPatch {
                            state: Some("review".to_owned()),
                            report: Some(ctx.report.lock().await.clone()),
                            applied_candidate_id: Some(cid),
                            finished: Some(true),
                            ..JobPatch::default()
                        },
                    )
                    .await;
                } else {
                    if let Some(obj) = ctx.report.lock().await.as_object_mut() {
                        obj.insert("night_quality_auto_applied".to_owned(), json!(true));
                    }
                    let _ = write_job(
                        pool,
                        job.id,
                        JobPatch {
                            report: Some(ctx.report.lock().await.clone()),
                            ..JobPatch::default()
                        },
                    )
                    .await;
                    let _ = apply_candidate_v3(pool, settings, job.id, cid, true, true).await;
                }
            } else {
                let rows = sqlx::query(
                    "SELECT sha256, bytes FROM replacement_candidates WHERE job_id = $1 AND download_status = 'ok'",
                )
                .bind(job.id)
                .fetch_all(pool)
                .await
                .unwrap_or_default();
                let mut new_shas = mem_shas;
                let mut new_sizes = mem_sizes;
                for r in rows {
                    if let Ok(Some(s)) = r.try_get::<Option<String>, _>("sha256") {
                        new_shas.push(s);
                    }
                    if let Ok(Some(b)) = r.try_get::<Option<i64>, _>("bytes")
                        && b > 0
                    {
                        new_sizes.push(b as u64);
                    }
                }
                save_night_reject_memory(
                    &settings.replacement_cache_dir,
                    job.track_id,
                    &new_shas,
                    &new_sizes,
                );
                let ph = res_q
                    .get("phase_report")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                finish_not_found_or_retry(
                    &ctx,
                    include_soul,
                    "no_clean_quality_upgrade_found",
                    &ph,
                )
                .await;
            }
        }
        other => {
            let _ = write_job(
                pool,
                job.id,
                JobPatch {
                    state: Some("failed".to_owned()),
                    error: Some(format!("unknown_kind:{other}")),
                    report: Some(ctx.report.lock().await.clone()),
                    finished: Some(true),
                    ..JobPatch::default()
                },
            )
            .await;
        }
    }

    // Post-job cleanup of embeddings & staging files (preserve applied_candidate_id if review/applying).
    let mut keep_shas = HashSet::new();
    if !v1_sha.is_empty() {
        keep_shas.insert(v1_sha);
    }
    if let Ok(Some(sha)) = sqlx::query_scalar::<_, Option<String>>(
        "SELECT c.sha256 FROM replacement_jobs j JOIN replacement_candidates c ON c.id = j.applied_candidate_id WHERE j.id = $1",
    )
    .bind(job.id)
    .fetch_optional(pool)
    .await
    && let Some(s) = sha
    {
        keep_shas.insert(s);
    }
    let used = ctx.used_shas.lock().await.clone();
    let cleanup = store.cleanup_after_job(&used, &keep_shas, Some(settings.gigaam_emb_ttl_hours));

    let keep_file: Option<PathBuf> = sqlx::query(
        "SELECT j.state, c.staging_path FROM replacement_jobs j LEFT JOIN replacement_candidates c ON c.id = j.applied_candidate_id WHERE j.id = $1",
    )
    .bind(job.id)
    .fetch_optional(pool)
    .await
    .ok()
    .flatten()
    .and_then(|r| {
        let st: String = r.try_get("state").ok()?;
        if st == "review" || st == "applying" {
            r.try_get::<Option<String>, _>("staging_path")
                .ok()
                .flatten()
                .and_then(|p| std::fs::canonicalize(p).ok())
        } else {
            None
        }
    });

    if staging_root.is_dir() {
        let mut stack = vec![staging_root.clone()];
        let mut dirs = Vec::new();
        while let Some(d) = stack.pop() {
            dirs.push(d.clone());
            if let Ok(rd) = std::fs::read_dir(&d) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.is_file() {
                        let canon = std::fs::canonicalize(&p).ok();
                        if canon != keep_file {
                            let _ = std::fs::remove_file(&p);
                        }
                    }
                }
            }
        }
        for d in dirs.into_iter().rev() {
            let _ = std::fs::remove_dir(&d);
        }
    }

    if let Some(obj) = ctx.report.lock().await.as_object_mut() {
        obj.insert(
            "post_job_cleanup".to_owned(),
            serde_json::to_value(cleanup).unwrap_or(Value::Null),
        );
        obj.insert(
            "total_elapsed_s".to_owned(),
            json!((ctx.t_start.elapsed().as_secs_f64() * 100.0).round() / 100.0),
        );
    }
    let _ = write_job(
        pool,
        job.id,
        JobPatch {
            report: Some(ctx.report.lock().await.clone()),
            ..JobPatch::default()
        },
    )
    .await;
    let _ = std::fs::remove_dir_all(&work_dir);
}

// ══════════════════════════════════════════════════════════════════════════════
// wrong_metadata contour (no audio redownload: Shazam + AcoustID + catalog consensus)
// ══════════════════════════════════════════════════════════════════════════════

async fn apply_wrong_metadata_from_job(pool: &PgPool, job_id: i64, track_id: i64) -> Value {
    let row =
        match sqlx::query("SELECT state, evidence, metrics FROM replacement_jobs WHERE id = $1")
            .bind(job_id)
            .fetch_optional(pool)
            .await
        {
            Ok(Some(r)) => r,
            Ok(None) => return json!({ "applied": false, "error": "job_not_found" }),
            Err(e) => return json!({ "applied": false, "error": e.to_string() }),
        };
    let state: String = row.try_get("state").unwrap_or_default();
    if state == "cancelled" {
        return json!({ "applied": false, "cancelled": true });
    }
    let evidence = row
        .try_get::<sqlx::types::Json<Value>, _>("evidence")
        .map(|j| j.0)
        .unwrap_or_else(|_| json!({}));
    let proposed = evidence
        .get("proposedMetadata")
        .cloned()
        .unwrap_or(Value::Null);
    if !proposed.is_object() {
        let _ = write_job(
            pool,
            job_id,
            JobPatch {
                state: Some("failed".to_owned()),
                error: Some("missing_proposed_metadata".to_owned()),
                finished: Some(true),
                ..JobPatch::default()
            },
        )
        .await;
        return json!({ "applied": false, "error": "missing_proposed_metadata" });
    }
    apply_wrong_metadata(pool, job_id, track_id, &proposed, false).await
}

async fn apply_wrong_metadata(
    pool: &PgPool,
    job_id: i64,
    track_id: i64,
    proposed: &Value,
    auto: bool,
) -> Value {
    let t_row = match sqlx::query(
        r#"
        SELECT t.title, t.artists, t.album, t.year, t.isrc, t.genre, t.cover_url,
               t.track_number, t.disc_number, t.explicit, t.duration_sec, t.identity_hash,
               ts.file_path
        FROM tracks t
        LEFT JOIN LATERAL (
            SELECT file_path FROM track_sources
            WHERE track_id = t.id AND connector = 'local' AND available = TRUE
            ORDER BY updated_at DESC LIMIT 1
        ) ts ON TRUE
        WHERE t.id = $1
        "#,
    )
    .bind(track_id)
    .fetch_optional(pool)
    .await
    {
        Ok(Some(r)) => r,
        Ok(None) => return json!({ "applied": false, "error": "track_not_found" }),
        Err(e) => return json!({ "applied": false, "error": e.to_string() }),
    };

    let before_title: String = t_row.try_get("title").unwrap_or_default();
    let before_artists: Vec<String> = t_row.try_get("artists").unwrap_or_default();
    let before_album: Option<String> = t_row.try_get("album").ok().flatten();
    let before_year: Option<i32> = t_row.try_get("year").ok().flatten();
    let before_isrc: Option<String> = t_row.try_get("isrc").ok().flatten();
    let before_genre: Option<String> = t_row.try_get("genre").ok().flatten();
    let before_cover: Option<String> = t_row.try_get("cover_url").ok().flatten();
    let before_tr: Option<i32> = t_row.try_get("track_number").ok().flatten();
    let before_ds: Option<i32> = t_row.try_get("disc_number").ok().flatten();
    let before_exp: Option<bool> = t_row.try_get("explicit").ok().flatten();
    let local_fp: Option<String> = t_row.try_get("file_path").ok().flatten();

    let new_title = proposed
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&before_title)
        .to_owned();
    let new_artists: Vec<String> = proposed
        .get("artists")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .collect()
        })
        .filter(|v: &Vec<String>| !v.is_empty())
        .unwrap_or_else(|| before_artists.clone());
    let new_album = proposed
        .get("album")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| before_album.clone());
    let new_year = proposed
        .get("year")
        .and_then(Value::as_i64)
        .map(|y| y as i32)
        .or(before_year);
    let new_isrc = proposed
        .get("isrc")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_uppercase())
        .or_else(|| before_isrc.clone());
    let new_genre = proposed
        .get("genre")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| before_genre.clone());
    let new_cover = proposed
        .get("coverUrl")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| s.starts_with("http://") || s.starts_with("https://"))
        .map(ToOwned::to_owned)
        .or_else(|| before_cover.clone());
    let new_tr = proposed
        .get("trackNumber")
        .and_then(Value::as_i64)
        .map(|n| n as i32)
        .or(before_tr);
    let new_ds = proposed
        .get("discNumber")
        .and_then(Value::as_i64)
        .map(|n| n as i32)
        .or(before_ds);
    let new_exp = proposed
        .get("explicit")
        .and_then(Value::as_bool)
        .or(before_exp);
    let new_ih = identity_hash(Some(&new_title), &new_artists);

    // Re-check ISRC collision strictly inside transaction before mutating tracks.
    let mut tx = match pool.begin().await {
        Ok(tx) => tx,
        Err(e) => return json!({ "applied": false, "error": e.to_string() }),
    };
    let cur_state: Option<String> =
        sqlx::query_scalar("SELECT state FROM replacement_jobs WHERE id = $1 FOR UPDATE")
            .bind(job_id)
            .fetch_optional(&mut *tx)
            .await
            .ok()
            .flatten();
    if cur_state.as_deref() == Some("cancelled") {
        return json!({ "applied": false, "cancelled": true });
    }

    if let Some(ref isrc_val) = new_isrc {
        let clash: Option<i64> = sqlx::query_scalar(
            "SELECT id FROM tracks WHERE UPPER(isrc) = UPPER($1) AND id <> $2 LIMIT 1",
        )
        .bind(isrc_val)
        .bind(track_id)
        .fetch_optional(&mut *tx)
        .await
        .ok()
        .flatten();
        if let Some(cid) = clash {
            let _ = tx.rollback().await;
            let mut ev_patch = serde_json::Map::new();
            ev_patch.insert("reviewReason".to_owned(), json!("isrc_collision"));
            ev_patch.insert("conflictTrackId".to_owned(), json!(cid));
            let _ = write_job(
                pool,
                job_id,
                JobPatch {
                    state: Some("review".to_owned()),
                    report_patch: Some(Value::Object(ev_patch)),
                    finished: Some(true),
                    clear_error: true,
                    ..JobPatch::default()
                },
            )
            .await;
            return json!({ "applied": false, "review": true, "conflictTrackId": cid });
        }
    }

    let before_meta = json!({
        "title": before_title,
        "artists": before_artists,
        "album": before_album,
        "year": before_year,
        "isrc": before_isrc,
        "genre": before_genre,
        "coverUrl": before_cover,
        "trackNumber": before_tr,
        "discNumber": before_ds,
        "explicit": before_exp,
    });
    let version_id: Option<i64> = if let Some(ref fp) = local_fp {
        sqlx::query_scalar(
            r#"
            INSERT INTO track_versions (track_id, job_id, file_path, reason, created_at)
            VALUES ($1, $2, $3, 'wrong_metadata', NOW())
            RETURNING id
            "#,
        )
        .bind(track_id)
        .bind(job_id)
        .bind(fp)
        .fetch_optional(&mut *tx)
        .await
        .ok()
        .flatten()
    } else {
        None
    };

    if let Err(e) = sqlx::query(
        r#"
        UPDATE tracks
        SET title = $1, artists = $2, album = $3, year = $4, isrc = $5,
            genre = $6, cover_url = $7, track_number = $8, disc_number = $9,
            explicit = COALESCE($10, explicit), identity_hash = $11
        WHERE id = $12
        "#,
    )
    .bind(&new_title)
    .bind(&new_artists)
    .bind(&new_album)
    .bind(new_year)
    .bind(&new_isrc)
    .bind(&new_genre)
    .bind(&new_cover)
    .bind(new_tr)
    .bind(new_ds)
    .bind(new_exp)
    .bind(&new_ih)
    .bind(track_id)
    .execute(&mut *tx)
    .await
    {
        let _ = tx.rollback().await;
        return json!({ "applied": false, "error": e.to_string() });
    }

    let _ = sqlx::query(
        "UPDATE censorship_reports SET status = 'resolved', updated_at = NOW() WHERE track_id = $1 AND status = 'pending' AND reason IN ('wrong_metadata', 'bad_quality')",
    )
    .bind(track_id)
    .execute(&mut *tx)
    .await;

    for (kind, ver) in [("tags", "v2"), ("text", "giga_emb_v2")] {
        let _ = sqlx::query(
            r#"
            INSERT INTO index_jobs (track_id, kind, model_version, status, updated_at)
            VALUES ($1, $2, $3, 'pending', NOW())
            ON CONFLICT (track_id, kind, model_version) DO UPDATE
            SET status = 'pending', attempts = 0, last_error = NULL, updated_at = NOW()
            WHERE index_jobs.status <> 'running'
            "#,
        )
        .bind(track_id)
        .bind(kind)
        .bind(ver)
        .execute(&mut *tx)
        .await;
    }

    if let Err(e) = tx.commit().await {
        return json!({ "applied": false, "error": e.to_string() });
    }

    // Re-tag local audio file on disk (best-effort blocking task).
    if let Some(fp_str) = local_fp {
        let p = PathBuf::from(&fp_str);
        if p.is_file() {
            let canon = kwhale_media::tagging::Canonical {
                title: new_title.clone(),
                artists: new_artists.clone(),
                album: new_album.clone(),
                year: new_year,
                isrc: new_isrc.clone(),
                genre: new_genre.clone(),
                cover_url: new_cover.clone(),
                track_number: new_tr,
                disc_number: new_ds,
                explicit: new_exp,
                ..Default::default()
            };
            if let Ok(Err(e)) = tokio::task::spawn_blocking(move || {
                kwhale_media::tagging::write_tags(&p, &canon, None)
            })
            .await
            {
                tracing::warn!(job_id, track_id, error = %e, "wrong_metadata retag failed");
            }
        }
    }

    let mut extra = serde_json::Map::new();
    extra.insert("before_metadata".to_owned(), before_meta.clone());
    let _ = write_job(
        pool,
        job_id,
        JobPatch {
            state: Some("applied".to_owned()),
            applied_version_id: version_id,
            finished: Some(true),
            clear_error: true,
            extra_metrics: Some(extra),
            report_patch: Some(json!({
                "branch": "wrong_metadata",
                "applied": true,
                "auto": auto,
                "before_metadata": before_meta,
                "after_metadata": proposed,
            })),
            ..JobPatch::default()
        },
    )
    .await;
    json!({ "applied": true, "auto": auto, "versionId": version_id })
}

async fn process_wrong_metadata_job(
    pool: &PgPool,
    settings: &Settings,
    registry: Arc<ConnectorRegistry>,
    job: &ClaimedJob,
) {
    let trow = match sqlx::query(
        r#"
        SELECT t.title, t.artists, t.album, t.year, t.isrc, t.duration_sec,
               ts.file_path,
               (SELECT evidence->>'userHint' FROM replacement_jobs WHERE id = $2) AS user_hint
        FROM tracks t
        LEFT JOIN LATERAL (
            SELECT file_path FROM track_sources
            WHERE track_id = t.id AND connector = 'local' AND available = TRUE
            ORDER BY updated_at DESC LIMIT 1
        ) ts ON TRUE
        WHERE t.id = $1
        "#,
    )
    .bind(job.track_id)
    .bind(job.id)
    .fetch_optional(pool)
    .await
    {
        Ok(Some(r)) => r,
        _ => {
            let _ = write_job(
                pool,
                job.id,
                JobPatch {
                    state: Some("failed".to_owned()),
                    error: Some("track_not_found".to_owned()),
                    finished: Some(true),
                    ..JobPatch::default()
                },
            )
            .await;
            return;
        }
    };

    let cur_title: String = trow.try_get("title").unwrap_or_default();
    let cur_artists: Vec<String> = trow.try_get("artists").unwrap_or_default();
    let cur_dur: Option<i32> = trow.try_get("duration_sec").ok().flatten();
    let local_fp: Option<String> = trow.try_get("file_path").ok().flatten();
    let user_hint: Option<String> = trow
        .try_get::<Option<String>, _>("user_hint")
        .ok()
        .flatten()
        .filter(|s| !s.trim().is_empty());

    // 1. Run stabilized Shazam + AcoustID audio identification even when existing tags exist.
    let httpcore = kwhale_connectors::httpcore::HttpCore::new(settings);
    let http = httpcore.client("providers").await;
    let acoustid_key =
        (!settings.acoustid_client.trim().is_empty()).then_some(settings.acoustid_client.as_str());
    let audio_id = if let Some(ref fp) = local_fp
        && Path::new(fp).is_file()
    {
        kwhale_media::fingerprint::identify_audio(Path::new(fp), cur_dur, acoustid_key, &http).await
    } else {
        kwhale_media::fingerprint::AudioIdResult::default()
    };

    // 2. Cross-catalog consensus using audio-ID title/artist, falling back to userHint or current tags.
    let search_title = audio_id
        .meta
        .title
        .clone()
        .or_else(|| user_hint.clone())
        .unwrap_or_else(|| cur_title.clone());
    let search_artists = if !audio_id.meta.artists.is_empty() {
        audio_id.meta.artists.clone()
    } else if audio_id.meta.title.is_some() {
        Vec::new()
    } else {
        cur_artists.clone()
    };

    let searcher = RegistryCatalogSearcher(registry);
    let track_input = TrackInput {
        title: search_title,
        artists: search_artists,
        duration_sec: cur_dur.map(|d| d as f64),
        isrc: audio_id.meta.isrc.clone(),
        file_path: local_fp.clone(),
    };
    let probe_info = ProbeInfo {
        duration_sec: cur_dur.map(|d| d as f64),
        ..ProbeInfo::default()
    };
    let ref_info = resolve_reference(
        &searcher,
        &track_input,
        "wrong_version",
        &probe_info,
        None,
        &[],
    )
    .await;

    let canon = ref_info
        .get("canonical")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let prop_title = canon
        .get("title")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| audio_id.meta.title.clone());
    let prop_artists: Vec<String> = canon
        .get("artists")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .filter(|v: &Vec<String>| !v.is_empty())
        .or_else(|| (!audio_id.meta.artists.is_empty()).then(|| audio_id.meta.artists.clone()))
        .unwrap_or_default();
    let prop_isrc = ref_info
        .get("isrc")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| audio_id.meta.isrc.clone());
    let prop_album = canon
        .get("album")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| audio_id.meta.album.clone());
    let prop_year = canon
        .get("year")
        .and_then(Value::as_i64)
        .map(|y| y as i32)
        .or(audio_id.meta.year);

    if prop_title.is_none() || prop_artists.is_empty() {
        let _ = write_job(
            pool,
            job.id,
            JobPatch {
                state: Some("not_found".to_owned()),
                error: Some("no_confident_metadata_match".to_owned()),
                finished: Some(true),
                report: Some(json!({
                    "branch": "wrong_metadata",
                    "audio_id_source": audio_id.source,
                    "audio_id_confidence": audio_id.confidence,
                    "reference": ref_info,
                })),
                ..JobPatch::default()
            },
        )
        .await;
        return;
    }

    let proposed = json!({
        "title": prop_title,
        "artists": prop_artists,
        "album": prop_album,
        "year": prop_year,
        "isrc": prop_isrc,
        "genre": audio_id.meta.genre,
        "coverUrl": audio_id.meta.cover_url,
    });

    // Check ISRC collision & confidence gate.
    let isrc_support_count = ref_info
        .pointer("/isrc_vote/support_sources")
        .and_then(Value::as_object)
        .and_then(|m| prop_isrc.as_deref().and_then(|k| m.get(k)))
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let collision_id: Option<i64> = if let Some(ref isrc_val) = prop_isrc {
        sqlx::query_scalar(
            "SELECT id FROM tracks WHERE UPPER(isrc) = UPPER($1) AND id <> $2 LIMIT 1",
        )
        .bind(isrc_val)
        .bind(job.track_id)
        .fetch_optional(pool)
        .await
        .ok()
        .flatten()
    } else {
        None
    };

    let high_confidence = audio_id.confidence == "high" || isrc_support_count >= 2;
    let review_reason = if collision_id.is_some() {
        Some("isrc_collision")
    } else if job.shadow {
        Some("shadow_mode")
    } else if !high_confidence {
        Some("low_confidence")
    } else {
        None
    };

    // Persist evidence.proposedMetadata for admin diff UI & approve endpoint.
    let _ = sqlx::query(
        r#"
        UPDATE replacement_jobs
        SET evidence = COALESCE(evidence, '{}'::jsonb) || $2::jsonb,
            updated_at = NOW()
        WHERE id = $1
        "#,
    )
    .bind(job.id)
    .bind(json!({
        "proposedMetadata": proposed,
        "audioIdSource": audio_id.source,
        "confidence": audio_id.confidence,
        "isrcSupportCount": isrc_support_count,
        "reviewReason": review_reason,
        "conflictTrackId": collision_id,
    }))
    .execute(pool)
    .await;

    if review_reason.is_none() {
        let _ = apply_wrong_metadata(pool, job.id, job.track_id, &proposed, true).await;
    } else {
        let _ = sqlx::query(
            r#"
            INSERT INTO replacement_candidates
                (job_id, batch_no, source, external_ref, title, artists, duration_sec, download_status)
            VALUES ($1, 1, $2, $3, $4, $5, $6, 'ok')
            "#,
        )
        .bind(job.id)
        .bind(audio_id.source)
        .bind(prop_isrc.as_deref().unwrap_or("catalog"))
        .bind(prop_title.as_deref())
        .bind(&prop_artists)
        .bind(cur_dur.map(|d| d as f64))
        .execute(pool)
        .await;
        let _ = write_job(
            pool,
            job.id,
            JobPatch {
                state: Some("review".to_owned()),
                report: Some(json!({
                    "branch": "wrong_metadata_review",
                    "audio_id_source": audio_id.source,
                    "audio_id_confidence": audio_id.confidence,
                    "review_reason": review_reason,
                    "conflict_track_id": collision_id,
                    "proposed_metadata": proposed,
                    "reference": ref_info,
                })),
                finished: Some(true),
                clear_error: true,
                ..JobPatch::default()
            },
        )
        .await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slsk_item(
        username: &str,
        filename: &str,
        size: u64,
        dur: f64,
        free: bool,
        qlen: i64,
    ) -> Value {
        let ext = filename.rsplit('.').next().unwrap_or("mp3").to_lowercase();
        json!({
            "source": "soulseek",
            "username": username,
            "filename": filename,
            "size": size,
            "length_sec": dur,
            "bitrate_kbps": 162,
            "ext": ext,
            "has_free_upload_slot": free,
            "queue_length": qlen,
            "upload_speed": 100.0,
            "query": "q",
        })
    }

    #[test]
    fn soulseek_peer_grouping_and_free_slot_order() {
        let raw = vec![
            slsk_item(
                "busy",
                "Folder\\Artist - Song.mp3",
                10_000_000,
                180.0,
                false,
                1,
            ),
            slsk_item(
                "free",
                "Folder\\Artist - Song.mp3",
                10_000_000,
                180.0,
                true,
                9,
            ),
            slsk_item("other_size", "Other Song.flac", 30_000_000, 180.0, false, 5),
        ];
        let groups = group_soulseek_candidates(&raw);
        assert_eq!(groups.len(), 2);
        let g0 = groups
            .iter()
            .find(|g| {
                g.get("bitrate_kbps").and_then(Value::as_i64) == Some(162)
                    && g.get("ext").and_then(Value::as_str) == Some("mp3")
            })
            .unwrap();
        assert_eq!(
            g0.pointer("/origin/username").and_then(Value::as_str),
            Some("free")
        );
        let fbs = g0.get("fallback_peers").and_then(Value::as_array).unwrap();
        assert_eq!(fbs.len(), 1);
        assert_eq!(fbs[0].get("username").and_then(Value::as_str), Some("busy"));
    }

    #[test]
    fn prefilter_never_blocks_low_bitrate_or_remix_words_but_blocks_previews() {
        let mp3_162 = json!({
            "source": "soulseek",
            "ext": "mp3",
            "duration_sec": 172.0,
            "bitrate_kbps": 162,
            "origin": { "size": 3_500_000 },
        });
        assert!(prefilter_reason(&mp3_162, Some(170.0), "uncensored", None, None).is_none());

        let preview = json!({
            "source": "soulseek",
            "ext": "mp3",
            "duration_sec": 4.0,
            "bitrate_kbps": 162,
            "origin": { "size": 100_000 },
        });
        assert!(prefilter_reason(&preview, Some(170.0), "uncensored", None, None).is_some());

        let cens_cut = json!({
            "source": "soulseek",
            "ext": "mp3",
            "duration_sec": 145.0,
            "bitrate_kbps": 162,
            "origin": { "size": 3_500_000 },
        });
        assert!(prefilter_reason(&cens_cut, Some(180.0), "uncensored", None, None).is_none());

        let too_long = json!({
            "source": "soulseek",
            "ext": "mp3",
            "duration_sec": 240.0,
            "bitrate_kbps": 162,
            "origin": { "size": 3_500_000 },
        });
        assert!(prefilter_reason(&too_long, Some(180.0), "wrong_version", None, None).is_some());

        let remix_c = json!({
            "source": "vk",
            "title": "Artist - Song (Remix)",
            "artists": ["Artist"],
            "duration_sec": 180.0,
            "ext": "mp3",
        });
        assert!(prefilter_reason(&remix_c, Some(180.0), "uncensored", None, None).is_none());
    }

    #[test]
    fn priority_score_uses_basename_not_directory_path_and_penalizes_clean_remix() {
        let artists = vec!["Maneskin".to_owned()];
        let in_wrong = json!({
            "source": "soulseek",
            "title": "some track",
            "ext": "mp3",
            "duration_sec": 180.0,
            "origin": { "filename": "Beggin Artist - Beggin\\01 - Unrelated.mp3" },
        });
        let in_good = json!({
            "source": "soulseek",
            "title": "x",
            "ext": "mp3",
            "duration_sec": 180.0,
            "origin": { "filename": "RandomFolder\\Maneskin Beggin.mp3" },
        });
        assert!(
            priority_score(
                &in_good,
                "Beggin'",
                &artists,
                Some(180.0),
                "uncensored",
                None
            ) > priority_score(
                &in_wrong,
                "Beggin'",
                &artists,
                Some(180.0),
                "uncensored",
                None
            )
        );

        let clean_tag = json!({
            "source": "vk",
            "title": "Song (Clean / Radio Edit)",
            "artists": ["A"],
            "duration_sec": 180,
            "ext": "mp3",
        });
        let explicit_tag = json!({
            "source": "vk",
            "title": "Song (Explicit)",
            "artists": ["A"],
            "duration_sec": 180,
            "ext": "mp3",
        });
        assert!(
            priority_score(
                &explicit_tag,
                "Song",
                &["A".to_owned()],
                Some(180.0),
                "uncensored",
                None
            ) > priority_score(
                &clean_tag,
                "Song",
                &["A".to_owned()],
                Some(180.0),
                "uncensored",
                None
            )
        );
    }

    #[test]
    fn real_quality_rank_prefers_clean_lossless_over_162k_and_162k_over_fake_flac() {
        let la_flac = json!({
            "verdict": "verified_clean",
            "codec": "flac",
            "bitrate_kbps": 950,
            "bit_depth": 16,
            "sample_rate": 44100,
        });
        let la_162 = json!({
            "verdict": "not_lossless",
            "codec": "mp3",
            "bitrate_kbps": 162,
        });
        let la_fake = json!({
            "verdict": "suspect_lossy_source",
            "codec": "flac",
            "bitrate_kbps": 900,
        });
        assert!(
            real_quality_rank(&la_flac, Some(180.0), Some(180.0))
                > real_quality_rank(&la_162, Some(180.0), Some(180.0))
        );
        assert!(
            real_quality_rank(&la_162, Some(180.0), Some(180.0))
                > real_quality_rank(&la_fake, Some(180.0), Some(180.0))
        );
    }

    #[test]
    fn round_robin_interleaves_sources() {
        let pool = vec![
            json!({ "source": "soulseek", "external_ref": "s1" }),
            json!({ "source": "soulseek", "external_ref": "s2" }),
            json!({ "source": "vk", "external_ref": "v1" }),
            json!({ "source": "soundcloud", "external_ref": "c1" }),
        ];
        let out = round_robin_sources(&pool);
        let refs: Vec<&str> = out
            .iter()
            .take(3)
            .filter_map(|x| x.get("external_ref").and_then(Value::as_str))
            .collect();
        assert_eq!(refs, vec!["s1", "v1", "c1"]);
        assert_eq!(
            out[3].get("external_ref").and_then(Value::as_str),
            Some("s2")
        );
    }

    #[test]
    fn ram_guard_blocks_low_host_or_cgroup() {
        let tmp = std::env::temp_dir().join(format!(
            "kwhale_ram_guard_{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let mem = tmp.join("meminfo");
        let cg = tmp.join("memory.max");
        std::fs::write(&mem, "MemAvailable:   1000000 kB\n").unwrap();
        std::fs::write(&cg, "2147483648\n").unwrap();
        let blk = ram_guard_blocker(
            3200.0,
            3500.0,
            mem.to_str().unwrap(),
            cg.to_str().unwrap(),
            "/nonexistent",
        )
        .expect("should block");
        assert_eq!(
            blk.get("reasons").and_then(Value::as_array).unwrap().len(),
            2
        );

        std::fs::write(&cg, "6442450944\n").unwrap();
        std::fs::write(&mem, "MemAvailable:   8388608 kB\n").unwrap();
        assert!(
            ram_guard_blocker(
                3200.0,
                3500.0,
                mem.to_str().unwrap(),
                cg.to_str().unwrap(),
                "/nonexistent"
            )
            .is_none()
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
