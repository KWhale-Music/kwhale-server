//! TinyASR word-to-lyrics monotonic DP alignment and LRC generator.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, LazyLock};

use kwhale_core::config::Settings;
use regex::Regex;

const SAMPLE_RATE: usize = 16_000;
const CHUNK_SAMPLES: usize = SAMPLE_RATE * 30;
const MAX_DP_CELLS: usize = 2_500_000;
const MAX_DP_DIM: usize = 1_200;
const MIN_WORD_SIM: f32 = 0.58;
const MIN_ANCHORED_RATIO: f32 = 0.35;
const MIN_WORD_RECALL: f32 = 0.18;

static SECTION_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\[[^\]]+\]$").expect("valid section header regex"));
static PAREN_ONLY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\([^\)]*\)$").expect("valid paren-only regex"));

#[derive(Debug, Clone)]
pub struct AsrWord {
    pub text: String,
    pub start_s: f64,
    pub end_s: f64,
}

#[derive(Debug, Clone)]
pub struct SyncOutcome {
    pub lrc: String,
    pub anchored_lines: usize,
    pub total_lines: usize,
    pub word_recall: f32,
    pub langs: Vec<&'static str>,
}

#[derive(Debug, Clone, Copy)]
struct LineAnchor {
    start_s: f64,
    end_s: f64,
    hits: usize,
}

struct PassAlignment {
    anchors: Vec<Option<LineAnchor>>,
    matched_words: usize,
    ref_words_used: usize,
}

/// Normalize a single token for fuzzy word matching (Unicode lowercase, `ё -> е`, alphanumeric).
pub fn norm_word(w: &str) -> String {
    let mut out = String::with_capacity(w.len());
    for c in w.chars() {
        for lc in c.to_lowercase() {
            let mapped = if lc == 'ё' { 'е' } else { lc };
            if mapped.is_alphanumeric() {
                out.push(mapped);
            }
        }
    }
    out
}

/// Split a lyric line into normalized word tokens.
pub fn tokenize_line(line: &str) -> Vec<String> {
    line.split(|c: char| c.is_whitespace() || matches!(c, '-' | '—' | '–' | '/'))
        .map(norm_word)
        .filter(|s| !s.is_empty())
        .collect()
}

/// Remove empty lines, section headers (`[Chorus]`), pure parenthetical notes, and symbol-only lines.
pub fn clean_lyrics_lines(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.lines() {
        let s = raw.trim();
        if s.is_empty() {
            continue;
        }
        if SECTION_HEADER_RE.is_match(s) || PAREN_ONLY_RE.is_match(s) {
            continue;
        }
        if tokenize_line(s).is_empty() {
            continue;
        }
        out.push(s.to_owned());
    }
    out
}

fn count_scripts(text: &str) -> (usize, usize) {
    let mut cyr = 0usize;
    let mut lat = 0usize;
    for c in text.chars() {
        if ('\u{0400}'..='\u{04FF}').contains(&c) {
            cyr += 1;
        } else if c.is_ascii_alphabetic() {
            lat += 1;
        }
    }
    (cyr, lat)
}

/// Pick one TinyASR language pass (or dual `ru`+`en` for bilingual lyrics).
pub fn detect_asr_langs(lines: &[String]) -> Vec<&'static str> {
    let mut cyr = 0usize;
    let mut lat = 0usize;
    for line in lines {
        let (c, l) = count_scripts(line);
        cyr += c;
        lat += l;
    }
    let total = cyr + lat;
    if total > 0
        && cyr >= 10
        && lat >= 10
        && (cyr as f64 / total as f64) >= 0.15
        && (lat as f64 / total as f64) >= 0.15
    {
        vec!["ru", "en"]
    } else if cyr >= lat {
        vec!["ru"]
    } else {
        vec!["en"]
    }
}

fn line_dominant_lang(line: &str) -> &'static str {
    let (cyr, lat) = count_scripts(line);
    if cyr >= lat { "ru" } else { "en" }
}

/// Character-bigram Dice similarity over Unicode scalar values (safe for Cyrillic).
pub fn char_bigram_sim(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let ca: Vec<char> = a.chars().collect();
    let cb: Vec<char> = b.chars().collect();
    if ca.len() <= 1 || cb.len() <= 1 {
        return if ca == cb { 1.0 } else { 0.0 };
    }
    let mut ga: HashMap<(char, char), usize> = HashMap::with_capacity(ca.len());
    for pair in ca.windows(2) {
        *ga.entry((pair[0], pair[1])).or_insert(0) += 1;
    }
    let mut gb: HashMap<(char, char), usize> = HashMap::with_capacity(cb.len());
    for pair in cb.windows(2) {
        *gb.entry((pair[0], pair[1])).or_insert(0) += 1;
    }
    let mut inter = 0usize;
    for (bg, count_a) in &ga {
        if let Some(count_b) = gb.get(bg) {
            inter += (*count_a).min(*count_b);
        }
    }
    let total = (ca.len() - 1) + (cb.len() - 1);
    (2.0 * inter as f32) / total as f32
}

/// Normalized word similarity with a fast length-difference guard.
pub fn word_sim(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    let la = a.chars().count();
    let lb = b.chars().count();
    if la.abs_diff(lb) as f32 > la.max(lb) as f32 * 0.6 + 1.0 {
        return 0.0;
    }
    char_bigram_sim(a, b)
}

fn align_pass(asr_words: &[AsrWord], ref_lines: &[String]) -> PassAlignment {
    let mut ref_flat: Vec<(usize, usize, String)> = Vec::new();
    let mut line_word_counts = Vec::with_capacity(ref_lines.len());
    for (li, line) in ref_lines.iter().enumerate() {
        let toks = tokenize_line(line);
        line_word_counts.push(toks.len());
        for (wi, tok) in toks.into_iter().enumerate() {
            ref_flat.push((li, wi, tok));
        }
    }

    let mut asr_flat: Vec<(f64, f64, String)> = Vec::new();
    for w in asr_words {
        let tok = norm_word(&w.text);
        if !tok.is_empty() {
            asr_flat.push((w.start_s, w.end_s, tok));
        }
    }

    let n_ref = ref_flat.len();
    let n_asr = asr_flat.len();
    if n_ref == 0 || n_asr == 0 {
        return PassAlignment {
            anchors: vec![None; ref_lines.len()],
            matched_words: 0,
            ref_words_used: n_ref,
        };
    }

    let (n_ref_dp, n_asr_dp) = if n_ref.saturating_mul(n_asr) > MAX_DP_CELLS {
        (n_ref.min(MAX_DP_DIM), n_asr.min(MAX_DP_DIM))
    } else {
        (n_ref, n_asr)
    };

    let stride = n_asr_dp + 1;
    let mut prev: Vec<f32> = (0..stride).map(|j| j as f32 * -0.05).collect();
    let mut cur: Vec<f32> = vec![0.0; stride];
    // Compact traceback codes: 0 = diag (match/sub), 1 = up (skip ref), 2 = left (skip asr).
    let mut tb: Vec<u8> = vec![0; (n_ref_dp + 1) * stride];
    for cell in &mut tb[1..stride] {
        *cell = 2;
    }

    for i in 1..=n_ref_dp {
        let rt = &ref_flat[i - 1].2;
        let row_off = i * stride;
        cur[0] = i as f32 * -0.25;
        tb[row_off] = 1;
        for j in 1..=n_asr_dp {
            let at = &asr_flat[j - 1].2;
            let sim = word_sim(rt, at);
            let match_sc = if sim >= MIN_WORD_SIM {
                2.0 * sim
            } else {
                -0.65
            };
            let diag = prev[j - 1] + match_sc;
            let up = prev[j] - 0.25;
            let left = cur[j - 1] - 0.05;
            if diag >= up && diag >= left {
                cur[j] = diag;
                tb[row_off + j] = 0;
            } else if up >= left {
                cur[j] = up;
                tb[row_off + j] = 1;
            } else {
                cur[j] = left;
                tb[row_off + j] = 2;
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    // Traceback matched words grouped by line index.
    let mut line_hits: Vec<Vec<(usize, f64, f64, f32)>> = vec![Vec::new(); ref_lines.len()];
    let mut matched_words = 0usize;
    let mut i = n_ref_dp;
    let mut j = n_asr_dp;
    while i > 0 || j > 0 {
        let code = tb[i * stride + j];
        if code == 0 && i > 0 && j > 0 {
            let (li, wi, ref rt) = ref_flat[i - 1];
            let (s_t, e_t, ref at) = asr_flat[j - 1];
            let sim = word_sim(rt, at);
            if sim >= MIN_WORD_SIM {
                line_hits[li].push((wi, s_t, e_t, sim));
                matched_words += 1;
            }
            i -= 1;
            j -= 1;
        } else if code == 1 && i > 0 {
            i -= 1;
        } else {
            j = j.saturating_sub(1);
        }
    }

    let mut anchors = Vec::with_capacity(ref_lines.len());
    let mut prev_start = 0.0_f64;
    for (li, &wc) in line_word_counts.iter().enumerate() {
        let hits = &mut line_hits[li];
        if hits.is_empty() {
            anchors.push(None);
            continue;
        }
        hits.sort_by_key(|h| h.0);
        let min_needed = if wc <= 3 { 1 } else { 2 };
        let accepted = hits.len() >= min_needed || (hits.len() == 1 && hits[0].3 >= 0.85);
        if !accepted {
            anchors.push(None);
            continue;
        }
        let first = hits[0];
        let last = hits[hits.len() - 1];
        let word_dur = if hits.len() >= 2 && last.0 > first.0 {
            let span = (last.2 - first.1).max(0.0);
            (span / (last.0 - first.0 + 1) as f64).clamp(0.18, 0.45)
        } else {
            0.28
        };
        let raw_start = (first.1 - first.0 as f64 * word_dur).max(0.0);
        let start_s = raw_start.max(prev_start);
        let tail_words = wc.saturating_sub(last.0 + 1);
        let end_s = (last.2 + tail_words as f64 * word_dur).max(start_s);
        prev_start = start_s;
        anchors.push(Some(LineAnchor {
            start_s,
            end_s,
            hits: hits.len(),
        }));
    }

    PassAlignment {
        anchors,
        matched_words,
        ref_words_used: n_ref_dp,
    }
}

fn format_lrc_timestamp(sec: f64) -> String {
    let total_cs = (sec.max(0.0) * 100.0).round() as u64;
    let mins = total_cs / 6000;
    let secs = (total_cs % 6000) / 100;
    let cs = total_cs % 100;
    format!("[{mins:02}:{secs:02}.{cs:02}]")
}

fn interpolate_line_times(
    anchors: &[Option<LineAnchor>],
    line_word_counts: &[usize],
    audio_duration_s: Option<f64>,
) -> Vec<f64> {
    let n = anchors.len();
    let mut times = vec![0.0_f64; n];
    let anchored_indices: Vec<usize> = anchors
        .iter()
        .enumerate()
        .filter_map(|(i, a)| a.map(|_| i))
        .collect();
    if anchored_indices.is_empty() {
        return times;
    }

    for &idx in &anchored_indices {
        if let Some(a) = anchors[idx] {
            times[idx] = a.start_s;
        }
    }

    // Leading unanchored lines placed backward from the first anchor.
    let first_idx = anchored_indices[0];
    if first_idx > 0 {
        let first_start = times[first_idx];
        let step = (first_start / (first_idx + 1) as f64).clamp(0.25, 1.5);
        for (i, t) in times.iter_mut().enumerate().take(first_idx) {
            *t = (first_start - (first_idx - i) as f64 * step).max(0.0);
        }
    }

    // Interior gaps distributed proportionally to line word counts.
    for pair in anchored_indices.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if b <= a + 1 {
            continue;
        }
        let anchor_a = anchors[a].expect("indexed anchor exists");
        let t_b = times[b];
        let t_a = if anchor_a.end_s < t_b {
            anchor_a.end_s.max(anchor_a.start_s)
        } else {
            anchor_a.start_s
        };
        let span = (t_b - t_a).max(0.0);
        let include_head = (t_a - anchor_a.start_s).abs() < f64::EPSILON;
        let head_w = if include_head {
            line_word_counts[a].max(1) as f64
        } else {
            0.0
        };
        let gap_w: f64 = line_word_counts[a + 1..b]
            .iter()
            .map(|&w| w.max(1) as f64)
            .sum();
        let total_w = (head_w + gap_w).max(1.0);
        let mut cum = head_w;
        for i in a + 1..b {
            times[i] = t_a + span * (cum / total_w);
            cum += line_word_counts[i].max(1) as f64;
        }
    }

    // Trailing unanchored lines placed forward from the last anchor.
    let last_idx = *anchored_indices.last().expect("non-empty anchored_indices");
    if last_idx + 1 < n {
        let last_anchor = anchors[last_idx].expect("indexed anchor exists");
        let mut cursor = last_anchor.end_s.max(last_anchor.start_s + 0.5);
        let max_ts = audio_duration_s.filter(|&d| d > 1.0).map(|d| d - 0.5);
        for i in last_idx + 1..n {
            times[i] = match max_ts {
                Some(cap) => cursor.min(cap),
                None => cursor,
            };
            let wc = line_word_counts[i];
            cursor += (wc as f64 * 0.35).clamp(0.6, 3.0);
        }
    }

    // Guarantee strictly non-decreasing timestamps across the whole track.
    for i in 1..n {
        if times[i] < times[i - 1] {
            times[i] = times[i - 1] + 0.05;
        }
    }
    times
}

/// Align pre-recognized ASR word lists (1 monolingual or 2 bilingual passes) into LRC output.
pub fn sync_from_passes(
    ref_lines: &[String],
    passes: &[(&'static str, &[AsrWord])],
    audio_duration_s: Option<f64>,
) -> Option<SyncOutcome> {
    if ref_lines.len() < 3 || passes.is_empty() || passes.iter().all(|(_, w)| w.is_empty()) {
        return None;
    }

    let line_word_counts: Vec<usize> = ref_lines.iter().map(|l| tokenize_line(l).len()).collect();
    let aligned_passes: Vec<(&'static str, PassAlignment)> = passes
        .iter()
        .map(|&(lang, words)| (lang, align_pass(words, ref_lines)))
        .collect();

    let total_ref_words = aligned_passes
        .iter()
        .map(|(_, p)| p.ref_words_used)
        .max()
        .unwrap_or(0)
        .max(1);
    let best_pass_matched = aligned_passes
        .iter()
        .map(|(_, p)| p.matched_words)
        .max()
        .unwrap_or(0);

    let (anchors, merged_matched_words) = if aligned_passes.len() == 1 {
        let p = &aligned_passes[0].1;
        (p.anchors.clone(), p.matched_words)
    } else {
        let mut merged: Vec<Option<LineAnchor>> = Vec::with_capacity(ref_lines.len());
        let mut is_fallback: Vec<bool> = Vec::with_capacity(ref_lines.len());

        for (li, line) in ref_lines.iter().enumerate() {
            let preferred_lang = line_dominant_lang(line);
            let primary_idx = aligned_passes
                .iter()
                .position(|(lang, _)| *lang == preferred_lang)
                .unwrap_or(0);
            let secondary_idx = aligned_passes
                .iter()
                .position(|(lang, _)| *lang != preferred_lang)
                .unwrap_or(primary_idx);

            let primary_anchor = aligned_passes[primary_idx].1.anchors[li];
            let secondary_anchor = aligned_passes[secondary_idx].1.anchors[li];
            if primary_anchor.is_some() {
                merged.push(primary_anchor);
                is_fallback.push(false);
            } else if secondary_anchor.is_some() {
                merged.push(secondary_anchor);
                is_fallback.push(true);
            } else {
                merged.push(None);
                is_fallback.push(false);
            }
        }

        // Enforce monotonicity across merged anchors, preferring primary-language anchors.
        let mut prev_start: Option<f64> = None;
        let mut prev_idx: Option<usize> = None;
        for li in 0..merged.len() {
            let Some(anchor) = merged[li] else {
                continue;
            };
            if let (Some(ps), Some(pi)) = (prev_start, prev_idx)
                && anchor.start_s < ps
            {
                if is_fallback[li] {
                    merged[li] = None;
                    continue;
                } else if is_fallback[pi] {
                    merged[pi] = None;
                } else {
                    // Both primary anchors should already be monotonic; clamp defensively.
                    let clamped_start = ps;
                    merged[li] = Some(LineAnchor {
                        start_s: clamped_start,
                        end_s: anchor.end_s.max(clamped_start),
                        hits: anchor.hits,
                    });
                    prev_start = Some(clamped_start);
                    prev_idx = Some(li);
                    continue;
                }
            }
            prev_start = Some(anchor.start_s);
            prev_idx = Some(li);
        }

        // Recompute chosen match count after any dropped fallback anchors (bounded by best pass).
        let chosen_matched: usize = merged.iter().filter_map(|a| a.map(|x| x.hits)).sum();
        (merged, chosen_matched.max(best_pass_matched))
    };

    let anchored_lines = anchors.iter().filter(|a| a.is_some()).count();
    let anchored_ratio = anchored_lines as f32 / ref_lines.len() as f32;
    let word_recall = (merged_matched_words as f32 / total_ref_words as f32).min(1.0);
    if anchored_ratio < MIN_ANCHORED_RATIO || word_recall < MIN_WORD_RECALL {
        return None;
    }

    let times = interpolate_line_times(&anchors, &line_word_counts, audio_duration_s);
    let mut lrc_lines = Vec::with_capacity(ref_lines.len());
    for (line, &ts) in ref_lines.iter().zip(times.iter()) {
        lrc_lines.push(format!("{}{}", format_lrc_timestamp(ts), line));
    }

    Some(SyncOutcome {
        lrc: lrc_lines.join("\n"),
        anchored_lines,
        total_lines: ref_lines.len(),
        word_recall,
        langs: passes.iter().map(|(l, _)| *l).collect(),
    })
}

/// Load TinyASR models when `LYRICS_SYNC_ENABLED=true` and model files are present.
pub fn load_models(settings: &Settings) -> Result<Option<Arc<tinyasr::Models>>, String> {
    if !settings.lyrics_sync_enabled {
        return Ok(None);
    }
    if !settings.tinyasr_model_path.exists() || !settings.tinyasr_vad_path.exists() {
        tracing::warn!(
            model = %settings.tinyasr_model_path.display(),
            vad = %settings.tinyasr_vad_path.display(),
            "TinyASR model or VAD file not found; lyrics_sync disabled"
        );
        return Ok(None);
    }
    let mut models =
        tinyasr::Models::load_file(&settings.tinyasr_model_path, &settings.tinyasr_vad_path)
            .map_err(|e| format!("tinyasr load_file: {e}"))?;
    models.set_bypass_vad(true);
    models.set_threads(settings.lyrics_sync_threads);
    Ok(Some(Arc::new(models)))
}

/// Decode an audio file to 16 kHz mono `f32` PCM via `ffmpeg`.
pub fn decode_to_f32_pcm(path: &Path) -> Result<Vec<f32>, String> {
    let mut child = Command::new("ffmpeg")
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-vn", "-sn", "-dn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn ffmpeg: {e}"))?;

    let mut raw = Vec::with_capacity(SAMPLE_RATE * 4 * 180);
    if let Some(mut stdout) = child.stdout.take() {
        stdout
            .read_to_end(&mut raw)
            .map_err(|e| format!("read ffmpeg stdout: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait ffmpeg: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let mut samples = Vec::with_capacity(raw.len() / 4);
    for &chunk in raw.as_chunks::<4>().0 {
        samples.push(f32::from_le_bytes(chunk));
    }
    Ok(samples)
}

/// Run TinyASR on 16 kHz mono PCM samples for a single language code.
pub fn transcribe_samples(
    models: &tinyasr::Models,
    samples: &[f32],
    lang: &str,
    beam: usize,
) -> Result<Vec<AsrWord>, String> {
    let mut tr = tinyasr::Transcription::new(models, lang, beam)?;
    let mut words = Vec::new();
    for chunk in samples.chunks(CHUNK_SAMPLES) {
        tr.push(chunk);
        for piece in tr.by_ref() {
            for w in piece {
                words.push(AsrWord {
                    text: w.text,
                    start_s: w.start as f64,
                    end_s: w.end as f64,
                });
            }
        }
    }
    tr.finish();
    for piece in tr {
        for w in piece {
            words.push(AsrWord {
                text: w.text,
                start_s: w.start as f64,
                end_s: w.end as f64,
            });
        }
    }
    Ok(words)
}

/// Decode `audio_path` once, run 1 or 2 TinyASR passes, and align against `plain_lyrics`.
pub fn sync_audio_file(
    models: &tinyasr::Models,
    audio_path: &Path,
    plain_lyrics: &str,
    beam: usize,
) -> Result<Option<SyncOutcome>, String> {
    let lines = clean_lyrics_lines(plain_lyrics);
    if lines.len() < 3 {
        return Ok(None);
    }
    let samples = decode_to_f32_pcm(audio_path)?;
    let audio_s = samples.len() as f64 / SAMPLE_RATE as f64;
    let langs = detect_asr_langs(&lines);
    let mut pass_outputs: Vec<(&'static str, Vec<AsrWord>)> = Vec::with_capacity(langs.len());
    for lang in langs {
        let words = transcribe_samples(models, &samples, lang, beam)?;
        pass_outputs.push((lang, words));
    }
    let pass_refs: Vec<(&'static str, &[AsrWord])> = pass_outputs
        .iter()
        .map(|(lang, words)| (*lang, words.as_slice()))
        .collect();
    Ok(sync_from_passes(&lines, &pass_refs, Some(audio_s)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, start_s: f64, end_s: f64) -> AsrWord {
        AsrWord {
            text: text.to_owned(),
            start_s,
            end_s,
        }
    }

    fn parse_lrc_timestamps(lrc: &str) -> Vec<(f64, String)> {
        lrc.lines()
            .map(|line| {
                let (ts, text) = line.split_once(']').expect("lrc bracket");
                let ts = ts.trim_start_matches('[');
                let (m, s) = ts.split_once(':').expect("lrc colon");
                let secs = m.parse::<f64>().unwrap() * 60.0 + s.parse::<f64>().unwrap();
                (secs, text.to_owned())
            })
            .collect()
    }

    #[test]
    fn clean_lyrics_lines_strips_headers_and_stage_notes() {
        let raw = "\n[Verse 1]\n(Instrumental)\n...\nПривет, мир!\n[Припев]\nСнова ночь — снова свет\n(ooh yeah)\n";
        assert_eq!(
            clean_lyrics_lines(raw),
            vec![
                "Привет, мир!".to_owned(),
                "Снова ночь — снова свет".to_owned()
            ]
        );
    }

    #[test]
    fn detect_asr_langs_ru_en_and_bilingual() {
        let ru = vec![
            "Привет мой дорогой друг".to_owned(),
            "Ночь уходит тихо".to_owned(),
        ];
        assert_eq!(detect_asr_langs(&ru), vec!["ru"]);

        let en = vec![
            "Hello my dear friend".to_owned(),
            "Night fades softly".to_owned(),
        ];
        assert_eq!(detect_asr_langs(&en), vec!["en"]);

        let bi = vec![
            "Привет мой дорогой друг сегодня".to_owned(),
            "We are running through the midnight".to_owned(),
        ];
        assert_eq!(detect_asr_langs(&bi), vec!["ru", "en"]);
    }

    #[test]
    fn char_bigram_sim_handles_cyrillic_and_inflections() {
        assert!((char_bigram_sim("привет", "привет") - 1.0).abs() < f32::EPSILON);
        assert!(word_sim("дороги", "дорога") >= MIN_WORD_SIM);
        assert!(word_sim("привет", "самолет") < 0.3);
        assert_eq!(word_sim("я", "длинноеслово"), 0.0);
    }

    #[test]
    fn align_words_to_lines_anchors_and_extrapolates_line_start() {
        let lines = vec![
            "alpha beta gamma delta".to_owned(),
            "epsilon zeta eta theta".to_owned(),
            "iota kappa lambda mu".to_owned(),
        ];
        // Miss first word "alpha" of line 0 -> should extrapolate backward from "beta" (start 10.30).
        let asr = vec![
            word("beta", 10.30, 10.60),
            word("gamma", 10.60, 10.90),
            word("delta", 10.90, 11.20),
            word("epsilon", 14.00, 14.30),
            word("zeta", 14.30, 14.60),
            word("iota", 18.00, 18.30),
            word("kappa", 18.30, 18.60),
        ];
        let outcome = sync_from_passes(&lines, &[("en", &asr)], Some(30.0)).expect("sync ok");
        let parsed = parse_lrc_timestamps(&outcome.lrc);
        assert_eq!(outcome.anchored_lines, 3);
        assert!(
            parsed[0].0 < 10.30 && parsed[0].0 >= 9.90,
            "got {}",
            parsed[0].0
        );
        assert!((parsed[1].0 - 14.0).abs() < 0.05, "got {}", parsed[1].0);
        assert!((parsed[2].0 - 18.0).abs() < 0.05, "got {}", parsed[2].0);
    }

    #[test]
    fn interpolate_unanchored_lines_is_monotonic() {
        let lines = vec![
            "intro one two".to_owned(),
            "alpha beta gamma".to_owned(),
            "middle unanchored line".to_owned(),
            "second middle line here".to_owned(),
            "omega sigma tau".to_owned(),
            "delta phi psi".to_owned(),
            "outro final words".to_owned(),
        ];
        let asr = vec![
            word("alpha", 6.0, 6.3),
            word("beta", 6.3, 6.6),
            word("gamma", 6.6, 6.9),
            word("omega", 18.0, 18.3),
            word("sigma", 18.3, 18.6),
            word("tau", 18.6, 18.9),
            word("delta", 21.0, 21.3),
            word("phi", 21.3, 21.6),
            word("psi", 21.6, 21.9),
        ];
        let outcome = sync_from_passes(&lines, &[("en", &asr)], Some(25.0)).expect("sync ok");
        let parsed = parse_lrc_timestamps(&outcome.lrc);
        assert_eq!(parsed.len(), 7);
        assert!(parsed[0].0 < parsed[1].0);
        assert!(
            parsed[1].0 < parsed[2].0 && parsed[2].0 < parsed[3].0 && parsed[3].0 < parsed[4].0
        );
        assert!(parsed[4].0 < parsed[5].0 && parsed[5].0 < parsed[6].0 && parsed[6].0 <= 24.5);
    }

    #[test]
    fn confidence_gate_rejects_low_anchor_or_empty_asr() {
        let lines = vec![
            "one two three".to_owned(),
            "four five six".to_owned(),
            "seven eight nine".to_owned(),
            "ten eleven twelve".to_owned(),
        ];
        assert!(sync_from_passes(&lines, &[("en", &[])], Some(20.0)).is_none());
        let noisy = vec![word("banana", 1.0, 1.3), word("rocket", 2.0, 2.3)];
        assert!(sync_from_passes(&lines, &[("en", &noisy)], Some(20.0)).is_none());
    }

    #[test]
    fn bilingual_dual_pass_merges_ru_and_en_anchors_monotonically() {
        let lines = vec![
            "Ночь летит над городом тихо".to_owned(),
            "We keep driving into the night".to_owned(),
            "Свет фонарей горит для нас".to_owned(),
            "Hold on tight until morning comes".to_owned(),
        ];
        let ru_asr = vec![
            word("ночь", 5.0, 5.3),
            word("летит", 5.3, 5.6),
            word("городом", 5.9, 6.2),
            word("свет", 15.0, 15.3),
            word("фонарей", 15.3, 15.6),
            word("горит", 15.6, 15.9),
        ];
        let en_asr = vec![
            word("we", 10.0, 10.3),
            word("keep", 10.3, 10.6),
            word("driving", 10.6, 10.9),
            // Deliberately out-of-order hallucinated match on a RU line should be ignored.
            word("свет", 2.0, 2.3),
            word("фонарей", 2.3, 2.6),
            word("hold", 20.0, 20.3),
            word("on", 20.3, 20.6),
            word("tight", 20.6, 20.9),
        ];
        let outcome = sync_from_passes(&lines, &[("ru", &ru_asr), ("en", &en_asr)], Some(30.0))
            .expect("bilingual sync ok");
        assert_eq!(outcome.langs, vec!["ru", "en"]);
        assert_eq!(outcome.anchored_lines, 4);
        let parsed = parse_lrc_timestamps(&outcome.lrc);
        assert!((parsed[0].0 - 5.0).abs() < 0.05);
        assert!((parsed[1].0 - 10.0).abs() < 0.05);
        assert!((parsed[2].0 - 15.0).abs() < 0.05);
        assert!((parsed[3].0 - 20.0).abs() < 0.05);
    }

    #[test]
    fn format_lrc_centiseconds_never_overflows_60() {
        assert_eq!(format_lrc_timestamp(59.999), "[01:00.00]");
        assert_eq!(format_lrc_timestamp(119.996), "[02:00.00]");
        assert_eq!(format_lrc_timestamp(83.45), "[01:23.45]");
        assert_eq!(format_lrc_timestamp(-1.2), "[00:00.00]");
    }
}
