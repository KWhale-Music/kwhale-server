//! C ABI bindings to `libtranscribe.so`, pure-Rust WAV16 & `.npy`/`.npz` I/O,
//! and the isolated `kwhale-server gigaam-encode` batch runner.
//!
//! Only this module is allowed to contain `unsafe` code across the entire workspace.
//! Running inside a short-lived child process guarantees VRAM and ggml arenas are
//! released 100% on exit.

use std::ffi::{CString, c_char, c_int, c_void};
use std::io::{Cursor, Read, Write};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use libloading::Library;
use regex::Regex;
use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

const FRAME_DT_S: f64 = 0.04;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LoadParams {
    pub struct_size: u64,
    pub backend: c_int,
    pub device: *mut c_void,
    pub no_mmap: bool,
    pub metadata_only: bool,
}

impl Default for LoadParams {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u64,
            backend: 0,
            device: std::ptr::null_mut(),
            no_mmap: false,
            metadata_only: false,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SessParams {
    pub struct_size: u64,
    pub n_threads: c_int,
    pub kv_type: c_int,
    pub n_ctx: i32,
}

impl Default for SessParams {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u64,
            n_threads: 1,
            kv_type: 0,
            n_ctx: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RunParams {
    pub struct_size: u64,
    pub task: c_int,
    pub timestamps: c_int,
    pub pnc: c_int,
    pub itn: c_int,
    pub diarize: c_int,
    pub language: *const c_char,
    pub target_language: *const c_char,
    pub keep_special_tags: bool,
    pub family: *const c_void,
    pub spec_k_drafts: i32,
    pub vocabulary: *const c_void,
    pub n_vocabulary: i32,
    pub prompt: *const c_char,
    pub prefix: *const c_char,
    pub transcript_style: c_int,
}

impl Default for RunParams {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u64,
            task: 0,
            timestamps: 0,
            pnc: 0,
            itn: 0,
            diarize: 0,
            language: std::ptr::null(),
            target_language: std::ptr::null(),
            keep_special_tags: false,
            family: std::ptr::null(),
            spec_k_drafts: 0,
            vocabulary: std::ptr::null(),
            n_vocabulary: 0,
            prompt: std::ptr::null(),
            prefix: std::ptr::null(),
            transcript_style: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Timings {
    pub struct_size: u64,
    pub load_ms: f32,
    pub mel_ms: f32,
    pub encode_ms: f32,
    pub decode_ms: f32,
}

type FnInitBackends = unsafe extern "C" fn(*const c_char) -> c_int;
type FnDeviceGet = unsafe extern "C" fn(c_int) -> *mut c_void;
type FnLoadParamsInit = unsafe extern "C" fn(*mut LoadParams);
type FnSessParamsInit = unsafe extern "C" fn(*mut SessParams);
type FnRunParamsInit = unsafe extern "C" fn(*mut RunParams);
type FnTimingsInit = unsafe extern "C" fn(*mut Timings);
type FnOpen = unsafe extern "C" fn(
    *const c_char,
    *const LoadParams,
    *const SessParams,
    *mut *mut c_void,
) -> c_int;
type FnRun = unsafe extern "C" fn(*mut c_void, *const f32, c_int, *const RunParams) -> c_int;
type FnGetTimings = unsafe extern "C" fn(*mut c_void, *mut Timings) -> c_int;
type FnClose = unsafe extern "C" fn(*mut c_void);

struct TranscribeLib {
    init_backends: FnInitBackends,
    device_get: FnDeviceGet,
    load_params_init: FnLoadParamsInit,
    sess_params_init: FnSessParamsInit,
    run_params_init: FnRunParamsInit,
    timings_init: FnTimingsInit,
    open: FnOpen,
    run: FnRun,
    get_timings: FnGetTimings,
    close: FnClose,
    _lib: Library,
}

impl TranscribeLib {
    fn load(lib_dir: &Path) -> Result<Self> {
        let so_path = lib_dir.join("libtranscribe.so");
        if !so_path.is_file() {
            bail!("libtranscribe.so not found at {}", so_path.display());
        }
        // Safety: dynamic loading of the configured `libtranscribe.so` C ABI library.
        unsafe {
            let lib =
                Library::new(&so_path).with_context(|| format!("dlopen {}", so_path.display()))?;
            let init_backends = *lib
                .get::<FnInitBackends>(b"transcribe_init_backends\0")
                .context("missing symbol transcribe_init_backends")?;
            let device_get = *lib
                .get::<FnDeviceGet>(b"transcribe_device_get\0")
                .context("missing symbol transcribe_device_get")?;
            let load_params_init = *lib
                .get::<FnLoadParamsInit>(b"transcribe_model_load_params_init\0")
                .context("missing symbol transcribe_model_load_params_init")?;
            let sess_params_init = *lib
                .get::<FnSessParamsInit>(b"transcribe_session_params_init\0")
                .context("missing symbol transcribe_session_params_init")?;
            let run_params_init = *lib
                .get::<FnRunParamsInit>(b"transcribe_run_params_init\0")
                .context("missing symbol transcribe_run_params_init")?;
            let timings_init = *lib
                .get::<FnTimingsInit>(b"transcribe_timings_init\0")
                .context("missing symbol transcribe_timings_init")?;
            let open = *lib
                .get::<FnOpen>(b"transcribe_open\0")
                .context("missing symbol transcribe_open")?;
            let run = *lib
                .get::<FnRun>(b"transcribe_run\0")
                .context("missing symbol transcribe_run")?;
            let get_timings = *lib
                .get::<FnGetTimings>(b"transcribe_get_timings\0")
                .context("missing symbol transcribe_get_timings")?;
            let close = *lib
                .get::<FnClose>(b"transcribe_close\0")
                .context("missing symbol transcribe_close")?;
            Ok(Self {
                init_backends,
                device_get,
                load_params_init,
                sess_params_init,
                run_params_init,
                timings_init,
                open,
                run,
                get_timings,
                close,
                _lib: lib,
            })
        }
    }
}

struct TranscribeSession<'a> {
    lib: &'a TranscribeLib,
    sess: *mut c_void,
}

impl Drop for TranscribeSession<'_> {
    fn drop(&mut self) {
        if !self.sess.is_null() {
            // Safety: `self.sess` was returned by `transcribe_open` and `lib` outlives `self`.
            unsafe {
                (self.lib.close)(self.sess);
            }
            self.sess = std::ptr::null_mut();
        }
    }
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Manifest & summary JSON protocol (compatible with gigaam_encode_subproc.py)
// ══════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodeManifestItem {
    pub sha256: String,
    pub wav_path: String,
    pub out_npz: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodeManifest {
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub tcpp_lib_dir: Option<String>,
    #[serde(default)]
    pub tcpp_model_path: Option<String>,
    #[serde(default)]
    pub tcpp_device_index: i32,
    #[serde(default = "default_threads")]
    pub threads: usize,
    pub result_json: String,
    #[serde(default)]
    pub files: Vec<EncodeManifestItem>,
}

fn default_threads() -> usize {
    3
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodeItemResult {
    pub sha256: String,
    pub frames: usize,
    pub dim: usize,
    pub inference_s: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub rtf: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodeSummary {
    pub status: String,
    pub backend: String,
    pub model_load_s: f64,
    pub rss_after_load_raw_mb: f64,
    pub rss_after_load_trimmed_mb: f64,
    pub peak_rss_mb: f64,
    pub cgroup_peak_mb: Option<f64>,
    pub total_inference_s: f64,
    pub total_decode_s: f64,
    pub results: Vec<EncodeItemResult>,
}

#[derive(Debug, Deserialize)]
struct DumpMeta {
    shape: Vec<usize>,
}

// ══════════════════════════════════════════════════════════════════════════════
// IEEE 754 binary16 <-> f32 conversion
// ══════════════════════════════════════════════════════════════════════════════

/// Convert IEEE 754 half-precision (`f16`) bits into `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 0x1f {
        if mant == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (mant << 13)
        }
    } else {
        let f_exp = (exp + (127 - 15)) << 23;
        sign | f_exp | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Convert `f32` into IEEE 754 half-precision (`f16`) bits with round-to-nearest-even.
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00;
    }

    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half_m = m >> shift;
        let rem = m & ((1_u32 << shift) - 1);
        let midway = 1_u32 << (shift - 1);
        let round = u32::from(rem > midway || (rem == midway && (half_m & 1) == 1));
        return sign | (half_m + round) as u16;
    }

    let half_m = mant >> 13;
    let rem = mant & 0x1fff;
    let round = u32::from(rem > 0x1000 || (rem == 0x1000 && (half_m & 1) == 1));
    let combined = ((half_exp as u32) << 10) + half_m + round;
    if combined >= 0x7c00 {
        sign | 0x7c00
    } else {
        sign | combined as u16
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Pure-Rust WAV16 RIFF reader (walks arbitrary chunks to `data`)
// ══════════════════════════════════════════════════════════════════════════════

/// Read a 16-bit PCM WAV file into normalized `f32` samples (`[-1.0, 1.0)`),
/// skipping arbitrary metadata chunks (`LIST`, `INFO`, `JUNK`, `bext`, etc.).
pub fn read_wav16_mono(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("read wav {}", path.display()))?;
    parse_wav16_bytes(&bytes)
}

pub fn parse_wav16_bytes(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("invalid WAV header (expected RIFF/WAVE)");
    }
    let mut pos = 12usize;
    let mut bits_per_sample: Option<u16> = None;
    let mut audio_format: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            // Tolerate truncated trailing chunk size only for `data`.
            if id == b"data" {
                data_slice = Some(&bytes[pos..]);
            }
            break;
        }
        let payload = &bytes[pos..pos + size];
        if id == b"fmt " {
            if payload.len() < 16 {
                bail!("truncated WAV fmt chunk ({} bytes)", payload.len());
            }
            audio_format = Some(u16::from_le_bytes([payload[0], payload[1]]));
            bits_per_sample = Some(u16::from_le_bytes([payload[14], payload[15]]));
        } else if id == b"data" {
            data_slice = Some(payload);
            break;
        }
        pos += size + (size & 1);
    }

    if let Some(fmt) = audio_format
        && fmt != 1
        && fmt != 0xfffe
    {
        bail!("unsupported WAV audio format={fmt} (expected PCM=1)");
    }
    if let Some(bps) = bits_per_sample
        && bps != 16
    {
        bail!("unsupported WAV bit depth={bps} (expected 16)");
    }
    let Some(raw) = data_slice else {
        bail!("WAV file missing data chunk");
    };
    let (chunks, _) = raw.as_chunks::<2>();
    let mut samples = Vec::with_capacity(chunks.len());
    for pair in chunks {
        samples.push(i16::from_le_bytes(*pair) as f32 / 32_768.0);
    }
    Ok(samples)
}

// ══════════════════════════════════════════════════════════════════════════════
// Pure-Rust `.npy` / `.npz` reader & writer (supports `<f2`, `<f4`, `<f8`)
// ══════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone)]
pub struct EmbeddingNpz {
    pub emb: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub dt: f64,
    pub dur: f64,
    pub env: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
enum NpyData {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

#[derive(Debug, Clone)]
struct NpyArray {
    shape: Vec<usize>,
    fortran_order: bool,
    data: NpyData,
}

fn encode_npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let shape_str = match shape {
        [] => "()".to_owned(),
        [n] => format!("({n},)"),
        _ => {
            let parts: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", parts.join(", "))
        }
    };
    let mut dict =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
    // Pad with spaces + newline so total length (10-byte prefix + header) is a multiple of 64.
    let prefix_len = 10usize;
    let total_unpadded = prefix_len + dict.len() + 1;
    let pad = (64 - (total_unpadded % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');
    let hbytes = dict.as_bytes();
    let mut out = Vec::with_capacity(prefix_len + hbytes.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(hbytes.len() as u16).to_le_bytes());
    out.extend_from_slice(hbytes);
    out
}

fn encode_npy_f16(data: &[f32], shape: &[usize]) -> Vec<u8> {
    let mut buf = encode_npy_header("<f2", shape);
    buf.reserve(data.len() * 2);
    for &v in data {
        buf.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    buf
}

fn encode_npy_f32(data: &[f32], shape: &[usize]) -> Vec<u8> {
    let mut buf = encode_npy_header("<f4", shape);
    buf.reserve(data.len() * 4);
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

fn encode_npy_f64_scalar(value: f64) -> Vec<u8> {
    let mut buf = encode_npy_header("<f8", &[]);
    buf.extend_from_slice(&value.to_le_bytes());
    buf
}

fn parse_npy(bytes: &[u8]) -> Result<NpyArray> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        bail!("invalid .npy magic");
    }
    let major = bytes[6];
    let (header_len, data_offset) = match major {
        1 => {
            let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (hl, 10 + hl)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                bail!("truncated .npy v{major} header");
            }
            let hl = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
            (hl, 12 + hl)
        }
        _ => bail!("unsupported .npy version {major}"),
    };
    if data_offset > bytes.len() {
        bail!("truncated .npy header body (header_len={header_len})");
    }
    let header = std::str::from_utf8(&bytes[data_offset - header_len..data_offset])
        .context("non-utf8 .npy header")?;

    static RE_DESCR: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"'descr'\s*:\s*'([^']+)'").unwrap());
    static RE_FORTRAN: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"'fortran_order'\s*:\s*(True|False)").unwrap());
    static RE_SHAPE: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"'shape'\s*:\s*\(([^)]*)\)").unwrap());

    let descr = RE_DESCR
        .captures(header)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str())
        .ok_or_else(|| anyhow::anyhow!("missing descr in .npy header"))?;

    let fortran_order = RE_FORTRAN
        .captures(header)
        .and_then(|c| c.get(1))
        .is_some_and(|m| m.as_str() == "True");

    let shape_inner = RE_SHAPE
        .captures(header)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().trim())
        .ok_or_else(|| anyhow::anyhow!("missing shape in .npy header"))?;

    let mut shape = Vec::new();
    if !shape_inner.is_empty() {
        for part in shape_inner.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                shape.push(
                    trimmed
                        .parse::<usize>()
                        .with_context(|| format!("invalid shape dim '{trimmed}'"))?,
                );
            }
        }
    }

    let expected: usize = shape
        .iter()
        .copied()
        .product::<usize>()
        .max(usize::from(shape.is_empty()));
    let payload = &bytes[data_offset..];
    let data = match descr {
        "<f2" | "f2" => {
            if payload.len() < expected * 2 {
                bail!(
                    "truncated <f2 payload: {} < {}",
                    payload.len(),
                    expected * 2
                );
            }
            let (chunks, _) = payload[..expected * 2].as_chunks::<2>();
            let vals: Vec<f32> = chunks
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect();
            NpyData::F32(vals)
        }
        "<f4" | "f4" => {
            if payload.len() < expected * 4 {
                bail!(
                    "truncated <f4 payload: {} < {}",
                    payload.len(),
                    expected * 4
                );
            }
            let (chunks, _) = payload[..expected * 4].as_chunks::<4>();
            let vals: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
            NpyData::F32(vals)
        }
        "<f8" | "f8" => {
            if payload.len() < expected * 8 {
                bail!(
                    "truncated <f8 payload: {} < {}",
                    payload.len(),
                    expected * 8
                );
            }
            let (chunks, _) = payload[..expected * 8].as_chunks::<8>();
            let vals: Vec<f64> = chunks.iter().map(|c| f64::from_le_bytes(*c)).collect();
            NpyData::F64(vals)
        }
        other => bail!("unsupported .npy dtype '{other}'"),
    };

    Ok(NpyArray {
        shape,
        fortran_order,
        data,
    })
}

fn npy_to_f32_row_major(arr: NpyArray) -> Result<(Vec<f32>, usize, usize)> {
    let vals: Vec<f32> = match arr.data {
        NpyData::F32(v) => v,
        NpyData::F64(v) => v.into_iter().map(|x| x as f32).collect(),
    };
    match arr.shape.as_slice() {
        [] => Ok((vals, 1, 1)),
        [n] => Ok((vals, *n, 1)),
        [rows, cols] => {
            if arr.fortran_order && *rows > 0 && *cols > 0 {
                let mut out = vec![0_f32; rows * cols];
                for r in 0..*rows {
                    for c in 0..*cols {
                        out[r * cols + c] = vals[c * rows + r];
                    }
                }
                Ok((out, *rows, *cols))
            } else {
                Ok((vals, *rows, *cols))
            }
        }
        other => bail!("expected 1D or 2D array in .npy, got shape {other:?}"),
    }
}

fn npy_to_f64_scalar(arr: &NpyArray) -> Option<f64> {
    match &arr.data {
        NpyData::F64(v) => v.first().copied(),
        NpyData::F32(v) => v.first().map(|&x| x as f64),
    }
}

/// Load a GigaAM embedding cache `.npz` file (`emb`, optional `dt`, `dur`, `env`).
pub fn load_npz(path: &Path) -> Result<EmbeddingNpz> {
    let raw = std::fs::read(path).with_context(|| format!("read npz {}", path.display()))?;
    let mut archive = ZipArchive::new(Cursor::new(raw))
        .with_context(|| format!("open npz {}", path.display()))?;

    let mut read_entry = |name: &str| -> Result<Option<Vec<u8>>> {
        match archive.by_name(name) {
            Ok(mut entry) => {
                let mut buf = Vec::with_capacity(entry.size() as usize);
                entry.read_to_end(&mut buf)?;
                Ok(Some(buf))
            }
            Err(zip::result::ZipError::FileNotFound) => Ok(None),
            Err(e) => Err(e.into()),
        }
    };

    let emb_bytes = read_entry("emb.npy")?.ok_or_else(|| anyhow::anyhow!("npz missing emb.npy"))?;
    let dt_bytes = read_entry("dt.npy")?;
    let dur_bytes = read_entry("dur.npy")?;
    let env_bytes = read_entry("env.npy")?;

    let emb_arr = parse_npy(&emb_bytes)?;
    let (emb, rows, cols) = npy_to_f32_row_major(emb_arr)?;

    let dt = match dt_bytes {
        Some(b) => npy_to_f64_scalar(&parse_npy(&b)?).unwrap_or(FRAME_DT_S),
        None => FRAME_DT_S,
    };
    let dur = match dur_bytes {
        Some(b) => npy_to_f64_scalar(&parse_npy(&b)?).unwrap_or(rows as f64 * dt),
        None => rows as f64 * dt,
    };
    let env = match env_bytes {
        Some(b) => {
            let (v, r, c) = npy_to_f32_row_major(parse_npy(&b)?)?;
            if r * c == 0 || v.is_empty() {
                None
            } else {
                Some(v)
            }
        }
        None => None,
    };

    Ok(EmbeddingNpz {
        emb,
        rows,
        cols,
        dt,
        dur,
        env,
    })
}

/// Atomically save a GigaAM embedding cache `.npz` (`emb` as `<f2`, `dt`/`dur` as `<f8`,
/// optional `env` as `<f4`), compatible with `numpy.load(..., allow_pickle=False)`.
pub fn save_npz(
    path: &Path,
    emb: &[f32],
    rows: usize,
    cols: usize,
    dt: f64,
    dur: f64,
    env: Option<&[f32]>,
) -> Result<()> {
    if emb.len() != rows * cols {
        bail!("save_npz shape mismatch: {} != {rows}*{cols}", emb.len());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension(format!(
        "npz.{}.writing",
        &uuid::Uuid::new_v4().simple().to_string()[..8]
    ));
    let res: Result<()> = (|| {
        let fh = std::fs::File::create(&tmp_path)
            .with_context(|| format!("create {}", tmp_path.display()))?;
        let mut zip = ZipWriter::new(fh);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);

        zip.start_file("emb.npy", opts)?;
        zip.write_all(&encode_npy_f16(emb, &[rows, cols]))?;

        zip.start_file("dt.npy", opts)?;
        zip.write_all(&encode_npy_f64_scalar(dt))?;

        zip.start_file("dur.npy", opts)?;
        zip.write_all(&encode_npy_f64_scalar(dur))?;

        if let Some(ev) = env {
            zip.start_file("env.npy", opts)?;
            zip.write_all(&encode_npy_f32(ev, &[ev.len()]))?;
        }

        let mut fh = zip.finish()?;
        fh.flush()?;
        Ok(())
    })();
    if let Err(err) = res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path)
        .with_context(|| format!("rename {} -> {}", tmp_path.display(), path.display()))?;
    Ok(())
}

// ══════════════════════════════════════════════════════════════════════════════
// Linux RSS / cgroup peak telemetry
// ══════════════════════════════════════════════════════════════════════════════

fn peak_rss_mb() -> f64 {
    let Ok(txt) = std::fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.0);
            return ((kb / 1024.0) * 10.0).round() / 10.0;
        }
    }
    0.0
}

fn cgroup_peak_mb() -> Option<f64> {
    let txt = std::fs::read_to_string("/sys/fs/cgroup/memory.peak").ok()?;
    let bytes = txt.trim().parse::<f64>().ok()?;
    Some(((bytes / 1_048_576.0) * 10.0).round() / 10.0)
}

fn round_n(v: f64, digits: i32) -> f64 {
    let f = 10_f64.powi(digits);
    (v * f).round_ties_even() / f
}

// ══════════════════════════════════════════════════════════════════════════════
// Isolated child-process batch runner
// ══════════════════════════════════════════════════════════════════════════════

/// Execute one GigaAM encoder batch described by `manifest_path`.
///
/// Must be called from the single-threaded entry point of `kwhale-server gigaam-encode`
/// before spinning up any multi-threaded runtime because it sets `TRANSCRIBE_DUMP_DIR`
/// and `TRANSCRIBE_ENCODE_ONLY=1` for `libtranscribe.so`.
pub fn run_encode_manifest(manifest_path: &Path) -> Result<EncodeSummary> {
    let raw = std::fs::read_to_string(manifest_path)
        .with_context(|| format!("read manifest {}", manifest_path.display()))?;
    let spec: EncodeManifest = serde_json::from_str(&raw).context("parse encode manifest")?;

    let lib_dir = PathBuf::from(
        spec.tcpp_lib_dir
            .as_deref()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("manifest missing tcpp_lib_dir"))?,
    );
    let model_path = PathBuf::from(
        spec.tcpp_model_path
            .as_deref()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("manifest missing tcpp_model_path"))?,
    );
    if !model_path.is_file() {
        bail!("tcpp model not found at {}", model_path.display());
    }
    let threads = spec.threads.max(1) as c_int;

    let dump_dir = std::env::temp_dir().join(format!("tcpp_enc_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dump_dir)?;
    let _dump_guard = TempDirGuard(dump_dir.clone());

    // Safety: called strictly before any threads are spawned (`Role::GigaamEncode`).
    unsafe {
        std::env::set_var("TRANSCRIBE_DUMP_DIR", &dump_dir);
        std::env::set_var("TRANSCRIBE_ENCODE_ONLY", "1");
        std::env::set_var("OMP_NUM_THREADS", threads.to_string());
        std::env::set_var("MKL_NUM_THREADS", threads.to_string());
        std::env::set_var("OPENBLAS_NUM_THREADS", threads.to_string());
    }

    let lib = TranscribeLib::load(&lib_dir)?;
    let c_lib_dir = CString::new(lib_dir.to_string_lossy().as_bytes())?;
    let c_model_path = CString::new(model_path.to_string_lossy().as_bytes())?;

    // Safety: valid C strings passed to `libtranscribe.so` initialization.
    let rc_init = unsafe { (lib.init_backends)(c_lib_dir.as_ptr()) };
    if rc_init != 0 {
        bail!("transcribe_init_backends failed rc={rc_init}");
    }

    let mut lp = LoadParams::default();
    let mut sp = SessParams::default();
    let mut sess_ptr: *mut c_void = std::ptr::null_mut();

    let (backend_label, load_s) = unsafe {
        (lib.load_params_init)(&mut lp);
        let dev = (lib.device_get)(spec.tcpp_device_index);
        let backend = if dev.is_null() {
            if spec.backend.as_deref() == Some("tcpp_vulkan") {
                bail!(
                    "transcribe_device_get({}) returned NULL while tcpp_vulkan backend was requested",
                    spec.tcpp_device_index
                );
            }
            tracing::warn!(
                device_index = spec.tcpp_device_index,
                "transcribe_device_get returned NULL; falling back to ggml CPU"
            );
            lp.device = std::ptr::null_mut();
            "tcpp_cpu"
        } else {
            lp.device = dev;
            "tcpp_vulkan"
        };
        (lib.sess_params_init)(&mut sp);
        sp.n_threads = threads;
        let t0 = Instant::now();
        let rc = (lib.open)(c_model_path.as_ptr(), &lp, &sp, &mut sess_ptr);
        if rc != 0 || sess_ptr.is_null() {
            bail!("transcribe_open failed rc={rc}");
        }
        (backend.to_owned(), round_n(t0.elapsed().as_secs_f64(), 2))
    };

    let session = TranscribeSession {
        lib: &lib,
        sess: sess_ptr,
    };
    let rss_raw = peak_rss_mb();

    let mut results = Vec::with_capacity(spec.files.len());
    let mut total_inf_s = 0.0_f64;
    let mut total_dec_s = 0.0_f64;

    for item in &spec.files {
        for stale in [
            "dec.enc_out.f32",
            "dec.enc_out.json",
            "frontend.mel.out.f32",
            "frontend.mel.out.json",
        ] {
            let _ = std::fs::remove_file(dump_dir.join(stale));
        }

        let samples = read_wav16_mono(Path::new(&item.wav_path))?;
        let n_samples =
            c_int::try_from(samples.len()).context("WAV sample count exceeds c_int::MAX")?;
        let mut rp = RunParams::default();
        let mut tm = Timings::default();
        let t_inf0 = Instant::now();
        // Safety: `session.sess` is live, `samples` buffer outlives the call, params initialized by C ABI.
        let rc = unsafe {
            (session.lib.run_params_init)(&mut rp);
            (session.lib.run)(session.sess, samples.as_ptr(), n_samples, &rp)
        };
        let t_inf = t_inf0.elapsed().as_secs_f64();
        if rc != 0 {
            bail!(
                "transcribe_run failed for {} rc={rc}",
                &item.sha256[..item.sha256.len().min(12)]
            );
        }
        unsafe {
            (session.lib.timings_init)(&mut tm);
            (session.lib.get_timings)(session.sess, &mut tm);
        }

        let meta_p = dump_dir.join("dec.enc_out.json");
        let data_p = dump_dir.join("dec.enc_out.f32");
        if !meta_p.is_file() || !data_p.is_file() {
            bail!(
                "transcribe_run produced no dec.enc_out dump for {}",
                &item.sha256[..item.sha256.len().min(12)]
            );
        }
        let meta: DumpMeta = serde_json::from_str(&std::fs::read_to_string(&meta_p)?)?;
        let (rows, cols) = match meta.shape.as_slice() {
            [r, c] => (*r, *c),
            [r] => (*r, 1),
            other => bail!("unexpected dec.enc_out shape: {other:?}"),
        };
        let raw_f32 = std::fs::read(&data_p)?;
        let (chunks, _) = raw_f32.as_chunks::<4>();
        let emb: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
        if emb.len() != rows * cols {
            bail!(
                "dec.enc_out size mismatch: {} floats != {rows}*{cols}",
                emb.len()
            );
        }

        let dur_s = rows as f64 * FRAME_DT_S;
        total_inf_s += t_inf;
        total_dec_s += tm.decode_ms as f64 / 1_000.0;

        save_npz(
            Path::new(&item.out_npz),
            &emb,
            rows,
            cols,
            FRAME_DT_S,
            dur_s,
            None,
        )?;

        let rtf = if dur_s > 0.0 {
            Some(round_n(t_inf / dur_s, 4))
        } else {
            None
        };
        results.push(EncodeItemResult {
            sha256: item.sha256.clone(),
            frames: rows,
            dim: cols,
            inference_s: round_n(t_inf, 3),
            encode_ms: round_n(tm.encode_ms as f64, 1),
            decode_ms: round_n(tm.decode_ms as f64, 1),
            rtf,
        });
        let short = &item.sha256[..item.sha256.len().min(12)];
        println!(
            "EMBEDDED_TCPP {short} frames={rows} enc_s={:.2} dec_s={:.2}",
            tm.encode_ms as f64 / 1_000.0,
            tm.decode_ms as f64 / 1_000.0
        );
        let _ = std::io::stdout().flush();
    }

    drop(session);

    let peak = peak_rss_mb();
    let summary = EncodeSummary {
        status: "ok".to_owned(),
        backend: backend_label,
        model_load_s: load_s,
        rss_after_load_raw_mb: rss_raw,
        rss_after_load_trimmed_mb: peak,
        peak_rss_mb: peak,
        cgroup_peak_mb: cgroup_peak_mb(),
        total_inference_s: round_n(total_inf_s, 3),
        total_decode_s: round_n(total_dec_s, 3),
        results,
    };

    let res_path = Path::new(&spec.result_json);
    if let Some(parent) = res_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(res_path, serde_json::to_string(&summary)?)?;
    let compact = serde_json::json!({
        "backend": summary.backend,
        "model_load_s": summary.model_load_s,
        "peak_rss_mb": summary.peak_rss_mb,
        "cgroup_peak_mb": summary.cgroup_peak_mb,
        "total_inference_s": summary.total_inference_s,
        "total_decode_s": summary.total_decode_s,
    });
    println!("GIGAAM_SUMMARY {compact}");
    let _ = std::io::stdout().flush();
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn ffi_structs_match_expected_c_abi_sizes_on_lp64() {
        if size_of::<*const c_void>() == 8 {
            assert_eq!(size_of::<LoadParams>(), 32);
            assert_eq!(align_of::<LoadParams>(), 8);
            assert_eq!(size_of::<SessParams>(), 24);
            assert_eq!(align_of::<SessParams>(), 8);
            assert_eq!(size_of::<RunParams>(), 112);
            assert_eq!(align_of::<RunParams>(), 8);
            assert_eq!(size_of::<Timings>(), 24);
            assert_eq!(align_of::<Timings>(), 8);
        }
    }

    #[test]
    fn wav16_parser_skips_extra_chunks_and_reads_pcm() {
        let mut wav = Vec::new();
        let samples: [i16; 4] = [0, 16384, -16384, 32767];
        let junk_payload = b"12345"; // odd length -> 1 pad byte
        let fmt_payload_len = 16_u32;
        let data_len = (samples.len() * 2) as u32;
        let total = 4 + 8 + 6 + 8 + fmt_payload_len + 8 + data_len;

        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&total.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        // JUNK chunk with odd size (tests padding byte handling)
        wav.extend_from_slice(b"JUNK");
        wav.extend_from_slice(&(junk_payload.len() as u32).to_le_bytes());
        wav.extend_from_slice(junk_payload);
        wav.push(0); // pad
        // fmt chunk
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&fmt_payload_len.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
        wav.extend_from_slice(&16000_u32.to_le_bytes());
        wav.extend_from_slice(&32000_u32.to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        // data chunk
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }

        let pcm = parse_wav16_bytes(&wav).expect("parse wav");
        assert_eq!(pcm.len(), 4);
        assert!((pcm[0] - 0.0).abs() < 1e-6);
        assert!((pcm[1] - 0.5).abs() < 1e-5);
        assert!((pcm[2] + 0.5).abs() < 1e-5);
        assert!((pcm[3] - 32767.0 / 32768.0).abs() < 1e-5);
    }

    #[test]
    fn f16_roundtrip_handles_special_values() {
        for &v in &[0.0_f32, -0.0, 1.0, -1.0, 0.5, 3.25, -42.5, 1e-4, 65504.0] {
            let bits = f32_to_f16(v);
            let back = f16_to_f32(bits);
            let tol = v.abs().max(1e-4) * 1e-3;
            assert!((back - v).abs() <= tol, "v={v} back={back}");
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn npz_roundtrip_f16_f32_f64() {
        let dir =
            std::env::temp_dir().join(format!("kwhale_npz_test_{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.npz");

        let rows = 5usize;
        let cols = 4usize;
        let emb: Vec<f32> = (0..(rows * cols))
            .map(|i| (i as f32 - 10.0) * 0.25)
            .collect();
        let env: Vec<f32> = (0..12).map(|i| i as f32 * 0.1).collect();
        save_npz(&path, &emb, rows, cols, 0.04, 0.2, Some(&env)).expect("save_npz");

        let loaded = load_npz(&path).expect("load_npz");
        assert_eq!(loaded.rows, rows);
        assert_eq!(loaded.cols, cols);
        assert!((loaded.dt - 0.04).abs() < 1e-12);
        assert!((loaded.dur - 0.2).abs() < 1e-12);
        for (a, b) in loaded.emb.iter().zip(emb.iter()) {
            assert!((a - b).abs() < 1e-3, "{a} != {b}");
        }
        let lenv = loaded.env.expect("expected env");
        assert_eq!(lenv.len(), env.len());
        for (a, b) in lenv.iter().zip(env.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Verify raw `<f4` and `<f8` parsing too
        let f32_npy = encode_npy_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let parsed = parse_npy(&f32_npy).unwrap();
        let (v, r, c) = npy_to_f32_row_major(parsed).unwrap();
        assert_eq!((r, c), (2, 2));
        assert_eq!(v, vec![1.0, 2.0, 3.0, 4.0]);

        let f64_npy = encode_npy_f64_scalar(1.23456789);
        assert!(
            (npy_to_f64_scalar(&parse_npy(&f64_npy).unwrap()).unwrap() - 1.23456789).abs() < 1e-12
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
