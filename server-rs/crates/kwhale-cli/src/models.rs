//! Hardware autodetection and GigaAM model lifecycle (`list|fetch|verify|path|prune`).

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::header::RANGE;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{DEFAULT_CONFIG_FILE, KwhaleConfig, ModelsConfig};

/// Catalog entry for a downloadable model artifact.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelSpec {
    pub id: String,
    pub filename: String,
    pub quant: String,
    pub url: String,
    pub sha256: Option<String>,
    pub approx_size_mb: u64,
}

/// Detected host hardware signals relevant to model/backend selection.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HardwareProbe {
    pub kernel_major: u32,
    pub kernel_minor: u32,
    pub has_dri_render: bool,
    pub dri_nodes: Vec<String>,
    pub pci_gpu_ids: Vec<String>,
    pub has_legacy_amd_polaris: bool,
    pub has_avx_vnni: bool,
    pub total_ram_mb: u64,
    pub avail_ram_mb: u64,
}

/// Selected runtime profile and model artifact.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SelectedModelProfile {
    pub profile: String,
    pub quant: String,
    pub model: ModelSpec,
    pub recommended_tcpp_image: String,
    pub reason: String,
}

/// Built-in GigaAM model catalog plus user-defined `models.custom` entries.
pub fn model_catalog(cfg: &ModelsConfig) -> Vec<ModelSpec> {
    let mut list = vec![
        ModelSpec {
            id: "gigaam-v2-f16".to_owned(),
            filename: "gigaam-multilingual-v2-e2e-rnnt-F16.gguf".to_owned(),
            quant: "f16".to_owned(),
            url: "https://huggingface.co/transcribe-cpp/gigaam-multilingual-v2-gguf/resolve/main/gigaam-multilingual-v2-e2e-rnnt-F16.gguf".to_owned(),
            sha256: None,
            approx_size_mb: 1500,
        },
        ModelSpec {
            id: "gigaam-v2-q8_0".to_owned(),
            filename: "gigaam-multilingual-v2-e2e-rnnt-Q8_0.gguf".to_owned(),
            quant: "q8_0".to_owned(),
            url: "https://huggingface.co/transcribe-cpp/gigaam-multilingual-v2-gguf/resolve/main/gigaam-multilingual-v2-e2e-rnnt-Q8_0.gguf".to_owned(),
            sha256: None,
            approx_size_mb: 850,
        },
    ];
    for c in &cfg.custom {
        if let Some(existing) = list.iter_mut().find(|m| m.id == c.id) {
            existing.filename = c.filename.clone();
            existing.quant = c.quant.to_ascii_lowercase();
            existing.url = c.url.clone();
            existing.sha256 = c.sha256.clone();
            existing.approx_size_mb = c.approx_size_mb;
        } else {
            list.push(ModelSpec {
                id: c.id.clone(),
                filename: c.filename.clone(),
                quant: c.quant.to_ascii_lowercase(),
                url: c.url.clone(),
                sha256: c.sha256.clone(),
                approx_size_mb: c.approx_size_mb,
            });
        }
    }
    list
}

/// Parse Linux kernel `major.minor` from `uname -r` / `/proc/sys/kernel/osrelease`.
pub fn parse_kernel_version(raw: &str) -> (u32, u32) {
    let mut parts = raw.trim().split('.');
    let major = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let minor = parts
        .next()
        .and_then(|s| {
            let digits: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<u32>().ok()
        })
        .unwrap_or(0);
    (major, minor)
}

/// Pure hardware probe builder (used directly by unit tests).
pub fn detect_hardware_from_sources(
    cpuinfo: &str,
    meminfo: &str,
    kernel_release: &str,
    dri_nodes: Vec<String>,
    pci_gpu_ids: Vec<String>,
) -> HardwareProbe {
    let (kernel_major, kernel_minor) = parse_kernel_version(kernel_release);
    let has_avx_vnni = cpuinfo
        .lines()
        .filter(|l| l.starts_with("flags"))
        .any(|l| l.split_whitespace().any(|tok| tok == "avx_vnni"));

    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        }
    }

    // Legacy AMD Polaris / GCN4 PCI device prefixes commonly paired with Mesa 22/23 profiles.
    const LEGACY_AMD_IDS: &[&str] = &[
        "1002:699f", // RX 550 / Polaris 12
        "1002:67df", // RX 470/480/570/580 / Polaris 10
        "1002:67ef", // RX 460/560 / Polaris 11
        "1002:67ff", // RX 560 / Baffin
        "1002:6fdf", // RX 590 / Polaris 30
        "1002:6981", // Radeon Pro WX 3100
        "1002:6987", // Radeon Pro WX 3200
    ];
    let has_legacy_amd_polaris = pci_gpu_ids.iter().any(|id| {
        let low = id.to_ascii_lowercase();
        LEGACY_AMD_IDS.iter().any(|pat| low == *pat)
    });

    HardwareProbe {
        kernel_major,
        kernel_minor,
        has_dri_render: !dri_nodes.is_empty(),
        dri_nodes,
        pci_gpu_ids,
        has_legacy_amd_polaris,
        has_avx_vnni,
        total_ram_mb: total_kb / 1024,
        avail_ram_mb: avail_kb / 1024,
    }
}

/// Detect real host hardware signals safely (never panics on missing proc/sys files).
pub fn detect_hardware() -> HardwareProbe {
    let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let kernel = fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();

    let mut dri_nodes = Vec::new();
    if let Ok(entries) = fs::read_dir("/dev/dri") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("renderD") {
                dri_nodes.push(name);
            }
        }
        dri_nodes.sort();
    }

    let mut pci_gpu_ids = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("renderD") {
                continue;
            }
            let dev_dir = entry.path().join("device");
            let vendor = fs::read_to_string(dev_dir.join("vendor"))
                .ok()
                .map(|s| s.trim().trim_start_matches("0x").to_ascii_lowercase());
            let device = fs::read_to_string(dev_dir.join("device"))
                .ok()
                .map(|s| s.trim().trim_start_matches("0x").to_ascii_lowercase());
            if let (Some(v), Some(d)) = (vendor, device) {
                pci_gpu_ids.push(format!("{v}:{d}"));
            }
        }
        pci_gpu_ids.sort();
        pci_gpu_ids.dedup();
    }

    detect_hardware_from_sources(&cpuinfo, &meminfo, &kernel, dri_nodes, pci_gpu_ids)
}

/// Select optimal hardware profile, quantization, and model artifact (honoring manual overrides).
pub fn select_profile(hw: &HardwareProbe, cfg: &ModelsConfig) -> SelectedModelProfile {
    let catalog = model_catalog(cfg);
    let legacy_kernel = hw.kernel_major < 6 || (hw.kernel_major == 6 && hw.kernel_minor < 2);

    let (profile, auto_quant, tcpp_image, reason) = if cfg.profile != "auto" {
        let q = match cfg.profile.as_str() {
            "cpu-avx-vnni" => "q8_0",
            _ => "f16",
        };
        let img = if cfg.profile.starts_with("vulkan-") {
            "kwhale-tcpp-vulkan:0.6.0-enconly"
        } else {
            "tcpp_empty"
        };
        (
            cfg.profile.clone(),
            q.to_owned(),
            img.to_owned(),
            format!("manual override models.profile='{}'", cfg.profile),
        )
    } else if hw.has_dri_render && (hw.has_legacy_amd_polaris || legacy_kernel) {
        (
            "vulkan-legacy-mesa22".to_owned(),
            "f16".to_owned(),
            "kwhale-tcpp-vulkan:0.6.0-enconly".to_owned(),
            "GPU render node detected with legacy Polaris GPU or kernel < 6.2".to_owned(),
        )
    } else if hw.has_dri_render {
        (
            "vulkan-modern".to_owned(),
            "f16".to_owned(),
            "kwhale-tcpp-vulkan:0.6.0-enconly".to_owned(),
            "GPU render node detected with modern kernel >= 6.2".to_owned(),
        )
    } else if hw.has_avx_vnni {
        (
            "cpu-avx-vnni".to_owned(),
            "q8_0".to_owned(),
            "tcpp_empty".to_owned(),
            "no GPU render node; CPU supports avx_vnni".to_owned(),
        )
    } else {
        (
            "cpu-fp32".to_owned(),
            "f16".to_owned(),
            "tcpp_empty".to_owned(),
            "no GPU and no avx_vnni; using safe f16/fp32 path (avoiding slow/broken int8 MLAS)"
                .to_owned(),
        )
    };

    let quant = if cfg.quant != "auto" {
        cfg.quant.clone()
    } else {
        auto_quant
    };

    let model = if !cfg.selected_model.trim().is_empty() {
        catalog
            .iter()
            .find(|m| m.id == cfg.selected_model || m.filename == cfg.selected_model)
            .cloned()
            .unwrap_or_else(|| catalog[0].clone())
    } else {
        catalog
            .iter()
            .find(|m| m.quant == quant)
            .cloned()
            .unwrap_or_else(|| catalog[0].clone())
    };

    SelectedModelProfile {
        profile,
        quant: model.quant.clone(),
        model,
        recommended_tcpp_image: tcpp_image,
        reason,
    }
}

/// Compute lowercase hex SHA-256 of a file using streaming 64 KiB reads.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn effective_model_url(spec: &ModelSpec, mirror_url: &str) -> String {
    let mirror = mirror_url.trim().trim_end_matches('/');
    if mirror.is_empty() {
        spec.url.clone()
    } else {
        format!("{mirror}/{}", spec.filename)
    }
}

fn verify_expected_hash(path: &Path, expected: Option<&str>) -> Result<String> {
    let actual = sha256_file(path)?;
    if let Some(exp) = expected.map(str::trim).filter(|s| !s.is_empty())
        && !actual.eq_ignore_ascii_case(exp)
    {
        bail!(
            "SHA-256 mismatch for {}: expected {}, got {}",
            path.display(),
            exp.to_ascii_lowercase(),
            actual
        );
    }
    Ok(actual)
}

#[derive(Debug, Clone, Default)]
pub struct FetchOptions {
    pub model_id: Option<String>,
    pub from_dir: Option<PathBuf>,
    pub offline: bool,
}

/// Fetch, resume (`Range`), verify SHA-256, and atomically install a model file.
pub async fn fetch_model(
    models_dir: &Path,
    cfg: &ModelsConfig,
    spec: &ModelSpec,
    opts: &FetchOptions,
) -> Result<PathBuf> {
    fs::create_dir_all(models_dir)
        .with_context(|| format!("failed to create models dir {}", models_dir.display()))?;
    let final_path = models_dir.join(&spec.filename);
    let part_path = models_dir.join(format!("{}.part", spec.filename));

    // If final file already exists and matches expected SHA-256, nothing to do.
    if final_path.is_file() {
        match verify_expected_hash(&final_path, spec.sha256.as_deref()) {
            Ok(_) => return Ok(final_path),
            Err(err) if opts.offline && opts.from_dir.is_none() => return Err(err),
            Err(_) => {}
        }
    }

    if let Some(src_dir) = &opts.from_dir {
        let src = src_dir.join(&spec.filename);
        if !src.is_file() {
            bail!("model file not found in --from-dir: {}", src.display());
        }
        fs::copy(&src, &part_path).with_context(|| {
            format!(
                "failed to copy {} -> {}",
                src.display(),
                part_path.display()
            )
        })?;
        if let Err(err) = verify_expected_hash(&part_path, spec.sha256.as_deref()) {
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }
        fs::rename(&part_path, &final_path)?;
        return Ok(final_path);
    }

    if opts.offline || cfg.offline {
        bail!(
            "offline mode enabled and model '{}' is not installed at {}",
            spec.id,
            final_path.display()
        );
    }

    let url = effective_model_url(spec, &cfg.mirror_url);
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .read_timeout(std::time::Duration::from_secs(60))
        .build()
        .context("failed to construct HTTP client")?;

    let existing_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    let mut req = client.get(&url);
    if existing_len > 0 {
        req = req.header(RANGE, format!("bytes={existing_len}-"));
    }

    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to download model from {url}"))?;
    let status = resp.status();

    if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        if !part_path.is_file() {
            bail!("server returned 416 for {url} without local partial file");
        }
    } else if status == reqwest::StatusCode::PARTIAL_CONTENT {
        let mut out = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part_path)
            .with_context(|| format!("failed to open {} for append", part_path.display()))?;
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let bytes = chunk.with_context(|| format!("stream read error from {url}"))?;
            out.write_all(&bytes)?;
        }
        out.sync_all()?;
    } else if status.is_success() {
        let mut out = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&part_path)
            .with_context(|| format!("failed to open {} for write", part_path.display()))?;
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let bytes = chunk.with_context(|| format!("stream read error from {url}"))?;
            out.write_all(&bytes)?;
        }
        out.sync_all()?;
    } else {
        bail!("failed to download {url}: HTTP {status}");
    }

    if let Err(err) = verify_expected_hash(&part_path, spec.sha256.as_deref()) {
        let _ = fs::remove_file(&part_path);
        return Err(err);
    }
    fs::rename(&part_path, &final_path)?;
    Ok(final_path)
}

/// Remove orphan `.part` files and unused `.gguf` files not matching the active model.
pub fn prune_models(models_dir: &Path, active_filename: &str) -> Result<Vec<PathBuf>> {
    if !models_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut removed = Vec::new();
    for entry in fs::read_dir(models_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_part = name.ends_with(".part");
        let is_unused_gguf = name.ends_with(".gguf") && name != active_filename;
        if is_part || is_unused_gguf {
            fs::remove_file(&path)?;
            removed.push(path);
        }
    }
    removed.sort();
    Ok(removed)
}

fn load_models_cfg(project_dir: &Path) -> KwhaleConfig {
    KwhaleConfig::load(&project_dir.join(DEFAULT_CONFIG_FILE)).unwrap_or_default()
}

pub fn cmd_models_list(project_dir: &Path) -> Result<()> {
    let cfg = load_models_cfg(project_dir);
    let hw = detect_hardware();
    let sel = select_profile(&hw, &cfg.models);
    let dir = project_dir.join(&cfg.models.dir);

    println!(
        "Hardware: kernel={}.{} gpu={} legacy_polaris={} avx_vnni={} ram={}MiB",
        hw.kernel_major,
        hw.kernel_minor,
        hw.has_dri_render,
        hw.has_legacy_amd_polaris,
        hw.has_avx_vnni,
        hw.total_ram_mb
    );
    println!(
        "Selected profile: {} (quant={}, model={})",
        sel.profile, sel.quant, sel.model.id
    );
    println!("Reason: {}", sel.reason);
    println!("Models dir: {}\n", dir.display());

    for m in model_catalog(&cfg.models) {
        let marker = if m.id == sel.model.id { "*" } else { " " };
        let present = dir.join(&m.filename).is_file();
        println!(
            "[{marker}] {:<16} {:<6} ~{:>4} MiB  installed={:<5}  {}",
            m.id, m.quant, m.approx_size_mb, present, m.filename
        );
    }
    Ok(())
}

pub async fn cmd_models_fetch(project_dir: &Path, opts: &FetchOptions) -> Result<()> {
    let cfg = load_models_cfg(project_dir);
    let hw = detect_hardware();
    let sel = select_profile(&hw, &cfg.models);
    let catalog = model_catalog(&cfg.models);
    let spec = if let Some(id) = &opts.model_id {
        catalog
            .into_iter()
            .find(|m| &m.id == id || &m.filename == id)
            .with_context(|| format!("unknown model id '{id}'"))?
    } else {
        sel.model
    };
    let dir = project_dir.join(&cfg.models.dir);
    let path = fetch_model(&dir, &cfg.models, &spec, opts).await?;
    let hash = sha256_file(&path)?;
    println!("Model ready: {} (sha256={hash})", path.display());
    Ok(())
}

pub fn cmd_models_verify(project_dir: &Path) -> Result<()> {
    let cfg = load_models_cfg(project_dir);
    let hw = detect_hardware();
    let sel = select_profile(&hw, &cfg.models);
    let path = project_dir.join(&cfg.models.dir).join(&sel.model.filename);
    if !path.is_file() {
        bail!("selected model not installed: {}", path.display());
    }
    let hash = verify_expected_hash(&path, sel.model.sha256.as_deref())?;
    println!("OK {} sha256={hash}", path.display());
    Ok(())
}

pub fn cmd_models_path(project_dir: &Path) -> Result<()> {
    let cfg = load_models_cfg(project_dir);
    let hw = detect_hardware();
    let sel = select_profile(&hw, &cfg.models);
    println!(
        "{}",
        project_dir
            .join(&cfg.models.dir)
            .join(&sel.model.filename)
            .display()
    );
    Ok(())
}

pub fn cmd_models_prune(project_dir: &Path) -> Result<()> {
    let cfg = load_models_cfg(project_dir);
    let hw = detect_hardware();
    let sel = select_profile(&hw, &cfg.models);
    let dir = project_dir.join(&cfg.models.dir);
    let removed = prune_models(&dir, &sel.model.filename)?;
    println!("Removed {} unused/partial model file(s).", removed.len());
    for p in removed {
        println!("  - {}", p.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_autodetect_matrix() {
        let mut cfg = ModelsConfig::default();

        let rx550 = detect_hardware_from_sources(
            "flags : avx avx2\n",
            "MemTotal: 16384000 kB\nMemAvailable: 8192000 kB\n",
            "5.15.0-119-generic",
            vec!["renderD128".into()],
            vec!["1002:699f".into()],
        );
        let p1 = select_profile(&rx550, &cfg);
        assert_eq!(p1.profile, "vulkan-legacy-mesa22");
        assert_eq!(p1.quant, "f16");

        let modern_gpu = detect_hardware_from_sources(
            "flags : avx avx2\n",
            "MemTotal: 32768000 kB\nMemAvailable: 16384000 kB\n",
            "6.8.0-45-generic",
            vec!["renderD128".into()],
            vec!["1002:744c".into()],
        );
        let p2 = select_profile(&modern_gpu, &cfg);
        assert_eq!(p2.profile, "vulkan-modern");
        assert_eq!(p2.quant, "f16");

        let vnni_cpu = detect_hardware_from_sources(
            "flags : avx avx2 avx_vnni\n",
            "MemTotal: 16384000 kB\nMemAvailable: 8192000 kB\n",
            "6.8.0-45-generic",
            vec![],
            vec![],
        );
        let p3 = select_profile(&vnni_cpu, &cfg);
        assert_eq!(p3.profile, "cpu-avx-vnni");
        assert_eq!(p3.quant, "q8_0");

        let old_cpu = detect_hardware_from_sources(
            "flags : avx avx2\n",
            "MemTotal: 16384000 kB\nMemAvailable: 8192000 kB\n",
            "6.8.0-45-generic",
            vec![],
            vec![],
        );
        let p4 = select_profile(&old_cpu, &cfg);
        assert_eq!(p4.profile, "cpu-fp32");
        assert_eq!(p4.quant, "f16");

        cfg.profile = "cpu-fp32".into();
        let p5 = select_profile(&modern_gpu, &cfg);
        assert_eq!(p5.profile, "cpu-fp32");
        assert!(p5.reason.contains("manual override"));
    }
}
