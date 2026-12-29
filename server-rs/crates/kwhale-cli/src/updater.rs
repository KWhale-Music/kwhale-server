//! Versioned SemVer GitHub Releases + GHCR image + Android APK updater.
//!
//! Works identically for public self-hosted users (`KWhale-Music/kwhale-server`,
//! `ghcr.io/kwhale-music/*`, `KWhale-Music/kwhale-android`, zero tokens required)
//! and private forks/overlays (optional token via `updates.github_token_env`).

use std::cmp::Ordering;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::compose::{ComposeCmd, api_base_url, load_optional_cfg, wait_healthy};
use crate::config::{DEFAULT_CONFIG_FILE, KwhaleConfig, parse_dotenv, write_file_atomic};

const RES_STRING_POOL_TYPE: u16 = 0x0001;
const RES_XML_START_ELEMENT_TYPE: u16 = 0x0102;
const RES_XML_RESOURCE_MAP_TYPE: u16 = 0x0180;

const ATTR_VERSION_CODE: u32 = 0x0101_021B;
const ATTR_VERSION_NAME: u32 = 0x0101_021C;
const TYPE_STRING: u8 = 0x03;
const TYPE_INT_DEC: u8 = 0x10;
const TYPE_INT_HEX: u8 = 0x11;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreIdent {
    Num(u64),
    Alpha(String),
}

impl Ord for PreIdent {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Num(a), Self::Num(b)) => a.cmp(b),
            (Self::Num(_), Self::Alpha(_)) => Ordering::Less,
            (Self::Alpha(_), Self::Num(_)) => Ordering::Greater,
            (Self::Alpha(a), Self::Alpha(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for PreIdent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Strict SemVer 2.0.0 tag (`v?MAJOR.MINOR.PATCH(-prerelease)?(+build)?`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub prerelease: Vec<PreIdent>,
}

impl SemVer {
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        let s = s
            .strip_prefix('v')
            .or_else(|| s.strip_prefix('V'))
            .unwrap_or(s);
        let s = s.split('+').next()?;
        let (core, pre_opt) = match s.split_once('-') {
            Some((c, p)) => (c, Some(p)),
            None => (s, None),
        };
        let mut parts = core.split('.');
        let major = parts.next()?.parse().ok()?;
        let minor = parts.next()?.parse().ok()?;
        let patch = parts.next()?.parse().ok()?;
        if parts.next().is_some() {
            return None;
        }
        let mut prerelease = Vec::new();
        if let Some(pre) = pre_opt {
            if pre.is_empty() {
                return None;
            }
            for seg in pre.split('.') {
                if seg.is_empty() {
                    return None;
                }
                if seg.bytes().all(|b| b.is_ascii_digit()) {
                    prerelease.push(PreIdent::Num(seg.parse().ok()?));
                } else {
                    prerelease.push(PreIdent::Alpha(seg.to_owned()));
                }
            }
        }
        Some(Self {
            major,
            minor,
            patch,
            prerelease,
        })
    }

    pub fn is_prerelease(&self) -> bool {
        !self.prerelease.is_empty()
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.major, self.minor, self.patch).cmp(&(other.major, other.minor, other.patch)) {
            Ordering::Equal => match (self.prerelease.is_empty(), other.prerelease.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => self.prerelease.cmp(&other.prerelease),
            },
            ord => ord,
        }
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct GhAsset {
    pub name: String,
    pub browser_download_url: String,
    #[serde(default)]
    pub digest: Option<String>,
    #[serde(default)]
    pub size: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GhRelease {
    pub tag_name: String,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub body: Option<String>,
    #[serde(default)]
    pub assets: Vec<GhAsset>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct InboxMeta {
    #[serde(rename = "versionCode")]
    version_code: i32,
    #[serde(rename = "versionName")]
    version_name: String,
    #[serde(default)]
    notes: String,
    file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    #[serde(rename = "sourceTag", default, skip_serializing_if = "Option::is_none")]
    source_tag: Option<String>,
}

#[derive(Debug, Clone)]
pub struct UpdateOptions {
    pub check_only: bool,
    pub only: String,
    pub channel_override: Option<String>,
    pub mode_override: Option<String>,
    pub version_pin: Option<String>,
    pub no_backup: bool,
    pub no_build: bool,
    pub yes: bool,
}

impl Default for UpdateOptions {
    fn default() -> Self {
        Self {
            check_only: false,
            only: "all".to_owned(),
            channel_override: None,
            mode_override: None,
            version_pin: None,
            no_backup: false,
            no_build: false,
            yes: false,
        }
    }
}

fn read_u16_le(buf: &[u8], off: usize) -> Option<u16> {
    let bytes = buf.get(off..off + 2)?;
    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let bytes = buf.get(off..off + 4)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn decode_utf8_len(buf: &[u8], pos: usize) -> Option<(usize, usize)> {
    let b0 = *buf.get(pos)?;
    if b0 & 0x80 != 0 {
        let b1 = *buf.get(pos + 1)?;
        Some(((((b0 & 0x7F) as usize) << 8) | b1 as usize, pos + 2))
    } else {
        Some((b0 as usize, pos + 1))
    }
}

fn decode_utf16_len(buf: &[u8], pos: usize) -> Option<(usize, usize)> {
    let w0 = read_u16_le(buf, pos)?;
    if w0 & 0x8000 != 0 {
        let w1 = read_u16_le(buf, pos + 2)?;
        Some(((((w0 & 0x7FFF) as usize) << 16) | w1 as usize, pos + 4))
    } else {
        Some((w0 as usize, pos + 2))
    }
}

fn parse_string_pool(chunk: &[u8]) -> Result<Vec<String>> {
    let header_size = read_u16_le(chunk, 2).context("short string pool header")? as usize;
    let chunk_size = read_u32_le(chunk, 4).context("short string pool size")? as usize;
    let string_count = read_u32_le(chunk, 8).context("short string count")? as usize;
    let flags = read_u32_le(chunk, 16).context("short string flags")?;
    let strings_start = read_u32_le(chunk, 20).context("short strings_start")? as usize;
    let is_utf8 = (flags & (1 << 8)) != 0;

    let mut out = Vec::with_capacity(string_count.min(65_536));
    for i in 0..string_count {
        let Some(off) = read_u32_le(chunk, header_size + i * 4) else {
            break;
        };
        let pos = strings_start.saturating_add(off as usize);
        if pos >= chunk_size || pos >= chunk.len() {
            out.push(String::new());
            continue;
        }
        if is_utf8 {
            let Some((_, p1)) = decode_utf8_len(chunk, pos) else {
                out.push(String::new());
                continue;
            };
            let Some((byte_len, p2)) = decode_utf8_len(chunk, p1) else {
                out.push(String::new());
                continue;
            };
            let end = p2.saturating_add(byte_len).min(chunk.len());
            out.push(String::from_utf8_lossy(&chunk[p2..end]).into_owned());
        } else {
            let Some((u16_len, p1)) = decode_utf16_len(chunk, pos) else {
                out.push(String::new());
                continue;
            };
            let byte_len = u16_len.saturating_mul(2);
            let end = p1.saturating_add(byte_len).min(chunk.len());
            let words: Vec<u16> = chunk[p1..end]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            out.push(String::from_utf16_lossy(&words));
        }
    }
    Ok(out)
}

/// Extract `(versionCode, versionName)` from binary `AndroidManifest.xml` (AXML).
pub fn parse_axml_manifest_version(data: &[u8]) -> Result<(i32, String)> {
    let root_type = read_u16_le(data, 0).context("AndroidManifest.xml too short")?;
    let root_header = read_u16_le(data, 2).context("AndroidManifest.xml too short")? as usize;
    let root_size = read_u32_le(data, 4).context("AndroidManifest.xml too short")? as usize;
    if root_type != 0x0003 {
        bail!("unexpected AXML root type: {root_type:#x}");
    }
    let end = data.len().min(root_size);
    let mut pos = root_header;
    let mut strings: Vec<String> = Vec::new();
    let mut res_map: Vec<u32> = Vec::new();

    while pos + 8 <= end {
        let ctype = read_u16_le(data, pos).unwrap_or(0);
        let header_size = read_u16_le(data, pos + 2).unwrap_or(0) as usize;
        let chunk_size = read_u32_le(data, pos + 4).unwrap_or(0) as usize;
        if chunk_size < 8 || pos + chunk_size > data.len() {
            bail!("corrupt AXML chunk size at offset {pos}");
        }
        let chunk = &data[pos..pos + chunk_size];
        match ctype {
            RES_STRING_POOL_TYPE => {
                strings = parse_string_pool(chunk)?;
            }
            RES_XML_RESOURCE_MAP_TYPE => {
                res_map.clear();
                let mut rpos = header_size;
                while rpos + 4 <= chunk.len() {
                    if let Some(id) = read_u32_le(chunk, rpos) {
                        res_map.push(id);
                    }
                    rpos += 4;
                }
            }
            RES_XML_START_ELEMENT_TYPE if chunk.len() >= 36 => {
                let name_idx = read_u32_le(chunk, 20).unwrap_or(u32::MAX) as usize;
                let elem_name = strings.get(name_idx).map(String::as_str).unwrap_or("");
                if elem_name == "manifest" {
                    let attr_start = read_u16_le(chunk, 24).unwrap_or(0) as usize;
                    let attr_size = read_u16_le(chunk, 26).unwrap_or(0) as usize;
                    let attr_count = read_u16_le(chunk, 28).unwrap_or(0) as usize;
                    let base = 16 + attr_start;
                    let mut vc: Option<i32> = None;
                    let mut vn: Option<String> = None;
                    for i in 0..attr_count {
                        let apos = base.saturating_add(i.saturating_mul(attr_size));
                        if apos + 20 > chunk.len() {
                            break;
                        }
                        let aname_idx = read_u32_le(chunk, apos + 4).unwrap_or(u32::MAX) as usize;
                        let raw_val_idx = read_u32_le(chunk, apos + 8).unwrap_or(u32::MAX);
                        let data_type = chunk[apos + 15];
                        let val_data = read_u32_le(chunk, apos + 16).unwrap_or(0);
                        let aname = strings.get(aname_idx).map(String::as_str).unwrap_or("");
                        let res_id = res_map.get(aname_idx).copied().unwrap_or(0);
                        if res_id == ATTR_VERSION_CODE || aname == "versionCode" {
                            if data_type == TYPE_INT_DEC || data_type == TYPE_INT_HEX {
                                vc = Some(val_data as i32);
                            } else if data_type == TYPE_STRING
                                && let Some(s) = strings.get(val_data as usize)
                            {
                                vc = s.parse::<i32>().ok();
                            }
                        } else if res_id == ATTR_VERSION_NAME || aname == "versionName" {
                            if data_type == TYPE_STRING
                                && let Some(s) = strings.get(val_data as usize)
                            {
                                vn = Some(s.trim().to_owned());
                            } else if raw_val_idx != u32::MAX
                                && let Some(s) = strings.get(raw_val_idx as usize)
                            {
                                vn = Some(s.trim().to_owned());
                            }
                        }
                    }
                    let (Some(code), Some(name)) = (vc, vn.filter(|s| !s.is_empty())) else {
                        bail!("missing versionCode/versionName in AndroidManifest.xml");
                    };
                    return Ok((code, name));
                }
            }
            _ => {}
        }
        pos += chunk_size;
    }
    bail!("manifest element not found in AndroidManifest.xml")
}

/// Read `(versionCode, versionName)` directly from an `.apk` archive.
pub fn read_apk_version(apk_path: &Path) -> Result<(i32, String)> {
    let file =
        File::open(apk_path).with_context(|| format!("failed to open {}", apk_path.display()))?;
    let mut zip = zip::ZipArchive::new(file)
        .with_context(|| format!("{} is not a valid APK/ZIP archive", apk_path.display()))?;
    let mut manifest = zip
        .by_name("AndroidManifest.xml")
        .context("AndroidManifest.xml missing inside APK")?;
    let mut buf = Vec::new();
    manifest.read_to_end(&mut buf)?;
    parse_axml_manifest_version(&buf)
}

/// Select the highest SemVer non-draft release matching `channel` (`"stable"` | `"beta"`).
pub fn select_best_release<'a>(releases: &'a [GhRelease], channel: &str) -> Option<&'a GhRelease> {
    let allow_pre = channel == "beta";
    let mut best: Option<(SemVer, &'a GhRelease)> = None;
    for rel in releases {
        if rel.draft {
            continue;
        }
        let Some(ver) = SemVer::parse(&rel.tag_name) else {
            continue;
        };
        if (rel.prerelease || ver.is_prerelease()) && !allow_pre {
            continue;
        }
        if best.as_ref().is_none_or(|(b, _)| ver > *b) {
            best = Some((ver, rel));
        }
    }
    best.map(|(_, r)| r)
}

/// Update or append `key=value` in a dotenv file while preserving all other lines and `0600` mode.
pub fn upsert_dotenv_key(path: &Path, key: &str, value: &str) -> Result<()> {
    let existing = if path.is_file() {
        fs::read_to_string(path)?
    } else {
        String::new()
    };
    let prefix = format!("{key}=");
    let mut found = false;
    let mut lines: Vec<String> = existing
        .lines()
        .map(|ln| {
            if ln.trim_start().starts_with(&prefix) {
                found = true;
                format!("{key}={value}")
            } else {
                ln.to_owned()
            }
        })
        .collect();
    if !found {
        lines.push(format!("{key}={value}"));
    }
    let out = lines.join("\n") + "\n";
    write_file_atomic(path, &out, true)
}

fn github_client(token: Option<&str>) -> Result<reqwest::Client> {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::ACCEPT,
        reqwest::header::HeaderValue::from_static("application/vnd.github+json"),
    );
    if let Some(tok) = token.map(str::trim).filter(|s| !s.is_empty()) {
        let hv = reqwest::header::HeaderValue::from_str(&format!("Bearer {tok}"))
            .context("invalid GitHub token header characters")?;
        headers.insert(reqwest::header::AUTHORIZATION, hv);
    }
    reqwest::Client::builder()
        .user_agent("kwhale-cli/3")
        .default_headers(headers)
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(60))
        .build()
        .context("failed to build HTTP client")
}

async fn fetch_releases(
    client: &reqwest::Client,
    repo: &str,
    per_page: usize,
) -> Result<Vec<GhRelease>> {
    let url = format!("https://api.github.com/repos/{repo}/releases?per_page={per_page}");
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| anyhow::anyhow!("GitHub API request failed: {}", e.without_url()))?;
    if !resp.status().is_success() {
        bail!("GitHub API HTTP {} for {repo}", resp.status());
    }
    resp.json::<Vec<GhRelease>>()
        .await
        .context("failed to decode GitHub Releases JSON")
}

async fn fetch_release_by_tag(
    client: &reqwest::Client,
    repo: &str,
    tag: &str,
) -> Result<GhRelease> {
    let url = format!("https://api.github.com/repos/{repo}/releases/tags/{tag}");
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| anyhow::anyhow!("GitHub API request failed: {}", e.without_url()))?;
    if !resp.status().is_success() {
        bail!(
            "GitHub release '{tag}' not found in {repo} (HTTP {})",
            resp.status()
        );
    }
    resp.json::<GhRelease>()
        .await
        .context("failed to decode GitHub Release JSON")
}

fn read_dotenv_file(path: &Path) -> std::collections::BTreeMap<String, String> {
    fs::read_to_string(path)
        .map(|s| parse_dotenv(&s))
        .unwrap_or_default()
}

fn resolve_github_token(project_dir: &Path, env_name: &str) -> Option<String> {
    if let Ok(val) = std::env::var(env_name)
        && !val.trim().is_empty()
    {
        return Some(val);
    }
    let map = read_dotenv_file(&project_dir.join(".env"));
    if let Some(val) = map.get(env_name)
        && !val.trim().is_empty()
    {
        return Some(val.clone());
    }
    None
}

fn pick_apk_asset(rel: &GhRelease) -> Option<&GhAsset> {
    let apks: Vec<&GhAsset> = rel
        .assets
        .iter()
        .filter(|a| a.name.to_ascii_lowercase().ends_with(".apk"))
        .collect();
    if let Some(preferred) = apks
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("app-release.apk"))
    {
        return Some(*preferred);
    }
    apks.into_iter().next()
}

fn atomic_write_bytes(dest: &Path, bytes: &[u8], mode: u32) -> Result<()> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let tmp = parent.join(format!(
        ".{}.{}.tmp",
        dest.file_name().and_then(|s| s.to_str()).unwrap_or("file"),
        std::process::id()
    ));
    {
        let mut fh = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp)?;
        fh.write_all(bytes)?;
        fh.sync_all()?;
    }
    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(mode));
    fs::rename(&tmp, dest)?;
    Ok(())
}

fn atomic_copy_file(src: &Path, dest: &Path, mode: u32) -> Result<()> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let tmp = parent.join(format!(
        ".{}.{}.tmp",
        dest.file_name().and_then(|s| s.to_str()).unwrap_or("file"),
        std::process::id()
    ));
    fs::copy(src, &tmp)?;
    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(mode));
    fs::rename(&tmp, dest)?;
    Ok(())
}

fn safe_ver_filename(vn: &str) -> String {
    let s: String = vn
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '+' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "unknown".to_owned()
    } else {
        s
    }
}

async fn update_apk(
    project_dir: &Path,
    cfg: &KwhaleConfig,
    client: &reqwest::Client,
    opts: &UpdateOptions,
) -> Result<()> {
    let inbox = project_dir
        .join(&cfg.project.data_dir)
        .join("app-releases")
        .join("inbox");
    let client_json = inbox.join("client.json");
    let existing: Option<InboxMeta> = fs::read_to_string(&client_json)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok());
    let existing_vc = existing.as_ref().map(|m| m.version_code).unwrap_or(0);
    let existing_vn = existing
        .as_ref()
        .map(|m| m.version_name.as_str())
        .unwrap_or("none");

    let releases = fetch_releases(client, &cfg.updates.apk_repo, 10).await?;
    let Some(rel) = select_best_release(&releases, &cfg.updates.apk_channel) else {
        println!(
            "• APK ({}): no matching release for channel '{}'.",
            cfg.updates.apk_repo, cfg.updates.apk_channel
        );
        return Ok(());
    };
    let Some(asset) = pick_apk_asset(rel) else {
        println!(
            "• APK ({}): release {} has no .apk asset.",
            cfg.updates.apk_repo, rel.tag_name
        );
        return Ok(());
    };

    let expected_sha = asset
        .digest
        .as_deref()
        .and_then(|d| d.strip_prefix("sha256:"))
        .map(|s| s.to_ascii_lowercase());

    if let Some(meta) = &existing
        && meta.source_tag.as_deref() == Some(rel.tag_name.as_str())
        && expected_sha.is_some()
        && meta.sha256.as_deref().map(str::to_ascii_lowercase) == expected_sha
    {
        println!(
            "• APK up-to-date: {} (versionCode={existing_vc}).",
            rel.tag_name
        );
        return Ok(());
    }

    if opts.check_only {
        println!(
            "• APK: installed={existing_vn} (vc={existing_vc}), latest={} (asset={})",
            rel.tag_name, asset.name
        );
        return Ok(());
    }

    fs::create_dir_all(&inbox)?;
    let tmp_apk = inbox.join(format!(".apk-dl-{}.tmp", std::process::id()));
    let download_res: Result<(String, i32, String)> = async {
        let resp = client
            .get(&asset.browser_download_url)
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("APK download failed: {}", e.without_url()))?;
        if !resp.status().is_success() {
            bail!("APK download HTTP {}", resp.status());
        }
        let mut fh = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp_apk)?;
        let mut hasher = Sha256::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let bytes =
                chunk.map_err(|e| anyhow::anyhow!("APK stream error: {}", e.without_url()))?;
            hasher.update(&bytes);
            fh.write_all(&bytes)?;
        }
        fh.sync_all()?;
        drop(fh);
        let actual_sha = hex::encode(hasher.finalize());
        if let Some(exp) = &expected_sha
            && actual_sha != *exp
        {
            bail!("APK SHA-256 mismatch: expected {exp}, got {actual_sha}");
        }
        let (vc, vn) = read_apk_version(&tmp_apk)?;
        Ok((actual_sha, vc, vn))
    }
    .await;

    let (actual_sha, vc, vn) = match download_res {
        Ok(v) => v,
        Err(err) => {
            let _ = fs::remove_file(&tmp_apk);
            return Err(err);
        }
    };

    if existing_vc >= vc {
        let _ = fs::remove_file(&tmp_apk);
        println!(
            "• APK up-to-date: local versionCode={existing_vc} ({existing_vn}) >= {} versionCode={vc} ({vn}); skipping.",
            rel.tag_name
        );
        return Ok(());
    }

    let safe_vn = safe_ver_filename(&vn);
    let ver_apk = format!("client-{safe_vn}.apk");
    let ver_json = format!("client-{safe_vn}.json");
    let notes: String = rel
        .body
        .as_deref()
        .unwrap_or("")
        .trim()
        .chars()
        .take(4000)
        .collect();
    let meta = InboxMeta {
        version_code: vc,
        version_name: vn.clone(),
        notes,
        file: ver_apk.clone(),
        sha256: Some(actual_sha),
        source_tag: Some(rel.tag_name.clone()),
    };
    let meta_bytes = format!("{}\n", serde_json::to_string_pretty(&meta)?).into_bytes();

    let _ = fs::set_permissions(&tmp_apk, fs::Permissions::from_mode(0o644));
    fs::rename(&tmp_apk, inbox.join(&ver_apk))?;
    atomic_write_bytes(&inbox.join(&ver_json), &meta_bytes, 0o644)?;
    atomic_copy_file(&inbox.join(&ver_apk), &inbox.join("client.apk"), 0o644)?;
    atomic_write_bytes(&client_json, &meta_bytes, 0o644)?;
    println!("▸ Staged APK {} ({vn}, versionCode={vc})", rel.tag_name);
    Ok(())
}

fn read_installed_server_version(project_dir: &Path, cfg: &KwhaleConfig) -> String {
    let ver_file = project_dir
        .join(&cfg.project.data_dir)
        .join(".server-version");
    if let Ok(text) = fs::read_to_string(&ver_file) {
        let s = text.trim();
        if !s.is_empty() {
            return s.to_owned();
        }
    }
    if let Ok(out) = Command::new("git")
        .args(["describe", "--tags", "--exact-match"])
        .current_dir(project_dir)
        .output()
        && out.status.success()
    {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !s.is_empty() {
            return s;
        }
    }
    let map = read_dotenv_file(&project_dir.join(".env"));
    if let Some(tag) = map.get("KWHALE_IMAGE_TAG")
        && !tag.trim().is_empty()
    {
        return tag.trim().to_owned();
    }
    cfg.updates.image_tag.clone()
}

fn save_installed_server_version(project_dir: &Path, cfg: &KwhaleConfig, tag: &str) -> Result<()> {
    let data_dir = project_dir.join(&cfg.project.data_dir);
    fs::create_dir_all(&data_dir)?;
    write_file_atomic(
        &data_dir.join(".server-version"),
        &format!("{tag}\n"),
        false,
    )
}

fn tag_prev_if_exists(src: &str, dst: &str) {
    let ok = Command::new("docker")
        .args(["image", "inspect", src])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if ok {
        let _ = Command::new("docker").args(["tag", src, dst]).status();
    }
}

fn restore_prev_if_exists(prev: &str, dst: &str) {
    let ok = Command::new("docker")
        .args(["image", "inspect", prev])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if ok {
        let _ = Command::new("docker").args(["tag", prev, dst]).status();
    }
}

fn active_profiles(cfg: &KwhaleConfig) -> Vec<&'static str> {
    if cfg.replacement.enabled {
        vec!["--profile", "replacement"]
    } else {
        Vec::new()
    }
}

async fn update_server(
    project_dir: &Path,
    cfg: &KwhaleConfig,
    client: &reqwest::Client,
    opts: &UpdateOptions,
) -> Result<()> {
    let channel = opts
        .channel_override
        .as_deref()
        .unwrap_or(cfg.updates.channel.as_str());
    let mode = opts
        .mode_override
        .as_deref()
        .unwrap_or(cfg.updates.mode.as_str());
    if !matches!(channel, "stable" | "beta") {
        bail!("invalid --channel '{channel}' (expected 'stable' or 'beta')");
    }
    if !matches!(mode, "image" | "source") {
        bail!("invalid --mode '{mode}' (expected 'image' or 'source')");
    }

    let current_raw = read_installed_server_version(project_dir, cfg);
    let target_rel = if let Some(pin) = &opts.version_pin {
        fetch_release_by_tag(client, &cfg.updates.server_repo, pin).await?
    } else {
        let releases = fetch_releases(client, &cfg.updates.server_repo, 20).await?;
        match select_best_release(&releases, channel) {
            Some(r) => r.clone(),
            None => {
                println!(
                    "• Server ({}): no matching release for channel '{channel}'.",
                    cfg.updates.server_repo
                );
                return Ok(());
            }
        }
    };

    let target_tag = target_rel.tag_name.clone();
    let cur_ver = SemVer::parse(&current_raw);
    let tgt_ver = SemVer::parse(&target_tag);

    let is_up_to_date = if opts.version_pin.is_some() {
        current_raw == target_tag
    } else if let (Some(c), Some(t)) = (&cur_ver, &tgt_ver) {
        t <= c
    } else {
        current_raw == target_tag
    };

    if is_up_to_date {
        println!(
            "• Server up-to-date: installed={current_raw}, latest={target_tag} (channel={channel})."
        );
        return Ok(());
    }

    if opts.check_only {
        println!(
            "• Server update available: {current_raw} -> {target_tag} (repo={}, channel={channel}, mode={mode})",
            cfg.updates.server_repo
        );
        return Ok(());
    }

    if !opts.no_backup && project_dir.join(".env").is_file() {
        crate::dr::cmd_backup(project_dir, None)?;
    }

    let compose = ComposeCmd::detect(project_dir, Some(cfg))?;
    let profiles = active_profiles(cfg);
    let api_base = api_base_url(Some(cfg));

    if mode == "image" {
        let env_path = project_dir.join(".env");
        let prev_tag = read_dotenv_file(&env_path)
            .get("KWHALE_IMAGE_TAG")
            .cloned()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| cfg.updates.image_tag.clone());

        println!(
            "▸ Pulling GHCR images for {target_tag} (from {})...",
            cfg.updates.image_registry
        );
        upsert_dotenv_key(&env_path, "KWHALE_IMAGE_TAG", &target_tag)?;
        let mut pull_args: Vec<&str> = profiles.clone();
        pull_args.push("pull");
        if let Err(err) = compose.run_checked(&pull_args) {
            let _ = upsert_dotenv_key(&env_path, "KWHALE_IMAGE_TAG", &prev_tag);
            return Err(err);
        }

        let mut up_args: Vec<&str> = profiles.clone();
        up_args.extend(["up", "-d", "--no-build"]);
        if let Err(err) = compose.run_checked(&up_args) {
            let _ = upsert_dotenv_key(&env_path, "KWHALE_IMAGE_TAG", &prev_tag);
            let _ = compose.run_checked(&up_args);
            return Err(err);
        }

        if let Err(err) = wait_healthy(&api_base, 45).await {
            eprintln!(
                "✗ Healthcheck failed after switching to {target_tag}; rolling back to {prev_tag}..."
            );
            let _ = upsert_dotenv_key(&env_path, "KWHALE_IMAGE_TAG", &prev_tag);
            let _ = compose.run_checked(&up_args);
            return Err(err);
        }
    } else {
        let env_map = read_dotenv_file(&project_dir.join(".env"));
        let api_img = env_map
            .get("KWHALE_SERVER_IMAGE")
            .map(String::as_str)
            .unwrap_or("kwhale-server-rust:latest");
        let dsp_img = env_map
            .get("KWHALE_DSP_IMAGE")
            .map(String::as_str)
            .unwrap_or("kwhale-dsp:latest");
        let repl_img = env_map
            .get("KWHALE_REPLACEMENT_IMAGE")
            .map(String::as_str)
            .unwrap_or("kwhale-replacement-rust:latest");
        tag_prev_if_exists(api_img, "kwhale-server-rs:prev");
        tag_prev_if_exists(dsp_img, "kwhale-dsp:prev");
        tag_prev_if_exists(repl_img, "kwhale-replacement-rs:prev");

        let fetch_st = Command::new("git")
            .args(["fetch", "--tags", "origin"])
            .current_dir(project_dir)
            .status()
            .context("git fetch --tags origin failed")?;
        if !fetch_st.success() {
            bail!("git fetch --tags origin failed");
        }
        let co_st = Command::new("git")
            .args(["checkout", "--detach", &format!("refs/tags/{target_tag}")])
            .current_dir(project_dir)
            .status()
            .with_context(|| format!("failed to checkout tag {target_tag}"))?;
        if !co_st.success() {
            bail!("git checkout refs/tags/{target_tag} failed");
        }

        if !opts.no_build {
            let mut build_args: Vec<&str> = profiles.clone();
            build_args.push("build");
            compose.run_checked(&build_args)?;
        }
        let mut up_args: Vec<&str> = profiles.clone();
        up_args.extend(["up", "-d", "--no-build"]);
        compose.run_checked(&up_args)?;
        if let Err(err) = wait_healthy(&api_base, 45).await {
            eprintln!("✗ Healthcheck failed after building {target_tag}; rolling back to :prev...");
            restore_prev_if_exists("kwhale-server-rs:prev", api_img);
            restore_prev_if_exists("kwhale-dsp:prev", dsp_img);
            restore_prev_if_exists("kwhale-replacement-rs:prev", repl_img);
            let _ = compose.run_checked(&up_args);
            return Err(err);
        }
    }

    save_installed_server_version(project_dir, cfg, &target_tag)?;
    let cfg_path: PathBuf = project_dir.join(DEFAULT_CONFIG_FILE);
    if cfg_path.is_file() {
        let mut updated = cfg.clone();
        updated.updates.image_tag = target_tag.clone();
        let _ = updated.save_0600(&cfg_path);
    }
    println!("▸ Server updated: {current_raw} -> {target_tag}");
    Ok(())
}

/// Check or apply versioned updates for KWhale server and/or Android APK.
pub async fn cmd_update_versioned(project_dir: &Path, opts: &UpdateOptions) -> Result<()> {
    if !matches!(opts.only.as_str(), "all" | "server" | "apk") {
        bail!("invalid --only='{}' (expected all|server|apk)", opts.only);
    }
    let cfg = load_optional_cfg(project_dir).unwrap_or_default();
    let token = resolve_github_token(project_dir, &cfg.updates.github_token_env);
    let client = github_client(token.as_deref())?;

    if matches!(opts.only.as_str(), "all" | "apk")
        && cfg.updates.apk_enabled
        && let Err(err) = update_apk(project_dir, &cfg, &client, opts).await
    {
        if opts.only == "apk" {
            return Err(err);
        }
        eprintln!("! APK update check failed (continuing server check): {err}");
    }
    if matches!(opts.only.as_str(), "all" | "server") {
        update_server(project_dir, &cfg, &client, opts).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_ordering_and_channel_filter() {
        let v_b1 = SemVer::parse("v3.0.0-beta.1").unwrap();
        let v_b2 = SemVer::parse("v3.0.0-beta.2").unwrap();
        let v_b10 = SemVer::parse("v3.0.0-beta.10").unwrap();
        let v_rel = SemVer::parse("v3.0.0").unwrap();
        let v_next = SemVer::parse("3.0.1").unwrap();
        assert!(v_b1 < v_b2);
        assert!(v_b2 < v_b10);
        assert!(v_b10 < v_rel);
        assert!(v_rel < v_next);
        assert!(v_b1.is_prerelease());
        assert!(!v_rel.is_prerelease());

        let releases = vec![
            GhRelease {
                tag_name: "v3.0.0-beta.2".to_owned(),
                draft: false,
                prerelease: true,
                body: None,
                assets: vec![],
            },
            GhRelease {
                tag_name: "v2.9.0".to_owned(),
                draft: false,
                prerelease: false,
                body: None,
                assets: vec![],
            },
            GhRelease {
                tag_name: "v9.9.9".to_owned(),
                draft: true,
                prerelease: false,
                body: None,
                assets: vec![],
            },
        ];
        assert_eq!(
            select_best_release(&releases, "stable").map(|r| r.tag_name.as_str()),
            Some("v2.9.0")
        );
        assert_eq!(
            select_best_release(&releases, "beta").map(|r| r.tag_name.as_str()),
            Some("v3.0.0-beta.2")
        );
    }

    #[test]
    fn parses_synthetic_axml_manifest_utf8() {
        let strings = ["versionCode", "versionName", "manifest", "0.2.5"];
        let mut sdata = Vec::new();
        let mut offs = Vec::new();
        for s in strings {
            offs.push(sdata.len() as u32);
            sdata.push(s.len() as u8);
            sdata.push(s.len() as u8);
            sdata.extend_from_slice(s.as_bytes());
            sdata.push(0);
        }
        while sdata.len() % 4 != 0 {
            sdata.push(0);
        }
        let header_size: u16 = 28;
        let strings_start = header_size as u32 + (strings.len() * 4) as u32;
        let pool_size = strings_start + sdata.len() as u32;
        let mut pool = Vec::new();
        pool.extend_from_slice(&RES_STRING_POOL_TYPE.to_le_bytes());
        pool.extend_from_slice(&header_size.to_le_bytes());
        pool.extend_from_slice(&pool_size.to_le_bytes());
        pool.extend_from_slice(&(strings.len() as u32).to_le_bytes());
        pool.extend_from_slice(&0u32.to_le_bytes());
        pool.extend_from_slice(&(1u32 << 8).to_le_bytes()); // UTF-8
        pool.extend_from_slice(&strings_start.to_le_bytes());
        pool.extend_from_slice(&0u32.to_le_bytes());
        for off in offs {
            pool.extend_from_slice(&off.to_le_bytes());
        }
        pool.extend_from_slice(&sdata);

        let mut rmap = Vec::new();
        rmap.extend_from_slice(&RES_XML_RESOURCE_MAP_TYPE.to_le_bytes());
        rmap.extend_from_slice(&8u16.to_le_bytes());
        rmap.extend_from_slice(&16u32.to_le_bytes());
        rmap.extend_from_slice(&ATTR_VERSION_CODE.to_le_bytes());
        rmap.extend_from_slice(&ATTR_VERSION_NAME.to_le_bytes());

        let mut elem = Vec::new();
        let elem_size: u32 = 36 + 40;
        elem.extend_from_slice(&RES_XML_START_ELEMENT_TYPE.to_le_bytes());
        elem.extend_from_slice(&16u16.to_le_bytes());
        elem.extend_from_slice(&elem_size.to_le_bytes());
        elem.extend_from_slice(&1u32.to_le_bytes()); // line
        elem.extend_from_slice(&u32::MAX.to_le_bytes()); // comment
        elem.extend_from_slice(&u32::MAX.to_le_bytes()); // ns
        elem.extend_from_slice(&2u32.to_le_bytes()); // "manifest"
        elem.extend_from_slice(&20u16.to_le_bytes()); // attr_start
        elem.extend_from_slice(&20u16.to_le_bytes()); // attr_size
        elem.extend_from_slice(&2u16.to_le_bytes()); // attr_count
        elem.extend_from_slice(&[0u8; 6]); // id/class/style
        // attr 0: versionCode = 45
        elem.extend_from_slice(&u32::MAX.to_le_bytes());
        elem.extend_from_slice(&0u32.to_le_bytes());
        elem.extend_from_slice(&u32::MAX.to_le_bytes());
        elem.extend_from_slice(&8u16.to_le_bytes());
        elem.push(0);
        elem.push(TYPE_INT_DEC);
        elem.extend_from_slice(&45u32.to_le_bytes());
        // attr 1: versionName = "0.2.5" (index 3)
        elem.extend_from_slice(&u32::MAX.to_le_bytes());
        elem.extend_from_slice(&1u32.to_le_bytes());
        elem.extend_from_slice(&3u32.to_le_bytes());
        elem.extend_from_slice(&8u16.to_le_bytes());
        elem.push(0);
        elem.push(TYPE_STRING);
        elem.extend_from_slice(&3u32.to_le_bytes());

        let total = (8 + pool.len() + rmap.len() + elem.len()) as u32;
        let mut doc = Vec::new();
        doc.extend_from_slice(&0x0003u16.to_le_bytes());
        doc.extend_from_slice(&8u16.to_le_bytes());
        doc.extend_from_slice(&total.to_le_bytes());
        doc.extend_from_slice(&pool);
        doc.extend_from_slice(&rmap);
        doc.extend_from_slice(&elem);

        assert_eq!(
            parse_axml_manifest_version(&doc).unwrap(),
            (45, "0.2.5".to_owned())
        );
    }

    #[test]
    fn upsert_dotenv_preserves_other_keys_and_0600() {
        let dir = std::env::temp_dir().join(format!("kwhale_upd_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join(".env");
        write_file_atomic(&p, "JWT_SECRET=abc\nKWHALE_IMAGE_TAG=v3.0.0-beta.1\n", true).unwrap();
        upsert_dotenv_key(&p, "KWHALE_IMAGE_TAG", "v3.0.0").unwrap();
        let txt = fs::read_to_string(&p).unwrap();
        assert!(txt.contains("JWT_SECRET=abc\n"));
        assert!(txt.contains("KWHALE_IMAGE_TAG=v3.0.0\n"));
        let mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let _ = fs::remove_dir_all(&dir);
    }
}
