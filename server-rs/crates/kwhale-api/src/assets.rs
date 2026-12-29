//! Embedded static assets (`static/`) with safe atomic `WEBUI_DIR` overlay & `vk-helper-ext` packager.

use std::fs;
use std::io::{Cursor, Write as _};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rust_embed::RustEmbed;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

#[derive(RustEmbed)]
#[folder = "static/"]
pub struct StaticAssets;

const DEFAULT_PLATFORM_SVG: &str = r#"<svg viewBox="0 0 144 144" aria-hidden="true"><rect width="144" height="144" rx="41" fill="currentColor" fill-opacity="0.12"/><path d="M72 34v52.7a18 18 0 1 0 9 15.6V52h18V34H72z" fill="currentColor"/></svg>"#;

fn clean_rel_path(raw: &str) -> Option<&str> {
    let clean = raw.trim_start_matches('/');
    if clean.is_empty()
        || clean.contains("..")
        || clean.contains('\\')
        || clean.contains('\0')
        || clean.split('/').any(|s| s.is_empty() || s == ".")
    {
        return None;
    }
    Some(clean)
}

fn overlay_root(webui_dir: &Path) -> Option<PathBuf> {
    let current = webui_dir.join("current");
    let candidate = if current.exists() {
        current
    } else {
        webui_dir.to_path_buf()
    };
    fs::canonicalize(candidate).ok()
}

/// Safely read a relative asset path from `WEBUI_DIR/current/<rel>` (or `WEBUI_DIR/<rel>`).
/// Returns `None` if `webui_dir` is unset, the path escapes the canonical root, or the file is absent.
pub fn read_override(webui_dir: Option<&Path>, rel: &str) -> Option<Vec<u8>> {
    let dir = webui_dir?;
    let clean = clean_rel_path(rel)?;
    let root = overlay_root(dir)?;
    let full = fs::canonicalize(root.join(clean)).ok()?;
    if !full.starts_with(&root) || !full.is_file() {
        return None;
    }
    fs::read(full).ok()
}

fn get_asset_bytes(webui_dir: Option<&Path>, key: &str) -> Option<Vec<u8>> {
    if let Some(bytes) = read_override(webui_dir, key) {
        return Some(bytes);
    }
    StaticAssets::get(key).map(|f| f.data.into_owned())
}

fn mime_for_share_ext(path: &str) -> Option<&'static str> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".js") {
        Some("application/javascript; charset=utf-8")
    } else if lower.ends_with(".css") {
        Some("text/css; charset=utf-8")
    } else if lower.ends_with(".svg") {
        Some("image/svg+xml; charset=utf-8")
    } else if lower.ends_with(".png") {
        Some("image/png")
    } else if lower.ends_with(".woff2") {
        Some("font/woff2")
    } else {
        None
    }
}

/// Serve a safe allowlisted asset from `share/{asset_path}` checking `WEBUI_DIR` first.
pub fn get_share_asset_with_dir(
    webui_dir: Option<&Path>,
    asset_path: &str,
) -> Option<(Vec<u8>, &'static str)> {
    let clean = clean_rel_path(asset_path)?;
    let mime = mime_for_share_ext(clean)?;
    let key = format!("share/{clean}");
    let data = get_asset_bytes(webui_dir, &key)?;
    Some((data, mime))
}

/// Serve a safe allowlisted embedded asset from `share/{asset_path}`.
pub fn get_share_asset(asset_path: &str) -> Option<(Vec<u8>, &'static str)> {
    get_share_asset_with_dir(None, asset_path)
}

/// Load a brand icon SVG from `share/icons/{platform}.svg`, falling back to a neutral note icon.
pub fn load_platform_svg_with_dir(webui_dir: Option<&Path>, platform: &str) -> String {
    let valid = !platform.is_empty()
        && platform.len() <= 32
        && platform
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-');
    if !valid {
        return DEFAULT_PLATFORM_SVG.to_owned();
    }
    let key = format!("share/icons/{platform}.svg");
    let Some(bytes) = get_asset_bytes(webui_dir, &key) else {
        return DEFAULT_PLATFORM_SVG.to_owned();
    };
    let mut raw = String::from_utf8_lossy(&bytes).trim().to_owned();
    if let Some(start) = raw.find("<?xml")
        && let Some(end) = raw[start..].find("?>")
    {
        raw.replace_range(start..start + end + 2, "");
        raw = raw.trim().to_owned();
    }
    if let Some(pos) = raw.find("<svg") {
        let mut out = String::with_capacity(raw.len() + 48);
        out.push_str(&raw[..pos + 4]);
        out.push_str(r#" class="dest-icon-svg" aria-hidden="true""#);
        out.push_str(&raw[pos + 4..]);
        out
    } else {
        DEFAULT_PLATFORM_SVG.to_owned()
    }
}

/// Load a brand icon SVG from embedded `share/icons/{platform}.svg`.
pub fn load_platform_svg(platform: &str) -> String {
    load_platform_svg_with_dir(None, platform)
}

/// Return bytes of `share/kwhale-logo.png` checking `WEBUI_DIR` first.
pub fn kwhale_logo_png_with_dir(webui_dir: Option<&Path>) -> Option<Vec<u8>> {
    if let Some(bytes) = read_override(webui_dir, "share/kwhale-logo.png") {
        return Some(bytes);
    }
    kwhale_logo_png().map(|b| b.to_vec())
}

/// Return cached bytes of embedded `share/kwhale-logo.png` for OG cards.
pub fn kwhale_logo_png() -> Option<&'static [u8]> {
    static LOGO: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    LOGO.get_or_init(|| StaticAssets::get("share/kwhale-logo.png").map(|f| f.data.into_owned()))
        .as_deref()
}

/// Return `admin.html` source checking `WEBUI_DIR` first, falling back to embedded asset.
pub fn admin_html_with_dir(webui_dir: Option<&Path>) -> Option<String> {
    get_asset_bytes(webui_dir, "admin.html").map(|b| String::from_utf8_lossy(&b).into_owned())
}

/// Return embedded `admin.html` source.
pub fn admin_html() -> Option<String> {
    admin_html_with_dir(None)
}

/// Package `vk-helper-ext/` into a ZIP (`kwhale-vk-sync/` prefix) or root-level Firefox XPI,
/// allowing file-level overrides from `WEBUI_DIR`.
pub fn build_vk_extension_archive_with_dir(
    webui_dir: Option<&Path>,
    is_xpi: bool,
) -> Result<Vec<u8>, String> {
    let mut names: Vec<String> = StaticAssets::iter()
        .filter(|name| name.starts_with("vk-helper-ext/"))
        .map(|s| s.into_owned())
        .collect();
    if let Some(dir) = webui_dir
        && let Some(root) = overlay_root(dir)
        && let Ok(rd) = fs::read_dir(root.join("vk-helper-ext"))
    {
        for entry in rd.flatten() {
            if let Ok(ft) = entry.file_type()
                && ft.is_file()
                && let Some(name) = entry.file_name().to_str()
            {
                let key = format!("vk-helper-ext/{name}");
                if !names.contains(&key) {
                    names.push(key);
                }
            }
        }
    }
    names.sort();
    if names.is_empty() {
        return Err("VK helper extension files not found".to_owned());
    }
    let prefix = if is_xpi { "" } else { "kwhale-vk-sync/" };
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = ZipWriter::new(&mut cursor);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for key in names {
            let Some(file_name) = key.strip_prefix("vk-helper-ext/") else {
                continue;
            };
            if file_name.is_empty() || file_name.contains('/') {
                continue;
            }
            let Some(data) = get_asset_bytes(webui_dir, &key) else {
                continue;
            };
            writer
                .start_file(format!("{prefix}{file_name}"), opts)
                .map_err(|e| format!("zip start_file failed: {e}"))?;
            writer
                .write_all(&data)
                .map_err(|e| format!("zip write failed: {e}"))?;
        }
        writer
            .finish()
            .map_err(|e| format!("zip finish failed: {e}"))?;
    }
    Ok(cursor.into_inner())
}

/// Package embedded `vk-helper-ext/` into a ZIP or Firefox XPI.
pub fn build_vk_extension_archive(is_xpi: bool) -> Result<Vec<u8>, String> {
    build_vk_extension_archive_with_dir(None, is_xpi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    use zip::ZipArchive;

    #[test]
    fn embeds_static_assets_and_packages_vk_archives() {
        assert!(admin_html().is_some());
        assert!(kwhale_logo_png().is_some());
        assert!(get_share_asset("m3-share.js").is_some());
        assert!(get_share_asset("../admin.html").is_none());
        assert!(load_platform_svg("yandex").contains("dest-icon-svg"));
        assert!(load_platform_svg("../bad").contains("<svg"));

        let zip_bytes = build_vk_extension_archive(false).unwrap();
        let mut z = ZipArchive::new(Cursor::new(zip_bytes)).unwrap();
        assert!(z.by_name("kwhale-vk-sync/manifest.json").is_ok());

        let xpi_bytes = build_vk_extension_archive(true).unwrap();
        let mut x = ZipArchive::new(Cursor::new(xpi_bytes)).unwrap();
        assert!(x.by_name("manifest.json").is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn atomic_symlink_swap_updates_webui_without_restart() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("kwhale-webui-swap-{nanos}"));
        let v1 = base.join("releases/v1");
        let v2 = base.join("releases/v2");
        fs::create_dir_all(v1.join("share")).unwrap();
        fs::create_dir_all(v2.join("share")).unwrap();
        fs::write(v1.join("admin.html"), "<html>v1</html>").unwrap();
        fs::write(v1.join("share/test.js"), "console.log('v1');").unwrap();
        fs::write(v2.join("admin.html"), "<html>v2</html>").unwrap();
        fs::write(v2.join("share/test.js"), "console.log('v2');").unwrap();

        let current = base.join("current");
        let tmp_link = base.join("current.next");
        std::os::unix::fs::symlink(&v1, &current).unwrap();
        assert_eq!(
            admin_html_with_dir(Some(&base)).as_deref(),
            Some("<html>v1</html>")
        );
        assert_eq!(
            get_share_asset_with_dir(Some(&base), "test.js").map(|(b, _)| b),
            Some(b"console.log('v1');".to_vec())
        );

        // Path traversal must be rejected.
        assert!(read_override(Some(&base), "../releases/v2/admin.html").is_none());
        assert!(get_share_asset_with_dir(Some(&base), "../admin.html").is_none());

        // Atomic symlink replacement.
        std::os::unix::fs::symlink(&v2, &tmp_link).unwrap();
        fs::rename(&tmp_link, &current).unwrap();
        assert_eq!(
            admin_html_with_dir(Some(&base)).as_deref(),
            Some("<html>v2</html>")
        );
        assert_eq!(
            get_share_asset_with_dir(Some(&base), "test.js").map(|(b, _)| b),
            Some(b"console.log('v2');".to_vec())
        );

        let _ = fs::remove_dir_all(&base);
    }
}
