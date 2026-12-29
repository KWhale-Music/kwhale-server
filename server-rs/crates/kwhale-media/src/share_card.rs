//! Material You 3 Monet palette extractor and pure-Rust `1200×630` OG share card renderer.

use std::io::Cursor;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use ab_glyph::{Font as _, FontArc, PxScale, ScaleFont as _};
use bytes::Bytes;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::imageops::{self, FilterType};
use image::{ColorType, DynamicImage, ImageEncoder as _, RgbImage, Rgba, RgbaImage};
use lru::LruCache;
use sha2::{Digest as _, Sha256};
use tiny_skia::{FillRule, Mask, Paint, PathBuilder, Pixmap, PixmapPaint, Stroke, Transform};

use crate::images::ImageService;

pub const CARD_W: u32 = 1200;
pub const CARD_H: u32 = 630;
const CARD_CACHE_MAX: usize = 64;
const PALETTE_CACHE_MAX: usize = 128;

const BOLD_FONT_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
    "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Bold.otf",
    "/usr/share/fonts/google-droid-sans-fonts/DroidSans-Bold.ttf",
];

const REG_FONT_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
    "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Regular.otf",
    "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
];

#[derive(Debug, Clone, Copy)]
pub struct PaletteSeed {
    pub hue_deg: f64,
    pub saturation: f64,
}

#[derive(Debug, Clone)]
pub struct MonetScheme {
    pub surface: [u8; 3],
    pub surface_low: [u8; 3],
    pub surface_container: [u8; 3],
    pub surface_high: [u8; 3],
    pub primary: [u8; 3],
    pub on_primary: [u8; 3],
    pub primary_container: [u8; 3],
    pub on_primary_container: [u8; 3],
    pub secondary: [u8; 3],
    pub secondary_container: [u8; 3],
    pub on_secondary_container: [u8; 3],
    pub on_surface: [u8; 3],
    pub on_surface_variant: [u8; 3],
    pub outline_variant: [u8; 3],
    pub css: Vec<(&'static str, String)>,
}

#[derive(Debug, Clone)]
pub struct MonetTokens {
    pub dark: MonetScheme,
    pub light: MonetScheme,
}

#[derive(Debug, Clone)]
pub struct ShareCardInput {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub subtitle: Option<String>,
    pub meta: Option<String>,
    pub image_id: String,
    pub updated_at: String,
    pub platform_labels: Vec<String>,
    pub origin: String,
}

fn load_system_font(bold: bool) -> Option<&'static FontArc> {
    static BOLD: OnceLock<Option<FontArc>> = OnceLock::new();
    static REG: OnceLock<Option<FontArc>> = OnceLock::new();
    let slot = if bold { &BOLD } else { &REG };
    let candidates = if bold {
        BOLD_FONT_CANDIDATES
    } else {
        REG_FONT_CANDIDATES
    };
    slot.get_or_init(|| {
        for p in candidates {
            let path = Path::new(p);
            if path.is_file()
                && let Ok(bytes) = std::fs::read(path)
                && let Ok(font) = FontArc::try_from_vec(bytes)
            {
                return Some(font);
            }
        }
        None
    })
    .as_ref()
}

pub fn fnv1a_hue(seed: &str) -> f64 {
    let mut h: u32 = 0x811C_9DC5;
    let src = if seed.is_empty() { "kwhale" } else { seed };
    for ch in src.chars() {
        h ^= ch as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    f64::from(h % 360)
}

fn hls_to_rgb_int(hue_deg: f64, lightness: f64, saturation: f64) -> [u8; 3] {
    let h = hue_deg.rem_euclid(360.0) / 360.0;
    let l = lightness.clamp(0.0, 1.0);
    let s = saturation.clamp(0.0, 1.0);
    if s == 0.0 {
        let v = (l * 255.0).round() as u8;
        return [v, v, v];
    }
    let m2 = if l <= 0.5 {
        l * (1.0 + s)
    } else {
        l + s - l * s
    };
    let m1 = 2.0 * l - m2;
    let chan = |offset: f64| -> u8 {
        let mut t = (h + offset).rem_euclid(1.0);
        let val = if t < 1.0 / 6.0 {
            m1 + (m2 - m1) * 6.0 * t
        } else if t < 0.5 {
            m2
        } else if t < 2.0 / 3.0 {
            m1 + (m2 - m1) * (2.0 / 3.0 - t) * 6.0
        } else {
            m1
        };
        t = val.clamp(0.0, 1.0);
        (t * 255.0).round() as u8
    };
    [chan(1.0 / 3.0), chan(0.0), chan(-1.0 / 3.0)]
}

fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (f64, f64, f64) {
    let rf = f64::from(r) / 255.0;
    let gf = f64::from(g) / 255.0;
    let bf = f64::from(b) / 255.0;
    let maxc = rf.max(gf).max(bf);
    let minc = rf.min(gf).min(bf);
    let v = maxc;
    if (maxc - minc).abs() < f64::EPSILON {
        return (0.0, 0.0, v);
    }
    let s = (maxc - minc) / maxc;
    let rc = (maxc - rf) / (maxc - minc);
    let gc = (maxc - gf) / (maxc - minc);
    let bc = (maxc - bf) / (maxc - minc);
    let mut h = if (rf - maxc).abs() < f64::EPSILON {
        bc - gc
    } else if (gf - maxc).abs() < f64::EPSILON {
        2.0 + rc - bc
    } else {
        4.0 + gc - rc
    };
    h = (h / 6.0).rem_euclid(1.0);
    (h, s, v)
}

fn rgb_hex(rgb: [u8; 3]) -> String {
    format!("#{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2])
}

fn rel_luminance(rgb: [u8; 3]) -> f64 {
    let lin = |c: u8| {
        let s = f64::from(c) / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])
}

pub fn contrast_ratio(a: [u8; 3], b: [u8; 3]) -> f64 {
    let la = rel_luminance(a);
    let lb = rel_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

pub fn extract_seed(image_bytes: Option<&[u8]>, fallback_seed: &str) -> PaletteSeed {
    if let Some(bytes) = image_bytes
        && let Ok(src) = image::load_from_memory(bytes)
    {
        let thumb = src.to_rgb8();
        let small = imageops::resize(&thumb, 48, 48, FilterType::Triangle);
        let mut best_score = 0.0_f64;
        let mut best_sat = 0.0_f64;
        let mut found = false;
        let mut hue_bins = [0.0_f64; 36];
        let mut sat_acc = [0.0_f64; 36];
        let mut count_acc = [0u32; 36];
        for px in small.pixels() {
            let (h, s, v) = rgb_to_hsv(px[0], px[1], px[2]);
            if !(0.14..=0.94).contains(&v) || s < 0.16 {
                continue;
            }
            let weight = s.powf(1.4) * (1.0 - (v - 0.56).abs());
            let bucket = ((h * 36.0) as usize) % 36;
            hue_bins[bucket] += weight;
            sat_acc[bucket] += s;
            count_acc[bucket] += 1;
            if weight > best_score {
                best_score = weight;
                best_sat = s;
                found = true;
            }
        }
        if found && hue_bins.iter().any(|&w| w > 0.0) {
            let (top_bucket, _) = hue_bins
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or((0, &0.0));
            let avg_sat = sat_acc[top_bucket] / f64::from(count_acc[top_bucket].max(1));
            let hue = (top_bucket as f64 + 0.5) * 10.0;
            return PaletteSeed {
                hue_deg: hue,
                saturation: avg_sat.max(best_sat).clamp(0.28, 0.82),
            };
        }
    }
    PaletteSeed {
        hue_deg: fnv1a_hue(fallback_seed),
        saturation: if image_bytes.is_some() { 0.42 } else { 0.45 },
    }
}

pub fn build_monet_tokens(seed: PaletteSeed) -> MonetTokens {
    let h = seed.hue_deg;
    let chroma = seed.saturation.clamp(0.32, 0.76);
    let subtle = (chroma * 0.28).clamp(0.08, 0.18);

    // Dark scheme
    let d_surface = hls_to_rgb_int(h, 0.072, subtle);
    let d_surf_low = hls_to_rgb_int(h, 0.105, subtle * 1.1);
    let d_surf_cont = hls_to_rgb_int(h, 0.135, subtle * 1.15);
    let d_surf_high = hls_to_rgb_int(h, 0.18, subtle * 1.2);
    let mut d_primary = hls_to_rgb_int(h, 0.78, (chroma + 0.12).min(0.78));
    let mut d_on_primary = hls_to_rgb_int(h, 0.14, chroma.min(0.55));
    if contrast_ratio(d_primary, d_on_primary) < 4.5 {
        d_primary = hls_to_rgb_int(h, 0.84, chroma.min(0.75));
        d_on_primary = hls_to_rgb_int(h, 0.10, 0.45);
    }
    let d_prim_cont = hls_to_rgb_int(h, 0.25, (chroma * 0.85).min(0.52));
    let mut d_on_prim_cont = hls_to_rgb_int(h, 0.90, (chroma * 0.85).min(0.60));
    if contrast_ratio(d_prim_cont, d_on_prim_cont) < 4.5 {
        d_on_prim_cont = [238, 240, 246];
    }
    let d_on_surface = [232, 229, 236];
    let d_on_surf_var = [196, 194, 203];
    let d_outline = hls_to_rgb_int(h, 0.30, subtle);
    let d_secondary = hls_to_rgb_int(h, 0.72, (subtle * 2.2).min(0.32));
    let d_sec_cont = hls_to_rgb_int(h, 0.24, (subtle * 2.0).min(0.30));
    let mut d_on_sec_cont = hls_to_rgb_int(h, 0.90, (subtle * 2.2).min(0.34));
    if contrast_ratio(d_sec_cont, d_on_sec_cont) < 4.5 {
        d_on_sec_cont = [234, 236, 244];
    }

    // Light scheme
    let l_surface = hls_to_rgb_int(h, 0.975, (subtle * 1.8).min(0.28));
    let l_surf_low = hls_to_rgb_int(h, 0.952, (subtle * 1.9).min(0.30));
    let l_surf_cont = hls_to_rgb_int(h, 0.930, (subtle * 2.0).min(0.30));
    let l_surf_high = hls_to_rgb_int(h, 0.900, (subtle * 2.0).min(0.30));
    let mut l_primary = hls_to_rgb_int(h, 0.37, (chroma + 0.10).min(0.78));
    let l_on_primary = [255, 255, 255];
    if contrast_ratio(l_primary, l_on_primary) < 4.5 {
        l_primary = hls_to_rgb_int(h, 0.30, (chroma + 0.08).min(0.75));
    }
    let l_prim_cont = hls_to_rgb_int(h, 0.89, (chroma * 0.95).min(0.65));
    let l_on_prim_cont = hls_to_rgb_int(h, 0.14, (chroma * 0.95).min(0.65));
    let l_on_surface = [27, 27, 31];
    let l_on_surf_var = [69, 70, 79];
    let l_outline = hls_to_rgb_int(h, 0.78, (subtle * 1.5).min(0.24));
    let l_secondary = hls_to_rgb_int(h, 0.38, (subtle * 2.0).min(0.30));
    let l_sec_cont = hls_to_rgb_int(h, 0.89, (subtle * 2.1).min(0.32));
    let mut l_on_sec_cont = hls_to_rgb_int(h, 0.15, (subtle * 2.2).min(0.34));
    if contrast_ratio(l_sec_cont, l_on_sec_cont) < 4.5 {
        l_on_sec_cont = [27, 27, 31];
    }

    let make_css = |s: [u8; 3],
                    sl: [u8; 3],
                    sc: [u8; 3],
                    sh: [u8; 3],
                    p: [u8; 3],
                    op: [u8; 3],
                    pc: [u8; 3],
                    opc: [u8; 3],
                    sec: [u8; 3],
                    secc: [u8; 3],
                    osecc: [u8; 3],
                    os: [u8; 3],
                    osv: [u8; 3],
                    ov: [u8; 3]| {
        vec![
            ("--md-sys-color-surface", rgb_hex(s)),
            ("--md-sys-color-surface-container-low", rgb_hex(sl)),
            ("--md-sys-color-surface-container", rgb_hex(sc)),
            ("--md-sys-color-surface-container-high", rgb_hex(sh)),
            ("--md-sys-color-primary", rgb_hex(p)),
            ("--md-sys-color-on-primary", rgb_hex(op)),
            ("--md-sys-color-primary-container", rgb_hex(pc)),
            ("--md-sys-color-on-primary-container", rgb_hex(opc)),
            ("--md-sys-color-secondary", rgb_hex(sec)),
            ("--md-sys-color-secondary-container", rgb_hex(secc)),
            ("--md-sys-color-on-secondary-container", rgb_hex(osecc)),
            ("--md-sys-color-on-surface", rgb_hex(os)),
            ("--md-sys-color-on-surface-variant", rgb_hex(osv)),
            ("--md-sys-color-outline-variant", rgb_hex(ov)),
            ("--md-sys-color-shadow", "#000000".to_owned()),
        ]
    };

    MonetTokens {
        dark: MonetScheme {
            surface: d_surface,
            surface_low: d_surf_low,
            surface_container: d_surf_cont,
            surface_high: d_surf_high,
            primary: d_primary,
            on_primary: d_on_primary,
            primary_container: d_prim_cont,
            on_primary_container: d_on_prim_cont,
            secondary: d_secondary,
            secondary_container: d_sec_cont,
            on_secondary_container: d_on_sec_cont,
            on_surface: d_on_surface,
            on_surface_variant: d_on_surf_var,
            outline_variant: d_outline,
            css: make_css(
                d_surface,
                d_surf_low,
                d_surf_cont,
                d_surf_high,
                d_primary,
                d_on_primary,
                d_prim_cont,
                d_on_prim_cont,
                d_secondary,
                d_sec_cont,
                d_on_sec_cont,
                d_on_surface,
                d_on_surf_var,
                d_outline,
            ),
        },
        light: MonetScheme {
            surface: l_surface,
            surface_low: l_surf_low,
            surface_container: l_surf_cont,
            surface_high: l_surf_high,
            primary: l_primary,
            on_primary: l_on_primary,
            primary_container: l_prim_cont,
            on_primary_container: l_on_prim_cont,
            secondary: l_secondary,
            secondary_container: l_sec_cont,
            on_secondary_container: l_on_sec_cont,
            on_surface: l_on_surface,
            on_surface_variant: l_on_surf_var,
            outline_variant: l_outline,
            css: make_css(
                l_surface,
                l_surf_low,
                l_surf_cont,
                l_surf_high,
                l_primary,
                l_on_primary,
                l_prim_cont,
                l_on_prim_cont,
                l_secondary,
                l_sec_cont,
                l_on_sec_cont,
                l_on_surface,
                l_on_surf_var,
                l_outline,
            ),
        },
    }
}

impl MonetTokens {
    pub fn css_vars(&self, theme: &str) -> String {
        let join = |vars: &[(&'static str, String)]| {
            vars.iter()
                .map(|(k, v)| format!("{k}: {v}"))
                .collect::<Vec<_>>()
                .join("; ")
        };
        let dark_vars = join(&self.dark.css);
        let light_vars = join(&self.light.css);
        match theme {
            "dark" => format!(":root {{ color-scheme: dark; {dark_vars}; }}"),
            "light" => format!(":root {{ color-scheme: light; {light_vars}; }}"),
            _ => format!(
                ":root {{ color-scheme: dark light; {dark_vars}; }}\n@media (prefers-color-scheme: light) {{ :root {{ {light_vars}; }} }}"
            ),
        }
    }
}

fn measure_text_width(font: &FontArc, size: f32, text: &str) -> f32 {
    let scaled = font.as_scaled(PxScale::from(size));
    let mut width = 0.0_f32;
    let mut prev = None;
    for ch in text.chars() {
        let gid = scaled.glyph_id(ch);
        if let Some(p) = prev {
            width += scaled.kern(p, gid);
        }
        width += scaled.h_advance(gid);
        prev = Some(gid);
    }
    width
}

fn truncate_line(font: Option<&FontArc>, size: f32, text: &str, max_w: f32) -> String {
    let Some(f) = font else {
        return text.to_owned();
    };
    if measure_text_width(f, size, text) <= max_w {
        return text.to_owned();
    }
    let mut out = text.trim_end().to_owned();
    while out.chars().count() > 1 {
        let trial = format!("{out}…");
        if measure_text_width(f, size, &trial) <= max_w {
            return trial;
        }
        out.pop();
        out = out.trim_end().to_owned();
    }
    format!("{out}…")
}

fn wrap_lines(
    font: Option<&FontArc>,
    size: f32,
    text: &str,
    max_w: f32,
    max_lines: usize,
) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return vec![String::new()];
    }
    let Some(f) = font else {
        return vec![text.to_owned()];
    };
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut consumed = 0usize;
    for word in &words {
        let trial = if cur.is_empty() {
            (*word).to_owned()
        } else {
            format!("{cur} {word}")
        };
        if measure_text_width(f, size, &trial) <= max_w {
            cur = trial;
            consumed += 1;
        } else if !cur.is_empty() {
            lines.push(cur);
            if lines.len() == max_lines {
                cur = String::new();
                break;
            }
            cur = (*word).to_owned();
            consumed += 1;
        } else {
            cur = (*word).to_owned();
            consumed += 1;
        }
    }
    if lines.len() < max_lines && !cur.is_empty() {
        lines.push(cur);
    }
    if lines.len() == max_lines
        && let Some(last) = lines.last_mut()
        && (consumed < words.len() || measure_text_width(f, size, last) > max_w)
    {
        let mut s = last.trim_end().to_owned();
        while s.chars().count() > 1 && measure_text_width(f, size, &format!("{s}…")) > max_w {
            s.pop();
            s = s.trim_end().to_owned();
        }
        if !s.ends_with('…') {
            s.push('…');
        }
        *last = s;
    }
    lines.truncate(max_lines);
    lines
}

fn blend_pixel_rgba(img: &mut RgbaImage, x: i32, y: i32, rgb: [u8; 3], alpha: u8) {
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 || alpha == 0 {
        return;
    }
    let dst = img.get_pixel_mut(x as u32, y as u32);
    let a = f32::from(alpha) / 255.0;
    let inv = 1.0 - a;
    dst[0] = (f32::from(rgb[0]) * a + f32::from(dst[0]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[1] = (f32::from(rgb[1]) * a + f32::from(dst[1]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[2] = (f32::from(rgb[2]) * a + f32::from(dst[2]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[3] = 255;
}

#[allow(clippy::too_many_arguments)]
fn draw_text(
    img: &mut RgbaImage,
    font: Option<&FontArc>,
    size: f32,
    x: f32,
    y_top: f32,
    text: &str,
    color: [u8; 3],
    alpha: u8,
) {
    let Some(f) = font else { return };
    let scaled = f.as_scaled(PxScale::from(size));
    let baseline = y_top + scaled.ascent();
    let mut caret = x;
    let mut prev = None;
    let opacity = f32::from(alpha) / 255.0;
    for ch in text.chars() {
        let gid = scaled.glyph_id(ch);
        if let Some(p) = prev {
            caret += scaled.kern(p, gid);
        }
        let glyph =
            gid.with_scale_and_position(PxScale::from(size), ab_glyph::point(caret, baseline));
        if let Some(outlined) = f.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            outlined.draw(|gx, gy, cov| {
                let a = (cov * opacity * 255.0).round().clamp(0.0, 255.0) as u8;
                blend_pixel_rgba(
                    img,
                    bounds.min.x as i32 + gx as i32,
                    bounds.min.y as i32 + gy as i32,
                    color,
                    a,
                );
            });
        }
        caret += scaled.h_advance(gid);
        prev = Some(gid);
    }
}

fn rounded_rect_path(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<tiny_skia::Path> {
    let rad = r.min(w * 0.5).min(h * 0.5).max(0.0);
    let k = 0.552_284_8 * rad;
    let mut pb = PathBuilder::new();
    pb.move_to(x + rad, y);
    pb.line_to(x + w - rad, y);
    pb.cubic_to(x + w - rad + k, y, x + w, y + rad - k, x + w, y + rad);
    pb.line_to(x + w, y + h - rad);
    pb.cubic_to(
        x + w,
        y + h - rad + k,
        x + w - rad + k,
        y + h,
        x + w - rad,
        y + h,
    );
    pb.line_to(x + rad, y + h);
    pb.cubic_to(x + rad - k, y + h, x, y + h - rad + k, x, y + h - rad);
    pb.line_to(x, y + rad);
    pb.cubic_to(x, y + rad - k, x + rad - k, y, x + rad, y);
    pb.close();
    pb.finish()
}

fn circle_path(cx: f32, cy: f32, r: f32) -> Option<tiny_skia::Path> {
    let mut pb = PathBuilder::new();
    pb.push_circle(cx, cy, r);
    pb.finish()
}

fn rgba_to_pixmap(img: &RgbaImage) -> Option<Pixmap> {
    let (w, h) = img.dimensions();
    let mut pm = Pixmap::new(w, h)?;
    let dst = pm.data_mut();
    for (p_in, p_out) in img
        .as_raw()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        let a = u16::from(p_in[3]);
        p_out[0] = ((u16::from(p_in[0]) * a + 127) / 255) as u8;
        p_out[1] = ((u16::from(p_in[1]) * a + 127) / 255) as u8;
        p_out[2] = ((u16::from(p_in[2]) * a + 127) / 255) as u8;
        p_out[3] = p_in[3];
    }
    Some(pm)
}

fn pixmap_to_rgba(pm: &Pixmap) -> RgbaImage {
    let mut out = RgbaImage::new(pm.width(), pm.height());
    for (p_in, p_out) in pm
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_mut().as_chunks_mut::<4>().0.iter_mut())
    {
        let a = p_in[3];
        if a == 0 {
            *p_out = [0, 0, 0, 0];
        } else if a == 255 {
            *p_out = *p_in;
        } else {
            let af = f32::from(a) / 255.0;
            p_out[0] = (f32::from(p_in[0]) / af).round().clamp(0.0, 255.0) as u8;
            p_out[1] = (f32::from(p_in[1]) / af).round().clamp(0.0, 255.0) as u8;
            p_out[2] = (f32::from(p_in[2]) / af).round().clamp(0.0, 255.0) as u8;
            p_out[3] = a;
        }
    }
    out
}

fn center_crop_square(img: &DynamicImage, size: u32) -> RgbaImage {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let side = w.min(h);
    let x0 = (w - side) / 2;
    let y0 = (h - side) / 2;
    let cropped = imageops::crop_imm(&rgba, x0, y0, side, side).to_image();
    imageops::resize(&cropped, size, size, FilterType::Lanczos3)
}

fn monogram_artwork(seed_text: &str, title: &str, size: u32, scheme: &MonetScheme) -> RgbaImage {
    let mut img = RgbaImage::new(size, size);
    let bg1 = scheme.primary_container;
    let bg2 = scheme.surface_high;
    let denom = f32::from((size - 1).max(1) as u16);
    for y in 0..size {
        let t = y as f32 / denom;
        let r = (f32::from(bg1[0]) * (1.0 - t) + f32::from(bg2[0]) * t) as u8;
        let g = (f32::from(bg1[1]) * (1.0 - t) + f32::from(bg2[1]) * t) as u8;
        let b = (f32::from(bg1[2]) * (1.0 - t) + f32::from(bg2[2]) * t) as u8;
        for x in 0..size {
            img.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    let ch = title
        .trim()
        .chars()
        .next()
        .or_else(|| seed_text.trim().chars().next())
        .unwrap_or('K')
        .to_uppercase()
        .to_string();
    let fsize = size as f32 * 0.44;
    if let Some(font) = load_system_font(true) {
        let scaled = font.as_scaled(PxScale::from(fsize));
        let tw = measure_text_width(font, fsize, &ch);
        let th = scaled.ascent() - scaled.descent();
        let tx = (size as f32 - tw) * 0.5;
        let ty = (size as f32 - th) * 0.5;
        draw_text(
            &mut img,
            Some(font),
            fsize,
            tx,
            ty,
            &ch,
            scheme.on_primary_container,
            255,
        );
    }
    img
}

/// Render a `1200×630` Material You 3 OG preview card as PNG or progressive-like JPEG.
pub fn render_share_card_sync(
    input: &ShareCardInput,
    cover_bytes: Option<&[u8]>,
    logo_bytes: Option<&[u8]>,
    tokens: &MonetTokens,
    fmt: &str,
) -> Result<Vec<u8>, String> {
    let d = &tokens.dark;
    let cover_dyn = cover_bytes.and_then(|b| image::load_from_memory(b).ok());

    let mut base_pm = Pixmap::new(CARD_W, CARD_H).ok_or("failed allocating card pixmap")?;
    let bg_rgba = if let Some(ref cov) = cover_dyn {
        let small = imageops::resize(&cov.to_rgb8(), 300, 158, FilterType::Triangle);
        let blurred = imageops::blur(&small, 14.0);
        let bg = imageops::resize(&blurred, CARD_W, CARD_H, FilterType::Triangle);
        let mut out = RgbaImage::new(CARD_W, CARD_H);
        for (x, y, px) in bg.enumerate_pixels() {
            let r = (f32::from(px[0]) * 0.22 + f32::from(d.surface[0]) * 0.78) as u8;
            let g = (f32::from(px[1]) * 0.22 + f32::from(d.surface[1]) * 0.78) as u8;
            let b = (f32::from(px[2]) * 0.22 + f32::from(d.surface[2]) * 0.78) as u8;
            out.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
        out
    } else {
        let mut out = RgbaImage::new(CARD_W, CARD_H);
        for y in 0..CARD_H {
            let t = (y as f32 / (CARD_H - 1) as f32) * 0.35;
            let r =
                (f32::from(d.surface[0]) * (1.0 - t) + f32::from(d.primary_container[0]) * t) as u8;
            let g =
                (f32::from(d.surface[1]) * (1.0 - t) + f32::from(d.primary_container[1]) * t) as u8;
            let b =
                (f32::from(d.surface[2]) * (1.0 - t) + f32::from(d.primary_container[2]) * t) as u8;
            for x in 0..CARD_W {
                out.put_pixel(x, y, Rgba([r, g, b, 255]));
            }
        }
        out
    };
    if let Some(bg_pm) = rgba_to_pixmap(&bg_rgba) {
        base_pm.draw_pixmap(
            0,
            0,
            bg_pm.as_ref(),
            &PixmapPaint::default(),
            Transform::identity(),
            None,
        );
    }

    // Left artwork (420x420 rounded square or circle for artist)
    let art_size = 420u32;
    let art_x = 68.0_f32;
    let art_y = ((CARD_H - art_size) / 2) as f32;
    let is_artist = input.kind == "artist";
    let art_rgba = if let Some(ref cov) = cover_dyn {
        center_crop_square(cov, art_size)
    } else {
        let seed_txt = input.subtitle.as_deref().unwrap_or(&input.title);
        monogram_artwork(seed_txt, &input.title, art_size, d)
    };

    let shape_path = if is_artist {
        circle_path(
            art_x + art_size as f32 * 0.5,
            art_y + art_size as f32 * 0.5,
            art_size as f32 * 0.5,
        )
    } else {
        rounded_rect_path(art_x, art_y, art_size as f32, art_size as f32, 28.0)
    };

    if let Some(ref sp) = shape_path
        && let Some(art_pm) = rgba_to_pixmap(&art_rgba)
        && let Some(mut mask) = Mask::new(CARD_W, CARD_H)
    {
        mask.fill_path(sp, FillRule::Winding, true, Transform::identity());
        base_pm.draw_pixmap(
            art_x as i32,
            art_y as i32,
            art_pm.as_ref(),
            &PixmapPaint::default(),
            Transform::identity(),
            Some(&mask),
        );
    }

    // Subtle tonal halo stroke around artwork
    let halo_path = if is_artist {
        circle_path(
            art_x + art_size as f32 * 0.5,
            art_y + art_size as f32 * 0.5,
            art_size as f32 * 0.5 + 1.5,
        )
    } else {
        rounded_rect_path(
            art_x - 1.5,
            art_y - 1.5,
            art_size as f32 + 3.0,
            art_size as f32 + 3.0,
            30.0,
        )
    };
    if let Some(hp) = halo_path {
        let mut paint = Paint::default();
        paint.set_color_rgba8(
            d.outline_variant[0],
            d.outline_variant[1],
            d.outline_variant[2],
            if is_artist { 180 } else { 160 },
        );
        paint.anti_alias = true;
        let stroke = Stroke {
            width: if is_artist { 3.0 } else { 2.0 },
            ..Stroke::default()
        };
        base_pm.stroke_path(&hp, &paint, &stroke, Transform::identity(), None);
    }

    // Right column coordinates
    let tx = art_x + art_size as f32 + 56.0;
    let max_tw = CARD_W as f32 - tx - 64.0;
    let kind_text = match input.kind.as_str() {
        "track" => "ТРЕК · KWHALE",
        "album" => "АЛЬБОМ · KWHALE",
        "artist" => "ИСПОЛНИТЕЛЬ · KWHALE",
        _ => "KWHALE",
    };

    let f_bold = load_system_font(true);
    let f_reg = load_system_font(false).or(f_bold);

    let badge_w = f_bold
        .map(|f| measure_text_width(f, 17.0, kind_text))
        .unwrap_or(140.0)
        + 32.0;
    if let Some(bp) = rounded_rect_path(tx, 108.0, badge_w, 36.0, 18.0) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(
            d.primary_container[0],
            d.primary_container[1],
            d.primary_container[2],
            255,
        );
        paint.anti_alias = true;
        base_pm.fill_path(&bp, &paint, FillRule::Winding, Transform::identity(), None);
    }

    // Footer divider line at y = 468
    let mut div_pb = PathBuilder::new();
    div_pb.move_to(tx, 468.0);
    div_pb.line_to(tx + max_tw, 468.0);
    if let Some(dp) = div_pb.finish() {
        let mut paint = Paint::default();
        paint.set_color_rgba8(
            d.outline_variant[0],
            d.outline_variant[1],
            d.outline_variant[2],
            180,
        );
        base_pm.stroke_path(
            &dp,
            &paint,
            &Stroke {
                width: 1.0,
                ..Stroke::default()
            },
            Transform::identity(),
            None,
        );
    }

    // Footer KWhale logo badge (or fallback circle)
    let logo_drawn = if let Some(lb) = logo_bytes
        && let Ok(logo_dyn) = image::load_from_memory(lb)
    {
        let logo_sq = imageops::resize(&logo_dyn.to_rgba8(), 38, 38, FilterType::Lanczos3);
        if let Some(logo_pm) = rgba_to_pixmap(&logo_sq) {
            base_pm.draw_pixmap(
                tx as i32,
                492,
                logo_pm.as_ref(),
                &PixmapPaint::default(),
                Transform::identity(),
                None,
            );
            true
        } else {
            false
        }
    } else {
        false
    };
    if !logo_drawn && let Some(cp) = circle_path(tx + 19.0, 511.0, 19.0) {
        let mut paint = Paint::default();
        paint.set_color_rgba8(d.primary[0], d.primary[1], d.primary[2], 255);
        paint.anti_alias = true;
        base_pm.fill_path(&cp, &paint, FillRule::Winding, Transform::identity(), None);
    }

    // Switch to straight-alpha RgbaImage for crisp glyph blending
    let mut canvas = pixmap_to_rgba(&base_pm);

    draw_text(
        &mut canvas,
        f_bold,
        17.0,
        tx + 16.0,
        117.0,
        kind_text,
        d.on_primary_container,
        255,
    );

    let title_size = if input.title.chars().count() <= 28 {
        50.0
    } else {
        42.0
    };
    let title_lines = wrap_lines(f_bold, title_size, &input.title, max_tw, 2);
    let mut cy = 172.0_f32;
    let line_step = title_size * 1.18;
    for line in &title_lines {
        draw_text(
            &mut canvas,
            f_bold,
            title_size,
            tx,
            cy,
            line,
            d.on_surface,
            255,
        );
        cy += line_step;
    }

    if let Some(ref sub) = input.subtitle
        && !sub.is_empty()
        && sub != "Исполнитель"
    {
        let sub_line = truncate_line(f_reg, 30.0, sub, max_tw);
        draw_text(
            &mut canvas,
            f_reg,
            30.0,
            tx,
            cy + 8.0,
            &sub_line,
            d.primary,
            255,
        );
        cy += 48.0;
    }

    let meta_text = input
        .meta
        .as_deref()
        .filter(|s| !s.is_empty())
        .or(if is_artist {
            Some("Исполнитель KWhale")
        } else {
            None
        });
    if let Some(mt) = meta_text {
        let meta_line = truncate_line(f_reg, 23.0, mt, max_tw);
        draw_text(
            &mut canvas,
            f_reg,
            23.0,
            tx,
            cy + 8.0,
            &meta_line,
            d.on_surface_variant,
            255,
        );
    }

    if !logo_drawn && let Some(fb) = f_bold {
        let kw = measure_text_width(fb, 21.0, "K");
        draw_text(
            &mut canvas,
            Some(fb),
            21.0,
            tx + 19.0 - kw * 0.5,
            499.0,
            "K",
            d.on_primary,
            255,
        );
    }

    let foot_max = max_tw - 54.0;
    let foot_line = if !input.platform_labels.is_empty() {
        let mut chosen: Vec<&str> = Vec::new();
        for (idx, lbl) in input.platform_labels.iter().enumerate() {
            let rem = input.platform_labels.len() - (idx + 1);
            let mut trial = chosen.join(" · ");
            if !trial.is_empty() {
                trial.push_str(" · ");
            }
            trial.push_str(lbl);
            if rem > 0 {
                trial.push_str(&format!(" + ещё {rem}"));
            }
            let fits = f_reg
                .map(|f| measure_text_width(f, 20.0, &trial) <= foot_max)
                .unwrap_or(true);
            if fits || chosen.is_empty() {
                chosen.push(lbl.as_str());
            } else {
                break;
            }
        }
        let rem_final = input.platform_labels.len() - chosen.len();
        let mut raw_foot = chosen.join(" · ");
        if rem_final > 0 {
            raw_foot.push_str(&format!(" + ещё {rem_final}"));
        }
        truncate_line(f_reg, 20.0, &raw_foot, foot_max)
    } else {
        let fallback = if input.origin.is_empty() {
            "localhost:19001"
        } else {
            input.origin.as_str()
        };
        fallback
            .trim_start_matches("https://")
            .trim_start_matches("http://")
            .trim_end_matches('/')
            .to_owned()
    };
    draw_text(
        &mut canvas,
        f_reg,
        20.0,
        tx + 52.0,
        501.0,
        &foot_line,
        d.on_surface_variant,
        255,
    );

    // Encode RGBA -> RGB PNG or JPEG
    let mut rgb = RgbImage::new(CARD_W, CARD_H);
    for (p_in, p_out) in canvas
        .as_raw()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgb.as_mut().as_chunks_mut::<3>().0.iter_mut())
    {
        *p_out = [p_in[0], p_in[1], p_in[2]];
    }
    let mut buf = Vec::new();
    let mut cursor = Cursor::new(&mut buf);
    if fmt.eq_ignore_ascii_case("jpg") || fmt.eq_ignore_ascii_case("jpeg") {
        let enc = JpegEncoder::new_with_quality(&mut cursor, 88);
        enc.write_image(rgb.as_raw(), CARD_W, CARD_H, ColorType::Rgb8.into())
            .map_err(|e| format!("jpeg encode failed: {e}"))?;
    } else {
        let enc = PngEncoder::new(&mut cursor);
        enc.write_image(rgb.as_raw(), CARD_W, CARD_H, ColorType::Rgb8.into())
            .map_err(|e| format!("png encode failed: {e}"))?;
    }
    Ok(buf)
}

type CardEntry = (Bytes, &'static str, String);

/// Bounded LRU caches for Monet palettes and rendered `1200×630` OG cards.
#[derive(Clone)]
pub struct ShareCardService {
    palette_cache: Arc<Mutex<LruCache<String, MonetTokens>>>,
    card_cache: Arc<Mutex<LruCache<(String, String), CardEntry>>>,
}

impl Default for ShareCardService {
    fn default() -> Self {
        Self::new()
    }
}

impl ShareCardService {
    pub fn new() -> Self {
        Self {
            palette_cache: Arc::new(Mutex::new(LruCache::new(
                NonZeroUsize::new(PALETTE_CACHE_MAX).expect("non-zero"),
            ))),
            card_cache: Arc::new(Mutex::new(LruCache::new(
                NonZeroUsize::new(CARD_CACHE_MAX).expect("non-zero"),
            ))),
        }
    }

    pub async fn get_monet_tokens(
        &self,
        images: &ImageService,
        image_id: &str,
        seed_text: &str,
    ) -> MonetTokens {
        let cache_key = format!("{image_id}:{seed_text}");
        if let Some(hit) = self
            .palette_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&cache_key)
            .cloned()
        {
            return hit;
        }
        let raw = images.load_raw_bytes(image_id).await.map(|(b, _)| b);
        let seed_owned = seed_text.to_owned();
        let tokens = tokio::task::spawn_blocking(move || {
            let seed = extract_seed(raw.as_deref(), &seed_owned);
            build_monet_tokens(seed)
        })
        .await
        .unwrap_or_else(|_| {
            build_monet_tokens(PaletteSeed {
                hue_deg: fnv1a_hue(seed_text),
                saturation: 0.45,
            })
        });
        self.palette_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(cache_key, tokens.clone());
        tokens
    }

    pub async fn render_share_card(
        &self,
        images: &ImageService,
        input: ShareCardInput,
        logo_bytes: Option<&[u8]>,
        fmt: &str,
    ) -> Result<CardEntry, String> {
        let norm_fmt = if fmt.eq_ignore_ascii_case("jpg") || fmt.eq_ignore_ascii_case("jpeg") {
            "jpg"
        } else {
            "png"
        };
        let hash_src = format!(
            "{}|{}|{}|{}|{}|{}",
            input.updated_at,
            input.title,
            input.subtitle.as_deref().unwrap_or(""),
            input.image_id,
            input.platform_labels.len(),
            input.origin
        );
        let ver_hash = &hex::encode(Sha256::digest(hash_src.as_bytes()))[..12];
        let cache_key = (format!("{}:{ver_hash}", input.id), norm_fmt.to_owned());
        if let Some(hit) = self
            .card_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&cache_key)
            .cloned()
        {
            return Ok(hit);
        }

        let cover = images.load_raw_bytes(&input.image_id).await.map(|(b, _)| b);
        let seed_text = input.subtitle.as_deref().unwrap_or(&input.title);
        let tokens = self
            .get_monet_tokens(images, &input.image_id, seed_text)
            .await;
        let fmt_owned = norm_fmt.to_owned();
        let logo_owned = logo_bytes.map(|b| b.to_vec());
        let raw = tokio::task::spawn_blocking(move || {
            render_share_card_sync(
                &input,
                cover.as_deref(),
                logo_owned.as_deref(),
                &tokens,
                &fmt_owned,
            )
        })
        .await
        .map_err(|e| format!("share card join failed: {e}"))??;

        let mime = if norm_fmt == "jpg" {
            "image/jpeg"
        } else {
            "image/png"
        };
        let etag = hex::encode(Sha256::digest(&raw))[..32].to_owned();
        let entry = (Bytes::from(raw), mime, etag);
        self.card_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(cache_key, entry.clone());
        Ok(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monet_tokens_meet_wcag_contrast() {
        for hue in [0.0, 45.0, 120.0, 214.0, 300.0] {
            let t = build_monet_tokens(PaletteSeed {
                hue_deg: hue,
                saturation: 0.6,
            });
            assert!(contrast_ratio(t.dark.primary, t.dark.on_primary) >= 4.5);
            assert!(contrast_ratio(t.dark.primary_container, t.dark.on_primary_container) >= 4.5);
            assert!(contrast_ratio(t.light.primary, t.light.on_primary) >= 4.5);
            assert_eq!(t.dark.css.len(), 15);
            assert_eq!(t.light.css.len(), 15);
        }
    }

    #[test]
    fn renders_1200x630_png_and_jpeg_for_cyrillic_with_and_without_cover() {
        let mut cov = RgbImage::new(200, 200);
        for (x, y, p) in cov.enumerate_pixels_mut() {
            *p = image::Rgb([(x % 255) as u8, ((y * 2) % 255) as u8, 180]);
        }
        let mut cov_png = Vec::new();
        PngEncoder::new(&mut cov_png)
            .write_image(cov.as_raw(), 200, 200, ColorType::Rgb8.into())
            .unwrap();

        let input = ShareCardInput {
            id: "abcd1234".to_owned(),
            kind: "track".to_owned(),
            title: "Звёзды BB".to_owned(),
            subtitle: Some("Молчат Дома BB".to_owned()),
            meta: Some("Этажи BB · 3:50".to_owned()),
            image_id: "img1".to_owned(),
            updated_at: "2026-01-01T00:00:00Z".to_owned(),
            platform_labels: vec!["Яндекс Музыка".to_owned(), "Spotify".to_owned()],
            origin: "https://music.example.org".to_owned(),
        };

        let seed = extract_seed(Some(&cov_png), "Молчат Дома BB");
        let tokens = build_monet_tokens(seed);
        let png = render_share_card_sync(&input, Some(&cov_png), None, &tokens, "png").unwrap();
        let dec_png = image::load_from_memory(&png).unwrap();
        assert_eq!((dec_png.width(), dec_png.height()), (CARD_W, CARD_H));

        let jpg = render_share_card_sync(&input, None, None, &tokens, "jpg").unwrap();
        let dec_jpg = image::load_from_memory(&jpg).unwrap();
        assert_eq!((dec_jpg.width(), dec_jpg.height()), (CARD_W, CARD_H));

        // Verify non-uniform output pixels
        let rgb = dec_png.to_rgb8();
        let first = rgb.get_pixel(0, 0);
        assert!(rgb.pixels().any(|p| p != first));
    }
}
