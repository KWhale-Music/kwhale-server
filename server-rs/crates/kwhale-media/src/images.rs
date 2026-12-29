//! Pure-Rust image cache and placeholder renderer matching `server/app/v1/images.py`.
//!
//! Uses `image` + `fast_image_resize` (Lanczos3) + `ravif` (pure Rust, no asm/nasm)
//! with automatic fallback to `image-webp`.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{ImageFormat, Rgb, RgbImage};
use image_webp::{ColorType as WebpColorType, WebPEncoder};
use kwhale_core::ProblemError;
use kwhale_core::normalize::sanitize_cover_url;
use lru::LruCache;
use ravif::{Encoder as AvifEncoder, Img};
use rgb::RGB8;
use sha2::{Digest as _, Sha256};
use sqlx::{PgPool, Row as _};

pub const PLACEHOLDER_ID: &str = "placeholder";
const NEG_CACHE_TTL: Duration = Duration::from_secs(240);
const NEG_CACHE_MAX: usize = 2048;

pub fn size_edge(size: &str) -> Option<u32> {
    match size {
        "xs" => Some(144),
        "sm" => Some(300),
        "md" => Some(600),
        "lg" => Some(1000),
        "original" => Some(1000),
        _ => None,
    }
}

pub fn image_id_for_url(url: Option<&str>) -> String {
    let Some(cleaned) = sanitize_cover_url(url) else {
        return PLACEHOLDER_ID.to_owned();
    };
    let mut hasher = Sha256::new();
    hasher.update(cleaned.as_bytes());
    hex::encode(hasher.finalize())[..32].to_owned()
}

pub fn is_valid_size(size: &str) -> bool {
    matches!(size, "xs" | "sm" | "md" | "lg" | "original")
}

/// Rendered image response payload ready for HTTP delivery.
#[derive(Debug, Clone)]
pub struct ImagePayload {
    pub data: Bytes,
    pub mime: String,
    pub etag: String,
    pub cache_control: &'static str,
    pub neg_cache_fallback: bool,
}

#[derive(Clone)]
struct CachedPlaceholder {
    data: Bytes,
    etag: String,
}

fn placeholder_cache(size: &str) -> &'static CachedPlaceholder {
    static XS: OnceLock<CachedPlaceholder> = OnceLock::new();
    static SM: OnceLock<CachedPlaceholder> = OnceLock::new();
    static MD: OnceLock<CachedPlaceholder> = OnceLock::new();
    static LG: OnceLock<CachedPlaceholder> = OnceLock::new();
    match size {
        "xs" => XS.get_or_init(|| build_placeholder(144)),
        "sm" => SM.get_or_init(|| build_placeholder(300)),
        "lg" | "original" => LG.get_or_init(|| build_placeholder(1000)),
        _ => MD.get_or_init(|| build_placeholder(600)),
    }
}

/// Render a crisp resolution-independent navy/slate K emblem PNG (no font dependency).
pub fn render_placeholder_png(size: &str) -> (Bytes, &'static str, String) {
    let entry = placeholder_cache(size);
    (entry.data.clone(), "image/png", entry.etag.clone())
}

fn build_placeholder(edge: u32) -> CachedPlaceholder {
    let mut img = RgbImage::new(edge, edge);
    let denom = (2.0 * (edge.saturating_sub(1).max(1) as f32)).max(1.0);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let t = (x as f32 + y as f32) / denom;
        let r = (20.0 + 18.0 * t) as u8;
        let g = (27.0 + 25.0 * t) as u8;
        let b = (45.0 + 42.0 * t) as u8;
        *px = Rgb([r, g, b]);
    }

    let pad = edge as f32 * 0.16;
    let radius = edge as f32 * 0.10;
    let border = (edge as f32 * 0.008).round().max(2.0);
    draw_rounded_rect(
        &mut img,
        pad,
        pad,
        edge as f32 - pad,
        edge as f32 - pad,
        radius,
        border,
        Rgb([32, 44, 68]),
        Rgb([68, 96, 146]),
    );

    let cx = edge as f32 * 0.5;
    let cy = edge as f32 * 0.5;
    let h = edge as f32 * 0.34;
    let stroke = edge as f32 * 0.068;
    let left = cx - h * 0.42;
    let right = cx + h * 0.44;
    let top = cy - h * 0.5;
    let bot = cy + h * 0.5;
    let mid_x = left + stroke * 0.85;

    fill_rect(
        &mut img,
        left,
        top,
        left + stroke,
        bot,
        Rgb([138, 191, 255]),
    );
    fill_quad(
        &mut img,
        [
            (mid_x, cy),
            (right - stroke * 0.9, top),
            (right, top),
            (mid_x + stroke * 1.1, cy),
        ],
        Rgb([138, 191, 255]),
    );
    fill_quad(
        &mut img,
        [
            (mid_x + stroke * 0.35, cy - stroke * 0.35),
            (right, bot),
            (right - stroke * 0.95, bot),
            (mid_x, cy + stroke * 0.45),
        ],
        Rgb([110, 168, 250]),
    );

    let mut buf = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut buf);
    img.write_to(&mut cursor, ImageFormat::Png)
        .expect("PNG encode placeholder");
    let etag = sha256_hex(&buf);
    CachedPlaceholder {
        data: Bytes::from(buf),
        etag,
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_rounded_rect(
    img: &mut RgbImage,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    border: f32,
    fill: Rgb<u8>,
    outline: Rgb<u8>,
) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let min_x = x0.floor().max(0.0) as i32;
    let max_x = x1.ceil().min((w - 1) as f32) as i32;
    let min_y = y0.floor().max(0.0) as i32;
    let max_y = y1.ceil().min((h - 1) as f32) as i32;
    let cx = (x0 + x1) * 0.5;
    let cy = (y0 + y1) * 0.5;
    let hw = (x1 - x0) * 0.5 - radius;
    let hh = (y1 - y0) * 0.5 - radius;

    for py in min_y..=max_y {
        for px in min_x..=max_x {
            let dx = (px as f32 + 0.5 - cx).abs() - hw;
            let dy = (py as f32 + 0.5 - cy).abs() - hh;
            let dist = (dx.max(0.0).hypot(dy.max(0.0))) + dx.max(dy).min(0.0) - radius;
            if dist <= 0.0 {
                let color = if dist >= -border { outline } else { fill };
                img.put_pixel(px as u32, py as u32, color);
            }
        }
    }
}

fn fill_rect(img: &mut RgbImage, x0: f32, y0: f32, x1: f32, y1: f32, color: Rgb<u8>) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    for py in y0.floor().max(0.0) as i32..=y1.ceil().min((h - 1) as f32) as i32 {
        for px in x0.floor().max(0.0) as i32..=x1.ceil().min((w - 1) as f32) as i32 {
            img.put_pixel(px as u32, py as u32, color);
        }
    }
}

fn fill_quad(img: &mut RgbImage, pts: [(f32, f32); 4], color: Rgb<u8>) {
    let min_x = pts
        .iter()
        .map(|p| p.0)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as i32;
    let max_x = pts
        .iter()
        .map(|p| p.0)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min((img.width() - 1) as f32) as i32;
    let min_y = pts
        .iter()
        .map(|p| p.1)
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as i32;
    let max_y = pts
        .iter()
        .map(|p| p.1)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min((img.height() - 1) as f32) as i32;

    for py in min_y..=max_y {
        for px in min_x..=max_x {
            let x = px as f32 + 0.5;
            let y = py as f32 + 0.5;
            if point_in_quad(x, y, &pts) {
                img.put_pixel(px as u32, py as u32, color);
            }
        }
    }
}

fn point_in_quad(x: f32, y: f32, pts: &[(f32, f32); 4]) -> bool {
    let mut pos = false;
    let mut neg = false;
    for i in 0..4 {
        let (x1, y1) = pts[i];
        let (x2, y2) = pts[(i + 1) % 4];
        let cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1);
        if cross > 0.0 {
            pos = true;
        } else if cross < 0.0 {
            neg = true;
        }
        if pos && neg {
            return false;
        }
    }
    true
}

/// Encode an RGB8 image as lossless WebP (natively decodable by `image` crate for master cache).
pub fn encode_rgb_webp(rgb: &RgbImage) -> Result<(Vec<u8>, &'static str), String> {
    let mut out = Vec::new();
    WebPEncoder::new(&mut out)
        .encode(rgb.as_raw(), rgb.width(), rgb.height(), WebpColorType::Rgb8)
        .map_err(|e| format!("webp encode failed: {e}"))?;
    Ok((out, "image/webp"))
}

/// Encode an RGB8 image as AVIF (`ravif`, pure Rust) with WebP fallback.
pub fn encode_rgb_image(
    rgb: &RgbImage,
    avif_quality: f32,
    _webp_quality: u8,
) -> Result<(Vec<u8>, &'static str), String> {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let pixels: Vec<RGB8> = rgb
        .as_raw()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| RGB8::new(c[0], c[1], c[2]))
        .collect();
    if let Ok(encoded) = AvifEncoder::new()
        .with_quality(avif_quality)
        .with_speed(6)
        .encode_rgb(Img::new(pixels.as_slice(), w, h))
    {
        return Ok((encoded.avif_file, "image/avif"));
    }

    encode_rgb_webp(rgb)
}

fn downscale_rgb(raw: &[u8], max_edge: u32) -> Result<RgbImage, String> {
    let dyn_img = image::load_from_memory(raw).map_err(|e| format!("image decode failed: {e}"))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = (rgb.width(), rgb.height());
    if w > max_edge || h > max_edge {
        let scale = (max_edge as f32 / w as f32).min(max_edge as f32 / h as f32);
        let dst_w = ((w as f32 * scale).round() as u32).max(1);
        let dst_h = ((h as f32 * scale).round() as u32).max(1);
        let src_img = FirImage::from_vec_u8(w, h, rgb.into_raw(), PixelType::U8x3)
            .map_err(|e| format!("fir src error: {e}"))?;
        let mut dst_img = FirImage::new(dst_w, dst_h, PixelType::U8x3);
        let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));
        let mut resizer = Resizer::new();
        resizer
            .resize(&src_img, &mut dst_img, &opts)
            .map_err(|e| format!("fir resize error: {e}"))?;
        RgbImage::from_raw(dst_w, dst_h, dst_img.into_vec())
            .ok_or_else(|| "failed to construct resized RgbImage".to_owned())
    } else {
        Ok(rgb)
    }
}

/// Decode, optionally downscale proportionally via Lanczos3, and encode master cache as WebP.
pub fn resize_master_to_webp(
    raw: &[u8],
    max_edge: u32,
) -> Result<(Vec<u8>, &'static str, u32, u32), String> {
    let final_rgb = downscale_rgb(raw, max_edge)?;
    let (fw, fh) = (final_rgb.width(), final_rgb.height());
    let (encoded, mime) = encode_rgb_webp(&final_rgb)?;
    Ok((encoded, mime, fw, fh))
}

/// Decode, optionally downscale proportionally via Lanczos3, and encode to AVIF/WebP.
pub fn resize_to_max_edge(
    raw: &[u8],
    max_edge: u32,
    avif_quality: f32,
) -> Result<(Vec<u8>, &'static str, u32, u32), String> {
    let final_rgb = downscale_rgb(raw, max_edge)?;
    let (fw, fh) = (final_rgb.width(), final_rgb.height());
    let (encoded, mime) = encode_rgb_image(&final_rgb, avif_quality, 82)?;
    Ok((encoded, mime, fw, fh))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Postgres-backed image cache with bounded negative cache and placeholder rendering.
#[derive(Clone)]
pub struct ImageService {
    pool: PgPool,
    http: reqwest::Client,
    neg_cache: Arc<Mutex<LruCache<String, Instant>>>,
}

impl ImageService {
    pub fn new(pool: PgPool, http: reqwest::Client) -> Self {
        let cap = NonZeroUsize::new(NEG_CACHE_MAX).expect("non-zero");
        Self {
            pool,
            http,
            neg_cache: Arc::new(Mutex::new(LruCache::new(cap))),
        }
    }

    fn is_neg_cached(&self, image_id: &str) -> bool {
        let mut guard = self.neg_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&exp) = guard.get(image_id) {
            if exp > Instant::now() {
                return true;
            }
            guard.pop(image_id);
        }
        false
    }

    fn mark_neg_cached(&self, image_id: &str) {
        let mut guard = self.neg_cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.put(image_id.to_owned(), Instant::now() + NEG_CACHE_TTL);
    }

    fn clear_neg_cached(&self, image_id: &str) {
        let mut guard = self.neg_cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.pop(image_id);
    }

    pub async fn image_ref(&self, url: Option<&str>) -> Result<String, sqlx::Error> {
        let Some(cleaned) = sanitize_cover_url(url) else {
            return Ok(PLACEHOLDER_ID.to_owned());
        };
        let iid = image_id_for_url(Some(&cleaned));
        if iid != PLACEHOLDER_ID {
            sqlx::query(
                "INSERT INTO images (id, source_url) VALUES ($1, $2) ON CONFLICT (id) DO NOTHING",
            )
            .bind(&iid)
            .bind(&cleaned)
            .execute(&self.pool)
            .await?;
        }
        Ok(iid)
    }

    pub async fn image_refs_batch(
        &self,
        urls: &[Option<&str>],
    ) -> Result<HashMap<String, String>, sqlx::Error> {
        let mut pairs: HashMap<String, String> = HashMap::new();
        let mut key_to_id: HashMap<String, String> = HashMap::new();
        for u in urls.iter().copied().flatten() {
            let Some(cleaned) = sanitize_cover_url(Some(u)) else {
                continue;
            };
            let iid = image_id_for_url(Some(&cleaned));
            if iid != PLACEHOLDER_ID {
                pairs.entry(iid.clone()).or_insert(cleaned);
                key_to_id.insert(u.to_owned(), iid.clone());
                key_to_id.insert(u.trim().to_owned(), iid);
            }
        }
        if !pairs.is_empty() {
            let (ids, surls): (Vec<String>, Vec<String>) = pairs.into_iter().unzip();
            sqlx::query(
                "INSERT INTO images (id, source_url) SELECT unnest($1::text[]), unnest($2::text[]) ON CONFLICT (id) DO NOTHING",
            )
            .bind(&ids)
            .bind(&surls)
            .execute(&self.pool)
            .await?;
        }
        let mut out = HashMap::new();
        for u in urls.iter().copied().flatten() {
            let trimmed = u.trim();
            let iid = key_to_id
                .get(u)
                .or_else(|| key_to_id.get(trimmed))
                .cloned()
                .unwrap_or_else(|| PLACEHOLDER_ID.to_owned());
            out.insert(u.to_owned(), iid.clone());
            out.insert(trimmed.to_owned(), iid);
        }
        Ok(out)
    }

    pub async fn store_uploaded_image(
        &self,
        data: &[u8],
        mime: &str,
        source_url: Option<&str>,
    ) -> Result<String, Box<ProblemError>> {
        let image_id = match source_url {
            Some(u) => image_id_for_url(Some(u)),
            None => format!("u{}", &sha256_hex(data)[..31]),
        };
        if image_id == PLACEHOLDER_ID {
            return Err(Box::new(ProblemError::new(
                400,
                "bad_request",
                "cannot overwrite placeholder image",
            )));
        }
        let url_key = source_url
            .map(str::to_owned)
            .unwrap_or_else(|| format!("upload://{image_id}"));

        let raw_owned = data.to_vec();
        let fallback_mime = mime.to_owned();
        let norm =
            tokio::task::spawn_blocking(move || resize_master_to_webp(&raw_owned, 1000)).await;
        let (stored_data, stored_mime, width, height) = match norm {
            Ok(Ok((d, m, w, h))) => (d, m.to_owned(), Some(w as i32), Some(h as i32)),
            _ => (data.to_vec(), fallback_mime, None, None),
        };
        let etag = sha256_hex(&stored_data);

        sqlx::query(
            r#"
            INSERT INTO images
                (id, source_url, mime, data, etag, width, height, fetched_at, created_at, last_accessed_at)
            VALUES
                ($1, $2, $3, $4, $5, $6, $7, NOW(), NOW(), NOW())
            ON CONFLICT (id) DO UPDATE
            SET mime = EXCLUDED.mime, data = EXCLUDED.data, etag = EXCLUDED.etag,
                width = EXCLUDED.width, height = EXCLUDED.height,
                fetched_at = NOW(), last_accessed_at = NOW()
            "#,
        )
        .bind(&image_id)
        .bind(&url_key)
        .bind(&stored_mime)
        .bind(&stored_data)
        .bind(&etag)
        .bind(width)
        .bind(height)
        .execute(&self.pool)
        .await
        .map_err(|e| {
            tracing::error!(error = %e, "failed to store uploaded image");
            Box::new(ProblemError::new(
                500,
                "internal_error",
                "failed to save image",
            ))
        })?;

        self.clear_neg_cached(&image_id);
        let _ = sqlx::query("DELETE FROM image_variants WHERE image_id = $1")
            .bind(&image_id)
            .execute(&self.pool)
            .await;

        Ok(image_id)
    }

    /// Lightweight `(quoted_etag, mime)` lookup for HTTP `304` without reading BLOBs.
    pub async fn get_image_meta(
        &self,
        image_id: &str,
        size: &str,
    ) -> Result<Option<(String, String)>, sqlx::Error> {
        if image_id == PLACEHOLDER_ID {
            let (_, mime, etag) = render_placeholder_png(size);
            return Ok(Some((format!("\"{etag}\""), mime.to_owned())));
        }
        let row = if size == "original" {
            sqlx::query(
                "SELECT etag, mime FROM images WHERE id = $1 AND data IS NOT NULL AND etag IS NOT NULL",
            )
            .bind(image_id)
            .fetch_optional(&self.pool)
            .await?
        } else {
            sqlx::query(
                "SELECT etag, mime FROM image_variants WHERE image_id = $1 AND size = $2 AND etag IS NOT NULL",
            )
            .bind(image_id)
            .bind(size)
            .fetch_optional(&self.pool)
            .await?
        };
        Ok(row.and_then(|r| {
            let etag: Option<String> = r.try_get("etag").ok().flatten();
            let mime: Option<String> = r.try_get("mime").ok().flatten();
            etag.map(|e| {
                (
                    format!("\"{e}\""),
                    mime.unwrap_or_else(|| "image/avif".to_owned()),
                )
            })
        }))
    }

    pub async fn get_image(
        &self,
        image_id: &str,
        size: &str,
    ) -> Result<ImagePayload, Box<ProblemError>> {
        if image_id == PLACEHOLDER_ID {
            let (data, mime, etag) = render_placeholder_png(size);
            return Ok(ImagePayload {
                data,
                mime: mime.to_owned(),
                etag: format!("\"{etag}\""),
                cache_control: "public, max-age=31536000, immutable",
                neg_cache_fallback: false,
            });
        }

        if self.is_neg_cached(image_id) {
            let (data, mime, etag) = render_placeholder_png(size);
            return Ok(ImagePayload {
                data,
                mime: mime.to_owned(),
                etag: format!("\"{etag}\""),
                cache_control: "public, max-age=60",
                neg_cache_fallback: true,
            });
        }

        let (orig_data, orig_mime, orig_etag) = self.load_original(image_id).await?;
        let (final_data, final_mime, final_etag) = if size == "original" {
            (orig_data, orig_mime, orig_etag)
        } else {
            let variant = sqlx::query(
                "SELECT data, mime, etag FROM image_variants WHERE image_id = $1 AND size = $2",
            )
            .bind(image_id)
            .bind(size)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| {
                tracing::error!(error = %e, "image_variants lookup failed");
                Box::new(ProblemError::new(
                    500,
                    "internal_error",
                    "image lookup failed",
                ))
            })?;
            if let Some(v) = variant {
                let d: Vec<u8> = v.try_get("data").unwrap_or_default();
                let m: String = v
                    .try_get("mime")
                    .unwrap_or_else(|_| "image/avif".to_owned());
                let e: String = v.try_get("etag").unwrap_or_else(|_| sha256_hex(&d));
                (d, m, e)
            } else {
                let edge = size_edge(size).unwrap_or(600);
                let src_clone = orig_data.clone();
                let resize_res =
                    tokio::task::spawn_blocking(move || resize_to_max_edge(&src_clone, edge, 60.0))
                        .await
                        .map_err(|e| {
                            Box::new(ProblemError::new(
                                502,
                                "upstream_error",
                                format!("resize join: {e}"),
                            ))
                        })?;
                match resize_res {
                    Ok((d, m, _, _)) => {
                        let e = sha256_hex(&d);
                        let _ = sqlx::query(
                            r#"
                            INSERT INTO image_variants (image_id, size, mime, data, etag)
                            VALUES ($1, $2, $3, $4, $5)
                            ON CONFLICT (image_id, size) DO UPDATE
                            SET mime = EXCLUDED.mime, data = EXCLUDED.data, etag = EXCLUDED.etag
                            "#,
                        )
                        .bind(image_id)
                        .bind(size)
                        .bind(m)
                        .bind(&d)
                        .bind(&e)
                        .execute(&self.pool)
                        .await;
                        (d, m.to_owned(), e)
                    }
                    Err(e) if orig_mime.eq_ignore_ascii_case("image/avif") => {
                        tracing::debug!(
                            image_id,
                            size,
                            error = %e,
                            "serving legacy cached AVIF original without resize (no AVIF decoder)"
                        );
                        (orig_data, orig_mime, orig_etag)
                    }
                    Err(e) => {
                        return Err(Box::new(ProblemError::new(
                            502,
                            "upstream_error",
                            format!("cached image decode failed: {e}"),
                        )));
                    }
                }
            }
        };

        // Fire-and-forget throttled LRU touch.
        let pool = self.pool.clone();
        let iid = image_id.to_owned();
        tokio::spawn(async move {
            let _ = sqlx::query(
                r#"
                UPDATE images SET last_accessed_at = NOW()
                WHERE id = $1
                  AND (last_accessed_at IS NULL OR last_accessed_at < NOW() - INTERVAL '1 hour')
                "#,
            )
            .bind(&iid)
            .execute(&pool)
            .await;
        });

        Ok(ImagePayload {
            data: Bytes::from(final_data),
            mime: final_mime,
            etag: format!("\"{final_etag}\""),
            cache_control: "public, max-age=31536000, immutable",
            neg_cache_fallback: false,
        })
    }

    /// Load raw unresized image bytes for share/embed Monet palette and OG cards.
    pub async fn load_raw_bytes(&self, image_id: &str) -> Option<(Bytes, String)> {
        if image_id.is_empty() || image_id == PLACEHOLDER_ID || self.is_neg_cached(image_id) {
            return None;
        }
        self.load_original(image_id)
            .await
            .ok()
            .map(|(data, mime, _)| (Bytes::from(data), mime))
    }

    async fn load_original(
        &self,
        image_id: &str,
    ) -> Result<(Vec<u8>, String, String), Box<ProblemError>> {
        let row = sqlx::query("SELECT source_url, data, mime, etag FROM images WHERE id = $1")
            .bind(image_id)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| {
                tracing::error!(error = %e, "images lookup failed");
                Box::new(ProblemError::new(
                    500,
                    "internal_error",
                    "image lookup failed",
                ))
            })?;
        let Some(r) = row else {
            return Err(Box::new(ProblemError::new(
                404,
                "not_found",
                "Image not found",
            )));
        };
        let existing_data: Option<Vec<u8>> = r.try_get("data").ok().flatten();
        if let Some(d) = existing_data
            && !d.is_empty()
        {
            let mime: Option<String> = r.try_get("mime").ok().flatten();
            let etag: Option<String> = r.try_get("etag").ok().flatten();
            return Ok((
                d.clone(),
                mime.unwrap_or_else(|| "image/jpeg".to_owned()),
                etag.unwrap_or_else(|| sha256_hex(&d)),
            ));
        }

        let source_url: String = r.try_get("source_url").unwrap_or_default();
        if !source_url.starts_with("http://") && !source_url.starts_with("https://") {
            self.mark_neg_cached(image_id);
            return Err(Box::new(ProblemError::new(
                404,
                "not_found",
                "Image unavailable",
            )));
        }

        let resp = match self
            .http
            .get(&source_url)
            .timeout(Duration::from_secs(20))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => resp,
            _ => {
                self.mark_neg_cached(image_id);
                return Err(Box::new(ProblemError::new(
                    502,
                    "upstream_error",
                    "failed to fetch upstream image",
                )));
            }
        };
        const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
        if let Some(cl) = resp.content_length()
            && cl as usize > MAX_IMAGE_BYTES
        {
            self.mark_neg_cached(image_id);
            return Err(Box::new(ProblemError::new(
                502,
                "upstream_error",
                "upstream image exceeds 20 MiB limit",
            )));
        }
        let mut raw = Vec::new();
        let mut stream = resp.bytes_stream();
        use futures_util::StreamExt as _;
        while let Some(chunk) = stream.next().await {
            let Ok(bytes) = chunk else {
                self.mark_neg_cached(image_id);
                return Err(Box::new(ProblemError::new(
                    502,
                    "upstream_error",
                    "upstream image stream failed",
                )));
            };
            if raw.len() + bytes.len() > MAX_IMAGE_BYTES {
                self.mark_neg_cached(image_id);
                return Err(Box::new(ProblemError::new(
                    502,
                    "upstream_error",
                    "upstream image exceeds 20 MiB limit",
                )));
            }
            raw.extend_from_slice(&bytes);
        }
        if raw.is_empty() {
            self.mark_neg_cached(image_id);
            return Err(Box::new(ProblemError::new(
                502,
                "upstream_error",
                "upstream returned empty image",
            )));
        }
        let raw_clone = raw.clone();
        let (stored_data, stored_mime, width, height) = match tokio::task::spawn_blocking(
            move || resize_master_to_webp(&raw_clone, 1000),
        )
        .await
        {
            Ok(Ok((d, m, w, h))) => (d, m.to_owned(), Some(w as i32), Some(h as i32)),
            _ => {
                self.mark_neg_cached(image_id);
                return Err(Box::new(ProblemError::new(
                    502,
                    "upstream_error",
                    "upstream image decode failed",
                )));
            }
        };
        let etag = sha256_hex(&stored_data);
        let _ = sqlx::query(
            r#"
            UPDATE images
            SET data = $2, mime = $3, etag = $4, width = $5, height = $6,
                fetched_at = NOW(), last_accessed_at = NOW()
            WHERE id = $1
            "#,
        )
        .bind(image_id)
        .bind(&stored_data)
        .bind(&stored_mime)
        .bind(&etag)
        .bind(width)
        .bind(height)
        .execute(&self.pool)
        .await;

        Ok((stored_data, stored_mime, etag))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_png_is_valid_and_deterministic() {
        let (b1, m1, e1) = render_placeholder_png("md");
        let (b2, m2, e2) = render_placeholder_png("md");
        assert_eq!(m1, "image/png");
        assert_eq!(m2, "image/png");
        assert_eq!(e1, e2);
        assert_eq!(b1, b2);
        assert!(b1.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(b1.len() > 500);
    }

    #[test]
    fn resize_and_encode_roundtrips_decodable_image() {
        let img = RgbImage::from_fn(240, 120, |x, y| Rgb([x as u8, y as u8, 128]));
        let mut png_bytes = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png_bytes), ImageFormat::Png)
            .expect("png");
        let (encoded, mime, w, h) =
            resize_to_max_edge(&png_bytes, 120, 65.0).expect("resize/encode");
        assert_eq!((w, h), (120, 60));
        assert!(mime == "image/avif" || mime == "image/webp");
        assert!(!encoded.is_empty());
    }

    #[test]
    fn master_webp_roundtrips_into_resized_avif_variant() {
        let img = RgbImage::from_fn(400, 400, |x, y| Rgb([x as u8, y as u8, 200]));
        let mut png_bytes = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png_bytes), ImageFormat::Png)
            .expect("png");
        let (master, master_mime, mw, mh) =
            resize_master_to_webp(&png_bytes, 1000).expect("master webp");
        assert_eq!(master_mime, "image/webp");
        assert_eq!((mw, mh), (400, 400));

        let (variant, var_mime, vw, vh) =
            resize_to_max_edge(&master, 300, 60.0).expect("variant resize from webp master");
        assert_eq!((vw, vh), (300, 300));
        assert!(var_mime == "image/avif" || var_mime == "image/webp");
        assert!(!variant.is_empty());
    }
}
