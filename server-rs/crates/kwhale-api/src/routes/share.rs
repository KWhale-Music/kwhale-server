//! Public `/share/*` Material 3 SSR pages, OG cards, static assets, redirects & `/v1/share`.

use askama::Template;
use axum::Json;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::header::{
    CACHE_CONTROL, CONTENT_TYPE, ETAG, HeaderValue, IF_NONE_MATCH, LOCATION, VARY,
};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{Html, IntoResponse, Response};
use chrono::Local;
use kwhale_media::images::PLACEHOLDER_ID;
use kwhale_media::share_card::{MonetTokens, PaletteSeed, ShareCardInput, build_monet_tokens};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::assets;
use crate::error::{ApiError, AppJson};
use crate::extractors::{AuthUser, parse_id};
use crate::routes::images::etag_matches;
use crate::share_service::{
    self, ShareError, ShareRecord, android_intent_uri, deep_link_for, request_origin,
};
use crate::state::AppState;

const COPY_SVG: &str = r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z" fill="currentColor"/></svg>"#;

const SHARE_SVG: &str = r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M18 16.08c-.76 0-1.44.3-1.96.77L8.91 12.7c.05-.23.09-.46.09-.7s-.04-.47-.09-.7l7.05-4.11c.54.5 1.25.81 2.04.81 1.66 0 3-1.34 3-3s-1.34-3-3-3-3 1.34-3 3c0 .24.04.47.09.7L8.04 9.81C7.5 9.31 6.79 9 6 9c-1.66 0-3 1.34-3 3s1.34 3 3 3c.79 0 1.5-.31 2.04-.81l7.12 4.16c-.05.21-.08.43-.08.65 0 1.61 1.31 2.92 2.92 2.92 1.61 0 2.92-1.31 2.92-2.92s-1.31-2.92-2.92-2.92z" fill="currentColor"/></svg>"#;

const OPEN_EXT_SVG: &str = r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M19 19H5V5h7V3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14c1.1 0 2-.9 2-2v-7h-2v7zM14 3v2h3.59l-9.83 9.83 1.41 1.41L19 6.41V10h2V3h-7z" fill="currentColor"/></svg>"#;

pub(crate) const FONT_FACE_CSS: &str = r#"@font-face {
  font-family: 'Roboto';
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url('/share/static/fonts/roboto-cyrillic-400-normal.woff2') format('woff2');
  unicode-range: U+0301,U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116;
}
@font-face {
  font-family: 'Roboto';
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url('/share/static/fonts/roboto-latin-400-normal.woff2') format('woff2');
  unicode-range: U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD;
}
@font-face {
  font-family: 'Roboto';
  font-style: normal;
  font-weight: 500;
  font-display: swap;
  src: url('/share/static/fonts/roboto-cyrillic-500-normal.woff2') format('woff2');
  unicode-range: U+0301,U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116;
}
@font-face {
  font-family: 'Roboto';
  font-style: normal;
  font-weight: 500;
  font-display: swap;
  src: url('/share/static/fonts/roboto-latin-500-normal.woff2') format('woff2');
  unicode-range: U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD;
}
@font-face {
  font-family: 'Roboto';
  font-style: normal;
  font-weight: 700;
  font-display: swap;
  src: url('/share/static/fonts/roboto-cyrillic-700-normal.woff2') format('woff2');
  unicode-range: U+0301,U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116;
}
@font-face {
  font-family: 'Roboto';
  font-style: normal;
  font-weight: 700;
  font-display: swap;
  src: url('/share/static/fonts/roboto-latin-700-normal.woff2') format('woff2');
  unicode-range: U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD;
}"#;

const SHARE_BASE_CSS: &str = r#":root {
  --brand: #1A6BFF;
  --brand-hover: #2E7BFF;
  --brand-text: #60A5FA;
  --bg-page: #0B0F17;
  --bg-card: #151B26;
  --bg-row-hover: #1B2332;
  --border: rgba(255, 255, 255, 0.09);
  --border-strong: rgba(255, 255, 255, 0.16);
  --text-primary: #F1F5F9;
  --text-secondary: #8B98AB;
  --text-muted: #64748B;
}
*, *::before, *::after { box-sizing: border-box; }
html, body { margin: 0; padding: 0; min-height: 100%; }
body {
  background-color: var(--bg-page);
  background-image: radial-gradient(ellipse 80% 420px at 50% 0%, rgba(26, 107, 255, 0.16) 0%, transparent 72%);
  background-repeat: no-repeat;
  color: var(--text-primary);
  font-family: 'Inter', 'Roboto', system-ui, -apple-system, 'Segoe UI', sans-serif;
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
}
.shell {
  width: 100%;
  max-width: 440px;
  margin: 0 auto;
  padding: max(18px, env(safe-area-inset-top)) 16px max(28px, env(safe-area-inset-bottom));
}
.share-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 22px;
  overflow: hidden;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
}
.topbar {
  height: 58px;
  padding: 0 18px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  border-bottom: 1px solid var(--border);
}
.brand {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  text-decoration: none;
  color: var(--text-primary);
  font-weight: 700;
  font-size: 17px;
  letter-spacing: -0.02em;
}
.brand-badge {
  width: 30px;
  height: 30px;
  border-radius: 9px;
  background: var(--brand);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.brand-mark-img {
  width: 18px;
  height: 18px;
  display: block;
}
.topbar-action {
  width: 36px;
  height: 36px;
  border: 0;
  border-radius: 10px;
  background: transparent;
  color: var(--text-secondary);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: background-color 140ms ease, color 140ms ease;
}
.topbar-action:hover {
  background: var(--bg-row-hover);
  color: var(--text-primary);
}
.topbar-action svg {
  width: 20px;
  height: 20px;
  display: block;
}
.hero {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  padding: 26px 22px 22px;
}
.art-frame {
  position: relative;
  width: min(210px, 60vw);
  aspect-ratio: 1 / 1;
  border-radius: 16px;
  background: #0E131D;
  border: 1px solid var(--border);
  margin-bottom: 20px;
  overflow: hidden;
  box-shadow: 0 14px 32px rgba(0, 0, 0, 0.4);
}
.art-frame.is-artist {
  border-radius: 9999px;
}
.art-img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
h1 {
  margin: 0;
  font-size: clamp(22px, 5.5vw, 26px);
  line-height: 1.2;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text-primary);
  max-width: 100%;
  word-break: break-word;
}
.subtitle {
  margin: 6px 0 0;
  font-size: 15px;
  line-height: 21px;
  font-weight: 500;
  color: var(--text-secondary);
}
.meta {
  margin: 6px 0 0;
  font-size: 13px;
  line-height: 19px;
  color: var(--text-muted);
}
.actions {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-top: 22px;
  width: 100%;
}
.btn {
  width: 100%;
  height: 46px;
  padding: 0 18px;
  border-radius: 12px;
  font-family: inherit;
  font-size: 14.5px;
  font-weight: 600;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 9px;
  cursor: pointer;
  transition: background-color 140ms ease, border-color 140ms ease, transform 100ms ease;
}
.btn:active { transform: scale(0.99); }
.btn-primary {
  background: var(--brand);
  color: #FFFFFF;
  border: 1px solid var(--brand);
}
.btn-primary:hover {
  background: var(--brand-hover);
  border-color: var(--brand-hover);
}
.btn-outline {
  background: transparent;
  color: var(--text-primary);
  border: 1px solid var(--border-strong);
}
.btn-outline:hover {
  background: var(--bg-row-hover);
  border-color: rgba(255, 255, 255, 0.24);
}
.btn-icon-svg {
  width: 17px;
  height: 17px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.btn-icon-svg svg { width: 17px; height: 17px; display: block; }
.dest-section {
  border-top: 1px solid var(--border);
  padding: 16px 0 8px;
}
.dest-heading {
  margin: 0;
  padding: 0 22px 8px;
  font-size: 12.5px;
  line-height: 18px;
  font-weight: 600;
  color: var(--text-secondary);
}
.dest-list {
  display: flex;
  flex-direction: column;
}
.dest-row {
  display: flex;
  align-items: center;
  gap: 13px;
  padding: 11px 22px;
  text-decoration: none;
  color: var(--text-primary);
  border-top: 1px solid rgba(255, 255, 255, 0.05);
  transition: background-color 120ms ease;
}
.dest-row:first-child { border-top: 0; }
.dest-row:hover { background: var(--bg-row-hover); }
.dest-icon-wrap {
  width: 28px;
  height: 28px;
  border-radius: 7px;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.dest-icon-svg {
  width: 28px;
  height: 28px;
  display: block;
}
.dest-text {
  min-width: 0;
  flex: 1;
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
}
.dest-name {
  font-size: 14.5px;
  font-weight: 500;
  color: var(--text-primary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.dest-sub {
  font-size: 11.5px;
  color: var(--text-muted);
  white-space: nowrap;
  flex-shrink: 0;
}
.support-exact {
  color: var(--brand-text);
}
.dest-end-svg {
  width: 17px;
  height: 17px;
  color: var(--text-secondary);
  opacity: 0.75;
  flex-shrink: 0;
  display: inline-flex;
}
.dest-end-svg svg { width: 17px; height: 17px; display: block; }
.empty-dest {
  margin: 0;
  padding: 10px 22px 18px;
  font-size: 13.5px;
  color: var(--text-secondary);
}
.status-card {
  padding: 36px 24px;
  text-align: center;
  display: flex;
  flex-direction: column;
  align-items: center;
}
.status-badge {
  width: 58px;
  height: 58px;
  border-radius: 16px;
  background: var(--brand);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 18px;
  box-shadow: 0 12px 28px rgba(26, 107, 255, 0.3);
}
.footnote {
  margin: 14px 8px 0;
  text-align: center;
  font-size: 12px;
  line-height: 18px;
  color: var(--text-muted);
}
.snackbar {
  position: fixed;
  left: 50%;
  bottom: max(20px, env(safe-area-inset-bottom));
  transform: translate(-50%, 16px);
  opacity: 0;
  pointer-events: none;
  background: #F1F5F9;
  color: #0F172A;
  padding: 10px 18px;
  border-radius: 12px;
  font-size: 13.5px;
  font-weight: 600;
  box-shadow: 0 12px 30px rgba(0, 0, 0, 0.4);
  transition: opacity 160ms ease, transform 180ms cubic-bezier(0.2, 0, 0, 1);
  z-index: 20;
  max-width: calc(100vw - 32px);
  text-align: center;
}
.snackbar.show {
  opacity: 1;
  transform: translate(-50%, 0);
}
@media (prefers-reduced-motion: reduce) {
  .snackbar { transition: none !important; }
}"#;

pub(crate) fn json_script_safe<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value)
        .unwrap_or_else(|_| "null".to_owned())
        .replace("</", "<\\/")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

fn token_css_auto(tokens: &MonetTokens) -> String {
    let dark = tokens.css_vars("dark");
    let light = tokens.css_vars("light");
    format!(
        ":root {{ color-scheme: dark light; {dark}; }}\n@media (prefers-color-scheme: light) {{ :root {{ {light}; }} }}"
    )
}

fn build_share_css(tokens: &MonetTokens) -> String {
    format!(
        "{FONT_FACE_CSS}\n{}\n{SHARE_BASE_CSS}",
        token_css_auto(tokens)
    )
}

fn kind_label(kind: &str) -> &'static str {
    match kind {
        "track" => "Трек",
        "album" => "Альбом",
        "artist" => "Исполнитель",
        _ => "Релиз",
    }
}

fn og_type(kind: &str) -> &'static str {
    match kind {
        "track" => "music.song",
        "album" => "music.album",
        "artist" => "profile",
        _ => "website",
    }
}

fn format_meta_line(rec: &ShareRecord) -> String {
    let mut parts = vec![kind_label(&rec.kind).to_owned()];
    if let Some(meta) = rec.meta.as_deref().filter(|m| !m.is_empty()) {
        parts.push(meta.to_owned());
    } else if rec.kind == "artist" {
        parts.push("KWhale".to_owned());
    }
    parts.join(" · ")
}

#[derive(Template)]
#[template(path = "share_landing.html")]
struct ShareLandingTemplate {
    css: String,
}

#[derive(Template)]
#[template(path = "share_status.html")]
struct ShareStatusTemplate {
    title: String,
    body: String,
    css: String,
}

struct SharePlatformVm {
    go_href: String,
    icon_svg: String,
    label: String,
    support_cls: &'static str,
    status_label: &'static str,
}

#[derive(Template)]
#[template(path = "share_page.html")]
struct SharePageTemplate {
    og_title: String,
    og_desc: String,
    og_type: &'static str,
    share_url: String,
    card_url: String,
    cover_url: String,
    deep_link: String,
    css: String,
    share_svg: &'static str,
    copy_svg: &'static str,
    open_ext_svg: &'static str,
    art_class: &'static str,
    title: String,
    subtitle: Option<String>,
    meta_line: String,
    platforms: Vec<SharePlatformVm>,
    expires_label: String,
    share_url_json: String,
    share_title_json: String,
    deep_link_json: String,
    intent_uri_json: String,
}

fn render_status_page(title: &str, body: &str, status: StatusCode) -> Response {
    let tokens = build_monet_tokens(PaletteSeed {
        hue_deg: 214.0,
        saturation: 0.45,
    });
    let tpl = ShareStatusTemplate {
        title: title.to_owned(),
        body: body.to_owned(),
        css: build_share_css(&tokens),
    };
    let html = tpl.render().unwrap_or_else(|_| title.to_owned());
    let mut resp = (status, Html(html)).into_response();
    resp.headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

fn share_err_to_api(err: ShareError) -> ApiError {
    match err {
        ShareError::NotFound => ApiError::not_found("Share link not found"),
        ShareError::Expired => ApiError::new(410, "share_expired", "Share link has expired"),
        ShareError::Internal(msg) => ApiError::internal(msg),
    }
}

#[derive(Debug, Deserialize)]
pub struct ShareCreateRequest {
    #[serde(default = "default_track_kind")]
    pub kind: String,
    pub id: String,
}

fn default_track_kind() -> String {
    "track".to_owned()
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SharePlatformDto {
    pub platform: String,
    pub label: String,
    pub url: String,
    pub go_url: String,
    pub exact: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShareLinkDto {
    pub id: String,
    pub kind: String,
    pub entity_id: String,
    pub title: String,
    pub subtitle: Option<String>,
    pub meta: Option<String>,
    pub image_id: String,
    pub share_url: String,
    pub card_url: String,
    pub cover_url: String,
    pub deep_link: String,
    pub expires_at: String,
    pub ttl_days: i64,
    pub clicks_total: i64,
    pub platforms: Vec<SharePlatformDto>,
}

fn to_dto(rec: ShareRecord, origin: &str, ttl_days: i64) -> ShareLinkDto {
    let deep_link = deep_link_for(&rec.kind, rec.entity_id);
    let share_url = format!("{origin}/share/s/{}", rec.id);
    let card_url = format!("{origin}/share/card/{}.png", rec.id);
    let cover_url = format!("{origin}/share/cover/{}", rec.id);
    let platforms = rec
        .platforms
        .into_iter()
        .map(|p| {
            let go_url = format!("{origin}/share/go/{}/{}", rec.id, p.platform);
            SharePlatformDto {
                platform: p.platform,
                label: p.label,
                url: p.url,
                go_url,
                exact: p.exact,
            }
        })
        .collect();
    ShareLinkDto {
        id: rec.id,
        kind: rec.kind,
        entity_id: rec.entity_id.to_string(),
        title: rec.title,
        subtitle: rec.subtitle,
        meta: rec.meta,
        image_id: rec.image_id,
        share_url,
        card_url,
        cover_url,
        deep_link,
        expires_at: rec.expires_at.to_rfc3339(),
        ttl_days,
        clicks_total: rec.clicks_total,
        platforms,
    }
}

/// `POST /v1/share`
pub async fn create_share(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    headers: HeaderMap,
    uri: Uri,
    AppJson(body): AppJson<ShareCreateRequest>,
) -> Result<Json<ShareLinkDto>, ApiError> {
    if !matches!(body.kind.as_str(), "track" | "album" | "artist") {
        return Err(ApiError::bad_request("kind must be track, album or artist"));
    }
    if body.id.is_empty() || body.id.len() > 64 {
        return Err(ApiError::bad_request("id length must be 1..=64"));
    }
    let entity_id = parse_id(&body.id, &format!("{}Id", body.kind))?;
    let rec = share_service::create_or_refresh_share(
        &state.pool,
        &state.images,
        &state.settings,
        &body.kind,
        entity_id,
        Some(user.id),
    )
    .await
    .map_err(share_err_to_api)?;
    let origin = request_origin(&headers, &uri);
    Ok(Json(to_dto(
        rec,
        &origin,
        state.settings.share_link_ttl_days,
    )))
}

/// `GET /v1/share/{shareId}`
pub async fn get_share_details(
    State(state): State<AppState>,
    AuthUser(_user): AuthUser,
    Path(share_id): Path<String>,
    headers: HeaderMap,
    uri: Uri,
) -> Result<Json<ShareLinkDto>, ApiError> {
    let rec = share_service::get_share(&state.pool, &share_id)
        .await
        .map_err(share_err_to_api)?;
    let origin = request_origin(&headers, &uri);
    Ok(Json(to_dto(
        rec,
        &origin,
        state.settings.share_link_ttl_days,
    )))
}

/// `GET /share/static/{*asset_path}`
pub async fn share_static_asset(
    State(state): State<AppState>,
    Path(asset_path): Path<String>,
    headers: HeaderMap,
) -> Response {
    let Some((data, mime)) =
        assets::get_share_asset_with_dir(state.settings.webui_dir.as_deref(), &asset_path)
    else {
        let mut resp = Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Body::empty())
            .unwrap();
        resp.headers_mut()
            .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
        return resp;
    };
    let digest = Sha256::digest(&data);
    let etag_raw = hex::encode(digest);
    let etag_short = &etag_raw[..16];
    let etag_hdr = format!("\"{etag_short}\"");
    let inm = headers.get(IF_NONE_MATCH).and_then(|v| v.to_str().ok());
    if etag_matches(inm, &etag_hdr) {
        let mut resp = Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .body(Body::empty())
            .unwrap();
        resp.headers_mut().insert(
            CACHE_CONTROL,
            HeaderValue::from_static("public, max-age=86400"),
        );
        if let Ok(hv) = HeaderValue::from_str(&etag_hdr) {
            resp.headers_mut().insert(ETAG, hv);
        }
        return resp;
    }
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .body(Body::from(data))
        .unwrap();
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(mime));
    resp.headers_mut().insert(
        CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    if let Ok(hv) = HeaderValue::from_str(&etag_hdr) {
        resp.headers_mut().insert(ETAG, hv);
    }
    resp
}

/// `GET /share` and `GET /share/`
pub async fn share_landing() -> Response {
    let tokens = build_monet_tokens(PaletteSeed {
        hue_deg: 214.0,
        saturation: 0.52,
    });
    let tpl = ShareLandingTemplate {
        css: build_share_css(&tokens),
    };
    let html = tpl.render().unwrap_or_else(|_| "KWhale Share".to_owned());
    let mut resp = (StatusCode::OK, Html(html)).into_response();
    resp.headers_mut().insert(
        CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=300"),
    );
    resp
}

/// `GET /share/health`
pub async fn share_health(State(state): State<AppState>) -> Response {
    let mut resp = Json(serde_json::json!({
        "status": "ok",
        "service": "kwhale-share",
        "ttlDays": state.settings.share_link_ttl_days,
    }))
    .into_response();
    resp.headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

/// `GET /share/s/{share_id}`
pub async fn share_page(
    State(state): State<AppState>,
    Path(share_id): Path<String>,
    headers: HeaderMap,
    uri: Uri,
) -> Response {
    let rec = match share_service::get_share(&state.pool, &share_id).await {
        Ok(r) => r,
        Err(ShareError::Expired) => {
            return render_status_page(
                "Ссылка устарела",
                &format!(
                    "Срок действия короткой ссылки ({} дн.) истёк. Попросите отправить её ещё раз из KWhale.",
                    state.settings.share_link_ttl_days
                ),
                StatusCode::GONE,
            );
        }
        Err(ShareError::NotFound) | Err(ShareError::Internal(_)) => {
            return render_status_page(
                "Ссылка не найдена",
                "Проверьте адрес или запросите актуальную ссылку из приложения KWhale.",
                StatusCode::NOT_FOUND,
            );
        }
    };

    let origin = request_origin(&headers, &uri);
    let share_url = format!("{origin}/share/s/{}", rec.id);
    let card_url = format!("{origin}/share/card/{}.png", rec.id);
    let cover_url = format!("{origin}/share/cover/{}", rec.id);
    let deep_link = deep_link_for(&rec.kind, rec.entity_id);
    let intent_uri = android_intent_uri(&rec.kind, rec.entity_id, &share_url);

    let seed_text = rec.subtitle.as_deref().unwrap_or(&rec.title);
    let tokens = state
        .share_cards
        .get_monet_tokens(&state.images, &rec.image_id, seed_text)
        .await;
    let css = build_share_css(&tokens);

    let og_title = match rec.subtitle.as_deref().filter(|s| !s.is_empty()) {
        Some(sub) if rec.kind != "artist" => format!("{sub} — {}", rec.title),
        _ => rec.title.clone(),
    };
    let meta_line = format_meta_line(&rec);
    let top_labels = rec
        .platforms
        .iter()
        .take(4)
        .map(|p| p.label.as_str())
        .collect::<Vec<_>>()
        .join(" · ");
    let og_desc = if top_labels.is_empty() {
        meta_line.clone()
    } else {
        format!("{meta_line} · {top_labels}")
    };
    let expires_label = rec
        .expires_at
        .with_timezone(&Local)
        .format("%d.%m.%Y")
        .to_string();

    let platforms = rec
        .platforms
        .iter()
        .map(|p| SharePlatformVm {
            go_href: format!("/share/go/{}/{}", rec.id, p.platform),
            icon_svg: assets::load_platform_svg_with_dir(
                state.settings.webui_dir.as_deref(),
                &p.platform,
            ),
            label: p.label.clone(),
            support_cls: if p.exact { "support-exact" } else { "" },
            status_label: if p.exact {
                "Точная ссылка"
            } else {
                "Поиск по названию"
            },
        })
        .collect();

    let subtitle = rec
        .subtitle
        .clone()
        .filter(|s| !s.is_empty() && (rec.kind != "artist" || s != "Исполнитель"));
    let art_class = if rec.kind == "artist" {
        "art-frame is-artist"
    } else {
        "art-frame"
    };

    let tpl = SharePageTemplate {
        share_url_json: json_script_safe(&share_url),
        share_title_json: json_script_safe(&og_title),
        deep_link_json: json_script_safe(&deep_link),
        intent_uri_json: json_script_safe(&intent_uri),
        og_title,
        og_desc,
        og_type: og_type(&rec.kind),
        share_url,
        card_url,
        cover_url,
        deep_link,
        css,
        share_svg: SHARE_SVG,
        copy_svg: COPY_SVG,
        open_ext_svg: OPEN_EXT_SVG,
        art_class,
        title: rec.title,
        subtitle,
        meta_line,
        platforms,
        expires_label,
    };

    let html = tpl
        .render()
        .unwrap_or_else(|e| format!("template error: {e}"));
    let mut resp = (StatusCode::OK, Html(html)).into_response();
    resp.headers_mut().insert(
        CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=300, s-maxage=600"),
    );
    resp.headers_mut()
        .insert(VARY, HeaderValue::from_static("Accept-Encoding"));
    resp
}

/// `GET /share/card/{share_id}.png|.jpg`
pub async fn share_card_image(
    State(state): State<AppState>,
    Path(card_file): Path<String>,
    headers: HeaderMap,
    uri: Uri,
) -> Response {
    let lower = card_file.to_ascii_lowercase();
    let (share_id, fmt) = if lower.ends_with(".png") {
        (&card_file[..card_file.len() - 4], "png")
    } else if lower.ends_with(".jpg") {
        (&card_file[..card_file.len() - 4], "jpg")
    } else {
        let mut resp = Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Body::empty())
            .unwrap();
        resp.headers_mut()
            .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
        return resp;
    };

    let rec = match share_service::get_share(&state.pool, share_id).await {
        Ok(r) => r,
        Err(ShareError::Expired) => {
            let mut resp = Response::builder()
                .status(StatusCode::GONE)
                .body(Body::empty())
                .unwrap();
            resp.headers_mut()
                .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
            return resp;
        }
        Err(_) => {
            let mut resp = Response::builder()
                .status(StatusCode::NOT_FOUND)
                .body(Body::empty())
                .unwrap();
            resp.headers_mut()
                .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
            return resp;
        }
    };

    let input = ShareCardInput {
        id: rec.id.clone(),
        kind: rec.kind.clone(),
        title: rec.title.clone(),
        subtitle: rec.subtitle.clone(),
        meta: rec.meta.clone(),
        image_id: rec.image_id.clone(),
        updated_at: rec.updated_at.to_rfc3339(),
        platform_labels: rec.platforms.iter().map(|p| p.label.clone()).collect(),
        origin: request_origin(&headers, &uri),
    };

    let logo_override = assets::kwhale_logo_png_with_dir(state.settings.webui_dir.as_deref());
    let (raw, mime, etag) = match state
        .share_cards
        .render_share_card(&state.images, input, logo_override.as_deref(), fmt)
        .await
    {
        Ok(entry) => entry,
        Err(err) => {
            tracing::error!(share_id, error = %err, "failed to render OG share card");
            return Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .body(Body::empty())
                .unwrap();
        }
    };

    let etag_hdr = format!("\"{etag}\"");
    let inm = headers.get(IF_NONE_MATCH).and_then(|v| v.to_str().ok());
    if etag_matches(inm, &etag_hdr) {
        let mut resp = Response::builder()
            .status(StatusCode::NOT_MODIFIED)
            .body(Body::empty())
            .unwrap();
        resp.headers_mut().insert(
            CACHE_CONTROL,
            HeaderValue::from_static("public, max-age=86400"),
        );
        if let Ok(hv) = HeaderValue::from_str(&etag_hdr) {
            resp.headers_mut().insert(ETAG, hv);
        }
        return resp;
    }

    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .body(Body::from(raw))
        .unwrap();
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(mime));
    resp.headers_mut().insert(
        CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    if let Ok(hv) = HeaderValue::from_str(&etag_hdr) {
        resp.headers_mut().insert(ETAG, hv);
    }
    resp
}

/// `GET /share/cover/{share_id}`
pub async fn share_cover_image(
    State(state): State<AppState>,
    Path(share_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let rec = match share_service::get_share(&state.pool, &share_id).await {
        Ok(r) => r,
        Err(ShareError::Expired) => {
            let mut resp = Response::builder()
                .status(StatusCode::GONE)
                .body(Body::empty())
                .unwrap();
            resp.headers_mut()
                .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
            return resp;
        }
        Err(_) => {
            let mut resp = Response::builder()
                .status(StatusCode::NOT_FOUND)
                .body(Body::empty())
                .unwrap();
            resp.headers_mut()
                .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
            return resp;
        }
    };

    if let Some((data, mime)) = state.images.load_raw_bytes(&rec.image_id).await {
        let digest = hex::encode(Sha256::digest(&data));
        let etag_hdr = format!("\"{}\"", &digest[..32]);
        let inm = headers.get(IF_NONE_MATCH).and_then(|v| v.to_str().ok());
        if etag_matches(inm, &etag_hdr) {
            let mut resp = Response::builder()
                .status(StatusCode::NOT_MODIFIED)
                .body(Body::empty())
                .unwrap();
            resp.headers_mut().insert(
                CACHE_CONTROL,
                HeaderValue::from_static("public, max-age=86400, immutable"),
            );
            if let Ok(hv) = HeaderValue::from_str(&etag_hdr) {
                resp.headers_mut().insert(ETAG, hv);
            }
            return resp;
        }
        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .body(Body::from(data))
            .unwrap();
        if let Ok(hv) = HeaderValue::from_str(&mime) {
            resp.headers_mut().insert(CONTENT_TYPE, hv);
        }
        resp.headers_mut().insert(
            CACHE_CONTROL,
            HeaderValue::from_static("public, max-age=86400, immutable"),
        );
        if let Ok(hv) = HeaderValue::from_str(&etag_hdr) {
            resp.headers_mut().insert(ETAG, hv);
        }
        return resp;
    }

    match state.images.get_image(PLACEHOLDER_ID, "md").await {
        Ok(payload) => {
            let mut resp = Response::builder()
                .status(StatusCode::OK)
                .body(Body::from(payload.data))
                .unwrap();
            if let Ok(hv) = HeaderValue::from_str(&payload.mime) {
                resp.headers_mut().insert(CONTENT_TYPE, hv);
            }
            if let Ok(hv) = HeaderValue::from_str(&payload.etag) {
                resp.headers_mut().insert(ETAG, hv);
            }
            resp.headers_mut().insert(
                CACHE_CONTROL,
                HeaderValue::from_static(payload.cache_control),
            );
            resp
        }
        Err(_) => Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Body::empty())
            .unwrap(),
    }
}

/// `GET /share/go/{share_id}/{platform}`
pub async fn share_redirect(
    State(state): State<AppState>,
    Path((share_id, platform)): Path<(String, String)>,
) -> Response {
    match share_service::record_click(&state.pool, &share_id, &platform).await {
        Ok(target) => {
            let mut resp = Response::builder()
                .status(StatusCode::FOUND)
                .body(Body::empty())
                .unwrap();
            resp.headers_mut()
                .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
            if let Ok(hv) = HeaderValue::from_str(&target) {
                resp.headers_mut().insert(LOCATION, hv);
            } else {
                return render_status_page(
                    "Переход недоступен",
                    "Площадка или ссылка не найдена.",
                    StatusCode::NOT_FOUND,
                );
            }
            resp
        }
        Err(ShareError::Expired) => render_status_page(
            "Ссылка устарела",
            "Срок действия ссылки истёк.",
            StatusCode::GONE,
        ),
        Err(ShareError::NotFound) | Err(ShareError::Internal(_)) => render_status_page(
            "Переход недоступен",
            "Площадка или ссылка не найдена.",
            StatusCode::NOT_FOUND,
        ),
    }
}
