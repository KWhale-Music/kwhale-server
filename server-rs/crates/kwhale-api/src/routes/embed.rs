//! Public `/share/embed/*` iframe widgets and admin `/admin/api/embeds*` management routes.

use askama::Template;
use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Path, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_SECURITY_POLICY, HeaderValue, LOCATION, VARY};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{Html, IntoResponse, Response};
use chrono::Utc;
use kwhale_core::auth::sign_media_path;
use kwhale_media::share_card::{MonetTokens, PaletteSeed, build_monet_tokens};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

use crate::embed_service::{self, EmbedError, frame_ancestors_csp};
use crate::error::{ApiError, AppJson, AppQuery};
use crate::extractors::AdminUser;
use crate::routes::share::{FONT_FACE_CSS, json_script_safe};
use crate::share_service::{self, format_duration, request_origin};
use crate::state::AppState;

const PLAY_SVG: &str = r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.14v13.72a1 1 0 0 0 1.52.85l10.6-6.86a1 1 0 0 0 0-1.7L9.52 4.29A1 1 0 0 0 8 5.14z" fill="currentColor"/></svg>"#;
const PAUSE_SVG: &str = r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5h3.5v14H7V5zm6.5 0H17v14h-3.5V5z" fill="currentColor"/></svg>"#;
const PREV_SVG: &str = r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6h2v12H6V6zm3.5 6l8.5 6V6l-8.5 6z" fill="currentColor"/></svg>"#;
const NEXT_SVG: &str = r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 18l8.5-6L6 6v12zM16 6v12h2V6h-2z" fill="currentColor"/></svg>"#;
const SHUFFLE_SVG: &str = r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M16 3h5v5h-2V6.41l-4.29 4.3-1.42-1.42L17.59 5H16V3zM4 6h4.59l11 11H21v2h-5.41l-11-11H4V6zm12 12v-2h1.59l-3.3-3.29 1.42-1.42L19 14.59V13h2v5h-5zM4 18h4.59l3.29-3.29 1.42 1.42L9.41 20H4v-2z" fill="currentColor"/></svg>"#;
const REPEAT_SVG: &str = r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7h10v3l4-4-4-4v3H5v6h2V7zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2v4z" fill="currentColor"/></svg>"#;
const VOL_SVG: &str = r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3A4.5 4.5 0 0 0 14 7.97v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z" fill="currentColor"/></svg>"#;
const MUTE_SVG: &str = r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M16.5 12A4.5 4.5 0 0 0 14 7.97v2.21l2.45 2.45c.03-.2.05-.41.05-.63zm2.5 0c0 .94-.2 1.82-.54 2.64l1.51 1.51C20.63 14.91 21 13.5 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71zM4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93-2.25 1.18v2.06c1.38-.31 2.63-.95 3.69-1.81L19.73 21 21 19.73l-9-9L4.27 3zM12 4L9.91 6.09 12 8.18V4z" fill="currentColor"/></svg>"#;

const EMBED_BASE_CSS: &str = r#"*, *::before, *::after { box-sizing: border-box; }
:root {
  --brand: #1A6BFF;
  --brand-hover: #2E7BFF;
  --brand-text: #60A5FA;
  --brand-tint: rgba(26, 107, 255, 0.22);
  --bg-card: #151B26;
  --bg-hover: rgba(255, 255, 255, 0.06);
  --border: rgba(255, 255, 255, 0.09);
  --text-primary: #F1F5F9;
  --text-secondary: #8B98AB;
  --text-muted: #64748B;
  --track-bg: rgba(255, 255, 255, 0.16);
}
html, body {
  margin: 0;
  padding: 0;
  width: 100%;
  height: 100%;
  overflow: hidden;
  background: transparent;
  color: var(--text-primary);
  font-family: 'Inter', 'Roboto', system-ui, -apple-system, 'Segoe UI', sans-serif;
  -webkit-font-smoothing: antialiased;
}
.widget {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 16px;
  overflow: hidden;
  position: relative;
}
.top {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 16px 18px 10px;
  min-width: 0;
  flex-shrink: 0;
}
.widget.is-full .top {
  align-items: stretch;
  padding: 18px 18px 12px;
}
.cover-wrap {
  position: relative;
  width: 104px;
  height: 104px;
  flex-shrink: 0;
  border-radius: 12px;
  background: #0E131D;
  border: 1px solid var(--border);
  overflow: hidden;
  cursor: pointer;
  padding: 0;
}
.widget.is-full .cover-wrap {
  width: 136px;
  height: 136px;
}
.widget.is-artist .cover-wrap {
  border-radius: 9999px;
}
.cover-img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.cover-scrim {
  position: absolute;
  inset: 0;
  background: rgba(0, 0, 0, 0.42);
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  opacity: 0;
  transition: opacity 150ms ease;
}
.cover-wrap:hover .cover-scrim,
.cover-wrap:focus-visible .cover-scrim { opacity: 1; }
.cover-scrim svg { width: 32px; height: 32px; }
.main-col {
  min-width: 0;
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 8px;
}
.head-row {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  min-width: 0;
}
.head-meta {
  min-width: 0;
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.kind-line {
  font-size: 11px;
  line-height: 15px;
  font-weight: 500;
  color: var(--text-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.title {
  margin: 0;
  font-size: 18px;
  line-height: 22px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text-primary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.widget.is-full .title {
  font-size: 22px;
  line-height: 27px;
}
.subtitle {
  margin: 0;
  font-size: 13.5px;
  line-height: 18px;
  font-weight: 400;
  color: var(--text-secondary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.brand-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: var(--text-primary);
  text-decoration: none;
  font-size: 13.5px;
  font-weight: 700;
  letter-spacing: -0.015em;
  white-space: nowrap;
  flex-shrink: 0;
  padding: 2px 4px;
  border-radius: 8px;
  transition: opacity 140ms ease;
}
.brand-pill:hover { opacity: 0.85; }
.brand-badge-sm {
  width: 24px;
  height: 24px;
  border-radius: 7px;
  background: var(--brand);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.brand-badge-sm img { display: block; }
.transport {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px;
}
.play-btn {
  width: 44px;
  height: 44px;
  border-radius: 9999px;
  border: 0;
  padding: 0;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: var(--brand);
  color: #FFFFFF;
  cursor: pointer;
  flex-shrink: 0;
  box-shadow: 0 6px 18px rgba(26, 107, 255, 0.35);
  transition: transform 110ms ease, background-color 140ms ease;
}
.play-btn:hover { background: var(--brand-hover); }
.play-btn:active { transform: scale(0.94); }
.play-btn svg { width: 22px; height: 22px; display: block; }
.icon-btn {
  width: 30px;
  height: 30px;
  border-radius: 9999px;
  border: 0;
  padding: 0;
  background: transparent;
  color: var(--text-primary);
  opacity: 0.82;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  flex-shrink: 0;
  transition: background-color 140ms ease, color 140ms ease, opacity 140ms ease;
}
.icon-btn:hover { background: var(--bg-hover); opacity: 1; }
.icon-btn.is-on { color: var(--brand-text); opacity: 1; }
.icon-btn svg { width: 18px; height: 18px; display: block; }
.scrub-row {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 4px 18px 14px;
  flex-shrink: 0;
}
.widget.is-full .scrub-row {
  padding: 2px 18px 14px;
  border-bottom: 1px solid var(--border);
}
.scrub-sep {
  width: 1px;
  height: 14px;
  background: var(--border);
  flex-shrink: 0;
}
input[type=range].seek {
  -webkit-appearance: none;
  appearance: none;
  flex: 1;
  min-width: 40px;
  height: 18px;
  margin: 0;
  background: transparent;
  cursor: pointer;
  --pct: 0%;
}
input[type=range].vol-slider {
  flex: 0 0 72px;
  min-width: 48px;
}
input[type=range].seek:focus { outline: none; }
input[type=range].seek::-webkit-slider-runnable-track {
  height: 4px;
  border-radius: 9999px;
  background: linear-gradient(
    to right,
    var(--brand) 0%,
    var(--brand) var(--pct),
    var(--track-bg) var(--pct),
    var(--track-bg) 100%
  );
}
input[type=range].seek::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 12px;
  height: 12px;
  margin-top: -4px;
  border-radius: 9999px;
  background: #FFFFFF;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.45);
}
input[type=range].seek::-moz-range-track {
  height: 4px;
  border-radius: 9999px;
  background: var(--track-bg);
}
input[type=range].seek::-moz-range-progress {
  height: 4px;
  border-radius: 9999px;
  background: var(--brand);
}
input[type=range].seek::-moz-range-thumb {
  width: 12px;
  height: 12px;
  border: 0;
  border-radius: 9999px;
  background: #FFFFFF;
}
.time-readout {
  font-size: 11.5px;
  line-height: 14px;
  font-variant-numeric: tabular-nums;
  color: var(--text-secondary);
  white-space: nowrap;
  flex-shrink: 0;
}
.tracklist {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 6px 0 8px;
  scrollbar-width: thin;
  scrollbar-color: var(--border) transparent;
}
.trow {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 9px 18px;
  border: 0;
  background: transparent;
  color: var(--text-primary);
  cursor: pointer;
  text-align: left;
  font: inherit;
  border-bottom: 1px solid rgba(255, 255, 255, 0.04);
  transition: background-color 120ms ease;
}
.trow:last-child { border-bottom: 0; }
.trow:hover { background: var(--bg-hover); }
.trow.active { background: var(--brand-tint); }
.tnum {
  width: 20px;
  text-align: center;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
  color: var(--text-secondary);
  flex-shrink: 0;
}
.trow.active .tnum { color: var(--brand-text); }
.tinfo { min-width: 0; flex: 1; }
.ttitle {
  display: block;
  font-size: 14px;
  line-height: 19px;
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.trow.active .ttitle {
  color: var(--brand-text);
  font-weight: 600;
}
.tdur {
  font-size: 13px;
  font-variant-numeric: tabular-nums;
  color: var(--text-secondary);
  flex-shrink: 0;
}
.trow.active .tdur { color: var(--brand-text); }
.eq {
  display: inline-flex;
  align-items: flex-end;
  gap: 2px;
  height: 13px;
}
.eq span {
  width: 3px;
  border-radius: 1.5px;
  background: #3B82F6;
  animation: eqPulse 0.8s ease-in-out infinite alternate;
}
.eq span:nth-child(2) { animation-delay: 0.2s; }
.eq span:nth-child(3) { animation-delay: 0.4s; }
@keyframes eqPulse {
  from { height: 4px; }
  to { height: 13px; }
}
@media (prefers-reduced-motion: reduce) {
  .eq span { animation: none; height: 9px; }
}
.status-msg {
  position: absolute;
  left: 16px;
  right: 16px;
  bottom: 8px;
  padding: 6px 10px;
  border-radius: 10px;
  background: rgba(239, 68, 68, 0.2);
  border: 1px solid rgba(239, 68, 68, 0.45);
  color: #FCA5A5;
  font-size: 12px;
  display: none;
}
.status-msg.show { display: block; }
.dead {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 20px;
  gap: 8px;
}
@media (max-width: 440px) {
  .vol-slider, .scrub-sep, .vol-btn { display: none; }
  .cover-wrap { width: 82px; height: 82px; }
  .widget.is-full .cover-wrap { width: 96px; height: 96px; }
  .brand-word { display: none; }
  .top { padding: 12px 14px 8px; gap: 12px; }
  .scrub-row { padding: 4px 14px 12px; }
}"#;

fn theme_css(_tokens: &MonetTokens, theme: &str) -> String {
    let dark = ":root { color-scheme: dark; }";
    let light = r#":root {
  color-scheme: light;
  --bg-card: #FFFFFF;
  --bg-hover: #F1F5F9;
  --border: #E2E8F0;
  --text-primary: #0F172A;
  --text-secondary: #475569;
  --text-muted: #64748B;
  --brand-text: #1A6BFF;
  --brand-tint: #EFF6FF;
  --track-bg: #CBD5E1;
}
input[type=range].seek::-webkit-slider-thumb { background: #1A6BFF; }
input[type=range].seek::-moz-range-thumb { background: #1A6BFF; }"#;
    match theme {
        "dark" => dark.to_owned(),
        "light" => light.to_owned(),
        _ => format!("{dark}\n@media (prefers-color-scheme: light) {{\n{light}\n}}"),
    }
}

fn build_embed_css(tokens: &MonetTokens, theme: &str) -> String {
    format!(
        "{FONT_FACE_CSS}\n{}\n{EMBED_BASE_CSS}",
        theme_css(tokens, theme)
    )
}

fn kind_badge(kind: &str) -> &'static str {
    match kind {
        "track" => "Трек",
        "album" => "Альбом",
        "artist" => "Исполнитель",
        _ => "Аудио",
    }
}

fn apply_embed_headers(resp: &mut Response, allowed_origins: &[String]) {
    let csp = frame_ancestors_csp(allowed_origins);
    resp.headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if let Ok(hv) = HeaderValue::from_str(&csp) {
        resp.headers_mut().insert(CONTENT_SECURITY_POLICY, hv);
    }
    resp.headers_mut()
        .insert(VARY, HeaderValue::from_static("Accept-Encoding"));
}

#[derive(Template)]
#[template(path = "embed_status.html")]
struct EmbedStatusTemplate {
    title: String,
    subtitle: String,
    css: String,
}

struct EmbedRowVm {
    title: String,
    dur: String,
}

#[derive(Template)]
#[template(path = "embed_widget.html")]
struct EmbedWidgetTemplate {
    title: String,
    subtitle_text: String,
    meta_summary: String,
    css: String,
    widget_classes: String,
    hero_cover: String,
    kind_badge: &'static str,
    open_href: String,
    has_multi: bool,
    init_dur: String,
    list_rows: Vec<EmbedRowVm>,
    play_svg: &'static str,
    prev_svg: &'static str,
    next_svg: &'static str,
    shuffle_svg: &'static str,
    repeat_svg: &'static str,
    vol_svg: &'static str,
    widget_id_json: String,
    tracks_json: String,
    play_svg_json: String,
    pause_svg_json: String,
    vol_svg_json: String,
    mute_svg_json: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct EmbedTrackJson {
    id: String,
    title: String,
    artists: String,
    duration_sec: i32,
    cover_url: String,
    stream_url: String,
    expires_at: i64,
}

fn render_embed_status(title: &str, subtitle: &str, status: StatusCode) -> Response {
    let tokens = build_monet_tokens(PaletteSeed {
        hue_deg: 214.0,
        saturation: 0.45,
    });
    let tpl = EmbedStatusTemplate {
        title: title.to_owned(),
        subtitle: subtitle.to_owned(),
        css: build_embed_css(&tokens, "auto"),
    };
    let html = tpl.render().unwrap_or_else(|_| title.to_owned());
    let mut resp = (status, Html(html)).into_response();
    apply_embed_headers(&mut resp, &[]);
    resp
}

fn embed_err_to_api(err: EmbedError) -> ApiError {
    match err {
        EmbedError::NotFound => ApiError::not_found("Интеграция не найдена"),
        EmbedError::Inactive => ApiError::new(410, "embed_disabled", "Интеграция отключена"),
        EmbedError::Validation(msg) => ApiError::bad_request(msg),
        EmbedError::Conflict(msg) => ApiError::conflict(msg),
        EmbedError::Internal(msg) => ApiError::internal(msg),
    }
}

#[derive(Debug, Deserialize)]
pub struct EmbedRenderQuery {
    pub theme: Option<String>,
    pub layout: Option<String>,
}

/// `GET /share/embed/{widget_id}`
pub async fn render_embed_widget(
    State(state): State<AppState>,
    Path(widget_id): Path<String>,
    AppQuery(q): AppQuery<EmbedRenderQuery>,
) -> Response {
    let rec = match embed_service::get_public_widget(&state.pool, &state.images, &widget_id).await {
        Ok(r) => r,
        Err(EmbedError::Inactive) => {
            return render_embed_status(
                "Интеграция отключена",
                "Виджет отозван администратором KWhale.",
                StatusCode::GONE,
            );
        }
        Err(_) => {
            return render_embed_status(
                "Карточка не найдена",
                "Проверьте ссылку embed-интеграции.",
                StatusCode::NOT_FOUND,
            );
        }
    };

    let eff_theme = match q.theme.as_deref() {
        Some(t @ ("auto" | "dark" | "light")) => t,
        _ => rec.theme.as_str(),
    };
    let req_layout = match q.layout.as_deref() {
        Some(l @ ("auto" | "compact" | "full")) => l,
        _ => rec.layout.as_str(),
    };
    let is_full = req_layout == "full"
        || (req_layout == "auto"
            && matches!(rec.kind.as_str(), "album" | "artist")
            && rec.tracks.len() > 1);

    let seed_text = rec.subtitle.as_deref().unwrap_or(&rec.title);
    let tokens = state
        .share_cards
        .get_monet_tokens(&state.images, &rec.image_id, seed_text)
        .await;
    let css = build_embed_css(&tokens, eff_theme);

    let now_unix = Utc::now().timestamp();
    let mut track_payload = Vec::with_capacity(rec.tracks.len());
    let mut list_rows = Vec::new();
    for t in &rec.tracks {
        let stream_path = format!("/v1/tracks/{}/stream", t.id);
        let (exp, sig) = sign_media_path(&state.settings.jwt_secret, &stream_path, 3600, now_unix);
        let artists_text = if t.artists.is_empty() {
            rec.subtitle.clone().unwrap_or_default()
        } else {
            t.artists.clone()
        };
        track_payload.push(EmbedTrackJson {
            id: t.id.to_string(),
            title: t.title.clone(),
            artists: artists_text.clone(),
            duration_sec: t.duration_sec.unwrap_or(0),
            cover_url: format!("/v1/images/{}?size=md", t.image_id),
            stream_url: format!("{stream_path}?exp={exp}&sig={sig}"),
            expires_at: exp,
        });
        if is_full && rec.tracks.len() > 1 {
            list_rows.push(EmbedRowVm {
                title: t.title.clone(),
                dur: format_duration(t.duration_sec).unwrap_or_else(|| "—:—".to_owned()),
            });
        }
    }

    let total_dur_sec: i32 = rec.tracks.iter().filter_map(|t| t.duration_sec).sum();
    let meta_summary = if is_full && rec.tracks.len() > 1 {
        let count_word = match rec.tracks.len() % 100 {
            11..=14 => "треков",
            n if n % 10 == 1 => "трек",
            n if (2..=4).contains(&(n % 10)) => "трека",
            _ => "треков",
        };
        if total_dur_sec > 0 {
            let mins = total_dur_sec / 60;
            let secs = total_dur_sec % 60;
            format!("{} {count_word} · {mins} мин {secs:02} с", rec.tracks.len())
        } else {
            format!("{} {count_word}", rec.tracks.len())
        }
    } else {
        String::new()
    };

    let subtitle_text = rec.subtitle.clone().unwrap_or_else(|| {
        if rec.tracks.len() > 1 {
            format!("{} треков", rec.tracks.len())
        } else {
            "KWhale".to_owned()
        }
    });
    let mut classes = vec!["widget"];
    if rec.kind == "artist" {
        classes.push("is-artist");
    }
    if is_full {
        classes.push("is-full");
    }
    if rec.tracks.len() > 1 {
        classes.push("has-multi");
    }
    let init_dur = rec
        .tracks
        .first()
        .and_then(|t| format_duration(t.duration_sec))
        .unwrap_or_else(|| "0:00".to_owned());

    let tpl = EmbedWidgetTemplate {
        widget_id_json: json_script_safe(&rec.id),
        tracks_json: json_script_safe(&track_payload),
        play_svg_json: json_script_safe(&PLAY_SVG),
        pause_svg_json: json_script_safe(&PAUSE_SVG),
        vol_svg_json: json_script_safe(&VOL_SVG),
        mute_svg_json: json_script_safe(&MUTE_SVG),
        hero_cover: format!("/v1/images/{}?size=md", rec.image_id),
        open_href: format!("/share/embed/{}/open", rec.id),
        kind_badge: kind_badge(&rec.kind),
        has_multi: rec.tracks.len() > 1,
        init_dur,
        title: rec.title,
        subtitle_text,
        meta_summary,
        css,
        widget_classes: classes.join(" "),
        list_rows,
        play_svg: PLAY_SVG,
        prev_svg: PREV_SVG,
        next_svg: NEXT_SVG,
        shuffle_svg: SHUFFLE_SVG,
        repeat_svg: REPEAT_SVG,
        vol_svg: VOL_SVG,
    };

    let html = match tpl.render() {
        Ok(h) => h,
        Err(e) => {
            tracing::error!(error = %e, widget_id = %widget_id, "embed template render failed");
            return render_embed_status(
                "Ошибка отображения",
                "Не удалось отрисовать виджет.",
                StatusCode::INTERNAL_SERVER_ERROR,
            );
        }
    };
    let mut resp = (StatusCode::OK, Html(html)).into_response();
    apply_embed_headers(&mut resp, &rec.allowed_origins);
    resp
}

/// `GET /share/embed/{widget_id}/open`
pub async fn open_widget_in_kwhale(
    State(state): State<AppState>,
    Path(widget_id): Path<String>,
    headers: HeaderMap,
    uri: Uri,
) -> Response {
    let rec = match embed_service::get_public_widget(&state.pool, &state.images, &widget_id).await {
        Ok(r) => r,
        Err(EmbedError::Inactive) => {
            return render_embed_status(
                "Интеграция отключена",
                "Виджет отозван администратором KWhale.",
                StatusCode::GONE,
            );
        }
        Err(_) => {
            return render_embed_status(
                "Карточка не найдена",
                "Проверьте ссылку embed-интеграции.",
                StatusCode::NOT_FOUND,
            );
        }
    };

    let share = match share_service::create_or_refresh_share(
        &state.pool,
        &state.images,
        &state.settings,
        &rec.kind,
        rec.entity_id,
        None,
    )
    .await
    {
        Ok(s) => s,
        Err(_) => {
            return render_embed_status(
                "Карточка не найдена",
                "Не удалось открыть ссылку релиза.",
                StatusCode::NOT_FOUND,
            );
        }
    };

    let origin = request_origin(&headers, &uri);
    let target = format!("{origin}/share/s/{}", share.id);
    let mut resp = Response::builder()
        .status(StatusCode::FOUND)
        .body(Body::empty())
        .unwrap();
    resp.headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if let Ok(hv) = HeaderValue::from_str(&target) {
        resp.headers_mut().insert(LOCATION, hv);
    }
    resp
}

/// `GET /share/embed/{widget_id}/stream/{track_id}`
pub async fn refresh_widget_track_stream(
    State(state): State<AppState>,
    Path((widget_id, track_id)): Path<(String, i64)>,
) -> Result<Response, ApiError> {
    let payload =
        embed_service::get_fresh_track_stream(&state.pool, &state.settings, &widget_id, track_id)
            .await
            .map_err(|err| match err {
                EmbedError::Inactive => {
                    ApiError::new(410, "embed_disabled", "Интеграция отключена")
                }
                EmbedError::NotFound => ApiError::not_found("Трек интеграции не найден"),
                other => embed_err_to_api(other),
            })?;
    let mut resp = Json(payload).into_response();
    resp.headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(resp)
}

// ── Admin API (`/admin/api/embeds*`) ─────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StringOrVec {
    One(String),
    Many(Vec<String>),
}

impl StringOrVec {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

fn deserialize_double_option<'de, D>(deserializer: D) -> Result<Option<Option<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Some(Option::<String>::deserialize(deserializer)?))
}

#[derive(Debug, Deserialize)]
pub struct EmbedSearchQuery {
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default)]
    pub q: String,
    #[serde(default = "default_limit")]
    pub limit: i64,
}

fn default_kind() -> String {
    "track".to_owned()
}
fn default_limit() -> i64 {
    20
}
fn default_theme() -> String {
    "auto".to_owned()
}
fn default_layout() -> String {
    "auto".to_owned()
}
fn default_origins() -> StringOrVec {
    StringOrVec::Many(Vec::new())
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbedCreateRequest {
    pub kind: String,
    pub entity_id: i64,
    pub title: Option<String>,
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_layout")]
    pub layout: String,
    #[serde(default = "default_origins")]
    pub allowed_origins: StringOrVec,
    pub edge_base_url: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbedUpdateRequest {
    pub title: Option<String>,
    pub theme: Option<String>,
    pub layout: Option<String>,
    pub allowed_origins: Option<StringOrVec>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    pub edge_base_url: Option<Option<String>>,
    pub active: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct EmbedWarmRequest {
    #[serde(default = "default_true")]
    pub force: bool,
}

fn default_true() -> bool {
    true
}

/// `GET /admin/api/embeds/config`
pub async fn get_embed_config(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Json<Value> {
    Json(json!({ "edgeBaseUrl": state.settings.embed_edge_base_url }))
}

/// `GET /admin/api/embeds/search`
pub async fn search_embed_entities(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    AppQuery(q): AppQuery<EmbedSearchQuery>,
) -> Result<Json<Value>, ApiError> {
    if q.q.chars().count() > 200 {
        return Err(ApiError::bad_request("q must be <= 200 chars"));
    }
    if !(1..=50).contains(&q.limit) {
        return Err(ApiError::bad_request("limit must be 1..=50"));
    }
    let items = embed_service::search_entities_for_embed(
        &state.pool,
        &state.images,
        &q.kind,
        &q.q,
        q.limit,
    )
    .await
    .map_err(embed_err_to_api)?;
    Ok(Json(json!({ "items": items })))
}

/// `GET /admin/api/embeds`
pub async fn list_embeds(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
) -> Result<Json<Value>, ApiError> {
    let items = embed_service::list_widgets_admin(&state.pool, &state.settings)
        .await
        .map_err(embed_err_to_api)?;
    Ok(Json(json!({ "items": items })))
}

/// `POST /admin/api/embeds`
pub async fn create_embed(
    State(state): State<AppState>,
    AdminUser(admin): AdminUser,
    AppJson(body): AppJson<EmbedCreateRequest>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let origins = body.allowed_origins.into_vec();
    let item = embed_service::create_widget(
        &state.pool,
        &state.images,
        &state.settings,
        &body.kind,
        body.entity_id,
        Some(admin.id),
        body.title.as_deref(),
        &body.theme,
        &body.layout,
        &origins,
        body.edge_base_url.as_deref(),
    )
    .await
    .map_err(embed_err_to_api)?;
    Ok((StatusCode::CREATED, Json(json!({ "item": item }))))
}

/// `GET /admin/api/embeds/{widget_id}`
pub async fn get_embed(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(widget_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let item = embed_service::get_widget_admin(&state.pool, &state.settings, &widget_id)
        .await
        .map_err(embed_err_to_api)?;
    Ok(Json(json!({ "item": item })))
}

/// `PATCH /admin/api/embeds/{widget_id}`
pub async fn update_embed(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(widget_id): Path<String>,
    AppJson(body): AppJson<EmbedUpdateRequest>,
) -> Result<Json<Value>, ApiError> {
    let origins_owned = body.allowed_origins.map(StringOrVec::into_vec);
    let edge_ref = body.edge_base_url.as_ref().map(|o| o.as_deref());
    let item = embed_service::update_widget(
        &state.pool,
        &state.settings,
        &widget_id,
        body.title.as_deref(),
        body.theme.as_deref(),
        body.layout.as_deref(),
        origins_owned.as_deref(),
        edge_ref,
        body.active,
    )
    .await
    .map_err(embed_err_to_api)?;
    Ok(Json(json!({ "item": item })))
}

/// `POST /admin/api/embeds/{widget_id}/warm`
pub async fn warm_embed(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(widget_id): Path<String>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let force = if body.iter().all(|b| b.is_ascii_whitespace()) {
        true
    } else {
        serde_json::from_slice::<EmbedWarmRequest>(&body)
            .map_err(|e| ApiError::bad_request(format!("invalid JSON body: {e}")))?
            .force
    };
    let item = embed_service::trigger_widget_warm(
        &state.pool,
        &state.images,
        &state.settings,
        &widget_id,
        force,
    )
    .await
    .map_err(embed_err_to_api)?;
    Ok(Json(json!({ "item": item })))
}

/// `DELETE /admin/api/embeds/{widget_id}`
pub async fn delete_embed(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(widget_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let deleted = embed_service::delete_widget(&state.pool, &widget_id)
        .await
        .map_err(embed_err_to_api)?;
    if !deleted {
        return Err(ApiError::not_found("Интеграция не найдена"));
    }
    Ok(StatusCode::NO_CONTENT)
}
