//! Canonical KWhale Core v1 DTO structs (`camelCase`, string IDs, explicit JSON `null`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageRef {
    pub id: String,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub blur_hash: Option<String>,
}

impl ImageRef {
    pub fn from_id(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            width: None,
            height: None,
            blur_hash: None,
        }
    }

    pub fn placeholder() -> Self {
        Self::from_id(kwhale_media::images::PLACEHOLDER_ID)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct User {
    pub id: String,
    pub display_name: String,
    pub email: Option<String>,
    pub avatar: ImageRef,
    pub created_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserRef {
    pub id: String,
    pub display_name: String,
    pub avatar: ImageRef,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserUpdate {
    pub display_name: Option<String>,
    pub email: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PasswordChangeRequest {
    pub new_password: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AuthResponse {
    pub access_token: String,
    pub refresh_token: String,
    pub expires_in: i64,
    pub token_type: String,
    pub user: User,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegisterRequest {
    pub email: String,
    pub password: String,
    pub display_name: String,
    pub invite_token: String,
    pub device_id: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoginRequest {
    pub email: String,
    pub password: String,
    pub device_id: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefreshRequest {
    pub refresh_token: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LogoutRequest {
    pub refresh_token: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtistRef {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlbumRef {
    pub id: String,
    pub title: String,
    pub cover: ImageRef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Genre {
    pub id: String,
    pub name: String,
    pub image: Option<ImageRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Track {
    pub id: String,
    pub title: String,
    pub artists: Vec<ArtistRef>,
    pub album: Option<AlbumRef>,
    pub duration_ms: i64,
    pub explicit: bool,
    pub cover: ImageRef,
    pub genre: Option<Genre>,
    pub year: Option<i32>,
    pub track_number: Option<i32>,
    pub disc_number: Option<i32>,
    pub is_liked: bool,
    pub is_disliked: bool,
    pub has_lyrics: bool,
    pub is_downloaded: bool,
    pub download_status: String,
    pub is_censorship_reported: bool,
    pub preview_available: bool,
    pub play_count: Option<i64>,
    pub created_at: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackQualityInfo {
    pub codec: Option<String>,
    pub bitrate_kbps: Option<i32>,
    pub sample_rate: Option<i32>,
    pub bit_depth: Option<i32>,
    pub channels: Option<i32>,
    pub lossless: bool,
    pub tier: i32,
    pub bytes: Option<i64>,
    pub measured_duration_ms: Option<i64>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackSourceInfo {
    pub connector: String,
    pub available: bool,
    pub quality_tier: Option<i32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackInfo {
    pub track: Track,
    pub isrc: Option<String>,
    pub quality: Option<TrackQualityInfo>,
    pub sources: Vec<TrackSourceInfo>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackStreamLink {
    pub url: String,
    pub path: String,
    pub exp: i64,
    pub sig: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CensorshipReportRequest {
    #[serde(default = "default_censored")]
    pub reason: String,
    pub comment: Option<String>,
    pub position_ms: Option<i64>,
}

fn default_censored() -> String {
    "censored".to_owned()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CensorshipReportResponse {
    pub ok: bool,
    pub report_id: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Album {
    pub id: String,
    pub title: String,
    pub artists: Vec<ArtistRef>,
    pub cover: ImageRef,
    pub year: Option<i32>,
    pub release_date: Option<String>,
    pub track_count: i32,
    #[serde(rename = "type")]
    pub album_type: Option<String>,
    pub explicit: bool,
    pub is_favorite: bool,
    pub tracks: Vec<Track>,
    pub created_at: Option<String>,
    pub added_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Artist {
    pub id: String,
    pub name: String,
    pub avatar: ImageRef,
    pub bio: Option<String>,
    pub genres: Vec<Genre>,
    pub followers: i64,
    pub album_count: i64,
    pub is_favorite: bool,
    pub latest_release: Option<Album>,
    pub top_tracks: Vec<Track>,
    pub albums: Vec<Album>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaylistPermissions {
    pub can_edit: bool,
    pub can_delete: bool,
    pub can_add_tracks: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Playlist {
    pub id: String,
    pub title: String,
    pub description: Option<String>,
    pub owner: UserRef,
    pub cover: ImageRef,
    pub track_count: i64,
    pub visibility: String,
    pub is_system: bool,
    pub is_followed: bool,
    pub permissions: PlaylistPermissions,
    pub tracks: Vec<Track>,
    pub created_at: Option<String>,
    pub updated_at: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaylistCreate {
    pub title: String,
    pub description: Option<String>,
    #[serde(default = "default_private")]
    pub visibility: String,
}

fn default_private() -> String {
    "private".to_owned()
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaylistUpdate {
    pub title: Option<String>,
    pub description: Option<String>,
    pub visibility: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaylistTracksAdd {
    pub track_ids: Vec<String>,
    pub position: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaylistReorder {
    pub track_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TracksReorderResult {
    pub updated: i64,
    pub matched: i64,
    pub total: i64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplacedTrackEntry {
    pub track_id: String,
    pub replaced_at: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LibraryRevision {
    pub revision: String,
    pub tracks_revision: String,
    pub collections_revision: String,
    pub total_tracks: i64,
    pub playlist_count: i64,
    pub album_count: i64,
    pub replaced_tracks: Vec<ReplacedTrackEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LikeAllResult {
    pub requested: i64,
    pub liked: i64,
    pub already_liked: i64,
    pub queued: i64,
    pub failed: i64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TracksPage {
    pub items: Vec<Track>,
    pub next_cursor: Option<String>,
    pub total: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AlbumsPage {
    pub items: Vec<Album>,
    pub next_cursor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaylistsPage {
    pub items: Vec<Playlist>,
    pub next_cursor: Option<String>,
    pub total: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HistoryEntry {
    pub track: Track,
    pub played_at: String,
    pub context: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HistoryPage {
    pub items: Vec<HistoryEntry>,
    pub next_cursor: Option<String>,
    pub total: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LyricsLine {
    pub start_ms: i64,
    pub text: String,
    pub end_ms: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Lyrics {
    pub track_id: String,
    pub provider: String,
    pub language: String,
    pub plain: Option<String>,
    pub synced: Vec<LyricsLine>,
    pub has_timestamps: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HomeItem {
    #[serde(rename = "type")]
    pub item_type: String,
    pub track: Option<Track>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HomeSection {
    pub id: String,
    pub kind: String,
    pub layout: String,
    pub title: Option<String>,
    pub subtitle: Option<String>,
    pub items: Vec<HomeItem>,
    pub see_all: bool,
    pub next_cursor: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HomeResponse {
    pub sections: Vec<HomeSection>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EventContext {
    pub source: Option<String>,
    pub mix_id: Option<String>,
    pub playlist_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EventInput {
    pub id: String,
    #[serde(rename = "type")]
    pub event_type: String,
    pub track_id: Option<String>,
    pub playback_id: Option<String>,
    pub context: Option<EventContext>,
    pub position_ms: Option<i64>,
    pub listened_ms: Option<i64>,
    pub track_duration_ms: Option<i64>,
    pub started_at: Option<String>,
    pub ended_at: Option<String>,
    pub timezone_offset_minutes: Option<i32>,
    pub surface: Option<String>,
    pub session_id: Option<String>,
    pub device_id: Option<String>,
    pub query: Option<String>,
    pub result_count: Option<i64>,
    pub clicked_position: Option<i64>,
    pub occurred_at: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EventBatch {
    pub events: Vec<EventInput>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Config {
    pub api_version: String,
    pub min_client_version: String,
    pub features: BTreeMap<String, bool>,
    pub limits: BTreeMap<String, i64>,
    pub media: Value,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchTop {
    #[serde(rename = "type")]
    pub item_type: String,
    pub track: Option<Track>,
    pub album: Option<Album>,
    pub artist: Option<Artist>,
    pub playlist: Option<Playlist>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchResponse {
    pub query: String,
    pub tracks: Vec<Track>,
    pub albums: Vec<Album>,
    pub artists: Vec<Artist>,
    pub playlists: Vec<Playlist>,
    pub mixes: Vec<Value>,
    pub top: Option<SearchTop>,
    pub total: i64,
    pub partial: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Suggestion {
    pub text: String,
    #[serde(rename = "type")]
    pub item_type: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Suggestions {
    pub items: Vec<Suggestion>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchHistory {
    pub items: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtistsPage {
    pub items: Vec<Artist>,
    pub next_cursor: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedRef {
    #[serde(rename = "type")]
    pub seed_type: String,
    pub id: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Mix {
    pub id: String,
    pub title: String,
    pub subtitle: Option<String>,
    pub cover: Option<ImageRef>,
    pub kind: String,
    pub seed: Option<SeedRef>,
    pub track_count: i64,
    pub is_followed: bool,
    pub created_at: Option<String>,
    pub updated_at: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MixesPage {
    pub items: Vec<Mix>,
    pub next_cursor: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackRecommendation {
    pub track: Track,
    pub reason: Option<String>,
    pub reason_code: Option<String>,
    pub score: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackRecommendationsPage {
    pub items: Vec<TrackRecommendation>,
    pub next_cursor: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptMixRequest {
    pub prompt: String,
    #[serde(default = "default_prompt_size")]
    pub size: usize,
    pub llm_api_key: Option<String>,
    pub llm_endpoint: Option<String>,
    pub llm_model: Option<String>,
}

fn default_prompt_size() -> usize {
    40
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GenresResponse {
    pub items: Vec<Genre>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShuffleRequest {
    pub track_ids: Vec<String>,
    pub seed_track_id: Option<String>,
    pub seed: Option<i64>,
    #[serde(default)]
    pub smartness: Option<u8>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShuffleResponse {
    pub track_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Onboarding {
    #[serde(default)]
    pub genres: Vec<Genre>,
    #[serde(default)]
    pub artists: Vec<ArtistRef>,
}
