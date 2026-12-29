//! Health and client config routes (`/healthz`, `/v1/health`, `/v1/config`).

use std::collections::BTreeMap;

use axum::Json;
use axum::extract::State;
use serde_json::{Value, json};

use crate::dto::Config;
use crate::state::AppState;

pub async fn healthz() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

pub async fn v1_health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

pub async fn v1_config(State(state): State<AppState>) -> Json<Config> {
    let mut features = BTreeMap::new();
    features.insert("recommendations".to_owned(), true);
    features.insert("aiMix".to_owned(), true);
    features.insert(
        "aiMixLlm".to_owned(),
        !state.settings.deepseek_api_key.is_empty(),
    );
    features.insert("lyrics".to_owned(), true);
    features.insert("downloads".to_owned(), true);
    features.insert("playlists".to_owned(), true);
    features.insert("offline".to_owned(), true);

    let mut limits = BTreeMap::new();
    limits.insert("maxPlaylistTracks".to_owned(), 5000);
    limits.insert("maxUploadBytes".to_owned(), 100 * 1024 * 1024);
    limits.insert("eventBatchSize".to_owned(), 100);

    Json(Config {
        api_version: "1.0".to_owned(),
        min_client_version: "0.1.0".to_owned(),
        features,
        limits,
        media: json!({
            "supportedFormats": ["mp3", "flac", "m4a", "aac", "ogg", "opus", "wav"],
            "streamChunkSize": state.settings.stream_chunk_size,
        }),
    })
}
