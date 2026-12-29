//! Media pipeline crate (Stages 1–4): streaming, transcode, tagging, fingerprint, images,
//! metadata/ISRC/feat synthesis, repair, quality probing, downloader, GC, maintenance.

pub mod downloader;
pub mod fingerprint;
pub mod gc;
pub mod images;
pub mod library;
pub mod lossless;
pub mod maintenance;
pub mod quality;
pub mod repair;
pub mod share_card;
pub mod stream;
pub mod tagging;
pub mod transcode;
pub mod upsert;

/// Supported WebM Opus quality profiles matching `/v1/tracks/{id}/stream/{quality}`.
pub const OPUS_PROFILES: [(&str, u32); 3] = [("high", 160), ("normal", 96), ("low", 64)];
