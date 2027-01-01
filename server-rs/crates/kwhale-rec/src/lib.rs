//! Recommendation engine & non-DSP indexer crate (`kwhale-rec`).

pub mod analytics;
pub mod audio_embed;
pub mod candidates;
pub mod eval_rec;
pub mod features;
pub mod indexer;
pub mod llm;
pub mod lyrics_sync;
pub mod mixes;
pub mod profile;
pub mod queue;
pub mod scoring;
pub mod sequencer;
pub mod stats;
pub mod tagger;
pub mod weekly_releases;

pub use queue::{
    AUDIO_EMBED_MODEL_VERSION, DSP_MODEL_VERSION, LYRICS_SYNC_MODEL_VERSION, TAGS_MODEL_VERSION,
    TEXT_EMBED_MODEL_VERSION,
};
