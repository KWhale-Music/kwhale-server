//! Queue helpers for the feature indexer (zero heavy audio dependencies).

use sqlx::PgPool;

pub const DSP_MODEL_VERSION: &str = "essentia-2.1b6-v2";
pub const TAGS_MODEL_VERSION: &str = "tags-v1";
pub const CLAP_MODEL_VERSION: &str = "clap-music-1";
pub const TEXT_EMBED_MODEL_VERSION: &str = "giga-v2-rich";
pub const AUDIO_EMBED_MODEL_VERSION: &str = "dsp-zscore-v2";
pub const LYRICS_SYNC_MODEL_VERSION: &str = "tinyasr-align-v1";

pub const DEFAULT_KINDS: &[&str] = &["dsp", "tags", "audio", "text"];

pub fn model_version_for(kind: &str) -> Option<&'static str> {
    match kind {
        "dsp" => Some(DSP_MODEL_VERSION),
        "tags" => Some(TAGS_MODEL_VERSION),
        "clap" => Some(CLAP_MODEL_VERSION),
        "text" => Some(TEXT_EMBED_MODEL_VERSION),
        "audio" => Some(AUDIO_EMBED_MODEL_VERSION),
        "lyrics_sync" => Some(LYRICS_SYNC_MODEL_VERSION),
        _ => None,
    }
}

/// Queue pipeline jobs for a track in `index_jobs`.
/// `force = true` re-queues even `done` jobs.
pub async fn enqueue_track(
    pool: &PgPool,
    track_id: i64,
    kinds: &[&str],
    force: bool,
) -> Result<(), sqlx::Error> {
    for &kind in kinds {
        let Some(version) = model_version_for(kind) else {
            continue;
        };
        sqlx::query(
            r#"
            INSERT INTO index_jobs (track_id, kind, model_version)
            VALUES ($1, $2, $3)
            ON CONFLICT (track_id, kind, model_version) DO UPDATE
            SET status = 'pending',
                attempts = 0,
                last_error = NULL,
                updated_at = NOW()
            WHERE index_jobs.status <> 'running' AND ($4 OR index_jobs.status = 'failed')
            "#,
        )
        .bind(track_id)
        .bind(kind)
        .bind(version)
        .bind(force)
        .execute(pool)
        .await?;
    }
    Ok(())
}
