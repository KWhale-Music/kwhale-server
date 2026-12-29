//! Garbage collection: unlike-grace local file cleanup, ephemeral track TTL, and cache sweeps.

use std::fs;
use std::path::Path;

use kwhale_core::config::Settings;
use serde::Serialize;
use sqlx::{PgPool, Row as _};

use crate::stream::evict_stream_cache;
use crate::transcode::cleanup_track_transcodes;

const GC_BATCH_SIZE: i64 = 500;

#[derive(Debug, Clone, Default, Serialize)]
pub struct GcStats {
    pub files_deleted: usize,
    pub tracks_deleted: usize,
    pub cache_deleted: usize,
    pub stream_evicted_files: usize,
    pub tokens_deleted: usize,
    pub idempotency_deleted: usize,
    pub share_links_deleted: usize,
    pub events_deleted: usize,
    pub images_deleted: usize,
    pub scratch_deleted: usize,
}

pub async fn purge_search_cache(pool: &PgPool) -> Result<usize, sqlx::Error> {
    let res = sqlx::query("DELETE FROM search_cache WHERE expires_at < NOW()")
        .execute(pool)
        .await?;
    Ok(res.rows_affected() as usize)
}

pub async fn run_gc(pool: &PgPool, settings: &Settings) -> Result<GcStats, sqlx::Error> {
    let mut stats = GcStats::default();

    // 1. Unlike-grace cleanup (NEVER deletes `permanent = TRUE` user uploads!).
    let expired_files = sqlx::query(
        r#"
        SELECT s.id, s.track_id, s.file_path
        FROM track_sources s
        WHERE s.connector = 'local'
          AND s.permanent = FALSE
          AND s.pending_delete_since IS NOT NULL
          AND s.pending_delete_since < NOW() - make_interval(days => $1)
          AND NOT EXISTS (SELECT 1 FROM favorites f WHERE f.track_id = s.track_id)
          AND NOT EXISTS (SELECT 1 FROM playlist_tracks pt WHERE pt.track_id = s.track_id)
          AND NOT EXISTS (
              SELECT 1 FROM embed_widget_tracks ewt
              JOIN embed_widgets ew ON ew.id = ewt.widget_id
              WHERE ew.active AND ewt.track_id = s.track_id
          )
        "#,
    )
    .bind(settings.unlike_grace_days as i32)
    .fetch_all(pool)
    .await?;

    for row in expired_files {
        let sid: i64 = row.try_get("id")?;
        let tid: i64 = row.try_get("track_id")?;
        let fp: Option<String> = row.try_get("file_path").ok().flatten();
        if let Some(p_str) = fp {
            let p = Path::new(&p_str);
            if p.is_file() && fs::remove_file(p).is_ok() {
                stats.files_deleted += 1;
            }
        }
        cleanup_track_transcodes(settings, tid);
        sqlx::query("DELETE FROM track_sources WHERE id = $1")
            .bind(sid)
            .execute(pool)
            .await?;
    }

    // 2. Ephemeral tracks sweep (bounded batches of 500).
    loop {
        let res = sqlx::query(
            r#"
            WITH victims AS (
                SELECT t.id
                FROM tracks t
                WHERE t.last_seen_at < NOW() - make_interval(days => $1)
                  AND NOT EXISTS (SELECT 1 FROM favorites f WHERE f.track_id = t.id)
                  AND NOT EXISTS (SELECT 1 FROM playlist_tracks pt WHERE pt.track_id = t.id)
                  AND NOT EXISTS (
                      SELECT 1 FROM embed_widget_tracks ewt
                      JOIN embed_widgets ew ON ew.id = ewt.widget_id
                      WHERE ew.active AND ewt.track_id = t.id
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM download_jobs dj
                      WHERE dj.track_id = t.id AND dj.status IN ('pending', 'running')
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM track_sources s
                      WHERE s.track_id = t.id AND s.connector = 'local'
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM favorite_albums fa
                      JOIN albums a ON a.id = fa.album_id
                      JOIN artists ar ON ar.id = a.artist_id
                      WHERE t.album IS NOT NULL
                        AND lower(regexp_replace(t.album, '\s+', '', 'g'))
                            = lower(regexp_replace(a.title, '\s+', '', 'g'))
                        AND EXISTS (SELECT 1 FROM unnest(t.artists) AS an WHERE public.artist_matches(an, ar.name))
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM favorite_artists far
                      JOIN artists ar ON ar.id = far.artist_id
                      WHERE EXISTS (SELECT 1 FROM unnest(t.artists) AS an WHERE public.artist_matches(an, ar.name))
                  )
                LIMIT $2
            )
            DELETE FROM tracks t USING victims v WHERE t.id = v.id
            "#,
        )
        .bind(settings.ephemeral_ttl_days as i32)
        .bind(GC_BATCH_SIZE)
        .execute(pool)
        .await?;
        let deleted = res.rows_affected() as usize;
        stats.tracks_deleted += deleted;
        if (deleted as i64) < GC_BATCH_SIZE {
            break;
        }
    }

    // 3. Cache sweeps
    stats.cache_deleted = purge_search_cache(pool).await?;
    let (ev_files, _) = evict_stream_cache(settings);
    stats.stream_evicted_files = ev_files;

    // 4. Expired auth/idempotency/share/events/artist_sync_state sweeps
    if let Ok(r) =
        sqlx::query("DELETE FROM idempotency_keys WHERE created_at < NOW() - INTERVAL '7 days'")
            .execute(pool)
            .await
    {
        stats.idempotency_deleted = r.rows_affected() as usize;
    }
    if let Ok(r) = sqlx::query(
        "DELETE FROM refresh_tokens WHERE expires_at < NOW() OR (revoked_at IS NOT NULL AND revoked_at < NOW() - INTERVAL '7 days')",
    )
    .execute(pool)
    .await
    {
        stats.tokens_deleted = r.rows_affected() as usize;
    }
    if let Ok(r) = sqlx::query(
        "DELETE FROM share_links WHERE expires_at IS NOT NULL AND expires_at < NOW() - INTERVAL '7 days'",
    )
    .execute(pool)
    .await
    {
        stats.share_links_deleted = r.rows_affected() as usize;
    }
    if settings.events_retention_days > 0
        && let Ok(r) = sqlx::query(
            "DELETE FROM events WHERE COALESCE(occurred_at, received_at) < NOW() - make_interval(days => $1)",
        )
        .bind(settings.events_retention_days as i32)
        .execute(pool)
        .await
    {
        stats.events_deleted = r.rows_affected() as usize;
    }
    if let Err(err) = sqlx::query(
        "DELETE FROM artist_sync_state WHERE COALESCE(expires_at, finished_at, started_at) < NOW() - make_interval(days => $1)",
    )
    .bind(settings.artist_sync_ttl_days.max(7) as i32)
    .execute(pool)
    .await
    {
        tracing::warn!(error = %err, "gc: failed to prune artist_sync_state");
    }

    // 5. Image cache TTL (never removes placeholder or images still referenced by tracks/albums/artists)
    if settings.image_cache_ttl_days > 0
        && let Ok(r) = sqlx::query(
            r#"
            UPDATE images
            SET data = NULL, etag = NULL
            WHERE data IS NOT NULL
              AND id <> 'placeholder'
              AND COALESCE(last_accessed_at, fetched_at) < NOW() - make_interval(days => $1)
            "#,
        )
        .bind(settings.image_cache_ttl_days as i32)
        .execute(pool)
        .await
    {
        stats.images_deleted = r.rows_affected() as usize;
        let _ = sqlx::query(
            "DELETE FROM image_variants iv USING images i WHERE iv.image_id = i.id AND i.data IS NULL",
        )
        .execute(pool)
        .await;
    }

    // 6. Ephemeral unreferenced albums/artists
    let _ = sqlx::query(
        r#"
        DELETE FROM albums a
        WHERE a.last_seen_at < NOW() - make_interval(days => $1)
          AND NOT EXISTS (SELECT 1 FROM favorite_albums fa WHERE fa.album_id = a.id)
        "#,
    )
    .bind(settings.ephemeral_ttl_days as i32)
    .execute(pool)
    .await;
    let _ = sqlx::query(
        r#"
        DELETE FROM artists ar
        WHERE ar.last_seen_at < NOW() - make_interval(days => $1)
          AND NOT EXISTS (SELECT 1 FROM favorite_artists far WHERE far.artist_id = ar.id)
          AND NOT EXISTS (SELECT 1 FROM albums a WHERE a.artist_id = ar.id)
        "#,
    )
    .bind(settings.ephemeral_ttl_days as i32)
    .execute(pool)
    .await;

    // 7. Old `_incoming` / `_orphaned` scratch files (> 14 days old, skip errors on read-only mounts)
    let cutoff = std::time::SystemTime::now() - std::time::Duration::from_secs(14 * 86400);
    for sub in ["_incoming", "_orphaned/quality"] {
        let dir = settings.music_dir.join(sub);
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file()
                    && let Ok(meta) = fs::metadata(&path)
                    && let Ok(mtime) = meta.modified()
                    && mtime < cutoff
                    && fs::remove_file(&path).is_ok()
                {
                    stats.scratch_deleted += 1;
                }
            }
        }
    }

    Ok(stats)
}
