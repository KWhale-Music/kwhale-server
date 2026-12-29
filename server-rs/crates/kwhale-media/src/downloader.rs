//! Favorites-driven download queue worker (`download_jobs`, `FOR UPDATE SKIP LOCKED`).

use std::fs;
use std::io::Read as _;
use std::time::Duration;

use kwhale_connectors::ConnectorRegistry;
use kwhale_connectors::httpcore::HttpCore;
use kwhale_connectors::source_accounts::metadata_order;
use kwhale_core::config::Settings;
use sqlx::{PgPool, Row as _};
use tokio::sync::watch;

use crate::library::{finalize, staging_dir};
use crate::quality::{probe_file, upsert_track_quality};
use crate::tagging::detect_audio_mime;

pub const MAX_ATTEMPTS: i32 = 3;

#[allow(clippy::too_many_arguments)]
pub async fn enqueue(
    pool: &PgPool,
    track_id: i64,
    target_type: Option<&str>,
    target_id: Option<i64>,
    force: bool,
    preferred_connector: Option<&str>,
    preferred_external_id: Option<&str>,
    allow_fallback: bool,
) -> Result<Option<i64>, sqlx::Error> {
    let locals = sqlx::query(
        "SELECT permanent, available FROM track_sources WHERE track_id = $1 AND connector = 'local'",
    )
    .bind(track_id)
    .fetch_all(pool)
    .await?;
    let has_avail = locals
        .iter()
        .any(|r| r.try_get::<bool, _>("available").unwrap_or(false));
    let has_perm = locals
        .iter()
        .any(|r| r.try_get::<bool, _>("permanent").unwrap_or(false));
    if has_avail && (has_perm || !force) {
        return Ok(None);
    }

    let pref_conn = preferred_connector.map(str::trim).filter(|s| !s.is_empty());
    let pref_ext = preferred_external_id
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let row = sqlx::query(
        r#"
        INSERT INTO download_jobs
            (track_id, status, target_type, target_id, replace_local,
             preferred_connector, preferred_external_id, allow_fallback)
        VALUES ($1, 'pending', $2, $3, $4, $5, $6, $7)
        ON CONFLICT (track_id) DO UPDATE
        SET status = 'pending', error = NULL, attempts = 0, updated_at = NOW(),
            target_type = COALESCE(EXCLUDED.target_type, download_jobs.target_type),
            target_id = COALESCE(EXCLUDED.target_id, download_jobs.target_id),
            replace_local = EXCLUDED.replace_local,
            preferred_connector = EXCLUDED.preferred_connector,
            preferred_external_id = EXCLUDED.preferred_external_id,
            allow_fallback = EXCLUDED.allow_fallback
        WHERE download_jobs.status NOT IN ('pending', 'running')
           OR (download_jobs.status = 'running' AND download_jobs.updated_at < NOW() - INTERVAL '30 minutes')
        RETURNING id
        "#,
    )
    .bind(track_id)
    .bind(target_type)
    .bind(target_id)
    .bind(force)
    .bind(pref_conn)
    .bind(pref_ext)
    .bind(allow_fallback)
    .fetch_optional(pool)
    .await?;

    Ok(row.and_then(|r| r.try_get("id").ok()))
}

pub async fn enqueue_if_needed(pool: &PgPool, track_id: i64) -> Result<(), sqlx::Error> {
    let _ = enqueue(pool, track_id, None, None, false, None, None, true).await?;
    Ok(())
}

pub async fn reconcile_missing(pool: &PgPool, limit: i64) -> Result<(usize, usize), sqlx::Error> {
    let rows = sqlx::query(
        r#"
        WITH pinned AS (
            SELECT track_id FROM favorites
            UNION SELECT track_id FROM playlist_tracks
            UNION SELECT ewt.track_id FROM embed_widget_tracks ewt
                  JOIN embed_widgets ew ON ew.id = ewt.widget_id WHERE ew.active
        )
        SELECT p.track_id FROM pinned p
        LEFT JOIN download_jobs dj ON dj.track_id = p.track_id
        WHERE NOT EXISTS (
            SELECT 1 FROM track_sources ls
            WHERE ls.track_id = p.track_id AND ls.connector = 'local' AND ls.available
        )
          AND (dj.id IS NULL OR dj.status NOT IN ('pending', 'running'))
        ORDER BY p.track_id DESC
        LIMIT $1
        "#,
    )
    .bind(limit.max(1))
    .fetch_all(pool)
    .await?;
    let candidates = rows.len();
    let mut queued = 0usize;
    for r in rows {
        let tid: i64 = r.try_get("track_id")?;
        if enqueue(pool, tid, None, None, false, None, None, true)
            .await?
            .is_some()
        {
            queued += 1;
        }
    }
    Ok((candidates, queued))
}

pub async fn run_worker(
    pool: PgPool,
    settings: Settings,
    registry: std::sync::Arc<ConnectorRegistry>,
    httpcore: HttpCore,
    mut shutdown: watch::Receiver<bool>,
) {
    tracing::info!("downloader worker started");
    match sqlx::query(
        "UPDATE download_jobs SET status = 'pending', updated_at = NOW() WHERE status = 'running'",
    )
    .execute(&pool)
    .await
    {
        Ok(r) if r.rows_affected() > 0 => {
            tracing::info!(
                recovered = r.rows_affected(),
                "recovered interrupted running download_jobs"
            );
        }
        Ok(_) => {}
        Err(e) => tracing::warn!(error = %e, "failed to recover interrupted download_jobs"),
    }
    loop {
        if *shutdown.borrow() {
            break;
        }
        match process_next_job(&pool, &settings, &registry, &httpcore).await {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => tracing::warn!(error = %e, "downloader iteration error"),
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(2)) => {}
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    break;
                }
            }
        }
    }
    tracing::info!("downloader worker stopped");
}

async fn process_next_job(
    pool: &PgPool,
    settings: &Settings,
    registry: &ConnectorRegistry,
    httpcore: &HttpCore,
) -> Result<bool, sqlx::Error> {
    let mut tx = pool.begin().await?;
    let job = sqlx::query(
        r#"
        SELECT id, track_id, attempts, preferred_connector, preferred_external_id, allow_fallback
        FROM download_jobs
        WHERE status = 'pending'
        ORDER BY id
        LIMIT 1
        FOR UPDATE SKIP LOCKED
        "#,
    )
    .fetch_optional(&mut *tx)
    .await?;
    let Some(j) = job else {
        return Ok(false);
    };
    let jid: i64 = j.try_get("id")?;
    let tid: i64 = j.try_get("track_id")?;
    let attempts: i32 = j.try_get("attempts").unwrap_or(0);
    let pref_conn: Option<String> = j.try_get("preferred_connector").ok().flatten();
    let pref_ext: Option<String> = j.try_get("preferred_external_id").ok().flatten();
    let allow_fallback: bool = j.try_get("allow_fallback").unwrap_or(true);

    sqlx::query("UPDATE download_jobs SET status = 'running', attempts = attempts + 1, updated_at = NOW() WHERE id = $1")
        .bind(jid)
        .execute(&mut *tx)
        .await?;
    tx.commit().await?;

    let order = metadata_order(pool).await;
    let src_rows = sqlx::query(
        r#"
        SELECT connector, external_id, COALESCE(delivered_tier, quality_tier) AS tier
        FROM track_sources ts
        WHERE ts.track_id = $1 AND ts.connector <> 'local' AND ts.available
          AND NOT EXISTS (SELECT 1 FROM source_accounts sa WHERE sa.connector = ts.connector AND sa.enabled = FALSE)
        ORDER BY COALESCE(delivered_tier, quality_tier) DESC
        "#,
    )
    .bind(tid)
    .fetch_all(pool)
    .await?;

    let mut sources: Vec<(String, String, i32)> = src_rows
        .into_iter()
        .filter_map(|r| {
            let c: String = r.try_get("connector").ok()?;
            let e: String = r.try_get("external_id").ok()?;
            let t: i32 = r.try_get("tier").unwrap_or(0);
            if !allow_fallback
                && (pref_conn.as_deref().is_some_and(|p| p != c)
                    || pref_ext.as_deref().is_some_and(|p| p != e))
            {
                return None;
            }
            Some((c, e, t))
        })
        .collect();
    sources.sort_by_key(|(c, e, t)| {
        let exact = !(pref_conn.as_deref() == Some(c.as_str())
            && pref_ext.as_deref().is_none_or(|p| p == e));
        let rank = order.iter().position(|n| n == c).unwrap_or(order.len() + 1);
        (exact, std::cmp::Reverse(*t), rank)
    });

    let mut last_err = "no playable remote sources".to_owned();
    let mut done = false;
    for (cname, ext_id, _) in sources {
        let Some(conn) = registry.get(&cname) else {
            continue;
        };
        if !conn.is_available().await {
            continue;
        }
        let job_dir = staging_dir(settings).join(format!("dl_{tid}_{jid}"));
        let _ = fs::create_dir_all(&job_dir);
        let downloaded: Option<(std::path::PathBuf, Option<String>)> =
            match conn.download(&ext_id, &job_dir).await {
                Ok(Some((p, mime_hint))) if p.is_file() => Some((p, Some(mime_hint))),
                _ => match conn.resolve_stream(&ext_id, false).await {
                    Ok(Some(info)) if conn.needs_assembly(&info) => {
                        let ext = crate::stream::ext_for_mime(&info.mime);
                        let dest = job_dir.join(format!("{ext_id}{ext}"));
                        match conn.assemble_stream(&info, &dest).await {
                            Ok(()) if dest.is_file() => Some((dest, Some(info.mime))),
                            Ok(()) => {
                                last_err = format!("{cname}: assembled file missing");
                                None
                            }
                            Err(e) => {
                                last_err = format!("{cname}: assemble failed: {e}");
                                None
                            }
                        }
                    }
                    Ok(Some(info)) if !info.url.is_empty() => {
                        let clean_url = info.url.split('#').next().unwrap_or(&info.url);
                        let client = httpcore.client(&cname).await;
                        let mut req = client.get(clean_url);
                        for (k, v) in &info.headers {
                            req = req.header(k, v);
                        }
                        match req.send().await {
                            Ok(resp) if resp.status().is_success() => {
                                let ext = crate::stream::ext_for_mime(&info.mime);
                                let dest = job_dir.join(format!("{ext_id}{ext}"));
                                let mut dec = conn.stream_decoder(&info, 0);
                                let mut stream = resp.bytes_stream();
                                let mut ok = true;
                                let mut written = 0u64;
                                use futures_util::StreamExt as _;
                                use tokio::io::AsyncWriteExt as _;
                                let mut file = match tokio::fs::File::create(&dest).await {
                                    Ok(f) => f,
                                    Err(_) => {
                                        last_err = "failed creating staged download".to_owned();
                                        let _ = tokio::fs::remove_dir_all(&job_dir).await;
                                        continue;
                                    }
                                };
                                while let Some(next_res) =
                                    tokio::time::timeout(Duration::from_secs(30), stream.next())
                                        .await
                                        .ok()
                                        .flatten()
                                {
                                    match next_res {
                                        Ok(chunk) => {
                                            let buf = if let Some(d) = dec.as_mut() {
                                                d.process(&chunk)
                                            } else {
                                                chunk.to_vec()
                                            };
                                            if !buf.is_empty() {
                                                if file.write_all(&buf).await.is_err() {
                                                    ok = false;
                                                    break;
                                                }
                                                written += buf.len() as u64;
                                            }
                                        }
                                        Err(_) => {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if ok && let Some(d) = dec.as_mut() {
                                    let tail = d.finish();
                                    if !tail.is_empty() {
                                        if file.write_all(&tail).await.is_err() {
                                            ok = false;
                                        } else {
                                            written += tail.len() as u64;
                                        }
                                    }
                                }
                                if ok && file.flush().await.is_ok() && written > 0 {
                                    Some((dest, Some(info.mime)))
                                } else {
                                    let _ = tokio::fs::remove_file(&dest).await;
                                    last_err = if written == 0 {
                                        format!("{cname}: empty body")
                                    } else {
                                        format!("{cname}: stream read interrupted")
                                    };
                                    None
                                }
                            }
                            _ => {
                                last_err = format!("{cname}: stream download failed");
                                None
                            }
                        }
                    }
                    _ => {
                        last_err = format!("{cname}: resolve failed");
                        None
                    }
                },
            };

        let Some((downloaded_path, mime_hint)) = downloaded else {
            let _ = sqlx::query(
                "UPDATE track_sources SET last_download_attempt_at = NOW(), last_download_error = $3 WHERE track_id = $1 AND connector = $2",
            )
            .bind(tid)
            .bind(&cname)
            .bind(&last_err)
            .execute(pool)
            .await;
            let _ = tokio::fs::remove_dir_all(&job_dir).await;
            continue;
        };

        let mut hdr = [0u8; 64];
        let n = fs::File::open(&downloaded_path)
            .and_then(|mut f| f.read(&mut hdr))
            .unwrap_or(0);
        let detected = detect_audio_mime(&downloaded_path, &hdr[..n]);
        let mime = if detected == "application/octet-stream" {
            mime_hint
                .as_deref()
                .filter(|m| !m.is_empty())
                .unwrap_or(detected)
        } else {
            detected
        };

        let res = finalize(pool, settings, tid, &downloaded_path, mime, None, false).await;
        let _ = tokio::fs::remove_dir_all(&job_dir).await;
        if let Ok(final_path) = res {
            crate::stream::invalidate_cached_stream(settings, tid);
            if let Ok(Some(local_sid)) = sqlx::query_scalar::<_, i64>(
                "SELECT id FROM track_sources WHERE track_id = $1 AND connector = 'local' ORDER BY id DESC LIMIT 1",
            )
            .bind(tid)
            .fetch_optional(pool)
            .await
                && let Ok(Ok(q)) = tokio::task::spawn_blocking(move || probe_file(&final_path)).await
            {
                let _ = upsert_track_quality(pool, tid, local_sid, &q).await;
                let _ = sqlx::query(
                    "UPDATE track_sources SET delivered_tier = $3, last_download_attempt_at = NOW(), last_download_error = NULL WHERE track_id = $1 AND connector = $2",
                )
                .bind(tid)
                .bind(&cname)
                .bind(q.tier)
                .execute(pool)
                .await;
            }
            done = true;
            break;
        }
        last_err = "finalize failed".to_owned();
    }

    if done {
        sqlx::query("UPDATE download_jobs SET status = 'done', error = NULL, updated_at = NOW() WHERE id = $1")
            .bind(jid)
            .execute(pool)
            .await?;
    } else {
        let next_status = if attempts + 1 >= MAX_ATTEMPTS {
            "failed"
        } else {
            "pending"
        };
        sqlx::query(
            "UPDATE download_jobs SET status = $2, error = $3, updated_at = NOW() WHERE id = $1",
        )
        .bind(jid)
        .bind(next_status)
        .bind(&last_err)
        .execute(pool)
        .await?;
    }

    Ok(true)
}
