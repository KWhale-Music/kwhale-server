//! Friday "Новые релизы" playlist generator for liked artists.

use std::collections::HashSet;

use chrono::{Datelike, Duration, NaiveDate, Utc};
use serde::Serialize;
use sqlx::{PgPool, Row as _};

const PLAYLIST_NAME: &str = "Новинки пятницы";
const MAX_TRACKS: usize = 100;

#[derive(Debug, Clone, Serialize)]
pub struct WeeklyRunReport {
    pub users: usize,
    pub tracks: usize,
    pub skipped_not_friday: bool,
}

async fn album_track_ids(pool: &PgPool, album_id: i64) -> Vec<i64> {
    sqlx::query_scalar::<_, i64>(
        r#"
        SELECT t.id
        FROM tracks t
        JOIN albums a ON a.id = $1
        JOIN artists ar ON ar.id = a.artist_id
        WHERE (
            lower(regexp_replace(COALESCE(t.album, ''), '\s+', '', 'g'))
                = lower(regexp_replace(a.title, '\s+', '', 'g'))
            OR lower(COALESCE(t.album, '')) LIKE lower(a.title) || '%'
        )
          AND EXISTS (
              SELECT 1 FROM unnest(t.artists) AS an(name)
              WHERE public.artist_matches(an.name, ar.name)
          )
        ORDER BY t.disc_number NULLS FIRST, t.track_number NULLS FIRST, t.id
        LIMIT 20
        "#,
    )
    .bind(album_id)
    .fetch_all(pool)
    .await
    .unwrap_or_default()
}

async fn run_user(
    pool: &PgPool,
    user_id: i32,
    cutoff: NaiveDate,
    today: NaiveDate,
) -> Result<usize, sqlx::Error> {
    let release_ids: Vec<i64> = sqlx::query_scalar(
        r#"
        SELECT a.id
        FROM albums a
        JOIN artists ar ON ar.id = a.artist_id
        WHERE a.release_date IS NOT NULL
          AND a.release_date >= $2
          AND a.release_date <= $3
          AND EXISTS (
              SELECT 1
              FROM favorite_artists fa
              JOIN artists liked ON liked.id = fa.artist_id
              WHERE fa.user_id = $1
                AND public.artist_matches(ar.name, liked.name)
          )
        ORDER BY a.release_date DESC, a.id DESC
        LIMIT 50
        "#,
    )
    .bind(user_id)
    .bind(cutoff)
    .bind(today)
    .fetch_all(pool)
    .await?;

    let mut track_ids = Vec::new();
    let mut seen = HashSet::new();
    for aid in release_ids {
        for tid in album_track_ids(pool, aid).await {
            if seen.insert(tid) {
                track_ids.push(tid);
                if track_ids.len() >= MAX_TRACKS {
                    break;
                }
            }
        }
        if track_ids.len() >= MAX_TRACKS {
            break;
        }
    }

    let existing_pid: Option<i64> =
        sqlx::query_scalar("SELECT playlist_id FROM weekly_release_playlists WHERE user_id = $1")
            .bind(user_id)
            .fetch_optional(pool)
            .await?
            .flatten();

    let desc = format!("Релизы любимых артистов за последние 7 дней · {today}");
    let playlist_id = match existing_pid {
        Some(pid) => {
            let exists: Option<i64> =
                sqlx::query_scalar("SELECT id FROM playlists WHERE id = $1 AND user_id = $2")
                    .bind(pid)
                    .bind(user_id)
                    .fetch_optional(pool)
                    .await?;
            if let Some(id) = exists {
                sqlx::query(
                    r#"
                    UPDATE playlists
                    SET name = $2, description = $3, is_system = TRUE,
                        source = 'recommendation', updated_at = NOW()
                    WHERE id = $1
                    "#,
                )
                .bind(id)
                .bind(PLAYLIST_NAME)
                .bind(&desc)
                .execute(pool)
                .await?;
                id
            } else {
                create_weekly_playlist(pool, user_id, &desc).await?
            }
        }
        None => create_weekly_playlist(pool, user_id, &desc).await?,
    };

    let mut tx = pool.begin().await?;
    sqlx::query("DELETE FROM playlist_tracks WHERE playlist_id = $1")
        .bind(playlist_id)
        .execute(&mut *tx)
        .await?;
    for (pos, &tid) in track_ids.iter().enumerate() {
        sqlx::query(
            r#"
            INSERT INTO playlist_tracks (playlist_id, track_id, position, added_at)
            VALUES ($1, $2, $3, NOW())
            ON CONFLICT (playlist_id, track_id) DO NOTHING
            "#,
        )
        .bind(playlist_id)
        .bind(tid)
        .bind(pos as i32)
        .execute(&mut *tx)
        .await?;
    }
    sqlx::query(
        r#"
        INSERT INTO weekly_release_playlists (user_id, playlist_id, updated_at)
        VALUES ($1, $2, NOW())
        ON CONFLICT (user_id) DO UPDATE
        SET playlist_id = EXCLUDED.playlist_id, updated_at = NOW()
        "#,
    )
    .bind(user_id)
    .bind(playlist_id)
    .execute(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(track_ids.len())
}

async fn create_weekly_playlist(
    pool: &PgPool,
    user_id: i32,
    desc: &str,
) -> Result<i64, sqlx::Error> {
    sqlx::query_scalar(
        r#"
        INSERT INTO playlists (user_id, name, description, visibility, is_system, source, created_at, updated_at)
        VALUES ($1, $2, $3, 'private', TRUE, 'recommendation', NOW(), NOW())
        RETURNING id
        "#,
    )
    .bind(user_id)
    .bind(PLAYLIST_NAME)
    .bind(desc)
    .fetch_one(pool)
    .await
}

pub async fn run(pool: &PgPool, force: bool) -> Result<WeeklyRunReport, sqlx::Error> {
    let today = Utc::now().date_naive();
    if !force && today.weekday() != chrono::Weekday::Fri {
        return Ok(WeeklyRunReport {
            users: 0,
            tracks: 0,
            skipped_not_friday: true,
        });
    }
    let cutoff = today - Duration::days(7);
    let rows = sqlx::query("SELECT DISTINCT user_id FROM favorite_artists ORDER BY user_id")
        .fetch_all(pool)
        .await?;
    let mut processed = 0usize;
    let mut total_tracks = 0usize;
    for r in rows {
        let uid: i32 = r.try_get("user_id")?;
        match run_user(pool, uid, cutoff, today).await {
            Ok(n) => {
                total_tracks += n;
                processed += 1;
            }
            Err(err) => {
                tracing::warn!(user_id = uid, error = %err, "weekly releases failed for user");
            }
        }
    }
    Ok(WeeklyRunReport {
        users: processed,
        tracks: total_tracks,
        skipped_not_friday: false,
    })
}
