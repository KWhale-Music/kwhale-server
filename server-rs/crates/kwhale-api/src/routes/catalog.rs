//! Catalog routes: tracks, albums, artists, likes/dislikes, censorship reports, stream-link, lyrics.

use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use chrono::Utc;
use kwhale_core::auth::sign_media_path;
use serde::Deserialize;
use serde_json::{Value, json};
use sqlx::Row as _;

use crate::dto::{
    Album, AlbumsPage, Artist, CensorshipReportRequest, CensorshipReportResponse, LikeAllResult,
    Lyrics, Track, TrackInfo, TrackQualityInfo, TrackSourceInfo, TrackStreamLink, TracksPage,
};
use crate::error::{ApiError, AppJson, AppQuery};
use crate::extractors::{
    AuthUser, header_idempotency_key, idempotent_get, idempotent_put, make_cursor, page_params,
    parse_id,
};
use crate::serializers::{
    album_dto_by_ids, build_artist_dto, build_lyrics, build_track_dtos, cluster_ids_for_track,
    like_all_tracks, like_track_internal, track_dto,
};
use crate::state::AppState;

#[derive(Debug, Deserialize)]
pub struct PageQuery {
    pub cursor: Option<String>,
    pub limit: Option<i64>,
}

#[derive(Debug, Deserialize)]
pub struct StreamLinkQuery {
    #[serde(default = "default_ttl")]
    pub ttl: i64,
}

fn default_ttl() -> i64 {
    3600
}

pub async fn get_track(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(track_id): Path<String>,
) -> Result<Json<Track>, ApiError> {
    let tid = parse_id(&track_id, "trackId")?;
    let dto = track_dto(&state, tid, Some(user.id))
        .await?
        .ok_or_else(|| ApiError::not_found("Track not found"))?;
    Ok(Json(dto))
}

pub async fn get_track_info(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(track_id): Path<String>,
) -> Result<Json<TrackInfo>, ApiError> {
    let tid = parse_id(&track_id, "trackId")?;
    let track = track_dto(&state, tid, Some(user.id))
        .await?
        .ok_or_else(|| ApiError::not_found("Track not found"))?;
    let isrc: Option<String> = sqlx::query("SELECT isrc FROM tracks WHERE id = $1")
        .bind(tid)
        .fetch_optional(&state.pool)
        .await?
        .and_then(|r| r.try_get("isrc").ok().flatten());

    let q_row = sqlx::query(
        r#"
        SELECT codec, bitrate_kbps, sample_rate, bit_depth, channels, lossless,
               tier, bytes, duration_sec, error
        FROM track_quality WHERE track_id = $1
        "#,
    )
    .bind(tid)
    .fetch_optional(&state.pool)
    .await?;

    let quality = q_row.map(|r| {
        let dur_f32: Option<f32> = r.try_get("duration_sec").ok().flatten();
        TrackQualityInfo {
            codec: r.try_get("codec").ok().flatten(),
            bitrate_kbps: r.try_get("bitrate_kbps").ok().flatten(),
            sample_rate: r.try_get("sample_rate").ok().flatten(),
            bit_depth: r.try_get("bit_depth").ok().flatten(),
            channels: r.try_get("channels").ok().flatten(),
            lossless: r.try_get("lossless").unwrap_or(false),
            tier: r.try_get("tier").unwrap_or(0),
            bytes: r.try_get("bytes").ok().flatten(),
            measured_duration_ms: dur_f32.map(|d| (f64::from(d) * 1000.0).round() as i64),
            error: r.try_get("error").ok().flatten(),
        }
    });

    let s_rows = sqlx::query(
        r#"
        SELECT connector, available, quality_tier
        FROM track_sources WHERE track_id = $1
        ORDER BY CASE WHEN connector = 'local' THEN 0 ELSE 1 END,
                 quality_tier DESC NULLS LAST, connector
        "#,
    )
    .bind(tid)
    .fetch_all(&state.pool)
    .await?;
    let sources = s_rows
        .into_iter()
        .map(|r| TrackSourceInfo {
            connector: r.try_get("connector").unwrap_or_default(),
            available: r.try_get("available").unwrap_or(false),
            quality_tier: r.try_get("quality_tier").ok().flatten(),
        })
        .collect();

    Ok(Json(TrackInfo {
        track,
        isrc,
        quality,
        sources,
    }))
}

pub async fn get_track_stream_link(
    State(state): State<AppState>,
    AuthUser(_user): AuthUser,
    headers: HeaderMap,
    Path(track_id): Path<String>,
    AppQuery(q): AppQuery<StreamLinkQuery>,
) -> Result<Json<TrackStreamLink>, ApiError> {
    if !(60..=86400).contains(&q.ttl) {
        return Err(ApiError::bad_request("ttl must be between 60 and 86400"));
    }
    let tid = parse_id(&track_id, "trackId")?;
    let exists = sqlx::query("SELECT id FROM tracks WHERE id = $1")
        .bind(tid)
        .fetch_optional(&state.pool)
        .await?;
    if exists.is_none() {
        return Err(ApiError::not_found("Track not found"));
    }
    let path = format!("/v1/tracks/{tid}/stream");
    let (exp, sig) = sign_media_path(
        &state.settings.jwt_secret,
        &path,
        q.ttl,
        Utc::now().timestamp(),
    );
    let proto = headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(',').next())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("http");
    let host = headers
        .get("x-forwarded-host")
        .or_else(|| headers.get("host"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(',').next())
        .map(str::trim)
        .unwrap_or("localhost");
    Ok(Json(TrackStreamLink {
        url: format!("{proto}://{host}{path}?exp={exp}&sig={sig}"),
        path,
        exp,
        sig,
    }))
}

pub async fn get_lyrics(
    State(state): State<AppState>,
    AuthUser(_user): AuthUser,
    Path(track_id): Path<String>,
) -> Result<Json<Lyrics>, ApiError> {
    let tid = parse_id(&track_id, "trackId")?;
    let row = sqlx::query("SELECT title, artists, album, duration_sec FROM tracks WHERE id = $1")
        .bind(tid)
        .fetch_optional(&state.pool)
        .await?
        .ok_or_else(|| ApiError::not_found("Track not found"))?;

    let tf_row = sqlx::query(
        "SELECT lyrics, lyrics_lrc, lyrics_lrc_source FROM track_features WHERE track_id = $1",
    )
    .bind(tid)
    .fetch_optional(&state.pool)
    .await?;
    let mut db_plain: Option<String> = tf_row
        .as_ref()
        .and_then(|r| r.try_get("lyrics").ok().flatten());
    let db_lrc: Option<String> = tf_row
        .as_ref()
        .and_then(|r| r.try_get("lyrics_lrc").ok().flatten());
    let lyrics_lrc_source: Option<String> = tf_row
        .as_ref()
        .and_then(|r| r.try_get("lyrics_lrc_source").ok().flatten());

    if let Some(lrc) = db_lrc.as_deref().filter(|s| !s.trim().is_empty()) {
        return Ok(Json(build_lyrics(tid, db_plain, Some(lrc))));
    }

    if lyrics_lrc_source.is_none() {
        let miss_key = format!("lyrics_lrclib_miss::{tid}");
        let recently_missed = sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT 1 FROM search_cache WHERE key = $1 AND expires_at > NOW())",
        )
        .bind(&miss_key)
        .fetch_one(&state.pool)
        .await
        .unwrap_or(false);

        if !recently_missed {
            let title: String = row.try_get("title").unwrap_or_default();
            let artists: Vec<String> = row
                .try_get::<Option<Vec<String>>, _>("artists")
                .ok()
                .flatten()
                .unwrap_or_default();
            let artist = artists.first().map(String::as_str).unwrap_or("");
            let album: Option<String> = row.try_get("album").ok().flatten();
            let duration_sec: i32 = row
                .try_get::<Option<i32>, _>("duration_sec")
                .ok()
                .flatten()
                .unwrap_or(0);

            let miss_ttl_hours: Option<i32> = match kwhale_connectors::providers::get_lyrics(
                &state.pool,
                &state.httpcore,
                artist,
                &title,
                duration_sec,
                album.as_deref(),
                Some(tid),
            )
            .await
            {
                Some(res) => {
                    if let Some(lrc) = res.lrc.as_deref().filter(|s| !s.trim().is_empty()) {
                        let _ = sqlx::query(
                            r#"
                            INSERT INTO track_features (track_id, lyrics, lyrics_lrc, lyrics_lrc_source)
                            VALUES ($1, $2, $3, 'lrclib')
                            ON CONFLICT (track_id) DO UPDATE SET
                                lyrics = COALESCE(track_features.lyrics, EXCLUDED.lyrics),
                                lyrics_lrc = EXCLUDED.lyrics_lrc,
                                lyrics_lrc_source = 'lrclib'
                            "#,
                        )
                        .bind(tid)
                        .bind(res.lyrics.as_deref())
                        .bind(lrc)
                        .execute(&state.pool)
                        .await;
                        let _ = sqlx::query(
                            "UPDATE tracks SET has_lyrics = TRUE WHERE id = $1 AND NOT has_lyrics",
                        )
                        .bind(tid)
                        .execute(&state.pool)
                        .await;
                        return Ok(Json(build_lyrics(tid, db_plain.or(res.lyrics), Some(lrc))));
                    } else if let Some(plain) = res.lyrics.filter(|s| !s.trim().is_empty()) {
                        let _ = sqlx::query(
                            r#"
                            INSERT INTO track_features (track_id, lyrics)
                            VALUES ($1, $2)
                            ON CONFLICT (track_id) DO UPDATE SET
                                lyrics = COALESCE(track_features.lyrics, EXCLUDED.lyrics)
                            "#,
                        )
                        .bind(tid)
                        .bind(&plain)
                        .execute(&state.pool)
                        .await;
                        let _ = sqlx::query(
                            "UPDATE tracks SET has_lyrics = TRUE WHERE id = $1 AND NOT has_lyrics",
                        )
                        .bind(tid)
                        .execute(&state.pool)
                        .await;
                        db_plain = db_plain.or(Some(plain));
                        Some(24)
                    } else {
                        Some(6)
                    }
                }
                None => Some(6),
            };

            if let Some(ttl_hours) = miss_ttl_hours {
                let _ = sqlx::query(
                    r#"
                    INSERT INTO search_cache (key, connector, payload, expires_at)
                    VALUES ($1, 'providers', $2, NOW() + make_interval(hours => $3))
                    ON CONFLICT (key) DO UPDATE
                    SET payload = EXCLUDED.payload, expires_at = EXCLUDED.expires_at
                    "#,
                )
                .bind(&miss_key)
                .bind(sqlx::types::Json(json!({ "miss": true })))
                .bind(ttl_hours)
                .execute(&state.pool)
                .await;
            }
        }
    }

    if db_plain.as_deref().is_some_and(|s| !s.trim().is_empty()) && lyrics_lrc_source.is_none() {
        let has_local = sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT 1 FROM track_sources WHERE track_id = $1 AND connector = 'local' AND available AND file_path IS NOT NULL)",
        )
        .bind(tid)
        .fetch_one(&state.pool)
        .await
        .unwrap_or(false);
        if has_local {
            let _ =
                kwhale_rec::queue::enqueue_track(&state.pool, tid, &["lyrics_sync"], false).await;
        }
    }

    Ok(Json(build_lyrics(tid, db_plain, None)))
}

pub async fn like_track(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(track_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let tid = parse_id(&track_id, "trackId")?;
    if !like_track_internal(&state.pool, user.id, tid).await? {
        return Err(ApiError::not_found("Track not found"));
    }
    if state.settings.downloader_enabled {
        let _ = kwhale_media::downloader::enqueue_if_needed(&state.pool, tid).await;
    }
    Ok(StatusCode::NO_CONTENT)
}

pub async fn unlike_track(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(track_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let tid = parse_id(&track_id, "trackId")?;
    let cluster = cluster_ids_for_track(&state.pool, tid).await?;
    sqlx::query("DELETE FROM favorites WHERE user_id = $1 AND track_id = ANY($2::bigint[])")
        .bind(user.id)
        .bind(&cluster)
        .execute(&state.pool)
        .await?;
    let rem: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM favorites WHERE track_id = ANY($1::bigint[])")
            .bind(&cluster)
            .fetch_one(&state.pool)
            .await?;
    if rem == 0 {
        sqlx::query(
            r#"
            UPDATE track_sources SET pending_delete_since = NOW()
            WHERE connector = 'local' AND permanent = FALSE
              AND pending_delete_since IS NULL
              AND track_id = ANY($1::bigint[])
            "#,
        )
        .bind(&cluster)
        .execute(&state.pool)
        .await?;
    }
    Ok(StatusCode::NO_CONTENT)
}

pub async fn dislike_track(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(track_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let tid = parse_id(&track_id, "trackId")?;
    let exists = sqlx::query("SELECT id FROM tracks WHERE id = $1")
        .bind(tid)
        .fetch_optional(&state.pool)
        .await?;
    if exists.is_none() {
        return Err(ApiError::not_found("Track not found"));
    }
    sqlx::query("INSERT INTO dislikes (user_id, track_id) VALUES ($1, $2) ON CONFLICT DO NOTHING")
        .bind(user.id)
        .bind(tid)
        .execute(&state.pool)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn undislike_track(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(track_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let tid = parse_id(&track_id, "trackId")?;
    let exists = sqlx::query("SELECT id FROM tracks WHERE id = $1")
        .bind(tid)
        .fetch_optional(&state.pool)
        .await?;
    if exists.is_none() {
        return Err(ApiError::not_found("Track not found"));
    }
    sqlx::query("DELETE FROM dislikes WHERE user_id = $1 AND track_id = $2")
        .bind(user.id)
        .bind(tid)
        .execute(&state.pool)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn report_censorship(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    headers: HeaderMap,
    Path(track_id): Path<String>,
    AppJson(body): AppJson<CensorshipReportRequest>,
) -> Result<Json<CensorshipReportResponse>, ApiError> {
    let tid = parse_id(&track_id, "trackId")?;
    let idem_key = header_idempotency_key(&headers);
    let endpoint = format!("censorship:{tid}");
    if let Some(cached) = idempotent_get(&state.pool, user.id, idem_key, &endpoint).await?
        && let Ok(parsed) = serde_json::from_value::<CensorshipReportResponse>(cached)
    {
        return Ok(Json(parsed));
    }
    if sqlx::query("SELECT id FROM tracks WHERE id = $1")
        .bind(tid)
        .fetch_optional(&state.pool)
        .await?
        .is_none()
    {
        return Err(ApiError::not_found("Track not found"));
    }

    let reason_norm: String = body.reason.trim().chars().take(64).collect();
    let reason_norm = if reason_norm.is_empty() {
        "censored".to_owned()
    } else {
        reason_norm
    };
    let comment_norm: Option<String> = body
        .comment
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(1000).collect());

    let row = sqlx::query(
        r#"
        INSERT INTO censorship_reports (user_id, track_id, reason, comment, position_ms)
        VALUES ($1, $2, $3, $4, $5)
        ON CONFLICT (user_id, track_id) DO UPDATE
        SET reason = EXCLUDED.reason,
            comment = EXCLUDED.comment,
            position_ms = EXCLUDED.position_ms,
            status = 'pending',
            updated_at = NOW()
        RETURNING id, status
        "#,
    )
    .bind(user.id)
    .bind(tid)
    .bind(&reason_norm)
    .bind(&comment_norm)
    .bind(body.position_ms)
    .fetch_one(&state.pool)
    .await?;
    let rid: i64 = row.try_get("id")?;
    let status: String = row.try_get("status")?;

    let job_kind = if reason_norm == "wrong_metadata" || reason_norm == "bad_quality" {
        "wrong_metadata"
    } else if reason_norm == "wrong_version" {
        "wrong_version"
    } else {
        "censored"
    };
    let debounce = state.settings.replacement_debounce_sec as f64;
    let shadow = state.settings.replacement_mode != "prod";

    let job_id = enqueue_replacement_job(&state.pool, tid, rid, job_kind, debounce, shadow).await?;
    if let (Some(jid), Some(hint)) = (job_id, comment_norm.as_deref()) {
        let _ = sqlx::query(
            "UPDATE replacement_jobs SET evidence = COALESCE(evidence, '{}'::jsonb) || jsonb_build_object('userHint', $2) WHERE id = $1",
        )
        .bind(jid)
        .bind(hint)
        .execute(&state.pool)
        .await;
    }

    let res = CensorshipReportResponse {
        ok: true,
        report_id: rid.to_string(),
        status,
    };
    if let Ok(val) = serde_json::to_value(&res) {
        let _ = idempotent_put(&state.pool, user.id, idem_key, &endpoint, &val).await;
    }
    Ok(Json(res))
}

async fn enqueue_replacement_job(
    pool: &sqlx::PgPool,
    tid: i64,
    rid: i64,
    job_kind: &str,
    debounce: f64,
    shadow: bool,
) -> Result<Option<i64>, sqlx::Error> {
    sqlx::query(
        "UPDATE replacement_jobs SET state = 'cancelled', finished_at = NOW(), updated_at = NOW() WHERE track_id = $1 AND state = 'review'",
    )
    .bind(tid)
    .execute(pool)
    .await?;

    let active = sqlx::query(
        r#"
        SELECT id, state FROM replacement_jobs
        WHERE track_id = $1 AND kind = $2
          AND state IN ('queued','collecting','downloading','gating','ml_processing','deciding','quality_check','applying')
        ORDER BY id DESC LIMIT 1
        "#,
    )
    .bind(tid)
    .bind(job_kind)
    .fetch_optional(pool)
    .await?;

    let job_id: Option<i64> = if let Some(a) = active {
        let jid: i64 = a.try_get("id")?;
        let st: String = a.try_get("state")?;
        if st == "queued" {
            sqlx::query(
                r#"
                UPDATE replacement_jobs
                SET report_id = $1, priority = 10,
                    run_after = NOW() + make_interval(secs => $2),
                    shadow = $3, error = NULL, finished_at = NULL, updated_at = NOW()
                WHERE id = $4
                "#,
            )
            .bind(rid)
            .bind(debounce)
            .bind(shadow)
            .bind(jid)
            .execute(pool)
            .await?;
        }
        sqlx::query(
            "UPDATE replacement_jobs SET state = 'cancelled', finished_at = NOW(), updated_at = NOW() WHERE report_id = $1 AND state = 'queued' AND id <> $2",
        )
        .bind(rid)
        .bind(jid)
        .execute(pool)
        .await?;
        Some(jid)
    } else {
        let reuse = sqlx::query(
            "SELECT id FROM replacement_jobs WHERE report_id = $1 AND state = 'queued' ORDER BY id LIMIT 1",
        )
        .bind(rid)
        .fetch_optional(pool)
        .await?;
        if let Some(rr) = reuse {
            let jid: i64 = rr.try_get("id")?;
            sqlx::query(
                r#"
                UPDATE replacement_jobs
                SET kind = $1, report_id = $2, priority = 10,
                    run_after = NOW() + make_interval(secs => $3),
                    shadow = $4, error = NULL, finished_at = NULL, updated_at = NOW()
                WHERE id = $5 AND state = 'queued'
                "#,
            )
            .bind(job_kind)
            .bind(rid)
            .bind(debounce)
            .bind(shadow)
            .bind(jid)
            .execute(pool)
            .await?;
            sqlx::query(
                "UPDATE replacement_jobs SET state = 'cancelled', finished_at = NOW(), updated_at = NOW() WHERE report_id = $1 AND state = 'queued' AND id <> $2",
            )
            .bind(rid)
            .bind(jid)
            .execute(pool)
            .await?;
            Some(jid)
        } else {
            let row = sqlx::query(
                r#"
                INSERT INTO replacement_jobs (track_id, report_id, kind, priority, run_after, shadow)
                VALUES ($1, $2, $3, 10, NOW() + make_interval(secs => $4), $5)
                RETURNING id
                "#,
            )
            .bind(tid)
            .bind(rid)
            .bind(job_kind)
            .bind(debounce)
            .bind(shadow)
            .fetch_optional(pool)
            .await?;
            row.and_then(|r| r.try_get("id").ok())
        }
    };

    if let Some(jid) = job_id {
        sqlx::query("UPDATE censorship_reports SET last_job_id = $1 WHERE id = $2")
            .bind(jid)
            .bind(rid)
            .execute(pool)
            .await?;
    }
    Ok(job_id)
}

pub async fn cancel_censorship(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(track_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let tid = parse_id(&track_id, "trackId")?;
    let rep = sqlx::query(
        "SELECT id, last_job_id FROM censorship_reports WHERE user_id = $1 AND track_id = $2",
    )
    .bind(user.id)
    .bind(tid)
    .fetch_optional(&state.pool)
    .await?;
    if let Some(r) = rep {
        let rid: i64 = r.try_get("id")?;
        let ljid: Option<i64> = r.try_get("last_job_id").ok().flatten();
        sqlx::query(
            r#"
            UPDATE replacement_jobs
            SET state = 'cancelled', finished_at = NOW(), updated_at = NOW()
            WHERE (report_id = $1 OR ($2::bigint IS NOT NULL AND id = $2::bigint))
              AND state IN ('queued','collecting','downloading','gating','ml_processing','deciding','quality_check')
            "#,
        )
        .bind(rid)
        .bind(ljid)
        .execute(&state.pool)
        .await?;
    }
    sqlx::query("DELETE FROM censorship_reports WHERE user_id = $1 AND track_id = $2")
        .bind(user.id)
        .bind(tid)
        .execute(&state.pool)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub(crate) async fn album_track_ids(
    pool: &sqlx::PgPool,
    album_id: i64,
) -> Result<Option<(AlbumMeta, Vec<i64>)>, sqlx::Error> {
    let row = sqlx::query(
        r#"
        SELECT a.id, a.title, a.artist_id, ar.name AS artist_name
        FROM albums a JOIN artists ar ON ar.id = a.artist_id
        WHERE a.id = $1
        "#,
    )
    .bind(album_id)
    .fetch_optional(pool)
    .await?;
    let Some(r) = row else {
        return Ok(None);
    };
    let title: String = r.try_get("title").unwrap_or_default();
    let artist_name: String = r.try_get("artist_name").unwrap_or_default();
    let t_rows = sqlx::query(
        r#"
        SELECT t.id FROM tracks t
        WHERE lower(regexp_replace(COALESCE(t.album, ''), '\s+', '', 'g'))
              = lower(regexp_replace($1, '\s+', '', 'g'))
          AND EXISTS (
              SELECT 1 FROM unnest(t.artists) AS an(name)
              WHERE public.artist_matches(an.name, $2)
          )
        ORDER BY t.disc_number NULLS FIRST, t.track_number NULLS FIRST, t.id
        LIMIT 500
        "#,
    )
    .bind(&title)
    .bind(&artist_name)
    .fetch_all(pool)
    .await?;
    let ids = t_rows
        .into_iter()
        .filter_map(|x| x.try_get("id").ok())
        .collect();
    Ok(Some((AlbumMeta { id: album_id }, ids)))
}

pub(crate) struct AlbumMeta {
    pub(crate) id: i64,
}

pub async fn get_album(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(album_id): Path<String>,
) -> Result<Json<Album>, ApiError> {
    let aid = parse_id(&album_id, "albumId")?;
    let Some((meta, track_ids)) = album_track_ids(&state.pool, aid).await? else {
        return Err(ApiError::not_found("Album not found"));
    };
    let mut alb = album_dto_by_ids(&state, &[meta.id], Some(user.id))
        .await?
        .into_iter()
        .next()
        .ok_or_else(|| ApiError::not_found("Album not found"))?;
    let tracks = build_track_dtos(&state, &track_ids, Some(user.id)).await?;
    if alb.track_count == 0 {
        alb.track_count = tracks.len() as i32;
    }
    alb.tracks = tracks;
    Ok(Json(alb))
}

pub async fn get_album_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(album_id): Path<String>,
    AppQuery(q): AppQuery<PageQuery>,
) -> Result<Json<TracksPage>, ApiError> {
    let aid = parse_id(&album_id, "albumId")?;
    let (lim, offset) = page_params(q.cursor.as_deref(), q.limit)?;
    let Some((_meta, ids)) = album_track_ids(&state.pool, aid).await? else {
        return Err(ApiError::not_found("Album not found"));
    };
    let total = ids.len() as i64;
    let start = (offset as usize).min(ids.len());
    let end = (start + lim as usize).min(ids.len());
    let items = build_track_dtos(&state, &ids[start..end], Some(user.id)).await?;
    Ok(Json(TracksPage {
        items,
        next_cursor: make_cursor(offset, total, lim),
        total: None,
    }))
}

pub async fn like_album(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(album_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let aid = parse_id(&album_id, "albumId")?;
    if sqlx::query("SELECT id FROM albums WHERE id = $1")
        .bind(aid)
        .fetch_optional(&state.pool)
        .await?
        .is_none()
    {
        return Err(ApiError::not_found("Album not found"));
    }
    sqlx::query(
        "INSERT INTO favorite_albums (user_id, album_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
    )
    .bind(user.id)
    .bind(aid)
    .execute(&state.pool)
    .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn unlike_album(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(album_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let aid = parse_id(&album_id, "albumId")?;
    sqlx::query("DELETE FROM favorite_albums WHERE user_id = $1 AND album_id = $2")
        .bind(user.id)
        .bind(aid)
        .execute(&state.pool)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn like_album_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    headers: HeaderMap,
    Path(album_id): Path<String>,
) -> Result<(StatusCode, Json<LikeAllResult>), ApiError> {
    let aid = parse_id(&album_id, "albumId")?;
    let idem_key = header_idempotency_key(&headers);
    let endpoint = format!("album-like:{aid}");
    if let Some(cached) = idempotent_get(&state.pool, user.id, idem_key, &endpoint).await?
        && let Ok(parsed) = serde_json::from_value::<LikeAllResult>(cached)
    {
        return Ok((StatusCode::ACCEPTED, Json(parsed)));
    }
    let Some((_meta, ids)) = album_track_ids(&state.pool, aid).await? else {
        return Err(ApiError::not_found("Album not found"));
    };
    let result = like_all_tracks(&state.pool, &ids, user.id).await;
    if let Ok(val) = serde_json::to_value(&result) {
        let _ = idempotent_put(&state.pool, user.id, idem_key, &endpoint, &val).await;
    }
    Ok((StatusCode::ACCEPTED, Json(result)))
}

pub(crate) async fn db_artist_track_ids(
    pool: &sqlx::PgPool,
    artist_id: i64,
    artist_name: &str,
    limit: i64,
    offset: i64,
) -> Result<(Vec<i64>, i64), sqlx::Error> {
    let total: i64 = sqlx::query_scalar(
        r#"
        SELECT COUNT(*) FROM tracks t
        WHERE EXISTS (SELECT 1 FROM track_artists ta WHERE ta.track_id = t.id AND ta.artist_id = $1)
           OR EXISTS (SELECT 1 FROM unnest(t.artists) AS an(name) WHERE public.artist_matches(an.name, $2))
        "#,
    )
    .bind(artist_id)
    .bind(artist_name)
    .fetch_one(pool)
    .await?;

    let rows = sqlx::query(
        r#"
        SELECT t.id FROM tracks t
        WHERE EXISTS (SELECT 1 FROM track_artists ta WHERE ta.track_id = t.id AND ta.artist_id = $1)
           OR EXISTS (SELECT 1 FROM unnest(t.artists) AS an(name) WHERE public.artist_matches(an.name, $2))
        ORDER BY t.year DESC NULLS LAST, t.id DESC
        LIMIT $3 OFFSET $4
        "#,
    )
    .bind(artist_id)
    .bind(artist_name)
    .bind(limit)
    .bind(offset)
    .fetch_all(pool)
    .await?;

    let ids = rows
        .into_iter()
        .filter_map(|r| r.try_get("id").ok())
        .collect();
    Ok((ids, total))
}

async fn db_artist_album_ids(
    pool: &sqlx::PgPool,
    artist_id: i64,
    artist_name: &str,
) -> Result<Vec<i64>, sqlx::Error> {
    let rows = sqlx::query(
        r#"
        SELECT a.id FROM albums a
        JOIN artists ar ON ar.id = a.artist_id
        WHERE a.artist_id = $1 OR public.artist_matches(ar.name, $2)
        ORDER BY a.year DESC NULLS LAST, a.id DESC
        LIMIT 200
        "#,
    )
    .bind(artist_id)
    .bind(artist_name)
    .fetch_all(pool)
    .await?;
    Ok(rows
        .into_iter()
        .filter_map(|r| r.try_get("id").ok())
        .collect())
}

pub async fn get_artist(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(artist_id): Path<String>,
) -> Result<Json<Artist>, ApiError> {
    let aid = parse_id(&artist_id, "artistId")?;
    let Some(row) = sqlx::query("SELECT id, name, cover_url, genre FROM artists WHERE id = $1")
        .bind(aid)
        .fetch_optional(&state.pool)
        .await?
    else {
        return Err(ApiError::not_found("Artist not found"));
    };
    let name: String = row.try_get("name").unwrap_or_default();
    let cover_url: Option<String> = row.try_get("cover_url").ok().flatten();
    let genre: Option<String> = row.try_get("genre").ok().flatten();
    let is_fav =
        sqlx::query("SELECT 1 FROM favorite_artists WHERE user_id = $1 AND artist_id = $2")
            .bind(user.id)
            .bind(aid)
            .fetch_optional(&state.pool)
            .await?
            .is_some();

    let album_ids = db_artist_album_ids(&state.pool, aid, &name).await?;
    let albums = album_dto_by_ids(&state, &album_ids, Some(user.id)).await?;
    let latest_release = albums.first().cloned();
    let (top_ids, _) = db_artist_track_ids(&state.pool, aid, &name, 20, 0).await?;
    let top_tracks = build_track_dtos(&state, &top_ids, Some(user.id)).await?;

    Ok(Json(
        build_artist_dto(
            &state,
            aid,
            name,
            cover_url,
            genre,
            is_fav,
            albums,
            top_tracks,
            latest_release,
        )
        .await?,
    ))
}

pub async fn get_artist_albums(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(artist_id): Path<String>,
    AppQuery(q): AppQuery<PageQuery>,
) -> Result<Json<AlbumsPage>, ApiError> {
    let aid = parse_id(&artist_id, "artistId")?;
    let (lim, offset) = page_params(q.cursor.as_deref(), q.limit)?;
    let Some(row) = sqlx::query("SELECT name FROM artists WHERE id = $1")
        .bind(aid)
        .fetch_optional(&state.pool)
        .await?
    else {
        return Err(ApiError::not_found("Artist not found"));
    };
    let name: String = row.try_get("name").unwrap_or_default();
    let ids = db_artist_album_ids(&state.pool, aid, &name).await?;
    let total = ids.len() as i64;
    let start = (offset as usize).min(ids.len());
    let end = (start + lim as usize).min(ids.len());
    let items = album_dto_by_ids(&state, &ids[start..end], Some(user.id)).await?;
    Ok(Json(AlbumsPage {
        items,
        next_cursor: make_cursor(offset, total, lim),
        total: None,
    }))
}

pub async fn get_artist_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(artist_id): Path<String>,
    AppQuery(q): AppQuery<PageQuery>,
) -> Result<Json<TracksPage>, ApiError> {
    let aid = parse_id(&artist_id, "artistId")?;
    let (lim, offset) = page_params(q.cursor.as_deref(), q.limit)?;
    let Some(row) = sqlx::query("SELECT name FROM artists WHERE id = $1")
        .bind(aid)
        .fetch_optional(&state.pool)
        .await?
    else {
        return Err(ApiError::not_found("Artist not found"));
    };
    let name: String = row.try_get("name").unwrap_or_default();
    let (ids, total) = db_artist_track_ids(&state.pool, aid, &name, lim, offset).await?;
    let items = build_track_dtos(&state, &ids, Some(user.id)).await?;
    Ok(Json(TracksPage {
        items,
        next_cursor: make_cursor(offset, total, lim),
        total: Some(total),
    }))
}

pub async fn get_artist_top_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(artist_id): Path<String>,
    AppQuery(q): AppQuery<PageQuery>,
) -> Result<Json<TracksPage>, ApiError> {
    let aid = parse_id(&artist_id, "artistId")?;
    let lim = q.limit.unwrap_or(50).clamp(1, 100);
    let Some(row) = sqlx::query("SELECT name FROM artists WHERE id = $1")
        .bind(aid)
        .fetch_optional(&state.pool)
        .await?
    else {
        return Err(ApiError::not_found("Artist not found"));
    };
    let name: String = row.try_get("name").unwrap_or_default();
    let (ids, _) = db_artist_track_ids(&state.pool, aid, &name, lim, 0).await?;
    let items = build_track_dtos(&state, &ids, Some(user.id)).await?;
    Ok(Json(TracksPage {
        items,
        next_cursor: None,
        total: None,
    }))
}

fn schedule_artist_sync(state: &AppState, artist_id: i64) {
    let pool = state.pool.clone();
    let registry = state.registry.clone();
    tokio::spawn(async move {
        let _ = sqlx::query(
            r#"
            INSERT INTO artist_sync_state (artist_id, status, updated_at)
            VALUES ($1, 'running', NOW())
            ON CONFLICT (artist_id) DO UPDATE SET status = 'running', error = NULL, updated_at = NOW()
            "#,
        )
        .bind(artist_id)
        .execute(&pool)
        .await;

        let srcs = sqlx::query(
            "SELECT connector, external_id FROM artist_sources WHERE artist_id = $1 AND connector <> 'local' LIMIT 4",
        )
        .bind(artist_id)
        .fetch_all(&pool)
        .await
        .unwrap_or_default();

        let mut albums_found = 0i32;
        let mut tracks_found = 0i32;
        let mut last_err: Option<String> = None;
        for r in srcs {
            let conn_name: String = r.try_get("connector").unwrap_or_default();
            let ext_id: String = r.try_get("external_id").unwrap_or_default();
            let Some(conn) = registry.get(&conn_name) else {
                continue;
            };
            match conn.artist_albums(&ext_id).await {
                Ok(albs) => albums_found += albs.len() as i32,
                Err(e) => last_err = Some(e.to_string()),
            }
            match conn.artist_top_tracks(&ext_id).await {
                Ok(trks) => tracks_found += trks.len() as i32,
                Err(e) => last_err = Some(e.to_string()),
            }
        }
        let status = if last_err.is_some() && albums_found == 0 && tracks_found == 0 {
            "error"
        } else {
            "done"
        };
        let _ = sqlx::query(
            r#"
            UPDATE artist_sync_state
            SET status = $2, albums_found = $3, tracks_found = $4, error = $5, updated_at = NOW()
            WHERE artist_id = $1
            "#,
        )
        .bind(artist_id)
        .bind(status)
        .bind(albums_found)
        .bind(tracks_found)
        .bind(last_err.as_deref())
        .execute(&pool)
        .await;
    });
}

pub async fn like_artist(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(artist_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let aid = parse_id(&artist_id, "artistId")?;
    if sqlx::query("SELECT id FROM artists WHERE id = $1")
        .bind(aid)
        .fetch_optional(&state.pool)
        .await?
        .is_none()
    {
        return Err(ApiError::not_found("Artist not found"));
    }
    sqlx::query(
        "INSERT INTO favorite_artists (user_id, artist_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
    )
    .bind(user.id)
    .bind(aid)
    .execute(&state.pool)
    .await?;
    schedule_artist_sync(&state, aid);
    Ok(StatusCode::NO_CONTENT)
}

pub async fn unlike_artist(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(artist_id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let aid = parse_id(&artist_id, "artistId")?;
    sqlx::query("DELETE FROM favorite_artists WHERE user_id = $1 AND artist_id = $2")
        .bind(user.id)
        .bind(aid)
        .execute(&state.pool)
        .await?;
    let still_liked: bool =
        sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM favorite_artists WHERE artist_id = $1)")
            .bind(aid)
            .fetch_one(&state.pool)
            .await
            .unwrap_or(false);
    if !still_liked {
        let _ = sqlx::query("UPDATE artists SET last_seen_at = NOW() WHERE id = $1")
            .bind(aid)
            .execute(&state.pool)
            .await;
    }
    Ok(StatusCode::NO_CONTENT)
}

pub async fn sync_artist_status(
    State(state): State<AppState>,
    AuthUser(_user): AuthUser,
    Path(artist_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let aid = parse_id(&artist_id, "artistId")?;
    if sqlx::query("SELECT 1 FROM artists WHERE id = $1")
        .bind(aid)
        .fetch_optional(&state.pool)
        .await?
        .is_none()
    {
        return Err(ApiError::not_found("Artist not found"));
    }
    let row = sqlx::query(
        "SELECT status, albums_found, tracks_found, error FROM artist_sync_state WHERE artist_id = $1",
    )
    .bind(aid)
    .fetch_optional(&state.pool)
    .await?;
    match row {
        Some(r) => Ok(Json(json!({
            "artistId": aid.to_string(),
            "status": r.try_get::<String, _>("status").unwrap_or_else(|_| "idle".to_owned()),
            "albumsFound": r.try_get::<Option<i32>, _>("albums_found").ok().flatten().unwrap_or(0),
            "tracksFound": r.try_get::<Option<i32>, _>("tracks_found").ok().flatten().unwrap_or(0),
            "error": r.try_get::<Option<String>, _>("error").ok().flatten(),
        }))),
        None => Ok(Json(json!({
            "artistId": aid.to_string(),
            "status": "idle",
            "albumsFound": 0,
            "tracksFound": 0,
            "error": null,
        }))),
    }
}

pub async fn sync_artist_now(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(artist_id): Path<String>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let aid = parse_id(&artist_id, "artistId")?;
    schedule_artist_sync(&state, aid);
    let Json(val) = sync_artist_status(State(state), AuthUser(user), Path(artist_id)).await?;
    Ok((StatusCode::ACCEPTED, Json(val)))
}
