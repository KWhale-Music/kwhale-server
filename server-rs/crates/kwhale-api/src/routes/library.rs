//! Home, library, history, events, and scoring profile routes.

use std::collections::{HashMap, HashSet};

use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use chrono::{DateTime, Utc};
use kwhale_core::identity::identity_hash;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};
use sqlx::Row as _;
use uuid::Uuid;

use crate::dto::{
    AlbumsPage, EventBatch, HistoryEntry, HistoryPage, HomeItem, HomeResponse, HomeSection,
    LibraryRevision, PlaylistReorder, PlaylistsPage, ReplacedTrackEntry, TracksPage,
    TracksReorderResult,
};
use crate::error::{ApiError, AppJson, AppQuery};
use crate::extractors::{AdminUser, AuthUser, make_cursor, page_params, parse_id};
use crate::serializers::{album_dto_by_ids, build_playlist_dto, build_track_dtos};
use crate::state::AppState;

#[derive(Debug, Deserialize)]
pub struct LibraryTracksQuery {
    pub cursor: Option<String>,
    pub limit: Option<i64>,
    #[serde(default = "default_sort")]
    pub sort: String,
    pub q: Option<String>,
}

fn default_sort() -> String {
    "default".to_owned()
}

#[derive(Debug, Deserialize)]
pub struct PageQuery {
    pub cursor: Option<String>,
    pub limit: Option<i64>,
}

pub async fn home(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
) -> Result<Json<HomeResponse>, ApiError> {
    let rows = sqlx::query(
        r#"
        SELECT track_id FROM events
        WHERE user_id = $1 AND type = 'play' AND track_id IS NOT NULL
        ORDER BY occurred_at DESC NULLS LAST, received_at DESC
        LIMIT 60
        "#,
    )
    .bind(user.id)
    .fetch_all(&state.pool)
    .await?;

    let mut recent_ids = Vec::new();
    let mut seen = HashSet::new();
    for r in rows {
        let tid: i64 = r.try_get("track_id")?;
        if seen.insert(tid) {
            recent_ids.push(tid);
            if recent_ids.len() >= 20 {
                break;
            }
        }
    }

    let mut sections = Vec::new();
    if !recent_ids.is_empty() {
        let tracks = build_track_dtos(&state, &recent_ids, Some(user.id)).await?;
        sections.push(HomeSection {
            id: "recent".to_owned(),
            kind: "shelf".to_owned(),
            layout: "carousel".to_owned(),
            title: Some("Недавно прослушанное".to_owned()),
            subtitle: None,
            items: tracks
                .into_iter()
                .map(|t| HomeItem {
                    item_type: "track".to_owned(),
                    track: Some(t),
                })
                .collect(),
            see_all: false,
            next_cursor: None,
        });
    }
    Ok(Json(HomeResponse { sections }))
}

pub async fn library_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppQuery(q): AppQuery<LibraryTracksQuery>,
) -> Result<Json<TracksPage>, ApiError> {
    let (lim, offset) = page_params(q.cursor.as_deref(), q.limit)?;
    let order_sql = match q.sort.as_str() {
        "title" => "lower(t.title)",
        "artist" => "lower(array_to_string(t.artists, ', '))",
        _ => "f.created_at DESC",
    };
    let needle = q.q.as_deref().map(str::trim).unwrap_or("");

    let (total, rows) = if needle.is_empty() {
        let total: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM favorites f JOIN tracks t ON t.id = f.track_id WHERE f.user_id = $1",
        )
        .bind(user.id)
        .fetch_one(&state.pool)
        .await?;
        let sql = format!(
            "SELECT f.track_id, t.title, t.artists, t.duration_sec FROM favorites f JOIN tracks t ON t.id = f.track_id WHERE f.user_id = $1 ORDER BY {order_sql} LIMIT $2 OFFSET $3"
        );
        let rows = sqlx::query(kwhale_db::sqlx::AssertSqlSafe(sql))
            .bind(user.id)
            .bind(lim)
            .bind(offset)
            .fetch_all(&state.pool)
            .await?;
        (total, rows)
    } else {
        let pattern = format!("%{needle}%");
        let total: i64 = sqlx::query_scalar(
            r#"
            SELECT COUNT(*) FROM favorites f JOIN tracks t ON t.id = f.track_id
            WHERE f.user_id = $1
              AND (t.title ILIKE $2 OR t.artists_text ILIKE $2 OR COALESCE(t.album, '') ILIKE $2)
            "#,
        )
        .bind(user.id)
        .bind(&pattern)
        .fetch_one(&state.pool)
        .await?;
        let sql = format!(
            r#"
            SELECT f.track_id, t.title, t.artists, t.duration_sec FROM favorites f JOIN tracks t ON t.id = f.track_id
            WHERE f.user_id = $1
              AND (t.title ILIKE $2 OR t.artists_text ILIKE $2 OR COALESCE(t.album, '') ILIKE $2)
            ORDER BY {order_sql} LIMIT $3 OFFSET $4
            "#
        );
        let rows = sqlx::query(kwhale_db::sqlx::AssertSqlSafe(sql))
            .bind(user.id)
            .bind(&pattern)
            .bind(lim)
            .bind(offset)
            .fetch_all(&state.pool)
            .await?;
        (total, rows)
    };

    let mut seen: HashMap<String, Vec<i32>> = HashMap::new();
    let mut ids = Vec::new();
    for r in rows {
        let tid: i64 = r.try_get("track_id")?;
        let title: String = r.try_get("title").unwrap_or_default();
        let artists: Vec<String> = r.try_get("artists").unwrap_or_default();
        let dur: i32 = r
            .try_get::<Option<i32>, _>("duration_sec")
            .ok()
            .flatten()
            .unwrap_or(0);
        let ih = identity_hash(Some(&title), &artists);
        let durs = seen.entry(ih).or_default();
        if durs.iter().any(|&d| (dur - d).abs() <= 15) {
            continue;
        }
        durs.push(dur);
        ids.push(tid);
    }

    let items = build_track_dtos(&state, &ids, Some(user.id)).await?;
    Ok(Json(TracksPage {
        items,
        next_cursor: make_cursor(offset, total, lim),
        total: Some(total),
    }))
}

pub async fn reorder_library_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppJson(body): AppJson<PlaylistReorder>,
) -> Result<Json<TracksReorderResult>, ApiError> {
    if body.track_ids.is_empty() || body.track_ids.len() > 5000 {
        return Err(ApiError::bad_request(
            "trackIds must contain 1..5000 entries",
        ));
    }
    let mut input_ids = Vec::with_capacity(body.track_ids.len());
    for raw in &body.track_ids {
        input_ids.push(parse_id(raw, "trackId")?);
    }

    let rows =
        sqlx::query("SELECT track_id FROM favorites WHERE user_id = $1 ORDER BY created_at DESC")
            .bind(user.id)
            .fetch_all(&state.pool)
            .await?;
    let current_ids: Vec<i64> = rows
        .into_iter()
        .filter_map(|r| r.try_get("track_id").ok())
        .collect();
    let current_set: HashSet<i64> = current_ids.iter().copied().collect();

    let mut seen = HashSet::new();
    let mut ordered = Vec::new();
    for tid in input_ids {
        if current_set.contains(&tid) && seen.insert(tid) {
            ordered.push(tid);
        }
    }
    let matched = ordered.len() as i64;
    for tid in &current_ids {
        if !seen.contains(tid) {
            ordered.push(*tid);
        }
    }
    if ordered.is_empty() {
        return Ok(Json(TracksReorderResult {
            updated: 0,
            matched: 0,
            total: 0,
        }));
    }

    sqlx::query(
        r#"
        UPDATE favorites AS f
        SET created_at = NOW() - (v.pos * INTERVAL '1 millisecond')
        FROM unnest($2::bigint[]) WITH ORDINALITY AS v(tid, pos)
        WHERE f.user_id = $1 AND f.track_id = v.tid
        "#,
    )
    .bind(user.id)
    .bind(&ordered)
    .execute(&state.pool)
    .await?;

    Ok(Json(TracksReorderResult {
        updated: ordered.len() as i64,
        matched,
        total: current_ids.len() as i64,
    }))
}

pub async fn library_revision(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
) -> Result<Json<LibraryRevision>, ApiError> {
    let fav_row = sqlx::query(
        r#"
        SELECT
            COUNT(*) AS cnt,
            COALESCE(
                md5(string_agg(
                    track_id::text || ':' || to_char(created_at AT TIME ZONE 'UTC', 'YYYYMMDDHH24MISSUS'),
                    ',' ORDER BY created_at DESC, track_id DESC
                )),
                'empty'
            ) AS rev
        FROM favorites WHERE user_id = $1
        "#,
    )
    .bind(user.id)
    .fetch_one(&state.pool)
    .await?;

    let pl_row = sqlx::query(
        r#"
        SELECT
            COUNT(*) AS cnt,
            COALESCE(
                md5(string_agg(
                    p.id::text || ':' || p.name || ':' || COALESCE(p.cover_image_id, '')
                    || ':' || to_char(p.updated_at AT TIME ZONE 'UTC', 'YYYYMMDDHH24MISSUS')
                    || ':' || COALESCE(pf.created_us, '')
                    || ':' || COALESCE(pc.trk_cnt, 0)::text,
                    '|' ORDER BY p.updated_at DESC, p.id DESC
                )),
                'empty'
            ) AS rev
        FROM playlists p
        LEFT JOIN (
            SELECT playlist_id,
                   to_char(created_at AT TIME ZONE 'UTC', 'YYYYMMDDHH24MISSUS') AS created_us
            FROM playlist_follows WHERE user_id = $1
        ) pf ON pf.playlist_id = p.id
        LEFT JOIN LATERAL (
            SELECT COUNT(*) AS trk_cnt FROM playlist_tracks pt WHERE pt.playlist_id = p.id
        ) pc ON TRUE
        WHERE (p.user_id = $1 OR pf.playlist_id IS NOT NULL)
          AND NOT (
              p.source = 'recommendation' AND p.is_system = TRUE
              AND COALESCE(pc.trk_cnt, 0) = 0
          )
        "#,
    )
    .bind(user.id)
    .fetch_one(&state.pool)
    .await?;

    let al_row = sqlx::query(
        r#"
        SELECT
            COUNT(*) AS cnt,
            COALESCE(
                md5(string_agg(
                    album_id::text || ':' || to_char(created_at AT TIME ZONE 'UTC', 'YYYYMMDDHH24MISSUS'),
                    ',' ORDER BY created_at DESC, album_id DESC
                )),
                'empty'
            ) AS rev
        FROM favorite_albums WHERE user_id = $1
        "#,
    )
    .bind(user.id)
    .fetch_one(&state.pool)
    .await?;

    let tracks_rev: String = fav_row
        .try_get("rev")
        .unwrap_or_else(|_| "empty".to_owned());
    let pl_rev: String = pl_row.try_get("rev").unwrap_or_else(|_| "empty".to_owned());
    let al_rev: String = al_row.try_get("rev").unwrap_or_else(|_| "empty".to_owned());

    let mut h1 = Sha256::new();
    h1.update(format!("{pl_rev}:{al_rev}").as_bytes());
    let collections_rev = hex::encode(h1.finalize())[..24].to_owned();

    let mut h2 = Sha256::new();
    h2.update(format!("{tracks_rev}:{collections_rev}").as_bytes());
    let combined = hex::encode(h2.finalize())[..24].to_owned();

    // `replacedTracks` is surfaced separately and MUST NOT alter revision digests.
    let rep_rows = sqlx::query(
        r#"
        SELECT track_id, replaced_at_iso FROM (
            SELECT DISTINCT ON (track_id)
                   track_id::text AS track_id,
                   to_char(created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.US"Z"') AS replaced_at_iso,
                   created_at AS ca
            FROM track_versions
            WHERE rolled_back_at IS NULL AND created_at >= NOW() - INTERVAL '30 days'
            ORDER BY track_id, created_at DESC
        ) sub
        ORDER BY ca DESC, track_id DESC
        LIMIT 200
        "#,
    )
    .fetch_all(&state.pool)
    .await?;

    let replaced_tracks = rep_rows
        .into_iter()
        .map(|r| ReplacedTrackEntry {
            track_id: r.try_get("track_id").unwrap_or_default(),
            replaced_at: r.try_get("replaced_at_iso").unwrap_or_default(),
        })
        .collect();

    Ok(Json(LibraryRevision {
        revision: combined,
        tracks_revision: tracks_rev,
        collections_revision: collections_rev,
        total_tracks: fav_row.try_get("cnt").unwrap_or(0),
        playlist_count: pl_row.try_get("cnt").unwrap_or(0),
        album_count: al_row.try_get("cnt").unwrap_or(0),
        replaced_tracks,
    }))
}

pub async fn library_playlists(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppQuery(q): AppQuery<PageQuery>,
) -> Result<Json<PlaylistsPage>, ApiError> {
    let (lim, offset) = page_params(q.cursor.as_deref(), q.limit)?;
    let total: i64 = sqlx::query_scalar(
        r#"
        SELECT COUNT(*) FROM playlists p
        WHERE (p.user_id = $1 OR EXISTS (SELECT 1 FROM playlist_follows f WHERE f.playlist_id = p.id AND f.user_id = $1))
          AND NOT (
              p.source = 'recommendation' AND p.is_system = TRUE
              AND NOT EXISTS (SELECT 1 FROM playlist_tracks pt WHERE pt.playlist_id = p.id)
          )
        "#,
    )
    .bind(user.id)
    .fetch_one(&state.pool)
    .await?;

    let rows = sqlx::query(
        r#"
        SELECT p.*,
               (SELECT COUNT(*) FROM playlist_tracks pt WHERE pt.playlist_id = p.id) AS track_count,
               EXISTS (SELECT 1 FROM playlist_follows pf2 WHERE pf2.playlist_id = p.id AND pf2.user_id = $1) AS is_following
        FROM playlists p
        WHERE (p.user_id = $1 OR EXISTS (SELECT 1 FROM playlist_follows f WHERE f.playlist_id = p.id AND f.user_id = $1))
          AND NOT (
              p.source = 'recommendation' AND p.is_system = TRUE
              AND NOT EXISTS (SELECT 1 FROM playlist_tracks pt WHERE pt.playlist_id = p.id)
          )
        ORDER BY p.updated_at DESC
        LIMIT $2 OFFSET $3
        "#,
    )
    .bind(user.id)
    .bind(lim)
    .bind(offset)
    .fetch_all(&state.pool)
    .await?;

    let mut items = Vec::with_capacity(rows.len());
    for r in &rows {
        items.push(build_playlist_dto(&state, r, user.id, Vec::new()).await?);
    }
    Ok(Json(PlaylistsPage {
        items,
        next_cursor: make_cursor(offset, total, lim),
        total: Some(total),
    }))
}

pub async fn library_albums(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppQuery(q): AppQuery<PageQuery>,
) -> Result<Json<AlbumsPage>, ApiError> {
    let (lim, offset) = page_params(q.cursor.as_deref(), q.limit)?;
    let total: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM favorite_albums WHERE user_id = $1")
        .bind(user.id)
        .fetch_one(&state.pool)
        .await?;
    let rows = sqlx::query(
        "SELECT album_id FROM favorite_albums WHERE user_id = $1 ORDER BY created_at DESC LIMIT $2 OFFSET $3",
    )
    .bind(user.id)
    .bind(lim)
    .bind(offset)
    .fetch_all(&state.pool)
    .await?;
    let ids: Vec<i64> = rows
        .into_iter()
        .filter_map(|r| r.try_get("album_id").ok())
        .collect();
    let items = album_dto_by_ids(&state, &ids, Some(user.id)).await?;
    Ok(Json(AlbumsPage {
        items,
        next_cursor: make_cursor(offset, total, lim),
        total: Some(total),
    }))
}

pub async fn history(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppQuery(q): AppQuery<PageQuery>,
) -> Result<Json<HistoryPage>, ApiError> {
    let (lim, offset) = page_params(q.cursor.as_deref(), q.limit)?;
    let total: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM events WHERE user_id = $1 AND type = 'play' AND track_id IS NOT NULL",
    )
    .bind(user.id)
    .fetch_one(&state.pool)
    .await?;
    let rows = sqlx::query(
        r#"
        SELECT track_id, occurred_at, payload FROM events
        WHERE user_id = $1 AND type = 'play' AND track_id IS NOT NULL
        ORDER BY occurred_at DESC NULLS LAST, received_at DESC
        LIMIT $2 OFFSET $3
        "#,
    )
    .bind(user.id)
    .bind(lim)
    .bind(offset)
    .fetch_all(&state.pool)
    .await?;
    let tids: Vec<i64> = rows
        .iter()
        .filter_map(|r| r.try_get("track_id").ok())
        .collect();
    let tracks = build_track_dtos(&state, &tids, Some(user.id)).await?;
    let by_id: HashMap<i64, _> = tracks
        .into_iter()
        .filter_map(|t| t.id.parse::<i64>().ok().map(|id| (id, t)))
        .collect();

    let mut items = Vec::with_capacity(rows.len());
    for r in rows {
        let tid: i64 = r.try_get("track_id")?;
        let Some(track) = by_id.get(&tid).cloned() else {
            continue;
        };
        let occ: Option<DateTime<Utc>> = r.try_get("occurred_at").ok().flatten();
        let payload: Option<sqlx::types::Json<Value>> = r.try_get("payload").ok().flatten();
        let context = payload.and_then(|p| {
            p.0.get("surface")
                .and_then(Value::as_str)
                .map(str::to_owned)
        });
        items.push(HistoryEntry {
            track,
            played_at: occ.map(|d| d.to_rfc3339()).unwrap_or_default(),
            context,
        });
    }

    Ok(Json(HistoryPage {
        items,
        next_cursor: make_cursor(offset, total, lim),
        total: Some(total),
    }))
}

pub async fn clear_history(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
) -> Result<StatusCode, ApiError> {
    sqlx::query(
        "DELETE FROM events WHERE user_id = $1 AND type IN ('play','pause','resume','skip','complete')",
    )
    .bind(user.id)
    .execute(&state.pool)
    .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub async fn send_events(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppJson(body): AppJson<EventBatch>,
) -> Result<StatusCode, ApiError> {
    if body.events.is_empty() || body.events.len() > 100 {
        return Err(ApiError::bad_request("events must contain 1..100 items"));
    }

    let mut tx = state.pool.begin().await?;
    for ev in &body.events {
        let event_id = Uuid::parse_str(&ev.id)
            .map_err(|_| ApiError::bad_request(format!("invalid event id: {}", ev.id)))?;
        let track_id = ev.track_id.as_deref().and_then(|s| s.parse::<i64>().ok());
        let occurred = DateTime::parse_from_rfc3339(&ev.occurred_at)
            .map(|dt| dt.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now());
        let payload = serde_json::to_value(ev).unwrap_or_else(|_| json!({}));

        sqlx::query(
            r#"
            INSERT INTO events (id, user_id, type, track_id, playback_id, payload, occurred_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (id) DO NOTHING
            "#,
        )
        .bind(event_id)
        .bind(user.id)
        .bind(&ev.event_type)
        .bind(track_id)
        .bind(&ev.playback_id)
        .bind(sqlx::types::Json(payload))
        .bind(occurred)
        .execute(&mut *tx)
        .await?;
    }
    tx.commit().await?;
    Ok(StatusCode::ACCEPTED)
}

pub async fn get_scoring_profile(
    State(state): State<AppState>,
    AuthUser(_user): AuthUser,
    Path(label): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let row = sqlx::query("SELECT params, version FROM scoring_profiles WHERE label = $1")
        .bind(&label)
        .fetch_optional(&state.pool)
        .await?;
    let (params, version) = match row {
        Some(r) => {
            let p: Option<sqlx::types::Json<Value>> = r.try_get("params").ok().flatten();
            let v: Option<i32> = r.try_get("version").ok().flatten();
            (p.map(|x| x.0).unwrap_or_else(|| json!({})), v)
        }
        None => (json!({}), None),
    };
    Ok(Json(json!({
        "label": label,
        "params": params,
        "version": version,
    })))
}

pub async fn put_scoring_profile(
    State(state): State<AppState>,
    AdminUser(_admin): AdminUser,
    Path(label): Path<String>,
    AppJson(raw): AppJson<Value>,
) -> Result<Json<Value>, ApiError> {
    let incoming = raw.get("params").filter(|v| v.is_object()).unwrap_or(&raw);
    let profile = validate_scoring_patch(incoming);

    sqlx::query(
        r#"
        INSERT INTO scoring_profiles (label, params, version, updated_at)
        VALUES ($1, $2, 1, NOW())
        ON CONFLICT (label) DO UPDATE
        SET params = EXCLUDED.params,
            version = scoring_profiles.version + 1,
            updated_at = NOW()
        "#,
    )
    .bind(&label)
    .bind(sqlx::types::Json(&profile))
    .execute(&state.pool)
    .await?;

    state.rec.clear_cache();

    Ok(Json(json!({
        "label": label,
        "params": profile,
    })))
}

fn validate_scoring_patch(raw: &Value) -> Value {
    let preset = raw
        .get("preset")
        .and_then(Value::as_str)
        .unwrap_or("default");
    let (mut pref, mut ctx, mut novelty) = match preset {
        "conservative" => (0.7, 0.2, 0.1),
        "discovery" => (0.35, 0.25, 0.4),
        "mood" => (0.3, 0.55, 0.15),
        _ => (0.5, 0.3, 0.2),
    };
    if let Some(w) = raw.get("weights").and_then(Value::as_object) {
        if let Some(v) = w.get("pref").and_then(Value::as_f64) {
            pref = v.clamp(0.0, 1.0);
        }
        if let Some(v) = w.get("ctx").and_then(Value::as_f64) {
            ctx = v.clamp(0.0, 1.0);
        }
        if let Some(v) = w.get("novelty").and_then(Value::as_f64) {
            novelty = v.clamp(0.0, 1.0);
        }
    } else if let Some(v) = raw.get("novelty").and_then(Value::as_f64) {
        novelty = v.clamp(0.0, 1.0);
    }
    let total = pref + ctx + novelty;
    if total > 0.0 {
        pref /= total;
        ctx /= total;
        novelty /= total;
    }
    let exploration = raw
        .get("exploration")
        .and_then(Value::as_f64)
        .map(|v| v.clamp(0.0, 0.3))
        .unwrap_or(0.2);
    let size = raw
        .get("size")
        .and_then(Value::as_f64)
        .map(|v| v.clamp(10.0, 100.0) as i64)
        .unwrap_or(40);
    let mut filters = Map::new();
    if let Some(f) = raw.get("filters").and_then(Value::as_object) {
        for (k, v) in f {
            filters.insert(k.clone(), v.clone());
        }
    }
    json!({
        "preset": preset,
        "weights": { "pref": pref, "ctx": ctx, "novelty": novelty },
        "filters": filters,
        "exploration": exploration,
        "size": size,
    })
}
