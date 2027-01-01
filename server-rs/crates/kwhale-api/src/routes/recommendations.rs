//! Recommendation & mix routes (`/v1/recommendations/*`, `/v1/mixes*`, `/v1/tracks/{trackId}/similar`).

use std::collections::{HashMap, HashSet};

use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use kwhale_core::genres::genre_families;
use kwhale_rec::llm::LlmOverrides;
use kwhale_rec::mixes::reason_text;
use kwhale_rec::profile::load_genre_affinity;
use kwhale_rec::scoring::Scored;
use serde::Deserialize;
use sqlx::Row as _;

use crate::dto::{
    Artist, ArtistRef, ArtistsPage, Genre, GenresResponse, ImageRef, Mix, MixesPage, Onboarding,
    PromptMixRequest, ShuffleRequest, ShuffleResponse, TrackRecommendation,
    TrackRecommendationsPage,
};
use crate::error::{ApiError, AppJson, AppQuery};
use crate::extractors::{AuthUser, page_params, parse_id};
use crate::serializers::{build_artist_dto, build_track_dtos, genre_from_name};
use crate::state::AppState;

#[derive(Debug, Deserialize)]
pub struct LimitQuery {
    pub limit: Option<i64>,
}

#[derive(Debug, Deserialize)]
pub struct MixesQuery {
    #[serde(default = "default_mix_kind")]
    pub kind: String,
    pub cursor: Option<String>,
    pub limit: Option<i64>,
}

fn default_mix_kind() -> String {
    "personal".to_owned()
}

#[derive(Debug, Deserialize)]
pub struct MixTracksQuery {
    pub cursor: Option<String>,
    pub limit: Option<i64>,
}

async fn to_recommendation_items(
    state: &AppState,
    scored: Vec<Scored>,
    user_id: i32,
) -> Result<Vec<TrackRecommendation>, ApiError> {
    if scored.is_empty() {
        return Ok(Vec::new());
    }
    let ids: Vec<i64> = scored.iter().map(|s| s.candidate.track_id).collect();
    let tracks = build_track_dtos(state, &ids, Some(user_id)).await?;
    let by_id: HashMap<i64, _> = tracks
        .into_iter()
        .filter_map(|t| t.id.parse::<i64>().ok().map(|id| (id, t)))
        .collect();
    let mut items = Vec::with_capacity(scored.len());
    for item in scored {
        if let Some(track) = by_id.get(&item.candidate.track_id).cloned() {
            items.push(TrackRecommendation {
                track,
                reason: Some(reason_text(&item)),
                reason_code: Some(item.reason_code),
                score: Some(item.score),
            });
        }
    }
    Ok(items)
}

/// `GET /v1/recommendations/top-artists`
pub async fn top_artists(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppQuery(q): AppQuery<LimitQuery>,
) -> Result<Json<ArtistsPage>, ApiError> {
    let lim = q.limit.unwrap_or(20);
    if !(1..=100).contains(&lim) {
        return Err(ApiError::bad_request("limit must be 1..=100"));
    }
    let rows = sqlx::query(
        r#"
        SELECT a.id, a.name, a.cover_url, a.genre, COUNT(*)::bigint AS plays
        FROM favorites f
        JOIN track_artists ta ON ta.track_id = f.track_id
        JOIN artists a ON a.id = ta.artist_id
        WHERE f.user_id = $1
        GROUP BY a.id, a.name, a.cover_url, a.genre
        ORDER BY plays DESC, lower(a.name)
        LIMIT $2
        "#,
    )
    .bind(user.id)
    .bind(lim)
    .fetch_all(&state.pool)
    .await?;

    let mut items: Vec<Artist> = Vec::with_capacity(rows.len());
    for r in rows {
        let id: i64 = r.try_get("id")?;
        let name: String = r.try_get("name").unwrap_or_default();
        let cover_url: Option<String> = r.try_get("cover_url").ok().flatten();
        let genre: Option<String> = r.try_get("genre").ok().flatten();
        items.push(
            build_artist_dto(
                &state,
                id,
                name,
                cover_url,
                genre,
                false,
                Vec::new(),
                Vec::new(),
                None,
            )
            .await?,
        );
    }
    Ok(Json(ArtistsPage {
        items,
        next_cursor: None,
    }))
}

/// `GET /v1/recommendations/genres`
pub async fn genres(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
) -> Result<Json<GenresResponse>, ApiError> {
    let rows = sqlx::query(
        r#"
        SELECT genre, COUNT(*)::bigint AS n
        FROM tracks
        WHERE genre IS NOT NULL AND genre <> ''
          AND EXISTS (
              SELECT 1 FROM track_sources s
              WHERE s.track_id = tracks.id AND s.connector = 'local' AND s.available
          )
        GROUP BY genre
        ORDER BY n DESC, lower(genre)
        LIMIT 150
        "#,
    )
    .fetch_all(&state.pool)
    .await?;

    let affinity = load_genre_affinity(&state.pool, user.id)
        .await
        .unwrap_or_default();

    let mut ranked: Vec<(bool, i64, f64, Genre)> = Vec::new();
    let mut seen_ids = HashSet::new();
    for r in rows {
        let raw_g: String = r.try_get("genre").unwrap_or_default();
        let Some(g) = genre_from_name(Some(&raw_g)) else {
            continue;
        };
        if !seen_ids.insert(g.id.clone()) {
            continue;
        }
        let cnt: i64 = r.try_get("n").unwrap_or(0);
        let aff = genre_families(&raw_g)
            .into_iter()
            .filter_map(|f| affinity.get(f).copied())
            .reduce(f64::max)
            .unwrap_or(0.0);
        let aff_key = (aff * 10_000.0).round() as i64;
        ranked.push((aff > 0.0, aff_key, (cnt as f64).ln_1p(), g));
    }
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
    });
    Ok(Json(GenresResponse {
        items: ranked.into_iter().take(50).map(|x| x.3).collect(),
    }))
}

/// `POST /v1/recommendations/shuffle`
pub async fn smart_shuffle(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppJson(body): AppJson<ShuffleRequest>,
) -> Result<Json<ShuffleResponse>, ApiError> {
    if body.track_ids.is_empty() || body.track_ids.len() > 2000 {
        return Err(ApiError::bad_request(
            "trackIds must contain 1..=2000 entries",
        ));
    }
    let mut ids = Vec::with_capacity(body.track_ids.len());
    for raw in &body.track_ids {
        ids.push(parse_id(raw, "trackId")?);
    }
    let seed_tid = match body.seed_track_id.as_deref() {
        Some(raw) if !raw.is_empty() => Some(parse_id(raw, "seedTrackId")?),
        _ => None,
    };
    let smartness = match body.smartness {
        Some(v) if v > 10 => {
            return Err(ApiError::bad_request("smartness must be in 0..=10"));
        }
        Some(v) => v,
        None => 10,
    };
    let ordered = state
        .rec
        .smart_shuffle(&state.pool, user.id, &ids, seed_tid, body.seed, smartness)
        .await;
    Ok(Json(ShuffleResponse {
        track_ids: ordered.into_iter().map(|id| id.to_string()).collect(),
    }))
}

/// `GET /v1/recommendations/onboarding`
pub async fn get_onboarding(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
) -> Result<Json<Onboarding>, ApiError> {
    let row = sqlx::query("SELECT genres, artist_ids FROM user_onboarding WHERE user_id = $1")
        .bind(user.id)
        .fetch_optional(&state.pool)
        .await?;
    let Some(r) = row else {
        return Ok(Json(Onboarding {
            genres: Vec::new(),
            artists: Vec::new(),
        }));
    };
    let raw_genres: Vec<String> = r
        .try_get::<Option<Vec<String>>, _>("genres")
        .ok()
        .flatten()
        .unwrap_or_default();
    let genres: Vec<Genre> = raw_genres
        .iter()
        .filter_map(|g| genre_from_name(Some(g)))
        .collect();
    let raw_aids: Vec<String> = r
        .try_get::<Option<Vec<String>>, _>("artist_ids")
        .ok()
        .flatten()
        .unwrap_or_default();
    let int_ids: Vec<i64> = raw_aids
        .iter()
        .filter_map(|s| s.trim().parse::<i64>().ok())
        .collect();
    let mut names_by_id: HashMap<String, String> = HashMap::new();
    if !int_ids.is_empty() {
        let ar_rows = sqlx::query("SELECT id, name FROM artists WHERE id = ANY($1)")
            .bind(&int_ids)
            .fetch_all(&state.pool)
            .await?;
        for ar in ar_rows {
            if let (Ok(id), Ok(name)) =
                (ar.try_get::<i64, _>("id"), ar.try_get::<String, _>("name"))
            {
                names_by_id.insert(id.to_string(), name);
            }
        }
    }
    let artists = raw_aids
        .into_iter()
        .map(|aid| {
            let name = names_by_id
                .get(&aid)
                .cloned()
                .unwrap_or_else(|| aid.clone());
            ArtistRef { id: aid, name }
        })
        .collect();
    Ok(Json(Onboarding { genres, artists }))
}

/// `PUT /v1/recommendations/onboarding`
pub async fn update_onboarding(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppJson(body): AppJson<Onboarding>,
) -> Result<StatusCode, ApiError> {
    let genre_names: Vec<String> = body
        .genres
        .into_iter()
        .filter_map(|g| {
            if !g.name.is_empty() {
                Some(g.name)
            } else if !g.id.is_empty() {
                Some(g.id)
            } else {
                None
            }
        })
        .collect();
    let artist_ids: Vec<String> = body
        .artists
        .into_iter()
        .map(|a| a.id)
        .filter(|s| !s.is_empty())
        .collect();
    sqlx::query(
        r#"
        INSERT INTO user_onboarding (user_id, genres, artist_ids, updated_at)
        VALUES ($1, $2, $3, NOW())
        ON CONFLICT (user_id) DO UPDATE
        SET genres = EXCLUDED.genres,
            artist_ids = EXCLUDED.artist_ids,
            updated_at = NOW()
        "#,
    )
    .bind(user.id)
    .bind(&genre_names)
    .bind(&artist_ids)
    .execute(&state.pool)
    .await?;
    Ok(StatusCode::NO_CONTENT)
}

/// `GET /v1/mixes`
pub async fn mixes(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppQuery(q): AppQuery<MixesQuery>,
) -> Result<Json<MixesPage>, ApiError> {
    if q.kind != "personal" {
        return Err(ApiError::bad_request("only personal mixes are supported"));
    }
    let _ = (q.cursor, q.limit);
    let metas = state.rec.list_mixes(&state.pool, user.id).await;
    let items = metas
        .into_iter()
        .map(|m| Mix {
            id: m.id,
            title: m.title,
            subtitle: m.subtitle,
            cover: Some(ImageRef::placeholder()),
            kind: m.kind,
            seed: None,
            track_count: m.track_count,
            is_followed: false,
            created_at: None,
            updated_at: None,
        })
        .collect();
    Ok(Json(MixesPage {
        items,
        next_cursor: None,
    }))
}

/// `GET /v1/mixes/{mixId}/tracks`
pub async fn mix_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(mix_id): Path<String>,
    AppQuery(q): AppQuery<MixTracksQuery>,
) -> Result<Json<TrackRecommendationsPage>, ApiError> {
    let (lim, offset) = page_params(q.cursor.as_deref(), q.limit)?;
    let scored = state
        .rec
        .build(
            &state.pool,
            &state.settings,
            &state.http,
            user.id,
            &mix_id,
            lim as usize,
            offset as usize,
        )
        .await
        .map_err(|_| ApiError::not_found("Mix not found"))?;
    let items = to_recommendation_items(&state, scored, user.id).await?;
    Ok(Json(TrackRecommendationsPage {
        items,
        next_cursor: None,
    }))
}

/// `POST /v1/mixes/prompt`
pub async fn prompt_mix(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppJson(body): AppJson<PromptMixRequest>,
) -> Result<Json<TrackRecommendationsPage>, ApiError> {
    let overrides = LlmOverrides {
        api_key: body.llm_api_key,
        endpoint: body.llm_endpoint,
        model: body.llm_model,
    };
    let scored = state
        .rec
        .prompt_mix(
            &state.pool,
            &state.settings,
            &state.http,
            user.id,
            &body.prompt,
            body.size,
            &overrides,
        )
        .await;
    let items = to_recommendation_items(&state, scored, user.id).await?;
    Ok(Json(TrackRecommendationsPage {
        items,
        next_cursor: None,
    }))
}

/// `GET /v1/tracks/{trackId}/similar`
pub async fn similar_tracks(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(track_id): Path<String>,
    AppQuery(q): AppQuery<LimitQuery>,
) -> Result<Json<TrackRecommendationsPage>, ApiError> {
    let tid: i64 = track_id
        .parse()
        .map_err(|_| ApiError::not_found("Track not found"))?;
    let lim = q.limit.unwrap_or(40);
    if !(1..=100).contains(&lim) {
        return Err(ApiError::bad_request("limit must be 1..=100"));
    }
    let scored = state
        .rec
        .similar(&state.pool, user.id, tid, lim as usize)
        .await;
    let items = to_recommendation_items(&state, scored, user.id).await?;
    Ok(Json(TrackRecommendationsPage {
        items,
        next_cursor: None,
    }))
}
