//! Search, suggestions, and search history routes (`/v1/search*`).

use std::collections::{HashMap, HashSet};

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use kwhale_core::search_rank::{
    RankAlbum, RankArtist, RankPlaylist, RankTrack, TopResult, album_score, artist_score, pick_top,
    playlist_score, track_score,
};
use serde::Deserialize;
use sqlx::Row as _;

use crate::dto::{SearchHistory, SearchResponse, SearchTop, Suggestion, Suggestions};
use crate::error::{ApiError, AppQuery};
use crate::extractors::AuthUser;
use crate::serializers::{
    album_dto_by_ids, build_artist_dto, build_playlist_dto, build_track_dtos,
};
use crate::state::AppState;

#[derive(Debug, Deserialize)]
pub struct SearchQuery {
    pub q: String,
    #[serde(rename = "type", default = "default_type")]
    pub kind: String,
    pub limit: Option<i64>,
    #[serde(
        default,
        deserialize_with = "crate::extractors::deserialize_lenient_bool"
    )]
    pub wait: bool,
    #[serde(default = "default_mode")]
    pub mode: String,
}

fn default_type() -> String {
    "all".to_owned()
}

fn default_mode() -> String {
    "default".to_owned()
}

#[derive(Debug, Deserialize)]
pub struct SuggestQuery {
    pub q: String,
}

pub async fn search(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    AppQuery(q): AppQuery<SearchQuery>,
) -> Result<Json<SearchResponse>, ApiError> {
    let clean_q = q.q.trim();
    if clean_q.is_empty() || clean_q.chars().count() > 200 {
        return Err(ApiError::bad_request("q must be 1..200 characters"));
    }
    let section = q.kind.trim().to_ascii_lowercase();
    if !matches!(
        section.as_str(),
        "all" | "tracks" | "albums" | "artists" | "playlists" | "mixes"
    ) {
        return Err(ApiError::bad_request(format!(
            "unknown search type: {}",
            q.kind
        )));
    }
    let mode = q.mode.trim().to_ascii_lowercase();
    if !matches!(mode.as_str(), "default" | "fast" | "local") {
        return Err(ApiError::bad_request(format!(
            "unknown search mode: {}",
            q.mode
        )));
    }
    let lim = q.limit.unwrap_or(50);
    if !(1..=100).contains(&lim) {
        return Err(ApiError::bad_request("limit must be between 1 and 100"));
    }

    if !q.wait && mode != "local" {
        let _ = remember_history(&state.pool, user.id, clean_q).await;
    }

    let want_tracks = matches!(section.as_str(), "all" | "tracks");
    let want_albums = matches!(section.as_str(), "all" | "albums");
    let want_artists = matches!(section.as_str(), "all" | "artists");
    let want_playlists = matches!(section.as_str(), "all" | "playlists");

    let local_track_ids = if want_tracks {
        state
            .search
            .search_local_track_ids(&state.pool, clean_q, lim, mode == "local")
            .await?
    } else {
        Vec::new()
    };
    let local_album_ids = if want_albums {
        state
            .search
            .search_local_album_ids(&state.pool, clean_q, lim)
            .await?
    } else {
        Vec::new()
    };
    let local_artist_ids = if want_artists {
        state
            .search
            .search_local_artist_ids(&state.pool, clean_q, lim)
            .await?
    } else {
        Vec::new()
    };

    let remote = if mode == "local" || section == "playlists" || section == "mixes" {
        Default::default()
    } else {
        state
            .search
            .search_remote(
                &state.pool,
                &state.settings,
                &state.registry,
                clean_q,
                lim as usize,
                q.wait,
                &section,
            )
            .await
    };

    let track_ids = merge_limited(&local_track_ids, &remote.track_ids, lim as usize);
    let album_ids = merge_limited(&local_album_ids, &remote.album_ids, lim as usize);
    let artist_ids = merge_limited(&local_artist_ids, &remote.artist_ids, lim as usize);

    let mut tracks = if want_tracks && !track_ids.is_empty() {
        build_track_dtos(&state, &track_ids, Some(user.id)).await?
    } else {
        Vec::new()
    };
    tracks.sort_by(|a, b| {
        let sa = track_score(
            clean_q,
            &RankTrack {
                id: a.id.clone(),
                title: a.title.clone(),
                artists: a.artists.iter().map(|x| x.name.clone()).collect(),
                duration_sec: (a.duration_ms / 1000) as i32,
                year: a.year.unwrap_or(0),
                is_favorite: a.is_liked,
                is_downloaded: a.is_downloaded,
                ..Default::default()
            },
        );
        let sb = track_score(
            clean_q,
            &RankTrack {
                id: b.id.clone(),
                title: b.title.clone(),
                artists: b.artists.iter().map(|x| x.name.clone()).collect(),
                duration_sec: (b.duration_ms / 1000) as i32,
                year: b.year.unwrap_or(0),
                is_favorite: b.is_liked,
                is_downloaded: b.is_downloaded,
                ..Default::default()
            },
        );
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut albums = if want_albums && !album_ids.is_empty() {
        album_dto_by_ids(&state, &album_ids, Some(user.id)).await?
    } else {
        Vec::new()
    };
    albums.sort_by(|a, b| {
        let sa = album_score(
            clean_q,
            &RankAlbum {
                id: a.id.clone(),
                title: a.title.clone(),
                artists: a.artists.iter().map(|x| x.name.clone()).collect(),
                year: a.year.unwrap_or(0),
                track_count: a.track_count,
                is_favorite: a.is_favorite,
                ..Default::default()
            },
        );
        let sb = album_score(
            clean_q,
            &RankAlbum {
                id: b.id.clone(),
                title: b.title.clone(),
                artists: b.artists.iter().map(|x| x.name.clone()).collect(),
                year: b.year.unwrap_or(0),
                track_count: b.track_count,
                is_favorite: b.is_favorite,
                ..Default::default()
            },
        );
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut artists = Vec::new();
    if want_artists && !artist_ids.is_empty() {
        let rows = sqlx::query(
            "SELECT id, name, cover_url, genre FROM artists WHERE id = ANY($1::bigint[])",
        )
        .bind(&artist_ids)
        .fetch_all(&state.pool)
        .await?;
        for r in rows {
            let id: i64 = r.try_get("id")?;
            let name: String = r.try_get("name").unwrap_or_default();
            let cov: Option<String> = r.try_get("cover_url").ok().flatten();
            let genre: Option<String> = r.try_get("genre").ok().flatten();
            artists.push(
                build_artist_dto(
                    &state,
                    id,
                    name,
                    cov,
                    genre,
                    false,
                    Vec::new(),
                    Vec::new(),
                    None,
                )
                .await?,
            );
        }
        artists.sort_by(|a, b| {
            let sa = artist_score(
                clean_q,
                &RankArtist {
                    id: a.id.clone(),
                    name: a.name.clone(),
                    ..Default::default()
                },
            );
            let sb = artist_score(
                clean_q,
                &RankArtist {
                    id: b.id.clone(),
                    name: b.name.clone(),
                    ..Default::default()
                },
            );
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let mut playlists = Vec::new();
    if want_playlists {
        let pattern = format!("%{clean_q}%");
        let rows = sqlx::query(
            r#"
            SELECT p.*,
                   (SELECT COUNT(*) FROM playlist_tracks pt WHERE pt.playlist_id = p.id) AS track_count,
                   EXISTS (SELECT 1 FROM playlist_follows pf2 WHERE pf2.playlist_id = p.id AND pf2.user_id = $1) AS is_following
            FROM playlists p
            WHERE (p.user_id = $1 OR p.visibility = 'public') AND p.name ILIKE $2
            ORDER BY p.updated_at DESC
            LIMIT $3
            "#,
        )
        .bind(user.id)
        .bind(&pattern)
        .bind(lim)
        .fetch_all(&state.pool)
        .await?;
        for r in &rows {
            playlists.push(build_playlist_dto(&state, r, user.id, Vec::new()).await?);
        }
        playlists.sort_by(|a, b| {
            let sa = playlist_score(
                clean_q,
                &RankPlaylist {
                    id: a.id.clone(),
                    title: a.title.clone(),
                    track_count: a.track_count as i32,
                },
            );
            let sb = playlist_score(
                clean_q,
                &RankPlaylist {
                    id: b.id.clone(),
                    title: b.title.clone(),
                    track_count: b.track_count as i32,
                },
            );
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    let top = if mode == "local" || (mode == "fast" && section == "tracks") {
        None
    } else {
        let rt: Vec<RankTrack> = tracks
            .iter()
            .take(8)
            .map(|t| RankTrack {
                id: t.id.clone(),
                title: t.title.clone(),
                artists: t.artists.iter().map(|x| x.name.clone()).collect(),
                duration_sec: (t.duration_ms / 1000) as i32,
                year: t.year.unwrap_or(0),
                is_favorite: t.is_liked,
                is_downloaded: t.is_downloaded,
                ..Default::default()
            })
            .collect();
        let ral: Vec<RankAlbum> = albums
            .iter()
            .take(5)
            .map(|a| RankAlbum {
                id: a.id.clone(),
                title: a.title.clone(),
                artists: a.artists.iter().map(|x| x.name.clone()).collect(),
                year: a.year.unwrap_or(0),
                track_count: a.track_count,
                is_favorite: a.is_favorite,
                ..Default::default()
            })
            .collect();
        let rar: Vec<RankArtist> = artists
            .iter()
            .take(5)
            .map(|a| RankArtist {
                id: a.id.clone(),
                name: a.name.clone(),
                ..Default::default()
            })
            .collect();
        let rpl: Vec<RankPlaylist> = playlists
            .iter()
            .take(5)
            .map(|p| RankPlaylist {
                id: p.id.clone(),
                title: p.title.clone(),
                track_count: p.track_count as i32,
            })
            .collect();
        pick_top(clean_q, &rt, &ral, &rar, &rpl, &HashMap::new()).and_then(|res| match res {
            TopResult::Track(id) => {
                tracks
                    .iter()
                    .find(|t| t.id == id)
                    .cloned()
                    .map(|t| SearchTop {
                        item_type: "track".to_owned(),
                        track: Some(t),
                        album: None,
                        artist: None,
                        playlist: None,
                    })
            }
            TopResult::Album(id) => {
                albums
                    .iter()
                    .find(|a| a.id == id)
                    .cloned()
                    .map(|a| SearchTop {
                        item_type: "album".to_owned(),
                        track: None,
                        album: Some(a),
                        artist: None,
                        playlist: None,
                    })
            }
            TopResult::Artist(id) => {
                artists
                    .iter()
                    .find(|a| a.id == id)
                    .cloned()
                    .map(|a| SearchTop {
                        item_type: "artist".to_owned(),
                        track: None,
                        album: None,
                        artist: Some(a),
                        playlist: None,
                    })
            }
            TopResult::Playlist(id) => {
                playlists
                    .iter()
                    .find(|p| p.id == id)
                    .cloned()
                    .map(|p| SearchTop {
                        item_type: "playlist".to_owned(),
                        track: None,
                        album: None,
                        artist: None,
                        playlist: Some(p),
                    })
            }
        })
    };

    let total = (tracks.len() + albums.len() + artists.len() + playlists.len()) as i64;
    Ok(Json(SearchResponse {
        query: clean_q.to_owned(),
        tracks,
        albums,
        artists,
        playlists,
        mixes: Vec::new(),
        top,
        total,
        partial: remote.partial,
    }))
}

pub async fn suggestions(
    State(state): State<AppState>,
    AuthUser(_user): AuthUser,
    AppQuery(q): AppQuery<SuggestQuery>,
) -> Result<Json<Suggestions>, ApiError> {
    let clean = q.q.trim();
    if clean.is_empty() || clean.chars().count() > 100 {
        return Err(ApiError::bad_request("q must be 1..100 characters"));
    }
    let pattern = format!("%{clean}%");
    let rows = sqlx::query(
        r#"
        SELECT name AS text, 'artist' AS kind FROM artists WHERE name ILIKE $1
        UNION ALL
        SELECT title AS text, 'track' AS kind FROM tracks WHERE title ILIKE $1
        UNION ALL
        SELECT title AS text, 'album' AS kind FROM albums WHERE title ILIKE $1
        LIMIT 20
        "#,
    )
    .bind(&pattern)
    .fetch_all(&state.pool)
    .await?;

    let mut seen = HashSet::new();
    let mut items = Vec::new();
    for r in rows {
        let text: String = r.try_get("text").unwrap_or_default();
        let kind: String = r.try_get("kind").unwrap_or_else(|_| "query".to_owned());
        if seen.insert((text.to_lowercase(), kind.clone())) {
            items.push(Suggestion {
                text,
                item_type: kind,
            });
            if items.len() >= 10 {
                break;
            }
        }
    }
    if items.is_empty() {
        items.push(Suggestion {
            text: clean.to_owned(),
            item_type: "query".to_owned(),
        });
    }
    Ok(Json(Suggestions { items }))
}

pub async fn get_history(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
) -> Result<Json<SearchHistory>, ApiError> {
    let rows = sqlx::query(
        "SELECT query FROM search_history WHERE user_id = $1 ORDER BY id DESC LIMIT 50",
    )
    .bind(user.id)
    .fetch_all(&state.pool)
    .await?;
    let items = rows
        .into_iter()
        .filter_map(|r| r.try_get("query").ok())
        .collect();
    Ok(Json(SearchHistory { items }))
}

pub async fn clear_history(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
) -> Result<StatusCode, ApiError> {
    sqlx::query("DELETE FROM search_history WHERE user_id = $1")
        .bind(user.id)
        .execute(&state.pool)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn remember_history(
    pool: &sqlx::PgPool,
    user_id: i32,
    query: &str,
) -> Result<(), sqlx::Error> {
    sqlx::query("INSERT INTO search_history (user_id, query) VALUES ($1, $2)")
        .bind(user_id)
        .bind(query)
        .execute(pool)
        .await?;
    sqlx::query(
        r#"
        DELETE FROM search_history
        WHERE user_id = $1 AND id NOT IN (
            SELECT id FROM search_history WHERE user_id = $1 ORDER BY id DESC LIMIT 50
        )
        "#,
    )
    .bind(user_id)
    .execute(pool)
    .await?;
    Ok(())
}

fn merge_limited(a: &[i64], b: &[i64], lim: usize) -> Vec<i64> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &id in a.iter().chain(b.iter()) {
        if seen.insert(id) {
            out.push(id);
            if out.len() >= lim {
                break;
            }
        }
    }
    out
}
