//! DB row -> canonical KWhale Core v1 DTO builders (batched, zero N+1).

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use chrono::{DateTime, NaiveDate, Utc};
use kwhale_core::identity::{DURATION_TOLERANCE_SEC, duration_close};
use kwhale_core::normalize::{split_artists_strict, strict_artist_keys};
use regex::Regex;
use sqlx::{PgPool, Row as _};

use crate::dto::{
    Album, AlbumRef, Artist, ArtistRef, Genre, ImageRef, LikeAllResult, Lyrics, LyricsLine,
    Playlist, PlaylistPermissions, Track, User, UserRef,
};
use crate::error::ApiError;
use crate::state::{AppState, UserRow};

static SLUG_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^a-z0-9]+").unwrap());
static LRC_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)").unwrap());

pub fn slug(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let replaced = SLUG_RE.replace_all(&lower, "-");
    let trimmed = replaced.trim_matches('-');
    if trimmed.is_empty() {
        "unknown".to_owned()
    } else {
        trimmed.to_owned()
    }
}

pub fn genre_from_name(name: Option<&str>) -> Option<Genre> {
    let clean = name?.trim();
    if clean.is_empty() {
        return None;
    }
    Some(Genre {
        id: slug(clean),
        name: clean.to_owned(),
        image: None,
    })
}

pub fn public_user(row: &UserRow) -> User {
    let display = row
        .display_name
        .clone()
        .filter(|s| !s.is_empty())
        .or_else(|| row.email.clone().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| row.username.clone());
    User {
        id: row.id.to_string(),
        display_name: display,
        email: row.email.clone(),
        avatar: ImageRef::placeholder(),
        created_at: row.created_at.map(|d| d.to_rfc3339()),
    }
}

pub fn user_ref(id: i32, display_name: Option<&str>, username: Option<&str>) -> UserRef {
    let display = display_name
        .filter(|s| !s.is_empty())
        .or_else(|| username.filter(|s| !s.is_empty()))
        .unwrap_or("Unknown")
        .to_owned();
    UserRef {
        id: id.to_string(),
        display_name: display,
        avatar: ImageRef::placeholder(),
    }
}

/// Return all track IDs belonging to the same recording cluster (`identity_hash` ±15s).
pub async fn cluster_ids_for_track(pool: &PgPool, track_id: i64) -> Result<Vec<i64>, sqlx::Error> {
    let Some(row) = sqlx::query("SELECT id, identity_hash, duration_sec FROM tracks WHERE id = $1")
        .bind(track_id)
        .fetch_optional(pool)
        .await?
    else {
        return Ok(vec![track_id]);
    };
    let ih: Option<String> = row.try_get("identity_hash").ok().flatten();
    let Some(ih) = ih.filter(|s| !s.is_empty()) else {
        return Ok(vec![track_id]);
    };
    let dur: Option<i32> = row.try_get("duration_sec").ok().flatten();
    let siblings = sqlx::query(
        "SELECT id, duration_sec FROM tracks WHERE identity_hash = $1 AND identity_hash IS NOT NULL",
    )
    .bind(&ih)
    .fetch_all(pool)
    .await?;
    let mut out: Vec<i64> = siblings
        .into_iter()
        .filter_map(|r| {
            let sid: i64 = r.try_get("id").ok()?;
            let sdur: Option<i32> = r.try_get("duration_sec").ok().flatten();
            duration_close(dur, sdur, DURATION_TOLERANCE_SEC).then_some(sid)
        })
        .collect();
    if out.is_empty() {
        out.push(track_id);
    }
    Ok(out)
}

/// Ensure artist/album/track_artists rows exist for a track (best-effort navigation cards).
pub async fn ensure_entities_for_track(pool: &PgPool, track_id: i64) -> Result<(), sqlx::Error> {
    let Some(row) =
        sqlx::query("SELECT artists, album, year, cover_url, genre FROM tracks WHERE id = $1")
            .bind(track_id)
            .fetch_optional(pool)
            .await?
    else {
        return Ok(());
    };
    let artists: Vec<String> = row.try_get("artists").unwrap_or_default();
    let album: Option<String> = row.try_get("album").ok().flatten();
    let year: Option<i32> = row.try_get("year").ok().flatten();
    let cover_url: Option<String> = row.try_get("cover_url").ok().flatten();
    let genre: Option<String> = row.try_get("genre").ok().flatten();

    let mut primary_artist_id: Option<i64> = None;
    for raw in &artists {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        let existing = sqlx::query(
            "SELECT id FROM artists WHERE public.artist_norm_imm(name) = public.artist_norm_imm($1) ORDER BY id LIMIT 1",
        )
        .bind(name)
        .fetch_optional(pool)
        .await?;
        let aid: i64 = if let Some(r) = existing {
            r.try_get("id")?
        } else {
            sqlx::query(
                "INSERT INTO artists (name, cover_url, genre, last_seen_at) VALUES ($1, $2, $3, NOW()) RETURNING id",
            )
            .bind(name)
            .bind(&cover_url)
            .bind(&genre)
            .fetch_one(pool)
            .await?
            .try_get("id")?
        };
        if primary_artist_id.is_none() {
            primary_artist_id = Some(aid);
        }
        let _ = sqlx::query(
            "INSERT INTO track_artists (track_id, artist_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
        )
        .bind(track_id)
        .bind(aid)
        .execute(pool)
        .await;
    }

    if let (Some(alb_title), Some(aid)) = (
        album.as_deref().map(str::trim).filter(|s| !s.is_empty()),
        primary_artist_id,
    ) {
        let existing_alb = sqlx::query(
            r#"
            SELECT id FROM albums
            WHERE artist_id = $1
              AND lower(regexp_replace(title, '\s+', '', 'g')) = lower(regexp_replace($2, '\s+', '', 'g'))
            LIMIT 1
            "#,
        )
        .bind(aid)
        .bind(alb_title)
        .fetch_optional(pool)
        .await?;
        if existing_alb.is_none() {
            let _ = sqlx::query(
                "INSERT INTO albums (title, artist_id, year, cover_url, last_seen_at) VALUES ($1, $2, $3, $4, NOW())",
            )
            .bind(alb_title)
            .bind(aid)
            .bind(year)
            .bind(&cover_url)
            .execute(pool)
            .await;
        }
    }

    Ok(())
}

/// Build canonical v1 `Track` DTOs preserving input order.
pub async fn build_track_dtos(
    state: &AppState,
    track_ids: &[i64],
    user_id: Option<i32>,
) -> Result<Vec<Track>, ApiError> {
    if track_ids.is_empty() {
        return Ok(Vec::new());
    }

    let rows = if track_ids.len() > 32 {
        let futs = track_ids.chunks(32).map(|chunk| {
            let chunk_vec = chunk.to_vec();
            let pool = state.pool.clone();
            async move {
                sqlx::query(
                    r#"
                    SELECT id, title, artists, album, duration_sec, explicit, cover_url,
                           genre, year, track_number, disc_number, identity_hash, has_lyrics
                    FROM tracks WHERE id = ANY($1::bigint[])
                    "#,
                )
                .bind(&chunk_vec)
                .fetch_all(&pool)
                .await
            }
        });
        futures_util::future::try_join_all(futs)
            .await?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
    } else {
        sqlx::query(
            r#"
            SELECT id, title, artists, album, duration_sec, explicit, cover_url,
                   genre, year, track_number, disc_number, identity_hash, has_lyrics
            FROM tracks WHERE id = ANY($1::bigint[])
            "#,
        )
        .bind(track_ids)
        .fetch_all(&state.pool)
        .await?
    };

    struct TrackRowData {
        title: String,
        artists: Vec<String>,
        album: Option<String>,
        duration_sec: Option<i32>,
        explicit: bool,
        cover_url: Option<String>,
        genre: Option<String>,
        year: Option<i32>,
        track_number: Option<i32>,
        disc_number: Option<i32>,
        has_lyrics: bool,
    }

    let mut by_id: HashMap<i64, TrackRowData> = HashMap::with_capacity(rows.len());
    let mut ih_list: Vec<String> = Vec::new();
    let mut artist_names_set: HashSet<String> = HashSet::new();
    let mut album_titles_set: HashSet<String> = HashSet::new();

    for r in rows {
        let id: i64 = r.try_get("id")?;
        let artists: Vec<String> = r.try_get("artists").unwrap_or_default();
        let album: Option<String> = r.try_get("album").ok().flatten();
        let ih: Option<String> = r.try_get("identity_hash").ok().flatten();
        if let Some(ref h) = ih
            && !h.is_empty()
        {
            ih_list.push(h.clone());
        }
        for a in &artists {
            let trimmed = a.trim();
            if !trimmed.is_empty() {
                artist_names_set.insert(trimmed.to_owned());
            }
            for part in split_artists_strict(a) {
                if !part.is_empty() {
                    artist_names_set.insert(part);
                }
            }
        }
        if let Some(ref al) = album {
            let key = compact_title_key(al);
            if !key.is_empty() {
                album_titles_set.insert(key);
            }
        }
        by_id.insert(
            id,
            TrackRowData {
                title: r.try_get("title").unwrap_or_default(),
                artists,
                album,
                duration_sec: r.try_get("duration_sec").ok().flatten(),
                explicit: r.try_get("explicit").unwrap_or(false),
                cover_url: r.try_get("cover_url").ok().flatten(),
                genre: r.try_get("genre").ok().flatten(),
                year: r.try_get("year").ok().flatten(),
                track_number: r.try_get("track_number").ok().flatten(),
                disc_number: r.try_get("disc_number").ok().flatten(),
                has_lyrics: r.try_get("has_lyrics").unwrap_or(false),
            },
        );
    }

    if by_id.is_empty() {
        return Ok(Vec::new());
    }

    // Fetch independent enrichment tables concurrently.
    let src_fut = async {
        sqlx::query(
            "SELECT track_id, connector FROM track_sources WHERE track_id = ANY($1::bigint[])",
        )
        .bind(track_ids)
        .fetch_all(&state.pool)
        .await
    };
    let dl_fut = async {
        sqlx::query("SELECT track_id, status FROM download_jobs WHERE track_id = ANY($1::bigint[])")
            .bind(track_ids)
            .fetch_all(&state.pool)
            .await
    };
    let ta_fut = async {
        sqlx::query(
            r#"
            SELECT DISTINCT ar.id, ar.name
            FROM track_artists ta
            JOIN artists ar ON ar.id = ta.artist_id
            WHERE ta.track_id = ANY($1::bigint[])
            "#,
        )
        .bind(track_ids)
        .fetch_all(&state.pool)
        .await
    };
    let user_fut = async {
        if let Some(uid) = user_id {
            let cen_fut = async {
                sqlx::query(
                    "SELECT track_id FROM censorship_reports WHERE user_id = $1 AND status = 'pending' AND track_id = ANY($2::bigint[])",
                )
                .bind(uid)
                .bind(track_ids)
                .fetch_all(&state.pool)
                .await
            };
            let fav_fut = cluster_flags(&state.pool, track_ids, &ih_list, &by_id, uid, "favorites");
            let dis_fut = cluster_flags(&state.pool, track_ids, &ih_list, &by_id, uid, "dislikes");
            let (cen_rows, liked, disliked) = tokio::try_join!(cen_fut, fav_fut, dis_fut)?;
            let mut censored = HashSet::new();
            for r in cen_rows {
                censored.insert(r.try_get::<i64, _>("track_id")?);
            }
            Ok::<_, sqlx::Error>((censored, liked, disliked))
        } else {
            Ok((HashSet::new(), HashSet::new(), HashSet::new()))
        }
    };
    let names_vec: Vec<String> = artist_names_set.into_iter().collect();
    let titles_vec: Vec<String> = album_titles_set.into_iter().collect();
    let ar_norm_fut = async {
        if names_vec.is_empty() {
            Ok(Vec::new())
        } else {
            sqlx::query(
                r#"
                SELECT id, name FROM artists
                WHERE public.artist_norm_imm(name) = ANY(
                    SELECT public.artist_norm_imm(x) FROM unnest($1::text[]) AS x
                )
                "#,
            )
            .bind(&names_vec)
            .fetch_all(&state.pool)
            .await
        }
    };
    let alb_fut = async {
        if titles_vec.is_empty() {
            Ok(Vec::new())
        } else {
            sqlx::query(
                r#"
                SELECT id, title, artist_id, cover_url FROM albums
                WHERE lower(regexp_replace(title, '\s+', '', 'g')) = ANY($1::text[])
                ORDER BY id DESC
                "#,
            )
            .bind(&titles_vec)
            .fetch_all(&state.pool)
            .await
        }
    };

    let (src_rows, dl_rows, ta_rows, (censored_ids, liked_ids, disliked_ids), ar_rows, alb_rows) =
        tokio::try_join!(src_fut, dl_fut, ta_fut, user_fut, ar_norm_fut, alb_fut)?;

    let mut local_ids: HashSet<i64> = HashSet::new();
    for s in src_rows {
        let tid: i64 = s.try_get("track_id")?;
        let conn: String = s.try_get("connector").unwrap_or_default();
        if conn == "local" {
            local_ids.insert(tid);
        }
    }

    let mut dl_status: HashMap<i64, String> = HashMap::new();
    for r in dl_rows {
        let tid: i64 = r.try_get("track_id")?;
        let st: String = r.try_get("status").unwrap_or_default();
        dl_status.insert(tid, st);
    }

    let mut artist_id_map: HashMap<String, i64> = HashMap::new();
    for r in ta_rows {
        let aid: i64 = r.try_get("id")?;
        let name: String = r.try_get("name").unwrap_or_default();
        for k in strict_artist_keys(Some(&name)) {
            artist_id_map.entry(k).or_insert(aid);
        }
    }
    for r in ar_rows {
        let aid: i64 = r.try_get("id")?;
        let name: String = r.try_get("name").unwrap_or_default();
        for k in strict_artist_keys(Some(&name)) {
            artist_id_map.entry(k).or_insert(aid);
        }
    }

    let mut album_map: HashMap<(String, i64), (i64, Option<String>)> = HashMap::new();
    let mut album_by_title: HashMap<String, (i64, Option<String>)> = HashMap::new();
    for r in alb_rows {
        let aid: i64 = r.try_get("id")?;
        let title: String = r.try_get("title").unwrap_or_default();
        let artist_id: i64 = r.try_get("artist_id")?;
        let cover: Option<String> = r.try_get("cover_url").ok().flatten();
        let tk = compact_title_key(&title);
        album_map
            .entry((tk.clone(), artist_id))
            .or_insert_with(|| (aid, cover.clone()));
        album_by_title.entry(tk).or_insert((aid, cover));
    }

    // Resolve album matches & batch-register cover image refs
    let mut all_urls: Vec<Option<String>> = Vec::with_capacity(track_ids.len() * 2);
    let mut resolved_albums: HashMap<i64, Option<(i64, String, Option<String>)>> = HashMap::new();
    for &tid in track_ids {
        let Some(row) = by_id.get(&tid) else {
            continue;
        };
        all_urls.push(row.cover_url.clone());
        let alb_match = row.album.as_deref().and_then(|title| {
            let tk = compact_title_key(title);
            if tk.is_empty() {
                return None;
            }
            let primary_aid = row
                .artists
                .first()
                .and_then(|a| lookup_artist_id(a, &artist_id_map));
            let hit = primary_aid
                .and_then(|aid| album_map.get(&(tk.clone(), aid)))
                .or_else(|| album_by_title.get(&tk));
            hit.map(|(id, cov)| (*id, title.to_owned(), cov.clone()))
        });
        if let Some((_, _, ref acov)) = alb_match {
            all_urls.push(acov.clone().or_else(|| row.cover_url.clone()));
        }
        resolved_albums.insert(tid, alb_match);
    }

    let url_refs: Vec<Option<&str>> = all_urls.iter().map(|o| o.as_deref()).collect();
    let image_map = state.images.image_refs_batch(&url_refs).await?;

    let mut out = Vec::with_capacity(track_ids.len());
    for &tid in track_ids {
        let Some(r) = by_id.get(&tid) else {
            continue;
        };
        let mut track_cover = r
            .cover_url
            .as_deref()
            .and_then(|u| image_map.get(u.trim()))
            .map(ImageRef::from_id)
            .unwrap_or_else(ImageRef::placeholder);

        let album = resolved_albums.get(&tid).and_then(|opt| {
            let (alb_id, alb_title, alb_cov_url) = opt.as_ref()?;
            let eff_url = alb_cov_url
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .or(r.cover_url.as_deref());
            let alb_cover = eff_url
                .and_then(|u| image_map.get(u.trim()))
                .map(ImageRef::from_id)
                .unwrap_or_else(ImageRef::placeholder);
            if track_cover.id == kwhale_media::images::PLACEHOLDER_ID
                && alb_cover.id != kwhale_media::images::PLACEHOLDER_ID
            {
                track_cover = alb_cover.clone();
            }
            Some(AlbumRef {
                id: alb_id.to_string(),
                title: alb_title.clone(),
                cover: alb_cover,
            })
        });

        let artists: Vec<ArtistRef> = r
            .artists
            .iter()
            .map(|name| {
                let id = lookup_artist_id(name, &artist_id_map)
                    .map(|aid| aid.to_string())
                    .unwrap_or_else(|| format!("unknown-{}", slug(name)));
                ArtistRef {
                    id,
                    name: name.clone(),
                }
            })
            .collect();

        let is_local = local_ids.contains(&tid);
        let download_status = if is_local {
            "ready"
        } else {
            match dl_status.get(&tid).map(String::as_str) {
                Some("running") => "downloading",
                Some("failed") => "failed",
                _ => "pending",
            }
        }
        .to_owned();

        out.push(Track {
            id: tid.to_string(),
            title: r.title.clone(),
            artists,
            album,
            duration_ms: i64::from(r.duration_sec.unwrap_or(0)) * 1000,
            explicit: r.explicit,
            cover: track_cover,
            genre: genre_from_name(r.genre.as_deref()),
            year: r.year,
            track_number: r.track_number,
            disc_number: r.disc_number,
            is_liked: liked_ids.contains(&tid),
            is_disliked: disliked_ids.contains(&tid),
            has_lyrics: r.has_lyrics,
            is_downloaded: is_local,
            download_status,
            is_censorship_reported: censored_ids.contains(&tid),
            preview_available: false,
            play_count: None,
            created_at: None,
        });
    }

    Ok(out)
}

pub async fn track_dto(
    state: &AppState,
    track_id: i64,
    user_id: Option<i32>,
) -> Result<Option<Track>, ApiError> {
    Ok(build_track_dtos(state, &[track_id], user_id)
        .await?
        .into_iter()
        .next())
}

fn lookup_artist_id(name: &str, map: &HashMap<String, i64>) -> Option<i64> {
    for k in strict_artist_keys(Some(name)) {
        if let Some(&id) = map.get(&k) {
            return Some(id);
        }
    }
    for part in split_artists_strict(name) {
        for k in strict_artist_keys(Some(&part)) {
            if let Some(&id) = map.get(&k) {
                return Some(id);
            }
        }
    }
    None
}

async fn cluster_flags<T>(
    pool: &PgPool,
    track_ids: &[i64],
    ih_list: &[String],
    rows_by_id: &HashMap<i64, T>,
    user_id: i32,
    table: &str,
) -> Result<HashSet<i64>, sqlx::Error> {
    let direct_sql = match table {
        "favorites" => {
            "SELECT track_id FROM favorites WHERE user_id = $1 AND track_id = ANY($2::bigint[])"
        }
        _ => "SELECT track_id FROM dislikes WHERE user_id = $1 AND track_id = ANY($2::bigint[])",
    };
    let mut flagged: HashSet<i64> = sqlx::query(direct_sql)
        .bind(user_id)
        .bind(track_ids)
        .fetch_all(pool)
        .await?
        .into_iter()
        .filter_map(|r| r.try_get("track_id").ok())
        .collect();

    let _ = rows_by_id;
    if !ih_list.is_empty() {
        let cluster_sql = match table {
            "favorites" => {
                r#"
                SELECT t.id FROM tracks t
                WHERE t.id = ANY($2::bigint[])
                  AND t.identity_hash = ANY($3::text[])
                  AND EXISTS (
                      SELECT 1 FROM favorites f
                      JOIN tracks ft ON ft.id = f.track_id
                      WHERE f.user_id = $1
                        AND ft.identity_hash = t.identity_hash
                        AND abs(COALESCE(ft.duration_sec, 0) - COALESCE(t.duration_sec, 0)) <= 15
                  )
                "#
            }
            _ => {
                r#"
                SELECT t.id FROM tracks t
                WHERE t.id = ANY($2::bigint[])
                  AND t.identity_hash = ANY($3::text[])
                  AND EXISTS (
                      SELECT 1 FROM dislikes f
                      JOIN tracks ft ON ft.id = f.track_id
                      WHERE f.user_id = $1
                        AND ft.identity_hash = t.identity_hash
                        AND abs(COALESCE(ft.duration_sec, 0) - COALESCE(t.duration_sec, 0)) <= 15
                  )
                "#
            }
        };
        let extra = sqlx::query(cluster_sql)
            .bind(user_id)
            .bind(track_ids)
            .bind(ih_list)
            .fetch_all(pool)
            .await?;
        for r in extra {
            if let Ok(id) = r.try_get::<i64, _>("id") {
                flagged.insert(id);
            }
        }
    }
    Ok(flagged)
}

pub fn compact_title_key(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_lowercase()
}

pub async fn album_dto_by_ids(
    state: &AppState,
    album_ids: &[i64],
    user_id: Option<i32>,
) -> Result<Vec<Album>, ApiError> {
    if album_ids.is_empty() {
        return Ok(Vec::new());
    }
    let rows = sqlx::query(
        r#"
        SELECT a.id, a.title, a.artist_id, a.year, a.release_date, a.track_count,
               a.cover_url, a.explicit, a.album_type, ar.name AS artist_name
        FROM albums a JOIN artists ar ON ar.id = a.artist_id
        WHERE a.id = ANY($1::bigint[])
        "#,
    )
    .bind(album_ids)
    .fetch_all(&state.pool)
    .await?;

    let mut fav_dates: HashMap<i64, Option<String>> = HashMap::new();
    if let Some(uid) = user_id {
        let frows = sqlx::query(
            "SELECT album_id, created_at FROM favorite_albums WHERE user_id = $1 AND album_id = ANY($2::bigint[])",
        )
        .bind(uid)
        .bind(album_ids)
        .fetch_all(&state.pool)
        .await?;
        for r in frows {
            let aid: i64 = r.try_get("album_id")?;
            let ca: Option<DateTime<Utc>> = r.try_get("created_at").ok().flatten();
            fav_dates.insert(aid, ca.map(|d| d.to_rfc3339()));
        }
    }

    let urls: Vec<Option<String>> = rows
        .iter()
        .map(|r| r.try_get::<Option<String>, _>("cover_url").ok().flatten())
        .collect();
    let url_refs: Vec<Option<&str>> = urls.iter().map(|o| o.as_deref()).collect();
    let image_map = state.images.image_refs_batch(&url_refs).await?;

    let mut by_id: HashMap<i64, Album> = HashMap::with_capacity(rows.len());
    for r in rows {
        let id: i64 = r.try_get("id")?;
        let title: String = r.try_get("title").unwrap_or_default();
        let artist_id: i64 = r.try_get("artist_id")?;
        let artist_name: String = r
            .try_get("artist_name")
            .unwrap_or_else(|_| "Unknown".to_owned());
        let cover_url: Option<String> = r.try_get("cover_url").ok().flatten();
        let cover = cover_url
            .as_deref()
            .and_then(|u| image_map.get(u.trim()))
            .map(ImageRef::from_id)
            .unwrap_or_else(ImageRef::placeholder);
        let release_date: Option<NaiveDate> = r.try_get("release_date").ok().flatten();
        let is_fav = fav_dates.contains_key(&id);
        let added_at = fav_dates.get(&id).cloned().flatten();

        by_id.insert(
            id,
            Album {
                id: id.to_string(),
                title,
                artists: vec![ArtistRef {
                    id: artist_id.to_string(),
                    name: artist_name,
                }],
                cover,
                year: r.try_get("year").ok().flatten(),
                release_date: release_date.map(|d| d.to_string()),
                track_count: r.try_get("track_count").unwrap_or(0),
                album_type: r.try_get("album_type").ok().flatten(),
                explicit: r.try_get("explicit").unwrap_or(false),
                is_favorite: is_fav,
                tracks: Vec::new(),
                created_at: None,
                added_at,
            },
        );
    }

    Ok(album_ids.iter().filter_map(|id| by_id.remove(id)).collect())
}

pub async fn build_playlist_dto(
    state: &AppState,
    row: &sqlx::postgres::PgRow,
    viewer_id: i32,
    tracks: Vec<Track>,
) -> Result<Playlist, ApiError> {
    let pid: i64 = row.try_get("id")?;
    let owner_id: i32 = row.try_get("user_id")?;
    let owner_row = sqlx::query("SELECT username, display_name FROM users WHERE id = $1")
        .bind(owner_id)
        .fetch_optional(&state.pool)
        .await?;
    let (uname, dname) = match owner_row {
        Some(r) => (
            r.try_get::<String, _>("username").ok(),
            r.try_get::<Option<String>, _>("display_name")
                .ok()
                .flatten(),
        ),
        None => (None, None),
    };
    let cover_image_id: Option<String> = row.try_get("cover_image_id").ok().flatten();
    let track_count: i64 = row.try_get("track_count").unwrap_or(tracks.len() as i64);
    let is_owner = owner_id == viewer_id;
    let created_at: Option<DateTime<Utc>> = row.try_get("created_at").ok().flatten();
    let updated_at: Option<DateTime<Utc>> = row.try_get("updated_at").ok().flatten();

    Ok(Playlist {
        id: pid.to_string(),
        title: row.try_get("name").unwrap_or_default(),
        description: row.try_get("description").ok().flatten(),
        owner: user_ref(owner_id, dname.as_deref(), uname.as_deref()),
        cover: cover_image_id
            .filter(|s| !s.is_empty())
            .map(ImageRef::from_id)
            .unwrap_or_else(ImageRef::placeholder),
        track_count,
        visibility: row
            .try_get::<Option<String>, _>("visibility")
            .ok()
            .flatten()
            .unwrap_or_else(|| "private".to_owned()),
        is_system: row.try_get("is_system").unwrap_or(false),
        is_followed: row.try_get("is_following").unwrap_or(false),
        permissions: PlaylistPermissions {
            can_edit: is_owner,
            can_delete: is_owner,
            can_add_tracks: is_owner,
        },
        tracks,
        created_at: created_at.map(|d| d.to_rfc3339()),
        updated_at: updated_at.map(|d| d.to_rfc3339()),
    })
}

pub fn build_lyrics(track_id: i64, plain: Option<String>, lrc: Option<&str>) -> Lyrics {
    let mut synced = Vec::new();
    if let Some(raw_lrc) = lrc {
        for line in raw_lrc.lines() {
            if let Some(caps) = LRC_RE.captures(line.trim())
                && let (Ok(m), Ok(s)) = (caps[1].parse::<f64>(), caps[2].parse::<f64>())
            {
                synced.push(LyricsLine {
                    start_ms: ((m * 60.0 + s) * 1000.0) as i64,
                    text: caps[3].trim().to_owned(),
                    end_ms: None,
                });
            }
        }
    }
    let has_ts = !synced.is_empty();
    Lyrics {
        track_id: track_id.to_string(),
        provider: "internal".to_owned(),
        language: "ru".to_owned(),
        plain,
        synced,
        has_timestamps: has_ts,
    }
}

pub async fn like_track_internal(
    pool: &PgPool,
    user_id: i32,
    track_id: i64,
) -> Result<bool, ApiError> {
    let exists = sqlx::query("SELECT id FROM tracks WHERE id = $1")
        .bind(track_id)
        .fetch_optional(pool)
        .await?;
    if exists.is_none() {
        return Ok(false);
    }
    sqlx::query("INSERT INTO favorites (user_id, track_id) VALUES ($1, $2) ON CONFLICT DO NOTHING")
        .bind(user_id)
        .bind(track_id)
        .execute(pool)
        .await?;
    let cluster = cluster_ids_for_track(pool, track_id).await?;
    sqlx::query(
        "DELETE FROM favorites WHERE user_id = $1 AND track_id <> $2 AND track_id = ANY($3::bigint[])",
    )
    .bind(user_id)
    .bind(track_id)
    .bind(&cluster)
    .execute(pool)
    .await?;
    sqlx::query(
        "UPDATE track_sources SET pending_delete_since = NULL WHERE connector = 'local' AND track_id = ANY($1::bigint[])",
    )
    .bind(&cluster)
    .execute(pool)
    .await?;
    let _ = ensure_entities_for_track(pool, track_id).await;
    Ok(true)
}

pub async fn like_all_tracks(pool: &PgPool, track_ids: &[i64], user_id: i32) -> LikeAllResult {
    let requested = track_ids.len() as i64;
    let mut liked = 0i64;
    let mut already_liked = 0i64;
    let mut queued = 0i64;
    let mut failed = 0i64;

    for &tid in track_ids {
        let fav = sqlx::query("SELECT 1 FROM favorites WHERE user_id = $1 AND track_id = $2")
            .bind(user_id)
            .bind(tid)
            .fetch_optional(pool)
            .await;
        if let Ok(Some(_)) = fav {
            already_liked += 1;
            continue;
        }
        let local =
            sqlx::query("SELECT 1 FROM track_sources WHERE track_id = $1 AND connector = 'local'")
                .bind(tid)
                .fetch_optional(pool)
                .await;
        match like_track_internal(pool, user_id, tid).await {
            Ok(true) => {
                liked += 1;
                if !matches!(local, Ok(Some(_))) {
                    let _ = kwhale_media::downloader::enqueue_if_needed(pool, tid).await;
                    queued += 1;
                }
            }
            _ => failed += 1,
        }
    }

    LikeAllResult {
        requested,
        liked,
        already_liked,
        queued,
        failed,
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn build_artist_dto(
    state: &AppState,
    id: i64,
    name: String,
    cover_url: Option<String>,
    genre: Option<String>,
    is_favorite: bool,
    albums: Vec<Album>,
    top_tracks: Vec<Track>,
    latest_release: Option<Album>,
) -> Result<Artist, ApiError> {
    let mut avatar = ImageRef::from_id(state.images.image_ref(cover_url.as_deref()).await?);
    if avatar.id == kwhale_media::images::PLACEHOLDER_ID {
        if let Some(ref lr) = latest_release
            && lr.cover.id != kwhale_media::images::PLACEHOLDER_ID
        {
            avatar = lr.cover.clone();
        } else if let Some(first) = albums.first()
            && first.cover.id != kwhale_media::images::PLACEHOLDER_ID
        {
            avatar = first.cover.clone();
        }
    }
    let album_count = albums.len() as i64;
    Ok(Artist {
        id: id.to_string(),
        name,
        avatar,
        bio: None,
        genres: genre_from_name(genre.as_deref()).into_iter().collect(),
        followers: 0,
        album_count,
        is_favorite,
        latest_release,
        top_tracks,
        albums,
    })
}
