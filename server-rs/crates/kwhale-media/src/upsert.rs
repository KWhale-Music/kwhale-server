//! Enhanced Q9 metadata, ISRC, and featured-artist synthesis & upsert engine.
//!
//! Improvements over Python `_upsert_track` / `_canonical_meta`:
//! 1. Pre-insert lookup order across ALL sources in a group:
//!    `(connector, external_id)` -> any normalized `isrc` (in `tracks` OR `track_source_metadata`,
//!    guarded against <=35s preview merges) -> `identity_hash` + `same_recording`.
//! 2. Field-by-field synthesis across ALL `sources` + existing `track_source_metadata`:
//!    non-shrinking union of `artists[]` + `extract_featured_artists(title)` with best
//!    Cyrillic/mixed-case spelling, full metadata backfill (`album`, `year`, `genre`,
//!    `track_number`/`total`, `disc_number`/`total`, `cover_url`, `isrc`, `explicit`).
//! 3. Non-destructive enrichment of already-downloaded (`has_local=true`) tracks.

use std::collections::{HashMap, HashSet};

use kwhale_connectors::source_accounts::metadata_order;
use kwhale_connectors::{AlbumMeta, ArtistMeta, TrackMeta};
use kwhale_core::dedup::{TrackCandidate, dedup_tracks};
use kwhale_core::identity::{identity_hash, same_recording};
use kwhale_core::normalize::{
    album_title_key, canonical_artist_match_key, extract_featured_artists, pick_better_artist_name,
    sanitize_cover_url, split_artists_strict, strict_artist_keys,
};
use sqlx::{PgPool, Row as _};

/// Normalize ISRC (trim, uppercase, strip spaces/hyphens); reject short junk.
pub fn normalize_isrc(raw: Option<&str>) -> Option<String> {
    let cleaned: String = raw?
        .trim()
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .collect::<String>()
        .to_ascii_uppercase();
    (cleaned.len() >= 8).then_some(cleaned)
}

/// Block merging a <=35s preview with a full (>45s) track even when ISRC matches.
pub fn is_preview_mismatch(dur_a: Option<i32>, dur_b: Option<i32>) -> bool {
    let (Some(a), Some(b)) = (dur_a, dur_b) else {
        return false;
    };
    if a <= 0 || b <= 0 {
        return false;
    }
    (a <= 35 && b > 45) || (b <= 35 && a > 45)
}

fn rank_of(priority_order: &[String], connector: &str) -> usize {
    priority_order
        .iter()
        .position(|c| c == connector)
        .unwrap_or(priority_order.len() + 1)
}

fn is_expiring_cover(url: &str) -> bool {
    url.to_ascii_lowercase().contains("vkuserphoto")
}

/// Synthesize canonical track metadata from ALL available source snapshots.
pub fn synthesize_canonical_metadata(
    sources: &[TrackMeta],
    priority_order: &[String],
    existing_artists: Option<&[String]>,
) -> TrackMeta {
    let mut ranked: Vec<&TrackMeta> = sources.iter().collect();
    ranked.sort_by_key(|m| {
        (
            rank_of(priority_order, &m.connector),
            std::cmp::Reverse(m.quality_tier),
            std::cmp::Reverse(m.explicit.unwrap_or(false)),
            m.connector.as_str(),
        )
    });

    let Some(best) = ranked.first().copied() else {
        return TrackMeta::default();
    };

    // Build non-shrinking union of participants across existing_artists, all source artists,
    // AND featured artists extracted from every source title.
    let mut participant_keys: Vec<String> = Vec::new();
    let mut participant_cands: Vec<Vec<String>> = Vec::new();

    let mut add_participant = |raw: &str| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        let parts = split_artists_strict(trimmed);
        let items: Vec<String> = if parts.is_empty() {
            vec![trimmed.to_owned()]
        } else {
            parts
        };
        for item in items {
            let keys = strict_artist_keys(Some(&item));
            if keys.is_empty() {
                continue;
            }
            if let Some(pos) = participant_keys.iter().position(|existing_k| {
                keys.iter().any(|k| k == existing_k)
                    || existing_k
                        .split('\0')
                        .any(|ek| keys.iter().any(|k| k == ek))
            }) {
                if !participant_cands[pos].contains(&item) {
                    participant_cands[pos].push(item);
                }
            } else {
                let key_blob = keys.join("\0");
                participant_keys.push(key_blob);
                participant_cands.push(vec![item]);
            }
        }
    };

    if let Some(ex) = existing_artists {
        for a in ex {
            add_participant(a);
        }
    }
    for s in &ranked {
        for a in &s.artists {
            add_participant(a);
        }
        let (_, feat) = extract_featured_artists(&s.title);
        for f in feat {
            add_participant(&f);
        }
    }

    let artists: Vec<String> = participant_cands
        .into_iter()
        .filter_map(|cands| pick_better_artist_name(&cands).or_else(|| cands.into_iter().next()))
        .collect();
    let artists = if artists.is_empty() {
        vec!["Unknown".to_owned()]
    } else {
        artists
    };

    // Title: prefer best source title (preserving clean non-empty text).
    let title = ranked
        .iter()
        .map(|s| s.title.trim())
        .find(|t| !t.is_empty())
        .unwrap_or("")
        .to_owned();

    // ISRC: first valid normalized ISRC in priority order.
    let isrc = ranked
        .iter()
        .find_map(|s| normalize_isrc(s.isrc.as_deref()));

    // Duration: prefer first full-track (>35s) duration, else first positive duration.
    let duration_sec = ranked
        .iter()
        .filter_map(|s| s.duration_sec)
        .find(|&d| d > 35)
        .or_else(|| {
            ranked
                .iter()
                .filter_map(|s| s.duration_sec)
                .find(|&d| d > 0)
        });

    // Album: backfill first non-empty, then pick best Cyrillic/mixed-case spelling among compatible candidates.
    let base_album = ranked
        .iter()
        .find_map(|s| s.album.as_deref().map(str::trim).filter(|a| !a.is_empty()));
    let album = base_album.map(|base| {
        let cur_ak = album_title_key(Some(base));
        let cur_ck = canonical_artist_match_key(Some(base));
        let mut cands = vec![base.to_owned()];
        for s in &ranked {
            if let Some(a) = s.album.as_deref().map(str::trim).filter(|a| !a.is_empty()) {
                let compat = (!cur_ak.is_empty() && album_title_key(Some(a)) == cur_ak)
                    || (!cur_ck.is_empty() && canonical_artist_match_key(Some(a)) == cur_ck);
                if compat && !cands.contains(&a.to_owned()) {
                    cands.push(a.to_owned());
                }
            }
        }
        pick_better_artist_name(&cands).unwrap_or_else(|| base.to_owned())
    });

    // Cover: prefer non-expiring sanitized URL in priority order, fallback to expiring sanitized URL.
    let cover_url = ranked
        .iter()
        .filter_map(|s| sanitize_cover_url(s.cover_url.as_deref()))
        .find(|u| !is_expiring_cover(u))
        .or_else(|| {
            ranked
                .iter()
                .find_map(|s| sanitize_cover_url(s.cover_url.as_deref()))
        });

    let year = ranked.iter().find_map(|s| s.year.filter(|&y| y > 0));
    let track_number = ranked
        .iter()
        .find_map(|s| s.track_number.filter(|&n| n > 0));
    let track_total = ranked.iter().find_map(|s| s.track_total.filter(|&n| n > 0));
    let disc_number = ranked.iter().find_map(|s| s.disc_number.filter(|&n| n > 0));
    let disc_total = ranked.iter().find_map(|s| s.disc_total.filter(|&n| n > 0));
    let genre = ranked
        .iter()
        .find_map(|s| s.genre.as_deref().map(str::trim).filter(|g| !g.is_empty()))
        .map(str::to_owned);
    let explicit = if ranked.iter().any(|s| s.explicit == Some(true)) {
        Some(true)
    } else {
        best.explicit
    };

    TrackMeta {
        connector: best.connector.clone(),
        external_id: best.external_id.clone(),
        title,
        artists,
        album,
        year,
        duration_sec,
        isrc,
        cover_url,
        track_number,
        track_total,
        disc_number,
        disc_total,
        genre,
        explicit,
        quality_tier: best.quality_tier,
    }
}

/// Merge existing and candidate artist arrays without shrinking verified participants.
pub fn expand_artists_non_shrinking(existing: &[String], synthesized: &[String]) -> Vec<String> {
    let mut out: Vec<String> = existing
        .iter()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    let mut seen_keys: HashSet<String> = HashSet::new();
    for a in &out {
        for k in strict_artist_keys(Some(a)) {
            seen_keys.insert(k);
        }
    }
    for cand in synthesized {
        let trimmed = cand.trim();
        if trimmed.is_empty() {
            continue;
        }
        let keys = strict_artist_keys(Some(trimmed));
        if keys.is_empty() {
            continue;
        }
        if let Some(pos) = out.iter().position(|cur| {
            let ck = strict_artist_keys(Some(cur));
            ck.iter().any(|k| keys.contains(k))
        }) {
            if let Some(better) = pick_better_artist_name(&[out[pos].clone(), trimmed.to_owned()]) {
                out[pos] = better;
            }
        } else if !keys.iter().any(|k| seen_keys.contains(k)) {
            for k in keys {
                seen_keys.insert(k);
            }
            out.push(trimmed.to_owned());
        }
    }
    if out.is_empty() {
        vec!["Unknown".to_owned()]
    } else {
        out
    }
}

async fn load_source_meta_rows(
    pool: &PgPool,
    track_id: i64,
) -> Result<Vec<TrackMeta>, sqlx::Error> {
    let rows = sqlx::query(
        r#"
        SELECT connector, external_id, title, artists, album, year,
               track_number, track_total, disc_number, disc_total,
               genre, cover_url, isrc, duration_sec, quality_tier
        FROM track_source_metadata
        WHERE track_id = $1
        "#,
    )
    .bind(track_id)
    .fetch_all(pool)
    .await?;
    Ok(rows
        .into_iter()
        .map(|r| TrackMeta {
            connector: r.try_get("connector").unwrap_or_default(),
            external_id: r.try_get("external_id").unwrap_or_default(),
            title: r
                .try_get::<Option<String>, _>("title")
                .ok()
                .flatten()
                .unwrap_or_default(),
            artists: r
                .try_get::<Option<Vec<String>>, _>("artists")
                .ok()
                .flatten()
                .unwrap_or_default(),
            album: r.try_get("album").ok().flatten(),
            year: r.try_get("year").ok().flatten(),
            track_number: r.try_get("track_number").ok().flatten(),
            track_total: r.try_get("track_total").ok().flatten(),
            disc_number: r.try_get("disc_number").ok().flatten(),
            disc_total: r.try_get("disc_total").ok().flatten(),
            genre: r.try_get("genre").ok().flatten(),
            cover_url: r.try_get("cover_url").ok().flatten(),
            isrc: r.try_get("isrc").ok().flatten(),
            duration_sec: r.try_get("duration_sec").ok().flatten(),
            quality_tier: r
                .try_get::<Option<i32>, _>("quality_tier")
                .ok()
                .flatten()
                .unwrap_or(0),
            explicit: None,
        })
        .collect())
}

async fn find_existing_track_for_group(
    pool: &PgPool,
    sources: &[TrackMeta],
    prelim_canon: &TrackMeta,
) -> Result<Option<i64>, sqlx::Error> {
    // 1. Exact `(connector, external_id)` match in track_sources across ALL group sources.
    for s in sources {
        if let Some(r) = sqlx::query(
            "SELECT track_id FROM track_sources WHERE connector = $1 AND external_id = $2 LIMIT 1",
        )
        .bind(&s.connector)
        .bind(&s.external_id)
        .fetch_optional(pool)
        .await?
        {
            return Ok(Some(r.try_get("track_id")?));
        }
    }

    // 2. Any normalized ISRC across ALL sources (checking both tracks.isrc & track_source_metadata.isrc),
    //    guarded against <=35s preview merges.
    let mut isrcs: Vec<String> = Vec::new();
    for s in sources {
        if let Some(norm) = normalize_isrc(s.isrc.as_deref())
            && !isrcs.contains(&norm)
        {
            isrcs.push(norm);
        }
    }
    if !isrcs.is_empty() {
        let cand_rows = sqlx::query(
            r#"
            SELECT id, duration_sec FROM tracks
            WHERE upper(replace(replace(COALESCE(isrc, ''), '-', ''), ' ', '')) = ANY($1::text[])
               OR id IN (
                   SELECT track_id FROM track_source_metadata
                   WHERE upper(replace(replace(COALESCE(isrc, ''), '-', ''), ' ', '')) = ANY($1::text[])
               )
            ORDER BY EXISTS (SELECT 1 FROM track_sources ts WHERE ts.track_id = tracks.id AND ts.connector = 'local') DESC,
                     id ASC
            LIMIT 5
            "#,
        )
        .bind(&isrcs)
        .fetch_all(pool)
        .await?;
        for r in cand_rows {
            let cid: i64 = r.try_get("id")?;
            let cdur: Option<i32> = r.try_get("duration_sec").ok().flatten();
            if !is_preview_mismatch(prelim_canon.duration_sec, cdur) {
                return Ok(Some(cid));
            }
        }
    }

    // 3. `identity_hash` + `same_recording`.
    let ih = identity_hash(Some(&prelim_canon.title), &prelim_canon.artists);
    let ih_rows = sqlx::query(
        "SELECT id, title, artists, duration_sec FROM tracks WHERE identity_hash = $1 LIMIT 20",
    )
    .bind(&ih)
    .fetch_all(pool)
    .await?;
    for r in ih_rows {
        let cid: i64 = r.try_get("id")?;
        let ct: String = r.try_get("title").unwrap_or_default();
        let ca: Vec<String> = r.try_get("artists").unwrap_or_default();
        let cd: Option<i32> = r.try_get("duration_sec").ok().flatten();
        if same_recording(
            Some(&prelim_canon.title),
            &prelim_canon.artists,
            prelim_canon.duration_sec,
            Some(&ct),
            &ca,
            cd,
        ) {
            return Ok(Some(cid));
        }
    }

    Ok(None)
}

/// Deduplicate and upsert incoming `TrackMeta` entries using Q9 synthesis rules.
pub async fn upsert_track_metas(
    pool: &PgPool,
    metas: Vec<TrackMeta>,
) -> Result<Vec<i64>, sqlx::Error> {
    if metas.is_empty() {
        return Ok(Vec::new());
    }
    let priority = metadata_order(pool).await;
    let mut by_key: HashMap<(String, String), TrackMeta> = HashMap::new();
    let mut candidates = Vec::with_capacity(metas.len());
    for m in metas {
        let key = (m.connector.clone(), m.external_id.clone());
        candidates.push(TrackCandidate {
            connector: m.connector.clone(),
            external_id: m.external_id.clone(),
            title: m.title.clone(),
            artists: m.artists.clone(),
            duration_sec: m.duration_sec.unwrap_or(0),
            isrc: normalize_isrc(m.isrc.as_deref()),
            quality_tier: m.quality_tier,
            explicit: m.explicit.unwrap_or(false),
        });
        by_key.insert(key, m);
    }

    let groups = dedup_tracks(candidates);
    let mut out_ids = Vec::with_capacity(groups.len());

    for group in groups {
        let sources: Vec<TrackMeta> = group
            .sources
            .into_iter()
            .filter_map(|c| by_key.get(&(c.connector, c.external_id)).cloned())
            .collect();
        if sources.is_empty() {
            continue;
        }
        let prelim = synthesize_canonical_metadata(&sources, &priority, None);
        let existing_id = find_existing_track_for_group(pool, &sources, &prelim).await?;

        let track_id = if let Some(tid) = existing_id {
            let db_row = sqlx::query(
                r#"
                SELECT artists,
                       EXISTS (SELECT 1 FROM track_sources WHERE track_id = $1 AND connector = 'local') AS has_local
                FROM tracks WHERE id = $1
                "#,
            )
            .bind(tid)
            .fetch_one(pool)
            .await?;
            let existing_artists: Vec<String> = db_row.try_get("artists").unwrap_or_default();
            let has_local: bool = db_row.try_get("has_local").unwrap_or(false);

            let mut all_sources = load_source_meta_rows(pool, tid).await?;
            all_sources.extend(sources.iter().cloned());
            let synth =
                synthesize_canonical_metadata(&all_sources, &priority, Some(&existing_artists));
            let merged_artists = expand_artists_non_shrinking(&existing_artists, &synth.artists);
            let ih = identity_hash(Some(&synth.title), &merged_artists);

            if has_local {
                // Non-destructive enrichment of local tracks: fill only missing fields & monotonically expand artists.
                sqlx::query(
                    r#"
                    UPDATE tracks SET
                        artists = CASE
                            WHEN cardinality($2::text[]) > cardinality(artists) THEN $2::text[]
                            ELSE artists
                        END,
                        isrc = CASE
                            WHEN (isrc IS NULL OR isrc = '')
                             AND NULLIF($3::text, '') IS NOT NULL
                             AND NOT EXISTS (SELECT 1 FROM tracks t2 WHERE t2.isrc = $3 AND t2.id <> $1)
                            THEN $3 ELSE isrc
                        END,
                        album = COALESCE(NULLIF(album, ''), $4),
                        year = COALESCE(year, $5),
                        genre = COALESCE(NULLIF(genre, ''), $6),
                        track_number = COALESCE(track_number, $7),
                        track_total = COALESCE(track_total, $8),
                        disc_number = COALESCE(disc_number, $9),
                        disc_total = COALESCE(disc_total, $10),
                        cover_url = CASE
                            WHEN cover_url IS NULL OR cover_url = '' OR cover_url LIKE '%vkuserphoto%'
                            THEN COALESCE($11, cover_url) ELSE cover_url
                        END,
                        explicit = COALESCE(explicit, $12),
                        last_seen_at = NOW()
                    WHERE id = $1
                    "#,
                )
                .bind(tid)
                .bind(&merged_artists)
                .bind(&synth.isrc)
                .bind(&synth.album)
                .bind(synth.year)
                .bind(&synth.genre)
                .bind(synth.track_number)
                .bind(synth.track_total)
                .bind(synth.disc_number)
                .bind(synth.disc_total)
                .bind(&synth.cover_url)
                .bind(synth.explicit)
                .execute(pool)
                .await?;
            } else {
                sqlx::query(
                    r#"
                    UPDATE tracks SET
                        title = COALESCE(NULLIF($2, ''), title),
                        artists = $3::text[],
                        duration_sec = COALESCE($4, duration_sec),
                        isrc = CASE
                            WHEN (isrc IS NULL OR isrc = '')
                             AND NULLIF($5::text, '') IS NOT NULL
                             AND NOT EXISTS (SELECT 1 FROM tracks t2 WHERE t2.isrc = $5 AND t2.id <> $1)
                            THEN $5 ELSE isrc
                        END,
                        cover_url = CASE
                            WHEN cover_url IS NULL OR cover_url = '' OR cover_url LIKE '%vkuserphoto%'
                            THEN COALESCE($6, cover_url) ELSE cover_url
                        END,
                        album = COALESCE(NULLIF(album, ''), $7),
                        year = COALESCE(year, $8),
                        track_number = COALESCE(track_number, $9),
                        track_total = COALESCE(track_total, $10),
                        disc_number = COALESCE(disc_number, $11),
                        disc_total = COALESCE(disc_total, $12),
                        explicit = COALESCE($13, explicit),
                        genre = COALESCE(NULLIF(genre, ''), $14),
                        identity_hash = COALESCE($15, identity_hash),
                        last_seen_at = NOW()
                    WHERE id = $1
                    "#,
                )
                .bind(tid)
                .bind(&synth.title)
                .bind(&merged_artists)
                .bind(synth.duration_sec)
                .bind(&synth.isrc)
                .bind(&synth.cover_url)
                .bind(&synth.album)
                .bind(synth.year)
                .bind(synth.track_number)
                .bind(synth.track_total)
                .bind(synth.disc_number)
                .bind(synth.disc_total)
                .bind(synth.explicit)
                .bind(&synth.genre)
                .bind(&ih)
                .execute(pool)
                .await?;
            }
            tid
        } else {
            let ih = identity_hash(Some(&prelim.title), &prelim.artists);
            let row = if let Some(ref isrc) = prelim.isrc {
                sqlx::query(
                    r#"
                    INSERT INTO tracks
                        (title, artists, album, duration_sec, isrc, cover_url, year,
                         track_number, track_total, disc_number, disc_total, explicit,
                         genre, identity_hash, last_seen_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, NOW())
                    ON CONFLICT (isrc) WHERE isrc IS NOT NULL DO UPDATE
                    SET last_seen_at = NOW()
                    RETURNING id
                    "#,
                )
                .bind(&prelim.title)
                .bind(&prelim.artists)
                .bind(&prelim.album)
                .bind(prelim.duration_sec)
                .bind(isrc)
                .bind(&prelim.cover_url)
                .bind(prelim.year)
                .bind(prelim.track_number)
                .bind(prelim.track_total)
                .bind(prelim.disc_number)
                .bind(prelim.disc_total)
                .bind(prelim.explicit.unwrap_or(false))
                .bind(&prelim.genre)
                .bind(&ih)
                .fetch_one(pool)
                .await?
            } else {
                sqlx::query(
                    r#"
                    INSERT INTO tracks
                        (title, artists, album, duration_sec, isrc, cover_url, year,
                         track_number, track_total, disc_number, disc_total, explicit,
                         genre, identity_hash, last_seen_at)
                    VALUES ($1, $2, $3, $4, NULL, $5, $6, $7, $8, $9, $10, $11, $12, $13, NOW())
                    RETURNING id
                    "#,
                )
                .bind(&prelim.title)
                .bind(&prelim.artists)
                .bind(&prelim.album)
                .bind(prelim.duration_sec)
                .bind(&prelim.cover_url)
                .bind(prelim.year)
                .bind(prelim.track_number)
                .bind(prelim.track_total)
                .bind(prelim.disc_number)
                .bind(prelim.disc_total)
                .bind(prelim.explicit.unwrap_or(false))
                .bind(&prelim.genre)
                .bind(&ih)
                .fetch_one(pool)
                .await?
            };
            row.try_get("id")?
        };

        for s in &sources {
            sqlx::query(
                r#"
                INSERT INTO track_sources (track_id, connector, external_id, quality_tier, mime, available, updated_at)
                VALUES ($1, $2, $3, $4, NULL, TRUE, NOW())
                ON CONFLICT (connector, external_id) DO UPDATE
                SET quality_tier = EXCLUDED.quality_tier,
                    available = TRUE,
                    track_id = EXCLUDED.track_id,
                    updated_at = NOW()
                "#,
            )
            .bind(track_id)
            .bind(&s.connector)
            .bind(&s.external_id)
            .bind(s.quality_tier)
            .execute(pool)
            .await?;

            let norm_isrc = normalize_isrc(s.isrc.as_deref());
            sqlx::query(
                r#"
                INSERT INTO track_source_metadata
                    (track_id, connector, external_id, title, artists, album, year,
                     track_number, track_total, disc_number, disc_total, genre,
                     cover_url, isrc, duration_sec, quality_tier, updated_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, NOW())
                ON CONFLICT (track_id, connector, external_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    artists = EXCLUDED.artists,
                    album = EXCLUDED.album,
                    year = EXCLUDED.year,
                    track_number = EXCLUDED.track_number,
                    track_total = EXCLUDED.track_total,
                    disc_number = EXCLUDED.disc_number,
                    disc_total = EXCLUDED.disc_total,
                    genre = EXCLUDED.genre,
                    cover_url = EXCLUDED.cover_url,
                    isrc = EXCLUDED.isrc,
                    duration_sec = EXCLUDED.duration_sec,
                    quality_tier = EXCLUDED.quality_tier,
                    updated_at = NOW()
                "#,
            )
            .bind(track_id)
            .bind(&s.connector)
            .bind(&s.external_id)
            .bind(&s.title)
            .bind(&s.artists)
            .bind(&s.album)
            .bind(s.year)
            .bind(s.track_number)
            .bind(s.track_total)
            .bind(s.disc_number)
            .bind(s.disc_total)
            .bind(&s.genre)
            .bind(sanitize_cover_url(s.cover_url.as_deref()))
            .bind(&norm_isrc)
            .bind(s.duration_sec)
            .bind(s.quality_tier)
            .execute(pool)
            .await?;
        }

        out_ids.push(track_id);
    }

    Ok(out_ids)
}

pub async fn upsert_artists(
    pool: &PgPool,
    metas: Vec<ArtistMeta>,
) -> Result<Vec<i64>, sqlx::Error> {
    let mut ids = Vec::with_capacity(metas.len());
    for m in metas {
        let name = m.name.trim();
        if name.is_empty() {
            continue;
        }
        let clean_cover = sanitize_cover_url(m.cover_url.as_deref());
        let existing = sqlx::query(
            "SELECT id FROM artists WHERE public.artist_norm_imm(name) = public.artist_norm_imm($1) ORDER BY id LIMIT 1",
        )
        .bind(name)
        .fetch_optional(pool)
        .await?;
        let aid: i64 = if let Some(r) = existing {
            let id: i64 = r.try_get("id")?;
            sqlx::query("UPDATE artists SET cover_url = COALESCE(NULLIF(cover_url, ''), $2), last_seen_at = NOW() WHERE id = $1")
                .bind(id)
                .bind(&clean_cover)
                .execute(pool)
                .await?;
            id
        } else {
            sqlx::query_scalar("INSERT INTO artists (name, cover_url, last_seen_at) VALUES ($1, $2, NOW()) RETURNING id")
                .bind(name)
                .bind(&clean_cover)
                .fetch_one(pool)
                .await?
        };
        let _ = sqlx::query(
            "INSERT INTO artist_sources (artist_id, connector, external_id, updated_at) VALUES ($1, $2, $3, NOW()) ON CONFLICT (connector, external_id) DO UPDATE SET artist_id = EXCLUDED.artist_id, updated_at = NOW()",
        )
        .bind(aid)
        .bind(&m.connector)
        .bind(&m.external_id)
        .execute(pool)
        .await;
        ids.push(aid);
    }
    Ok(ids)
}

pub async fn upsert_albums(pool: &PgPool, metas: Vec<AlbumMeta>) -> Result<Vec<i64>, sqlx::Error> {
    let mut ids = Vec::with_capacity(metas.len());
    for m in metas {
        let title = m.title.trim();
        let artist_name = m.artist_name.trim();
        if title.is_empty() || artist_name.is_empty() {
            continue;
        }
        let artist_ids = upsert_artists(
            pool,
            vec![ArtistMeta {
                connector: m.connector.clone(),
                external_id: format!("alb-art:{}", artist_name.to_lowercase()),
                name: artist_name.to_owned(),
                cover_url: None,
            }],
        )
        .await?;
        let Some(&artist_id) = artist_ids.first() else {
            continue;
        };
        let clean_cover = sanitize_cover_url(m.cover_url.as_deref());
        let existing = sqlx::query(
            r#"
            SELECT id FROM albums
            WHERE artist_id = $1
              AND lower(regexp_replace(title, '\s+', '', 'g')) = lower(regexp_replace($2, '\s+', '', 'g'))
            LIMIT 1
            "#,
        )
        .bind(artist_id)
        .bind(title)
        .fetch_optional(pool)
        .await?;
        let alid: i64 = if let Some(r) = existing {
            let id: i64 = r.try_get("id")?;
            sqlx::query("UPDATE albums SET year = COALESCE(year, $2), track_count = COALESCE(track_count, $3), cover_url = COALESCE(NULLIF(cover_url, ''), $4), last_seen_at = NOW() WHERE id = $1")
                .bind(id)
                .bind(m.year)
                .bind(m.track_count)
                .bind(&clean_cover)
                .execute(pool)
                .await?;
            id
        } else {
            sqlx::query_scalar(
                "INSERT INTO albums (title, artist_id, year, track_count, cover_url, last_seen_at) VALUES ($1, $2, $3, $4, $5, NOW()) RETURNING id",
            )
            .bind(title)
            .bind(artist_id)
            .bind(m.year)
            .bind(m.track_count)
            .bind(&clean_cover)
            .fetch_one(pool)
            .await?
        };
        let _ = sqlx::query(
            "INSERT INTO album_sources (album_id, connector, external_id, updated_at) VALUES ($1, $2, $3, NOW()) ON CONFLICT (connector, external_id) DO UPDATE SET album_id = EXCLUDED.album_id, updated_at = NOW()",
        )
        .bind(alid)
        .bind(&m.connector)
        .bind(&m.external_id)
        .execute(pool)
        .await;
        ids.push(alid);
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q9_synthesizes_serotonin_feat_isrc_and_metadata_fields() {
        let priority = vec!["icm".to_owned(), "yandex".to_owned(), "deezer".to_owned()];
        let s1 = TrackMeta {
            connector: "icm".to_owned(),
            external_id: "icm-1".to_owned(),
            title: "Серотонин в трехлитровых банках (feat. Друг)".to_owned(),
            artists: vec!["Артист".to_owned()],
            duration_sec: Some(0),
            isrc: None,
            quality_tier: 65,
            ..Default::default()
        };
        let s2 = TrackMeta {
            connector: "yandex".to_owned(),
            external_id: "ya-2".to_owned(),
            title: "Серотонин в трехлитровых банках".to_owned(),
            artists: vec!["Артист".to_owned(), "Гость".to_owned()],
            album: Some("Банки".to_owned()),
            year: Some(2024),
            genre: Some("Инди".to_owned()),
            track_number: Some(4),
            duration_sec: Some(196),
            isrc: Some("ru-ab1-24-00001".to_owned()),
            cover_url: Some("https://avatars.yandex.net/cover.jpg".to_owned()),
            quality_tier: 85,
            ..Default::default()
        };
        let synth = synthesize_canonical_metadata(&[s1, s2], &priority, None);
        assert_eq!(synth.isrc.as_deref(), Some("RUAB12400001"));
        assert_eq!(synth.duration_sec, Some(196));
        assert_eq!(synth.album.as_deref(), Some("Банки"));
        assert_eq!(synth.year, Some(2024));
        assert_eq!(synth.genre.as_deref(), Some("Инди"));
        assert_eq!(synth.track_number, Some(4));
        assert!(synth.artists.contains(&"Артист".to_owned()));
        assert!(synth.artists.contains(&"Друг".to_owned()));
        assert!(synth.artists.contains(&"Гость".to_owned()));
        assert_eq!(synth.artists.len(), 3);
    }

    #[test]
    fn preview_guard_blocks_30s_preview_vs_full_track() {
        assert!(is_preview_mismatch(Some(30), Some(196)));
        assert!(is_preview_mismatch(Some(196), Some(29)));
        assert!(!is_preview_mismatch(Some(196), Some(198)));
        assert!(!is_preview_mismatch(None, Some(196)));
    }

    #[test]
    fn expand_artists_never_shrinks_existing_list() {
        let existing = vec!["Артист".to_owned(), "Друг".to_owned()];
        let narrow = vec!["Артист".to_owned()];
        assert_eq!(expand_artists_non_shrinking(&existing, &narrow), existing);

        let wider = vec!["Артист".to_owned(), "Друг".to_owned(), "Гость".to_owned()];
        assert_eq!(expand_artists_non_shrinking(&existing, &wider).len(), 3);
    }
}
