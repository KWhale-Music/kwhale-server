//! Library repair utilities (`kwhale-server repair --merge-isrc --enrich-metadata [--dry-run]`).

use std::collections::{BTreeMap, HashSet};

use kwhale_connectors::TrackMeta;
use kwhale_connectors::source_accounts::metadata_order;
use serde::Serialize;
use sqlx::{PgPool, Row as _};

use crate::upsert::{
    expand_artists_non_shrinking, is_preview_mismatch, normalize_isrc,
    synthesize_canonical_metadata,
};

#[derive(Debug, Clone, Default, Serialize)]
pub struct RepairReport {
    pub dry_run: bool,
    pub isrc_groups_found: usize,
    pub tracks_merged: usize,
    pub tracks_enriched: usize,
    pub artists_expanded: usize,
    pub fields_filled: usize,
}

pub async fn run_repair(
    pool: &PgPool,
    merge_isrc: bool,
    enrich_metadata: bool,
    dry_run: bool,
) -> Result<RepairReport, sqlx::Error> {
    let mut report = RepairReport {
        dry_run,
        ..Default::default()
    };
    if merge_isrc {
        let (groups, merged) = merge_isrc_duplicates(pool, dry_run).await?;
        report.isrc_groups_found = groups;
        report.tracks_merged = merged;
    }
    if enrich_metadata {
        let (enriched, artists_exp, fields) = enrich_all_tracks(pool, dry_run).await?;
        report.tracks_enriched = enriched;
        report.artists_expanded = artists_exp;
        report.fields_filled = fields;
    }
    Ok(report)
}

#[derive(Clone)]
struct TrackRankInfo {
    id: i64,
    duration_sec: Option<i32>,
    has_local: bool,
    has_permanent: bool,
    fav_count: i64,
    source_count: i64,
}

async fn merge_isrc_duplicates(
    pool: &PgPool,
    dry_run: bool,
) -> Result<(usize, usize), sqlx::Error> {
    let rows = sqlx::query(
        r#"
        SELECT t.id, t.duration_sec,
               COALESCE(t.isrc, '') AS t_isrc,
               COALESCE((
                   SELECT array_agg(DISTINCT m.isrc) FROM track_source_metadata m
                   WHERE m.track_id = t.id AND m.isrc IS NOT NULL AND m.isrc <> ''
               ), '{}'::text[]) AS m_isrcs,
               EXISTS (SELECT 1 FROM track_sources s WHERE s.track_id = t.id AND s.connector = 'local' AND s.available) AS has_local,
               EXISTS (SELECT 1 FROM track_sources s WHERE s.track_id = t.id AND s.connector = 'local' AND s.permanent) AS has_permanent,
               (SELECT COUNT(*) FROM favorites f WHERE f.track_id = t.id) AS fav_count,
               (SELECT COUNT(*) FROM track_sources s WHERE s.track_id = t.id) AS source_count
        FROM tracks t
        WHERE COALESCE(t.isrc, '') <> ''
           OR EXISTS (SELECT 1 FROM track_source_metadata m WHERE m.track_id = t.id AND COALESCE(m.isrc, '') <> '')
        "#,
    )
    .fetch_all(pool)
    .await?;

    let mut groups: BTreeMap<String, Vec<TrackRankInfo>> = BTreeMap::new();
    for r in rows {
        let id: i64 = r.try_get("id")?;
        let t_isrc: String = r.try_get("t_isrc").unwrap_or_default();
        let m_isrcs: Vec<String> = r.try_get("m_isrcs").unwrap_or_default();
        let info = TrackRankInfo {
            id,
            duration_sec: r.try_get("duration_sec").ok().flatten(),
            has_local: r.try_get("has_local").unwrap_or(false),
            has_permanent: r.try_get("has_permanent").unwrap_or(false),
            fav_count: r.try_get("fav_count").unwrap_or(0),
            source_count: r.try_get("source_count").unwrap_or(0),
        };
        let mut seen = HashSet::new();
        for raw in std::iter::once(t_isrc).chain(m_isrcs) {
            if let Some(norm) = normalize_isrc(Some(&raw))
                && seen.insert(norm.clone())
            {
                groups.entry(norm).or_default().push(info.clone());
            }
        }
    }

    let mut groups_found = 0usize;
    let mut merged = 0usize;
    let mut already_deleted: HashSet<i64> = HashSet::new();

    for (_isrc, mut members) in groups {
        members.retain(|m| !already_deleted.contains(&m.id));
        if members.len() < 2 {
            continue;
        }
        // Sort best keeper first: local > permanent > favorites > sources > lowest id.
        members.sort_by_key(|m| {
            (
                std::cmp::Reverse(m.has_local),
                std::cmp::Reverse(m.has_permanent),
                std::cmp::Reverse(m.fav_count),
                std::cmp::Reverse(m.source_count),
                m.id,
            )
        });
        let keeper = members[0].clone();
        let dups: Vec<TrackRankInfo> = members
            .into_iter()
            .skip(1)
            .filter(|d| !is_preview_mismatch(keeper.duration_sec, d.duration_sec))
            .collect();
        if dups.is_empty() {
            continue;
        }
        groups_found += 1;

        for dup in dups {
            if already_deleted.contains(&dup.id) {
                continue;
            }
            if !dry_run {
                merge_pair(pool, keeper.id, dup.id).await?;
            }
            already_deleted.insert(dup.id);
            merged += 1;
        }
    }

    Ok((groups_found, merged))
}

async fn merge_pair(pool: &PgPool, keeper_id: i64, dup_id: i64) -> Result<(), sqlx::Error> {
    let mut tx = pool.begin().await?;

    // Preserve the duplicate track's own canonical columns (e.g. `feat.` in title, album, year, isrc)
    // as a `track_source_metadata` snapshot on the keeper before deleting the duplicate row.
    sqlx::query(
        r#"
        INSERT INTO track_source_metadata
            (track_id, connector, external_id, title, artists, album, year,
             track_number, track_total, disc_number, disc_total, genre,
             cover_url, isrc, duration_sec, quality_tier, updated_at)
        SELECT $1, 'merged', 'track:' || t.id::text, t.title, t.artists, t.album, t.year,
               t.track_number, t.track_total, t.disc_number, t.disc_total, t.genre,
               t.cover_url, t.isrc, t.duration_sec, 0, NOW()
        FROM tracks t WHERE t.id = $2
        ON CONFLICT (track_id, connector, external_id) DO NOTHING
        "#,
    )
    .bind(keeper_id)
    .bind(dup_id)
    .execute(&mut *tx)
    .await?;

    // Unique-constrained junction tables: delete conflicting rows from dup before repointing.
    sqlx::query(
        "DELETE FROM favorites d WHERE d.track_id = $2 AND EXISTS (SELECT 1 FROM favorites k WHERE k.user_id = d.user_id AND k.track_id = $1)",
    )
    .bind(keeper_id)
    .bind(dup_id)
    .execute(&mut *tx)
    .await?;
    sqlx::query("UPDATE favorites SET track_id = $1 WHERE track_id = $2")
        .bind(keeper_id)
        .bind(dup_id)
        .execute(&mut *tx)
        .await?;

    sqlx::query(
        "DELETE FROM dislikes d WHERE d.track_id = $2 AND EXISTS (SELECT 1 FROM dislikes k WHERE k.user_id = d.user_id AND k.track_id = $1)",
    )
    .bind(keeper_id)
    .bind(dup_id)
    .execute(&mut *tx)
    .await?;
    sqlx::query("UPDATE dislikes SET track_id = $1 WHERE track_id = $2")
        .bind(keeper_id)
        .bind(dup_id)
        .execute(&mut *tx)
        .await?;

    sqlx::query(
        "DELETE FROM playlist_tracks d WHERE d.track_id = $2 AND EXISTS (SELECT 1 FROM playlist_tracks k WHERE k.playlist_id = d.playlist_id AND k.track_id = $1)",
    )
    .bind(keeper_id)
    .bind(dup_id)
    .execute(&mut *tx)
    .await?;
    sqlx::query("UPDATE playlist_tracks SET track_id = $1 WHERE track_id = $2")
        .bind(keeper_id)
        .bind(dup_id)
        .execute(&mut *tx)
        .await?;

    sqlx::query(
        "DELETE FROM track_artists d WHERE d.track_id = $2 AND EXISTS (SELECT 1 FROM track_artists k WHERE k.artist_id = d.artist_id AND k.track_id = $1)",
    )
    .bind(keeper_id)
    .bind(dup_id)
    .execute(&mut *tx)
    .await?;
    sqlx::query("UPDATE track_artists SET track_id = $1 WHERE track_id = $2")
        .bind(keeper_id)
        .bind(dup_id)
        .execute(&mut *tx)
        .await?;

    sqlx::query(
        "DELETE FROM track_source_metadata d WHERE d.track_id = $2 AND EXISTS (SELECT 1 FROM track_source_metadata k WHERE k.track_id = $1 AND k.connector = d.connector AND k.external_id = d.external_id)",
    )
    .bind(keeper_id)
    .bind(dup_id)
    .execute(&mut *tx)
    .await?;
    sqlx::query("UPDATE track_source_metadata SET track_id = $1 WHERE track_id = $2")
        .bind(keeper_id)
        .bind(dup_id)
        .execute(&mut *tx)
        .await?;

    sqlx::query(
        "DELETE FROM censorship_reports d WHERE d.track_id = $2 AND EXISTS (SELECT 1 FROM censorship_reports k WHERE k.user_id = d.user_id AND k.track_id = $1)",
    )
    .bind(keeper_id)
    .bind(dup_id)
    .execute(&mut *tx)
    .await?;
    sqlx::query("UPDATE censorship_reports SET track_id = $1 WHERE track_id = $2")
        .bind(keeper_id)
        .bind(dup_id)
        .execute(&mut *tx)
        .await?;

    sqlx::query(
        "DELETE FROM index_jobs d WHERE d.track_id = $2 AND EXISTS (SELECT 1 FROM index_jobs k WHERE k.track_id = $1 AND k.kind = d.kind AND k.model_version = d.model_version)",
    )
    .bind(keeper_id)
    .bind(dup_id)
    .execute(&mut *tx)
    .await?;
    sqlx::query("UPDATE index_jobs SET track_id = $1 WHERE track_id = $2")
        .bind(keeper_id)
        .bind(dup_id)
        .execute(&mut *tx)
        .await?;

    sqlx::query(
        "DELETE FROM embed_widget_tracks d WHERE d.track_id = $2 AND EXISTS (SELECT 1 FROM embed_widget_tracks k WHERE k.widget_id = d.widget_id AND k.track_id = $1)",
    )
    .bind(keeper_id)
    .bind(dup_id)
    .execute(&mut *tx)
    .await?;
    sqlx::query("UPDATE embed_widget_tracks SET track_id = $1 WHERE track_id = $2")
        .bind(keeper_id)
        .bind(dup_id)
        .execute(&mut *tx)
        .await?;

    // Cancel/delete conflicting active replacement_jobs on dup before reassignment (avoids replacement_jobs_active_uniq violation).
    let keeper_has_active_repl: bool = sqlx::query_scalar(
        r#"
        SELECT EXISTS (
            SELECT 1 FROM replacement_jobs
            WHERE track_id = $1
              AND state IN ('queued','collecting','downloading','gating','ml_processing','deciding','quality_check','applying','review')
        )
        "#,
    )
    .bind(keeper_id)
    .fetch_one(&mut *tx)
    .await?;
    if keeper_has_active_repl {
        sqlx::query(
            r#"
            UPDATE replacement_jobs
            SET state = 'cancelled', finished_at = NOW(), error = 'merged_into_keeper'
            WHERE track_id = $1
              AND state IN ('queued','collecting','downloading','gating','ml_processing','deciding','quality_check','applying','review')
            "#,
        )
        .bind(dup_id)
        .execute(&mut *tx)
        .await?;
    }

    // Non-unique track_id references
    for sql in [
        "UPDATE track_sources SET track_id = $1 WHERE track_id = $2",
        "UPDATE events SET track_id = $1 WHERE track_id = $2",
        "UPDATE replacement_jobs SET track_id = $1 WHERE track_id = $2",
        "UPDATE track_versions SET track_id = $1 WHERE track_id = $2",
        "UPDATE track_enrichment_proposals SET track_id = $1 WHERE track_id = $2",
    ] {
        sqlx::query(sql)
            .bind(keeper_id)
            .bind(dup_id)
            .execute(&mut *tx)
            .await?;
    }

    sqlx::query("DELETE FROM tracks WHERE id = $1")
        .bind(dup_id)
        .execute(&mut *tx)
        .await?;

    tx.commit().await?;
    Ok(())
}

async fn enrich_all_tracks(
    pool: &PgPool,
    dry_run: bool,
) -> Result<(usize, usize, usize), sqlx::Error> {
    let priority = metadata_order(pool).await;
    let rows = sqlx::query(
        r#"
        SELECT id, title, artists, album, year, genre, isrc, cover_url,
               track_number, track_total, disc_number, disc_total, duration_sec, explicit
        FROM tracks t
        WHERE EXISTS (SELECT 1 FROM track_source_metadata m WHERE m.track_id = t.id)
           OR t.title ~* '(feat|ft\.|при\s+уч)'
        "#,
    )
    .fetch_all(pool)
    .await?;

    let mut enriched = 0usize;
    let mut artists_expanded = 0usize;
    let mut fields_filled = 0usize;

    for r in rows {
        let tid: i64 = r.try_get("id")?;
        let title: String = r.try_get("title").unwrap_or_default();
        let artists: Vec<String> = r.try_get("artists").unwrap_or_default();
        let album: Option<String> = r.try_get("album").ok().flatten();
        let year: Option<i32> = r.try_get("year").ok().flatten();
        let genre: Option<String> = r.try_get("genre").ok().flatten();
        let isrc: Option<String> = r.try_get("isrc").ok().flatten();
        let cover_url: Option<String> = r.try_get("cover_url").ok().flatten();
        let tn: Option<i32> = r.try_get("track_number").ok().flatten();
        let tt: Option<i32> = r.try_get("track_total").ok().flatten();
        let dn: Option<i32> = r.try_get("disc_number").ok().flatten();
        let dt: Option<i32> = r.try_get("disc_total").ok().flatten();
        let dur: Option<i32> = r.try_get("duration_sec").ok().flatten();
        let exp: Option<bool> = r.try_get("explicit").ok().flatten();

        let mut sources = vec![TrackMeta {
            connector: "local".to_owned(),
            external_id: format!("track:{tid}"),
            title: title.clone(),
            artists: artists.clone(),
            album: album.clone(),
            year,
            duration_sec: dur,
            isrc: isrc.clone(),
            cover_url: cover_url.clone(),
            track_number: tn,
            track_total: tt,
            disc_number: dn,
            disc_total: dt,
            genre: genre.clone(),
            explicit: exp,
            quality_tier: 0,
        }];

        let m_rows = sqlx::query(
            r#"
            SELECT connector, external_id, title, artists, album, year,
                   track_number, track_total, disc_number, disc_total,
                   genre, cover_url, isrc, duration_sec, quality_tier
            FROM track_source_metadata WHERE track_id = $1
            "#,
        )
        .bind(tid)
        .fetch_all(pool)
        .await?;
        for mr in m_rows {
            sources.push(TrackMeta {
                connector: mr.try_get("connector").unwrap_or_default(),
                external_id: mr.try_get("external_id").unwrap_or_default(),
                title: mr
                    .try_get::<Option<String>, _>("title")
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
                artists: mr
                    .try_get::<Option<Vec<String>>, _>("artists")
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
                album: mr.try_get("album").ok().flatten(),
                year: mr.try_get("year").ok().flatten(),
                track_number: mr.try_get("track_number").ok().flatten(),
                track_total: mr.try_get("track_total").ok().flatten(),
                disc_number: mr.try_get("disc_number").ok().flatten(),
                disc_total: mr.try_get("disc_total").ok().flatten(),
                genre: mr.try_get("genre").ok().flatten(),
                cover_url: mr.try_get("cover_url").ok().flatten(),
                isrc: mr.try_get("isrc").ok().flatten(),
                duration_sec: mr.try_get("duration_sec").ok().flatten(),
                quality_tier: mr
                    .try_get::<Option<i32>, _>("quality_tier")
                    .ok()
                    .flatten()
                    .unwrap_or(0),
                explicit: None,
            });
        }

        let synth = synthesize_canonical_metadata(&sources, &priority, Some(&artists));
        let new_artists = expand_artists_non_shrinking(&artists, &synth.artists);

        let mut delta_fields = 0usize;
        if album.as_deref().unwrap_or("").is_empty() && synth.album.is_some() {
            delta_fields += 1;
        }
        if year.is_none() && synth.year.is_some() {
            delta_fields += 1;
        }
        if genre.as_deref().unwrap_or("").is_empty() && synth.genre.is_some() {
            delta_fields += 1;
        }
        if isrc.as_deref().unwrap_or("").is_empty() && synth.isrc.is_some() {
            delta_fields += 1;
        }
        if cover_url.as_deref().unwrap_or("").is_empty() && synth.cover_url.is_some() {
            delta_fields += 1;
        }
        if tn.is_none() && synth.track_number.is_some() {
            delta_fields += 1;
        }
        if tt.is_none() && synth.track_total.is_some() {
            delta_fields += 1;
        }
        if dn.is_none() && synth.disc_number.is_some() {
            delta_fields += 1;
        }
        if dt.is_none() && synth.disc_total.is_some() {
            delta_fields += 1;
        }
        let artist_delta = new_artists.len().saturating_sub(artists.len());
        if delta_fields == 0 && artist_delta == 0 {
            continue;
        }

        enriched += 1;
        artists_expanded += artist_delta;
        fields_filled += delta_fields;

        if !dry_run {
            sqlx::query(
                r#"
                UPDATE tracks SET
                    artists = $2::text[],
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
                    cover_url = COALESCE(NULLIF(cover_url, ''), $11)
                WHERE id = $1
                "#,
            )
            .bind(tid)
            .bind(&new_artists)
            .bind(&synth.isrc)
            .bind(&synth.album)
            .bind(synth.year)
            .bind(&synth.genre)
            .bind(synth.track_number)
            .bind(synth.track_total)
            .bind(synth.disc_number)
            .bind(synth.disc_total)
            .bind(&synth.cover_url)
            .execute(pool)
            .await?;
        }
    }

    Ok((enriched, artists_expanded, fields_filled))
}
