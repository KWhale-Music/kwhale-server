//! Read-only recommendation analytics for the admin UI.

use chrono::{DateTime, Utc};
use kwhale_core::config::Settings;
use serde_json::{Value, json};
use sqlx::{PgPool, Row as _};

use crate::llm::llm_status;
use crate::queue::{AUDIO_EMBED_MODEL_VERSION, TEXT_EMBED_MODEL_VERSION};

fn iso(dt: Option<DateTime<Utc>>) -> Option<String> {
    dt.map(|x| x.to_rfc3339())
}

pub async fn overview(pool: &PgPool, settings: &Settings) -> Result<Value, sqlx::Error> {
    let features = sqlx::query(
        r#"
        SELECT COUNT(*)::bigint AS total,
               COUNT(*) FILTER (WHERE bpm IS NOT NULL)::bigint AS with_bpm,
               COUNT(*) FILTER (WHERE energy IS NOT NULL)::bigint AS with_energy,
               COUNT(*) FILTER (WHERE onset_rate IS NOT NULL)::bigint AS with_full_dsp,
               COUNT(*) FILTER (WHERE cardinality(subgenres) > 0 OR cardinality(moods) > 0)::bigint AS with_tags,
               COUNT(*) FILTER (WHERE tags_source = 'llm')::bigint AS llm_tagged,
               MAX(indexed_at) AS last_indexed
        FROM track_features
        "#,
    )
    .fetch_one(pool)
    .await?;

    let local_total: i64 = sqlx::query_scalar(
        r#"
        SELECT COUNT(*)::bigint
        FROM tracks t
        WHERE EXISTS (
            SELECT 1 FROM track_sources s
            WHERE s.track_id = t.id AND s.connector = 'local' AND s.available
        )
        "#,
    )
    .fetch_one(pool)
    .await?;

    let text_embs = sqlx::query(
        r#"
        SELECT COUNT(*)::bigint AS total,
               COUNT(*) FILTER (WHERE te.model_version = $1)::bigint AS v2_total,
               MAX(te.indexed_at) AS last_indexed
        FROM track_emb_text te
        WHERE EXISTS (
            SELECT 1 FROM track_sources s
            WHERE s.track_id = te.track_id AND s.connector = 'local' AND s.available
        )
        "#,
    )
    .bind(TEXT_EMBED_MODEL_VERSION)
    .fetch_one(pool)
    .await?;

    let audio_embs = sqlx::query(
        r#"
        SELECT COUNT(*)::bigint AS total,
               COUNT(*) FILTER (WHERE model_version = $1)::bigint AS v2_total,
               MAX(indexed_at) AS last_indexed
        FROM track_emb_audio
        "#,
    )
    .bind(AUDIO_EMBED_MODEL_VERSION)
    .fetch_one(pool)
    .await?;

    let jobs = sqlx::query(
        r#"
        SELECT kind, status, COUNT(*)::bigint AS n
        FROM index_jobs
        GROUP BY kind, status
        ORDER BY kind, status
        "#,
    )
    .fetch_all(pool)
    .await?;

    let job_rows: Vec<Value> = jobs
        .into_iter()
        .map(|r| {
            json!({
                "kind": r.try_get::<String, _>("kind").unwrap_or_default(),
                "status": r.try_get::<String, _>("status").unwrap_or_default(),
                "count": r.try_get::<i64, _>("n").unwrap_or(0),
            })
        })
        .collect();

    let profiles = sqlx::query(
        "SELECT label, params, version, updated_at FROM scoring_profiles ORDER BY label",
    )
    .fetch_all(pool)
    .await?;
    let profile_rows: Vec<Value> = profiles
        .into_iter()
        .map(|r| {
            json!({
                "label": r.try_get::<String, _>("label").unwrap_or_default(),
                "params": r.try_get::<Value, _>("params").unwrap_or_else(|_| json!({})),
                "version": r.try_get::<i32, _>("version").unwrap_or(1),
                "updatedAt": iso(r.try_get("updated_at").ok().flatten()),
            })
        })
        .collect();

    let ev_rows = sqlx::query(
        r#"
        SELECT type, COUNT(*)::bigint AS n, MAX(COALESCE(occurred_at, received_at)) AS last_event
        FROM events
        WHERE COALESCE(occurred_at, received_at) > NOW() - INTERVAL '30 days'
        GROUP BY type
        ORDER BY n DESC
        "#,
    )
    .fetch_all(pool)
    .await?;
    let mut events_30d = serde_json::Map::new();
    let mut events_by_type = Vec::with_capacity(ev_rows.len());
    let mut events_total: i64 = 0;
    for r in ev_rows {
        let t = r.try_get::<String, _>("type").unwrap_or_default();
        let n = r.try_get::<i64, _>("n").unwrap_or(0);
        let last_ev = iso(r.try_get("last_event").ok().flatten());
        events_total += n;
        events_30d.insert(t.clone(), json!(n));
        events_by_type.push(json!({ "type": t, "count": n, "lastEvent": last_ev }));
    }

    let mood_rows = sqlx::query(
        r#"
        SELECT u.username, u.display_name, m.user_id, m.preset, m.pos_count, m.neg_count, m.updated_at
        FROM user_mood_profiles m
        LEFT JOIN users u ON u.id = m.user_id
        ORDER BY m.updated_at DESC
        LIMIT 100
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    let mood_profiles: Vec<Value> = mood_rows
        .into_iter()
        .map(|r| {
            let user = r
                .try_get::<Option<String>, _>("display_name")
                .ok()
                .flatten()
                .filter(|s| !s.is_empty())
                .or_else(|| r.try_get::<Option<String>, _>("username").ok().flatten())
                .unwrap_or_else(|| format!("#{}", r.try_get::<i32, _>("user_id").unwrap_or(0)));
            json!({
                "user": user,
                "preset": r.try_get::<String, _>("preset").unwrap_or_default(),
                "posCount": r.try_get::<i32, _>("pos_count").unwrap_or(0),
                "negCount": r.try_get::<i32, _>("neg_count").unwrap_or(0),
                "updatedAt": iso(r.try_get("updated_at").ok().flatten()),
            })
        })
        .collect();

    let weekly_rows = sqlx::query(
        r#"
        SELECT p.user_id, p.id AS playlist_id, p.updated_at,
               (SELECT COUNT(*)::bigint FROM playlist_tracks pt WHERE pt.playlist_id = p.id) AS tracks
        FROM playlists p
        WHERE p.name ILIKE 'Новинки пятницы%' OR p.name ILIKE 'Новые релизы%'
        ORDER BY p.updated_at DESC
        LIMIT 50
        "#,
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    let weekly: Vec<Value> = weekly_rows
        .into_iter()
        .map(|r| {
            json!({
                "userId": r.try_get::<i32, _>("user_id").unwrap_or(0),
                "playlistId": r.try_get::<i64, _>("playlist_id").ok(),
                "tracks": r.try_get::<i64, _>("tracks").unwrap_or(0),
                "updatedAt": iso(r.try_get("updated_at").ok().flatten()),
            })
        })
        .collect();

    let feat_stats = sqlx::query(
        "SELECT feature, mean, std, updated_at FROM rec_feature_stats ORDER BY feature",
    )
    .fetch_all(pool)
    .await
    .unwrap_or_default();
    let feature_stats: Vec<Value> = feat_stats
        .into_iter()
        .map(|r| {
            json!({
                "feature": r.try_get::<String, _>("feature").unwrap_or_default(),
                "mean": r.try_get::<f64, _>("mean").unwrap_or(0.0),
                "std": r.try_get::<f64, _>("std").unwrap_or(1.0),
                "updatedAt": iso(r.try_get("updated_at").ok().flatten()),
            })
        })
        .collect();

    let text_total = text_embs.try_get::<i64, _>("total").unwrap_or(0);
    let text_v2 = text_embs.try_get::<i64, _>("v2_total").unwrap_or(0);
    let text_last = iso(text_embs.try_get("last_indexed").ok().flatten());
    let audio_total = audio_embs.try_get::<i64, _>("total").unwrap_or(0);
    let audio_v2 = audio_embs.try_get::<i64, _>("v2_total").unwrap_or(0);
    let audio_last = iso(audio_embs.try_get("last_indexed").ok().flatten());

    Ok(json!({
        "localTracks": local_total,
        "features": {
            "total": features.try_get::<i64, _>("total").unwrap_or(0),
            "local": local_total,
            "withBpm": features.try_get::<i64, _>("with_bpm").unwrap_or(0),
            "withEnergy": features.try_get::<i64, _>("with_energy").unwrap_or(0),
            "withFullDsp": features.try_get::<i64, _>("with_full_dsp").unwrap_or(0),
            "withTags": features.try_get::<i64, _>("with_tags").unwrap_or(0),
            "llmTagged": features.try_get::<i64, _>("llm_tagged").unwrap_or(0),
            "lastIndexed": iso(features.try_get("last_indexed").ok().flatten()),
        },
        "embeddings": {
            "total": text_total,
            "v2Total": text_v2,
            "model": TEXT_EMBED_MODEL_VERSION,
            "lastIndexed": text_last.clone(),
        },
        "textEmbeddings": {
            "total": text_total,
            "currentVersion": text_v2,
            "modelVersion": TEXT_EMBED_MODEL_VERSION,
            "lastIndexed": text_last,
        },
        "audioEmbeddings": {
            "total": audio_total,
            "v2Total": audio_v2,
            "currentVersion": audio_v2,
            "model": AUDIO_EMBED_MODEL_VERSION,
            "modelVersion": AUDIO_EMBED_MODEL_VERSION,
            "lastIndexed": audio_last,
        },
        "indexJobs": job_rows.clone(),
        "jobs": job_rows,
        "profiles": profile_rows,
        "moodProfiles": mood_profiles,
        "events": {
            "total": events_total,
            "byType": events_by_type,
        },
        "events30d": events_30d,
        "weekly": weekly,
        "featureStats": feature_stats,
        "llm": llm_status(settings),
    }))
}
