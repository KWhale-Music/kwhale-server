//! Idempotent schema bootstrap and one-shot migrations matching `server/app/db.py`.

use sqlx::{Acquire, AssertSqlSafe, Executor, PgConnection, PgPool};

use crate::pool::DbError;

const SCHEMA_SQL: &str = include_str!("../../../../server/app/schema.sql");
const SCHEMA_ADVISORY_LOCK_KEY: i64 = 748_210_033;

const DROP_STALE_MV_V1_DDL: &str = r#"
DO $mig$
BEGIN
    IF to_regclass('mv_user_track_stats') IS NOT NULL THEN
        IF NOT EXISTS (
            SELECT 1 FROM pg_attribute
            WHERE attrelid = to_regclass('mv_user_track_stats')
              AND attname = 'repeats'
              AND NOT attisdropped
        ) THEN
            DROP MATERIALIZED VIEW IF EXISTS mv_user_artist_stats;
            DROP MATERIALIZED VIEW IF EXISTS mv_user_track_stats;
            DROP MATERIALIZED VIEW IF EXISTS mv_item_cooccurrence;
        ELSIF NOT EXISTS (
            SELECT 1 FROM pg_attribute
            WHERE attrelid = to_regclass('mv_user_track_stats')
              AND attname = 'skip_weight'
              AND NOT attisdropped
        ) THEN
            DROP MATERIALIZED VIEW IF EXISTS mv_user_artist_stats;
            DROP MATERIALIZED VIEW IF EXISTS mv_user_track_stats;
        END IF;
    END IF;
    IF to_regclass('mv_user_artist_stats') IS NOT NULL THEN
        IF NOT EXISTS (
            SELECT 1 FROM pg_attribute
            WHERE attrelid = to_regclass('mv_user_artist_stats')
              AND attname = 'skip_weight'
              AND NOT attisdropped
        ) THEN
            DROP MATERIALIZED VIEW IF EXISTS mv_user_artist_stats;
        END IF;
    END IF;
END
$mig$
"#;

const INLINE_MIGRATIONS: &[&str] = &[
    "ALTER TABLE tracks ADD COLUMN IF NOT EXISTS year INT",
    "ALTER TABLE tracks ADD COLUMN IF NOT EXISTS track_number INT",
    "ALTER TABLE tracks ADD COLUMN IF NOT EXISTS genre TEXT",
    "ALTER TABLE tracks ADD COLUMN IF NOT EXISTS track_total INT",
    "ALTER TABLE tracks ADD COLUMN IF NOT EXISTS disc_number INT",
    "ALTER TABLE tracks ADD COLUMN IF NOT EXISTS disc_total INT",
    "ALTER TABLE tracks ADD COLUMN IF NOT EXISTS explicit BOOLEAN",
    "ALTER TABLE tracks ADD COLUMN IF NOT EXISTS identity_hash TEXT",
    "CREATE INDEX IF NOT EXISTS tracks_identity_hash ON tracks (identity_hash) WHERE identity_hash IS NOT NULL",
    "ALTER TABLE tracks ADD COLUMN IF NOT EXISTS has_lyrics BOOLEAN NOT NULL DEFAULT FALSE",
    "ALTER TABLE tracks ADD COLUMN IF NOT EXISTS genres_norm TEXT[] NOT NULL DEFAULT '{}'",
    "CREATE INDEX IF NOT EXISTS tracks_genres_norm ON tracks USING gin (genres_norm)",
    "ALTER TABLE albums ADD COLUMN IF NOT EXISTS explicit BOOLEAN NOT NULL DEFAULT FALSE",
    "ALTER TABLE albums ADD COLUMN IF NOT EXISTS album_type TEXT",
    "DO $mig$ BEGIN ALTER TABLE idempotency_keys DROP CONSTRAINT IF EXISTS idempotency_keys_pkey; ALTER TABLE idempotency_keys ADD PRIMARY KEY (user_id, endpoint, key); END $mig$",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS dsp_extra JSONB NOT NULL DEFAULT '{}'",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS subgenres TEXT[] NOT NULL DEFAULT '{}'",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS moods TEXT[] NOT NULL DEFAULT '{}'",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS textures TEXT[] NOT NULL DEFAULT '{}'",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS scenes TEXT[] NOT NULL DEFAULT '{}'",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS language TEXT",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS era TEXT",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS vibe_summary TEXT",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS semantic_energy REAL",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS semantic_valence REAL",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS acousticness REAL",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS instrumentalness REAL",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS tags_source TEXT",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS tags_version TEXT",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS tags_indexed_at TIMESTAMPTZ",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS lyrics_lrc TEXT",
    "ALTER TABLE track_features ADD COLUMN IF NOT EXISTS lyrics_lrc_source TEXT",
    "CREATE INDEX IF NOT EXISTS track_features_subgenres_gin ON track_features USING gin (subgenres)",
    "CREATE INDEX IF NOT EXISTS track_features_moods_gin ON track_features USING gin (moods)",
    "CREATE INDEX IF NOT EXISTS track_features_textures_gin ON track_features USING gin (textures)",
    "CREATE INDEX IF NOT EXISTS track_features_scenes_gin ON track_features USING gin (scenes)",
    "ALTER TABLE track_sources ADD COLUMN IF NOT EXISTS delivered_tier INT",
    "ALTER TABLE track_sources ADD COLUMN IF NOT EXISTS last_download_attempt_at TIMESTAMPTZ",
    "ALTER TABLE track_sources ADD COLUMN IF NOT EXISTS last_download_error TEXT",
    "ALTER TABLE download_jobs ADD COLUMN IF NOT EXISTS preferred_connector TEXT",
    "ALTER TABLE download_jobs ADD COLUMN IF NOT EXISTS preferred_external_id TEXT",
    "ALTER TABLE download_jobs ADD COLUMN IF NOT EXISTS allow_fallback BOOLEAN NOT NULL DEFAULT TRUE",
    "ALTER TABLE censorship_reports ADD COLUMN IF NOT EXISTS last_job_id BIGINT REFERENCES public.replacement_jobs(id) ON DELETE SET NULL",
    "CREATE TABLE IF NOT EXISTS schema_flags (key TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())",
    "CREATE INDEX IF NOT EXISTS replacement_candidates_sha_idx ON replacement_candidates (sha256) WHERE sha256 IS NOT NULL",
    "DO $mig$ BEGIN ALTER TABLE replacement_jobs DROP CONSTRAINT IF EXISTS replacement_jobs_kind_check; ALTER TABLE replacement_jobs ADD CONSTRAINT replacement_jobs_kind_check CHECK (kind IN ('censored', 'bad_quality', 'wrong_version', 'quality_scan', 'wrong_metadata')); END $mig$",
];

const NORM_REBUILD_DDL: &str = r#"
DO $mig$
BEGIN
    ALTER TABLE tracks DROP COLUMN IF EXISTS artists_norm;
    ALTER TABLE tracks ADD COLUMN artists_norm TEXT
        GENERATED ALWAYS AS (public.artist_norm_imm(public.artists_text_imm(artists))) STORED;
    CREATE INDEX IF NOT EXISTS tracks_artists_norm_trgm
        ON tracks USING gin (artists_norm gin_trgm_ops);
    IF to_regclass('artists_norm_imm_idx') IS NOT NULL THEN
        EXECUTE 'REINDEX INDEX artists_norm_imm_idx';
    END IF;
END
$mig$
"#;

const MV_USER_TRACK_STATS_DDL: &str = r#"
CREATE MATERIALIZED VIEW mv_user_track_stats AS
SELECT user_id,
       track_id,
       COUNT(*) FILTER (WHERE type = 'play') AS plays,
       COUNT(*) FILTER (
           WHERE type = 'complete'
              OR (
                  type IN ('skip', 'pause')
                  AND (payload->>'listenedMs') ~ '^\d+$'
                  AND (payload->>'trackDurationMs') ~ '^\d+$'
                  AND (payload->>'trackDurationMs')::bigint > 0
                  AND (payload->>'listenedMs')::double precision
                      >= 0.85 * (payload->>'trackDurationMs')::double precision
              )
       ) AS completes,
       COUNT(*) FILTER (
           WHERE type = 'skip'
             AND NOT (
                 (payload->>'listenedMs') ~ '^\d+$'
                 AND (payload->>'trackDurationMs') ~ '^\d+$'
                 AND (payload->>'trackDurationMs')::bigint > 0
                 AND (payload->>'listenedMs')::double precision
                     >= 0.85 * (payload->>'trackDurationMs')::double precision
             )
       ) AS skips,
       COALESCE(SUM(
           CASE
               WHEN (payload->>'listenedMs') ~ '^\d+$'
                AND (payload->>'trackDurationMs') ~ '^\d+$'
                AND (payload->>'trackDurationMs')::bigint > 0
               THEN CASE
                   WHEN (payload->>'listenedMs')::double precision
                        >= 0.85 * (payload->>'trackDurationMs')::double precision
                   THEN 0.0
                   ELSE POWER(
                       GREATEST(0.0, 1.0 - LEAST(1.0,
                           (payload->>'listenedMs')::double precision
                           / (payload->>'trackDurationMs')::double precision
                       )),
                       1.5
                   )
               END
               ELSE 0.6
           END
       ) FILTER (WHERE type = 'skip'), 0.0)::double precision AS skip_weight,
       COUNT(*) FILTER (WHERE type = 'repeat') AS repeats,
       MAX(COALESCE(occurred_at, received_at)) FILTER (WHERE type IN ('play', 'complete', 'repeat')) AS last_played
FROM events
WHERE track_id IS NOT NULL
GROUP BY user_id, track_id
"#;

const MV_USER_ARTIST_STATS_DDL: &str = r#"
CREATE MATERIALIZED VIEW mv_user_artist_stats AS
SELECT s.user_id,
       an.artist_name,
       SUM(s.plays)       AS plays,
       SUM(s.completes)   AS completes,
       SUM(s.skips)       AS skips,
       SUM(s.skip_weight) AS skip_weight,
       SUM(s.repeats)     AS repeats,
       COUNT(*) FILTER (WHERE f.track_id IS NOT NULL) AS liked
FROM mv_user_track_stats s
JOIN tracks t ON t.id = s.track_id
CROSS JOIN LATERAL unnest(t.artists) AS an(artist_name)
LEFT JOIN favorites f ON f.user_id = s.user_id AND f.track_id = s.track_id
GROUP BY s.user_id, an.artist_name
"#;

const MV_ITEM_COOCCURRENCE_DDL: &str = r#"
CREATE MATERIALIZED VIEW mv_item_cooccurrence AS
WITH sess_events AS (
    SELECT DISTINCT
           e.user_id,
           e.track_id,
           floor(extract(epoch FROM COALESCE(e.occurred_at, e.received_at)) / 1800.0)::bigint AS win
    FROM events e
    WHERE e.track_id IS NOT NULL
      AND e.type IN ('play', 'complete', 'repeat', 'like')
      AND COALESCE(e.occurred_at, e.received_at) > NOW() - INTERVAL '180 days'
      AND NOT EXISTS (
          SELECT 1 FROM events sk
          WHERE sk.user_id = e.user_id
            AND sk.track_id = e.track_id
            AND sk.playback_id IS NOT NULL
            AND sk.playback_id = e.playback_id
            AND sk.type = 'skip'
            AND (sk.payload->>'listenedMs') ~ '^\d+$'
            AND (sk.payload->>'listenedMs')::bigint < 20000
      )
),
pairs AS (
    SELECT a.track_id AS track_a, b.track_id AS track_b, (COUNT(*) * 2.0)::double precision AS w
    FROM playlist_tracks a
    JOIN playlist_tracks b ON a.playlist_id = b.playlist_id AND a.track_id < b.track_id
    GROUP BY a.track_id, b.track_id
    UNION ALL
    SELECT a.track_id AS track_a, b.track_id AS track_b, COUNT(*)::double precision AS w
    FROM sess_events a
    JOIN sess_events b ON a.user_id = b.user_id AND a.win = b.win AND a.track_id < b.track_id
    GROUP BY a.track_id, b.track_id
)
SELECT track_a, track_b, SUM(w) AS weight
FROM pairs
GROUP BY track_a, track_b
"#;

const REPLACEMENT_V3_DDL: &[&str] = &[
    "ALTER TABLE replacement_candidates DROP CONSTRAINT IF EXISTS replacement_candidates_lossless_verdict_check",
    "ALTER TABLE replacement_candidates ADD CONSTRAINT replacement_candidates_lossless_verdict_check CHECK (lossless_verdict IN ('verified_clean','suspect_lossy_source','invalid','not_lossless','noise_fake')) NOT VALID",
    "ALTER TABLE replacement_pairs DROP CONSTRAINT IF EXISTS replacement_pairs_pass_check",
    "ALTER TABLE replacement_pairs ADD CONSTRAINT replacement_pairs_pass_check CHECK (pass IN ('A','B','Q','V','ENC')) NOT VALID",
    "ALTER TABLE replacement_decisions DROP CONSTRAINT IF EXISTS replacement_decisions_stage_check",
    "ALTER TABLE replacement_decisions ADD CONSTRAINT replacement_decisions_stage_check CHECK (stage IN ('A','B','C1','arbitration','Q','V','embedding')) NOT VALID",
];

/// Apply `schema.sql` and all idempotent/one-shot migrations under `pg_advisory_lock(748210033)`.
pub async fn apply_schema(pool: &PgPool) -> Result<(), DbError> {
    let mut lock_conn = pool.acquire().await?;
    let prev_timeout: String = sqlx::query_scalar("SHOW statement_timeout")
        .fetch_one(&mut *lock_conn)
        .await
        .unwrap_or_else(|_| "15000ms".to_owned());

    sqlx::query("SELECT set_config('statement_timeout', '180000ms', false)")
        .execute(&mut *lock_conn)
        .await?;
    sqlx::query("SELECT pg_advisory_lock($1)")
        .bind(SCHEMA_ADVISORY_LOCK_KEY)
        .execute(&mut *lock_conn)
        .await?;

    let result = apply_schema_ddl(&mut lock_conn).await;

    let _ = sqlx::query("SELECT pg_advisory_unlock($1)")
        .bind(SCHEMA_ADVISORY_LOCK_KEY)
        .execute(&mut *lock_conn)
        .await;
    let _ = sqlx::query("SELECT set_config('statement_timeout', $1, false)")
        .bind(&prev_timeout)
        .execute(&mut *lock_conn)
        .await;

    result
}

async fn apply_schema_ddl(conn: &mut PgConnection) -> Result<(), DbError> {
    // 1. Drop stale pre-v2 materialized views if present.
    let mut tx = conn.begin().await?;
    tx.execute(sqlx::raw_sql(DROP_STALE_MV_V1_DDL)).await?;
    tx.commit().await?;

    // 2. Execute schema.sql statements inside one transaction (same contract as Python db.py).
    let mut tx = conn.begin().await?;
    for stmt in SCHEMA_SQL.split(';') {
        let trimmed = stmt.trim();
        if trimmed.is_empty() {
            continue;
        }
        tx.execute(sqlx::raw_sql(AssertSqlSafe(trimmed))).await?;
    }
    tx.commit().await?;

    // 3. Inline idempotent DDL statements.
    for stmt in INLINE_MIGRATIONS {
        if let Err(err) = conn.execute(sqlx::raw_sql(AssertSqlSafe(*stmt))).await {
            tracing::debug!(statement = stmt, %err, "inline migration skipped or already applied");
        }
    }

    // 4. One-shot guarded migrations via `schema_flags`.
    run_once(conn, "norm_parity_v1", &[NORM_REBUILD_DDL]).await;
    run_once(
        conn,
        "rec_mv_v2",
        &[
            "DROP MATERIALIZED VIEW IF EXISTS mv_user_artist_stats",
            "DROP MATERIALIZED VIEW IF EXISTS mv_user_track_stats",
            "DROP MATERIALIZED VIEW IF EXISTS mv_item_cooccurrence",
            MV_USER_TRACK_STATS_DDL,
            "CREATE UNIQUE INDEX mv_user_track_stats_pk ON mv_user_track_stats (user_id, track_id)",
            MV_USER_ARTIST_STATS_DDL,
            "CREATE UNIQUE INDEX mv_user_artist_stats_pk ON mv_user_artist_stats (user_id, artist_name)",
            MV_ITEM_COOCCURRENCE_DDL,
            "CREATE UNIQUE INDEX mv_item_cooccurrence_pk ON mv_item_cooccurrence (track_a, track_b)",
        ],
    )
    .await;
    run_once(
        conn,
        "rec_mv_v3",
        &[
            "DROP MATERIALIZED VIEW IF EXISTS mv_user_artist_stats",
            "DROP MATERIALIZED VIEW IF EXISTS mv_user_track_stats",
            MV_USER_TRACK_STATS_DDL,
            "CREATE UNIQUE INDEX mv_user_track_stats_pk ON mv_user_track_stats (user_id, track_id)",
            MV_USER_ARTIST_STATS_DDL,
            "CREATE UNIQUE INDEX mv_user_artist_stats_pk ON mv_user_artist_stats (user_id, artist_name)",
        ],
    )
    .await;
    run_once(conn, "replacement_v3_checks_v1", REPLACEMENT_V3_DDL).await;

    Ok(())
}

async fn run_once(conn: &mut PgConnection, flag: &str, stmts: &[&str]) {
    let res: Result<(), sqlx::Error> = run_once_inner(conn, flag, stmts).await;
    if let Err(err) = res {
        tracing::warn!(flag, %err, "one-shot migration skipped or failed");
    }
}

async fn run_once_inner(
    conn: &mut PgConnection,
    flag: &str,
    stmts: &[&str],
) -> Result<(), sqlx::Error> {
    let mut tx = conn.begin().await?;
    let done: Option<i32> = sqlx::query_scalar("SELECT 1 FROM schema_flags WHERE key = $1")
        .bind(flag)
        .fetch_optional(&mut *tx)
        .await?;
    if done.is_some() {
        tx.commit().await?;
        return Ok(());
    }
    for stmt in stmts {
        tx.execute(sqlx::raw_sql(AssertSqlSafe(*stmt))).await?;
    }
    sqlx::query("INSERT INTO schema_flags (key) VALUES ($1)")
        .bind(flag)
        .execute(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(())
}
