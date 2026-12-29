//! Live Postgres integration tests against isolated `kwhale_test` (NEVER prod `kwhale`).

use std::env;

use kwhale_core::config::normalize_database_url;
use kwhale_core::normalize::compact_artist_key;
use kwhale_db::{Vector, apply_schema, assert_test_db_url, connect_pool, sqlx};
use url::Url;

const DEFAULT_TEST_URL: &str = "postgresql://kwhale:kwhale_v3_pg@localhost:5433/kwhale_test";

async fn prepare_clean_test_db() -> String {
    let raw = env::var("KWHALE_TEST_DATABASE_URL").unwrap_or_else(|_| DEFAULT_TEST_URL.to_owned());
    let allow_prod = env::var("ALLOW_PROD_DB_TESTS").as_deref() == Ok("1");
    let db_name = assert_test_db_url(&raw, allow_prod).expect("refusing unsafe test DB");
    let norm = normalize_database_url(&raw);

    if db_name == "kwhale_test" {
        let mut parsed = Url::parse(&norm).expect("parse test DB url");
        parsed.set_path("/postgres");
        let maint = connect_pool(parsed.as_str(), 1, 10_000)
            .await
            .expect("connect to postgres maint DB");
        sqlx::query(r#"DROP DATABASE IF EXISTS "kwhale_test" WITH (FORCE)"#)
            .execute(&maint)
            .await
            .expect("drop scratch kwhale_test");
        sqlx::query(r#"CREATE DATABASE "kwhale_test""#)
            .execute(&maint)
            .await
            .expect("create scratch kwhale_test");
        maint.close().await;
    }

    norm
}

#[tokio::test]
async fn schema_bootstrap_is_idempotent_pgvector_works_and_artist_norm_matches_sql() {
    let url = prepare_clean_test_db().await;
    let pool = connect_pool(&url, 4, 15_000)
        .await
        .expect("connect kwhale_test");

    // Apply twice to prove idempotency.
    apply_schema(&pool).await.expect("first apply_schema");
    apply_schema(&pool).await.expect("second apply_schema");

    // Verify 53 tables (52 from schema.sql + schema_flags).
    let table_count: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'public' AND table_type = 'BASE TABLE'",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(
        table_count >= 53,
        "expected >= 53 base tables, found {table_count}"
    );

    // Verify extensions.
    let exts: Vec<String> = sqlx::query_scalar("SELECT extname FROM pg_extension ORDER BY extname")
        .fetch_all(&pool)
        .await
        .unwrap();
    for needed in ["pg_trgm", "unaccent", "vector"] {
        assert!(
            exts.iter().any(|e| e == needed),
            "missing extension {needed}: {exts:?}"
        );
    }

    // Verify 5 custom SQL functions.
    let funcs: Vec<String> = sqlx::query_scalar(
        "SELECT proname FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace WHERE n.nspname = 'public' AND proname IN ('artist_norm','artist_tokens','artist_matches','artists_text_imm','artist_norm_imm')",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        funcs.len(),
        5,
        "expected 5 custom SQL functions, got {funcs:?}"
    );

    // Verify 2 stored generated columns on tracks.
    let gen_cols: Vec<String> = sqlx::query_scalar(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' AND table_name = 'tracks' AND is_generated = 'ALWAYS' ORDER BY column_name",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(gen_cols, vec!["artists_norm", "artists_text"]);

    // Verify pgvector roundtrip via sqlx 0.9 coherence on both track_emb_text (1024) and track_emb_audio (512).
    let track_id: i64 = sqlx::query_scalar(
        "INSERT INTO tracks (title, artists, last_seen_at) VALUES ('Vec Track', ARRAY['Тёмный Принц'], NOW()) RETURNING id",
    )
    .fetch_one(&pool)
    .await
    .unwrap();

    let mut text_vec = vec![0.0_f32; 1024];
    text_vec[0] = 0.75;
    text_vec[1023] = -0.25;
    sqlx::query(
        "INSERT INTO track_emb_text (track_id, model_version, vec) VALUES ($1, 'giga-v2-rich', $2)",
    )
    .bind(track_id)
    .bind(Vector::from(text_vec.clone()))
    .execute(&pool)
    .await
    .unwrap();
    let got_text: Vector = sqlx::query_scalar("SELECT vec FROM track_emb_text WHERE track_id = $1")
        .bind(track_id)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(got_text.to_vec(), text_vec);

    let mut audio_vec = vec![0.0_f32; 512];
    audio_vec[0] = 1.0;
    sqlx::query("INSERT INTO track_emb_audio (track_id, model_version, vec) VALUES ($1, 'dsp-zscore-v2', $2)")
        .bind(track_id)
        .bind(Vector::from(audio_vec.clone()))
        .execute(&pool)
        .await
        .unwrap();
    let got_audio: Vector =
        sqlx::query_scalar("SELECT vec FROM track_emb_audio WHERE track_id = $1")
            .bind(track_id)
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(got_audio.to_vec(), audio_vec);

    // SQL normalization parity golden test against `public.artist_norm_imm`.
    let cases = [
        "Тёмный Принц",
        "Мashа Hima",
        "Майор Гром",
        "Beyoncé",
        "100 gecs",
        "MONSTA X",
        "TOMORROW X TOGETHER",
        "Tyler, The Creator",
        "B O X B O X",
        "V $ X V PRiNCE",
        "SALUKI & тёмный принц",
        "Молчат Дома",
        "Oxxxymiron",
        "Скриптонит",
        "Чиж & Co",
        "Lil Nas X",
        "Zемфира",
        "Łódź Øresund Đurić",
        "Кино",
        "МЭЙБИ БЭЙБИ",
        "Валентин Стрыкало",
        "IC3PEAK",
    ];
    for input in cases {
        let sql_norm: String = sqlx::query_scalar("SELECT public.artist_norm_imm($1)")
            .bind(input)
            .fetch_one(&pool)
            .await
            .unwrap();
        let rs_norm = compact_artist_key(input);
        assert_eq!(
            rs_norm, sql_norm,
            "SQL artist_norm_imm mismatch for {input:?}: rust={rs_norm:?} sql={sql_norm:?}"
        );
    }

    pool.close().await;
}
