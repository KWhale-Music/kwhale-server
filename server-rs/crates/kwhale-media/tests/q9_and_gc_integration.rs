//! Live Postgres integration tests for Q9 ISRC/feat synthesis, `repair`, and GC safety.
//! Strictly guarded to refuse the live `kwhale` production database.

use std::collections::BTreeMap;
use std::fs;

use kwhale_connectors::TrackMeta;
use kwhale_core::config::Settings;
use kwhale_db::{apply_schema, assert_test_db_url, connect_pool};
use kwhale_media::gc::run_gc;
use kwhale_media::repair::run_repair;
use kwhale_media::upsert::upsert_track_metas;
use sqlx::Row as _;

#[tokio::test]
async fn q9_isrc_feat_repair_and_gc_permanent_upload_protection() {
    let db_url = std::env::var("KWHALE_TEST_DATABASE_URL").unwrap_or_else(|_| {
        "postgresql://kwhale:kwhale_v3_pg@localhost:5433/kwhale_test".to_owned()
    });
    let allow_prod = std::env::var("ALLOW_PROD_DB_TESTS").as_deref() == Ok("1");
    assert_test_db_url(&db_url, allow_prod).expect("must target kwhale_test");

    let pool = connect_pool(&db_url, 4, 15_000).await.expect("connect");
    apply_schema(&pool).await.expect("apply_schema");

    // 1. Test Q9 multi-source upsert of «Серотонин в трехлитровых банках» + preview guard.
    let uniq = uuid::Uuid::new_v4().simple().to_string();
    let isrc = format!("RU{}01", uniq[..6].to_ascii_uppercase());
    let m1 = TrackMeta {
        connector: "icm".to_owned(),
        external_id: format!("icm-{uniq}"),
        title: "Серотонин в трехлитровых банках (feat. Друг)".to_owned(),
        artists: vec!["АртистТест".to_owned()],
        duration_sec: Some(196),
        isrc: None,
        quality_tier: 65,
        ..Default::default()
    };
    let m2 = TrackMeta {
        connector: "yandex".to_owned(),
        external_id: format!("ya-{uniq}"),
        title: "Серотонин в трехлитровых банках".to_owned(),
        artists: vec!["АртистТест".to_owned(), "ГостьТест".to_owned()],
        album: Some("Банки".to_owned()),
        year: Some(2024),
        genre: Some("Инди".to_owned()),
        track_number: Some(3),
        duration_sec: Some(196),
        isrc: Some(isrc.clone()),
        quality_tier: 85,
        ..Default::default()
    };
    let ids = upsert_track_metas(&pool, vec![m1, m2])
        .await
        .expect("upsert");
    assert_eq!(ids.len(), 1, "should collapse into a single track ID");
    let synth_tid = ids[0];

    let row = sqlx::query(
        "SELECT artists, album, year, genre, track_number, isrc FROM tracks WHERE id = $1",
    )
    .bind(synth_tid)
    .fetch_one(&pool)
    .await
    .unwrap();
    let artists: Vec<String> = row.try_get("artists").unwrap();
    assert!(artists.contains(&"АртистТест".to_owned()));
    assert!(artists.contains(&"Друг".to_owned()));
    assert!(artists.contains(&"ГостьТест".to_owned()));
    assert_eq!(
        row.try_get::<Option<String>, _>("album")
            .unwrap()
            .as_deref(),
        Some("Банки")
    );
    assert_eq!(row.try_get::<Option<i32>, _>("year").unwrap(), Some(2024));
    assert_eq!(
        row.try_get::<Option<String>, _>("genre")
            .unwrap()
            .as_deref(),
        Some("Инди")
    );
    assert_eq!(
        row.try_get::<Option<String>, _>("isrc").unwrap().as_deref(),
        Some(isrc.as_str())
    );

    // 2. Seed duplicate tracks sharing an ISRC via track_source_metadata (simulating legacy prod dup),
    //    plus a user favorite & playlist reference on the duplicate, and a 30s preview outlier.
    let dup_isrc = format!("RU{}99", uniq[..6].to_ascii_uppercase());
    let uid: i32 = sqlx::query_scalar(
        "INSERT INTO users (username, password_hash, email, display_name, role) VALUES ($1, 'scrypt$dummy', $2, 'Q9', 'user') RETURNING id",
    )
    .bind(format!("q9_{}", &uniq[..8]))
    .bind(format!("q9_{}@test.local", &uniq[..8]))
    .fetch_one(&pool)
    .await
    .unwrap();

    let keeper_id: i64 = sqlx::query_scalar(
        "INSERT INTO tracks (title, artists, duration_sec, isrc, last_seen_at) VALUES ('Q9 Keeper (feat. Second)', ARRAY['MainArt'], 200, $1, NOW()) RETURNING id",
    )
    .bind(&dup_isrc)
    .fetch_one(&pool)
    .await
    .unwrap();
    let dup_id: i64 = sqlx::query_scalar(
        "INSERT INTO tracks (title, artists, album, year, duration_sec, isrc, last_seen_at) VALUES ('Q9 Dup', ARRAY['MainArt', 'Third'], 'Recovered Album', 2023, 200, NULL, NOW()) RETURNING id",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO track_source_metadata (track_id, connector, external_id, title, artists, album, year, isrc, duration_sec, quality_tier) VALUES ($1, 'qobuz', $2, 'Q9 Dup', ARRAY['MainArt', 'Third'], 'Recovered Album', 2023, $3, 200, 85)",
    )
    .bind(dup_id)
    .bind(format!("qb-{uniq}"))
    .bind(&dup_isrc)
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query("INSERT INTO favorites (user_id, track_id) VALUES ($1, $2)")
        .bind(uid)
        .bind(dup_id)
        .execute(&pool)
        .await
        .unwrap();

    let preview_id: i64 = sqlx::query_scalar(
        "INSERT INTO tracks (title, artists, duration_sec, last_seen_at) VALUES ('Q9 Preview', ARRAY['MainArt'], 30, NOW()) RETURNING id",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO track_source_metadata (track_id, connector, external_id, isrc, duration_sec, quality_tier) VALUES ($1, 'deezer', $2, $3, 30, 50)",
    )
    .bind(preview_id)
    .bind(format!("dz-prev-{uniq}"))
    .bind(&dup_isrc)
    .execute(&pool)
    .await
    .unwrap();

    // Dry-run must NOT mutate rows!
    let dry = run_repair(&pool, true, true, true)
        .await
        .expect("dry repair");
    assert!(dry.isrc_groups_found >= 1);
    assert!(dry.tracks_merged >= 1);
    assert!(
        sqlx::query("SELECT id FROM tracks WHERE id = $1")
            .bind(dup_id)
            .fetch_optional(&pool)
            .await
            .unwrap()
            .is_some(),
        "dry-run must keep duplicate track"
    );

    // Real repair merges the pair (keeping the row with favorite+source), preserves favorite,
    // keeps 30s preview separate, and synthesizes ALL artists (incl. feat.) + album + year + isrc!
    let real = run_repair(&pool, true, true, false)
        .await
        .expect("real repair");
    println!("REPAIR_REPORT={}", serde_json::to_string(&real).unwrap());
    assert!(real.tracks_merged >= 1);
    let keeper_exists = sqlx::query("SELECT id FROM tracks WHERE id = $1")
        .bind(keeper_id)
        .fetch_optional(&pool)
        .await
        .unwrap()
        .is_some();
    let dup_exists = sqlx::query("SELECT id FROM tracks WHERE id = $1")
        .bind(dup_id)
        .fetch_optional(&pool)
        .await
        .unwrap()
        .is_some();
    assert!(
        keeper_exists ^ dup_exists,
        "exactly one of keeper_id/dup_id must survive after merge (keeper={keeper_exists}, dup={dup_exists})"
    );
    let survivor_id = if keeper_exists { keeper_id } else { dup_id };
    assert!(
        sqlx::query("SELECT id FROM tracks WHERE id = $1")
            .bind(preview_id)
            .fetch_optional(&pool)
            .await
            .unwrap()
            .is_some(),
        "30s preview must NOT be merged into 200s full track"
    );
    assert!(
        sqlx::query("SELECT 1 FROM favorites WHERE user_id = $1 AND track_id = $2")
            .bind(uid)
            .bind(survivor_id)
            .fetch_optional(&pool)
            .await
            .unwrap()
            .is_some(),
        "favorite must remain attached to survivor"
    );
    let enriched_row = sqlx::query("SELECT artists, album, year, isrc FROM tracks WHERE id = $1")
        .bind(survivor_id)
        .fetch_one(&pool)
        .await
        .unwrap();
    let e_artists: Vec<String> = enriched_row.try_get("artists").unwrap();
    assert!(e_artists.contains(&"MainArt".to_owned()));
    assert!(
        e_artists.contains(&"Second".to_owned()),
        "expected feat. Second in {e_artists:?}"
    );
    assert!(
        e_artists.contains(&"Third".to_owned()),
        "expected Third in {e_artists:?}"
    );
    assert_eq!(
        enriched_row
            .try_get::<Option<String>, _>("album")
            .unwrap()
            .as_deref(),
        Some("Recovered Album")
    );
    assert_eq!(
        enriched_row.try_get::<Option<i32>, _>("year").unwrap(),
        Some(2023)
    );
    assert_eq!(
        enriched_row
            .try_get::<Option<String>, _>("isrc")
            .unwrap()
            .as_deref(),
        Some(dup_isrc.as_str())
    );

    // 3. GC must delete expired non-permanent local file while preserving `permanent = TRUE` uploads!
    let tmp_dir = std::env::temp_dir().join(format!("kwhale-gc-test-{uniq}"));
    fs::create_dir_all(&tmp_dir).unwrap();
    let perm_file = tmp_dir.join("perm.mp3");
    let temp_file = tmp_dir.join("temp.mp3");
    fs::write(&perm_file, b"perm-audio").unwrap();
    fs::write(&temp_file, b"temp-audio").unwrap();

    let perm_tid: i64 = sqlx::query_scalar(
        "INSERT INTO tracks (title, artists, last_seen_at) VALUES ('Perm Upload', ARRAY['Up'], NOW() - INTERVAL '60 days') RETURNING id",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO track_sources (track_id, connector, external_id, quality_tier, file_path, available, permanent, pending_delete_since) VALUES ($1, 'local', $2, 100, $3, TRUE, TRUE, NOW() - INTERVAL '60 days')",
    )
    .bind(perm_tid)
    .bind(format!("local::perm-{uniq}"))
    .bind(perm_file.to_string_lossy().into_owned())
    .execute(&pool)
    .await
    .unwrap();

    let temp_tid: i64 = sqlx::query_scalar(
        "INSERT INTO tracks (title, artists, last_seen_at) VALUES ('Temp Cached', ARRAY['Tmp'], NOW() - INTERVAL '60 days') RETURNING id",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO track_sources (track_id, connector, external_id, quality_tier, file_path, available, permanent, pending_delete_since) VALUES ($1, 'local', $2, 100, $3, TRUE, FALSE, NOW() - INTERVAL '60 days')",
    )
    .bind(temp_tid)
    .bind(format!("local::temp-{uniq}"))
    .bind(temp_file.to_string_lossy().into_owned())
    .execute(&pool)
    .await
    .unwrap();

    let cfg = Settings::from_lookup(
        |k| match k {
            "MUSIC_DIR" => Some(tmp_dir.to_string_lossy().into_owned()),
            "UNLIKE_GRACE_DAYS" => Some("14".to_owned()),
            "EPHEMERAL_TTL_DAYS" => Some("14".to_owned()),
            _ => None,
        },
        &BTreeMap::new(),
    )
    .unwrap();

    let gc_stats = run_gc(&pool, &cfg).await.expect("run_gc");
    println!("GC_STATS={}", serde_json::to_string(&gc_stats).unwrap());
    assert!(
        perm_file.is_file(),
        "permanent upload must NOT be deleted by GC"
    );
    assert!(
        !temp_file.is_file(),
        "expired non-permanent file must be deleted by GC"
    );

    // Cleanup test rows & temp dir
    for tid in [synth_tid, keeper_id, preview_id, perm_tid, temp_tid] {
        let _ = sqlx::query("DELETE FROM tracks WHERE id = $1")
            .bind(tid)
            .execute(&pool)
            .await;
    }
    let _ = sqlx::query("DELETE FROM users WHERE id = $1")
        .bind(uid)
        .execute(&pool)
        .await;
    let _ = fs::remove_dir_all(&tmp_dir);
    pool.close().await;
}
