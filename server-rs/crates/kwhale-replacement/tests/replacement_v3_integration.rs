//! Isolated `kwhale_test` integration tests for replacement v3 orchestration,
//! night scheduler, worker recovery, strict per-adapter routing, and apply/rollback.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Instant;

use async_trait::async_trait;
use chrono::Utc;
use kwhale_core::config::Settings;
use kwhale_core::identity::identity_hash;
use kwhale_db::{PgPool, apply_schema, assert_test_db_url, connect_pool};
use kwhale_media::library;
use kwhale_media::lossless::LosslessAnalysis;
use kwhale_replacement::connectors_v3::{
    DownloadOutcome, SearchOutcome, SourceAdapter, SourceHealth,
};
use kwhale_replacement::engine_v3::{
    EvalCallback, LosslessAnalyzerFn, StopRuleFn, V3Context, apply_candidate_v3, execute_pool_phase,
};
use kwhale_replacement::media_utils::ProbeInfo;
use kwhale_replacement::night;
use kwhale_replacement::verifier::EmbeddingStore;
use kwhale_replacement::worker::{claim_next_job, recover_interrupted_jobs};
use serde_json::{Value, json};
use sqlx::Row as _;
use tokio::sync::{Mutex, Semaphore};

fn test_db_url() -> String {
    let url = std::env::var("KWHALE_TEST_DATABASE_URL").unwrap_or_else(|_| {
        "postgresql://kwhale:kwhale_v3_pg@localhost:5433/kwhale_test".to_owned()
    });
    assert_test_db_url(&url, false).expect("refusing unsafe test DB URL");
    url
}

fn test_settings(root: &Path) -> Settings {
    let mut env = BTreeMap::new();
    env.insert("DATABASE_URL".to_owned(), test_db_url());
    env.insert(
        "JWT_SECRET".to_owned(),
        "test-secret-stage4b-0123456789abcdef".to_owned(),
    );
    env.insert(
        "MUSIC_DIR".to_owned(),
        root.join("music").to_string_lossy().into_owned(),
    );
    env.insert(
        "DATA_DIR".to_owned(),
        root.join("data").to_string_lossy().into_owned(),
    );
    env.insert(
        "UNCENSORED_STAGING_DIR".to_owned(),
        root.join("staging").to_string_lossy().into_owned(),
    );
    env.insert(
        "REPLACEMENT_CACHE_DIR".to_owned(),
        root.join("cache").to_string_lossy().into_owned(),
    );
    Settings::from_lookup(|k| env.get(k).cloned(), &env).expect("build test settings")
}

async fn setup_pool() -> PgPool {
    let url = test_db_url();
    let pool = connect_pool(&url, 4, 30_000)
        .await
        .expect("connect kwhale_test");
    apply_schema(&pool).await.expect("apply schema");
    pool
}

fn write_wav_mono(path: &Path, seconds: f64, freq_hz: f64) {
    let sr = 16_000u32;
    let n = (sr as f64 * seconds) as usize;
    let data_len = (n * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 2).to_le_bytes());
    buf.extend_from_slice(&2_u16.to_le_bytes());
    buf.extend_from_slice(&16_u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..n {
        let s = (0.25
            * (2.0 * std::f64::consts::PI * freq_hz * i as f64 / sr as f64).sin()
            * 32767.0) as i16;
        buf.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, buf).expect("write wav");
}

async fn mk_track(pool: &PgPool, title: &str, artists: &[&str], dur: i32) -> i64 {
    let a: Vec<String> = artists.iter().map(|s| (*s).to_owned()).collect();
    sqlx::query_scalar::<_, i64>(
        "INSERT INTO tracks (title, artists, duration_sec, last_seen_at) VALUES ($1, $2, $3, NOW()) RETURNING id",
    )
    .bind(title)
    .bind(&a)
    .bind(dur)
    .fetch_one(pool)
    .await
    .expect("insert track")
}

async fn del_tracks(pool: &PgPool, ids: &[i64]) {
    for &id in ids {
        let _ = sqlx::query("DELETE FROM tracks WHERE id = $1")
            .bind(id)
            .execute(pool)
            .await;
    }
}

#[tokio::test]
async fn schema_upgrades_legacy_checks_and_supports_noise_fake_enc_embedding() {
    let pool = setup_pool().await;
    sqlx::query("ALTER TABLE replacement_candidates DROP CONSTRAINT IF EXISTS replacement_candidates_lossless_verdict_check")
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query(
        "ALTER TABLE replacement_candidates ADD CONSTRAINT replacement_candidates_lossless_verdict_check \
         CHECK (lossless_verdict IN ('verified_clean','suspect_lossy_source','invalid','not_lossless'))",
    )
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query("DELETE FROM schema_flags WHERE key = 'replacement_v3_checks_v1'")
        .execute(&pool)
        .await
        .unwrap();
    apply_schema(&pool).await.unwrap();
    apply_schema(&pool).await.unwrap();

    let tid = mk_track(&pool, "Chk4B", &["A"], 100).await;
    let jid: i64 = sqlx::query_scalar(
        "INSERT INTO replacement_jobs (track_id, kind, state) VALUES ($1, 'censored', 'queued') RETURNING id",
    )
    .bind(tid)
    .fetch_one(&pool)
    .await
    .unwrap();
    let cid: i64 = sqlx::query_scalar(
        "INSERT INTO replacement_candidates (job_id, source, external_ref, lossless_verdict) \
         VALUES ($1, 'vk', 'c1', 'noise_fake') RETURNING id",
    )
    .bind(jid)
    .fetch_one(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO replacement_pairs (job_id, candidate_id, pass, v1_sha, cand_sha, analysis_status) \
         VALUES ($1, $2, 'ENC', 'v', 'c', 'ok')",
    )
    .bind(jid)
    .bind(cid)
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO replacement_decisions (job_id, stage, verdict) VALUES ($1, 'embedding', 'ok')",
    )
    .bind(jid)
    .execute(&pool)
    .await
    .unwrap();
    assert!(cid > 0);
    del_tracks(&pool, &[tid]).await;
    pool.close().await;
}

#[tokio::test]
async fn nightly_quality_enqueue_limits_priorities_and_cooldowns() {
    let pool = setup_pool().await;
    let tmp = std::env::temp_dir().join(format!("kwhale_night_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut settings = test_settings(&tmp);
    settings.replacement_night_enabled = true;
    settings.replacement_night_start_hour = 2;
    settings.replacement_night_end_hour = 7;
    settings.replacement_night_utc_offset_hours = 3.0;
    settings.replacement_quality_night_limit = 3;
    settings.replacement_mode = "shadow".to_owned();

    // Ensure clean slate for replacement_jobs from any earlier test
    let _ = sqlx::query("DELETE FROM replacement_jobs")
        .execute(&pool)
        .await;
    let _ = sqlx::query("DELETE FROM track_quality")
        .execute(&pool)
        .await;

    let t1 = mk_track(&pool, "QS T1 tier1", &["F3"], 180).await;
    let t2 = mk_track(&pool, "QS T2 tier2", &["F3"], 180).await;
    let t3 = mk_track(&pool, "QS T3 tier4", &["F3"], 180).await;
    let t4 = mk_track(&pool, "QS T4 tier5", &["F3"], 180).await;
    let t5 = mk_track(&pool, "QS T5 tier6", &["F3"], 180).await;
    let t6 = mk_track(&pool, "QS T6 recent not_found", &["F3"], 180).await;
    let t7 = mk_track(&pool, "QS T7 has review job", &["F3"], 180).await;
    let t_ids = [t1, t2, t3, t4, t5, t6, t7];

    for (tid, tier) in [
        (t1, 1i16),
        (t2, 2),
        (t3, 4),
        (t4, 5),
        (t5, 6),
        (t6, 2),
        (t7, 1),
    ] {
        let fp = format!("/tmp/qs_rs_test_{tid}.mp3");
        sqlx::query(
            "INSERT INTO track_quality (track_id, file_path, tier, codec, lossless, measured_at) \
             VALUES ($1, $2, $3, 'mp3', FALSE, NOW())",
        )
        .bind(tid)
        .bind(&fp)
        .bind(tier)
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO track_sources (track_id, connector, external_id, file_path, available) \
             VALUES ($1, 'local', $2, $3, TRUE)",
        )
        .bind(tid)
        .bind(format!("ext-{tid}"))
        .bind(&fp)
        .execute(&pool)
        .await
        .unwrap();
    }
    let night_now = Utc::now()
        .date_naive()
        .and_hms_opt(23, 10, 0)
        .unwrap()
        .and_utc();
    let t6_ts = night_now - chrono::TimeDelta::days(5);
    sqlx::query(
        "INSERT INTO replacement_jobs (track_id, kind, state, created_at, finished_at) \
         VALUES ($1, 'quality_scan', 'not_found', $2, $2)",
    )
    .bind(t6)
    .bind(t6_ts)
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO replacement_jobs (track_id, kind, state) VALUES ($1, 'censored', 'review')",
    )
    .bind(t7)
    .execute(&pool)
    .await
    .unwrap();

    let r1 = night::enqueue_nightly_quality_jobs(&pool, &settings, Some(night_now), None)
        .await
        .unwrap();
    assert_eq!(r1.enqueued, 3, "{r1:?}");
    assert!(r1.shadow);

    let rows = sqlx::query(
        "SELECT track_id, priority, shadow FROM replacement_jobs WHERE kind = 'quality_scan' AND state = 'queued' AND track_id = ANY($1)",
    )
    .bind(&t_ids[..])
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(rows.len(), 3);
    let sel_ids: HashSet<i64> = rows
        .iter()
        .map(|r| r.try_get("track_id").unwrap())
        .collect();
    assert!(!sel_ids.contains(&t5));
    assert!(!sel_ids.contains(&t6));
    assert!(!sel_ids.contains(&t7));
    assert!(sel_ids.contains(&t1) && sel_ids.contains(&t2));
    for r in rows {
        assert_eq!(r.try_get::<i32, _>("priority").unwrap(), 50);
        assert!(r.try_get::<bool, _>("shadow").unwrap());
    }

    let r2 = night::enqueue_nightly_quality_jobs(&pool, &settings, Some(night_now), None)
        .await
        .unwrap();
    assert_eq!(r2.enqueued, 0);
    assert_eq!(r2.reason, "nightly_limit_reached");

    sqlx::query(
        "INSERT INTO replacement_jobs (track_id, kind, state, priority, run_after) \
         VALUES ($1, 'bad_quality', 'queued', 10, NOW())",
    )
    .bind(t5)
    .execute(&pool)
    .await
    .unwrap();
    let r3 = night::enqueue_nightly_quality_jobs(&pool, &settings, Some(night_now), None)
        .await
        .unwrap();
    assert_eq!(r3.reason, "user_queue_busy");
    assert_eq!(r3.enqueued, 0);

    assert!(claim_next_job(&pool, false, true).await.unwrap().is_none());
    let j_no_qs = claim_next_job(&pool, true, false).await.unwrap();
    assert!(j_no_qs.is_none_or(|j| j.kind != "quality_scan"));

    sqlx::query(
        "INSERT INTO replacement_jobs (track_id, kind, state, priority, run_after) \
         VALUES ($1, 'censored', 'applying', 10, NOW())",
    )
    .bind(t5)
    .execute(&pool)
    .await
    .unwrap();
    let j_app = claim_next_job(&pool, false, false).await.unwrap().unwrap();
    assert_eq!(j_app.state, "applying");

    del_tracks(&pool, &t_ids).await;
    let _ = std::fs::remove_dir_all(&tmp);
    pool.close().await;
}

#[tokio::test]
async fn worker_recovers_interrupted_jobs_but_keeps_applying() {
    let pool = setup_pool().await;
    let tid = mk_track(&pool, "Recover Rs Track", &["Art"], 180).await;
    sqlx::query(
        "INSERT INTO replacement_jobs (track_id, kind, state, started_at) VALUES \
         ($1, 'censored', 'ml_processing', NOW()), \
         ($1, 'wrong_version', 'downloading', NOW()), \
         ($1, 'bad_quality', 'applying', NOW())",
    )
    .bind(tid)
    .execute(&pool)
    .await
    .unwrap();

    let n = recover_interrupted_jobs(&pool, None).await.unwrap();
    assert!(n >= 2);
    let rows = sqlx::query(
        "SELECT kind, state, started_at IS NULL AS started_null, metrics->'recovery'->>'prev_state' AS prev \
         FROM replacement_jobs WHERE track_id = $1 ORDER BY kind",
    )
    .bind(tid)
    .fetch_all(&pool)
    .await
    .unwrap();
    let by_kind: HashMap<String, (String, bool, Option<String>)> = rows
        .into_iter()
        .map(|r| {
            (
                r.try_get("kind").unwrap(),
                (
                    r.try_get("state").unwrap(),
                    r.try_get("started_null").unwrap(),
                    r.try_get("prev").ok().flatten(),
                ),
            )
        })
        .collect();
    assert_eq!(by_kind["censored"].0, "queued");
    assert!(by_kind["censored"].1);
    assert_eq!(by_kind["censored"].2.as_deref(), Some("ml_processing"));
    assert_eq!(by_kind["wrong_version"].0, "queued");
    assert_eq!(by_kind["bad_quality"].0, "applying");

    del_tracks(&pool, &[tid]).await;
    pool.close().await;
}

#[tokio::test]
async fn execute_pool_phase_routes_downloads_strictly_to_matching_adapter() {
    struct FakeAdapter {
        name: String,
        kind: String,
        items: Vec<Value>,
        files: HashMap<String, PathBuf>,
        seen: Arc<StdMutex<Vec<String>>>,
    }
    #[async_trait]
    impl SourceAdapter for FakeAdapter {
        fn name(&self) -> &str {
            &self.name
        }
        fn kind(&self) -> &str {
            &self.kind
        }
        async fn health(&self) -> SourceHealth {
            SourceHealth {
                status: "ok".to_owned(),
                logged_in: true,
                latency_ms: 1,
                ..SourceHealth::default()
            }
        }
        async fn search(&self, _query: &str, _limit: usize) -> SearchOutcome {
            SearchOutcome {
                status: "ok".to_owned(),
                raw_count: self.items.len(),
                items: self.items.clone(),
                complete: true,
                elapsed_s: 0.01,
                error: None,
            }
        }
        async fn download(
            &self,
            cand: &Value,
            _dest_dir: &Path,
            _budget_s: f64,
        ) -> DownloadOutcome {
            let src = cand
                .get("source")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            self.seen.lock().unwrap().push(src.clone());
            if src != self.name {
                return DownloadOutcome {
                    status: "failed".to_owned(),
                    error: Some(format!("cross_adapter:{}_got_{src}", self.name)),
                    ..DownloadOutcome::default()
                };
            }
            let p = &self.files[&self.name];
            let eref = cand
                .get("external_ref")
                .and_then(Value::as_str)
                .unwrap_or("");
            DownloadOutcome {
                status: "ok".to_owned(),
                path: Some(p.to_string_lossy().into_owned()),
                sha256: Some(format!("sha-{}-{eref}", self.name)),
                size_bytes: std::fs::metadata(p).unwrap().len(),
                duration_sec: Some(150.0),
                bitrate_kbps: Some(320),
                codec: Some("mp3".to_owned()),
                ext: Some("mp3".to_owned()),
                error: None,
                tried_peers: 1,
                elapsed_s: 0.01,
            }
        }
    }

    let pool = setup_pool().await;
    let tmp = std::env::temp_dir().join(format!("kwhale_route_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp).unwrap();
    let settings = test_settings(&tmp);
    let tid = mk_track(&pool, "Route Rs Test", &["Art"], 150).await;
    let jid: i64 = sqlx::query_scalar(
        "INSERT INTO replacement_jobs (track_id, kind, state) VALUES ($1, 'censored', 'queued') RETURNING id",
    )
    .bind(tid)
    .fetch_one(&pool)
    .await
    .unwrap();

    let v1 = tmp.join("v1.mp3");
    let vk_p = tmp.join("vk.mp3");
    let sc_p = tmp.join("sc.mp3");
    std::fs::write(&v1, b"v1-audio").unwrap();
    std::fs::write(&vk_p, b"vk-audio").unwrap();
    std::fs::write(&sc_p, b"sc-audio").unwrap();
    let files: HashMap<String, PathBuf> =
        [("vk".to_owned(), vk_p), ("soundcloud".to_owned(), sc_p)]
            .into_iter()
            .collect();

    let seen_slsk = Arc::new(StdMutex::new(Vec::new()));
    let seen_vk = Arc::new(StdMutex::new(Vec::new()));
    let seen_sc = Arc::new(StdMutex::new(Vec::new()));

    let adapters: Vec<Arc<dyn SourceAdapter>> = vec![
        Arc::new(FakeAdapter {
            name: "soulseek".to_owned(),
            kind: "p2p".to_owned(),
            items: Vec::new(),
            files: files.clone(),
            seen: Arc::clone(&seen_slsk),
        }),
        Arc::new(FakeAdapter {
            name: "vk".to_owned(),
            kind: "http_stream".to_owned(),
            items: (0..4)
                .map(|i| {
                    json!({
                        "source": "vk",
                        "external_ref": format!("vk-{i}"),
                        "title": "Route Rs Test",
                        "artists": ["Art"],
                        "duration_sec": 150.0,
                        "ext": "mp3",
                        "origin": {},
                    })
                })
                .collect(),
            files: files.clone(),
            seen: Arc::clone(&seen_vk),
        }),
        Arc::new(FakeAdapter {
            name: "soundcloud".to_owned(),
            kind: "http_stream".to_owned(),
            items: (0..4)
                .map(|i| {
                    json!({
                        "source": "soundcloud",
                        "external_ref": format!("sc-{i}"),
                        "title": "Route Rs Test",
                        "artists": ["Art"],
                        "duration_sec": 150.0,
                        "ext": "m4a",
                        "origin": {},
                    })
                })
                .collect(),
            files,
            seen: Arc::clone(&seen_sc),
        }),
    ];

    let fake_analyzer: LosslessAnalyzerFn = Arc::new(|_, _| LosslessAnalysis {
        verdict: "not_lossless".to_owned(),
        codec: Some("mp3".to_owned()),
        bitrate_kbps: Some(320),
        decode_ok: true,
        ..LosslessAnalysis::default()
    });
    let ctx = Arc::new(V3Context {
        pool: pool.clone(),
        settings: settings.clone(),
        job_id: jid,
        batch_no: 0,
        track_id: tid,
        kind: "censored".to_owned(),
        shadow: false,
        v1_path: v1,
        v1_sha: "sha-v1".to_owned(),
        probe_v1: ProbeInfo::default(),
        runner: None,
        store: EmbeddingStore::new(&settings.replacement_cache_dir),
        work_dir: tmp.join("work"),
        staging_dir: tmp.join("stage"),
        used_shas: Mutex::new(HashSet::new()),
        la_cache: Mutex::new(HashMap::new()),
        la_sem: Arc::new(Semaphore::new(1)),
        custom_analyzer: Some(fake_analyzer),
        wv_diverged: Mutex::new(Vec::new()),
        report: Mutex::new(json!({})),
        run_seq: Mutex::new(0),
        t_start: Instant::now(),
    });
    let ref_info = json!({
        "ref_duration_s": 150.0,
        "clean_query": {
            "artist_title_q": "Art Route Rs Test",
            "title_only_q": "Route Rs Test",
            "title": "Route Rs Test",
            "artist": "Art",
        }
    });
    let eval_cb: EvalCallback = Arc::new(|_, _, _, _, _| {
        Box::pin(async {
            json!({
                "passed": false,
                "label": "same_censored",
                "reasons": ["test"],
                "already_recorded": false,
            })
        })
    });
    let stop_cb: StopRuleFn = Arc::new(|_| false);

    let res = execute_pool_phase(
        ctx,
        "uncensored",
        &ref_info,
        &adapters,
        eval_cb,
        stop_cb,
        "uncens_phase",
        None,
        None,
    )
    .await;

    assert!(seen_slsk.lock().unwrap().is_empty());
    assert_eq!(*seen_vk.lock().unwrap(), vec!["vk"; 4]);
    assert_eq!(*seen_sc.lock().unwrap(), vec!["soundcloud"; 4]);
    assert_eq!(
        res.get("download_failed").and_then(Value::as_u64),
        Some(0),
        "{res}"
    );
    assert_eq!(
        res.get("downloaded_ok").and_then(Value::as_u64),
        Some(8),
        "{res}"
    );

    del_tracks(&pool, &[tid]).await;
    let _ = std::fs::remove_dir_all(&tmp);
    pool.close().await;
}

#[tokio::test]
async fn apply_v3_updates_metadata_and_rollback_restores_it() {
    let pool = setup_pool().await;
    let tmp =
        std::env::temp_dir().join(format!("kwhale_apply_rb_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp).unwrap();
    let settings = test_settings(&tmp);
    let _ = std::fs::create_dir_all(&settings.music_dir);

    let clean_title = "Чистое название 4B";
    let other_ih = identity_hash(Some(clean_title), &["Artist".to_owned()]);
    let tid: i64 = sqlx::query_scalar(
        "INSERT INTO tracks (title, artists, duration_sec, isrc, identity_hash, last_seen_at) \
         VALUES ('Song (speed up)', ARRAY['Artist'], 149, NULL, 'oldhash4b', NOW()) RETURNING id",
    )
    .fetch_one(&pool)
    .await
    .unwrap();

    // Seed original local file so replace_track_file archives it to track_versions!
    let orig_wav = tmp.join("orig.wav");
    write_wav_mono(&orig_wav, 2.0, 220.0);
    let orig_target = library::finalize(&pool, &settings, tid, &orig_wav, "audio/wav", None, false)
        .await
        .unwrap();
    assert!(orig_target.is_file());

    // 1. Collision check: duplicate local track with same canonical identity_hash -> review
    let dup_id: i64 = sqlx::query_scalar(
        "INSERT INTO tracks (title, artists, duration_sec, identity_hash, last_seen_at) \
         VALUES ($1, ARRAY['Artist'], 200, $2, NOW()) RETURNING id",
    )
    .bind(clean_title)
    .bind(&other_ih)
    .fetch_one(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO track_sources (track_id, connector, external_id, file_path, available) \
         VALUES ($1, 'local', $2, '/tmp/nonexist-4b', TRUE)",
    )
    .bind(dup_id)
    .bind(format!("e-{dup_id}"))
    .execute(&pool)
    .await
    .unwrap();

    let f1 = tmp.join("cand1.wav");
    write_wav_mono(&f1, 2.5, 330.0);
    let m1 = json!({
        "report": {
            "reference": {
                "isrc": "USZZ00000099",
                "ref_duration_s": 200,
                "canonical": { "title": clean_title, "artists": ["Artist"] },
            }
        }
    });
    let j1: i64 = sqlx::query_scalar(
        "INSERT INTO replacement_jobs (track_id, kind, state, shadow, metrics) \
         VALUES ($1, 'wrong_version', 'queued', FALSE, $2) RETURNING id",
    )
    .bind(tid)
    .bind(sqlx::types::Json(m1.clone()))
    .fetch_one(&pool)
    .await
    .unwrap();
    let c1: i64 = sqlx::query_scalar(
        "INSERT INTO replacement_candidates (job_id, source, external_ref, staging_path, download_status, lossless_verdict) \
         VALUES ($1, 'vk', 'x1', $2, 'ok', 'not_lossless') RETURNING id",
    )
    .bind(j1)
    .bind(f1.to_string_lossy().into_owned())
    .fetch_one(&pool)
    .await
    .unwrap();
    let res1 = apply_candidate_v3(&pool, &settings, j1, c1, true, false).await;
    assert_eq!(
        res1.get("review_reason").and_then(Value::as_str),
        Some("metadata_identity_collision"),
        "{res1}"
    );
    let t_unchanged: String = sqlx::query_scalar("SELECT title FROM tracks WHERE id = $1")
        .bind(tid)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(t_unchanged, "Song (speed up)");
    del_tracks(&pool, &[dup_id]).await;
    sqlx::query("UPDATE replacement_jobs SET state = 'cancelled' WHERE id = $1")
        .bind(j1)
        .execute(&pool)
        .await
        .unwrap();

    // 2. Apply candidate cleanly & verify metadata update + track_versions archived
    let f2 = tmp.join("cand2.wav");
    write_wav_mono(&f2, 3.0, 440.0);
    let j2: i64 = sqlx::query_scalar(
        "INSERT INTO replacement_jobs (track_id, kind, state, shadow, metrics) \
         VALUES ($1, 'wrong_version', 'queued', FALSE, $2) RETURNING id",
    )
    .bind(tid)
    .bind(sqlx::types::Json(m1))
    .fetch_one(&pool)
    .await
    .unwrap();
    let c2: i64 = sqlx::query_scalar(
        "INSERT INTO replacement_candidates (job_id, source, external_ref, staging_path, download_status, lossless_verdict) \
         VALUES ($1, 'vk', 'x2', $2, 'ok', 'not_lossless') RETURNING id",
    )
    .bind(j2)
    .bind(f2.to_string_lossy().into_owned())
    .fetch_one(&pool)
    .await
    .unwrap();
    let res2 = apply_candidate_v3(&pool, &settings, j2, c2, true, false).await;
    assert_eq!(
        res2.get("applied").and_then(Value::as_bool),
        Some(true),
        "{res2}"
    );
    let vid = res2
        .get("version_id")
        .and_then(Value::as_i64)
        .expect("expected version_id");

    let after = sqlx::query("SELECT title, isrc, identity_hash FROM tracks WHERE id = $1")
        .bind(tid)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(after.try_get::<String, _>("title").unwrap(), clean_title);
    assert_eq!(
        after
            .try_get::<Option<String>, _>("isrc")
            .unwrap()
            .as_deref(),
        Some("USZZ00000099")
    );
    assert_eq!(
        after.try_get::<String, _>("identity_hash").unwrap(),
        other_ih
    );

    // 3. Rollback must restore pre-replacement title, isrc, and identity_hash
    let rb = library::rollback_track_version(&pool, &settings, vid, false)
        .await
        .expect("rollback_track_version");
    assert_eq!(rb.rolled_back_version_id, vid);
    let restored = sqlx::query("SELECT title, isrc, identity_hash FROM tracks WHERE id = $1")
        .bind(tid)
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(
        restored.try_get::<String, _>("title").unwrap(),
        "Song (speed up)"
    );
    assert!(
        restored
            .try_get::<Option<String>, _>("isrc")
            .unwrap()
            .is_none()
    );
    assert_eq!(
        restored.try_get::<String, _>("identity_hash").unwrap(),
        "oldhash4b"
    );

    del_tracks(&pool, &[tid]).await;
    let _ = std::fs::remove_dir_all(&tmp);
    pool.close().await;
}
