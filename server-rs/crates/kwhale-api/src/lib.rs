//! HTTP router layer (Stages 1–4): `/v1`, `/admin`, `/admin/api`, `/ext`, `/share`, `/share/embed`, `/healthz`.

pub mod assets;
pub mod dto;
pub mod embed_service;
pub mod error;
pub mod extractors;
pub mod middleware;
pub mod routes;
pub mod search_service;
pub mod serializers;
pub mod share_service;
pub mod state;

use std::net::SocketAddr;

use axum::extract::DefaultBodyLimit;
use axum::middleware as axum_mw;
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use serde_json::json;
use tower_http::compression::CompressionLayer;
use tower_http::compression::predicate::{DefaultPredicate, NotForContentType, Predicate as _};

use crate::middleware::{build_cors_layer, response_headers_middleware};
use crate::state::AppState;

/// Minimal Stage 0 router providing healthz for workspace smoke tests.
pub fn health_router() -> Router {
    Router::new().route(
        "/healthz",
        get(|| async { Json(json!({ "status": "ok" })) }),
    )
}

/// Build the full Stage 1 HTTP router.
pub fn build_router(state: AppState) -> Router {
    let cors = build_cors_layer(&state.settings.cors_origins);

    let v1 = Router::new()
        .route("/health", get(routes::health::v1_health))
        .route("/config", get(routes::health::v1_config))
        // Auth & /v1/me
        .route("/auth/register", post(routes::auth::register))
        .route("/auth/login", post(routes::auth::login))
        .route("/auth/refresh", post(routes::auth::refresh))
        .route("/auth/logout", post(routes::auth::logout))
        .route(
            "/me",
            get(routes::auth::get_me).patch(routes::auth::patch_me),
        )
        .route("/me/password", put(routes::auth::change_my_password))
        // Tracks
        .route("/tracks/{trackId}", get(routes::catalog::get_track))
        .route(
            "/tracks/{trackId}/info",
            get(routes::catalog::get_track_info),
        )
        .route(
            "/tracks/{trackId}/stream-link",
            get(routes::catalog::get_track_stream_link),
        )
        .route(
            "/tracks/{trackId}/stream",
            get(routes::stream::get_stream).head(routes::stream::head_stream),
        )
        .route(
            "/tracks/{trackId}/stream/{quality}",
            get(routes::stream::get_stream_quality).head(routes::stream::head_stream_quality),
        )
        .route(
            "/tracks/{trackId}/download",
            get(routes::stream::download_track),
        )
        // Search
        .route("/search", get(routes::search::search))
        .route("/search/suggestions", get(routes::search::suggestions))
        .route(
            "/search/history",
            get(routes::search::get_history).delete(routes::search::clear_history),
        )
        .route("/tracks/{trackId}/lyrics", get(routes::catalog::get_lyrics))
        .route(
            "/tracks/{trackId}/similar",
            get(routes::recommendations::similar_tracks),
        )
        .route(
            "/tracks/{trackId}/like",
            put(routes::catalog::like_track).delete(routes::catalog::unlike_track),
        )
        .route(
            "/tracks/{trackId}/dislike",
            put(routes::catalog::dislike_track).delete(routes::catalog::undislike_track),
        )
        .route(
            "/tracks/{trackId}/censorship",
            post(routes::catalog::report_censorship).delete(routes::catalog::cancel_censorship),
        )
        // Albums
        .route("/albums/{albumId}", get(routes::catalog::get_album))
        .route(
            "/albums/{albumId}/tracks",
            get(routes::catalog::get_album_tracks),
        )
        .route(
            "/albums/{albumId}/like",
            put(routes::catalog::like_album).delete(routes::catalog::unlike_album),
        )
        .route(
            "/albums/{albumId}/tracks/like",
            put(routes::catalog::like_album_tracks),
        )
        // Artists
        .route("/artists/{artistId}", get(routes::catalog::get_artist))
        .route(
            "/artists/{artistId}/albums",
            get(routes::catalog::get_artist_albums),
        )
        .route(
            "/artists/{artistId}/tracks",
            get(routes::catalog::get_artist_tracks),
        )
        .route(
            "/artists/{artistId}/top-tracks",
            get(routes::catalog::get_artist_top_tracks),
        )
        .route(
            "/artists/{artistId}/like",
            put(routes::catalog::like_artist).delete(routes::catalog::unlike_artist),
        )
        .route(
            "/artists/{artistId}/sync",
            post(routes::catalog::sync_artist_now).get(routes::catalog::sync_artist_status),
        )
        // Home / Library / History / Events / Scoring
        .route("/home", get(routes::library::home))
        .route("/library/tracks", get(routes::library::library_tracks))
        .route(
            "/library/tracks/order",
            put(routes::library::reorder_library_tracks),
        )
        .route("/library/revision", get(routes::library::library_revision))
        .route(
            "/library/playlists",
            get(routes::library::library_playlists),
        )
        .route("/library/albums", get(routes::library::library_albums))
        .route(
            "/history",
            get(routes::library::history).delete(routes::library::clear_history),
        )
        .route("/events", post(routes::library::send_events))
        .route(
            "/scoring/profiles/{label}",
            get(routes::library::get_scoring_profile).put(routes::library::put_scoring_profile),
        )
        // Recommendations & mixes
        .route(
            "/recommendations/top-artists",
            get(routes::recommendations::top_artists),
        )
        .route(
            "/recommendations/genres",
            get(routes::recommendations::genres),
        )
        .route(
            "/recommendations/shuffle",
            post(routes::recommendations::smart_shuffle),
        )
        .route(
            "/recommendations/onboarding",
            get(routes::recommendations::get_onboarding)
                .put(routes::recommendations::update_onboarding),
        )
        .route("/mixes", get(routes::recommendations::mixes))
        .route(
            "/mixes/{mixId}/tracks",
            get(routes::recommendations::mix_tracks),
        )
        .route("/mixes/prompt", post(routes::recommendations::prompt_mix))
        // Playlists
        .route(
            "/playlists",
            get(routes::playlists::list_playlists).post(routes::playlists::create_playlist),
        )
        .route(
            "/playlists/{playlistId}",
            get(routes::playlists::get_playlist)
                .patch(routes::playlists::update_playlist)
                .delete(routes::playlists::delete_playlist),
        )
        .route(
            "/playlists/{playlistId}/tracks",
            get(routes::playlists::get_playlist_tracks)
                .post(routes::playlists::add_playlist_tracks),
        )
        .route(
            "/playlists/{playlistId}/tracks/{trackId}",
            delete(routes::playlists::remove_playlist_track),
        )
        .route(
            "/playlists/{playlistId}/tracks/order",
            put(routes::playlists::reorder_playlist_tracks),
        )
        .route(
            "/playlists/{playlistId}/tracks/like",
            put(routes::playlists::like_playlist_tracks),
        )
        .route(
            "/playlists/{playlistId}/follow",
            put(routes::playlists::follow_playlist).delete(routes::playlists::unfollow_playlist),
        )
        .route(
            "/playlists/{playlistId}/cover",
            post(routes::playlists::upload_playlist_cover)
                .delete(routes::playlists::delete_playlist_cover)
                .layer(DefaultBodyLimit::max(12 * 1024 * 1024)),
        )
        // Uploads & enrichments
        .route(
            "/uploads/tracks",
            post(routes::uploads::upload_track).layer(DefaultBodyLimit::disable()),
        )
        .route(
            "/uploads/enrichments",
            get(routes::uploads::list_enrichments),
        )
        .route(
            "/uploads/enrichments/{proposalId}/confirm",
            post(routes::uploads::confirm_enrichment),
        )
        .route(
            "/uploads/enrichments/{proposalId}/reject",
            post(routes::uploads::reject_enrichment),
        )
        // Images
        .route("/images/{imageId}", get(routes::images::get_image))
        // Share links
        .route("/share", post(routes::share::create_share))
        .route("/share/{shareId}", get(routes::share::get_share_details))
        // App releases
        .route("/app-release/latest", get(routes::releases::latest))
        .route("/app-release/apk", get(routes::releases::apk));

    let admin_api = Router::new()
        .route("/me", get(routes::admin_stage1::me))
        .route("/status", get(routes::admin::status))
        // Sources & VK extension
        .route("/sources", get(routes::admin::list_sources))
        .route(
            "/sources/vk/extension.zip",
            get(routes::admin::download_vk_extension),
        )
        .route(
            "/sources/vk/extension.xpi",
            get(routes::admin::download_vk_extension_xpi),
        )
        .route(
            "/sources/{name}/connect",
            post(routes::admin::connect_source),
        )
        .route("/sources/{name}/check", post(routes::admin::check_source))
        .route(
            "/sources/{name}/enabled",
            post(routes::admin::set_source_enabled),
        )
        .route("/sources/{name}", delete(routes::admin::disconnect_source))
        // Metadata priority & proxy
        .route(
            "/metadata-priority",
            get(routes::admin::get_metadata_priority).put(routes::admin::set_metadata_priority),
        )
        .route(
            "/proxy",
            get(routes::admin::get_proxy).put(routes::admin::update_proxy),
        )
        // Invites & users
        .route(
            "/invites",
            get(routes::admin_stage1::list_invites).post(routes::admin_stage1::create_invite),
        )
        .route(
            "/invites/{inviteId}",
            delete(routes::admin_stage1::revoke_invite),
        )
        .route("/users", get(routes::admin_stage1::list_users))
        .route(
            "/users/{userId}",
            axum::routing::patch(routes::admin::update_user),
        )
        .route(
            "/users/{userId}/password",
            post(routes::admin::reset_user_password),
        )
        .route(
            "/users/{userId}/sessions/revoke",
            post(routes::admin::revoke_user_sessions),
        )
        // Quality management
        .route("/quality/overview", get(routes::admin::quality_overview))
        .route("/quality/tracks", get(routes::admin::quality_tracks))
        .route("/quality/scan", get(routes::admin::quality_scan_status))
        .route("/quality/rescan", post(routes::admin::quality_rescan))
        .route(
            "/quality/redownload",
            post(routes::admin::quality_redownload),
        )
        .route("/quality/reconcile", post(routes::admin::quality_reconcile))
        .route(
            "/quality/auto-upgrade",
            post(routes::admin::quality_auto_upgrade),
        )
        .route("/quality/delete", post(routes::admin::quality_delete))
        .route(
            "/quality/tracks/{trackId}/replace",
            post(routes::admin::quality_replace_track).layer(DefaultBodyLimit::disable()),
        )
        // Recommendations admin
        .route(
            "/recommendations/overview",
            get(routes::admin::recommendations_overview),
        )
        .route(
            "/recommendations/refresh",
            post(routes::admin::recommendations_refresh),
        )
        .route(
            "/recommendations/weekly/run",
            post(routes::admin::recommendations_weekly_run),
        )
        .route(
            "/recommendations/explain-prompt",
            post(routes::admin::recommendations_explain_prompt),
        )
        // Censorship reports
        .route("/censorship", get(routes::admin::list_censorship_reports))
        .route(
            "/censorship/{reportId}/resolve",
            post(routes::admin::resolve_censorship_report),
        )
        .route(
            "/censorship/{reportId}/replace",
            post(routes::admin::replace_censored_track),
        )
        // Replacements & Soulseek
        .route(
            "/replacements/jobs",
            get(routes::admin::list_replacement_jobs),
        )
        .route(
            "/replacements/jobs/{jobId}",
            get(routes::admin::get_replacement_job_detail),
        )
        .route(
            "/replacements/jobs/{jobId}/image/{pairId}/{kind}",
            get(routes::admin::get_replacement_pair_image),
        )
        .route(
            "/replacements/jobs/{jobId}/approve",
            post(routes::admin::approve_replacement_job),
        )
        .route(
            "/replacements/jobs/{jobId}/reject",
            post(routes::admin::reject_replacement_job),
        )
        .route(
            "/replacements/jobs/{jobId}/retry",
            post(routes::admin::retry_replacement_job),
        )
        .route(
            "/replacements/versions/{versionId}/rollback",
            post(routes::admin::rollback_replacement_version),
        )
        .route(
            "/soulseek/search",
            post(routes::admin::diag_soulseek_search),
        )
        .route("/soulseek/heal", post(routes::admin::heal_soulseek))
        .route(
            "/replacements/metrics",
            get(routes::admin::get_replacement_metrics),
        )
        // App releases
        .route(
            "/app-releases",
            get(routes::admin_stage1::list_app_releases)
                .post(routes::admin_stage1::upload_app_release)
                .layer(DefaultBodyLimit::max(200 * 1024 * 1024)),
        )
        // External embed cards
        .route("/embeds/config", get(routes::embed::get_embed_config))
        .route("/embeds/search", get(routes::embed::search_embed_entities))
        .route(
            "/embeds",
            get(routes::embed::list_embeds).post(routes::embed::create_embed),
        )
        .route(
            "/embeds/{widgetId}",
            get(routes::embed::get_embed)
                .patch(routes::embed::update_embed)
                .delete(routes::embed::delete_embed),
        )
        .route("/embeds/{widgetId}/warm", post(routes::embed::warm_embed));

    let embed_public = Router::new()
        .route("/{widget_id}", get(routes::embed::render_embed_widget))
        .route(
            "/{widget_id}/open",
            get(routes::embed::open_widget_in_kwhale),
        )
        .route(
            "/{widget_id}/stream/{track_id}",
            get(routes::embed::refresh_widget_track_stream),
        );

    let share_public = Router::new()
        .route("/", get(routes::share::share_landing))
        .route("/health", get(routes::share::share_health))
        .route(
            "/static/{*asset_path}",
            get(routes::share::share_static_asset),
        )
        .route("/s/{share_id}", get(routes::share::share_page))
        .route("/card/{card_file}", get(routes::share::share_card_image))
        .route("/cover/{share_id}", get(routes::share::share_cover_image))
        .route(
            "/go/{share_id}/{platform}",
            get(routes::share::share_redirect),
        )
        .nest("/embed", embed_public);

    let compress_pred = DefaultPredicate::new()
        .and(NotForContentType::new("audio/"))
        .and(NotForContentType::new("image/"))
        .and(NotForContentType::new(
            "application/vnd.android.package-archive",
        ));

    Router::new()
        .route("/healthz", get(routes::health::healthz))
        .route("/admin", get(routes::admin::admin_page))
        .route(
            "/ext/sources/{name}/connect",
            post(routes::admin::connect_source),
        )
        .route("/share/", get(routes::share::share_landing))
        .nest("/v1", v1)
        .nest("/admin/api", admin_api)
        .nest("/share", share_public)
        .fallback(|| async { crate::error::ApiError::not_found("Not Found") })
        .layer(axum_mw::from_fn(response_headers_middleware))
        .layer(cors)
        .layer(
            CompressionLayer::new()
                .gzip(true)
                .compress_when(compress_pred),
        )
        .with_state(state)
}

/// Serve the HTTP API with graceful `SIGINT` / `SIGTERM` shutdown.
pub async fn serve(state: AppState, host: &str, port: u16) -> anyhow::Result<()> {
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let pool = state.pool.clone();
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(%addr, "kwhale-server api listening");

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await?;

    tracing::info!("shutting down gracefully, closing DB pool");
    pool.close().await;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[cfg(test)]
mod tests {
    use crate::dto::TracksPage;
    use crate::extractors::{make_cursor, page_params};
    use crate::routes::images::etag_matches;

    #[test]
    fn tracks_page_serializes_explicit_null_next_cursor() {
        let page = TracksPage {
            items: Vec::new(),
            next_cursor: None,
            total: None,
        };
        let val = serde_json::to_value(&page).expect("serialize");
        assert!(val.get("nextCursor").is_some());
        assert!(val["nextCursor"].is_null());
        assert!(val.get("total").is_some());
        assert!(val["total"].is_null());
    }

    #[test]
    fn cursor_roundtrip_and_bounds() {
        let c = make_cursor(0, 120, 50).expect("cursor");
        assert_eq!(page_params(Some(&c), Some(50)).unwrap(), (50, 50));
        assert!(make_cursor(100, 120, 50).is_none());
        assert!(page_params(None, Some(0)).is_err());
        assert!(page_params(None, Some(101)).is_err());
        assert!(page_params(Some("bad-cursor"), Some(50)).is_err());
    }

    #[test]
    fn etag_matching_handles_weak_and_lists() {
        assert!(etag_matches(Some("\"abc\""), "\"abc\""));
        assert!(etag_matches(Some("W/\"abc\""), "\"abc\""));
        assert!(etag_matches(Some("\"x\", \"abc\""), "\"abc\""));
        assert!(etag_matches(Some("*"), "\"abc\""));
        assert!(!etag_matches(Some("\"def\""), "\"abc\""));
    }
}
