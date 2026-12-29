//! PostgreSQL connection pool initialization with statement timeout enforcement.

use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DbError {
    #[error("database error: {0}")]
    Sqlx(#[from] sqlx::Error),
    #[error("schema bootstrap error: {0}")]
    Schema(String),
}

/// Connect a `PgPool` accepting both `postgresql://` and SQLAlchemy `postgresql+asyncpg://` URLs.
pub async fn connect_pool(
    database_url: &str,
    max_connections: u32,
    statement_timeout_ms: u64,
) -> Result<PgPool, DbError> {
    let url = kwhale_core::config::normalize_database_url(database_url);
    let timeout_ms = statement_timeout_ms;
    let pool = PgPoolOptions::new()
        .max_connections(max_connections.max(1))
        .after_connect(move |conn, _meta| {
            Box::pin(async move {
                let val = if timeout_ms > 0 {
                    format!("{timeout_ms}ms")
                } else {
                    "0".to_owned()
                };
                sqlx::query("SELECT set_config('statement_timeout', $1, false)")
                    .bind(val)
                    .execute(&mut *conn)
                    .await?;
                Ok(())
            })
        })
        .connect(&url)
        .await?;
    Ok(pool)
}
