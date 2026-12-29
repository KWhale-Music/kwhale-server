//! PostgreSQL / pgvector access layer, schema bootstrap, and test-database safety guards.

pub mod pool;
pub mod schema;

pub use pgvector::Vector;
pub use pool::{DbError, connect_pool};
pub use schema::apply_schema;
pub use sqlx;
pub use sqlx::PgPool;

use thiserror::Error;
use url::Url;

/// Name of the production database that tests must refuse to touch by default.
pub const PROD_DB_NAME: &str = "kwhale";

/// Default scratch test database name.
pub const DEFAULT_TEST_DB_NAME: &str = "kwhale_test";

#[derive(Debug, Error)]
pub enum DbGuardError {
    #[error("invalid database URL: {0}")]
    InvalidUrl(#[from] url::ParseError),
    #[error("database URL has no database name")]
    MissingDatabaseName,
    #[error(
        "refusing to run tests against production database '{PROD_DB_NAME}'; use '{DEFAULT_TEST_DB_NAME}' via KWHALE_TEST_DATABASE_URL"
    )]
    ProductionDatabaseForbidden,
}

/// Parse database name from a PostgreSQL URL and reject the live `kwhale` database unless opted in.
pub fn assert_test_db_url(database_url: &str, allow_prod: bool) -> Result<String, DbGuardError> {
    let normalized = kwhale_core::config::normalize_database_url(database_url);
    let parsed = Url::parse(&normalized)?;
    let db_name = parsed
        .path()
        .trim_start_matches('/')
        .split('/')
        .next()
        .unwrap_or("");
    assert_test_db_name(db_name, allow_prod)
}

/// Reject running automated tests against the live `kwhale` database unless explicitly overridden.
pub fn assert_test_db_name(db_name: &str, allow_prod: bool) -> Result<String, DbGuardError> {
    if db_name.is_empty() {
        return Err(DbGuardError::MissingDatabaseName);
    }
    if db_name == PROD_DB_NAME && !allow_prod {
        return Err(DbGuardError::ProductionDatabaseForbidden);
    }
    Ok(db_name.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_prod_db_name() {
        assert!(matches!(
            assert_test_db_name("kwhale", false),
            Err(DbGuardError::ProductionDatabaseForbidden)
        ));
        assert!(matches!(
            assert_test_db_url("postgres://kwhale:pw@localhost:5433/kwhale", false),
            Err(DbGuardError::ProductionDatabaseForbidden)
        ));
        assert!(matches!(
            assert_test_db_url(
                "postgresql+asyncpg://kwhale:pw@localhost:5433/kwhale",
                false
            ),
            Err(DbGuardError::ProductionDatabaseForbidden)
        ));
    }

    #[test]
    fn allows_scratch_test_db() {
        assert_eq!(
            assert_test_db_name("kwhale_test", false).unwrap(),
            "kwhale_test"
        );
        assert_eq!(
            assert_test_db_url(
                "postgresql+asyncpg://kwhale:pw@localhost:5433/kwhale_test",
                false
            )
            .unwrap(),
            "kwhale_test"
        );
    }

    #[test]
    fn rejects_missing_db_name() {
        assert!(matches!(
            assert_test_db_url("postgres://kwhale:pw@localhost:5433/", false),
            Err(DbGuardError::MissingDatabaseName)
        ));
    }

    #[test]
    fn allows_explicit_override_only_when_requested() {
        assert_eq!(assert_test_db_name("kwhale", true).unwrap(), "kwhale");
    }
}
