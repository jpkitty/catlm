use std::path::PathBuf;

use catlm_core::ErrorPayload;
use thiserror::Error;

/// Unified result alias for `catlm-db`.
pub type Result<T> = std::result::Result<T, DbError>;

/// Errors returned by SQLite persistence operations.
#[derive(Debug, Error)]
pub enum DbError {
    /// Failed to create parent directories or open the SQLite database file.
    #[error("failed to open database at {path}: {reason}")]
    OpenFailed { path: PathBuf, reason: String },

    /// Failed to apply a schema migration.
    #[error("database migration to v{target_version} failed: {source}")]
    MigrationFailed {
        target_version: u32,
        #[source]
        source: rusqlite::Error,
    },

    /// Database schema version on disk is newer than this version of CatLM supports.
    #[error("unsupported database schema version {found} (max supported: {max_supported})")]
    UnsupportedSchemaVersion { found: u32, max_supported: u32 },

    /// Requested chat session was not found.
    #[error("chat session not found: {0}")]
    SessionNotFound(String),

    /// Requested message was not found.
    #[error("message not found: {0}")]
    MessageNotFound(String),

    /// Invalid input parameter supplied to a repository operation.
    #[error("invalid database input: {0}")]
    InvalidInput(String),

    /// Underlying SQLite execution error.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// JSON serialization/deserialization error for stored metadata or settings.
    #[error("json serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// Blocking database worker task failed to join.
    #[error("database worker task failed: {0}")]
    TaskJoin(String),
}

impl DbError {
    /// Returns a stable, snake_case error code for IPC and API consumers.
    pub fn code(&self) -> &'static str {
        match self {
            Self::OpenFailed { .. } => "db_open_failed",
            Self::MigrationFailed { .. } => "db_migration_failed",
            Self::UnsupportedSchemaVersion { .. } => "db_unsupported_schema",
            Self::SessionNotFound(_) => "session_not_found",
            Self::MessageNotFound(_) => "message_not_found",
            Self::InvalidInput(_) => "db_invalid_input",
            Self::Sqlite(_) => "db_sqlite_error",
            Self::Serialization(_) => "db_serialization_error",
            Self::TaskJoin(_) => "db_task_join_error",
        }
    }

    /// Converts this error into a serializable `ErrorPayload`.
    pub fn to_payload(&self) -> ErrorPayload {
        ErrorPayload {
            code: self.code().to_string(),
            message: self.to_string(),
        }
    }
}
