use rusqlite::Connection;
use tracing::info;

use crate::error::{DbError, Result};

/// Latest SQLite schema version understood by this build of `catlm-db`.
pub const LATEST_SCHEMA_VERSION: u32 = 1;

const MIGRATION_V1: &str = r#"
CREATE TABLE IF NOT EXISTS chat_sessions (
    id            TEXT PRIMARY KEY NOT NULL,
    title         TEXT NOT NULL,
    model_id      TEXT,
    system_prompt TEXT,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    archived      INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated_at
    ON chat_sessions (archived, updated_at_ms DESC);

CREATE TABLE IF NOT EXISTS messages (
    id                TEXT PRIMARY KEY NOT NULL,
    session_id        TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role              TEXT NOT NULL,
    content           TEXT NOT NULL,
    reasoning         TEXT,
    model_id          TEXT,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    ttft_ms           INTEGER,
    tokens_per_sec    REAL,
    finish_reason     TEXT,
    aborted           INTEGER NOT NULL DEFAULT 0,
    created_at_ms     INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session_created
    ON messages (session_id, created_at_ms ASC);

-- External-content FTS5 index over message content and reasoning.
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    reasoning,
    content='messages',
    content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content, reasoning)
    VALUES (new.rowid, new.content, COALESCE(new.reasoning, ''));
END;

CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content, reasoning)
    VALUES ('delete', old.rowid, old.content, COALESCE(old.reasoning, ''));
END;

CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content, reasoning)
    VALUES ('delete', old.rowid, old.content, COALESCE(old.reasoning, ''));
    INSERT INTO messages_fts(rowid, content, reasoning)
    VALUES (new.rowid, new.content, COALESCE(new.reasoning, ''));
END;

CREATE TABLE IF NOT EXISTS local_models (
    path               TEXT PRIMARY KEY NOT NULL,
    file_name          TEXT NOT NULL,
    display_name       TEXT NOT NULL,
    architecture       TEXT,
    quantization       TEXT,
    parameter_count    INTEGER,
    context_length     INTEGER,
    total_size_bytes   INTEGER NOT NULL,
    modified_unix_secs INTEGER,
    metadata_json      TEXT NOT NULL,
    last_scanned_at_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_local_models_display_name
    ON local_models (display_name COLLATE NOCASE ASC);

CREATE TABLE IF NOT EXISTS settings (
    key           TEXT PRIMARY KEY NOT NULL,
    value_json    TEXT NOT NULL,
    updated_at_ms INTEGER NOT NULL
);
"#;

/// Applies connection pragmas (WAL, foreign keys, busy timeout) and runs any
/// pending schema migrations transactionally.
pub fn configure_and_migrate(conn: &mut Connection) -> Result<()> {
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 5000;
         PRAGMA temp_store = MEMORY;",
    )?;

    let current_version: u32 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;

    if current_version > LATEST_SCHEMA_VERSION {
        return Err(DbError::UnsupportedSchemaVersion {
            found: current_version,
            max_supported: LATEST_SCHEMA_VERSION,
        });
    }

    if current_version < 1 {
        apply_migration(conn, 1, MIGRATION_V1)?;
    }

    Ok(())
}

fn apply_migration(conn: &mut Connection, target_version: u32, sql: &str) -> Result<()> {
    let tx = conn
        .transaction()
        .map_err(|source| DbError::MigrationFailed {
            target_version,
            source,
        })?;

    tx.execute_batch(sql)
        .map_err(|source| DbError::MigrationFailed {
            target_version,
            source,
        })?;

    tx.pragma_update(None, "user_version", target_version)
        .map_err(|source| DbError::MigrationFailed {
            target_version,
            source,
        })?;

    tx.commit().map_err(|source| DbError::MigrationFailed {
        target_version,
        source,
    })?;

    info!(version = target_version, "applied CatLM SQLite migration");
    Ok(())
}
