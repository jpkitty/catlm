//! `catlm-db`: SQLite (WAL + FTS5) persistence layer for CatLM.
//!
//! All blocking SQLite operations are dispatched via `tokio::task::spawn_blocking`
//! behind a serialized connection handle so the async Tokio runtime is never blocked
//! and concurrent writes never encounter `SQLITE_BUSY` races.

pub mod db;
pub mod error;
pub mod migrations;
pub mod models;

pub use db::{default_db_path, sanitize_fts5_query, Database};
pub use error::{DbError, Result};
pub use migrations::LATEST_SCHEMA_VERSION;
pub use models::{
    ChatMessageRecord, ChatSearchHit, ChatSession, LocalModelRecord, NewMessage, NewSession,
    SettingRecord, UpdateSession,
};
