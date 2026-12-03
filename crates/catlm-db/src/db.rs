use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use catlm_core::AppConfig;
use catlm_gguf::LocalModelEntry;
use directories::ProjectDirs;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, Row};
use uuid::Uuid;

use crate::error::{DbError, Result};
use crate::migrations::configure_and_migrate;
use crate::models::{
    ChatMessageRecord, ChatSearchHit, ChatSession, LocalModelRecord, NewMessage, NewSession,
    SettingRecord, UpdateSession,
};

const APP_CONFIG_SETTING_KEY: &str = "app_config";
const DEFAULT_SESSION_TITLE: &str = "New Chat";

/// Returns the platform-appropriate default path for the CatLM SQLite database.
pub fn default_db_path() -> PathBuf {
    if let Some(dirs) = ProjectDirs::from("ai", "catlm", "CatLM") {
        dirs.data_local_dir().join("catlm.db")
    } else {
        PathBuf::from("catlm.db")
    }
}

/// Sanitizes an arbitrary user search string into a safe SQLite FTS5 prefix query.
///
/// Each whitespace-separated term has internal double quotes doubled and is wrapped
/// as `"term"*` so punctuation, FTS5 operators (`AND`/`OR`/`NOT`/`NEAR`), colons,
/// hyphens, or unmatched quotes can never produce an FTS5 syntax error.
///
/// Returns `None` if the input contains no searchable tokens.
pub fn sanitize_fts5_query(raw: &str) -> Option<String> {
    let mut terms = Vec::new();
    for token in raw.split_whitespace() {
        let cleaned: String = token
            .chars()
            .filter(|c| !c.is_control() && *c != '\0')
            .collect();
        let trimmed = cleaned.trim_matches(|c: char| c == '"' || c == '*');
        if trimmed.is_empty() {
            continue;
        }
        let escaped = trimmed.replace('"', "\"\"");
        terms.push(format!("\"{escaped}\"*"));
    }
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" "))
    }
}

/// Async-safe handle to the CatLM SQLite database (WAL + FTS5).
///
/// Cheaply `Clone`able; all SQLite calls execute inside `tokio::task::spawn_blocking`.
#[derive(Clone)]
pub struct Database {
    conn: Arc<Mutex<Connection>>,
    path: Option<PathBuf>,
}

impl std::fmt::Debug for Database {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Database")
            .field("path", &self.path)
            .finish()
    }
}

impl Database {
    /// Opens (or creates) a file-backed SQLite database at `path`, enables WAL mode,
    /// and applies any pending schema migrations.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|err| DbError::OpenFailed {
                    path: path.clone(),
                    reason: format!("could not create parent directory: {err}"),
                })?;
            }
        }

        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let mut conn =
            Connection::open_with_flags(&path, flags).map_err(|err| DbError::OpenFailed {
                path: path.clone(),
                reason: err.to_string(),
            })?;

        configure_and_migrate(&mut conn)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            path: Some(path),
        })
    }

    /// Opens an isolated in-memory SQLite database with all migrations applied.
    pub fn open_in_memory() -> Result<Self> {
        let mut conn = Connection::open_in_memory()?;
        configure_and_migrate(&mut conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            path: None,
        })
    }

    /// Returns the filesystem path of this database, or `None` if in-memory.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Runs a blocking closure with exclusive access to the SQLite connection.
    async fn with_conn<T, F>(&self, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T> + Send + 'static,
    {
        let conn = Arc::clone(&self.conn);
        tokio::task::spawn_blocking(move || {
            let mut guard = conn
                .lock()
                .map_err(|_| DbError::TaskJoin("database mutex poisoned".to_string()))?;
            f(&mut guard)
        })
        .await
        .map_err(|err| DbError::TaskJoin(err.to_string()))?
    }

    /// Returns the active SQLite `PRAGMA user_version`.
    pub async fn schema_version(&self) -> Result<u32> {
        self.with_conn(|conn| {
            let version: u32 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
            Ok(version)
        })
        .await
    }

    /// Returns the active SQLite `PRAGMA journal_mode` (e.g. `"wal"` for file-backed DBs).
    pub async fn journal_mode(&self) -> Result<String> {
        self.with_conn(|conn| {
            let mode: String = conn.pragma_query_value(None, "journal_mode", |row| row.get(0))?;
            Ok(mode)
        })
        .await
    }

    /// Runs a WAL checkpoint (`TRUNCATE`) to flush WAL frames into the main database file.
    pub async fn checkpoint_wal(&self) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
            Ok(())
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Chat Sessions
    // -------------------------------------------------------------------------

    /// Creates a new chat session and returns the persisted record.
    pub async fn create_session(&self, input: NewSession) -> Result<ChatSession> {
        let id = match input.id {
            Some(id) if !id.trim().is_empty() => id.trim().to_string(),
            _ => Uuid::new_v4().to_string(),
        };
        let title = input
            .title
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .unwrap_or(DEFAULT_SESSION_TITLE)
            .to_string();
        let now = now_unix_ms();

        self.with_conn(move |conn| {
            conn.execute(
                "INSERT INTO chat_sessions (id, title, model_id, system_prompt, created_at_ms, updated_at_ms, archived)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0)",
                params![id, title, input.model_id, input.system_prompt, now, now],
            )?;

            Ok(ChatSession {
                id,
                title,
                model_id: input.model_id,
                system_prompt: input.system_prompt,
                created_at_ms: now,
                updated_at_ms: now,
                archived: false,
                message_count: 0,
            })
        })
        .await
    }

    /// Fetches a single chat session by ID, or returns `DbError::SessionNotFound`.
    pub async fn get_session(&self, session_id: impl Into<String>) -> Result<ChatSession> {
        let session_id = session_id.into();
        self.with_conn(move |conn| {
            let session = conn
                .query_row(
                    "SELECT s.id, s.title, s.model_id, s.system_prompt, s.created_at_ms, s.updated_at_ms, s.archived,
                            (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count
                     FROM chat_sessions s
                     WHERE s.id = ?1",
                    params![session_id],
                    row_to_session,
                )
                .optional()?;

            session.ok_or(DbError::SessionNotFound(session_id))
        })
        .await
    }

    /// Lists chat sessions ordered by most recently updated first.
    pub async fn list_sessions(&self, include_archived: bool) -> Result<Vec<ChatSession>> {
        self.with_conn(move |conn| {
            let sql = if include_archived {
                "SELECT s.id, s.title, s.model_id, s.system_prompt, s.created_at_ms, s.updated_at_ms, s.archived,
                        (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count
                 FROM chat_sessions s
                 ORDER BY s.updated_at_ms DESC, s.created_at_ms DESC"
            } else {
                "SELECT s.id, s.title, s.model_id, s.system_prompt, s.created_at_ms, s.updated_at_ms, s.archived,
                        (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count
                 FROM chat_sessions s
                 WHERE s.archived = 0
                 ORDER BY s.updated_at_ms DESC, s.created_at_ms DESC"
            };

            let mut stmt = conn.prepare(sql)?;
            let rows = stmt.query_map([], row_to_session)?;
            let mut sessions = Vec::new();
            for row in rows {
                sessions.push(row?);
            }
            Ok(sessions)
        })
        .await
    }

    /// Updates mutable fields of a chat session and returns the updated record.
    pub async fn update_session(
        &self,
        session_id: impl Into<String>,
        patch: UpdateSession,
    ) -> Result<ChatSession> {
        let session_id = session_id.into();
        let now = now_unix_ms();

        self.with_conn(move |conn| {
            let tx = conn.transaction()?;

            let existing = tx
                .query_row(
                    "SELECT s.id, s.title, s.model_id, s.system_prompt, s.created_at_ms, s.updated_at_ms, s.archived,
                            (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count
                     FROM chat_sessions s
                     WHERE s.id = ?1",
                    params![session_id],
                    row_to_session,
                )
                .optional()?
                .ok_or_else(|| DbError::SessionNotFound(session_id.clone()))?;

            let new_title = match patch.title {
                Some(t) => {
                    let trimmed = t.trim();
                    if trimmed.is_empty() {
                        return Err(DbError::InvalidInput(
                            "session title must not be empty".to_string(),
                        ));
                    }
                    trimmed.to_string()
                }
                None => existing.title,
            };

            let new_model_id = match patch.model_id {
                Some(v) => v,
                None => existing.model_id,
            };
            let new_system_prompt = match patch.system_prompt {
                Some(v) => v,
                None => existing.system_prompt,
            };
            let new_archived = patch.archived.unwrap_or(existing.archived);

            tx.execute(
                "UPDATE chat_sessions
                 SET title = ?1, model_id = ?2, system_prompt = ?3, archived = ?4, updated_at_ms = ?5
                 WHERE id = ?6",
                params![
                    new_title,
                    new_model_id,
                    new_system_prompt,
                    i64::from(new_archived),
                    now,
                    session_id
                ],
            )?;

            tx.commit()?;

            Ok(ChatSession {
                id: existing.id,
                title: new_title,
                model_id: new_model_id,
                system_prompt: new_system_prompt,
                created_at_ms: existing.created_at_ms,
                updated_at_ms: now,
                archived: new_archived,
                message_count: existing.message_count,
            })
        })
        .await
    }

    /// Deletes a chat session and cascades deletion to all its messages and FTS5 entries.
    pub async fn delete_session(&self, session_id: impl Into<String>) -> Result<()> {
        let session_id = session_id.into();
        self.with_conn(move |conn| {
            let affected = conn.execute(
                "DELETE FROM chat_sessions WHERE id = ?1",
                params![session_id],
            )?;
            if affected == 0 {
                return Err(DbError::SessionNotFound(session_id));
            }
            Ok(())
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Messages & FTS5 Search
    // -------------------------------------------------------------------------

    /// Appends a single message to a session and bumps `chat_sessions.updated_at_ms`.
    pub async fn append_message(&self, input: NewMessage) -> Result<ChatMessageRecord> {
        let role = input.role.trim().to_string();
        if role.is_empty() {
            return Err(DbError::InvalidInput(
                "message role must not be empty".to_string(),
            ));
        }

        let id = match input.id {
            Some(id) if !id.trim().is_empty() => id.trim().to_string(),
            _ => Uuid::new_v4().to_string(),
        };
        let now = now_unix_ms();

        self.with_conn(move |conn| {
            let tx = conn.transaction()?;

            let exists: Option<i64> = tx
                .query_row(
                    "SELECT 1 FROM chat_sessions WHERE id = ?1",
                    params![input.session_id],
                    |row| row.get(0),
                )
                .optional()?;
            if exists.is_none() {
                return Err(DbError::SessionNotFound(input.session_id));
            }

            tx.execute(
                "INSERT INTO messages (
                    id, session_id, role, content, reasoning, model_id,
                    prompt_tokens, completion_tokens, ttft_ms, tokens_per_sec,
                    finish_reason, aborted, created_at_ms
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
                params![
                    id,
                    input.session_id,
                    role,
                    input.content,
                    input.reasoning,
                    input.model_id,
                    input.prompt_tokens.map(i64::from),
                    input.completion_tokens.map(i64::from),
                    input.ttft_ms.map(|v| v as i64),
                    input.tokens_per_sec,
                    input.finish_reason,
                    i64::from(input.aborted),
                    now,
                ],
            )?;

            tx.execute(
                "UPDATE chat_sessions SET updated_at_ms = ?1 WHERE id = ?2",
                params![now, input.session_id],
            )?;

            tx.commit()?;

            Ok(ChatMessageRecord {
                id,
                session_id: input.session_id,
                role,
                content: input.content,
                reasoning: input.reasoning,
                model_id: input.model_id,
                prompt_tokens: input.prompt_tokens,
                completion_tokens: input.completion_tokens,
                ttft_ms: input.ttft_ms,
                tokens_per_sec: input.tokens_per_sec,
                finish_reason: input.finish_reason,
                aborted: input.aborted,
                created_at_ms: now,
            })
        })
        .await
    }

    /// Lists all messages in a session in chronological order.
    pub async fn list_messages(
        &self,
        session_id: impl Into<String>,
    ) -> Result<Vec<ChatMessageRecord>> {
        let session_id = session_id.into();
        self.with_conn(move |conn| {
            let exists: Option<i64> = conn
                .query_row(
                    "SELECT 1 FROM chat_sessions WHERE id = ?1",
                    params![session_id],
                    |row| row.get(0),
                )
                .optional()?;
            if exists.is_none() {
                return Err(DbError::SessionNotFound(session_id));
            }

            let mut stmt = conn.prepare(
                "SELECT id, session_id, role, content, reasoning, model_id,
                        prompt_tokens, completion_tokens, ttft_ms, tokens_per_sec,
                        finish_reason, aborted, created_at_ms
                 FROM messages
                 WHERE session_id = ?1
                 ORDER BY created_at_ms ASC, rowid ASC",
            )?;

            let rows = stmt.query_map(params![session_id], row_to_message)?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })
        .await
    }

    /// Deletes a single message by ID.
    pub async fn delete_message(&self, message_id: impl Into<String>) -> Result<()> {
        let message_id = message_id.into();
        self.with_conn(move |conn| {
            let affected =
                conn.execute("DELETE FROM messages WHERE id = ?1", params![message_id])?;
            if affected == 0 {
                return Err(DbError::MessageNotFound(message_id));
            }
            Ok(())
        })
        .await
    }

    /// Performs full-text FTS5 search across all persisted chat messages.
    pub async fn search_messages(
        &self,
        query: impl Into<String>,
        limit: usize,
    ) -> Result<Vec<ChatSearchHit>> {
        let raw_query = query.into();
        let Some(fts_query) = sanitize_fts5_query(&raw_query) else {
            return Ok(Vec::new());
        };
        let limit = limit.clamp(1, 200) as i64;

        self.with_conn(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT m.session_id,
                        s.title,
                        m.id,
                        m.role,
                        snippet(messages_fts, 0, '[', ']', '...', 16) AS snippet,
                        m.created_at_ms,
                        bm25(messages_fts) AS rank
                 FROM messages_fts
                 JOIN messages m ON m.rowid = messages_fts.rowid
                 JOIN chat_sessions s ON s.id = m.session_id
                 WHERE messages_fts MATCH ?1
                 ORDER BY rank ASC, m.created_at_ms DESC
                 LIMIT ?2",
            )?;

            let rows = stmt.query_map(params![fts_query, limit], |row| {
                Ok(ChatSearchHit {
                    session_id: row.get(0)?,
                    session_title: row.get(1)?,
                    message_id: row.get(2)?,
                    role: row.get(3)?,
                    snippet: row.get(4)?,
                    created_at_ms: row.get(5)?,
                    rank: row.get(6)?,
                })
            })?;

            let mut hits = Vec::new();
            for row in rows {
                hits.push(row?);
            }
            Ok(hits)
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Local Models Index
    // -------------------------------------------------------------------------

    /// Synchronizes the `local_models` index with a fresh `catlm-gguf` scan result.
    ///
    /// Upserts every discovered model and removes stale rows whose paths no longer
    /// exist in `entries`.
    pub async fn sync_local_models(
        &self,
        entries: Vec<LocalModelEntry>,
    ) -> Result<Vec<LocalModelRecord>> {
        let now = now_unix_ms();

        self.with_conn(move |conn| {
            let tx = conn.transaction()?;
            let mut seen_paths = HashSet::with_capacity(entries.len());
            let mut records = Vec::with_capacity(entries.len());

            {
                let mut upsert = tx.prepare(
                    "INSERT INTO local_models (
                        path, file_name, display_name, architecture, quantization,
                        parameter_count, context_length, total_size_bytes,
                        modified_unix_secs, metadata_json, last_scanned_at_ms
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                     ON CONFLICT(path) DO UPDATE SET
                        file_name = excluded.file_name,
                        display_name = excluded.display_name,
                        architecture = excluded.architecture,
                        quantization = excluded.quantization,
                        parameter_count = excluded.parameter_count,
                        context_length = excluded.context_length,
                        total_size_bytes = excluded.total_size_bytes,
                        modified_unix_secs = excluded.modified_unix_secs,
                        metadata_json = excluded.metadata_json,
                        last_scanned_at_ms = excluded.last_scanned_at_ms",
                )?;

                for entry in entries {
                    let path_str = entry.path.to_string_lossy().into_owned();
                    let metadata_json = serde_json::to_string(&entry.metadata)?;
                    let record = LocalModelRecord {
                        path: path_str.clone(),
                        file_name: entry.file_name,
                        display_name: entry.display_name,
                        architecture: entry.metadata.architecture.clone(),
                        quantization: entry.quantization,
                        parameter_count: entry.metadata.parameter_count,
                        context_length: entry.metadata.context_length,
                        total_size_bytes: entry.total_size_bytes,
                        modified_unix_secs: entry.modified_unix_secs,
                        metadata_json,
                        last_scanned_at_ms: now,
                    };

                    upsert.execute(params![
                        record.path,
                        record.file_name,
                        record.display_name,
                        record.architecture,
                        record.quantization,
                        record.parameter_count.map(|v| v as i64),
                        record.context_length.map(i64::from),
                        record.total_size_bytes as i64,
                        record.modified_unix_secs.map(|v| v as i64),
                        record.metadata_json,
                        record.last_scanned_at_ms,
                    ])?;

                    seen_paths.insert(path_str);
                    records.push(record);
                }
            }

            // Prune any cached paths that are no longer present in the scan.
            let existing_paths: Vec<String> = {
                let mut stmt = tx.prepare("SELECT path FROM local_models")?;
                let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
                rows.collect::<std::result::Result<Vec<_>, _>>()?
            };

            if !existing_paths.is_empty() {
                let mut del = tx.prepare("DELETE FROM local_models WHERE path = ?1")?;
                for path in existing_paths {
                    if !seen_paths.contains(&path) {
                        del.execute(params![path])?;
                    }
                }
            }

            tx.commit()?;
            records.sort_by(|a, b| {
                a.display_name
                    .to_lowercase()
                    .cmp(&b.display_name.to_lowercase())
                    .then_with(|| a.path.cmp(&b.path))
            });
            Ok(records)
        })
        .await
    }

    /// Lists all cached local models ordered alphabetically by display name.
    pub async fn list_local_models(&self) -> Result<Vec<LocalModelRecord>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT path, file_name, display_name, architecture, quantization,
                        parameter_count, context_length, total_size_bytes,
                        modified_unix_secs, metadata_json, last_scanned_at_ms
                 FROM local_models
                 ORDER BY display_name COLLATE NOCASE ASC, path ASC",
            )?;
            let rows = stmt.query_map([], row_to_local_model)?;
            let mut models = Vec::new();
            for row in rows {
                models.push(row?);
            }
            Ok(models)
        })
        .await
    }

    /// Removes a single cached local model record by path.
    pub async fn delete_local_model(&self, path: impl Into<String>) -> Result<bool> {
        let path = path.into();
        self.with_conn(move |conn| {
            let affected =
                conn.execute("DELETE FROM local_models WHERE path = ?1", params![path])?;
            Ok(affected > 0)
        })
        .await
    }

    // -------------------------------------------------------------------------
    // Settings
    // -------------------------------------------------------------------------

    /// Retrieves a raw JSON setting value by key.
    pub async fn get_setting(&self, key: impl Into<String>) -> Result<Option<SettingRecord>> {
        let key = key.into();
        self.with_conn(move |conn| {
            let record = conn
                .query_row(
                    "SELECT key, value_json, updated_at_ms FROM settings WHERE key = ?1",
                    params![key],
                    |row| {
                        Ok(SettingRecord {
                            key: row.get(0)?,
                            value_json: row.get(1)?,
                            updated_at_ms: row.get(2)?,
                        })
                    },
                )
                .optional()?;
            Ok(record)
        })
        .await
    }

    /// Upserts a JSON setting value by key.
    pub async fn set_setting(
        &self,
        key: impl Into<String>,
        value_json: impl Into<String>,
    ) -> Result<SettingRecord> {
        let key = key.into();
        if key.trim().is_empty() {
            return Err(DbError::InvalidInput(
                "setting key must not be empty".to_string(),
            ));
        }
        let value_json = value_json.into();
        // Validate that value_json is valid JSON before persisting.
        let _: serde_json::Value = serde_json::from_str(&value_json)?;
        let now = now_unix_ms();

        self.with_conn(move |conn| {
            conn.execute(
                "INSERT INTO settings (key, value_json, updated_at_ms)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at_ms = excluded.updated_at_ms",
                params![key, value_json, now],
            )?;
            Ok(SettingRecord {
                key,
                value_json,
                updated_at_ms: now,
            })
        })
        .await
    }

    /// Deletes a setting by key. Returns `true` if a row was removed.
    pub async fn delete_setting(&self, key: impl Into<String>) -> Result<bool> {
        let key = key.into();
        self.with_conn(move |conn| {
            let affected = conn.execute("DELETE FROM settings WHERE key = ?1", params![key])?;
            Ok(affected > 0)
        })
        .await
    }

    /// Lists all persisted settings ordered by key.
    pub async fn list_settings(&self) -> Result<Vec<SettingRecord>> {
        self.with_conn(|conn| {
            let mut stmt = conn
                .prepare("SELECT key, value_json, updated_at_ms FROM settings ORDER BY key ASC")?;
            let rows = stmt.query_map([], |row| {
                Ok(SettingRecord {
                    key: row.get(0)?,
                    value_json: row.get(1)?,
                    updated_at_ms: row.get(2)?,
                })
            })?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })
        .await
    }

    /// Loads `AppConfig` from the `settings` table if present.
    pub async fn load_app_config(&self) -> Result<Option<AppConfig>> {
        let Some(record) = self.get_setting(APP_CONFIG_SETTING_KEY).await? else {
            return Ok(None);
        };
        let cfg: AppConfig = serde_json::from_str(&record.value_json)?;
        cfg.validate()
            .map_err(|err| DbError::InvalidInput(err.to_string()))?;
        Ok(Some(cfg))
    }

    /// Validates and persists `AppConfig` in the `settings` table.
    pub async fn save_app_config(&self, config: &AppConfig) -> Result<()> {
        config
            .validate()
            .map_err(|err| DbError::InvalidInput(err.to_string()))?;
        let json = serde_json::to_string(config)?;
        self.set_setting(APP_CONFIG_SETTING_KEY, json).await?;
        Ok(())
    }
}

fn row_to_session(row: &Row<'_>) -> rusqlite::Result<ChatSession> {
    let archived: i64 = row.get(6)?;
    Ok(ChatSession {
        id: row.get(0)?,
        title: row.get(1)?,
        model_id: row.get(2)?,
        system_prompt: row.get(3)?,
        created_at_ms: row.get(4)?,
        updated_at_ms: row.get(5)?,
        archived: archived != 0,
        message_count: row.get(7)?,
    })
}

fn row_to_message(row: &Row<'_>) -> rusqlite::Result<ChatMessageRecord> {
    let prompt_tokens: Option<i64> = row.get(6)?;
    let completion_tokens: Option<i64> = row.get(7)?;
    let ttft_ms: Option<i64> = row.get(8)?;
    let aborted: i64 = row.get(11)?;

    Ok(ChatMessageRecord {
        id: row.get(0)?,
        session_id: row.get(1)?,
        role: row.get(2)?,
        content: row.get(3)?,
        reasoning: row.get(4)?,
        model_id: row.get(5)?,
        prompt_tokens: prompt_tokens.and_then(|v| u32::try_from(v).ok()),
        completion_tokens: completion_tokens.and_then(|v| u32::try_from(v).ok()),
        ttft_ms: ttft_ms.and_then(|v| u64::try_from(v).ok()),
        tokens_per_sec: row.get(9)?,
        finish_reason: row.get(10)?,
        aborted: aborted != 0,
        created_at_ms: row.get(12)?,
    })
}

fn row_to_local_model(row: &Row<'_>) -> rusqlite::Result<LocalModelRecord> {
    let parameter_count: Option<i64> = row.get(5)?;
    let context_length: Option<i64> = row.get(6)?;
    let total_size_bytes: i64 = row.get(7)?;
    let modified_unix_secs: Option<i64> = row.get(8)?;

    Ok(LocalModelRecord {
        path: row.get(0)?,
        file_name: row.get(1)?,
        display_name: row.get(2)?,
        architecture: row.get(3)?,
        quantization: row.get(4)?,
        parameter_count: parameter_count.and_then(|v| u64::try_from(v).ok()),
        context_length: context_length.and_then(|v| u32::try_from(v).ok()),
        total_size_bytes: u64::try_from(total_size_bytes).unwrap_or(0),
        modified_unix_secs: modified_unix_secs.and_then(|v| u64::try_from(v).ok()),
        metadata_json: row.get(9)?,
        last_scanned_at_ms: row.get(10)?,
    })
}

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_fts5_handles_special_syntax_and_blanks() {
        assert_eq!(sanitize_fts5_query(""), None);
        assert_eq!(sanitize_fts5_query("   \t\n  "), None);
        assert_eq!(sanitize_fts5_query("\"\"***"), None);
        assert_eq!(
            sanitize_fts5_query("rust async"),
            Some("\"rust\"* \"async\"*".to_string())
        );
        assert_eq!(
            sanitize_fts5_query("c++ OR NOT col:val \"unclosed"),
            Some("\"c++\"* \"OR\"* \"NOT\"* \"col:val\"* \"unclosed\"*".to_string())
        );
        assert_eq!(
            sanitize_fts5_query("say \"hello\" world"),
            Some("\"say\"* \"hello\"* \"world\"*".to_string())
        );
    }
}
