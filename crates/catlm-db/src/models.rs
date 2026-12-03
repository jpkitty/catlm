use serde::{Deserialize, Serialize};

/// A persisted chat conversation session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatSession {
    pub id: String,
    pub title: String,
    pub model_id: Option<String>,
    pub system_prompt: Option<String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub archived: bool,
    /// Number of messages currently stored in this session.
    pub message_count: i64,
}

/// Parameters for creating a new chat session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewSession {
    /// Optional explicit session ID (UUID v4 generated when omitted).
    pub id: Option<String>,
    /// Display title (defaults to `"New Chat"` when omitted or blank).
    pub title: Option<String>,
    pub model_id: Option<String>,
    pub system_prompt: Option<String>,
}

/// Partial update payload for an existing chat session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateSession {
    pub title: Option<String>,
    /// `Some(Some(id))` sets model_id, `Some(None)` clears it, `None` leaves unchanged.
    pub model_id: Option<Option<String>>,
    /// `Some(Some(prompt))` sets system_prompt, `Some(None)` clears it, `None` leaves unchanged.
    pub system_prompt: Option<Option<String>>,
    pub archived: Option<bool>,
}

/// A single persisted chat message within a session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessageRecord {
    pub id: String,
    pub session_id: String,
    /// Message role (`"system"`, `"user"`, `"assistant"`).
    pub role: String,
    pub content: String,
    /// Optional reasoning/thinking text emitted by reasoning models.
    pub reasoning: Option<String>,
    pub model_id: Option<String>,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub ttft_ms: Option<u64>,
    pub tokens_per_sec: Option<f64>,
    pub finish_reason: Option<String>,
    /// True if generation was manually aborted before completion.
    pub aborted: bool,
    pub created_at_ms: i64,
}

/// Parameters for inserting a new chat message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewMessage {
    /// Optional explicit message ID (UUID v4 generated when omitted).
    pub id: Option<String>,
    pub session_id: String,
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
    pub model_id: Option<String>,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub ttft_ms: Option<u64>,
    pub tokens_per_sec: Option<f64>,
    pub finish_reason: Option<String>,
    pub aborted: bool,
}

impl NewMessage {
    /// Convenience constructor for a user message.
    pub fn user(session_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            id: None,
            session_id: session_id.into(),
            role: "user".to_string(),
            content: content.into(),
            reasoning: None,
            model_id: None,
            prompt_tokens: None,
            completion_tokens: None,
            ttft_ms: None,
            tokens_per_sec: None,
            finish_reason: None,
            aborted: false,
        }
    }

    /// Convenience constructor for an assistant message.
    pub fn assistant(session_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            id: None,
            session_id: session_id.into(),
            role: "assistant".to_string(),
            content: content.into(),
            reasoning: None,
            model_id: None,
            prompt_tokens: None,
            completion_tokens: None,
            ttft_ms: None,
            tokens_per_sec: None,
            finish_reason: None,
            aborted: false,
        }
    }
}

/// Full-text search hit returned by FTS5 chat search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatSearchHit {
    pub session_id: String,
    pub session_title: String,
    pub message_id: String,
    pub role: String,
    /// Highlighted snippet produced by SQLite FTS5 `snippet()`.
    pub snippet: String,
    pub created_at_ms: i64,
    /// BM25 relevance score (lower / more negative is more relevant in SQLite FTS5).
    pub rank: f64,
}

/// Cached local `.gguf` model record indexed in SQLite for fast UI startup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalModelRecord {
    pub path: String,
    pub file_name: String,
    pub display_name: String,
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub parameter_count: Option<u64>,
    pub context_length: Option<u32>,
    pub total_size_bytes: u64,
    pub modified_unix_secs: Option<u64>,
    pub metadata_json: String,
    pub last_scanned_at_ms: i64,
}

/// Generic key-value setting record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettingRecord {
    pub key: String,
    pub value_json: String,
    pub updated_at_ms: i64,
}
