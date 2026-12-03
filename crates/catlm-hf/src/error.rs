use catlm_core::ErrorPayload;
use thiserror::Error;

/// Unified result alias for `catlm-hf`.
pub type Result<T> = std::result::Result<T, HfError>;

/// Errors produced by Hugging Face Hub queries and resumable GGUF downloads.
#[derive(Debug, Error)]
pub enum HfError {
    /// Transport or HTTP client error.
    #[error("HTTP request failed: {0}")]
    Http(#[from] reqwest::Error),

    /// Non-success HTTP response returned by Hugging Face or a mirror.
    #[error("Hugging Face API returned HTTP {status} for {url}: {body}")]
    ApiStatus {
        status: u16,
        url: String,
        body: String,
    },

    /// Invalid repository identifier (expected `owner/repo`).
    #[error("invalid Hugging Face repo id '{0}' (expected 'owner/repo')")]
    InvalidRepoId(String),

    /// Invalid or unsafe filename (e.g., path traversal or illegal characters).
    #[error("invalid filename '{0}'")]
    InvalidFilename(String),

    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization/deserialization error.
    #[error("JSON error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// Downloaded file byte length did not match expected size.
    #[error("downloaded size mismatch: expected {expected} bytes, got {actual} bytes")]
    SizeMismatch { expected: u64, actual: u64 },

    /// Downloaded file SHA-256 digest did not match LFS OID.
    #[error("SHA-256 checksum mismatch: expected {expected}, got {actual}")]
    ChecksumMismatch { expected: String, actual: String },

    /// Requested download job ID does not exist.
    #[error("download job '{0}' not found")]
    JobNotFound(String),

    /// A download for the same destination path is already active or queued.
    #[error("download for '{0}' is already in progress")]
    AlreadyActive(String),

    /// Download was cancelled by user or shutdown.
    #[error("download cancelled")]
    Cancelled,
}

impl HfError {
    /// Returns a stable, snake_case error code for IPC consumers.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Http(_) => "hf_http_error",
            Self::ApiStatus {
                status: 401 | 403, ..
            } => "hf_auth_required",
            Self::ApiStatus { status: 404, .. } => "hf_not_found",
            Self::ApiStatus { status: 429, .. } => "hf_rate_limited",
            Self::ApiStatus { .. } => "hf_api_status",
            Self::InvalidRepoId(_) => "invalid_repo_id",
            Self::InvalidFilename(_) => "invalid_filename",
            Self::Io(_) => "hf_io_error",
            Self::Serialization(_) => "hf_serialization_error",
            Self::SizeMismatch { .. } => "download_size_mismatch",
            Self::ChecksumMismatch { .. } => "download_checksum_mismatch",
            Self::JobNotFound(_) => "download_job_not_found",
            Self::AlreadyActive(_) => "download_already_active",
            Self::Cancelled => "download_cancelled",
        }
    }

    /// Converts this error into a serializable IPC payload.
    pub fn to_payload(&self) -> ErrorPayload {
        ErrorPayload {
            code: self.code().to_string(),
            message: self.to_string(),
        }
    }
}
