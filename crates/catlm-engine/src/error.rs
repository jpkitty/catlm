use std::path::PathBuf;
use std::time::Duration;

use catlm_core::ErrorPayload;
use thiserror::Error;

/// Unified result alias for `catlm-engine`.
pub type Result<T> = std::result::Result<T, EngineError>;

/// Errors produced by `catlm-engine` during binary resolution, sidecar lifecycle
/// management, health polling, or SSE inference streaming.
#[derive(Debug, Error)]
pub enum EngineError {
    /// Could not locate a `llama-server` executable in any configured or standard location.
    #[error("llama-server binary not found (searched: {})", format_paths(.0))]
    BinaryNotFound(Vec<PathBuf>),

    /// Requested `.gguf` model file does not exist or is not a regular file.
    #[error("model file not found or not a regular file: {0}")]
    ModelNotFound(PathBuf),

    /// Caller supplied invalid model load options (e.g., zero context length or threads).
    #[error("invalid model load configuration: {0}")]
    InvalidLoadConfig(String),

    /// Failed to bind an ephemeral loopback TCP port for the sidecar.
    #[error("failed to allocate ephemeral loopback port: {0}")]
    PortAllocationFailed(#[source] std::io::Error),

    /// Failed to spawn the `llama-server` child process.
    #[error("failed to spawn llama-server at {binary}: {source}")]
    SpawnFailed {
        binary: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Failed to attach OS-level orphan protection (Win32 Job Object or Unix guard).
    #[error("failed to attach OS process guard: {0}")]
    ProcessGuardFailed(String),

    /// Sidecar did not become healthy within the configured startup timeout.
    #[error("llama-server did not become ready within {timeout:?}{}", format_stderr(.last_stderr))]
    StartupTimeout {
        timeout: Duration,
        last_stderr: String,
    },

    /// Sidecar exited unexpectedly while starting up.
    #[error("llama-server exited early (status: {status:?}){}", format_stderr(.last_stderr))]
    ProcessExitedEarly {
        status: Option<i32>,
        last_stderr: String,
    },

    /// An inference or endpoint request was made while no model is loaded.
    #[error("CatLM is napping: no model is currently loaded")]
    NotLoaded,

    /// Operation was cancelled via a `CancellationToken`.
    #[error("operation cancelled")]
    Cancelled,

    /// Upstream HTTP transport error while talking to `llama-server`.
    #[error("upstream HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    /// `llama-server` returned a non-2xx HTTP status code.
    #[error("llama-server returned HTTP {status}: {body}")]
    UpstreamStatus { status: u16, body: String },

    /// Failed to parse an SSE frame or JSON payload from `llama-server`.
    #[error("failed to parse SSE payload: {0}")]
    SseParse(String),

    /// No compatible prebuilt `llama-server` release asset matched this platform/backend.
    #[error("no compatible llama-server release asset found for {platform} ({backend})")]
    UpdateAssetNotFound { platform: String, backend: String },

    /// Downloaded engine archive SHA-256 did not match expected checksum.
    #[error("engine archive checksum mismatch: expected {expected}, got {actual}")]
    ChecksumMismatch { expected: String, actual: String },

    /// Failed to extract the downloaded engine archive.
    #[error("failed to extract engine archive: {0}")]
    ArchiveExtract(String),

    /// Archive contained a path traversal or unsafe path entry (Zip Slip protection).
    #[error("archive contains unsafe path: {0}")]
    UnsafeArchivePath(String),

    /// Engine is currently running and must be unloaded before replacing the binary.
    #[error("cannot update llama-server while a model is loaded; unload the model first")]
    EngineBusy,

    /// Generic I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl EngineError {
    /// Returns a stable, snake_case error code for IPC and API consumers.
    pub fn code(&self) -> &'static str {
        match self {
            Self::BinaryNotFound(_) => "engine_binary_not_found",
            Self::ModelNotFound(_) => "engine_model_not_found",
            Self::InvalidLoadConfig(_) => "engine_invalid_load_config",
            Self::PortAllocationFailed(_) => "engine_port_allocation_failed",
            Self::SpawnFailed { .. } => "engine_spawn_failed",
            Self::ProcessGuardFailed(_) => "engine_process_guard_failed",
            Self::StartupTimeout { .. } => "engine_startup_timeout",
            Self::ProcessExitedEarly { .. } => "engine_process_exited_early",
            Self::NotLoaded => "engine_not_loaded",
            Self::Cancelled => "engine_cancelled",
            Self::Http(_) => "engine_http_error",
            Self::UpstreamStatus { .. } => "engine_upstream_status",
            Self::SseParse(_) => "engine_sse_parse_error",
            Self::UpdateAssetNotFound { .. } => "engine_update_asset_not_found",
            Self::ChecksumMismatch { .. } => "engine_checksum_mismatch",
            Self::ArchiveExtract(_) => "engine_archive_extract_error",
            Self::UnsafeArchivePath(_) => "engine_unsafe_archive_path",
            Self::EngineBusy => "engine_busy",
            Self::Io(_) => "engine_io_error",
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

fn format_paths(paths: &[PathBuf]) -> String {
    if paths.is_empty() {
        return "<none>".to_string();
    }
    paths
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_stderr(stderr: &str) -> String {
    let trimmed = stderr.trim();
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("; last stderr: {trimmed}")
    }
}
