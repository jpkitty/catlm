use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Unified result alias used across `catlm-core` and downstream crates.
pub type Result<T> = std::result::Result<T, CatLmError>;

/// Unified error type for `catlm-core`.
#[derive(Debug, Error)]
pub enum CatLmError {
    /// Failed to read a configuration file from disk.
    #[error("failed to read config file at {path}: {source}")]
    ConfigRead {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Failed to write a configuration file to disk.
    #[error("failed to write config file at {path}: {source}")]
    ConfigWrite {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Failed to parse a configuration file's JSON payload.
    #[error("failed to parse config file at {path}: {source}")]
    ConfigParse {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    /// Configuration values failed semantic validation.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Hardware probe encountered a non-recoverable error.
    #[error("hardware probe failed: {0}")]
    HardwareProbe(String),

    /// Model memory specification is invalid (e.g., zero size or invalid geometry).
    #[error("invalid model specification: {0}")]
    InvalidModelSpec(String),

    /// Generic I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Generic JSON serialization/deserialization error.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}

/// Machine-readable error payload suitable for Tauri IPC and HTTP JSON responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorPayload {
    pub code: String,
    pub message: String,
}

impl CatLmError {
    /// Returns a stable, snake_case error code for IPC and API consumers.
    pub fn code(&self) -> &'static str {
        match self {
            Self::ConfigRead { .. } => "config_read_error",
            Self::ConfigWrite { .. } => "config_write_error",
            Self::ConfigParse { .. } => "config_parse_error",
            Self::InvalidConfig(_) => "invalid_config",
            Self::HardwareProbe(_) => "hardware_probe_error",
            Self::InvalidModelSpec(_) => "invalid_model_spec",
            Self::Io(_) => "io_error",
            Self::Serialization(_) => "serialization_error",
        }
    }

    /// Converts this error into a serializable payload.
    pub fn to_payload(&self) -> ErrorPayload {
        ErrorPayload {
            code: self.code().to_string(),
            message: self.to_string(),
        }
    }
}
