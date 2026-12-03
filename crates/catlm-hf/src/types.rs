use std::path::PathBuf;

use catlm_core::FitEstimate;
use serde::{Deserialize, Serialize};

/// Sort order for Hugging Face Hub GGUF model searches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HfSort {
    #[default]
    Downloads,
    Likes,
    LastModified,
    Trending,
}

impl HfSort {
    /// Returns the query string value expected by the Hugging Face `/api/models` endpoint.
    pub fn as_api_param(self) -> &'static str {
        match self {
            Self::Downloads => "downloads",
            Self::Likes => "likes",
            Self::LastModified => "lastModified",
            Self::Trending => "trendingScore",
        }
    }
}

/// Search parameters for browsing GGUF repositories on Hugging Face Hub.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HfSearchQuery {
    /// Free-text search query (e.g., `"qwen2.5"`, `"llama 3"`, `"bartowski"`).
    #[serde(default)]
    pub query: String,
    /// Maximum number of repositories to return (clamped to `1..=50`, default `20`).
    pub limit: Option<usize>,
    /// Sort criterion (defaults to `Downloads`).
    pub sort: Option<HfSort>,
    /// Optional author/organization filter (e.g., `"bartowski"`, `"Qwen"`).
    pub author: Option<String>,
}

/// Summary of a Hugging Face repository containing GGUF weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfRepoSummary {
    /// Full repository ID (e.g., `"Qwen/Qwen2.5-7B-Instruct-GGUF"`).
    pub repo_id: String,
    /// Repository owner/organization.
    pub author: String,
    /// Short model name without owner prefix.
    pub name: String,
    /// Total download count reported by HF Hub.
    pub downloads: u64,
    /// Total likes reported by HF Hub.
    pub likes: u64,
    /// Repository tags (e.g., `"gguf"`, `"conversational"`, `"qwen2"`).
    pub tags: Vec<String>,
    /// ISO-8601 timestamp of last update, if provided.
    pub last_modified: Option<String>,
    /// Whether the repository requires accepting a license / HF token.
    pub gated: bool,
    /// Pipeline tag (e.g., `"text-generation"`), if provided.
    pub pipeline_tag: Option<String>,
}

/// File-level GGUF entry inside a Hugging Face repository, paired with optional
/// hardware compatibility fit estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HfGgufFile {
    /// Repository ID owning this file.
    pub repo_id: String,
    /// Revision/branch (typically `"main"`).
    pub revision: String,
    /// Relative path inside the repository (e.g., `"qwen2.5-7b-instruct-q4_k_m.gguf"`).
    pub rfilename: String,
    /// Sanitized local filename to save under `models_dir`.
    pub local_filename: String,
    /// File size in bytes (from LFS metadata when available).
    pub size_bytes: u64,
    /// Expected lowercase hex SHA-256 digest from Git LFS OID, if available.
    pub sha256: Option<String>,
    /// Parsed quantization tag (e.g., `"Q4_K_M"`, `"Q8_0"`, `"IQ4_XS"`), if detected.
    pub quantization: Option<String>,
    /// Direct resolve URL for HTTP GET / Range download.
    pub download_url: String,
    /// Estimated memory compatibility on the current host hardware.
    pub fit: Option<FitEstimate>,
}

/// Listing of all `.gguf` files found in a Hugging Face repository.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HfRepoFiles {
    pub repo_id: String,
    pub revision: String,
    pub files: Vec<HfGgufFile>,
}

/// Lifecycle state of a resumable model download job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadStatus {
    Queued,
    Downloading,
    Paused,
    Verifying,
    Completed,
    Failed,
    Cancelled,
}

impl DownloadStatus {
    /// Returns `true` if the job is currently occupying or waiting for a worker slot.
    pub fn is_active(self) -> bool {
        matches!(self, Self::Queued | Self::Downloading | Self::Verifying)
    }

    /// Returns `true` if the job is in a terminal state that can be cleared from the queue.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

/// Parameters to enqueue a resumable GGUF download.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadRequest {
    /// Repository ID (e.g., `"bartowski/Llama-3.2-3B-Instruct-GGUF"`).
    pub repo_id: String,
    /// Relative path of the `.gguf` file inside the repository.
    pub rfilename: String,
    /// Optional git revision (defaults to `"main"`).
    pub revision: Option<String>,
    /// Target directory where the final `.gguf` file will be atomically placed.
    pub destination_dir: PathBuf,
    /// Expected file size in bytes (used for progress and final verification).
    pub expected_size: Option<u64>,
    /// Expected lowercase hex SHA-256 digest (verified before atomic rename).
    pub expected_sha256: Option<String>,
    /// Optional explicit download URL (defaults to HF resolve URL; useful for mirrors/tests).
    pub url_override: Option<String>,
}

/// Live snapshot of a download job emitted over IPC (throttled to ~150 ms during transfer).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownloadJobSnapshot {
    pub id: String,
    pub repo_id: String,
    pub rfilename: String,
    pub local_filename: String,
    pub revision: String,
    pub url: String,
    pub destination_path: PathBuf,
    pub part_path: PathBuf,
    pub status: DownloadStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub expected_sha256: Option<String>,
    pub etag: Option<String>,
    pub speed_bytes_per_sec: f64,
    pub eta_secs: Option<u64>,
    pub error: Option<String>,
    pub updated_at_ms: u64,
}
