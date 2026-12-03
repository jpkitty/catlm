//! `catlm-hf`: Hugging Face Hub GGUF browser, hardware-fit badge estimator, and
//! concurrent resumable HTTP `Range` + `ETag` downloader with 256 KiB buffered writes,
//! SHA-256 verification, atomic rename, and cross-restart `.part` recovery.

pub mod client;
pub mod downloader;
pub mod error;
pub mod quant;
pub mod types;

pub use client::{HfClient, HfClientConfig, DEFAULT_HF_BASE_URL};
pub use downloader::{
    DownloadManager, DownloadManagerConfig, DEFAULT_PROGRESS_THROTTLE, DEFAULT_WRITE_BUFFER_BYTES,
};
pub use error::{HfError, Result};
pub use quant::{extract_quantization, is_gguf_file, sanitize_local_filename, validate_repo_id};
pub use types::{
    DownloadJobSnapshot, DownloadRequest, DownloadStatus, HfGgufFile, HfRepoFiles, HfRepoSummary,
    HfSearchQuery, HfSort,
};
