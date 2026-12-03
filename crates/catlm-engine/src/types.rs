use std::fmt;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use catlm_core::config::{
    GpuLayerMode, InferenceDefaults, KvCacheType, MAX_BATCH_SIZE, MAX_CONTEXT_LENGTH,
    MIN_BATCH_SIZE, MIN_CONTEXT_LENGTH,
};
use serde::{Deserialize, Serialize};

use crate::error::{EngineError, Result};

/// Default timeout to wait for `llama-server` `/health` to report ready.
pub const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(120);

/// Default interval between `/health` polls during sidecar startup.
pub const DEFAULT_HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Default grace period for a sidecar to exit cleanly before force-killing.
pub const DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Value passed to `-ngl` when offloading all transformer layers to the GPU.
pub const GPU_LAYERS_ALL: u32 = 999;

/// Lock-free broadcast state of the managed `llama-server` engine.
///
/// Intentionally excludes the per-launch session `--api-key` so it can be safely
/// serialized over Tauri IPC, logged, or exposed in status endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum EngineState {
    /// No model is loaded and no `llama-server` process is running.
    #[default]
    Napping,
    /// `llama-server` has been spawned and is loading model weights / warming up.
    Waking {
        model: ActiveModelInfo,
        started_at_ms: u64,
    },
    /// `llama-server` passed `/health` and is ready to serve inference requests.
    Purring {
        model: ActiveModelInfo,
        endpoint: EngineEndpointInfo,
        loaded_at_ms: u64,
    },
    /// The engine failed to start or crashed unexpectedly while running.
    Error {
        message: String,
        last_stderr: Option<String>,
        failed_at_ms: u64,
    },
}

impl EngineState {
    /// Returns `true` when the engine is ready to serve requests.
    pub fn is_purring(&self) -> bool {
        matches!(self, Self::Purring { .. })
    }

    /// Returns `true` when no model is loaded.
    pub fn is_napping(&self) -> bool {
        matches!(self, Self::Napping)
    }

    /// Returns `true` when the engine is currently loading a model.
    pub fn is_waking(&self) -> bool {
        matches!(self, Self::Waking { .. })
    }

    /// Returns the active model metadata if currently `Waking` or `Purring`.
    pub fn active_model(&self) -> Option<&ActiveModelInfo> {
        match self {
            Self::Waking { model, .. } | Self::Purring { model, .. } => Some(model),
            Self::Napping | Self::Error { .. } => None,
        }
    }
}

/// Public metadata describing the model currently loaded (or loading) in `llama-server`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveModelInfo {
    /// Path to the `.gguf` file on disk.
    pub model_path: PathBuf,
    /// Human/API model identifier (passed as `--alias` and reported in `/v1/models`).
    pub model_id: String,
    /// Resolved `-ngl` value passed to `llama-server`.
    pub gpu_layers: u32,
    /// Context window size (`-c`).
    pub context_length: u32,
    /// CPU thread count (`-t`), if explicitly configured.
    pub threads: Option<u32>,
    /// Prompt evaluation batch size (`-b`).
    pub batch_size: u32,
    /// Whether Flash Attention (`-fa`) is enabled.
    pub flash_attention: bool,
    /// KV cache quantization format.
    pub kv_cache_type: KvCacheType,
}

/// Public connection metadata for the active sidecar (excludes bearer secret).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineEndpointInfo {
    /// Loopback base URL, e.g. `http://127.0.0.1:54321`.
    pub base_url: String,
    /// Ephemeral loopback TCP port.
    pub port: u16,
    /// OS process ID of the `llama-server` child process.
    pub pid: u32,
}

/// Internal connection handle for the active sidecar, including its per-launch
/// session bearer key. `Debug` intentionally redacts `api_key`.
#[derive(Clone, PartialEq, Eq)]
pub struct EngineEndpoint {
    pub base_url: String,
    pub port: u16,
    pub pid: u32,
    pub api_key: String,
    pub model_id: String,
}

impl EngineEndpoint {
    /// Returns the public, secret-free view of this endpoint.
    pub fn public_info(&self) -> EngineEndpointInfo {
        EngineEndpointInfo {
            base_url: self.base_url.clone(),
            port: self.port,
            pid: self.pid,
        }
    }

    /// Returns `{base_url}/health`.
    pub fn health_url(&self) -> String {
        format!("{}/health", self.base_url)
    }

    /// Returns `{base_url}/v1/chat/completions`.
    pub fn chat_completions_url(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url)
    }

    /// Returns `{base_url}/v1/models`.
    pub fn models_url(&self) -> String {
        format!("{}/v1/models", self.base_url)
    }

    /// Returns the `Authorization` header value (`Bearer <api_key>`).
    pub fn bearer_header(&self) -> String {
        format!("Bearer {}", self.api_key)
    }
}

impl fmt::Debug for EngineEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineEndpoint")
            .field("base_url", &self.base_url)
            .field("port", &self.port)
            .field("pid", &self.pid)
            .field("model_id", &self.model_id)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

/// Parameters controlling how a `.gguf` model is loaded into `llama-server`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadOptions {
    /// Path to the `.gguf` model file.
    pub model_path: PathBuf,
    /// Optional explicit model identifier (defaults to the `.gguf` filename stem).
    pub model_id: Option<String>,
    /// GPU layer offload strategy (`Auto`, `All`, `CpuOnly`, `Exact(n)`).
    pub gpu_layers: GpuLayerMode,
    /// Recommended GPU layers from `catlm_core::FitEstimate`, used when `gpu_layers` is `Auto`.
    pub recommended_gpu_layers: Option<u32>,
    /// Context window size (`-c`).
    pub context_length: u32,
    /// CPU thread count (`-t`). `None` lets `llama-server` auto-detect.
    pub threads: Option<u32>,
    /// Prompt evaluation batch size (`-b`).
    pub batch_size: u32,
    /// Enable Flash Attention (`-fa`).
    pub flash_attention: bool,
    /// Lock model weights in RAM (`--mlock`).
    pub mlock: bool,
    /// KV cache quantization format (`-ctk` / `-ctv`).
    pub kv_cache_type: KvCacheType,
    /// Additional raw CLI arguments forwarded to `llama-server`.
    pub extra_args: Vec<String>,
    /// Maximum duration to wait for `/health` to return HTTP 200.
    pub startup_timeout: Duration,
    /// Polling interval for `/health` checks during startup.
    pub health_poll_interval: Duration,
    /// Grace period for clean shutdown before force-killing the process tree.
    pub graceful_shutdown_timeout: Duration,
}

impl LoadOptions {
    /// Builds `LoadOptions` for `model_path` from `catlm_core::InferenceDefaults`.
    pub fn from_defaults(model_path: impl Into<PathBuf>, defaults: &InferenceDefaults) -> Self {
        Self {
            model_path: model_path.into(),
            model_id: None,
            gpu_layers: defaults.gpu_layers,
            recommended_gpu_layers: None,
            context_length: defaults.context_length,
            threads: defaults.threads,
            batch_size: defaults.batch_size,
            flash_attention: defaults.flash_attention,
            mlock: defaults.mlock,
            kv_cache_type: defaults.kv_cache_type,
            extra_args: Vec::new(),
            startup_timeout: DEFAULT_STARTUP_TIMEOUT,
            health_poll_interval: DEFAULT_HEALTH_POLL_INTERVAL,
            graceful_shutdown_timeout: DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT,
        }
    }

    /// Resolves the numeric `-ngl` layer count from `gpu_layers` and `recommended_gpu_layers`.
    pub fn resolved_gpu_layers(&self) -> u32 {
        match self.gpu_layers {
            GpuLayerMode::Auto => self.recommended_gpu_layers.unwrap_or(GPU_LAYERS_ALL),
            GpuLayerMode::All => GPU_LAYERS_ALL,
            GpuLayerMode::CpuOnly => 0,
            GpuLayerMode::Exact(layers) => layers,
        }
    }

    /// Resolves the API model identifier (`model_id` or the `.gguf` file stem).
    pub fn resolved_model_id(&self) -> String {
        if let Some(id) = &self.model_id {
            let trimmed = id.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        self.model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("catlm-model")
            .to_string()
    }

    /// Validates semantic invariants before spawning `llama-server`.
    pub fn validate(&self) -> Result<()> {
        if self.model_path.as_os_str().is_empty() {
            return Err(EngineError::InvalidLoadConfig(
                "model_path must not be empty".to_string(),
            ));
        }
        if !self.model_path.is_file() {
            return Err(EngineError::ModelNotFound(self.model_path.clone()));
        }
        if !(MIN_CONTEXT_LENGTH..=MAX_CONTEXT_LENGTH).contains(&self.context_length) {
            return Err(EngineError::InvalidLoadConfig(format!(
                "context_length {} must be in {MIN_CONTEXT_LENGTH}..={MAX_CONTEXT_LENGTH}",
                self.context_length
            )));
        }
        if let Some(threads) = self.threads {
            if threads == 0 {
                return Err(EngineError::InvalidLoadConfig(
                    "threads must be >= 1 when explicitly set".to_string(),
                ));
            }
        }
        if !(MIN_BATCH_SIZE..=MAX_BATCH_SIZE).contains(&self.batch_size) {
            return Err(EngineError::InvalidLoadConfig(format!(
                "batch_size {} must be in {MIN_BATCH_SIZE}..={MAX_BATCH_SIZE}",
                self.batch_size
            )));
        }
        if self.startup_timeout.is_zero() {
            return Err(EngineError::InvalidLoadConfig(
                "startup_timeout must be non-zero".to_string(),
            ));
        }
        if self.health_poll_interval.is_zero() {
            return Err(EngineError::InvalidLoadConfig(
                "health_poll_interval must be non-zero".to_string(),
            ));
        }
        Ok(())
    }

    /// Builds the public `ActiveModelInfo` snapshot for `EngineState`.
    pub fn to_active_model_info(&self) -> ActiveModelInfo {
        ActiveModelInfo {
            model_path: self.model_path.clone(),
            model_id: self.resolved_model_id(),
            gpu_layers: self.resolved_gpu_layers(),
            context_length: self.context_length,
            threads: self.threads,
            batch_size: self.batch_size,
            flash_attention: self.flash_attention,
            kv_cache_type: self.kv_cache_type,
        }
    }
}

/// Top-level configuration for `EngineManager`.
#[derive(Debug, Clone, Default)]
pub struct EngineConfig {
    /// Optional explicit path to the `llama-server` executable.
    pub binary_path: Option<PathBuf>,
    /// Additional candidate directories to search when resolving `llama-server`.
    pub extra_search_dirs: Vec<PathBuf>,
}

/// Single chat message in OpenAI format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

/// OpenAI-compatible streaming chat completion request sent to `llama-server`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    /// Always forced to `true` by the streaming client.
    #[serde(default = "default_stream_true")]
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
}

fn default_stream_true() -> bool {
    true
}

/// OpenAI `stream_options` payload to request token usage in the final SSE frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamOptions {
    pub include_usage: bool,
}

impl ChatCompletionRequest {
    /// Creates a streaming chat completion request with sensible defaults.
    pub fn new(messages: Vec<ChatMessage>) -> Self {
        Self {
            model: None,
            messages,
            temperature: None,
            top_p: None,
            max_tokens: None,
            stop: None,
            stream: true,
            stream_options: Some(StreamOptions {
                include_usage: true,
            }),
        }
    }
}

/// Token accounting reported by `llama-server` on completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// A single streamed event emitted by `EngineManager::stream_chat`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamChunk {
    /// Incremental assistant text content delta (if present in this frame).
    pub delta: String,
    /// Incremental reasoning/thinking text delta (for reasoning models, if present).
    pub reasoning_delta: Option<String>,
    /// Finish reason (`"stop"`, `"length"`, etc.) once generation finishes.
    pub finish_reason: Option<String>,
    /// Token usage statistics, typically emitted on the final chunk.
    pub usage: Option<TokenUsage>,
    /// Time to first non-empty token in milliseconds (populated on the first token chunk).
    pub ttft_ms: Option<u64>,
    /// Live generation throughput estimate (tokens/sec) once generation progresses.
    pub tokens_per_sec: Option<f64>,
    /// Indicates the terminal `[DONE]` marker was received.
    pub done: bool,
}

/// Returns the current wall-clock timestamp in milliseconds since the Unix epoch.
pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
