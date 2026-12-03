//! `catlm-engine`: Managed `llama-server` sidecar lifecycle, cross-platform OS orphan
//! protection (Win32 Job Object / Unix `setpgid` + `PR_SET_PDEATHSIG`), `/health`
//! readiness polling, and cancellable SSE streaming client for CatLM.

pub mod binary;
pub mod client;
pub mod error;
pub mod manager;
pub mod process_guard;
pub mod types;
pub mod updater;

pub use binary::{
    build_server_args, default_managed_bin_dir, resolve_binary, ENV_LLAMA_SERVER_BIN,
    LLAMA_SERVER_BIN_NAME,
};
pub use client::{
    build_loopback_client, check_health, stream_chat_completion, ChatStream, HealthStatus,
};
pub use error::{EngineError, Result};
pub use manager::EngineManager;
pub use types::{
    ActiveModelInfo, ChatCompletionRequest, ChatMessage, EngineConfig, EngineEndpoint,
    EngineEndpointInfo, EngineState, LoadOptions, StreamChunk, StreamOptions, TokenUsage,
    DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT, DEFAULT_HEALTH_POLL_INTERVAL, DEFAULT_STARTUP_TIMEOUT,
    GPU_LAYERS_ALL,
};
pub use updater::{
    select_best_asset, EngineInstallProgress, EngineManifest, EngineReleaseInfo,
    EngineUpdateStatus, EngineUpdater, InstallPhase, InstalledEngineInfo, PlatformTarget,
    ReleaseAsset, TargetArch, TargetOs, DEFAULT_LLAMA_CPP_RELEASE_URL, ENGINE_MANIFEST_FILE,
};
