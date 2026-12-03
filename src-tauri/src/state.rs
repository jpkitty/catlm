use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use catlm_core::config::default_config_path;
use catlm_core::{probe_hardware, AppConfig, GpuBackend, HardwareProfile};
use catlm_db::{default_db_path, ChatMessageRecord, Database, NewMessage};
use catlm_engine::{
    ChatCompletionRequest, ChatMessage, EngineConfig, EngineInstallProgress, EngineManager,
    EngineReleaseInfo, EngineState, EngineUpdateStatus, EngineUpdater, InstalledEngineInfo,
    LoadOptions, TokenUsage,
};
use catlm_gguf::{scan_directory, ScanOptions, ScanResult};
use catlm_hf::{
    DownloadJobSnapshot, DownloadManager, DownloadRequest, HfClient, HfRepoFiles, HfRepoSummary,
    HfSearchQuery,
};
use catlm_server::{ApiGateway, GatewayHandle, TelemetrySnapshot, UpstreamProvider};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};
use tokio::sync::{Mutex, RwLock};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};
use uuid::Uuid;

use crate::error::{IpcError, IpcResult};

/// Streaming event pushed to the frontend over `tauri::ipc::Channel<ChatStreamEvent>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", content = "data", rename_all = "snake_case")]
pub enum ChatStreamEvent {
    /// Emitted immediately after the user message is persisted and generation starts.
    Started {
        request_id: String,
        session_id: String,
        user_message: ChatMessageRecord,
        model_id: String,
    },
    /// Incremental token/reasoning delta emitted as SSE frames arrive.
    Delta {
        request_id: String,
        delta: String,
        reasoning_delta: Option<String>,
        ttft_ms: Option<u64>,
        tokens_per_sec: Option<f64>,
    },
    /// Generation completed normally and the assistant message was persisted once.
    Finished {
        request_id: String,
        assistant_message: ChatMessageRecord,
        usage: Option<TokenUsage>,
    },
    /// Generation was cancelled via `abort_generation` (partial response persisted if non-empty).
    Aborted {
        request_id: String,
        assistant_message: Option<ChatMessageRecord>,
    },
    /// Generation failed mid-stream or before starting.
    Error {
        request_id: String,
        code: String,
        message: String,
    },
}

/// Optional sampling parameters for a streaming chat request.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatRequestOptions {
    pub request_id: Option<String>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<u32>,
    pub stop: Option<Vec<String>>,
}

/// Public snapshot of the local OpenAI-compatible HTTP gateway status.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatewayStatus {
    pub running: bool,
    pub base_url: Option<String>,
    pub host: String,
    pub port: u16,
    pub enabled: bool,
    pub telemetry: Option<TelemetrySnapshot>,
}

/// Input payload for starting a Hugging Face GGUF download from the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartDownloadInput {
    pub repo_id: String,
    pub rfilename: String,
    pub revision: Option<String>,
    pub destination_dir: Option<PathBuf>,
    pub expected_size: Option<u64>,
    pub expected_sha256: Option<String>,
    pub url_override: Option<String>,
}

/// Snapshot of the local `llama-server` runtime installation and hardware backend recommendation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineBinaryStatus {
    pub installed: Option<InstalledEngineInfo>,
    pub recommended_backend: GpuBackend,
    pub managed_bin_dir: PathBuf,
}

/// Live process memory & Cat Nap tray diagnostics for auditing overhead.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessMemoryStats {
    pub app_pid: u32,
    pub app_rss_bytes: u64,
    pub sidecar_pid: Option<u32>,
    pub sidecar_rss_bytes: Option<u64>,
    pub tray_available: bool,
    pub minimize_to_tray: bool,
}

/// Shared application state managed by Tauri (`Arc<AppState>`).
pub struct AppState {
    config_path: PathBuf,
    config: RwLock<AppConfig>,
    hardware: RwLock<HardwareProfile>,
    db: Database,
    engine: Arc<EngineManager>,
    updater: EngineUpdater,
    install_cancel: Mutex<Option<CancellationToken>>,
    hf_client: HfClient,
    downloads: Arc<DownloadManager>,
    gateway: Mutex<Option<GatewayHandle>>,
    active_generations: Arc<Mutex<HashMap<String, CancellationToken>>>,
    minimize_to_tray: AtomicBool,
    tray_available: AtomicBool,
    explicit_cat_nap: AtomicBool,
    is_quitting: AtomicBool,
}

impl AppState {
    /// Bootstraps production `AppState` from the platform config and SQLite paths.
    pub async fn bootstrap() -> IpcResult<Arc<Self>> {
        let config_path = default_config_path();
        let db_path = default_db_path();
        let db = Database::open(&db_path)?;

        // Prefer DB-stored config if present; fall back to JSON file or defaults.
        let config = match db.load_app_config().await? {
            Some(cfg) => cfg,
            None => {
                let file_cfg = AppConfig::load_or_default(&config_path)?;
                let _ = db.save_app_config(&file_cfg).await;
                file_cfg
            }
        };

        let hardware = tokio::task::spawn_blocking(probe_hardware)
            .await
            .map_err(|err| IpcError::internal(format!("hardware probe task failed: {err}")))?;

        let engine = Arc::new(EngineManager::new(EngineConfig::default()));
        let updater = EngineUpdater::with_defaults()?;
        let hf_client = HfClient::with_defaults()?;
        let downloads = Arc::new(DownloadManager::with_defaults()?);

        // Restore any paused/interrupted `.part.meta.json` downloads from the models directory.
        if let Err(err) = downloads.restore_from_dir(&config.models_dir).await {
            warn!(error = %err, "failed to restore pending downloads from models directory");
        }

        let minimize_to_tray = config.ui.minimize_to_tray;
        let state = Arc::new(Self {
            config_path,
            config: RwLock::new(config),
            hardware: RwLock::new(hardware),
            db,
            engine,
            updater,
            install_cancel: Mutex::new(None),
            hf_client,
            downloads,
            gateway: Mutex::new(None),
            active_generations: Arc::new(Mutex::new(HashMap::new())),
            minimize_to_tray: AtomicBool::new(minimize_to_tray),
            tray_available: AtomicBool::new(false),
            explicit_cat_nap: AtomicBool::new(false),
            is_quitting: AtomicBool::new(false),
        });

        if state.config().await.api.enabled {
            if let Err(err) = state.start_gateway().await {
                warn!(error = %err, "failed to auto-start local API gateway on startup");
            }
        }

        Ok(state)
    }

    /// Creates an isolated `AppState` for integration tests using explicit config, DB, and engine.
    pub fn for_testing(
        config_path: PathBuf,
        config: AppConfig,
        hardware: HardwareProfile,
        db: Database,
        engine: Arc<EngineManager>,
    ) -> Arc<Self> {
        let hf_client = HfClient::with_defaults().expect("default HfClient");
        let downloads = Arc::new(DownloadManager::with_defaults().expect("default DownloadManager"));
        let updater = EngineUpdater::with_defaults().expect("default EngineUpdater");
        let minimize_to_tray = config.ui.minimize_to_tray;
        Arc::new(Self {
            config_path,
            config: RwLock::new(config),
            hardware: RwLock::new(hardware),
            db,
            engine,
            updater,
            install_cancel: Mutex::new(None),
            hf_client,
            downloads,
            gateway: Mutex::new(None),
            active_generations: Arc::new(Mutex::new(HashMap::new())),
            minimize_to_tray: AtomicBool::new(minimize_to_tray),
            tray_available: AtomicBool::new(false),
            explicit_cat_nap: AtomicBool::new(false),
            is_quitting: AtomicBool::new(false),
        })
    }

    pub fn db(&self) -> &Database {
        &self.db
    }

    pub fn engine(&self) -> &Arc<EngineManager> {
        &self.engine
    }

    pub fn downloads(&self) -> &Arc<DownloadManager> {
        &self.downloads
    }

    pub async fn config(&self) -> AppConfig {
        self.config.read().await.clone()
    }

    pub async fn hardware(&self) -> HardwareProfile {
        self.hardware.read().await.clone()
    }

    /// Re-runs the cross-platform CPU/RAM/GPU/VRAM probe on a blocking thread and caches it.
    pub async fn refresh_hardware(&self) -> IpcResult<HardwareProfile> {
        let profile = tokio::task::spawn_blocking(probe_hardware)
            .await
            .map_err(|err| IpcError::internal(format!("hardware probe task failed: {err}")))?;
        *self.hardware.write().await = profile.clone();
        Ok(profile)
    }

    /// Validates, persists (both SQLite and atomic JSON file), and updates the active `AppConfig`.
    ///
    /// Automatically restarts or stops the local HTTP gateway if `api` settings changed.
    pub async fn update_config(&self, next: AppConfig) -> IpcResult<AppConfig> {
        next.validate()?;

        let prev_api = self.config.read().await.api.clone();

        // Persist to SQLite and atomic JSON file.
        self.db.save_app_config(&next).await?;
        let path = self.config_path.clone();
        let next_for_disk = next.clone();
        tokio::task::spawn_blocking(move || next_for_disk.save_to_path(&path))
            .await
            .map_err(|err| IpcError::internal(format!("config save task failed: {err}")))??;

        *self.config.write().await = next.clone();
        self.minimize_to_tray
            .store(next.ui.minimize_to_tray, Ordering::Release);

        if prev_api != next.api {
            self.restart_gateway().await?;
        }

        Ok(next)
    }

    /// Scans the configured (or overridden) models directory for `.gguf` files,
    /// computes memory-fit estimates against the cached hardware profile, and syncs
    /// the SQLite `local_models` index.
    pub async fn scan_local_models(&self, dir_override: Option<PathBuf>) -> IpcResult<ScanResult> {
        let cfg = self.config().await;
        let target_dir = dir_override.unwrap_or_else(|| cfg.models_dir.clone());
        let hardware = self.hardware().await;
        let scan_opts = ScanOptions {
            context_length: cfg.inference.context_length,
            kv_cache_type: cfg.inference.kv_cache_type,
            ..ScanOptions::default()
        };

        let result =
            tokio::task::spawn_blocking(move || scan_directory(&target_dir, &hardware, &scan_opts))
                .await
                .map_err(|err| IpcError::internal(format!("model scan task failed: {err}")))??;

        self.db.sync_local_models(result.models.clone()).await?;
        Ok(result)
    }

    /// Loads a model into `EngineManager` with the given `LoadOptions`.
    pub async fn load_model(&self, options: LoadOptions) -> IpcResult<EngineState> {
        self.engine.load(options).await?;
        Ok(self.engine.state())
    }

    /// Unloads the active model and cancels any in-flight generations first.
    pub async fn unload_model(&self) -> IpcResult<EngineState> {
        self.abort_all_generations().await;
        self.engine.unload().await?;
        Ok(self.engine.state())
    }

    /// Starts the local Axum OpenAI-compatible HTTP gateway if not already running.
    pub async fn start_gateway(&self) -> IpcResult<GatewayStatus> {
        let cfg = self.config().await;
        let mut guard = self.gateway.lock().await;
        if let Some(existing) = guard.take() {
            let _ = existing.shutdown().await;
        }

        if cfg.api.enabled {
            let engine: Arc<EngineManager> = Arc::clone(&self.engine);
            let upstream: Arc<dyn UpstreamProvider> = engine;
            let handle = ApiGateway::start(&cfg.api, upstream).await?;
            info!(url = %handle.base_url(), "CatLM local API gateway started");
            *guard = Some(handle);
        }

        Ok(gateway_status_from_guard(&cfg, guard.as_ref()))
    }

    /// Restarts (or stops if disabled) the local Axum HTTP gateway using the current config.
    pub async fn restart_gateway(&self) -> IpcResult<GatewayStatus> {
        self.start_gateway().await
    }

    /// Returns the current gateway status and lock-free telemetry snapshot.
    pub async fn gateway_status(&self) -> GatewayStatus {
        let cfg = self.config().await;
        let guard = self.gateway.lock().await;
        gateway_status_from_guard(&cfg, guard.as_ref())
    }

    /// Cancels a single active streaming generation by `request_id`.
    /// Returns `true` if a matching generation was active and cancelled.
    pub async fn abort_generation(&self, request_id: &str) -> bool {
        let guard = self.active_generations.lock().await;
        if let Some(token) = guard.get(request_id) {
            token.cancel();
            true
        } else {
            false
        }
    }

    /// Cancels all active streaming generations immediately.
    pub async fn abort_all_generations(&self) -> usize {
        let guard = self.active_generations.lock().await;
        let count = guard.len();
        for token in guard.values() {
            token.cancel();
        }
        count
    }

    /// Returns the number of currently active streaming generations.
    pub async fn active_generation_count(&self) -> usize {
        self.active_generations.lock().await.len()
    }

    /// Streams a chat message in `session_id`:
    /// 1. Validates the session exists and persists the user message.
    /// 2. Builds OpenAI chat history (including optional `session.system_prompt`).
    /// 3. Registers a `CancellationToken` guarded by an RAII drop guard.
    /// 4. Streams tokens from `EngineManager::stream_chat`, forwarding each
    ///    [`ChatStreamEvent`] to `emit`.
    /// 5. Persists the assistant message **once** on completion or abort.
    pub async fn run_streaming_chat<F>(
        &self,
        session_id: String,
        user_content: String,
        options: ChatRequestOptions,
        mut emit: F,
    ) -> IpcResult<String>
    where
        F: FnMut(ChatStreamEvent) -> Result<(), String>,
    {
        if user_content.trim().is_empty() {
            return Err(IpcError::invalid_input(
                "message content must not be empty",
            ));
        }

        let session = self.db.get_session(&session_id).await?;
        let endpoint = self.engine.active_endpoint().await?;

        let request_id = options
            .request_id
            .filter(|id| !id.trim().is_empty())
            .unwrap_or_else(|| Uuid::new_v4().to_string());

        // Persist the user message first so it is never lost even if generation aborts.
        let user_message = self
            .db
            .append_message(NewMessage::user(&session.id, user_content))
            .await?;

        // Build full conversation history from SQLite.
        let history = self.db.list_messages(&session.id).await?;
        let mut messages = Vec::with_capacity(history.len() + 1);
        if let Some(sys) = session
            .system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            messages.push(ChatMessage::system(sys));
        }
        for msg in &history {
            messages.push(ChatMessage {
                role: msg.role.clone(),
                content: msg.content.clone(),
            });
        }

        let mut req = ChatCompletionRequest::new(messages);
        req.model = Some(endpoint.model_id.clone());
        req.temperature = options.temperature;
        req.top_p = options.top_p;
        req.max_tokens = options.max_tokens;
        req.stop = options.stop;

        let cancel = CancellationToken::new();
        {
            let mut active = self.active_generations.lock().await;
            active.insert(request_id.clone(), cancel.clone());
        }
        let _guard = GenerationGuard {
            request_id: request_id.clone(),
            active_generations: Arc::clone(&self.active_generations),
        };

        let _ = emit(ChatStreamEvent::Started {
            request_id: request_id.clone(),
            session_id: session.id.clone(),
            user_message,
            model_id: endpoint.model_id.clone(),
        });

        let mut stream = match self.engine.stream_chat(req, cancel.clone()).await {
            Ok(stream) => stream,
            Err(err) => {
                let ipc_err: IpcError = err.into();
                let _ = emit(ChatStreamEvent::Error {
                    request_id: request_id.clone(),
                    code: ipc_err.code.clone(),
                    message: ipc_err.message.clone(),
                });
                return Err(ipc_err);
            }
        };

        let mut full_content = String::new();
        let mut full_reasoning = String::new();
        let mut first_ttft_ms: Option<u64> = None;
        let mut last_tps: Option<f64> = None;
        let mut final_usage: Option<TokenUsage> = None;
        let mut finish_reason: Option<String> = None;
        let mut aborted = false;

        while let Some(item) = stream.next().await {
            match item {
                Ok(chunk) => {
                    if !chunk.delta.is_empty() {
                        full_content.push_str(&chunk.delta);
                    }
                    if let Some(ref r) = chunk.reasoning_delta {
                        full_reasoning.push_str(r);
                    }
                    if first_ttft_ms.is_none() {
                        first_ttft_ms = chunk.ttft_ms;
                    }
                    if chunk.tokens_per_sec.is_some() {
                        last_tps = chunk.tokens_per_sec;
                    }
                    if chunk.usage.is_some() {
                        final_usage = chunk.usage;
                    }
                    if chunk.finish_reason.is_some() {
                        finish_reason = chunk.finish_reason.clone();
                    }

                    if (!chunk.delta.is_empty() || chunk.reasoning_delta.is_some())
                        && emit(ChatStreamEvent::Delta {
                            request_id: request_id.clone(),
                            delta: chunk.delta,
                            reasoning_delta: chunk.reasoning_delta,
                            ttft_ms: chunk.ttft_ms,
                            tokens_per_sec: chunk.tokens_per_sec,
                        })
                        .is_err()
                    {
                        // Frontend channel closed (e.g. window destroyed / Cat Nap mode).
                        cancel.cancel();
                        aborted = true;
                        break;
                    }

                    if chunk.done {
                        break;
                    }
                }
                Err(catlm_engine::EngineError::Cancelled) => {
                    aborted = true;
                    break;
                }
                Err(err) => {
                    let ipc_err: IpcError = err.into();
                    let _ = emit(ChatStreamEvent::Error {
                        request_id: request_id.clone(),
                        code: ipc_err.code.clone(),
                        message: ipc_err.message.clone(),
                    });
                    return Err(ipc_err);
                }
            }
        }

        if cancel.is_cancelled() {
            aborted = true;
        }

        let reasoning_opt = if full_reasoning.is_empty() {
            None
        } else {
            Some(full_reasoning)
        };

        if aborted {
            let saved = if !full_content.is_empty() || reasoning_opt.is_some() {
                let mut msg = NewMessage::assistant(&session.id, full_content);
                msg.reasoning = reasoning_opt;
                msg.model_id = Some(endpoint.model_id);
                msg.prompt_tokens = final_usage.map(|u| u.prompt_tokens);
                msg.completion_tokens = final_usage.map(|u| u.completion_tokens);
                msg.ttft_ms = first_ttft_ms;
                msg.tokens_per_sec = last_tps;
                msg.finish_reason = Some("aborted".to_string());
                msg.aborted = true;
                Some(self.db.append_message(msg).await?)
            } else {
                None
            };

            let _ = emit(ChatStreamEvent::Aborted {
                request_id: request_id.clone(),
                assistant_message: saved,
            });
            return Ok(request_id);
        }

        let mut msg = NewMessage::assistant(&session.id, full_content);
        msg.reasoning = reasoning_opt;
        msg.model_id = Some(endpoint.model_id);
        msg.prompt_tokens = final_usage.map(|u| u.prompt_tokens);
        msg.completion_tokens = final_usage.map(|u| u.completion_tokens);
        msg.ttft_ms = first_ttft_ms;
        msg.tokens_per_sec = last_tps;
        msg.finish_reason = finish_reason;
        msg.aborted = false;

        let assistant_message = self.db.append_message(msg).await?;
        let _ = emit(ChatStreamEvent::Finished {
            request_id: request_id.clone(),
            assistant_message,
            usage: final_usage,
        });

        Ok(request_id)
    }

    /// Searches Hugging Face Hub for GGUF repositories.
    pub async fn hf_search_models(&self, query: HfSearchQuery) -> IpcResult<Vec<HfRepoSummary>> {
        Ok(self.hf_client.search_gguf_repos(&query).await?)
    }

    /// Lists `.gguf` files in a Hugging Face repository with hardware fit badges computed
    /// against the host's cached hardware profile and configured inference defaults.
    pub async fn hf_list_repo_files(
        &self,
        repo_id: String,
        revision: Option<String>,
    ) -> IpcResult<HfRepoFiles> {
        let hw = self.hardware().await;
        let cfg = self.config().await;
        Ok(self
            .hf_client
            .list_repo_gguf_files(
                &repo_id,
                revision.as_deref(),
                Some(&hw),
                cfg.inference.context_length,
                cfg.inference.kv_cache_type,
            )
            .await?)
    }

    /// Enqueues a resumable GGUF download into `models_dir` (or an explicit `destination_dir`).
    pub async fn hf_start_download(
        &self,
        input: StartDownloadInput,
    ) -> IpcResult<DownloadJobSnapshot> {
        let dest_dir = match input.destination_dir {
            Some(dir) => dir,
            None => self.config().await.models_dir,
        };
        let req = DownloadRequest {
            repo_id: input.repo_id,
            rfilename: input.rfilename,
            revision: input.revision,
            destination_dir: dest_dir,
            expected_size: input.expected_size,
            expected_sha256: input.expected_sha256,
            url_override: input.url_override,
        };
        Ok(self.downloads.enqueue(req).await?)
    }

    /// Pauses an active or queued download while preserving `.part` on disk.
    pub async fn hf_pause_download(&self, job_id: &str) -> IpcResult<DownloadJobSnapshot> {
        Ok(self.downloads.pause(job_id).await?)
    }

    /// Resumes a paused or failed download from its existing `.part` byte offset.
    pub async fn hf_resume_download(&self, job_id: &str) -> IpcResult<DownloadJobSnapshot> {
        Ok(self.downloads.resume(job_id).await?)
    }

    /// Cancels a download and deletes its `.part` and metadata files from disk.
    pub async fn hf_cancel_download(&self, job_id: &str) -> IpcResult<DownloadJobSnapshot> {
        Ok(self.downloads.cancel(job_id).await?)
    }

    /// Lists all tracked download jobs (active, paused, and terminal).
    pub async fn hf_list_downloads(&self) -> Vec<DownloadJobSnapshot> {
        self.downloads.list_jobs().await
    }

    /// Clears completed, failed, and cancelled jobs from the in-memory queue.
    pub async fn hf_clear_finished_downloads(&self) -> usize {
        self.downloads.clear_finished().await
    }

    // -------------------------------------------------------------------------
    // Engine Binary Auto-Manager & Tray / Memory Diagnostics
    // -------------------------------------------------------------------------

    /// Lock-free check of whether Cat Nap (`minimize_to_tray`) is currently enabled.
    pub fn minimize_to_tray_enabled(&self) -> bool {
        self.minimize_to_tray.load(Ordering::Acquire)
    }

    /// Marks whether the native system tray icon was successfully initialized.
    pub fn set_tray_available(&self, available: bool) {
        self.tray_available.store(available, Ordering::Release);
    }

    /// Returns whether the native system tray icon is available.
    pub fn tray_available(&self) -> bool {
        self.tray_available.load(Ordering::Acquire)
    }

    /// Marks an explicit "Nap Now" / tray "Cat Nap" request so closing the main WebView
    /// keeps the app alive even when `minimize_to_tray` is disabled for normal window closes.
    pub fn request_explicit_cat_nap(&self) {
        self.explicit_cat_nap.store(true, Ordering::Release);
    }

    /// Consumes and returns whether an explicit Cat Nap transition is pending.
    pub fn take_explicit_cat_nap(&self) -> bool {
        self.explicit_cat_nap.swap(false, Ordering::AcqRel)
    }

    /// Marks that an explicit application quit was requested (bypassing Cat Nap exit guard).
    pub fn mark_quitting(&self) {
        self.is_quitting.store(true, Ordering::Release);
    }

    /// Returns whether an explicit application quit has been requested.
    pub fn is_quitting(&self) -> bool {
        self.is_quitting.load(Ordering::Acquire)
    }

    /// Returns local `llama-server` installation status and recommended compute backend.
    pub async fn engine_binary_status(&self) -> EngineBinaryStatus {
        let hw = self.hardware().await;
        let installed = self.updater.installed_info(&EngineConfig::default());
        EngineBinaryStatus {
            installed,
            recommended_backend: hw.recommended_backend,
            managed_bin_dir: self.updater.install_dir().to_path_buf(),
        }
    }

    /// Checks upstream `llama.cpp` releases for the optimal binary matching host OS/arch/GPU.
    pub async fn check_engine_update(&self) -> IpcResult<EngineUpdateStatus> {
        let hw = self.hardware().await;
        Ok(self
            .updater
            .check_update(&hw, &EngineConfig::default())
            .await?)
    }

    /// Unloads any active model (releasing Windows binary/DLL locks), downloads, verifies,
    /// and installs the optimal `llama-server` binary.
    pub async fn install_engine_binary<F>(
        &self,
        release_override: Option<EngineReleaseInfo>,
        on_progress: F,
    ) -> IpcResult<InstalledEngineInfo>
    where
        F: FnMut(EngineInstallProgress),
    {
        let release = match release_override {
            Some(rel) => rel,
            None => {
                let status = self.check_engine_update().await?;
                status.latest.ok_or_else(|| {
                    IpcError::new("engine_update_not_found", "No compatible release found")
                })?
            }
        };

        // Ensure sidecar is unloaded so Windows does not hold file locks on llama-server.exe / DLLs.
        if !matches!(self.engine.state(), EngineState::Napping) {
            self.unload_model().await?;
        }

        let cancel = CancellationToken::new();
        {
            let mut guard = self.install_cancel.lock().await;
            if let Some(prev) = guard.replace(cancel.clone()) {
                prev.cancel();
            }
        }

        let result = self
            .updater
            .install_release(&release, on_progress, cancel)
            .await;

        {
            let mut guard = self.install_cancel.lock().await;
            *guard = None;
        }

        Ok(result?)
    }

    /// Cancels an in-progress `llama-server` binary download/installation, if any.
    pub async fn cancel_engine_install(&self) -> bool {
        let guard = self.install_cancel.lock().await;
        if let Some(token) = guard.as_ref() {
            token.cancel();
            true
        } else {
            false
        }
    }

    /// Measures current CatLM host process RSS and active `llama-server` sidecar RSS (if running)
    /// using targeted `sysinfo` process queries (zero full-system process scan).
    pub fn memory_diagnostics(&self) -> ProcessMemoryStats {
        let app_pid = std::process::id();
        let sidecar_pid = match self.engine.state() {
            EngineState::Purring { endpoint, .. } => Some(endpoint.pid),
            EngineState::Napping | EngineState::Waking { .. } | EngineState::Error { .. } => None,
        };

        let mut pids = vec![Pid::from_u32(app_pid)];
        if let Some(spid) = sidecar_pid {
            pids.push(Pid::from_u32(spid));
        }

        let mut sys = System::new();
        sys.refresh_processes_specifics(
            ProcessesToUpdate::Some(&pids),
            false,
            ProcessRefreshKind::nothing().with_memory(),
        );

        let app_rss_bytes = sys
            .process(Pid::from_u32(app_pid))
            .map(|p| p.memory())
            .unwrap_or(0);
        let sidecar_rss_bytes = sidecar_pid
            .and_then(|spid| sys.process(Pid::from_u32(spid)).map(|p| p.memory()));

        ProcessMemoryStats {
            app_pid,
            app_rss_bytes,
            sidecar_pid,
            sidecar_rss_bytes,
            tray_available: self.tray_available(),
            minimize_to_tray: self.minimize_to_tray_enabled(),
        }
    }

    /// Cleanly tears down all background resources on application exit:
    /// cancels active generations, cancels engine installs, pauses active downloads,
    /// shuts down the HTTP gateway, unloads `llama-server`, and checkpoints SQLite WAL.
    pub async fn shutdown(&self) {
        self.abort_all_generations().await;
        self.cancel_engine_install().await;
        self.downloads.shutdown().await;

        if let Some(handle) = self.gateway.lock().await.take() {
            if let Err(err) = handle.shutdown().await {
                warn!(error = %err, "error shutting down local API gateway");
            }
        }

        if let Err(err) = self.engine.unload().await {
            warn!(error = %err, "error unloading llama-server during shutdown");
        }

        if let Err(err) = self.db.checkpoint_wal().await {
            warn!(error = %err, "error checkpointing SQLite WAL during shutdown");
        }
    }
}

fn gateway_status_from_guard(cfg: &AppConfig, handle: Option<&GatewayHandle>) -> GatewayStatus {
    match handle {
        Some(h) => GatewayStatus {
            running: true,
            base_url: Some(h.base_url()),
            host: cfg.api.host.clone(),
            port: h.local_addr().port(),
            enabled: cfg.api.enabled,
            telemetry: Some(h.telemetry().snapshot()),
        },
        None => GatewayStatus {
            running: false,
            base_url: None,
            host: cfg.api.host.clone(),
            port: cfg.api.port,
            enabled: cfg.api.enabled,
            telemetry: None,
        },
    }
}

/// RAII guard ensuring `active_generations` entries are always removed on completion,
/// error, cancellation, or panic.
struct GenerationGuard {
    request_id: String,
    active_generations: Arc<Mutex<HashMap<String, CancellationToken>>>,
}

impl Drop for GenerationGuard {
    fn drop(&mut self) {
        let active = Arc::clone(&self.active_generations);
        let id = std::mem::take(&mut self.request_id);
        let removed = if let Ok(mut guard) = active.try_lock() {
            guard.remove(&id);
            true
        } else {
            false
        };
        if !removed {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    active.lock().await.remove(&id);
                });
            }
        }
    }
}
