use std::path::PathBuf;
use std::sync::Arc;

use catlm_core::{AppConfig, HardwareProfile};
use catlm_db::{
    ChatMessageRecord, ChatSearchHit, ChatSession, LocalModelRecord, NewSession, UpdateSession,
};
use catlm_engine::{
    EngineReleaseInfo, EngineState, EngineUpdateStatus, InstalledEngineInfo, LoadOptions,
};
use catlm_gguf::ScanResult;
use catlm_hf::{DownloadJobSnapshot, HfRepoFiles, HfRepoSummary, HfSearchQuery};
use tauri::ipc::Channel;
use tauri::{AppHandle, Emitter, State, Wry};

use crate::error::IpcResult;
use crate::state::{
    AppState, ChatRequestOptions, ChatStreamEvent, EngineBinaryStatus, GatewayStatus,
    ProcessMemoryStats, StartDownloadInput,
};
use crate::tray;
use crate::ENGINE_INSTALL_PROGRESS_EVENT;

// -----------------------------------------------------------------------------
// Hardware & Configuration
// -----------------------------------------------------------------------------

#[tauri::command]
pub async fn get_hardware_profile(state: State<'_, Arc<AppState>>) -> IpcResult<HardwareProfile> {
    Ok(state.hardware().await)
}

#[tauri::command]
pub async fn refresh_hardware_profile(
    state: State<'_, Arc<AppState>>,
) -> IpcResult<HardwareProfile> {
    state.refresh_hardware().await
}

#[tauri::command]
pub async fn get_config(state: State<'_, Arc<AppState>>) -> IpcResult<AppConfig> {
    Ok(state.config().await)
}

#[tauri::command]
pub async fn update_config(
    state: State<'_, Arc<AppState>>,
    config: AppConfig,
) -> IpcResult<AppConfig> {
    state.update_config(config).await
}

// -----------------------------------------------------------------------------
// Local Models
// -----------------------------------------------------------------------------

#[tauri::command]
pub async fn scan_local_models(
    state: State<'_, Arc<AppState>>,
    dir: Option<PathBuf>,
) -> IpcResult<ScanResult> {
    state.scan_local_models(dir).await
}

#[tauri::command]
pub async fn list_cached_models(
    state: State<'_, Arc<AppState>>,
) -> IpcResult<Vec<LocalModelRecord>> {
    Ok(state.db().list_local_models().await?)
}

// -----------------------------------------------------------------------------
// Engine Lifecycle
// -----------------------------------------------------------------------------

#[tauri::command]
pub async fn get_engine_state(state: State<'_, Arc<AppState>>) -> IpcResult<EngineState> {
    Ok(state.engine().state())
}

#[tauri::command]
pub async fn load_model(
    state: State<'_, Arc<AppState>>,
    options: LoadOptions,
) -> IpcResult<EngineState> {
    state.load_model(options).await
}

#[tauri::command]
pub async fn unload_model(state: State<'_, Arc<AppState>>) -> IpcResult<EngineState> {
    state.unload_model().await
}

// -----------------------------------------------------------------------------
// Streaming Chat & Instant Abort
// -----------------------------------------------------------------------------

#[tauri::command]
pub async fn stream_chat_message(
    state: State<'_, Arc<AppState>>,
    session_id: String,
    content: String,
    options: Option<ChatRequestOptions>,
    on_event: Channel<ChatStreamEvent>,
) -> IpcResult<String> {
    state
        .run_streaming_chat(
            session_id,
            content,
            options.unwrap_or_default(),
            move |event| on_event.send(event).map_err(|err| err.to_string()),
        )
        .await
}

#[tauri::command]
pub async fn abort_generation(
    state: State<'_, Arc<AppState>>,
    request_id: String,
) -> IpcResult<bool> {
    Ok(state.abort_generation(&request_id).await)
}

#[tauri::command]
pub async fn abort_all_generations(state: State<'_, Arc<AppState>>) -> IpcResult<usize> {
    Ok(state.abort_all_generations().await)
}

// -----------------------------------------------------------------------------
// Chat History & FTS5 Search
// -----------------------------------------------------------------------------

#[tauri::command]
pub async fn create_session(
    state: State<'_, Arc<AppState>>,
    input: Option<NewSession>,
) -> IpcResult<ChatSession> {
    Ok(state
        .db()
        .create_session(input.unwrap_or_default())
        .await?)
}

#[tauri::command]
pub async fn list_sessions(
    state: State<'_, Arc<AppState>>,
    include_archived: Option<bool>,
) -> IpcResult<Vec<ChatSession>> {
    Ok(state
        .db()
        .list_sessions(include_archived.unwrap_or(false))
        .await?)
}

#[tauri::command]
pub async fn get_session(
    state: State<'_, Arc<AppState>>,
    session_id: String,
) -> IpcResult<ChatSession> {
    Ok(state.db().get_session(session_id).await?)
}

#[tauri::command]
pub async fn update_session(
    state: State<'_, Arc<AppState>>,
    session_id: String,
    patch: UpdateSession,
) -> IpcResult<ChatSession> {
    Ok(state.db().update_session(session_id, patch).await?)
}

#[tauri::command]
pub async fn delete_session(
    state: State<'_, Arc<AppState>>,
    session_id: String,
) -> IpcResult<()> {
    Ok(state.db().delete_session(session_id).await?)
}

#[tauri::command]
pub async fn get_session_messages(
    state: State<'_, Arc<AppState>>,
    session_id: String,
) -> IpcResult<Vec<ChatMessageRecord>> {
    Ok(state.db().list_messages(session_id).await?)
}

#[tauri::command]
pub async fn delete_message(
    state: State<'_, Arc<AppState>>,
    message_id: String,
) -> IpcResult<()> {
    Ok(state.db().delete_message(message_id).await?)
}

#[tauri::command]
pub async fn search_chats(
    state: State<'_, Arc<AppState>>,
    query: String,
    limit: Option<usize>,
) -> IpcResult<Vec<ChatSearchHit>> {
    Ok(state
        .db()
        .search_messages(query, limit.unwrap_or(30))
        .await?)
}

// -----------------------------------------------------------------------------
// Local OpenAI-Compatible API Gateway
// -----------------------------------------------------------------------------

#[tauri::command]
pub async fn get_gateway_status(state: State<'_, Arc<AppState>>) -> IpcResult<GatewayStatus> {
    Ok(state.gateway_status().await)
}

#[tauri::command]
pub async fn restart_gateway(state: State<'_, Arc<AppState>>) -> IpcResult<GatewayStatus> {
    state.restart_gateway().await
}

// -----------------------------------------------------------------------------
// Hugging Face Hub Browser & Resumable Downloader
// -----------------------------------------------------------------------------

#[tauri::command]
pub async fn hf_search_models(
    state: State<'_, Arc<AppState>>,
    query: HfSearchQuery,
) -> IpcResult<Vec<HfRepoSummary>> {
    state.hf_search_models(query).await
}

#[tauri::command]
pub async fn hf_list_repo_files(
    state: State<'_, Arc<AppState>>,
    repo_id: String,
    revision: Option<String>,
) -> IpcResult<HfRepoFiles> {
    state.hf_list_repo_files(repo_id, revision).await
}

#[tauri::command]
pub async fn hf_start_download(
    state: State<'_, Arc<AppState>>,
    input: StartDownloadInput,
) -> IpcResult<DownloadJobSnapshot> {
    state.hf_start_download(input).await
}

#[tauri::command]
pub async fn hf_pause_download(
    state: State<'_, Arc<AppState>>,
    job_id: String,
) -> IpcResult<DownloadJobSnapshot> {
    state.hf_pause_download(&job_id).await
}

#[tauri::command]
pub async fn hf_resume_download(
    state: State<'_, Arc<AppState>>,
    job_id: String,
) -> IpcResult<DownloadJobSnapshot> {
    state.hf_resume_download(&job_id).await
}

#[tauri::command]
pub async fn hf_cancel_download(
    state: State<'_, Arc<AppState>>,
    job_id: String,
) -> IpcResult<DownloadJobSnapshot> {
    state.hf_cancel_download(&job_id).await
}

#[tauri::command]
pub async fn hf_list_downloads(
    state: State<'_, Arc<AppState>>,
) -> IpcResult<Vec<DownloadJobSnapshot>> {
    Ok(state.hf_list_downloads().await)
}

#[tauri::command]
pub async fn hf_clear_finished_downloads(state: State<'_, Arc<AppState>>) -> IpcResult<usize> {
    Ok(state.hf_clear_finished_downloads().await)
}

// -----------------------------------------------------------------------------
// Engine Binary Auto-Manager, Cat Nap Tray Mode & Diagnostics
// -----------------------------------------------------------------------------

#[tauri::command]
pub async fn get_engine_binary_status(
    state: State<'_, Arc<AppState>>,
) -> IpcResult<EngineBinaryStatus> {
    Ok(state.engine_binary_status().await)
}

#[tauri::command]
pub async fn check_engine_update(
    state: State<'_, Arc<AppState>>,
) -> IpcResult<EngineUpdateStatus> {
    state.check_engine_update().await
}

#[tauri::command]
pub async fn install_engine_binary(
    app: AppHandle<Wry>,
    state: State<'_, Arc<AppState>>,
    release: Option<EngineReleaseInfo>,
) -> IpcResult<InstalledEngineInfo> {
    state
        .install_engine_binary(release, move |progress| {
            let _ = app.emit(ENGINE_INSTALL_PROGRESS_EVENT, &progress);
        })
        .await
}

#[tauri::command]
pub async fn cancel_engine_install(state: State<'_, Arc<AppState>>) -> IpcResult<bool> {
    Ok(state.cancel_engine_install().await)
}

#[tauri::command]
pub async fn enter_cat_nap(
    app: AppHandle<Wry>,
    state: State<'_, Arc<AppState>>,
) -> IpcResult<bool> {
    if !state.tray_available() {
        return Ok(false);
    }
    state.request_explicit_cat_nap();
    match tray::enter_cat_nap(&app) {
        Ok(true) => Ok(true),
        Ok(false) => {
            let _ = state.take_explicit_cat_nap();
            Ok(false)
        }
        Err(err) => {
            let _ = state.take_explicit_cat_nap();
            Err(err.into())
        }
    }
}

#[tauri::command]
pub async fn get_memory_diagnostics(
    state: State<'_, Arc<AppState>>,
) -> IpcResult<ProcessMemoryStats> {
    Ok(state.memory_diagnostics())
}
