//! `catlm-app`: Thin Tauri v2 desktop backend shell wiring `catlm-core`, `catlm-gguf`,
//! `catlm-engine`, `catlm-server`, and `catlm-db` behind typed IPC commands and
//! `tauri::ipc::Channel<ChatStreamEvent>` streaming.

pub mod commands;
pub mod error;
pub mod state;
pub mod tray;

use std::sync::Arc;

use tauri::{Emitter, Manager, RunEvent};
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

pub use error::{IpcError, IpcResult};
pub use state::{
    AppState, ChatRequestOptions, ChatStreamEvent, EngineBinaryStatus, GatewayStatus,
    ProcessMemoryStats, StartDownloadInput,
};

/// Event name emitted whenever `EngineState` transitions (`Napping | Waking | Purring | Error`).
pub const ENGINE_STATE_EVENT: &str = "engine://state";

/// Event name emitted on throttled (150 ms) Hugging Face download progress & status changes.
pub const DOWNLOAD_PROGRESS_EVENT: &str = "hf://download-progress";

/// Event name emitted during `llama-server` binary download, verification, and extraction.
pub const ENGINE_INSTALL_PROGRESS_EVENT: &str = "engine://install-progress";

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,catlm_engine=debug,catlm_server=info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
}

/// Builds and runs the CatLM Tauri v2 desktop application.
pub fn run() {
    init_tracing();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let state = tauri::async_runtime::block_on(AppState::bootstrap())
                .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;

            // Initialize native system tray for "Cat Nap" headless mode.
            // On headless Linux without StatusNotifierItem/AppIndicator, degrade gracefully.
            let tray_controller = match tray::setup_tray(app.handle(), Arc::clone(&state)) {
                Ok(ctrl) => {
                    let ctrl = Arc::new(ctrl);
                    app.manage(Arc::clone(&ctrl));
                    state.set_tray_available(true);
                    Some(ctrl)
                }
                Err(err) => {
                    state.set_tray_available(false);
                    warn!(error = %err, "system tray unavailable; Cat Nap mode disabled");
                    None
                }
            };

            // Subscribe to lock-free `EngineState` transitions and forward to open windows & tray.
            let mut engine_rx = state.engine().subscribe();
            let app_handle = app.handle().clone();
            let tray_for_watch = tray_controller.clone();
            tauri::async_runtime::spawn(async move {
                while engine_rx.changed().await.is_ok() {
                    let snapshot = engine_rx.borrow_and_update().clone();
                    if let Some(ref ctrl) = tray_for_watch {
                        ctrl.update_engine_state(&snapshot);
                    }
                    let _ = app_handle.emit(ENGINE_STATE_EVENT, &snapshot);
                }
            });

            // Forward throttled download progress updates and auto-rescan models on completion.
            let mut dl_rx = state.downloads().subscribe();
            let dl_app_handle = app.handle().clone();
            let dl_state = Arc::clone(&state);
            tauri::async_runtime::spawn(async move {
                loop {
                    match dl_rx.recv().await {
                        Ok(snapshot) => {
                            let is_completed =
                                snapshot.status == catlm_hf::DownloadStatus::Completed;
                            let _ = dl_app_handle.emit(DOWNLOAD_PROGRESS_EVENT, &snapshot);
                            if is_completed {
                                let state_for_scan = Arc::clone(&dl_state);
                                tauri::async_runtime::spawn(async move {
                                    let _ = state_for_scan.scan_local_models(None).await;
                                });
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
            });

            app.manage(state);
            info!("CatLM Tauri backend initialized");
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_hardware_profile,
            commands::refresh_hardware_profile,
            commands::get_config,
            commands::update_config,
            commands::scan_local_models,
            commands::list_cached_models,
            commands::get_engine_state,
            commands::load_model,
            commands::unload_model,
            commands::stream_chat_message,
            commands::abort_generation,
            commands::abort_all_generations,
            commands::create_session,
            commands::list_sessions,
            commands::get_session,
            commands::update_session,
            commands::delete_session,
            commands::get_session_messages,
            commands::delete_message,
            commands::search_chats,
            commands::get_gateway_status,
            commands::restart_gateway,
            commands::hf_search_models,
            commands::hf_list_repo_files,
            commands::hf_start_download,
            commands::hf_pause_download,
            commands::hf_resume_download,
            commands::hf_cancel_download,
            commands::hf_list_downloads,
            commands::hf_clear_finished_downloads,
            commands::get_engine_binary_status,
            commands::check_engine_update,
            commands::install_engine_binary,
            commands::cancel_engine_install,
            commands::enter_cat_nap,
            commands::get_memory_diagnostics,
        ])
        .build(tauri::generate_context!())
        .expect("failed to build CatLM Tauri application");

    app.run(|app_handle, event| match event {
        RunEvent::ExitRequested { api, code, .. } => {
            // Only intercept implicit last-window-closed exits (`code.is_none()`).
            if code.is_none() {
                if let Some(state) = app_handle.try_state::<Arc<AppState>>() {
                    let explicit_cat_nap = state.take_explicit_cat_nap();
                    let decision = tray::decide_exit_action(
                        state.is_quitting(),
                        state.minimize_to_tray_enabled(),
                        explicit_cat_nap,
                        state.tray_available(),
                    );
                    if decision == tray::ExitDecision::PreventExitForCatNap {
                        api.prevent_exit();
                        #[cfg(target_os = "macos")]
                        {
                            let _ = app_handle
                                .set_activation_policy(tauri::ActivationPolicy::Accessory);
                        }
                        info!("Main window closed; CatLM stays alive in headless Cat Nap mode");
                    }
                }
            }
        }
        RunEvent::Exit => {
            if let Some(state) = app_handle.try_state::<Arc<AppState>>() {
                let state = Arc::clone(state.inner());
                tauri::async_runtime::block_on(async move {
                    state.shutdown().await;
                });
            } else {
                error!("AppState missing during RunEvent::Exit");
            }
        }
        _ => {}
    });
}
