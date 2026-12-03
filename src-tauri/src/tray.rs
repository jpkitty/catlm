use std::sync::Arc;

use catlm_engine::EngineState;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, WebviewWindowBuilder, Wry};
use tracing::{info, warn};

use crate::state::AppState;

/// Unique identifier for CatLM's system tray icon.
pub const TRAY_ID: &str = "catlm-tray";

/// Window label for CatLM's primary WebView window.
pub const MAIN_WINDOW_LABEL: &str = "main";

const MENU_STATUS: &str = "tray_status";
const MENU_OPEN: &str = "tray_open";
const MENU_CAT_NAP: &str = "tray_cat_nap";
const MENU_UNLOAD: &str = "tray_unload";
const MENU_QUIT: &str = "tray_quit";

/// Decision made on `RunEvent::ExitRequested` when the last window closes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitDecision {
    /// Prevent process exit so the Rust tray, Axum gateway, and `llama-server` stay alive.
    PreventExitForCatNap,
    /// Allow process exit and run full `AppState::shutdown()`.
    AllowExit,
}

/// Pure policy function deciding whether closing the last window should enter headless
/// "Cat Nap" tray mode or terminate the application.
pub fn decide_exit_action(
    is_quitting: bool,
    minimize_to_tray: bool,
    explicit_cat_nap: bool,
    tray_available: bool,
) -> ExitDecision {
    if !is_quitting && tray_available && (minimize_to_tray || explicit_cat_nap) {
        ExitDecision::PreventExitForCatNap
    } else {
        ExitDecision::AllowExit
    }
}

/// Formats the tray status header label, hover tooltip, and whether `Unload Model` is enabled.
pub fn format_tray_status(state: &EngineState) -> (String, String, bool) {
    match state {
        EngineState::Napping => (
            "Status: Napping (no model)".to_string(),
            "CatLM — Napping".to_string(),
            false,
        ),
        EngineState::Waking { model, .. } => (
            format!("Status: Waking ({})", model.model_id),
            format!("CatLM — Waking {}", model.model_id),
            true,
        ),
        EngineState::Purring { model, .. } => (
            format!("Status: Purring ({})", model.model_id),
            format!("CatLM — Purring ({})", model.model_id),
            true,
        ),
        EngineState::Error { message, .. } => {
            let short = if message.chars().count() > 48 {
                let prefix: String = message.chars().take(45).collect();
                format!("{prefix}...")
            } else {
                message.clone()
            };
            (
                format!("Status: Error ({short})"),
                "CatLM — Engine Error".to_string(),
                false,
            )
        }
    }
}

/// Live handles to the system tray icon and dynamic menu items.
pub struct TrayController {
    tray: TrayIcon<Wry>,
    status_item: MenuItem<Wry>,
    unload_item: MenuItem<Wry>,
}

impl TrayController {
    /// Updates the tray status header, tooltip, and `Unload Model` button state.
    pub fn update_engine_state(&self, state: &EngineState) {
        let (label, tooltip, can_unload) = format_tray_status(state);
        let _ = self.status_item.set_text(label);
        let _ = self.unload_item.set_enabled(can_unload);
        let _ = self.tray.set_tooltip(Some(tooltip));
    }
}

/// Initializes the cross-platform system tray icon and menu for CatLM.
///
/// On headless Linux environments without a StatusNotifierItem / AppIndicator daemon,
/// this returns an `Err` which callers handle gracefully by disabling `minimize_to_tray`.
pub fn setup_tray(app: &AppHandle<Wry>, state: Arc<AppState>) -> tauri::Result<TrayController> {
    let initial_state = state.engine().state();
    let (status_label, tooltip, can_unload) = format_tray_status(&initial_state);

    let status_item = MenuItem::with_id(app, MENU_STATUS, status_label, false, None::<&str>)?;
    let open_item = MenuItem::with_id(app, MENU_OPEN, "Open CatLM", true, None::<&str>)?;
    let cat_nap_item = MenuItem::with_id(
        app,
        MENU_CAT_NAP,
        "Cat Nap (Hide to Tray)",
        true,
        None::<&str>,
    )?;
    let unload_item = MenuItem::with_id(
        app,
        MENU_UNLOAD,
        "Unload Model",
        can_unload,
        None::<&str>,
    )?;
    let sep = PredefinedMenuItem::separator(app)?;
    let quit_item = MenuItem::with_id(app, MENU_QUIT, "Quit CatLM", true, None::<&str>)?;

    let menu = Menu::with_items(
        app,
        &[
            &status_item,
            &open_item,
            &cat_nap_item,
            &unload_item,
            &sep,
            &quit_item,
        ],
    )?;

    let mut builder = TrayIconBuilder::with_id(TRAY_ID)
        .menu(&menu)
        .tooltip(tooltip)
        .show_menu_on_left_click(false);

    if let Some(icon) = app.default_window_icon() {
        builder = builder.icon(icon.clone());
    }

    let state_for_menu = Arc::clone(&state);
    let tray = builder
        .on_menu_event(move |app_handle, event| match event.id().as_ref() {
            MENU_OPEN => {
                if let Err(err) = open_or_create_main_window(app_handle) {
                    warn!(error = %err, "failed to open CatLM window from tray");
                }
            }
            MENU_CAT_NAP => {
                state_for_menu.request_explicit_cat_nap();
                match enter_cat_nap(app_handle) {
                    Ok(true) => {}
                    Ok(false) => {
                        let _ = state_for_menu.take_explicit_cat_nap();
                    }
                    Err(err) => {
                        let _ = state_for_menu.take_explicit_cat_nap();
                        warn!(error = %err, "failed to enter Cat Nap mode from tray");
                    }
                }
            }
            MENU_UNLOAD => {
                let st = Arc::clone(&state_for_menu);
                tauri::async_runtime::spawn(async move {
                    if let Err(err) = st.unload_model().await {
                        warn!(error = %err, "failed to unload model from tray");
                    }
                });
            }
            MENU_QUIT => {
                info!("Quit requested from system tray");
                state_for_menu.mark_quitting();
                app_handle.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                if let Err(err) = open_or_create_main_window(tray.app_handle()) {
                    warn!(error = %err, "failed to open CatLM window on tray click");
                }
            }
        })
        .build(app)?;

    Ok(TrayController {
        tray,
        status_item,
        unload_item,
    })
}

/// Focuses the existing `"main"` WebView window or recreates it from `tauri.conf.json`
/// when waking up from headless "Cat Nap" tray mode.
pub fn open_or_create_main_window(app: &AppHandle<Wry>) -> tauri::Result<()> {
    #[cfg(target_os = "macos")]
    {
        let _ = app.set_activation_policy(tauri::ActivationPolicy::Regular);
    }

    if let Some(window) = app.get_webview_window(MAIN_WINDOW_LABEL) {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
        return Ok(());
    }

    let window_cfg = app
        .config()
        .app
        .windows
        .iter()
        .find(|w| w.label == MAIN_WINDOW_LABEL)
        .or_else(|| app.config().app.windows.first())
        .cloned();

    let window = match window_cfg {
        Some(cfg) => WebviewWindowBuilder::from_config(app, &cfg)?.build()?,
        None => WebviewWindowBuilder::new(
            app,
            MAIN_WINDOW_LABEL,
            tauri::WebviewUrl::App("index.html".into()),
        )
        .title("CatLM")
        .inner_size(1180.0, 760.0)
        .min_inner_size(800.0, 560.0)
        .build()?,
    };

    let _ = window.show();
    let _ = window.set_focus();
    info!("CatLM main WebView window restored from Cat Nap mode");
    Ok(())
}

/// Destroys the `"main"` WebView window to reclaim WebView RAM (~50–70 MB) while keeping
/// the Rust tray, Axum OpenAI gateway, active downloads, and `llama-server` alive.
///
/// Returns `Ok(true)` if the main window was open and destroyed, or `Ok(false)` if already napping.
pub fn enter_cat_nap(app: &AppHandle<Wry>) -> tauri::Result<bool> {
    let Some(window) = app.get_webview_window(MAIN_WINDOW_LABEL) else {
        return Ok(false);
    };

    window.destroy()?;

    #[cfg(target_os = "macos")]
    {
        let _ = app.set_activation_policy(tauri::ActivationPolicy::Accessory);
    }

    info!("CatLM entered headless Cat Nap tray mode (WebView destroyed)");
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use catlm_core::config::KvCacheType;
    use catlm_engine::{ActiveModelInfo, EngineEndpointInfo};
    use std::path::PathBuf;

    #[test]
    fn exit_decision_respects_quit_flag_and_tray_availability() {
        // Normal close with minimize_to_tray & active tray -> Cat Nap
        assert_eq!(
            decide_exit_action(false, true, false, true),
            ExitDecision::PreventExitForCatNap
        );
        // Explicit "Nap Now" / tray "Cat Nap" keeps app alive even if minimize_to_tray is false
        assert_eq!(
            decide_exit_action(false, false, true, true),
            ExitDecision::PreventExitForCatNap
        );
        // Explicit quit from tray menu -> always exit
        assert_eq!(
            decide_exit_action(true, true, true, true),
            ExitDecision::AllowExit
        );
        // User disabled minimize_to_tray and closed window normally -> exit
        assert_eq!(
            decide_exit_action(false, false, false, true),
            ExitDecision::AllowExit
        );
        // Headless Linux where tray icon failed to initialize -> exit cleanly instead of trapping user
        assert_eq!(
            decide_exit_action(false, true, true, false),
            ExitDecision::AllowExit
        );
    }

    #[test]
    fn format_tray_status_covers_all_engine_states() {
        let (label, tooltip, can_unload) = format_tray_status(&EngineState::Napping);
        assert!(label.contains("Napping"));
        assert!(tooltip.contains("Napping"));
        assert!(!can_unload);

        let model = ActiveModelInfo {
            model_id: "qwen2.5-7b-q4_k_m".to_string(),
            model_path: PathBuf::from("/models/qwen.gguf"),
            context_length: 4096,
            gpu_layers: 999,
            threads: Some(8),
            batch_size: 512,
            flash_attention: true,
            kv_cache_type: KvCacheType::F16,
        };
        let endpoint = EngineEndpointInfo {
            base_url: "http://127.0.0.1:54321".to_string(),
            port: 54321,
            pid: 4242,
        };
        let (label, tooltip, can_unload) = format_tray_status(&EngineState::Purring {
            model,
            endpoint,
            loaded_at_ms: 1000,
        });
        assert!(label.contains("Purring"));
        assert!(label.contains("qwen2.5-7b-q4_k_m"));
        assert!(tooltip.contains("Purring"));
        assert!(can_unload);

        let (label, _, can_unload) = format_tray_status(&EngineState::Error {
            message: "CUDA out of memory".to_string(),
            last_stderr: None,
            failed_at_ms: 2000,
        });
        assert!(label.contains("Error"));
        assert!(!can_unload);

        // Multi-byte UTF-8 error message truncation must never panic.
        let (utf8_label, _, _) = format_tray_status(&EngineState::Error {
            message: format!("模型加载失败 — {}", "猫".repeat(60)),
            last_stderr: None,
            failed_at_ms: 3000,
        });
        assert!(utf8_label.ends_with("...)"));
    }
}
