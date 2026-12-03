use std::fs;
use std::net::TcpListener;
use std::sync::Arc;

use catlm_app_lib::{AppState, ChatRequestOptions, ChatStreamEvent};
use catlm_core::{probe_hardware, AppConfig};
use catlm_db::{Database, NewSession};
use catlm_engine::{EngineConfig, EngineManager, EngineState};
use tempfile::tempdir;

fn build_synthetic_gguf_v3(name: &str, arch: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    // Magic "GGUF"
    buf.extend_from_slice(b"GGUF");
    // Version = 3
    buf.extend_from_slice(&3u32.to_le_bytes());
    // Tensor count = 0
    buf.extend_from_slice(&0u64.to_le_bytes());
    // Metadata KV count = 2 (general.architecture, general.name)
    buf.extend_from_slice(&2u64.to_le_bytes());

    let push_kv_str = |out: &mut Vec<u8>, key: &str, val: &str| {
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes()); // GgufValueType::String
        out.extend_from_slice(&(val.len() as u64).to_le_bytes());
        out.extend_from_slice(val.as_bytes());
    };

    push_kv_str(&mut buf, "general.architecture", arch);
    push_kv_str(&mut buf, "general.name", name);
    buf
}

fn free_loopback_port() -> u16 {
    for port in 18900..19400 {
        if let Ok(listener) = TcpListener::bind(("127.0.0.1", port)) {
            return listener.local_addr().expect("local_addr").port();
        }
    }
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .expect("local_addr")
        .port()
}

#[tokio::test]
async fn config_update_persists_and_controls_gateway_lifecycle() {
    let dir = tempdir().expect("tempdir");
    let config_path = dir.path().join("config.json");
    let db = Database::open(dir.path().join("catlm.db")).expect("open db");

    let mut cfg = AppConfig {
        models_dir: dir.path().join("models"),
        ..Default::default()
    };
    cfg.api.enabled = false;
    cfg.api.port = free_loopback_port();

    let engine = Arc::new(EngineManager::new(EngineConfig::default()));
    let state = AppState::for_testing(
        config_path.clone(),
        cfg.clone(),
        probe_hardware(),
        db,
        engine,
    );

    assert!(!state.gateway_status().await.running);

    // Enable API gateway via update_config — should persist & start gateway.
    let mut next_cfg = cfg.clone();
    next_cfg.api.enabled = true;
    let updated = state
        .update_config(next_cfg.clone())
        .await
        .expect("update_config");
    assert!(updated.api.enabled);
    assert!(
        config_path.is_file(),
        "config.json must be written atomically"
    );

    let status = state.gateway_status().await;
    assert!(status.running);
    assert_eq!(status.port, next_cfg.api.port);
    assert!(status
        .base_url
        .as_deref()
        .unwrap()
        .starts_with("http://127.0.0.1:"));

    // Disable API gateway — should cleanly stop and release the port.
    let mut disabled_cfg = next_cfg;
    disabled_cfg.api.enabled = false;
    state
        .update_config(disabled_cfg)
        .await
        .expect("disable gateway");
    assert!(!state.gateway_status().await.running);

    // Verify port is released by binding it immediately.
    let rebind = TcpListener::bind(("127.0.0.1", status.port));
    assert!(rebind.is_ok(), "gateway port should be released cleanly");

    state.shutdown().await;
}

#[tokio::test]
async fn scan_local_models_populates_sqlite_index() {
    let dir = tempdir().expect("tempdir");
    let models_dir = dir.path().join("models");
    fs::create_dir_all(&models_dir).expect("create models dir");

    let gguf_path = models_dir.join("cat-mini-q4_k_m.gguf");
    fs::write(&gguf_path, build_synthetic_gguf_v3("Cat Mini 1B", "llama")).expect("write gguf");

    let mut cfg = AppConfig {
        models_dir,
        ..Default::default()
    };
    cfg.api.enabled = false;

    let db = Database::open_in_memory().expect("in-memory db");
    let engine = Arc::new(EngineManager::new(EngineConfig::default()));
    let state = AppState::for_testing(
        dir.path().join("config.json"),
        cfg,
        probe_hardware(),
        db,
        engine,
    );

    let scan = state
        .scan_local_models(None)
        .await
        .expect("scan_local_models");
    assert_eq!(scan.models.len(), 1);
    assert_eq!(scan.models[0].display_name, "Cat Mini 1B");

    let cached = state
        .db()
        .list_local_models()
        .await
        .expect("list_local_models");
    assert_eq!(cached.len(), 1);
    assert_eq!(cached[0].display_name, "Cat Mini 1B");
    assert_eq!(cached[0].architecture.as_deref(), Some("llama"));
}

#[tokio::test]
async fn stream_chat_while_napping_returns_clean_error_without_leaking_state() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = AppConfig::default();
    cfg.api.enabled = false;

    let db = Database::open_in_memory().expect("in-memory db");
    let engine = Arc::new(EngineManager::new(EngineConfig::default()));
    let state = AppState::for_testing(
        dir.path().join("config.json"),
        cfg,
        probe_hardware(),
        db,
        engine,
    );

    assert_eq!(state.engine().state(), EngineState::Napping);

    let session = state
        .db()
        .create_session(NewSession {
            title: Some("Nap Test".to_string()),
            ..Default::default()
        })
        .await
        .expect("create_session");

    let mut events: Vec<ChatStreamEvent> = Vec::new();
    let err = state
        .run_streaming_chat(
            session.id.clone(),
            "Hello while napping".to_string(),
            ChatRequestOptions::default(),
            |ev| {
                events.push(ev);
                Ok(())
            },
        )
        .await
        .expect_err("must fail while napping");

    assert_eq!(err.code, "engine_not_loaded");
    assert!(events.is_empty());
    assert_eq!(state.active_generation_count().await, 0);
    // User message must not be persisted when the engine is not loaded.
    assert!(state
        .db()
        .list_messages(&session.id)
        .await
        .unwrap()
        .is_empty());

    // Blank message must also be rejected cleanly.
    let blank_err = state
        .run_streaming_chat(
            session.id,
            "   ".to_string(),
            ChatRequestOptions::default(),
            |_| Ok(()),
        )
        .await
        .expect_err("blank message must fail");
    assert_eq!(blank_err.code, "invalid_input");

    assert!(!state.abort_generation("non-existent-id").await);
    state.shutdown().await;
}

#[tokio::test]
async fn memory_diagnostics_and_cat_nap_config_sync() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = AppConfig {
        models_dir: dir.path().join("models"),
        ..Default::default()
    };
    cfg.api.enabled = false;
    cfg.api.port = free_loopback_port();
    let db = Database::open(dir.path().join("catlm.db")).expect("open db");
    let engine = Arc::new(EngineManager::new(EngineConfig::default()));
    let state = AppState::for_testing(
        dir.path().join("config.json"),
        cfg,
        probe_hardware(),
        db,
        engine,
    );

    // Default config has minimize_to_tray = true.
    assert!(state.minimize_to_tray_enabled());
    assert!(!state.is_quitting());

    let stats = state.memory_diagnostics();
    assert_eq!(stats.app_pid, std::process::id());
    assert!(stats.app_rss_bytes > 0, "expected non-zero process RSS");
    assert!(stats.sidecar_pid.is_none());
    assert!(stats.sidecar_rss_bytes.is_none());
    assert!(stats.minimize_to_tray);

    // Toggling minimize_to_tray via update_config immediately updates the lock-free atomic.
    let mut cfg = state.config().await;
    cfg.ui.minimize_to_tray = false;
    state.update_config(cfg).await.expect("update_config");
    assert!(!state.minimize_to_tray_enabled());

    // Engine binary status reports hardware backend & managed bin dir without panicking.
    let bin_status = state.engine_binary_status().await;
    assert!(!bin_status.managed_bin_dir.as_os_str().is_empty());

    state.mark_quitting();
    assert!(state.is_quitting());
    state.shutdown().await;
}
