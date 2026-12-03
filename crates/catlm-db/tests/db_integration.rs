use std::path::PathBuf;

use catlm_core::AppConfig;
use catlm_db::{Database, DbError, NewMessage, NewSession, UpdateSession, LATEST_SCHEMA_VERSION};
use catlm_gguf::{GgufMetadata, LocalModelEntry};
use tempfile::tempdir;

#[tokio::test]
async fn file_backed_database_enables_wal_and_persists_across_reopen() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("nested").join("catlm.db");

    {
        let db = Database::open(&db_path).expect("open db");
        assert_eq!(db.schema_version().await.unwrap(), LATEST_SCHEMA_VERSION);
        assert_eq!(db.journal_mode().await.unwrap().to_lowercase(), "wal");

        let session = db
            .create_session(NewSession {
                title: Some("CatLM Architecture".to_string()),
                model_id: Some("qwen2.5-7b".to_string()),
                ..Default::default()
            })
            .await
            .unwrap();

        db.append_message(NewMessage::user(&session.id, "Explain WAL mode in SQLite"))
            .await
            .unwrap();
        db.checkpoint_wal().await.unwrap();
    }

    // Reopen from disk — migrations must be idempotent and data intact.
    let reopened = Database::open(&db_path).expect("reopen db");
    assert_eq!(
        reopened.schema_version().await.unwrap(),
        LATEST_SCHEMA_VERSION
    );
    let sessions = reopened.list_sessions(false).await.unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].title, "CatLM Architecture");
    assert_eq!(sessions[0].message_count, 1);

    let messages = reopened.list_messages(&sessions[0].id).await.unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].content, "Explain WAL mode in SQLite");
}

#[tokio::test]
async fn session_and_message_crud_and_cascade_delete() {
    let db = Database::open_in_memory().expect("in-memory db");

    let s1 = db
        .create_session(NewSession {
            title: Some("  ".to_string()), // blank title falls back to default
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(s1.title, "New Chat");
    assert_eq!(s1.message_count, 0);

    let updated = db
        .update_session(
            &s1.id,
            UpdateSession {
                title: Some("Renamed Chat".to_string()),
                model_id: Some(Some("llama-3.2-3b".to_string())),
                system_prompt: Some(Some("You are a helpful cat.".to_string())),
                archived: Some(false),
            },
        )
        .await
        .unwrap();
    assert_eq!(updated.title, "Renamed Chat");
    assert_eq!(updated.model_id.as_deref(), Some("llama-3.2-3b"));
    assert_eq!(
        updated.system_prompt.as_deref(),
        Some("You are a helpful cat.")
    );

    let m1 = db
        .append_message(NewMessage::user(&s1.id, "Hello kitty"))
        .await
        .unwrap();
    let mut assistant = NewMessage::assistant(&s1.id, "Meow! How can I help?");
    assistant.model_id = Some("llama-3.2-3b".to_string());
    assistant.prompt_tokens = Some(12);
    assistant.completion_tokens = Some(7);
    assistant.ttft_ms = Some(42);
    assistant.tokens_per_sec = Some(88.5);
    assistant.finish_reason = Some("stop".to_string());
    assistant.reasoning = Some("Checking cat etiquette.".to_string());
    let m2 = db.append_message(assistant).await.unwrap();

    let fetched = db.get_session(&s1.id).await.unwrap();
    assert_eq!(fetched.message_count, 2);

    let history = db.list_messages(&s1.id).await.unwrap();
    assert_eq!(history.len(), 2);
    assert_eq!(history[0].id, m1.id);
    assert_eq!(history[1].id, m2.id);
    assert_eq!(history[1].ttft_ms, Some(42));
    assert_eq!(
        history[1].reasoning.as_deref(),
        Some("Checking cat etiquette.")
    );

    // Delete one message, then cascade delete session.
    db.delete_message(&m1.id).await.unwrap();
    assert_eq!(db.list_messages(&s1.id).await.unwrap().len(), 1);

    db.delete_session(&s1.id).await.unwrap();
    assert!(matches!(
        db.get_session(&s1.id).await,
        Err(DbError::SessionNotFound(_))
    ));
    // FTS5 index must also be cleaned up via delete triggers.
    let hits = db.search_messages("Meow", 10).await.unwrap();
    assert!(hits.is_empty());
}

#[tokio::test]
async fn fts5_search_ranks_matches_and_survives_adversarial_queries() {
    let db = Database::open_in_memory().expect("in-memory db");

    let s1 = db
        .create_session(NewSession {
            title: Some("Rust & SQLite".to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    let s2 = db
        .create_session(NewSession {
            title: Some("GPU Offload".to_string()),
            ..Default::default()
        })
        .await
        .unwrap();

    db.append_message(NewMessage::user(
        &s1.id,
        "How does SQLite FTS5 tokenization work with Rust?",
    ))
    .await
    .unwrap();
    db.append_message(NewMessage::assistant(
        &s2.id,
        "Vulkan and CUDA layers can be offloaded with -ngl 999.",
    ))
    .await
    .unwrap();

    let hits = db.search_messages("tokeniz", 10).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].session_id, s1.id);
    assert_eq!(hits[0].session_title, "Rust & SQLite");
    assert!(hits[0].snippet.contains("[tokenization]"));

    // Adversarial FTS5 syntax characters must not error.
    for query in [
        "\"unclosed quote",
        "OR AND NOT NEAR/3",
        "content:rust -ngl 999",
        "c++ (foo*) ^bar",
        "   ",
    ] {
        let res = db.search_messages(query, 10).await;
        assert!(res.is_ok(), "query `{query}` failed: {res:?}");
    }
}

#[tokio::test]
async fn sync_local_models_upserts_and_prunes_stale_entries() {
    let db = Database::open_in_memory().expect("in-memory db");

    let entry_a = sample_local_model("/models/alpha-q4.gguf", "Alpha 7B", 4_000_000_000);
    let entry_b = sample_local_model("/models/beta-q8.gguf", "Beta 3B", 3_000_000_000);

    let synced = db
        .sync_local_models(vec![entry_b.clone(), entry_a.clone()])
        .await
        .unwrap();
    assert_eq!(synced.len(), 2);
    assert_eq!(synced[0].display_name, "Alpha 7B");
    assert_eq!(synced[1].display_name, "Beta 3B");

    // Re-sync with only entry_b (updated size) — entry_a must be pruned.
    let mut entry_b_updated = entry_b;
    entry_b_updated.total_size_bytes = 3_500_000_000;
    let synced2 = db.sync_local_models(vec![entry_b_updated]).await.unwrap();
    assert_eq!(synced2.len(), 1);
    assert_eq!(synced2[0].total_size_bytes, 3_500_000_000);

    let listed = db.list_local_models().await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].path, "/models/beta-q8.gguf");
}

#[tokio::test]
async fn settings_and_app_config_roundtrip() {
    let db = Database::open_in_memory().expect("in-memory db");

    assert!(db.load_app_config().await.unwrap().is_none());

    let mut cfg = AppConfig::default();
    cfg.api.port = 2345;
    cfg.inference.context_length = 8192;
    db.save_app_config(&cfg).await.unwrap();

    let loaded = db.load_app_config().await.unwrap().expect("saved config");
    assert_eq!(loaded, cfg);

    // Invalid JSON setting is rejected.
    let err = db.set_setting("bad", "{not-json").await;
    assert!(matches!(err, Err(DbError::Serialization(_))));

    db.set_setting("custom_flag", "true").await.unwrap();
    assert_eq!(
        db.get_setting("custom_flag")
            .await
            .unwrap()
            .unwrap()
            .value_json,
        "true"
    );
    assert!(db.delete_setting("custom_flag").await.unwrap());
    assert!(db.get_setting("custom_flag").await.unwrap().is_none());
}

#[tokio::test]
async fn concurrent_appends_do_not_deadlock_or_busy_fail() {
    let dir = tempdir().expect("tempdir");
    let db = Database::open(dir.path().join("concurrent.db")).expect("open");
    let session = db.create_session(NewSession::default()).await.unwrap();

    let mut handles = Vec::new();
    for i in 0..24 {
        let db = db.clone();
        let sid = session.id.clone();
        handles.push(tokio::spawn(async move {
            db.append_message(NewMessage::user(sid, format!("message-{i}")))
                .await
                .unwrap();
        }));
    }
    for h in handles {
        h.await.unwrap();
    }

    let messages = db.list_messages(&session.id).await.unwrap();
    assert_eq!(messages.len(), 24);
}

fn sample_local_model(path: &str, display_name: &str, size: u64) -> LocalModelEntry {
    let meta = GgufMetadata {
        version: 3,
        tensor_count: 291,
        metadata_kv_count: 24,
        file_size_bytes: size,
        architecture: Some("llama".to_string()),
        name: Some(display_name.to_string()),
        author: None,
        file_type: None,
        quantization_version: Some(2),
        size_label: Some("7B".to_string()),
        parameter_count: Some(7_000_000_000),
        context_length: Some(8192),
        block_count: Some(32),
        embedding_length: Some(4096),
        attention_head_count: Some(32),
        attention_head_count_kv: Some(8),
        feed_forward_length: Some(11008),
        expert_count: None,
        expert_used_count: None,
        rope_freq_base: None,
        chat_template: None,
        tokenizer_model: None,
        vocab_size: Some(32000),
        split_no: None,
        split_count: None,
        split_tensors_count: None,
    };

    LocalModelEntry {
        path: PathBuf::from(path),
        file_name: PathBuf::from(path)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned(),
        display_name: display_name.to_string(),
        quantization: Some("Q4_K_M".to_string()),
        total_size_bytes: size,
        shard_paths: vec![PathBuf::from(path)],
        modified_unix_secs: Some(1_700_000_000),
        metadata: meta,
        fit: None,
    }
}
