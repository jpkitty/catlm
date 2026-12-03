use std::collections::HashMap;
use std::env;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use catlm_core::InferenceDefaults;
use catlm_engine::{
    ChatCompletionRequest, ChatMessage, EngineConfig, EngineError, EngineManager, EngineState,
    LoadOptions,
};
use futures_util::StreamExt;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio_util::sync::CancellationToken;

fn main() {
    let args: Vec<String> = env::args().collect();

    // When spawned by `EngineManager`, `--port` is passed and this binary acts
    // as a lightweight, real TCP/HTTP/SSE mock `llama-server` subprocess.
    if args.iter().any(|a| a == "--port") {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("mock sidecar runtime");
        rt.block_on(run_mock_llama_server(&args));
        return;
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("test runtime");

    rt.block_on(run_all_e2e_tests());
}

// ============================================================================
// Mock `llama-server` Subprocess Mode
// ============================================================================

async fn run_mock_llama_server(args: &[String]) {
    let mut port: u16 = 0;
    let mut api_key = String::new();
    let mut mode = "normal".to_string();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().expect("valid port");
                i += 2;
            }
            "--api-key" if i + 1 < args.len() => {
                api_key = args[i + 1].clone();
                i += 2;
            }
            "--mock-mode" if i + 1 < args.len() => {
                mode = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }

    if mode == "early_exit" {
        eprintln!("fatal: failed to load model tensor from gguf");
        std::process::exit(42);
    }

    let listener = TcpListener::bind(("127.0.0.1", port))
        .await
        .expect("mock llama-server bind");

    let health_polls = Arc::new(AtomicUsize::new(0));
    let api_key = Arc::new(api_key);
    let mode = Arc::new(mode);

    if mode.as_str() == "crash_after_ready" {
        let health_ref = Arc::clone(&health_polls);
        tokio::spawn(async move {
            // Wait until at least one healthy response was served, then simulate a fatal crash.
            loop {
                tokio::time::sleep(Duration::from_millis(50)).await;
                if health_ref.load(Ordering::SeqCst) >= 1 {
                    tokio::time::sleep(Duration::from_millis(180)).await;
                    eprintln!("fatal: simulated GPU driver fault");
                    std::process::exit(99);
                }
            }
        });
    }

    loop {
        let Ok((stream, _)) = listener.accept().await else {
            break;
        };
        let api_key = Arc::clone(&api_key);
        let mode = Arc::clone(&mode);
        let health_polls = Arc::clone(&health_polls);
        tokio::spawn(async move {
            let _ = handle_mock_connection(stream, &api_key, &mode, &health_polls).await;
        });
    }
}

async fn handle_mock_connection(
    stream: TcpStream,
    expected_key: &str,
    mode: &str,
    health_polls: &AtomicUsize,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).await? == 0 {
        return Ok(());
    }

    let mut headers = HashMap::new();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).await?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_length = val.parse().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }

    if content_length > 0 {
        let mut body = vec![0u8; content_length];
        reader.read_exact(&mut body).await?;
    }

    let mut stream = reader.into_inner();
    let expected_auth = format!("Bearer {expected_key}");
    let auth_ok = headers
        .get("authorization")
        .is_some_and(|v| v == &expected_auth);

    if !auth_ok {
        let resp = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 12\r\nConnection: close\r\n\r\nunauthorized";
        stream.write_all(resp.as_bytes()).await?;
        return Ok(());
    }

    if request_line.starts_with("GET /health ") {
        if mode == "hang_health" {
            let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 19\r\nConnection: close\r\n\r\n{\"status\":\"loading\"}";
            stream.write_all(resp.as_bytes()).await?;
            return Ok(());
        }

        let poll_num = health_polls.fetch_add(1, Ordering::SeqCst);
        if mode == "normal" && poll_num < 2 {
            // Simulate 2 loading polls before becoming ready.
            let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 19\r\nConnection: close\r\n\r\n{\"status\":\"loading\"}";
            stream.write_all(resp.as_bytes()).await?;
            return Ok(());
        }

        let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}";
        stream.write_all(resp.as_bytes()).await?;
        return Ok(());
    }

    if request_line.starts_with("POST /v1/chat/completions ") {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        stream.write_all(header.as_bytes()).await?;
        stream.flush().await?;

        if mode == "slow_stream" {
            for idx in 0..200 {
                let frame = format!(
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"tok{idx} \"}}}}]}}\n\n"
                );
                if stream.write_all(frame.as_bytes()).await.is_err() {
                    return Ok(());
                }
                if stream.flush().await.is_err() {
                    return Ok(());
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            let _ = stream.write_all(b"data: [DONE]\n\n").await;
            return Ok(());
        }

        let frames = [
            "data: {\"choices\":[{\"delta\":{\"content\":\"Meow\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" from\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" CatLM!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":6,\"completion_tokens\":3,\"total_tokens\":9}}\n\n",
            "data: [DONE]\n\n",
        ];
        for frame in frames {
            stream.write_all(frame.as_bytes()).await?;
            stream.flush().await?;
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        return Ok(());
    }

    let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found";
    stream.write_all(resp.as_bytes()).await?;
    Ok(())
}

// ============================================================================
// E2E Test Suite Runner
// ============================================================================

fn test_manager() -> EngineManager {
    let exe = env::current_exe().expect("current_exe");
    EngineManager::new(EngineConfig {
        binary_path: Some(exe),
        extra_search_dirs: Vec::new(),
    })
}

fn create_dummy_model(dir: &tempfile::TempDir, name: &str) -> PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, b"GGUF-dummy-test-file").expect("write dummy model");
    path
}

fn mock_load_options(model_path: PathBuf, mode: &str) -> LoadOptions {
    let mut opts = LoadOptions::from_defaults(model_path, &InferenceDefaults::default());
    opts.health_poll_interval = Duration::from_millis(25);
    opts.startup_timeout = Duration::from_secs(5);
    opts.graceful_shutdown_timeout = Duration::from_secs(2);
    opts.extra_args = vec!["--mock-mode".to_string(), mode.to_string()];
    opts
}

fn is_process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }

    #[cfg(windows)]
    {
        // Use PowerShell-free Win32 check via `std::process::Command` or `tasklist`?
        // Even better, check via `tasklist /FI "PID eq <pid>" /NH` — built into every Windows.
        let out = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
            .output();
        match out {
            Ok(o) => {
                let text = String::from_utf8_lossy(&o.stdout);
                text.contains(&format!("\"{pid}\""))
            }
            Err(_) => false,
        }
    }

    #[cfg(unix)]
    {
        unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
    }
}

async fn wait_for_process_exit(pid: u32, max_wait: Duration) -> bool {
    let deadline = Instant::now() + max_wait;
    while Instant::now() < deadline {
        if !is_process_alive(pid) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    !is_process_alive(pid)
}

type TestFuture = std::pin::Pin<Box<dyn std::future::Future<Output = ()>>>;
type TestCase = (&'static str, fn() -> TestFuture);

async fn run_all_e2e_tests() {
    let tests: &[TestCase] = &[
        ("napping_state_and_errors", || {
            Box::pin(test_napping_state_and_errors())
        }),
        ("validation_and_missing_model", || {
            Box::pin(test_validation_and_missing_model())
        }),
        ("full_lifecycle_load_stream_unload_no_orphan", || {
            Box::pin(test_full_lifecycle_load_stream_unload_no_orphan())
        }),
        ("bearer_key_security_enforced", || {
            Box::pin(test_bearer_key_security_enforced())
        }),
        ("stream_cancellation_aborts_immediately", || {
            Box::pin(test_stream_cancellation_aborts_immediately())
        }),
        ("early_exit_captures_stderr_and_sets_error", || {
            Box::pin(test_early_exit_captures_stderr_and_sets_error())
        }),
        ("startup_timeout_kills_and_reaps_process", || {
            Box::pin(test_startup_timeout_kills_and_reaps_process())
        }),
        ("cancel_during_waking_returns_to_napping", || {
            Box::pin(test_cancel_during_waking_returns_to_napping())
        }),
        ("unexpected_crash_transitions_purring_to_error", || {
            Box::pin(test_unexpected_crash_transitions_purring_to_error())
        }),
        ("drop_manager_kills_sidecar_process", || {
            Box::pin(test_drop_manager_kills_sidecar_process())
        }),
        ("reload_replaces_previous_sidecar", || {
            Box::pin(test_reload_replaces_previous_sidecar())
        }),
    ];

    println!("running {} engine_e2e tests", tests.len());
    for (name, test_fn) in tests {
        let start = Instant::now();
        test_fn().await;
        println!("test {name} ... ok ({:?})", start.elapsed());
    }
    println!("\ntest result: ok. {} passed; 0 failed", tests.len());
}

async fn test_napping_state_and_errors() {
    let manager = test_manager();
    assert!(manager.state().is_napping());

    let err = manager.active_endpoint().await.unwrap_err();
    assert!(matches!(err, EngineError::NotLoaded));
    assert_eq!(err.code(), "engine_not_loaded");

    let req = ChatCompletionRequest::new(vec![ChatMessage::user("hi")]);
    let stream_err = manager
        .stream_chat(req, CancellationToken::new())
        .await
        .err()
        .expect("should fail when napping");
    assert!(matches!(stream_err, EngineError::NotLoaded));
}

async fn test_validation_and_missing_model() {
    let manager = test_manager();
    let dir = tempfile::tempdir().unwrap();

    // Missing model file
    let missing = mock_load_options(dir.path().join("does-not-exist.gguf"), "normal");
    let err = manager.load(missing).await.unwrap_err();
    assert!(matches!(err, EngineError::ModelNotFound(_)));
    assert!(manager.state().is_napping());

    // Invalid context length
    let model = create_dummy_model(&dir, "ok.gguf");
    let mut bad_ctx = mock_load_options(model.clone(), "normal");
    bad_ctx.context_length = 0;
    let err = manager.load(bad_ctx).await.unwrap_err();
    assert!(matches!(err, EngineError::InvalidLoadConfig(_)));

    // Zero threads
    let mut bad_threads = mock_load_options(model, "normal");
    bad_threads.threads = Some(0);
    let err = manager.load(bad_threads).await.unwrap_err();
    assert!(matches!(err, EngineError::InvalidLoadConfig(_)));
}

async fn test_full_lifecycle_load_stream_unload_no_orphan() {
    let manager = test_manager();
    let dir = tempfile::tempdir().unwrap();
    let model = create_dummy_model(&dir, "catlm-mini-q4.gguf");

    let mut rx = manager.subscribe();
    let state_task = tokio::spawn(async move {
        let mut seen = Vec::new();
        while rx.changed().await.is_ok() {
            let st = rx.borrow_and_update().clone();
            let tag = match st {
                EngineState::Napping => "napping",
                EngineState::Waking { .. } => "waking",
                EngineState::Purring { .. } => "purring",
                EngineState::Error { .. } => "error",
            };
            seen.push(tag);
            if seen.len() >= 3 {
                break;
            }
        }
        seen
    });

    let endpoint = manager
        .load(mock_load_options(model, "normal"))
        .await
        .expect("load should succeed");

    assert!(manager.state().is_purring());
    assert!(is_process_alive(endpoint.pid));

    // Debug representation must redact api_key.
    let debug_str = format!("{endpoint:?}");
    assert!(!debug_str.contains(&endpoint.api_key));
    assert!(debug_str.contains("<redacted>"));

    // Stream chat completion tokens.
    let req = ChatCompletionRequest::new(vec![ChatMessage::user("Say hello")]);
    let mut stream = manager
        .stream_chat(req, CancellationToken::new())
        .await
        .expect("stream should start");

    let mut full_text = String::new();
    let mut saw_ttft = false;
    let mut saw_usage = false;
    let mut saw_done = false;
    while let Some(item) = stream.next().await {
        let chunk = item.expect("chunk ok");
        full_text.push_str(&chunk.delta);
        if chunk.ttft_ms.is_some() {
            saw_ttft = true;
        }
        if let Some(u) = chunk.usage {
            assert_eq!(u.total_tokens, 9);
            saw_usage = true;
        }
        if chunk.done {
            saw_done = true;
        }
    }

    assert_eq!(full_text, "Meow from CatLM!");
    assert!(saw_ttft);
    assert!(saw_usage);
    assert!(saw_done);

    // Unload cleanly and verify process is gone.
    manager.unload().await.expect("unload ok");
    assert!(manager.state().is_napping());
    assert!(
        wait_for_process_exit(endpoint.pid, Duration::from_secs(3)).await,
        "sidecar PID {} should be dead after unload",
        endpoint.pid
    );

    let transitions = tokio::time::timeout(Duration::from_secs(2), state_task)
        .await
        .expect("state watcher finished")
        .expect("state watcher ok");
    assert_eq!(transitions, vec!["waking", "purring", "napping"]);
}

async fn test_bearer_key_security_enforced() {
    let manager = test_manager();
    let dir = tempfile::tempdir().unwrap();
    let model = create_dummy_model(&dir, "sec.gguf");

    let endpoint = manager
        .load(mock_load_options(model, "normal"))
        .await
        .expect("load ok");

    // Request without Bearer key must be rejected with 401.
    let resp = manager
        .http_client()
        .get(endpoint.health_url())
        .send()
        .await
        .expect("http send ok");
    assert_eq!(resp.status().as_u16(), 401);

    manager.unload().await.unwrap();
}

async fn test_stream_cancellation_aborts_immediately() {
    let manager = test_manager();
    let dir = tempfile::tempdir().unwrap();
    let model = create_dummy_model(&dir, "slow.gguf");

    manager
        .load(mock_load_options(model, "slow_stream"))
        .await
        .expect("load ok");

    let cancel = CancellationToken::new();
    let req = ChatCompletionRequest::new(vec![ChatMessage::user("count to 200")]);
    let mut stream = manager
        .stream_chat(req, cancel.clone())
        .await
        .expect("stream start ok");

    let mut received = 0usize;
    let started = Instant::now();
    let mut saw_cancelled = false;
    while let Some(item) = stream.next().await {
        match item {
            Ok(chunk) if !chunk.delta.is_empty() => {
                received += 1;
                if received == 2 {
                    cancel.cancel();
                }
            }
            Ok(_) => {}
            Err(EngineError::Cancelled) => {
                saw_cancelled = true;
                break;
            }
            Err(other) => panic!("unexpected stream error: {other}"),
        }
    }

    assert_eq!(received, 2);
    assert!(saw_cancelled, "expected EngineError::Cancelled");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "cancellation should abort promptly, took {:?}",
        started.elapsed()
    );

    manager.unload().await.unwrap();
}

async fn test_early_exit_captures_stderr_and_sets_error() {
    let manager = test_manager();
    let dir = tempfile::tempdir().unwrap();
    let model = create_dummy_model(&dir, "broken.gguf");

    let err = manager
        .load(mock_load_options(model, "early_exit"))
        .await
        .unwrap_err();

    match err {
        EngineError::ProcessExitedEarly {
            status,
            last_stderr,
        } => {
            assert_eq!(status, Some(42));
            assert!(
                last_stderr.contains("failed to load model tensor"),
                "stderr was: {last_stderr}"
            );
        }
        other => panic!("expected ProcessExitedEarly, got {other:?}"),
    }

    assert!(matches!(manager.state(), EngineState::Error { .. }));
}

async fn test_startup_timeout_kills_and_reaps_process() {
    let manager = test_manager();
    let dir = tempfile::tempdir().unwrap();
    let model = create_dummy_model(&dir, "hang.gguf");

    let mut opts = mock_load_options(model, "hang_health");
    opts.startup_timeout = Duration::from_millis(350);

    let err = manager.load(opts).await.unwrap_err();
    assert!(matches!(err, EngineError::StartupTimeout { .. }));
    assert!(matches!(manager.state(), EngineState::Error { .. }));
}

async fn test_cancel_during_waking_returns_to_napping() {
    let manager = test_manager();
    let dir = tempfile::tempdir().unwrap();
    let model = create_dummy_model(&dir, "cancel-load.gguf");

    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(120)).await;
        cancel_trigger.cancel();
    });

    let err = manager
        .load_with_cancel(mock_load_options(model, "hang_health"), cancel)
        .await
        .unwrap_err();

    assert!(matches!(err, EngineError::Cancelled));
    assert!(manager.state().is_napping());
}

async fn test_unexpected_crash_transitions_purring_to_error() {
    let manager = test_manager();
    let dir = tempfile::tempdir().unwrap();
    let model = create_dummy_model(&dir, "crash.gguf");

    let mut rx = manager.subscribe();
    let endpoint = manager
        .load(mock_load_options(model, "crash_after_ready"))
        .await
        .expect("initial load should succeed");
    assert!(manager.state().is_purring());

    // Wait for supervisor to detect the unexpected crash.
    let crashed = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            rx.changed().await.expect("watch channel open");
            if let EngineState::Error {
                message,
                last_stderr,
                ..
            } = rx.borrow().clone()
            {
                return (message, last_stderr);
            }
        }
    })
    .await
    .expect("supervisor should detect crash");

    assert!(crashed.0.contains("exited unexpectedly"));
    assert!(
        crashed
            .1
            .as_deref()
            .unwrap_or("")
            .contains("simulated GPU driver fault"),
        "expected stderr in crash state, got {:?}",
        crashed.1
    );
    assert!(matches!(
        manager.active_endpoint().await,
        Err(EngineError::NotLoaded)
    ));
    assert!(wait_for_process_exit(endpoint.pid, Duration::from_secs(2)).await);
}

async fn test_drop_manager_kills_sidecar_process() {
    let dir = tempfile::tempdir().unwrap();
    let model = create_dummy_model(&dir, "drop-test.gguf");

    let pid = {
        let manager = test_manager();
        let endpoint = manager
            .load(mock_load_options(model, "normal"))
            .await
            .expect("load ok");
        assert!(is_process_alive(endpoint.pid));
        endpoint.pid
    }; // `manager` dropped here without calling `unload()`.

    assert!(
        wait_for_process_exit(pid, Duration::from_secs(3)).await,
        "sidecar PID {pid} must be terminated when EngineManager is dropped"
    );
}

async fn test_reload_replaces_previous_sidecar() {
    let manager = test_manager();
    let dir = tempfile::tempdir().unwrap();
    let model_a = create_dummy_model(&dir, "model-a.gguf");
    let model_b = create_dummy_model(&dir, "model-b.gguf");

    let ep_a = manager
        .load(mock_load_options(model_a, "normal"))
        .await
        .expect("load A ok");
    assert!(is_process_alive(ep_a.pid));

    let ep_b = manager
        .load(mock_load_options(model_b, "normal"))
        .await
        .expect("load B ok");
    assert_ne!(ep_a.pid, ep_b.pid);
    assert!(is_process_alive(ep_b.pid));
    assert!(
        wait_for_process_exit(ep_a.pid, Duration::from_secs(3)).await,
        "previous sidecar PID {} should be terminated on reload",
        ep_a.pid
    );

    manager.unload().await.unwrap();
    assert!(wait_for_process_exit(ep_b.pid, Duration::from_secs(3)).await);
}
