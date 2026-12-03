use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::post;
use axum::Router;
use bytes::Bytes;
use catlm_core::{ApiConfig, KvCacheType};
use catlm_engine::{
    build_loopback_client, ActiveModelInfo, EngineEndpoint, EngineEndpointInfo, EngineError,
    EngineState,
};
use catlm_server::{
    ApiGateway, BoxFuture, GatewayError, HealthResponse, ModelsListResponse, OpenAiErrorResponse,
    UpstreamProvider,
};
use futures_util::StreamExt;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, Notify};
use tokio_util::sync::CancellationToken;

struct MockUpstream {
    state: RwLock<EngineState>,
    endpoint: RwLock<Option<EngineEndpoint>>,
    client: reqwest::Client,
}

impl MockUpstream {
    fn napping() -> Arc<Self> {
        Arc::new(Self {
            state: RwLock::new(EngineState::Napping),
            endpoint: RwLock::new(None),
            client: build_loopback_client(),
        })
    }

    fn set_state(&self, state: EngineState, endpoint: Option<EngineEndpoint>) {
        *self.state.write().unwrap() = state;
        *self.endpoint.write().unwrap() = endpoint;
    }

    fn purring(port: u16, api_key: &str, model_id: &str) -> Arc<Self> {
        let model = sample_model_info(model_id);
        let endpoint = EngineEndpoint {
            base_url: format!("http://127.0.0.1:{port}"),
            port,
            pid: 4242,
            api_key: api_key.to_string(),
            model_id: model_id.to_string(),
        };
        let state = EngineState::Purring {
            model,
            endpoint: EngineEndpointInfo {
                base_url: endpoint.base_url.clone(),
                port,
                pid: 4242,
            },
            loaded_at_ms: 1_700_000_000_000,
        };
        Arc::new(Self {
            state: RwLock::new(state),
            endpoint: RwLock::new(Some(endpoint)),
            client: build_loopback_client(),
        })
    }
}

impl UpstreamProvider for MockUpstream {
    fn engine_state(&self) -> EngineState {
        self.state.read().unwrap().clone()
    }

    fn active_endpoint(&self) -> BoxFuture<'_, std::result::Result<EngineEndpoint, EngineError>> {
        let ep = self.endpoint.read().unwrap().clone();
        Box::pin(async move { ep.ok_or(EngineError::NotLoaded) })
    }

    fn http_client(&self) -> &reqwest::Client {
        &self.client
    }
}

fn sample_model_info(model_id: &str) -> ActiveModelInfo {
    ActiveModelInfo {
        model_path: PathBuf::from(format!("/models/{model_id}.gguf")),
        model_id: model_id.to_string(),
        gpu_layers: 32,
        context_length: 4096,
        threads: Some(8),
        batch_size: 512,
        flash_attention: true,
        kv_cache_type: KvCacheType::F16,
    }
}

fn ephemeral_api_config() -> ApiConfig {
    ApiConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        enabled: true,
        cors_allowed_origins: vec!["*".to_string()],
    }
}

#[derive(Clone)]
struct MockLlamaState {
    expected_bearer: String,
    upstream_aborted: Arc<AtomicBool>,
    abort_notify: Arc<Notify>,
}

async fn start_mock_llama_server(
    expected_api_key: &str,
) -> (u16, Arc<AtomicBool>, Arc<Notify>, CancellationToken) {
    let upstream_aborted = Arc::new(AtomicBool::new(false));
    let abort_notify = Arc::new(Notify::new());
    let state = MockLlamaState {
        expected_bearer: format!("Bearer {expected_api_key}"),
        upstream_aborted: Arc::clone(&upstream_aborted),
        abort_notify: Arc::clone(&abort_notify),
    };

    let router = Router::new()
        .route("/v1/chat/completions", post(mock_llama_chat_handler))
        .with_state(state);

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let cancel = CancellationToken::new();
    let server_cancel = cancel.clone();

    tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(server_cancel.cancelled_owned())
            .await;
    });

    (port, upstream_aborted, abort_notify, cancel)
}

async fn mock_llama_chat_handler(
    State(state): State<MockLlamaState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let auth = headers
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if auth != state.expected_bearer {
        return Response::builder()
            .status(StatusCode::UNAUTHORIZED)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(
                r#"{"error":{"message":"invalid session key","type":"authentication_error","param":null,"code":"invalid_api_key"}}"#,
            ))
            .unwrap();
    }

    let payload: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
    let mode = payload
        .get("mock_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("normal");

    match mode {
        "upstream_openai_error" => {
            return Response::builder()
                .status(StatusCode::TOO_MANY_REQUESTS)
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"error":{"message":"slot busy","type":"rate_limit_error","param":null,"code":"server_busy"}}"#,
                ))
                .unwrap();
        }
        "upstream_plain_error" => {
            return Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .header(CONTENT_TYPE, "text/plain")
                .body(Body::from("cuda out of memory"))
                .unwrap();
        }
        "slow_stream" => {
            let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(4);
            let aborted = Arc::clone(&state.upstream_aborted);
            let notify = Arc::clone(&state.abort_notify);
            tokio::spawn(async move {
                let first = Bytes::from_static(
                    b"data: {\"id\":\"cmpl-slow\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Purr\"}}]}\n\n",
                );
                if tx.send(Ok(first)).await.is_err() {
                    aborted.store(true, Ordering::SeqCst);
                    notify.notify_waiters();
                    return;
                }
                for i in 0..50 {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    let chunk = Bytes::from(format!(
                        "data: {{\"id\":\"cmpl-slow\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\" {i}\"}}}}]}}\n\n"
                    ));
                    if tx.send(Ok(chunk)).await.is_err() {
                        aborted.store(true, Ordering::SeqCst);
                        notify.notify_waiters();
                        return;
                    }
                }
                let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
            });

            let stream = futures_util::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|item| (item, rx))
            });
            return Response::builder()
                .status(StatusCode::OK)
                .header(CONTENT_TYPE, "text/event-stream")
                .body(Body::from_stream(stream))
                .unwrap();
        }
        _ => {}
    }

    let is_stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    if is_stream {
        let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(8);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            let _ = tx
                .send(Ok(Bytes::from_static(
                    b"data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Meow\"}}]}\n\n",
                )))
                .await;
            tokio::time::sleep(Duration::from_millis(15)).await;
            let _ = tx
                .send(Ok(Bytes::from_static(
                    b"data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world!\"}}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n",
                )))
                .await;
            let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
        });

        let stream = futures_util::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, "text/event-stream")
            .body(Body::from_stream(stream))
            .unwrap()
    } else {
        tokio::time::sleep(Duration::from_millis(10)).await;
        Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(
                r#"{"id":"cmpl-sync","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"Purrfect!"}}],"usage":{"prompt_tokens":4,"completion_tokens":3,"total_tokens":7}}"#,
            ))
            .unwrap()
    }
}

#[tokio::test]
async fn napping_waking_and_error_states_return_openai_503_errors() {
    let upstream = MockUpstream::napping();
    let gateway = ApiGateway::start(&ephemeral_api_config(), upstream.clone())
        .await
        .unwrap();
    let client = build_loopback_client();

    // 1. Napping -> /health is 200 (ready=false), /v1/models is empty, /v1/chat/completions is 503.
    let health: HealthResponse = client
        .get(format!("{}/health", gateway.base_url()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health.status, "napping");
    assert!(!health.ready);
    assert!(health.model.is_none());

    let models: ModelsListResponse = client
        .get(format!("{}/v1/models", gateway.base_url()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models.object, "list");
    assert!(models.data.is_empty());

    let resp = client
        .post(format!("{}/v1/chat/completions", gateway.base_url()))
        .json(&serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let err: OpenAiErrorResponse = resp.json().await.unwrap();
    assert!(err.error.message.contains("CatLM is napping"));
    assert_eq!(err.error.code.as_deref(), Some("model_not_loaded"));

    // 2. Waking -> 503 with model_loading.
    upstream.set_state(
        EngineState::Waking {
            model: sample_model_info("qwen2.5-7b"),
            started_at_ms: 1_700_000_000_000,
        },
        None,
    );
    let resp = client
        .post(format!("{}/v1/chat/completions", gateway.base_url()))
        .json(&serde_json::json!({ "messages": [] }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let err: OpenAiErrorResponse = resp.json().await.unwrap();
    assert!(err.error.message.contains("CatLM is waking up"));
    assert!(err.error.message.contains("qwen2.5-7b"));
    assert_eq!(err.error.code.as_deref(), Some("model_loading"));

    // 3. Error -> 503 with engine_error.
    upstream.set_state(
        EngineState::Error {
            message: "vulkan init failed".to_string(),
            last_stderr: None,
            failed_at_ms: 1_700_000_000_000,
        },
        None,
    );
    let resp = client
        .post(format!("{}/v1/chat/completions", gateway.base_url()))
        .json(&serde_json::json!({ "messages": [] }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let err: OpenAiErrorResponse = resp.json().await.unwrap();
    assert_eq!(err.error.code.as_deref(), Some("engine_error"));
    assert!(err.error.message.contains("vulkan init failed"));

    gateway.shutdown().await.unwrap();
}

#[tokio::test]
async fn streaming_proxy_forwards_sse_zero_copy_and_records_telemetry() {
    let secret = "super-secret-sidecar-token-12345";
    let (llama_port, _aborted, _notify, llama_cancel) = start_mock_llama_server(secret).await;
    let upstream = MockUpstream::purring(llama_port, secret, "llama-3.2-3b");
    let gateway = ApiGateway::start(&ephemeral_api_config(), upstream)
        .await
        .unwrap();
    let client = build_loopback_client();

    // /v1/models reports active model.
    let models: ModelsListResponse = client
        .get(format!("{}/v1/models", gateway.base_url()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models.data.len(), 1);
    assert_eq!(models.data[0].id, "llama-3.2-3b");
    assert_eq!(models.data[0].owned_by, "catlm");

    // Stream /v1/chat/completions.
    let resp = client
        .post(format!("{}/v1/chat/completions", gateway.base_url()))
        .json(&serde_json::json!({
            "model": "llama-3.2-3b",
            "stream": true,
            "messages": [{"role": "user", "content": "Say meow"}]
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let content_type = resp
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(content_type.starts_with("text/event-stream"));
    assert!(resp.headers().get("x-catlm-request-id").is_some());

    // Ensure session secret never leaks in response headers.
    for (_, val) in resp.headers() {
        assert!(!val.to_str().unwrap_or("").contains(secret));
    }

    let body_text = resp.text().await.unwrap();
    assert!(body_text.contains("\"content\":\"Meow\""));
    assert!(body_text.contains("\"content\":\" world!\""));
    assert!(body_text.contains("data: [DONE]"));
    assert!(!body_text.contains(secret));

    // Telemetry should be updated once the stream finishes.
    tokio::time::sleep(Duration::from_millis(20)).await;
    let snap = gateway.telemetry().snapshot();
    assert_eq!(snap.active_requests, 0);
    assert_eq!(snap.total_requests, 1);
    assert_eq!(snap.aborted_requests, 0);
    let last = snap.last_request.expect("last_request telemetry recorded");
    assert!(last.is_streaming);
    assert_eq!(last.model, "llama-3.2-3b");
    assert_eq!(last.completion_tokens, 2);
    assert!(last.ttft_ms.is_some());
    assert!(last.tokens_per_sec.is_some_and(|v| v > 0.0));
    assert!(!last.aborted);

    gateway.shutdown().await.unwrap();
    llama_cancel.cancel();
}

#[tokio::test]
async fn non_streaming_proxy_forwards_json_and_telemetry_headers() {
    let secret = "non-stream-secret";
    let (llama_port, _aborted, _notify, llama_cancel) = start_mock_llama_server(secret).await;
    let upstream = MockUpstream::purring(llama_port, secret, "mistral-7b");
    let gateway = ApiGateway::start(&ephemeral_api_config(), upstream)
        .await
        .unwrap();
    let client = build_loopback_client();

    let resp = client
        .post(format!("{}/v1/chat/completions", gateway.base_url()))
        .json(&serde_json::json!({
            "stream": false,
            "messages": [{"role": "user", "content": "Hello"}]
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    assert!(resp.headers().get("x-catlm-ttft-ms").is_some());
    assert!(resp.headers().get("x-catlm-tokens-per-sec").is_some());

    let json: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(json["choices"][0]["message"]["content"], "Purrfect!");

    let snap = gateway.telemetry().snapshot();
    assert_eq!(snap.active_requests, 0);
    let last = snap.last_request.unwrap();
    assert!(!last.is_streaming);
    assert_eq!(last.completion_tokens, 3);
    assert!(!last.aborted);

    gateway.shutdown().await.unwrap();
    llama_cancel.cancel();
}

#[tokio::test]
async fn client_disconnect_mid_stream_cancels_upstream_and_clears_active_count() {
    let secret = "abort-secret";
    let (llama_port, upstream_aborted, abort_notify, llama_cancel) =
        start_mock_llama_server(secret).await;
    let upstream = MockUpstream::purring(llama_port, secret, "slow-cat");
    let gateway = ApiGateway::start(&ephemeral_api_config(), upstream)
        .await
        .unwrap();
    let client = build_loopback_client();

    let resp = client
        .post(format!("{}/v1/chat/completions", gateway.base_url()))
        .json(&serde_json::json!({
            "stream": true,
            "mock_mode": "slow_stream",
            "messages": [{"role": "user", "content": "count"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let mut stream = resp.bytes_stream();
    let first = stream.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).contains("Purr"));

    // Drop the client response stream early to simulate Ctrl-C / client disconnect.
    drop(stream);

    // Wait for upstream handler to detect the closed connection.
    let _ = tokio::time::timeout(Duration::from_secs(2), abort_notify.notified()).await;
    assert!(
        upstream_aborted.load(Ordering::SeqCst),
        "upstream stream should be aborted promptly when downstream disconnects"
    );

    // Wait briefly for Drop telemetry to flush.
    tokio::time::sleep(Duration::from_millis(50)).await;
    let snap = gateway.telemetry().snapshot();
    assert_eq!(snap.active_requests, 0);
    assert_eq!(snap.aborted_requests, 1);
    assert!(snap.last_request.unwrap().aborted);

    gateway.shutdown().await.unwrap();
    llama_cancel.cancel();
}

#[tokio::test]
async fn invalid_json_unknown_route_and_upstream_errors_return_openai_envelopes() {
    let secret = "err-secret";
    let (llama_port, _aborted, _notify, llama_cancel) = start_mock_llama_server(secret).await;
    let upstream = MockUpstream::purring(llama_port, secret, "err-cat");
    let gateway = ApiGateway::start(&ephemeral_api_config(), upstream.clone())
        .await
        .unwrap();
    let client = build_loopback_client();

    // Malformed JSON -> 400.
    let resp = client
        .post(format!("{}/v1/chat/completions", gateway.base_url()))
        .header(CONTENT_TYPE, "application/json")
        .body("{not-json")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let err: OpenAiErrorResponse = resp.json().await.unwrap();
    assert_eq!(err.error.code.as_deref(), Some("invalid_json"));

    // Unknown route -> 404 OpenAI envelope.
    let resp = client
        .get(format!("{}/v1/does-not-exist", gateway.base_url()))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let err: OpenAiErrorResponse = resp.json().await.unwrap();
    assert_eq!(err.error.code.as_deref(), Some("not_found"));

    // Upstream OpenAI JSON error -> status & body preserved.
    let resp = client
        .post(format!("{}/v1/chat/completions", gateway.base_url()))
        .json(&serde_json::json!({ "mock_mode": "upstream_openai_error" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    let err: OpenAiErrorResponse = resp.json().await.unwrap();
    assert_eq!(err.error.code.as_deref(), Some("server_busy"));

    // Upstream plain text error -> wrapped in OpenAI envelope.
    let resp = client
        .post(format!("{}/v1/chat/completions", gateway.base_url()))
        .json(&serde_json::json!({ "mock_mode": "upstream_plain_error" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let err: OpenAiErrorResponse = resp.json().await.unwrap();
    assert!(err.error.message.contains("cuda out of memory"));

    // Upstream unreachable -> 502 Bad Gateway.
    llama_cancel.cancel();
    tokio::time::sleep(Duration::from_millis(30)).await;
    let resp = client
        .post(format!("{}/v1/chat/completions", gateway.base_url()))
        .json(&serde_json::json!({ "messages": [] }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    let err: OpenAiErrorResponse = resp.json().await.unwrap();
    assert_eq!(err.error.code.as_deref(), Some("upstream_error"));

    gateway.shutdown().await.unwrap();
}

#[tokio::test]
async fn cors_and_graceful_shutdown_port_rebind() {
    let upstream = MockUpstream::napping();

    // Invalid CORS origin is rejected cleanly without panicking.
    let bad_cfg = ApiConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        enabled: true,
        cors_allowed_origins: vec!["http://bad\norigin".to_string()],
    };
    let err = ApiGateway::start(&bad_cfg, upstream.clone())
        .await
        .err()
        .expect("invalid origin should fail");
    assert!(matches!(err, GatewayError::InvalidCorsOrigin { .. }));
    assert_eq!(err.code(), "gateway_invalid_cors_origin");

    // Valid explicit CORS origin works and shutdown frees the port for immediate rebind.
    // Pick a free port outside the OS ephemeral range (32768..65535) so parallel tests
    // allocating ephemeral sockets cannot race with the post-shutdown rebind check.
    let mut base_cfg = ApiConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        enabled: true,
        cors_allowed_origins: vec!["http://localhost:5173".to_string()],
    };
    let mut gateway_opt = None;
    for candidate_port in 18400..18900 {
        let cfg = ApiConfig {
            port: candidate_port,
            ..base_cfg.clone()
        };
        match ApiGateway::start(&cfg, upstream.clone()).await {
            Ok(gw) => {
                base_cfg.port = candidate_port;
                gateway_opt = Some(gw);
                break;
            }
            Err(GatewayError::BindFailed { .. }) => continue,
            Err(err) => panic!("unexpected gateway start error: {err}"),
        }
    }
    let gateway = gateway_opt.expect("should find a free non-ephemeral loopback port");
    let bound_port = gateway.local_addr().port();

    let client = build_loopback_client();
    let resp = client
        .request(
            reqwest::Method::OPTIONS,
            format!("{}/v1/chat/completions", gateway.base_url()),
        )
        .header("origin", "http://localhost:5173")
        .header("access-control-request-method", "POST")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("http://localhost:5173")
    );

    // Close the client's idle keep-alive pool before shutting down and rebinding.
    drop(resp);
    drop(client);

    gateway.shutdown().await.unwrap();

    // Rebind the exact same port immediately after shutdown.
    let rebind_cfg = ApiConfig {
        port: bound_port,
        ..base_cfg
    };
    let gateway2 = ApiGateway::start(&rebind_cfg, upstream).await.unwrap();
    assert_eq!(gateway2.local_addr().port(), bound_port);
    gateway2.shutdown().await.unwrap();
}

#[tokio::test]
async fn live_curl_streaming_against_gateway() {
    let secret = "curl-live-test-secret";
    let (llama_port, _aborted, _notify, llama_cancel) = start_mock_llama_server(secret).await;
    let upstream = MockUpstream::purring(llama_port, secret, "catlm-curl-test");

    // Prefer the default port 1234 from ApiConfig::default(), falling back to an
    // ephemeral port if 1234 is already in use on the host machine.
    let default_cfg = ApiConfig::default();
    let gateway = match ApiGateway::start(&default_cfg, upstream.clone()).await {
        Ok(handle) => handle,
        Err(GatewayError::BindFailed { .. }) => {
            ApiGateway::start(&ephemeral_api_config(), upstream)
                .await
                .unwrap()
        }
        Err(err) => panic!("unexpected gateway start error: {err}"),
    };

    let url = format!("{}/v1/chat/completions", gateway.base_url());
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let output = tokio::process::Command::new(curl_bin)
        .args([
            "-sS",
            "-N",
            "--noproxy",
            "127.0.0.1",
            "-X",
            "POST",
            &url,
            "-H",
            "Content-Type: application/json",
            "-d",
            r#"{"model":"catlm-curl-test","stream":true,"messages":[{"role":"user","content":"Say meow"}]}"#,
        ])
        .output()
        .await
        .expect("curl must be available to execute live streaming test");

    assert!(
        output.status.success(),
        "curl failed (status={:?}): {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("\"content\":\"Meow\""),
        "stdout was: {stdout}"
    );
    assert!(
        stdout.contains("\"content\":\" world!\""),
        "stdout was: {stdout}"
    );
    assert!(stdout.contains("data: [DONE]"), "stdout was: {stdout}");

    gateway.shutdown().await.unwrap();
    llama_cancel.cancel();
}
