use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::extract::State;
use axum::http::header::{ACCEPT, AUTHORIZATION, CACHE_CONTROL, CONNECTION, CONTENT_TYPE};
use axum::http::{HeaderName, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use catlm_engine::EngineState;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tracing::warn;
use uuid::Uuid;

use crate::error::ApiError;
use crate::telemetry::{
    compute_tokens_per_sec, extract_non_streaming_completion_tokens, RequestTelemetry,
    TelemetryProxyStream, TelemetrySnapshot, TelemetryTracker,
};
use crate::upstream::UpstreamProvider;

const MAX_UPSTREAM_ERROR_BODY_BYTES: usize = 8 * 1024;

static HEADER_X_ACCEL_BUFFERING: HeaderName = HeaderName::from_static("x-accel-buffering");
static HEADER_X_CATLM_REQUEST_ID: HeaderName = HeaderName::from_static("x-catlm-request-id");
static HEADER_X_CATLM_TTFT_MS: HeaderName = HeaderName::from_static("x-catlm-ttft-ms");
static HEADER_X_CATLM_TPS: HeaderName = HeaderName::from_static("x-catlm-tokens-per-sec");

/// Shared Axum router state for the CatLM OpenAI-compatible HTTP gateway.
#[derive(Clone)]
pub struct GatewayState {
    pub upstream: Arc<dyn UpstreamProvider>,
    pub telemetry: Arc<TelemetryTracker>,
}

impl GatewayState {
    pub fn new(upstream: Arc<dyn UpstreamProvider>) -> Self {
        Self {
            upstream,
            telemetry: Arc::new(TelemetryTracker::new()),
        }
    }
}

/// JSON payload returned by `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    /// Human-readable gateway/engine status (`"ok"`, `"napping"`, `"waking"`, `"error"`).
    pub status: String,
    /// `true` when a model is loaded and ready to serve inference requests.
    pub ready: bool,
    /// Currently loaded or loading model ID, if any.
    pub model: Option<String>,
    /// Detailed lock-free engine state snapshot.
    pub engine: EngineState,
    /// Latest gateway request and throughput telemetry.
    pub telemetry: TelemetrySnapshot,
}

/// OpenAI-compatible `GET /v1/models` list response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsListResponse {
    pub object: String,
    pub data: Vec<ModelCard>,
}

/// Single model entry in `GET /v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCard {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

/// Minimal peek into a `/v1/chat/completions` request body.
///
/// Validates that the payload is a JSON object while avoiding allocating a full
/// `serde_json::Value` tree, so all OpenAI-compatible parameters (`tools`,
/// `response_format`, `seed`, `top_k`, etc.) are forwarded verbatim.
#[derive(Deserialize)]
struct ChatRequestPeek {
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    model: Option<String>,
}

/// `GET /health` — Always returns `200 OK` for gateway liveness along with
/// engine status (`napping`, `waking`, `ok`, `error`) and telemetry.
pub async fn handle_health(State(state): State<GatewayState>) -> Json<HealthResponse> {
    let engine = state.upstream.engine_state();
    let (status, ready, model) = match &engine {
        EngineState::Purring { model, .. } => ("ok", true, Some(model.model_id.clone())),
        EngineState::Napping => ("napping", false, None),
        EngineState::Waking { model, .. } => ("waking", false, Some(model.model_id.clone())),
        EngineState::Error { .. } => ("error", false, None),
    };

    Json(HealthResponse {
        status: status.to_string(),
        ready,
        model,
        engine,
        telemetry: state.telemetry.snapshot(),
    })
}

/// `GET /v1/models` — Returns the currently loaded model in OpenAI list format,
/// or an empty list when CatLM is napping/waking so OpenAI SDK clients do not
/// fail during initialization.
pub async fn handle_models(State(state): State<GatewayState>) -> Json<ModelsListResponse> {
    let data = match state.upstream.engine_state() {
        EngineState::Purring {
            model,
            loaded_at_ms,
            ..
        } => vec![ModelCard {
            id: model.model_id,
            object: "model".to_string(),
            created: loaded_at_ms / 1000,
            owned_by: "catlm".to_string(),
        }],
        EngineState::Napping | EngineState::Waking { .. } | EngineState::Error { .. } => {
            Vec::new()
        }
    };

    Json(ModelsListResponse {
        object: "list".to_string(),
        data,
    })
}

/// `POST /v1/chat/completions` — Proxies streaming (zero-copy SSE) and
/// non-streaming chat completion requests to the active `llama-server` sidecar.
pub async fn handle_chat_completions(
    State(state): State<GatewayState>,
    body: Bytes,
) -> std::result::Result<Response, ApiError> {
    let endpoint = match state.upstream.active_endpoint().await {
        Ok(endpoint) => endpoint,
        Err(_) => {
            return Err(match state.upstream.engine_state() {
                EngineState::Waking { model, .. } => ApiError::waking(&model.model_id),
                EngineState::Error { message, .. } => ApiError::engine_error(&message),
                EngineState::Napping | EngineState::Purring { .. } => ApiError::napping(),
            });
        }
    };

    let peek: ChatRequestPeek = serde_json::from_slice(&body).map_err(|err| {
        ApiError::bad_request("invalid_json", format!("invalid JSON request body: {err}"))
    })?;

    let is_streaming = peek.stream.unwrap_or(false);
    let model_label = peek
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| endpoint.model_id.clone());
    let request_id = format!("chatcmpl-{}", Uuid::new_v4().simple());

    let active_guard = state.telemetry.begin_request();
    let request_started = Instant::now();

    let upstream_response = match state
        .upstream
        .http_client()
        .post(endpoint.chat_completions_url())
        .header(AUTHORIZATION, endpoint.bearer_header())
        .header(CONTENT_TYPE, "application/json")
        .header(
            ACCEPT,
            if is_streaming {
                "text/event-stream"
            } else {
                "application/json"
            },
        )
        .body(body)
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(err) => {
            warn!(
                request_id = %request_id,
                error = %err,
                "failed to forward /v1/chat/completions to upstream sidecar"
            );
            state.telemetry.record_completion(RequestTelemetry {
                request_id,
                model: model_label,
                is_streaming,
                ttft_ms: None,
                completion_tokens: 0,
                tokens_per_sec: None,
                total_duration_ms: request_started.elapsed().as_millis() as u64,
                aborted: true,
            });
            drop(active_guard);

            return if err.is_timeout() {
                Err(ApiError::gateway_timeout(
                    "upstream inference engine timed out",
                ))
            } else {
                Err(ApiError::bad_gateway(format!(
                    "failed to reach upstream inference engine: {err}"
                )))
            };
        }
    };

    if !upstream_response.status().is_success() {
        let status = StatusCode::from_u16(upstream_response.status().as_u16())
            .unwrap_or(StatusCode::BAD_GATEWAY);
        let err_body = read_bounded_text(upstream_response, MAX_UPSTREAM_ERROR_BODY_BYTES).await;
        state.telemetry.record_completion(RequestTelemetry {
            request_id,
            model: model_label,
            is_streaming,
            ttft_ms: None,
            completion_tokens: 0,
            tokens_per_sec: None,
            total_duration_ms: request_started.elapsed().as_millis() as u64,
            aborted: true,
        });
        drop(active_guard);
        return Err(ApiError::from_upstream_status(status, err_body));
    }

    if is_streaming {
        let proxy_stream = TelemetryProxyStream::new(
            upstream_response.bytes_stream(),
            request_started,
            Arc::clone(&state.telemetry),
            active_guard,
            request_id.clone(),
            model_label,
        );

        let mut response = Response::new(Body::from_stream(proxy_stream));
        *response.status_mut() = StatusCode::OK;
        let headers = response.headers_mut();
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        headers.insert(CONNECTION, HeaderValue::from_static("keep-alive"));
        headers.insert(
            HEADER_X_ACCEL_BUFFERING.clone(),
            HeaderValue::from_static("no"),
        );
        if let Ok(val) = HeaderValue::from_str(&request_id) {
            headers.insert(HEADER_X_CATLM_REQUEST_ID.clone(), val);
        }
        return Ok(response);
    }

    // Non-streaming path: forward exact response bytes and record latency/usage telemetry.
    let resp_bytes = match upstream_response.bytes().await {
        Ok(bytes) => bytes,
        Err(err) => {
            state.telemetry.record_completion(RequestTelemetry {
                request_id,
                model: model_label,
                is_streaming: false,
                ttft_ms: None,
                completion_tokens: 0,
                tokens_per_sec: None,
                total_duration_ms: request_started.elapsed().as_millis() as u64,
                aborted: true,
            });
            drop(active_guard);
            return Err(ApiError::bad_gateway(format!(
                "failed to read upstream response body: {err}"
            )));
        }
    };

    let finished_at = Instant::now();
    let total_duration_ms = finished_at
        .saturating_duration_since(request_started)
        .as_millis() as u64;
    let completion_tokens = extract_non_streaming_completion_tokens(&resp_bytes);
    let tokens_per_sec =
        compute_tokens_per_sec(completion_tokens, request_started, None, finished_at);

    state.telemetry.record_completion(RequestTelemetry {
        request_id: request_id.clone(),
        model: model_label,
        is_streaming: false,
        ttft_ms: Some(total_duration_ms),
        completion_tokens,
        tokens_per_sec,
        total_duration_ms,
        aborted: false,
    });
    drop(active_guard);

    let mut response = Response::new(Body::from(resp_bytes));
    *response.status_mut() = StatusCode::OK;
    let headers = response.headers_mut();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if let Ok(val) = HeaderValue::from_str(&request_id) {
        headers.insert(HEADER_X_CATLM_REQUEST_ID.clone(), val);
    }
    if let Ok(val) = HeaderValue::from_str(&total_duration_ms.to_string()) {
        headers.insert(HEADER_X_CATLM_TTFT_MS.clone(), val);
    }
    if let Some(tps) = tokens_per_sec {
        if let Ok(val) = HeaderValue::from_str(&format!("{tps:.2}")) {
            headers.insert(HEADER_X_CATLM_TPS.clone(), val);
        }
    }

    Ok(response)
}

/// Fallback handler returning an OpenAI-formatted 404 error for unknown routes.
pub async fn handle_not_found(uri: Uri) -> impl IntoResponse {
    ApiError::not_found(uri.path())
}

async fn read_bounded_text(response: reqwest::Response, max_bytes: usize) -> String {
    let mut out = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(Ok(chunk)) = stream.next().await {
        let remaining = max_bytes.saturating_sub(out.len());
        if remaining == 0 {
            break;
        }
        let take = chunk.len().min(remaining);
        out.extend_from_slice(&chunk[..take]);
        if out.len() >= max_bytes {
            break;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}
