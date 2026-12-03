use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use catlm_core::ErrorPayload;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Unified result alias for `catlm-server` lifecycle and configuration operations.
pub type Result<T> = std::result::Result<T, GatewayError>;

/// Errors produced when configuring, binding, or running the local HTTP gateway.
#[derive(Debug, Error)]
pub enum GatewayError {
    /// Configured bind host is empty or contains invalid characters.
    #[error("invalid gateway bind host '{0}'")]
    InvalidHost(String),

    /// A configured CORS origin could not be parsed as an HTTP header value.
    #[error("invalid CORS origin '{origin}': {reason}")]
    InvalidCorsOrigin { origin: String, reason: String },

    /// Failed to bind the TCP listener on the configured address.
    #[error("failed to bind gateway on {addr}: {source}")]
    BindFailed {
        addr: String,
        #[source]
        source: std::io::Error,
    },

    /// Axum server task terminated with an I/O error.
    #[error("gateway server error: {0}")]
    ServeFailed(#[source] std::io::Error),
}

impl GatewayError {
    /// Returns a stable, snake_case error code for IPC and API consumers.
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidHost(_) => "gateway_invalid_host",
            Self::InvalidCorsOrigin { .. } => "gateway_invalid_cors_origin",
            Self::BindFailed { .. } => "gateway_bind_failed",
            Self::ServeFailed(_) => "gateway_serve_failed",
        }
    }

    /// Converts this error into a serializable `ErrorPayload`.
    pub fn to_payload(&self) -> ErrorPayload {
        ErrorPayload {
            code: self.code().to_string(),
            message: self.to_string(),
        }
    }
}

/// Standard OpenAI-compatible HTTP error response envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiErrorResponse {
    pub error: OpenAiErrorBody,
}

/// Inner `error` object of an OpenAI-compatible error response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

/// HTTP handler error that serializes into an OpenAI-compatible JSON response.
#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub body: OpenAiErrorResponse,
}

impl ApiError {
    /// Creates an OpenAI-formatted `ApiError` with explicit HTTP status and fields.
    pub fn new(
        status: StatusCode,
        error_type: impl Into<String>,
        code: Option<impl Into<String>>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            status,
            body: OpenAiErrorResponse {
                error: OpenAiErrorBody {
                    message: message.into(),
                    error_type: error_type.into(),
                    param: None,
                    code: code.map(Into::into),
                },
            },
        }
    }

    /// 503 Service Unavailable when no model is loaded (`EngineState::Napping`).
    pub fn napping() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            Some("model_not_loaded"),
            "CatLM is napping: no model is currently loaded",
        )
    }

    /// 503 Service Unavailable when a model is currently loading (`EngineState::Waking`).
    pub fn waking(model_id: &str) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            Some("model_loading"),
            format!("CatLM is waking up: model '{model_id}' is still loading"),
        )
    }

    /// 503 Service Unavailable when the sidecar is in an error state (`EngineState::Error`).
    pub fn engine_error(message: &str) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            Some("engine_error"),
            format!("CatLM engine error: {message}"),
        )
    }

    /// 400 Bad Request for malformed JSON or invalid request payloads.
    pub fn bad_request(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some(code),
            message,
        )
    }

    /// 404 Not Found for unknown routes.
    pub fn not_found(path: &str) -> Self {
        Self::new(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            Some("not_found"),
            format!("Unknown endpoint: {path}"),
        )
    }

    /// 502 Bad Gateway when the upstream `llama-server` sidecar cannot be reached.
    pub fn bad_gateway(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_GATEWAY,
            "server_error",
            Some("upstream_error"),
            message,
        )
    }

    /// 504 Gateway Timeout when the upstream `llama-server` sidecar times out.
    pub fn gateway_timeout(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::GATEWAY_TIMEOUT,
            "server_error",
            Some("upstream_timeout"),
            message,
        )
    }

    /// Converts a non-2xx upstream response into an OpenAI-formatted `ApiError`,
    /// preserving any valid OpenAI error envelope already returned by `llama-server`.
    pub fn from_upstream_status(status: StatusCode, body: String) -> Self {
        if let Ok(parsed) = serde_json::from_str::<OpenAiErrorResponse>(&body) {
            return Self {
                status,
                body: parsed,
            };
        }

        let trimmed = body.trim();
        let message = if trimmed.is_empty() {
            format!(
                "upstream inference engine returned HTTP {}",
                status.as_u16()
            )
        } else {
            trimmed.to_string()
        };

        let error_type = if status.is_client_error() {
            "invalid_request_error"
        } else {
            "server_error"
        };

        Self::new(status, error_type, Some("upstream_status_error"), message)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body)).into_response()
    }
}
