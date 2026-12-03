use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::DefaultBodyLimit;
use axum::http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderValue, Method};
use axum::routing::{get, post};
use axum::Router;
use catlm_core::ApiConfig;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tower_http::cors::{AllowOrigin, CorsLayer};
use tracing::info;

use crate::error::{GatewayError, Result};
use crate::routes::{
    handle_chat_completions, handle_health, handle_models, handle_not_found, GatewayState,
};
use crate::telemetry::TelemetryTracker;
use crate::upstream::UpstreamProvider;

/// Default maximum request body size accepted by `/v1/chat/completions` (16 MiB).
pub const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Builds the Axum [`Router`] with OpenAI-compatible routes, CORS, and body limits.
pub fn build_router(state: GatewayState, cors_allowed_origins: &[String]) -> Result<Router> {
    let cors = build_cors_layer(cors_allowed_origins)?;

    Ok(Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .fallback(handle_not_found)
        .layer(DefaultBodyLimit::max(DEFAULT_MAX_BODY_BYTES))
        .layer(cors)
        .with_state(state))
}

fn build_cors_layer(origins: &[String]) -> Result<CorsLayer> {
    let allow_any = origins.is_empty() || origins.iter().any(|o| o.trim() == "*");

    let allow_origin = if allow_any {
        // Never pair `AllowOrigin::any()` with `allow_credentials(true)`, which panics in tower-http.
        AllowOrigin::any()
    } else {
        let mut parsed = Vec::with_capacity(origins.len());
        for raw in origins {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let value = HeaderValue::from_str(trimmed).map_err(|err| {
                GatewayError::InvalidCorsOrigin {
                    origin: raw.clone(),
                    reason: err.to_string(),
                }
            })?;
            parsed.push(value);
        }
        if parsed.is_empty() {
            AllowOrigin::any()
        } else {
            AllowOrigin::list(parsed)
        }
    };

    Ok(CorsLayer::new()
        .allow_origin(allow_origin)
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([AUTHORIZATION, CONTENT_TYPE, ACCEPT]))
}

/// Managed local OpenAI-compatible HTTP gateway server.
pub struct ApiGateway;

impl ApiGateway {
    /// Binds and starts the Axum HTTP gateway according to `config`.
    ///
    /// Supports `config.port == 0` for OS-assigned ephemeral ports in tests; inspect
    /// [`GatewayHandle::local_addr`] for the actual bound socket address.
    pub async fn start(
        config: &ApiConfig,
        upstream: Arc<dyn UpstreamProvider>,
    ) -> Result<GatewayHandle> {
        let host = config.host.trim();
        if host.is_empty() || host.chars().any(char::is_whitespace) {
            return Err(GatewayError::InvalidHost(config.host.clone()));
        }

        let state = GatewayState::new(upstream);
        let router = build_router(state.clone(), &config.cors_allowed_origins)?;

        let bind_addr = format!("{host}:{}", config.port);
        let listener =
            TcpListener::bind(&bind_addr)
                .await
                .map_err(|source| GatewayError::BindFailed {
                    addr: bind_addr.clone(),
                    source,
                })?;

        let local_addr = listener
            .local_addr()
            .map_err(|source| GatewayError::BindFailed {
                addr: bind_addr,
                source,
            })?;

        let shutdown_token = CancellationToken::new();
        let task_shutdown = shutdown_token.clone();

        info!(%local_addr, "CatLM OpenAI-compatible HTTP gateway listening");

        let server_task = tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(task_shutdown.cancelled_owned())
                .await
                .map_err(GatewayError::ServeFailed)
        });

        Ok(GatewayHandle {
            local_addr,
            shutdown_token,
            server_task: Some(server_task),
            telemetry: state.telemetry,
        })
    }
}

/// Handle to a running [`ApiGateway`] instance.
///
/// Calling [`GatewayHandle::shutdown`] gracefully drains connections and awaits
/// socket release. Dropping the handle without calling `shutdown` still cancels
/// the background server task so it never leaks.
pub struct GatewayHandle {
    local_addr: SocketAddr,
    shutdown_token: CancellationToken,
    server_task: Option<JoinHandle<Result<()>>>,
    telemetry: Arc<TelemetryTracker>,
}

impl GatewayHandle {
    /// Returns the actual bound local socket address.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns the HTTP base URL, e.g. `http://127.0.0.1:1234`.
    pub fn base_url(&self) -> String {
        format!("http://{}", self.local_addr)
    }

    /// Returns the shared lock-free telemetry tracker.
    pub fn telemetry(&self) -> &Arc<TelemetryTracker> {
        &self.telemetry
    }

    /// Initiates graceful shutdown and waits for the listener and server task to exit,
    /// ensuring the TCP port is released before returning.
    pub async fn shutdown(mut self) -> Result<()> {
        self.shutdown_token.cancel();
        if let Some(handle) = self.server_task.take() {
            match handle.await {
                Ok(result) => result,
                Err(join_err) if join_err.is_cancelled() => Ok(()),
                Err(join_err) => Err(GatewayError::ServeFailed(std::io::Error::other(format!(
                    "gateway task panicked: {join_err}"
                )))),
            }
        } else {
            Ok(())
        }
    }
}

impl Drop for GatewayHandle {
    fn drop(&mut self) {
        self.shutdown_token.cancel();
    }
}
