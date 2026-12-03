//! `catlm-server`: Local OpenAI-compatible HTTP gateway (`127.0.0.1:1234/v1/*`)
//! built on `axum`, providing zero-copy SSE byte-stream proxying, TTFT and
//! tokens/sec telemetry, and OpenAI-formatted `"CatLM is napping"` errors.

pub mod error;
pub mod routes;
pub mod server;
pub mod telemetry;
pub mod upstream;

pub use error::{ApiError, GatewayError, OpenAiErrorBody, OpenAiErrorResponse, Result};
pub use routes::{GatewayState, HealthResponse, ModelCard, ModelsListResponse};
pub use server::{build_router, ApiGateway, GatewayHandle, DEFAULT_MAX_BODY_BYTES};
pub use telemetry::{
    ActiveRequestGuard, RequestTelemetry, SseTelemetrySniffer, TelemetryProxyStream,
    TelemetrySnapshot, TelemetryTracker,
};
pub use upstream::{BoxFuture, UpstreamProvider};
