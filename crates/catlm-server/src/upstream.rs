use std::future::Future;
use std::pin::Pin;

use catlm_engine::{EngineEndpoint, EngineError, EngineManager, EngineState};

/// Heap-allocated, `Send` future alias used by [`UpstreamProvider`] to stay object-safe
/// without pulling in procedural macro dependencies.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Abstraction over the managed inference engine used by the HTTP gateway.
///
/// Production code passes `Arc<catlm_engine::EngineManager>`; integration tests
/// can supply a lightweight mock upstream without spawning `llama-server`.
pub trait UpstreamProvider: Send + Sync + 'static {
    /// Returns a lock-free snapshot of the current engine state.
    fn engine_state(&self) -> EngineState;

    /// Returns the active sidecar endpoint (including its session bearer key), or
    /// `EngineError::NotLoaded` if CatLM is not ready to serve requests.
    fn active_endpoint(&self) -> BoxFuture<'_, std::result::Result<EngineEndpoint, EngineError>>;

    /// Returns the shared loopback HTTP client (configured with `.no_proxy()`).
    fn http_client(&self) -> &reqwest::Client;
}

impl UpstreamProvider for EngineManager {
    fn engine_state(&self) -> EngineState {
        self.state()
    }

    fn active_endpoint(&self) -> BoxFuture<'_, std::result::Result<EngineEndpoint, EngineError>> {
        Box::pin(async move { EngineManager::active_endpoint(self).await })
    }

    fn http_client(&self) -> &reqwest::Client {
        EngineManager::http_client(self)
    }
}
