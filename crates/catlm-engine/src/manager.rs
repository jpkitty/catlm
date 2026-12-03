use std::collections::VecDeque;
use std::net::TcpListener;
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex, Weak};
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{oneshot, watch, Mutex, RwLock};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::binary::{build_server_args, resolve_binary};
use crate::client::{
    build_loopback_client, check_health, stream_chat_completion, ChatStream, HealthStatus,
};
use crate::error::{EngineError, Result};
use crate::process_guard::{configure_command, ProcessGuard};
use crate::types::{
    now_unix_ms, ChatCompletionRequest, EngineConfig, EngineEndpoint, EngineState, LoadOptions,
};

const MAX_STDERR_LINES: usize = 64;
const MAX_PORT_BIND_ATTEMPTS: usize = 3;

struct ActiveSidecar {
    endpoint: EngineEndpoint,
    /// Sending a reply `oneshot::Sender` asks the supervisor task to terminate and reap
    /// the child process, then acknowledge completion. Dropping this sender (e.g. when
    /// `EngineManager` is dropped) also triggers immediate teardown in the supervisor.
    shutdown_tx: Option<oneshot::Sender<oneshot::Sender<()>>>,
}

/// Manages the lifecycle of the local `llama-server` sidecar process.
///
/// - `load` and `unload` transitions are serialized via `tokio::sync::Mutex`.
/// - Engine state (`Napping | Waking | Purring | Error`) is broadcast lock-free via
///   `tokio::sync::watch`.
/// - Inference requests (`active_endpoint`, `stream_chat`) acquire only a shared read
///   lock and never block on each other.
pub struct EngineManager {
    config: EngineConfig,
    http_client: reqwest::Client,
    state_tx: watch::Sender<EngineState>,
    lifecycle_lock: Mutex<()>,
    active: Arc<RwLock<Option<ActiveSidecar>>>,
}

impl EngineManager {
    /// Creates a new `EngineManager` in the `EngineState::Napping` state.
    pub fn new(config: EngineConfig) -> Self {
        let (state_tx, _rx) = watch::channel(EngineState::Napping);
        Self {
            config,
            http_client: build_loopback_client(),
            state_tx,
            lifecycle_lock: Mutex::new(()),
            active: Arc::new(RwLock::new(None)),
        }
    }

    /// Returns a snapshot of the current engine state without acquiring any async lock.
    pub fn state(&self) -> EngineState {
        self.state_tx.borrow().clone()
    }

    /// Subscribes to lock-free `EngineState` updates.
    pub fn subscribe(&self) -> watch::Receiver<EngineState> {
        self.state_tx.subscribe()
    }

    /// Returns the shared loopback HTTP client (configured with `no_proxy()` and `rustls-tls`).
    pub fn http_client(&self) -> &reqwest::Client {
        &self.http_client
    }

    /// Returns the active sidecar's internal connection handle (including its per-launch
    /// session bearer key), or `EngineError::NotLoaded` if CatLM is napping.
    pub async fn active_endpoint(&self) -> Result<EngineEndpoint> {
        let guard = self.active.read().await;
        guard
            .as_ref()
            .map(|sidecar| sidecar.endpoint.clone())
            .ok_or(EngineError::NotLoaded)
    }

    /// Loads a model into a freshly spawned `llama-server` sidecar and waits until `/health`
    /// reports ready. If another model is currently loaded, it is cleanly unloaded first.
    pub async fn load(&self, options: LoadOptions) -> Result<EngineEndpoint> {
        self.load_with_cancel(options, CancellationToken::new())
            .await
    }

    /// Like [`Self::load`], but supports aborting a slow model load via `cancel`.
    ///
    /// If cancelled while `Waking`, the sidecar is immediately terminated and reaped and
    /// the engine transitions cleanly back to `EngineState::Napping`.
    pub async fn load_with_cancel(
        &self,
        options: LoadOptions,
        cancel: CancellationToken,
    ) -> Result<EngineEndpoint> {
        options.validate()?;
        let binary_path = resolve_binary(&self.config)?;

        let _lifecycle = self.lifecycle_lock.lock().await;
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }

        // Unload any previously running sidecar before spawning a new one.
        if self.active.read().await.is_some() {
            self.unload_locked().await;
        }

        let model_info = options.to_active_model_info();
        self.state_tx.send_replace(EngineState::Waking {
            model: model_info.clone(),
            started_at_ms: now_unix_ms(),
        });

        for attempt in 1..=MAX_PORT_BIND_ATTEMPTS {
            let port = allocate_ephemeral_port()?;
            let api_key = generate_session_api_key();
            let args = build_server_args(&options, port, &api_key);

            debug!(
                binary = %binary_path.display(),
                port,
                attempt,
                model = %model_info.model_id,
                "spawning llama-server sidecar"
            );

            let mut cmd = Command::new(&binary_path);
            cmd.args(&args)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            configure_command(&mut cmd);

            let mut child = match cmd.spawn() {
                Ok(child) => child,
                Err(source) => {
                    let err = EngineError::SpawnFailed {
                        binary: binary_path.clone(),
                        source,
                    };
                    self.set_error_state(err.to_string(), None);
                    return Err(err);
                }
            };

            let mut guard = match ProcessGuard::attach(&child) {
                Ok(guard) => guard,
                Err(err) => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    self.set_error_state(err.to_string(), None);
                    return Err(err);
                }
            };

            let pid = child.id().unwrap_or(0);
            let stderr_tail = Arc::new(StdMutex::new(VecDeque::with_capacity(MAX_STDERR_LINES)));
            let stderr_task = spawn_pipe_drainers(&mut child, Arc::clone(&stderr_tail));

            let endpoint = EngineEndpoint {
                base_url: format!("http://127.0.0.1:{port}"),
                port,
                pid,
                api_key,
                model_id: model_info.model_id.clone(),
            };

            match self
                .wait_until_ready(&mut child, &mut guard, &endpoint, &options, &cancel)
                .await
            {
                StartupOutcome::Ready => {
                    let loaded_at_ms = now_unix_ms();
                    let (shutdown_tx, shutdown_rx) = oneshot::channel();
                    // Hold only a `Weak` reference in the supervisor so dropping `EngineManager`
                    // immediately drops `ActiveSidecar` -> drops `shutdown_tx` -> triggers teardown.
                    let active_slot = Arc::downgrade(&self.active);
                    let state_tx = self.state_tx.clone();
                    let graceful_timeout = options.graceful_shutdown_timeout;
                    let supervisor_stderr = Arc::clone(&stderr_tail);
                    let expected_pid = pid;

                    {
                        let mut active = self.active.write().await;
                        *active = Some(ActiveSidecar {
                            endpoint: endpoint.clone(),
                            shutdown_tx: Some(shutdown_tx),
                        });
                    }

                    self.state_tx.send_replace(EngineState::Purring {
                        model: model_info,
                        endpoint: endpoint.public_info(),
                        loaded_at_ms,
                    });

                    info!(
                        pid,
                        port,
                        model = %endpoint.model_id,
                        "llama-server sidecar is purring"
                    );

                    tokio::spawn(run_sidecar_supervisor(
                        child,
                        guard,
                        expected_pid,
                        graceful_timeout,
                        supervisor_stderr,
                        active_slot,
                        state_tx,
                        shutdown_rx,
                    ));

                    return Ok(endpoint);
                }
                StartupOutcome::Cancelled => {
                    terminate_and_reap(&mut child, &mut guard, options.graceful_shutdown_timeout)
                        .await;
                    self.state_tx.send_replace(EngineState::Napping);
                    return Err(EngineError::Cancelled);
                }
                StartupOutcome::ExitedEarly(status) => {
                    guard.disarm();
                    // Allow the stderr reader a brief moment to capture the final error message.
                    if let Some(handle) = stderr_task {
                        let _ = tokio::time::timeout(Duration::from_millis(150), handle).await;
                    }
                    let last_stderr = collect_stderr_tail(&stderr_tail);
                    if attempt < MAX_PORT_BIND_ATTEMPTS && is_address_in_use(&last_stderr) {
                        warn!(
                            port,
                            attempt,
                            "ephemeral port collided before llama-server bound; retrying with a fresh port"
                        );
                        continue;
                    }

                    let err = EngineError::ProcessExitedEarly {
                        status,
                        last_stderr: last_stderr.clone(),
                    };
                    self.set_error_state(err.to_string(), non_empty_option(last_stderr));
                    return Err(err);
                }
                StartupOutcome::TimedOut => {
                    terminate_and_reap(&mut child, &mut guard, options.graceful_shutdown_timeout)
                        .await;
                    let last_stderr = collect_stderr_tail(&stderr_tail);
                    let err = EngineError::StartupTimeout {
                        timeout: options.startup_timeout,
                        last_stderr: last_stderr.clone(),
                    };
                    self.set_error_state(err.to_string(), non_empty_option(last_stderr));
                    return Err(err);
                }
                StartupOutcome::HttpFailure(status, body) => {
                    terminate_and_reap(&mut child, &mut guard, options.graceful_shutdown_timeout)
                        .await;
                    let last_stderr = collect_stderr_tail(&stderr_tail);
                    let err = EngineError::UpstreamStatus { status, body };
                    self.set_error_state(err.to_string(), non_empty_option(last_stderr));
                    return Err(err);
                }
            }
        }

        let err = EngineError::ProcessExitedEarly {
            status: None,
            last_stderr: "exhausted ephemeral port bind retries".to_string(),
        };
        self.set_error_state(err.to_string(), None);
        Err(err)
    }

    /// Cleanly terminates and reaps the active `llama-server` process (if any),
    /// releasing all RAM/VRAM and transitioning back to `EngineState::Napping`.
    pub async fn unload(&self) -> Result<()> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        self.unload_locked().await;
        Ok(())
    }

    /// Streams chat completion tokens from the active `llama-server` sidecar.
    ///
    /// Cancelling `cancel` aborts the HTTP stream immediately so `llama-server`
    /// halts GPU generation without waiting for remaining tokens.
    pub async fn stream_chat(
        &self,
        request: ChatCompletionRequest,
        cancel: CancellationToken,
    ) -> Result<ChatStream> {
        let endpoint = self.active_endpoint().await?;
        stream_chat_completion(&self.http_client, &endpoint, request, cancel).await
    }

    async fn unload_locked(&self) {
        let previous = {
            let mut active = self.active.write().await;
            active.take()
        };

        if let Some(mut sidecar) = previous {
            if let Some(shutdown_tx) = sidecar.shutdown_tx.take() {
                let (ack_tx, ack_rx) = oneshot::channel();
                if shutdown_tx.send(ack_tx).is_ok() {
                    let _ = ack_rx.await;
                }
            }
            info!(
                pid = sidecar.endpoint.pid,
                model = %sidecar.endpoint.model_id,
                "llama-server sidecar unloaded"
            );
        }

        self.state_tx.send_replace(EngineState::Napping);
    }

    async fn wait_until_ready(
        &self,
        child: &mut Child,
        _guard: &mut ProcessGuard,
        endpoint: &EngineEndpoint,
        options: &LoadOptions,
        cancel: &CancellationToken,
    ) -> StartupOutcome {
        let deadline = Instant::now() + options.startup_timeout;

        loop {
            if cancel.is_cancelled() {
                return StartupOutcome::Cancelled;
            }
            if Instant::now() >= deadline {
                return StartupOutcome::TimedOut;
            }

            let health_fut = check_health(&self.http_client, endpoint);
            tokio::select! {
                biased;
                () = cancel.cancelled() => return StartupOutcome::Cancelled,
                exit_res = child.wait() => {
                    let code = exit_res.ok().and_then(|s| s.code());
                    return StartupOutcome::ExitedEarly(code);
                }
                () = tokio::time::sleep_until(deadline) => {
                    return StartupOutcome::TimedOut;
                }
                status = health_fut => {
                    match status {
                        HealthStatus::Ready => return StartupOutcome::Ready,
                        HealthStatus::Loading | HealthStatus::Starting => {
                            let sleep_for = options
                                .health_poll_interval
                                .min(deadline.saturating_duration_since(Instant::now()));
                            if sleep_for.is_zero() {
                                return StartupOutcome::TimedOut;
                            }
                            tokio::select! {
                                biased;
                                () = cancel.cancelled() => return StartupOutcome::Cancelled,
                                exit_res = child.wait() => {
                                    let code = exit_res.ok().and_then(|s| s.code());
                                    return StartupOutcome::ExitedEarly(code);
                                }
                                () = tokio::time::sleep(sleep_for) => {}
                            }
                        }
                        HealthStatus::AuthError(code) => {
                            return StartupOutcome::HttpFailure(
                                code,
                                "session api-key rejected by llama-server /health".to_string(),
                            );
                        }
                        HealthStatus::UnexpectedStatus(code, body) => {
                            return StartupOutcome::HttpFailure(code, body);
                        }
                    }
                }
            }
        }
    }

    fn set_error_state(&self, message: String, last_stderr: Option<String>) {
        self.state_tx.send_replace(EngineState::Error {
            message,
            last_stderr,
            failed_at_ms: now_unix_ms(),
        });
    }
}

enum StartupOutcome {
    Ready,
    Cancelled,
    ExitedEarly(Option<i32>),
    TimedOut,
    HttpFailure(u16, String),
}

#[allow(clippy::too_many_arguments)]
async fn run_sidecar_supervisor(
    mut child: Child,
    mut guard: ProcessGuard,
    expected_pid: u32,
    graceful_timeout: Duration,
    stderr_tail: Arc<StdMutex<VecDeque<String>>>,
    active_slot: Weak<RwLock<Option<ActiveSidecar>>>,
    state_tx: watch::Sender<EngineState>,
    shutdown_rx: oneshot::Receiver<oneshot::Sender<()>>,
) {
    tokio::select! {
        biased;
        signal = shutdown_rx => {
            terminate_and_reap(&mut child, &mut guard, graceful_timeout).await;
            if let Ok(ack) = signal {
                let _ = ack.send(());
            }
        }
        exit_res = child.wait() => {
            guard.disarm();
            let code = exit_res.ok().and_then(|s| s.code());
            let last_stderr = collect_stderr_tail(&stderr_tail);

            if let Some(active_slot) = active_slot.upgrade() {
                let mut active = active_slot.write().await;
                let was_current = active
                    .as_ref()
                    .is_some_and(|s| s.endpoint.pid == expected_pid);
                if was_current {
                    *active = None;
                    warn!(pid = expected_pid, status = ?code, "llama-server exited unexpectedly");
                    state_tx.send_replace(EngineState::Error {
                        message: format!("llama-server exited unexpectedly (status: {code:?})"),
                        last_stderr: non_empty_option(last_stderr),
                        failed_at_ms: now_unix_ms(),
                    });
                }
            }
        }
    }
}

async fn terminate_and_reap(child: &mut Child, guard: &mut ProcessGuard, timeout: Duration) {
    guard.terminate_graceful();

    let exited = tokio::time::timeout(timeout, child.wait()).await;
    if exited.is_err() {
        guard.terminate_force();
        let _ = child.kill().await;
        let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
    }

    guard.disarm();
}

fn spawn_pipe_drainers(
    child: &mut Child,
    stderr_tail: Arc<StdMutex<VecDeque<String>>>,
) -> Option<tokio::task::JoinHandle<()>> {
    if let Some(stdout) = child.stdout.take() {
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                debug!(target: "llama_server::stdout", "{line}");
            }
        });
    }

    child.stderr.take().map(|stderr| {
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                debug!(target: "llama_server::stderr", "{line}");
                if let Ok(mut ring) = stderr_tail.lock() {
                    if ring.len() >= MAX_STDERR_LINES {
                        ring.pop_front();
                    }
                    ring.push_back(line);
                }
            }
        })
    })
}

fn collect_stderr_tail(stderr_tail: &Arc<StdMutex<VecDeque<String>>>) -> String {
    match stderr_tail.lock() {
        Ok(ring) => ring.iter().cloned().collect::<Vec<_>>().join("\n"),
        Err(_) => String::new(),
    }
}

fn non_empty_option(s: String) -> Option<String> {
    if s.trim().is_empty() {
        None
    } else {
        Some(s)
    }
}

fn is_address_in_use(stderr: &str) -> bool {
    let lower = stderr.to_ascii_lowercase();
    lower.contains("address already in use")
        || lower.contains("failed to bind")
        || lower.contains("eaddrinuse")
}

fn allocate_ephemeral_port() -> Result<u16> {
    let listener =
        TcpListener::bind(("127.0.0.1", 0)).map_err(EngineError::PortAllocationFailed)?;
    let port = listener
        .local_addr()
        .map_err(EngineError::PortAllocationFailed)?
        .port();
    drop(listener);
    Ok(port)
}

fn generate_session_api_key() -> String {
    format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
}
