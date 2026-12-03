use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use bytes::Bytes;
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tracing::{debug, info};

/// Hard cap on a single buffered SSE line inside [`SseTelemetrySniffer`] so a
/// malformed or huge upstream frame can never cause unbounded memory growth.
const MAX_SNIFFER_LINE_BYTES: usize = 64 * 1024;

/// Per-request latency and throughput telemetry recorded by the gateway.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestTelemetry {
    /// Gateway-assigned request identifier.
    pub request_id: String,
    /// Model identifier associated with the request.
    pub model: String,
    /// Whether the request used SSE streaming (`stream: true`).
    pub is_streaming: bool,
    /// Time to first non-empty token in milliseconds (or full latency for non-streaming).
    pub ttft_ms: Option<u64>,
    /// Number of completion tokens observed (exact `usage.completion_tokens` when
    /// reported by upstream, otherwise counted non-empty SSE delta chunks).
    pub completion_tokens: u64,
    /// Generation throughput in tokens/sec, when computable.
    pub tokens_per_sec: Option<f64>,
    /// Total end-to-end request duration in milliseconds.
    pub total_duration_ms: u64,
    /// `true` if the client disconnected or upstream failed before completion.
    pub aborted: bool,
}

/// Lock-free telemetry snapshot exposed via `/health` and `GatewayHandle::telemetry()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    /// Number of `/v1/chat/completions` requests currently in flight.
    pub active_requests: u64,
    /// Cumulative number of `/v1/chat/completions` requests handled since startup.
    pub total_requests: u64,
    /// Cumulative number of requests aborted mid-stream or failed upstream.
    pub aborted_requests: u64,
    /// Telemetry from the most recently completed (or aborted) request.
    pub last_request: Option<RequestTelemetry>,
}

/// Shared, lock-free telemetry collector for the Axum gateway.
pub struct TelemetryTracker {
    active_requests: AtomicU64,
    total_requests: AtomicU64,
    aborted_requests: AtomicU64,
    last_tx: watch::Sender<Option<RequestTelemetry>>,
}

impl Default for TelemetryTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryTracker {
    /// Creates an empty telemetry tracker.
    pub fn new() -> Self {
        let (last_tx, _rx) = watch::channel(None);
        Self {
            active_requests: AtomicU64::new(0),
            total_requests: AtomicU64::new(0),
            aborted_requests: AtomicU64::new(0),
            last_tx,
        }
    }

    /// Marks a request as in-flight. The returned RAII guard decrements
    /// `active_requests` automatically on drop, preventing counter drift on
    /// client disconnects or early returns.
    pub fn begin_request(self: &Arc<Self>) -> ActiveRequestGuard {
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        ActiveRequestGuard {
            tracker: Arc::clone(self),
        }
    }

    /// Records the final telemetry for a completed or aborted request.
    pub fn record_completion(&self, telemetry: RequestTelemetry) {
        if telemetry.aborted {
            self.aborted_requests.fetch_add(1, Ordering::Relaxed);
        }
        info!(
            request_id = %telemetry.request_id,
            model = %telemetry.model,
            streaming = telemetry.is_streaming,
            ttft_ms = ?telemetry.ttft_ms,
            completion_tokens = telemetry.completion_tokens,
            tokens_per_sec = ?telemetry.tokens_per_sec,
            total_duration_ms = telemetry.total_duration_ms,
            aborted = telemetry.aborted,
            "chat completion finished"
        );
        self.last_tx.send_replace(Some(telemetry));
    }

    /// Returns a point-in-time snapshot of gateway telemetry.
    pub fn snapshot(&self) -> TelemetrySnapshot {
        TelemetrySnapshot {
            active_requests: self.active_requests.load(Ordering::Relaxed),
            total_requests: self.total_requests.load(Ordering::Relaxed),
            aborted_requests: self.aborted_requests.load(Ordering::Relaxed),
            last_request: self.last_tx.borrow().clone(),
        }
    }

    /// Subscribes to live `RequestTelemetry` updates as requests finish.
    pub fn subscribe(&self) -> watch::Receiver<Option<RequestTelemetry>> {
        self.last_tx.subscribe()
    }
}

/// RAII guard that decrements `active_requests` when dropped.
pub struct ActiveRequestGuard {
    tracker: Arc<TelemetryTracker>,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.tracker.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Zero-copy SSE observer that inspects `&[u8]` slices passing through the proxy
/// without modifying, re-serializing, or buffering the forwarded `Bytes`.
pub struct SseTelemetrySniffer {
    request_started: Instant,
    first_token_at: Option<Instant>,
    delta_chunks: u64,
    reported_completion_tokens: Option<u64>,
    saw_done: bool,
    line_buf: Vec<u8>,
    line_truncated: bool,
}

impl SseTelemetrySniffer {
    /// Creates a new sniffer anchored at `request_started`.
    pub fn new(request_started: Instant) -> Self {
        Self {
            request_started,
            first_token_at: None,
            delta_chunks: 0,
            reported_completion_tokens: None,
            saw_done: false,
            line_buf: Vec::with_capacity(512),
            line_truncated: false,
        }
    }

    /// Feeds a raw byte slice from the upstream SSE response.
    pub fn observe_bytes(&mut self, chunk: &[u8]) {
        for &byte in chunk {
            if byte == b'\n' {
                if !self.line_truncated {
                    self.process_line();
                }
                self.line_buf.clear();
                self.line_truncated = false;
            } else if !self.line_truncated {
                if self.line_buf.len() < MAX_SNIFFER_LINE_BYTES {
                    self.line_buf.push(byte);
                } else {
                    // Exceeded bounded line cap: drop this line's telemetry safely.
                    self.line_buf.clear();
                    self.line_truncated = true;
                }
            }
        }
    }

    /// Returns `true` once the terminal `data: [DONE]` frame has been observed.
    pub fn saw_done(&self) -> bool {
        self.saw_done
    }

    /// Finalizes telemetry metrics for this stream.
    pub fn finish(
        &mut self,
        request_id: String,
        model: String,
        aborted: bool,
    ) -> RequestTelemetry {
        if !self.line_truncated && !self.line_buf.is_empty() {
            self.process_line();
            self.line_buf.clear();
        }

        let finished_at = Instant::now();
        let total_duration = finished_at.saturating_duration_since(self.request_started);
        let ttft_ms = self
            .first_token_at
            .map(|t| t.saturating_duration_since(self.request_started).as_millis() as u64);

        let completion_tokens = self
            .reported_completion_tokens
            .unwrap_or(self.delta_chunks);

        let tokens_per_sec = compute_tokens_per_sec(
            completion_tokens,
            self.request_started,
            self.first_token_at,
            finished_at,
        );

        RequestTelemetry {
            request_id,
            model,
            is_streaming: true,
            ttft_ms,
            completion_tokens,
            tokens_per_sec,
            total_duration_ms: total_duration.as_millis() as u64,
            aborted,
        }
    }

    fn process_line(&mut self) {
        let mut line = self.line_buf.as_slice();
        if let Some(stripped) = line.strip_suffix(b"\r") {
            line = stripped;
        }
        let Ok(text) = std::str::from_utf8(line) else {
            return;
        };
        let Some(data) = text.strip_prefix("data:") else {
            return;
        };
        let payload = data.trim();
        if payload.is_empty() {
            return;
        }
        if payload == "[DONE]" {
            self.saw_done = true;
            return;
        }

        let Ok(frame) = serde_json::from_str::<SseTelemetryFrame>(payload) else {
            return;
        };

        if let Some(usage) = frame.usage {
            if let Some(tokens) = usage.completion_tokens {
                self.reported_completion_tokens = Some(tokens);
            }
        }

        if let Some(choice) = frame.choices.first() {
            if let Some(delta) = &choice.delta {
                let has_content = delta.content.as_deref().is_some_and(|s| !s.is_empty());
                let has_reasoning = delta
                    .reasoning_content
                    .as_deref()
                    .is_some_and(|s| !s.is_empty());
                if has_content || has_reasoning {
                    if self.first_token_at.is_none() {
                        self.first_token_at = Some(Instant::now());
                    }
                    self.delta_chunks = self.delta_chunks.saturating_add(1);
                }
            }
        }
    }
}

/// Computes `tokens_per_sec` cleanly without division-by-zero or NaN/Inf.
pub(crate) fn compute_tokens_per_sec(
    completion_tokens: u64,
    request_started: Instant,
    first_token_at: Option<Instant>,
    finished_at: Instant,
) -> Option<f64> {
    if completion_tokens == 0 {
        return None;
    }

    let elapsed = match first_token_at {
        Some(first) if completion_tokens > 1 => {
            let gen_elapsed = finished_at.saturating_duration_since(first);
            if !gen_elapsed.is_zero() {
                gen_elapsed
            } else {
                finished_at.saturating_duration_since(request_started)
            }
        }
        _ => finished_at.saturating_duration_since(request_started),
    };

    let secs = elapsed.as_secs_f64();
    if secs <= 0.0 || !secs.is_finite() {
        return None;
    }

    let rate = completion_tokens as f64 / secs;
    if rate.is_finite() {
        Some((rate * 100.0).round() / 100.0)
    } else {
        None
    }
}

/// Extracts `usage.completion_tokens` from a non-streaming JSON chat completion response.
pub(crate) fn extract_non_streaming_completion_tokens(body: &[u8]) -> u64 {
    serde_json::from_slice::<NonStreamingUsagePeek>(body)
        .ok()
        .and_then(|resp| resp.usage)
        .and_then(|u| u.completion_tokens)
        .unwrap_or(0)
}

#[derive(Deserialize)]
struct SseTelemetryFrame {
    #[serde(default)]
    choices: Vec<SseChoicePeek>,
    usage: Option<UsagePeek>,
}

#[derive(Deserialize)]
struct SseChoicePeek {
    delta: Option<SseDeltaPeek>,
}

#[derive(Deserialize)]
struct SseDeltaPeek {
    content: Option<String>,
    reasoning_content: Option<String>,
}

#[derive(Deserialize)]
struct NonStreamingUsagePeek {
    usage: Option<UsagePeek>,
}

#[derive(Deserialize)]
struct UsagePeek {
    completion_tokens: Option<u64>,
}

/// Zero-copy SSE byte-stream proxy that forwards upstream `Bytes` untouched while
/// recording TTFT & tokens/sec telemetry and releasing upstream connections on drop.
pub struct TelemetryProxyStream<S> {
    inner: S,
    sniffer: SseTelemetrySniffer,
    tracker: Arc<TelemetryTracker>,
    _active_guard: Option<ActiveRequestGuard>,
    request_id: String,
    model: String,
    recorded: bool,
}

impl<S> TelemetryProxyStream<S> {
    pub fn new(
        inner: S,
        request_started: Instant,
        tracker: Arc<TelemetryTracker>,
        active_guard: ActiveRequestGuard,
        request_id: String,
        model: String,
    ) -> Self {
        Self {
            inner,
            sniffer: SseTelemetrySniffer::new(request_started),
            tracker,
            _active_guard: Some(active_guard),
            request_id,
            model,
            recorded: false,
        }
    }

    fn record_once(&mut self, aborted: bool) {
        if self.recorded {
            return;
        }
        self.recorded = true;
        let telemetry = self
            .sniffer
            .finish(self.request_id.clone(), self.model.clone(), aborted);
        self.tracker.record_completion(telemetry);
        self._active_guard.take();
    }
}

impl<S> Stream for TelemetryProxyStream<S>
where
    S: Stream<Item = std::result::Result<Bytes, reqwest::Error>> + Unpin,
{
    type Item = std::result::Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match Pin::new(&mut this.inner).poll_next(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Ok(bytes))) => {
                this.sniffer.observe_bytes(&bytes);
                Poll::Ready(Some(Ok(bytes)))
            }
            Poll::Ready(Some(Err(err))) => {
                debug!(
                    request_id = %this.request_id,
                    error = %err,
                    "upstream SSE stream terminated with transport error"
                );
                this.record_once(true);
                Poll::Ready(Some(Err(std::io::Error::other(err))))
            }
            Poll::Ready(None) => {
                this.record_once(false);
                Poll::Ready(None)
            }
        }
    }
}

impl<S> Drop for TelemetryProxyStream<S> {
    fn drop(&mut self) {
        if !self.recorded {
            let aborted = !self.sniffer.saw_done();
            if aborted {
                debug!(
                    request_id = %self.request_id,
                    "downstream client disconnected before SSE completion; dropping upstream connection"
                );
            }
            self.record_once(aborted);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn sniffer_handles_split_sse_chunks_and_usage() {
        let started = Instant::now() - Duration::from_millis(50);
        let mut sniffer = SseTelemetrySniffer::new(started);

        // Split a single SSE data line across two chunks, including CRLF and UTF-8.
        sniffer.observe_bytes(b"data: {\"choices\":[{\"delta\":{\"con");
        sniffer.observe_bytes(b"tent\":\"Meow \"}}]}\r\n\r\n");
        sniffer.observe_bytes(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"world\"}}],\"usage\":{\"completion_tokens\":7}}\n\n",
        );
        sniffer.observe_bytes(b"data: [DONE]\n\n");

        assert!(sniffer.saw_done());
        let telemetry = sniffer.finish("req-1".into(), "cat-7b".into(), false);
        assert_eq!(telemetry.completion_tokens, 7);
        assert!(telemetry.ttft_ms.is_some());
        assert!(telemetry.tokens_per_sec.is_some_and(|v| v > 0.0));
        assert!(!telemetry.aborted);
    }

    #[test]
    fn sniffer_caps_oversized_lines_without_panicking() {
        let mut sniffer = SseTelemetrySniffer::new(Instant::now());
        let huge = vec![b'a'; MAX_SNIFFER_LINE_BYTES + 1024];
        sniffer.observe_bytes(&huge);
        sniffer.observe_bytes(b"\n");
        sniffer.observe_bytes(b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n");
        sniffer.observe_bytes(b"data: [DONE]\n");

        assert!(sniffer.saw_done());
        let telemetry = sniffer.finish("req-2".into(), "cat-7b".into(), false);
        assert_eq!(telemetry.completion_tokens, 1);
    }

    #[test]
    fn active_request_guard_always_decrements_on_drop() {
        let tracker = Arc::new(TelemetryTracker::new());
        {
            let _g1 = tracker.begin_request();
            let _g2 = tracker.begin_request();
            assert_eq!(tracker.snapshot().active_requests, 2);
            assert_eq!(tracker.snapshot().total_requests, 2);
        }
        assert_eq!(tracker.snapshot().active_requests, 0);
        assert_eq!(tracker.snapshot().total_requests, 2);
    }
}
