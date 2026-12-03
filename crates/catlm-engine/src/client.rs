use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use futures_util::{Stream, StreamExt};
use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::error::{EngineError, Result};
use crate::types::{ChatCompletionRequest, EngineEndpoint, StreamChunk, TokenUsage};

const MAX_ERROR_BODY_BYTES: usize = 4096;
const STREAM_CHANNEL_CAPACITY: usize = 64;

/// Builds a shared loopback `reqwest::Client` configured with `rustls-tls` and
/// `.no_proxy()` so system `HTTP_PROXY`/`HTTPS_PROXY` settings never intercept
/// local `127.0.0.1` traffic to `llama-server`.
pub fn build_loopback_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .pool_idle_timeout(Duration::from_secs(30))
        .build()
        .expect("failed to construct loopback reqwest::Client")
}

/// Outcome of a single `/health` poll against `llama-server`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HealthStatus {
    /// Sidecar is ready to serve inference requests (HTTP 200).
    Ready,
    /// Sidecar is alive and currently loading model weights (HTTP 503).
    Loading,
    /// TCP listener is not yet accepting connections.
    Starting,
    /// Sidecar rejected our session bearer token (HTTP 401/403).
    AuthError(u16),
    /// Sidecar returned an unexpected non-2xx HTTP status.
    UnexpectedStatus(u16, String),
}

/// Probes `GET {base_url}/health` on the sidecar.
pub async fn check_health(client: &reqwest::Client, endpoint: &EngineEndpoint) -> HealthStatus {
    let response = match client
        .get(endpoint.health_url())
        .header(AUTHORIZATION, endpoint.bearer_header())
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(_) => return HealthStatus::Starting,
    };

    let status = response.status().as_u16();
    match status {
        200 => HealthStatus::Ready,
        503 => HealthStatus::Loading,
        401 | 403 => HealthStatus::AuthError(status),
        _ => {
            let body = read_bounded_text(response, MAX_ERROR_BODY_BYTES).await;
            HealthStatus::UnexpectedStatus(status, body)
        }
    }
}

/// Asynchronous stream of `StreamChunk` tokens from `llama-server`.
///
/// Dropping `ChatStream` automatically cancels its internal child token, closing
/// the underlying TCP connection so `llama-server` aborts GPU generation immediately.
pub struct ChatStream {
    rx: mpsc::Receiver<Result<StreamChunk>>,
    drop_cancel: CancellationToken,
}

impl Drop for ChatStream {
    fn drop(&mut self) {
        self.drop_cancel.cancel();
    }
}

impl Stream for ChatStream {
    type Item = Result<StreamChunk>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

/// Starts a streaming `/v1/chat/completions` request against `endpoint`.
///
/// Cancelling `cancel` aborts the in-flight HTTP request or SSE byte stream
/// immediately, dropping the connection so `llama-server` halts GPU token generation.
pub async fn stream_chat_completion(
    client: &reqwest::Client,
    endpoint: &EngineEndpoint,
    mut request: ChatCompletionRequest,
    cancel: CancellationToken,
) -> Result<ChatStream> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    request.stream = true;
    if request.model.is_none() {
        request.model = Some(endpoint.model_id.clone());
    }

    let request_started = Instant::now();
    let send_fut = client
        .post(endpoint.chat_completions_url())
        .header(AUTHORIZATION, endpoint.bearer_header())
        .header(ACCEPT, "text/event-stream")
        .header(CONTENT_TYPE, "application/json")
        .json(&request)
        .send();

    let response = tokio::select! {
        biased;
        () = cancel.cancelled() => return Err(EngineError::Cancelled),
        res = send_fut => res?,
    };

    if !response.status().is_success() {
        let status = response.status().as_u16();
        let body = read_bounded_text(response, MAX_ERROR_BODY_BYTES).await;
        return Err(EngineError::UpstreamStatus { status, body });
    }

    let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAPACITY);
    let drop_cancel = cancel.child_token();
    let task_cancel = drop_cancel.clone();

    tokio::spawn(async move {
        let mut bytes_stream = response.bytes_stream();
        let mut parser = SseFrameParser::new(request_started);

        loop {
            let next_item = tokio::select! {
                biased;
                () = task_cancel.cancelled() => {
                    let _ = tx.send(Err(EngineError::Cancelled)).await;
                    return;
                }
                item = bytes_stream.next() => item,
            };

            match next_item {
                Some(Ok(bytes)) => {
                    let events = parser.push_bytes(&bytes);
                    for event in events {
                        let is_terminal = matches!(&event, Ok(c) if c.done) || event.is_err();
                        if tx.send(event).await.is_err() || is_terminal {
                            return;
                        }
                    }
                }
                Some(Err(err)) => {
                    let _ = tx.send(Err(EngineError::Http(err))).await;
                    return;
                }
                None => {
                    for event in parser.finish() {
                        let _ = tx.send(event).await;
                    }
                    return;
                }
            }
        }
    });

    Ok(ChatStream { rx, drop_cancel })
}

async fn read_bounded_text(mut response: reqwest::Response, max_bytes: usize) -> String {
    let mut buf = Vec::new();
    while let Ok(Some(chunk)) = response.chunk().await {
        let remaining = max_bytes.saturating_sub(buf.len());
        if remaining == 0 {
            break;
        }
        let take = chunk.len().min(remaining);
        buf.extend_from_slice(&chunk[..take]);
    }
    String::from_utf8_lossy(&buf).into_owned()
}

/// Incremental, chunk-boundary-safe SSE parser for OpenAI-compatible chat completion streams.
pub struct SseFrameParser {
    line_buf: Vec<u8>,
    event_data: String,
    request_started: Instant,
    first_token_at: Option<Instant>,
    emitted_chunks: u64,
    saw_done: bool,
}

impl SseFrameParser {
    pub fn new(request_started: Instant) -> Self {
        Self {
            line_buf: Vec::with_capacity(512),
            event_data: String::new(),
            request_started,
            first_token_at: None,
            emitted_chunks: 0,
            saw_done: false,
        }
    }

    /// Feeds arbitrary network bytes and returns all parsed `StreamChunk` items.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<Result<StreamChunk>> {
        let mut out = Vec::new();
        if self.saw_done {
            return out;
        }

        self.line_buf.extend_from_slice(bytes);

        let mut start = 0;
        while let Some(rel_nl) = self.line_buf[start..].iter().position(|&b| b == b'\n') {
            let nl_idx = start + rel_nl;
            let mut line_bytes = &self.line_buf[start..nl_idx];
            if line_bytes.ends_with(b"\r") {
                line_bytes = &line_bytes[..line_bytes.len() - 1];
            }

            let line = String::from_utf8_lossy(line_bytes).into_owned();
            start = nl_idx + 1;

            if let Some(item) = self.process_line(&line) {
                let done = matches!(&item, Ok(c) if c.done) || item.is_err();
                out.push(item);
                if done {
                    self.saw_done = true;
                    break;
                }
            }
        }

        if start > 0 {
            self.line_buf.drain(..start);
        }

        out
    }

    /// Flushes any trailing buffered SSE event when the HTTP stream closes.
    pub fn finish(&mut self) -> Vec<Result<StreamChunk>> {
        let mut out = Vec::new();
        if self.saw_done {
            return out;
        }

        if !self.line_buf.is_empty() {
            let trailing = std::mem::take(&mut self.line_buf);
            let trimmed = trailing.strip_suffix(b"\r").unwrap_or(&trailing);
            let line = String::from_utf8_lossy(trimmed).into_owned();
            if let Some(item) = self.process_line(&line) {
                out.push(item);
            }
        }

        if !self.event_data.is_empty() && !self.saw_done {
            let payload = std::mem::take(&mut self.event_data);
            out.push(self.parse_payload(&payload));
        }

        out
    }

    fn process_line(&mut self, line: &str) -> Option<Result<StreamChunk>> {
        if line.is_empty() {
            if self.event_data.is_empty() {
                return None;
            }
            let payload = std::mem::take(&mut self.event_data);
            return Some(self.parse_payload(&payload));
        }

        // Ignore SSE comment / keep-alive lines.
        if line.starts_with(':') {
            return None;
        }

        if let Some(rest) = line.strip_prefix("data:") {
            let data = rest.strip_prefix(' ').unwrap_or(rest);
            if !self.event_data.is_empty() {
                self.event_data.push('\n');
            }
            self.event_data.push_str(data);
        }

        None
    }

    fn parse_payload(&mut self, payload: &str) -> Result<StreamChunk> {
        let trimmed = payload.trim();
        if trimmed == "[DONE]" {
            self.saw_done = true;
            return Ok(StreamChunk {
                delta: String::new(),
                reasoning_delta: None,
                finish_reason: None,
                usage: None,
                ttft_ms: None,
                tokens_per_sec: self.current_tps(),
                done: true,
            });
        }

        let raw: RawSseChunk = serde_json::from_str(trimmed)
            .map_err(|err| EngineError::SseParse(format!("{err} (payload: {trimmed})")))?;

        let (delta, reasoning_delta, finish_reason) =
            if let Some(choice) = raw.choices.into_iter().next() {
                let reasoning = choice
                    .delta
                    .reasoning_content
                    .or(choice.delta.reasoning)
                    .filter(|s| !s.is_empty());
                (
                    choice.delta.content.unwrap_or_default(),
                    reasoning,
                    choice.finish_reason,
                )
            } else {
                (String::new(), None, None)
            };

        let has_token = !delta.is_empty() || reasoning_delta.is_some();
        let mut ttft_ms = None;
        if has_token {
            if self.first_token_at.is_none() {
                let now = Instant::now();
                self.first_token_at = Some(now);
                ttft_ms = Some(now.duration_since(self.request_started).as_millis() as u64);
            }
            self.emitted_chunks = self.emitted_chunks.saturating_add(1);
        }

        let usage = raw.usage.map(|u| TokenUsage {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
        });

        let tokens_per_sec = if let Some(u) = usage {
            self.tps_for_tokens(u.completion_tokens as u64)
        } else {
            self.current_tps()
        };

        Ok(StreamChunk {
            delta,
            reasoning_delta,
            finish_reason,
            usage,
            ttft_ms,
            tokens_per_sec,
            done: false,
        })
    }

    fn current_tps(&self) -> Option<f64> {
        self.tps_for_tokens(self.emitted_chunks)
    }

    fn tps_for_tokens(&self, tokens: u64) -> Option<f64> {
        let first = self.first_token_at?;
        if tokens == 0 {
            return None;
        }
        let elapsed_secs = Instant::now().duration_since(first).as_secs_f64();
        if elapsed_secs <= 1e-6 {
            return None;
        }
        Some(tokens as f64 / elapsed_secs)
    }
}

#[derive(Debug, Deserialize)]
struct RawSseChunk {
    #[serde(default)]
    choices: Vec<RawSseChoice>,
    #[serde(default)]
    usage: Option<RawUsage>,
}

#[derive(Debug, Deserialize)]
struct RawSseChoice {
    #[serde(default)]
    delta: RawSseDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RawSseDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawUsage {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
    #[serde(default)]
    total_tokens: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_parser_handles_arbitrary_byte_boundaries_and_utf8() {
        let mut parser = SseFrameParser::new(Instant::now());
        let stream = concat!(
            ": keep-alive\r\n",
            "\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Meow 🐱\"}}]}\r\n",
            "\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n",
            "\n",
            "data: [DONE]\n\n"
        );

        let mut chunks = Vec::new();
        // Feed 1 byte at a time to stress-test multi-byte UTF-8 and CRLF splitting.
        for b in stream.as_bytes() {
            for res in parser.push_bytes(&[*b]) {
                chunks.push(res.unwrap());
            }
        }
        for res in parser.finish() {
            chunks.push(res.unwrap());
        }

        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].delta, "Meow 🐱");
        assert!(chunks[0].ttft_ms.is_some());
        assert!(!chunks[0].done);

        assert_eq!(chunks[1].delta, " world");
        assert_eq!(chunks[1].finish_reason.as_deref(), Some("stop"));
        assert_eq!(
            chunks[1].usage,
            Some(TokenUsage {
                prompt_tokens: 5,
                completion_tokens: 2,
                total_tokens: 7
            })
        );

        assert!(chunks[2].done);
    }

    #[test]
    fn sse_parser_reports_malformed_json() {
        let mut parser = SseFrameParser::new(Instant::now());
        let items = parser.push_bytes(b"data: {not-valid-json}\n\n");
        assert_eq!(items.len(), 1);
        assert!(matches!(items[0], Err(EngineError::SseParse(_))));
    }
}
