use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::StreamExt;
use reqwest::header::{
    AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE, ETAG, IF_RANGE, RANGE, USER_AGENT,
};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::fs::{self, OpenOptions};
use tokio::io::{AsyncWriteExt, BufWriter};
use tokio::sync::{broadcast, Mutex, Semaphore};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::client::DEFAULT_HF_BASE_URL;
use crate::error::{HfError, Result};
use crate::quant::{sanitize_local_filename, validate_repo_id};
use crate::types::{DownloadJobSnapshot, DownloadRequest, DownloadStatus};

/// Default write buffer size for `.part` streaming writes (256 KiB).
pub const DEFAULT_WRITE_BUFFER_BYTES: usize = 256 * 1024;

/// Default IPC progress notification throttle interval (150 ms).
pub const DEFAULT_PROGRESS_THROTTLE: Duration = Duration::from_millis(150);

const CANCEL_INTENT_NONE: u8 = 0;
const CANCEL_INTENT_PAUSE: u8 = 1;
const CANCEL_INTENT_CANCEL: u8 = 2;

const META_SUFFIX: &str = ".part.meta.json";

/// Configuration for [`DownloadManager`].
#[derive(Debug, Clone)]
pub struct DownloadManagerConfig {
    /// Maximum concurrent active downloads (defaults to `2`).
    pub max_concurrent: usize,
    /// Minimum interval between progress broadcast events for a running job (defaults to `150 ms`).
    pub progress_throttle: Duration,
    /// `BufWriter` capacity for `.part` file writes (defaults to `256 KiB`).
    pub buffer_capacity_bytes: usize,
    /// Default Hugging Face Hub base URL used when `DownloadRequest::url_override` is `None`.
    pub base_url: String,
    /// Optional Bearer token for gated repositories.
    pub token: Option<String>,
    /// User-Agent header sent on download requests.
    pub user_agent: String,
    /// TCP/TLS connect timeout.
    pub connect_timeout: Duration,
    /// Per-read socket timeout so stalled connections fail cleanly.
    pub read_timeout: Duration,
}

impl Default for DownloadManagerConfig {
    fn default() -> Self {
        let env_token = std::env::var("HF_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            max_concurrent: 2,
            progress_throttle: DEFAULT_PROGRESS_THROTTLE,
            buffer_capacity_bytes: DEFAULT_WRITE_BUFFER_BYTES,
            base_url: DEFAULT_HF_BASE_URL.to_string(),
            token: env_token,
            user_agent: format!("CatLM/{}", env!("CARGO_PKG_VERSION")),
            connect_timeout: Duration::from_secs(20),
            read_timeout: Duration::from_secs(60),
        }
    }
}

/// Sidecar JSON persisted next to `<file>.part` so paused/interrupted downloads survive restarts.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedJobMeta {
    id: String,
    repo_id: String,
    rfilename: String,
    local_filename: String,
    revision: String,
    url: String,
    destination_path: PathBuf,
    expected_size: Option<u64>,
    expected_sha256: Option<String>,
    etag: Option<String>,
    updated_at_ms: u64,
}

struct ActiveControl {
    cancel_token: CancellationToken,
    cancel_intent: Arc<AtomicU8>,
    handle: JoinHandle<()>,
}

struct ManagedJob {
    snapshot: DownloadJobSnapshot,
    meta_path: PathBuf,
    active: Option<ActiveControl>,
}

/// Manages concurrent, resumable HTTP `Range` + `ETag` GGUF downloads with `.part` files,
/// 256 KiB buffered writes, size + SHA-256 verification, atomic rename, and 150 ms throttled
/// progress broadcasts.
pub struct DownloadManager {
    http: reqwest::Client,
    config: DownloadManagerConfig,
    semaphore: Arc<Semaphore>,
    jobs: Arc<Mutex<HashMap<String, ManagedJob>>>,
    events_tx: broadcast::Sender<DownloadJobSnapshot>,
}

impl DownloadManager {
    /// Creates a new [`DownloadManager`] with the given configuration.
    pub fn new(config: DownloadManagerConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(config.connect_timeout)
            .read_timeout(config.read_timeout)
            .build()?;

        let max_concurrent = config.max_concurrent.max(1);
        let (events_tx, _) = broadcast::channel(256);

        Ok(Self {
            http,
            config,
            semaphore: Arc::new(Semaphore::new(max_concurrent)),
            jobs: Arc::new(Mutex::new(HashMap::new())),
            events_tx,
        })
    }

    /// Creates a [`DownloadManager`] with default settings.
    pub fn with_defaults() -> Result<Self> {
        Self::new(DownloadManagerConfig::default())
    }

    /// Subscribes to throttled [`DownloadJobSnapshot`] updates.
    pub fn subscribe(&self) -> broadcast::Receiver<DownloadJobSnapshot> {
        self.events_tx.subscribe()
    }

    /// Scans `dir` for persisted `*.part.meta.json` sidecar files from previous sessions
    /// and restores them into the queue as [`DownloadStatus::Paused`] so the user can resume them.
    pub async fn restore_from_dir(&self, dir: &Path) -> Result<Vec<DownloadJobSnapshot>> {
        if !fs::try_exists(dir).await.unwrap_or(false) {
            return Ok(Vec::new());
        }

        let mut entries = fs::read_dir(dir).await?;
        let mut restored = Vec::new();

        while let Some(entry) = entries.next_entry().await? {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(META_SUFFIX) {
                continue;
            }

            let raw = match fs::read_to_string(&path).await {
                Ok(s) => s,
                Err(err) => {
                    warn!(path = %path.display(), error = %err, "failed to read download meta file");
                    continue;
                }
            };
            let meta: PersistedJobMeta = match serde_json::from_str(&raw) {
                Ok(m) => m,
                Err(err) => {
                    warn!(path = %path.display(), error = %err, "failed to parse download meta file");
                    continue;
                }
            };

            let part_path = part_path_for(&meta.destination_path);
            let downloaded_bytes = fs::metadata(&part_path).await.map(|m| m.len()).unwrap_or(0);

            // If destination already exists and `.part` is gone, remove stale metadata.
            if downloaded_bytes == 0
                && fs::try_exists(&meta.destination_path)
                    .await
                    .unwrap_or(false)
            {
                let _ = fs::remove_file(&path).await;
                continue;
            }

            let snapshot = DownloadJobSnapshot {
                id: meta.id.clone(),
                repo_id: meta.repo_id,
                rfilename: meta.rfilename,
                local_filename: meta.local_filename,
                revision: meta.revision,
                url: meta.url,
                destination_path: meta.destination_path,
                part_path,
                status: DownloadStatus::Paused,
                downloaded_bytes,
                total_bytes: meta.expected_size,
                expected_sha256: meta.expected_sha256,
                etag: meta.etag,
                speed_bytes_per_sec: 0.0,
                eta_secs: None,
                error: None,
                updated_at_ms: meta.updated_at_ms,
            };

            let mut guard = self.jobs.lock().await;
            if guard.contains_key(&snapshot.id)
                || guard
                    .values()
                    .any(|j| j.snapshot.destination_path == snapshot.destination_path)
            {
                continue;
            }

            guard.insert(
                snapshot.id.clone(),
                ManagedJob {
                    snapshot: snapshot.clone(),
                    meta_path: path,
                    active: None,
                },
            );
            restored.push(snapshot);
        }

        Ok(restored)
    }

    /// Enqueues a new resumable download (or resumes an existing paused job for the same destination).
    pub async fn enqueue(&self, req: DownloadRequest) -> Result<DownloadJobSnapshot> {
        let (owner, name) = validate_repo_id(&req.repo_id)?;
        let repo_id = format!("{owner}/{name}");
        let local_filename = sanitize_local_filename(&req.rfilename)?;
        let revision = req
            .revision
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("main")
            .to_string();

        fs::create_dir_all(&req.destination_dir).await?;

        let destination_path = req.destination_dir.join(&local_filename);
        let part_path = part_path_for(&destination_path);
        let meta_path = meta_path_for(&destination_path);

        // Check if an existing job targets this exact destination.
        let existing_id = {
            let guard = self.jobs.lock().await;
            let mut found = None;
            for (id, job) in guard.iter() {
                if job.snapshot.destination_path == destination_path {
                    if job.snapshot.status.is_active() {
                        return Err(HfError::AlreadyActive(local_filename));
                    }
                    if matches!(
                        job.snapshot.status,
                        DownloadStatus::Paused | DownloadStatus::Failed
                    ) {
                        found = Some(id.clone());
                        break;
                    }
                }
            }
            found
        };

        if let Some(id) = existing_id {
            return self.resume(&id).await;
        }

        let url = req.url_override.unwrap_or_else(|| {
            format!(
                "{}/{}/resolve/{}/{}?download=true",
                self.config.base_url.trim_end_matches('/'),
                repo_id,
                revision,
                req.rfilename
            )
        });

        let downloaded_bytes = fs::metadata(&part_path).await.map(|m| m.len()).unwrap_or(0);

        let id = Uuid::new_v4().to_string();
        let now = now_unix_ms();
        let snapshot = DownloadJobSnapshot {
            id: id.clone(),
            repo_id: repo_id.clone(),
            rfilename: req.rfilename.clone(),
            local_filename: local_filename.clone(),
            revision: revision.clone(),
            url: url.clone(),
            destination_path: destination_path.clone(),
            part_path,
            status: DownloadStatus::Queued,
            downloaded_bytes,
            total_bytes: req.expected_size,
            expected_sha256: req.expected_sha256.map(|s| s.to_ascii_lowercase()),
            etag: None,
            speed_bytes_per_sec: 0.0,
            eta_secs: None,
            error: None,
            updated_at_ms: now,
        };

        persist_meta(&meta_path, &snapshot).await?;

        {
            let mut guard = self.jobs.lock().await;
            guard.insert(
                id.clone(),
                ManagedJob {
                    snapshot: snapshot.clone(),
                    meta_path,
                    active: None,
                },
            );
        }

        let _ = self.events_tx.send(snapshot.clone());
        self.spawn_worker(&id).await?;
        self.get_job(&id).await
    }

    /// Pauses an active or queued download, flushing buffered bytes and keeping `.part` on disk.
    pub async fn pause(&self, job_id: &str) -> Result<DownloadJobSnapshot> {
        let handle = {
            let mut guard = self.jobs.lock().await;
            let job = guard
                .get_mut(job_id)
                .ok_or_else(|| HfError::JobNotFound(job_id.to_string()))?;

            if let Some(ctrl) = job.active.take() {
                ctrl.cancel_intent
                    .store(CANCEL_INTENT_PAUSE, Ordering::SeqCst);
                ctrl.cancel_token.cancel();
                Some(ctrl.handle)
            } else {
                if job.snapshot.status.is_active() {
                    job.snapshot.status = DownloadStatus::Paused;
                    job.snapshot.speed_bytes_per_sec = 0.0;
                    job.snapshot.eta_secs = None;
                    job.snapshot.updated_at_ms = now_unix_ms();
                    let _ = self.events_tx.send(job.snapshot.clone());
                }
                None
            }
        };

        if let Some(handle) = handle {
            let _ = tokio::time::timeout(Duration::from_secs(5), handle).await;
        }

        self.get_job(job_id).await
    }

    /// Resumes a paused or failed download from its existing `.part` byte offset.
    pub async fn resume(&self, job_id: &str) -> Result<DownloadJobSnapshot> {
        {
            let mut guard = self.jobs.lock().await;
            let job = guard
                .get_mut(job_id)
                .ok_or_else(|| HfError::JobNotFound(job_id.to_string()))?;

            if job.snapshot.status.is_active() {
                return Ok(job.snapshot.clone());
            }

            let current_len = fs::metadata(&job.snapshot.part_path)
                .await
                .map(|m| m.len())
                .unwrap_or(0);
            job.snapshot.downloaded_bytes = current_len;
            job.snapshot.status = DownloadStatus::Queued;
            job.snapshot.error = None;
            job.snapshot.speed_bytes_per_sec = 0.0;
            job.snapshot.eta_secs = None;
            job.snapshot.updated_at_ms = now_unix_ms();
            let _ = self.events_tx.send(job.snapshot.clone());
        }

        self.spawn_worker(job_id).await?;
        self.get_job(job_id).await
    }

    /// Cancels a download and deletes its `.part` and `.part.meta.json` files from disk.
    pub async fn cancel(&self, job_id: &str) -> Result<DownloadJobSnapshot> {
        let (handle, cleanup_paths) = {
            let mut guard = self.jobs.lock().await;
            let job = guard
                .get_mut(job_id)
                .ok_or_else(|| HfError::JobNotFound(job_id.to_string()))?;

            if let Some(ctrl) = job.active.take() {
                ctrl.cancel_intent
                    .store(CANCEL_INTENT_CANCEL, Ordering::SeqCst);
                ctrl.cancel_token.cancel();
                (Some(ctrl.handle), None)
            } else {
                let paths = (job.snapshot.part_path.clone(), job.meta_path.clone());
                job.snapshot.status = DownloadStatus::Cancelled;
                job.snapshot.speed_bytes_per_sec = 0.0;
                job.snapshot.eta_secs = None;
                job.snapshot.error = None;
                job.snapshot.updated_at_ms = now_unix_ms();
                let _ = self.events_tx.send(job.snapshot.clone());
                (None, Some(paths))
            }
        };

        if let Some(handle) = handle {
            let _ = tokio::time::timeout(Duration::from_secs(5), handle).await;
        }
        if let Some((part_path, meta_path)) = cleanup_paths {
            remove_if_exists(&part_path).await;
            remove_if_exists(&meta_path).await;
        }

        self.get_job(job_id).await
    }

    /// Returns a snapshot of a single job by ID.
    pub async fn get_job(&self, job_id: &str) -> Result<DownloadJobSnapshot> {
        let guard = self.jobs.lock().await;
        guard
            .get(job_id)
            .map(|j| j.snapshot.clone())
            .ok_or_else(|| HfError::JobNotFound(job_id.to_string()))
    }

    /// Lists all tracked download jobs sorted by most recently updated first.
    pub async fn list_jobs(&self) -> Vec<DownloadJobSnapshot> {
        let guard = self.jobs.lock().await;
        let mut list: Vec<DownloadJobSnapshot> =
            guard.values().map(|j| j.snapshot.clone()).collect();
        list.sort_by_key(|a| std::cmp::Reverse(a.updated_at_ms));
        list
    }

    /// Removes terminal (`Completed`, `Failed`, `Cancelled`) jobs from the in-memory queue.
    pub async fn clear_finished(&self) -> usize {
        let mut guard = self.jobs.lock().await;
        let before = guard.len();
        guard.retain(|_, job| !job.snapshot.status.is_terminal());
        before - guard.len()
    }

    /// Gracefully pauses all active downloads on application exit so `.part` buffers flush
    /// cleanly to disk and no background tasks leak.
    pub async fn shutdown(&self) {
        let handles: Vec<JoinHandle<()>> = {
            let mut guard = self.jobs.lock().await;
            let mut out = Vec::new();
            for job in guard.values_mut() {
                if let Some(ctrl) = job.active.take() {
                    ctrl.cancel_intent
                        .store(CANCEL_INTENT_PAUSE, Ordering::SeqCst);
                    ctrl.cancel_token.cancel();
                    out.push(ctrl.handle);
                }
            }
            out
        };

        for handle in handles {
            let _ = tokio::time::timeout(Duration::from_secs(5), handle).await;
        }
    }

    async fn spawn_worker(&self, job_id: &str) -> Result<()> {
        let cancel_token = CancellationToken::new();
        let cancel_intent = Arc::new(AtomicU8::new(CANCEL_INTENT_NONE));

        let ctx = WorkerContext {
            job_id: job_id.to_string(),
            http: self.http.clone(),
            config: self.config.clone(),
            semaphore: Arc::clone(&self.semaphore),
            jobs: Arc::clone(&self.jobs),
            events_tx: self.events_tx.clone(),
            cancel_token: cancel_token.clone(),
            cancel_intent: Arc::clone(&cancel_intent),
        };

        let handle = tokio::spawn(async move {
            run_download_worker(ctx).await;
        });

        let mut guard = self.jobs.lock().await;
        let job = guard
            .get_mut(job_id)
            .ok_or_else(|| HfError::JobNotFound(job_id.to_string()))?;
        job.active = Some(ActiveControl {
            cancel_token,
            cancel_intent,
            handle,
        });
        Ok(())
    }
}

struct WorkerContext {
    job_id: String,
    http: reqwest::Client,
    config: DownloadManagerConfig,
    semaphore: Arc<Semaphore>,
    jobs: Arc<Mutex<HashMap<String, ManagedJob>>>,
    events_tx: broadcast::Sender<DownloadJobSnapshot>,
    cancel_token: CancellationToken,
    cancel_intent: Arc<AtomicU8>,
}

async fn run_download_worker(ctx: WorkerContext) {
    // Wait for a concurrency slot, remaining responsive to pause/cancel while queued.
    let _permit = tokio::select! {
        biased;
        _ = ctx.cancel_token.cancelled() => {
            finalize_cancelled(&ctx).await;
            return;
        }
        permit = ctx.semaphore.clone().acquire_owned() => {
            match permit {
                Ok(p) => p,
                Err(_) => return,
            }
        }
    };

    let outcome = execute_download(&ctx).await;
    match outcome {
        Ok(()) => {
            info!(job_id = %ctx.job_id, "GGUF download completed and verified");
        }
        Err(HfError::Cancelled) => {
            finalize_cancelled(&ctx).await;
        }
        Err(err) => {
            warn!(job_id = %ctx.job_id, error = %err, "GGUF download failed");
            let mut guard = ctx.jobs.lock().await;
            if let Some(job) = guard.get_mut(&ctx.job_id) {
                job.snapshot.status = DownloadStatus::Failed;
                job.snapshot.speed_bytes_per_sec = 0.0;
                job.snapshot.eta_secs = None;
                job.snapshot.error = Some(err.to_string());
                job.snapshot.updated_at_ms = now_unix_ms();
                job.active = None;
                let _ = ctx.events_tx.send(job.snapshot.clone());
            }
        }
    }
}

async fn finalize_cancelled(ctx: &WorkerContext) {
    let intent = ctx.cancel_intent.load(Ordering::SeqCst);
    let cleanup_paths = {
        let mut guard = ctx.jobs.lock().await;
        if let Some(job) = guard.get_mut(&ctx.job_id) {
            job.active = None;
            job.snapshot.speed_bytes_per_sec = 0.0;
            job.snapshot.eta_secs = None;
            job.snapshot.updated_at_ms = now_unix_ms();

            if intent == CANCEL_INTENT_CANCEL {
                job.snapshot.status = DownloadStatus::Cancelled;
                job.snapshot.error = None;
                let _ = ctx.events_tx.send(job.snapshot.clone());
                Some((job.snapshot.part_path.clone(), job.meta_path.clone()))
            } else {
                job.snapshot.status = DownloadStatus::Paused;
                let _ = ctx.events_tx.send(job.snapshot.clone());
                None
            }
        } else {
            None
        }
    };

    if let Some((part_path, meta_path)) = cleanup_paths {
        remove_if_exists(&part_path).await;
        remove_if_exists(&meta_path).await;
    }
}

async fn execute_download(ctx: &WorkerContext) -> Result<()> {
    let (url, destination_path, part_path, meta_path, mut etag, expected_size, expected_sha256) = {
        let mut guard = ctx.jobs.lock().await;
        let job = guard
            .get_mut(&ctx.job_id)
            .ok_or_else(|| HfError::JobNotFound(ctx.job_id.clone()))?;
        job.snapshot.status = DownloadStatus::Downloading;
        job.snapshot.error = None;
        job.snapshot.updated_at_ms = now_unix_ms();
        let _ = ctx.events_tx.send(job.snapshot.clone());
        (
            job.snapshot.url.clone(),
            job.snapshot.destination_path.clone(),
            job.snapshot.part_path.clone(),
            job.meta_path.clone(),
            job.snapshot.etag.clone(),
            job.snapshot.total_bytes,
            job.snapshot.expected_sha256.clone(),
        )
    };

    if let Some(parent) = destination_path.parent() {
        fs::create_dir_all(parent).await?;
    }

    let mut existing_len = fs::metadata(&part_path).await.map(|m| m.len()).unwrap_or(0);

    // Perform HTTP GET (with Range + If-Range when resuming).
    let mut skip_transfer = false;
    let mut resp = send_download_request(ctx, &url, existing_len, etag.as_deref()).await?;

    if resp.status() == StatusCode::RANGE_NOT_SATISFIABLE {
        if let Some(exp) = expected_size {
            if existing_len == exp {
                debug!(job_id = %ctx.job_id, bytes = existing_len, "part file already complete; proceeding to verify");
                skip_transfer = true;
            }
        }
        if !skip_transfer {
            // Stale or oversized .part file: truncate and restart from byte 0.
            remove_if_exists(&part_path).await;
            existing_len = 0;
            etag = None;
            resp = send_download_request(ctx, &url, 0, None).await?;
        }
    }

    let mut total_bytes = expected_size;

    if !skip_transfer {
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(HfError::ApiStatus {
                status: status.as_u16(),
                url,
                body,
            });
        }

        if let Some(server_etag) = resp
            .headers()
            .get(ETAG)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            etag = Some(server_etag.to_string());
        }

        let (append_mode, mut downloaded_bytes) =
            if status == StatusCode::PARTIAL_CONTENT && existing_len > 0 {
                let range_info = resp
                    .headers()
                    .get(CONTENT_RANGE)
                    .and_then(|v| v.to_str().ok())
                    .and_then(parse_content_range);

                match range_info {
                    Some((start, total)) if start == existing_len => {
                        if let Some(t) = total {
                            total_bytes = Some(t);
                        } else if let Some(cl) = parse_content_length(&resp) {
                            total_bytes = Some(existing_len.saturating_add(cl));
                        }
                        (true, existing_len)
                    }
                    _ => {
                        // Unexpected Content-Range offset; restart cleanly from 0.
                        (false, 0)
                    }
                }
            } else {
                // 200 OK (either fresh download, server ignored Range, or ETag changed).
                if let Some(cl) = parse_content_length(&resp) {
                    total_bytes = Some(cl);
                }
                (false, 0)
            };

        // Persist updated ETag / total_bytes so a subsequent restart can resume with If-Range.
        {
            let mut guard = ctx.jobs.lock().await;
            if let Some(job) = guard.get_mut(&ctx.job_id) {
                job.snapshot.etag = etag.clone();
                job.snapshot.total_bytes = total_bytes;
                job.snapshot.downloaded_bytes = downloaded_bytes;
                job.snapshot.updated_at_ms = now_unix_ms();
                let snap = job.snapshot.clone();
                drop(guard);
                let _ = persist_meta(&meta_path, &snap).await;
            }
        }

        let file = if append_mode {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&part_path)
                .await?
        } else {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&part_path)
                .await?
        };

        let mut writer = BufWriter::with_capacity(ctx.config.buffer_capacity_bytes, file);
        let mut stream = resp.bytes_stream();

        let started_at = Instant::now();
        let bytes_at_start = downloaded_bytes;
        let mut last_emit = Instant::now() - ctx.config.progress_throttle;

        loop {
            let chunk_opt = tokio::select! {
                biased;
                _ = ctx.cancel_token.cancelled() => {
                    // Flush buffered bytes before dropping handle so Pause preserves progress.
                    let _ = writer.flush().await;
                    let _ = writer.shutdown().await;
                    drop(writer);

                    let mut guard = ctx.jobs.lock().await;
                    if let Some(job) = guard.get_mut(&ctx.job_id) {
                        job.snapshot.downloaded_bytes = downloaded_bytes;
                        job.snapshot.updated_at_ms = now_unix_ms();
                    }
                    return Err(HfError::Cancelled);
                }
                next = stream.next() => next,
            };

            let Some(chunk_res) = chunk_opt else {
                break;
            };
            let chunk = chunk_res?;
            writer.write_all(&chunk).await?;
            downloaded_bytes = downloaded_bytes.saturating_add(chunk.len() as u64);

            let now_inst = Instant::now();
            if now_inst.duration_since(last_emit) >= ctx.config.progress_throttle {
                last_emit = now_inst;
                let elapsed_secs = now_inst.duration_since(started_at).as_secs_f64().max(0.001);
                let session_bytes = downloaded_bytes.saturating_sub(bytes_at_start) as f64;
                let speed = session_bytes / elapsed_secs;
                let eta_secs = total_bytes.and_then(|total| {
                    if speed > 1.0 && total > downloaded_bytes {
                        Some(((total - downloaded_bytes) as f64 / speed).ceil() as u64)
                    } else {
                        None
                    }
                });

                let mut guard = ctx.jobs.lock().await;
                if let Some(job) = guard.get_mut(&ctx.job_id) {
                    job.snapshot.downloaded_bytes = downloaded_bytes;
                    job.snapshot.total_bytes = total_bytes;
                    job.snapshot.speed_bytes_per_sec = speed;
                    job.snapshot.eta_secs = eta_secs;
                    job.snapshot.updated_at_ms = now_unix_ms();
                    let _ = ctx.events_tx.send(job.snapshot.clone());
                }
            }
        }

        // Flush, sync, and explicitly drop the file handle BEFORE verification & atomic rename
        // (essential on Windows where open handles block rename).
        writer.flush().await?;
        let inner_file = writer.into_inner();
        inner_file.sync_data().await?;
        drop(inner_file);

        let mut guard = ctx.jobs.lock().await;
        if let Some(job) = guard.get_mut(&ctx.job_id) {
            job.snapshot.downloaded_bytes = downloaded_bytes;
            job.snapshot.total_bytes = total_bytes.or(Some(downloaded_bytes));
            job.snapshot.speed_bytes_per_sec = 0.0;
            job.snapshot.eta_secs = Some(0);
            job.snapshot.status = DownloadStatus::Verifying;
            job.snapshot.updated_at_ms = now_unix_ms();
            let _ = ctx.events_tx.send(job.snapshot.clone());
        }
    } else {
        let mut guard = ctx.jobs.lock().await;
        if let Some(job) = guard.get_mut(&ctx.job_id) {
            job.snapshot.status = DownloadStatus::Verifying;
            job.snapshot.updated_at_ms = now_unix_ms();
            let _ = ctx.events_tx.send(job.snapshot.clone());
        }
    }

    // Verify exact byte size if known.
    let actual_size = fs::metadata(&part_path).await?.len();
    if let Some(expected) = total_bytes {
        if actual_size != expected {
            return Err(HfError::SizeMismatch {
                expected,
                actual: actual_size,
            });
        }
    }

    // Verify SHA-256 checksum on a blocking thread when LFS OID is available.
    if let Some(expected_hash) = expected_sha256 {
        let part_for_hash = part_path.clone();
        let cancel_for_hash = ctx.cancel_token.clone();
        let actual_hash = tokio::task::spawn_blocking(move || {
            compute_file_sha256(&part_for_hash, &cancel_for_hash)
        })
        .await
        .map_err(|err| HfError::Io(std::io::Error::other(format!("hash task failed: {err}"))))??;

        if !actual_hash.eq_ignore_ascii_case(&expected_hash) {
            // Corrupt `.part` file: remove so a subsequent retry starts cleanly.
            remove_if_exists(&part_path).await;
            return Err(HfError::ChecksumMismatch {
                expected: expected_hash,
                actual: actual_hash,
            });
        }
    }

    // Atomic rename into final `.gguf` path (Windows requires removing existing target first).
    atomic_rename(&part_path, &destination_path).await?;
    remove_if_exists(&meta_path).await;

    let mut guard = ctx.jobs.lock().await;
    if let Some(job) = guard.get_mut(&ctx.job_id) {
        job.snapshot.downloaded_bytes = actual_size;
        job.snapshot.total_bytes = Some(actual_size);
        job.snapshot.status = DownloadStatus::Completed;
        job.snapshot.speed_bytes_per_sec = 0.0;
        job.snapshot.eta_secs = Some(0);
        job.snapshot.error = None;
        job.snapshot.updated_at_ms = now_unix_ms();
        job.active = None;
        let _ = ctx.events_tx.send(job.snapshot.clone());
    }

    Ok(())
}

async fn send_download_request(
    ctx: &WorkerContext,
    url: &str,
    existing_len: u64,
    etag: Option<&str>,
) -> Result<reqwest::Response> {
    let mut req = ctx.http.get(url).header(USER_AGENT, &ctx.config.user_agent);

    if let Some(ref token) = ctx.config.token {
        req = req.header(AUTHORIZATION, format!("Bearer {token}"));
    }
    if existing_len > 0 {
        req = req.header(RANGE, format!("bytes={existing_len}-"));
        if let Some(tag) = etag {
            req = req.header(IF_RANGE, tag);
        }
    }

    tokio::select! {
        biased;
        _ = ctx.cancel_token.cancelled() => Err(HfError::Cancelled),
        res = req.send() => Ok(res?),
    }
}

fn compute_file_sha256(path: &Path, cancel: &CancellationToken) -> Result<String> {
    use std::io::Read;

    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024]; // 1 MiB read buffer

    loop {
        if cancel.is_cancelled() {
            return Err(HfError::Cancelled);
        }
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }

    let digest = hasher.finalize();
    Ok(hex_lower(&digest))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Parses an HTTP `Content-Range` header (`bytes <start>-<end>/<total|*>`) and returns
/// `(start, total)`.
fn parse_content_range(header: &str) -> Option<(u64, Option<u64>)> {
    let rest = header.trim().strip_prefix("bytes ")?;
    let (range_part, total_part) = rest.split_once('/')?;
    let (start_str, _end_str) = range_part.split_once('-')?;
    let start = start_str.trim().parse::<u64>().ok()?;
    let total = if total_part.trim() == "*" {
        None
    } else {
        Some(total_part.trim().parse::<u64>().ok()?)
    };
    Some((start, total))
}

fn parse_content_length(resp: &reqwest::Response) -> Option<u64> {
    resp.headers()
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
}

fn part_path_for(destination: &Path) -> PathBuf {
    let mut os = destination.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn meta_path_for(destination: &Path) -> PathBuf {
    let mut os = destination.as_os_str().to_os_string();
    os.push(META_SUFFIX);
    PathBuf::from(os)
}

async fn persist_meta(meta_path: &Path, snap: &DownloadJobSnapshot) -> Result<()> {
    let meta = PersistedJobMeta {
        id: snap.id.clone(),
        repo_id: snap.repo_id.clone(),
        rfilename: snap.rfilename.clone(),
        local_filename: snap.local_filename.clone(),
        revision: snap.revision.clone(),
        url: snap.url.clone(),
        destination_path: snap.destination_path.clone(),
        expected_size: snap.total_bytes,
        expected_sha256: snap.expected_sha256.clone(),
        etag: snap.etag.clone(),
        updated_at_ms: snap.updated_at_ms,
    };
    let bytes = serde_json::to_vec_pretty(&meta)?;
    let tmp = {
        let mut os = meta_path.as_os_str().to_os_string();
        os.push(".tmp");
        PathBuf::from(os)
    };
    fs::write(&tmp, bytes).await?;
    atomic_rename(&tmp, meta_path).await?;
    Ok(())
}

async fn atomic_rename(from: &Path, to: &Path) -> Result<()> {
    #[cfg(windows)]
    {
        if fs::try_exists(to).await.unwrap_or(false) {
            let _ = fs::remove_file(to).await;
        }
    }
    fs::rename(from, to).await?;
    Ok(())
}

async fn remove_if_exists(path: &Path) {
    if fs::try_exists(path).await.unwrap_or(false) {
        let _ = fs::remove_file(path).await;
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
