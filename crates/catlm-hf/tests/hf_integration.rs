use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Query, State};
use axum::http::header::{CONTENT_LENGTH, CONTENT_RANGE, ETAG, IF_RANGE, RANGE};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use catlm_core::hardware::{CpuInfo, GpuBackend, GpuInfo, GpuVendor, HardwareProfile, MemoryInfo};
use catlm_core::{FitTier, KvCacheType};
use catlm_hf::{
    DownloadJobSnapshot, DownloadManager, DownloadManagerConfig, DownloadRequest, DownloadStatus,
    HfClient, HfClientConfig, HfSearchQuery, HfSort,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;
use tokio::sync::Notify;

#[derive(Clone)]
struct MockRangeState {
    payload: Arc<Vec<u8>>,
    etag: Arc<std::sync::Mutex<String>>,
    chunk_size: usize,
    chunk_delay: Duration,
    first_chunk_sent: Arc<Notify>,
    range_requests: Arc<AtomicUsize>,
    fail_if_range: Arc<AtomicBool>,
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn mock_hardware_12gb_vram() -> HardwareProfile {
    HardwareProfile {
        os: "linux".to_string(),
        cpu: CpuInfo {
            brand: "Test CPU".to_string(),
            arch: "x86_64".to_string(),
            physical_cores: 8,
            logical_cores: 16,
            recommended_threads: 8,
        },
        memory: MemoryInfo {
            total_ram_bytes: 32 * 1024 * 1024 * 1024,
            available_ram_bytes: 24 * 1024 * 1024 * 1024,
            unified_memory: false,
        },
        gpus: vec![GpuInfo {
            name: "Mock RTX 12GB".to_string(),
            vendor: GpuVendor::Nvidia,
            backend: GpuBackend::Cuda,
            vram_total_bytes: 12 * 1024 * 1024 * 1024,
            vram_free_bytes: Some(11 * 1024 * 1024 * 1024),
            is_integrated: false,
            is_unified: false,
            device_index: 0,
        }],
        primary_gpu_index: Some(0),
        recommended_backend: GpuBackend::Cuda,
        effective_vram_bytes: 12 * 1024 * 1024 * 1024,
        effective_ram_bytes: 32 * 1024 * 1024 * 1024,
    }
}

async fn start_mock_server(state: MockRangeState) -> String {
    let app = Router::new()
        .route("/api/models", get(handle_search_models))
        .route(
            "/api/models/Qwen/Qwen2.5-7B-Instruct-GGUF/tree/main",
            get(handle_tree),
        )
        .route("/files/model.gguf", get(handle_range_file))
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

async fn handle_search_models(
    Query(params): Query<std::collections::HashMap<String, String>>,
) -> impl IntoResponse {
    assert_eq!(params.get("filter").map(String::as_str), Some("gguf"));
    Json(json!([
        {
            "id": "Qwen/Qwen2.5-7B-Instruct-GGUF",
            "author": "Qwen",
            "downloads": 125000,
            "likes": 940,
            "tags": ["gguf", "qwen2", "conversational"],
            "lastModified": "2026-01-15T10:00:00.000Z",
            "gated": false,
            "pipeline_tag": "text-generation"
        },
        {
            "id": "meta-llama/Llama-3.3-70B-GGUF",
            "author": "meta-llama",
            "downloads": 80000,
            "likes": 1500,
            "tags": ["gguf", "llama"],
            "gated": "manual",
            "pipeline_tag": "text-generation"
        }
    ]))
}

async fn handle_tree() -> impl IntoResponse {
    Json(json!([
        {
            "type": "file",
            "path": "README.md",
            "size": 1024
        },
        {
            "type": "file",
            "path": "qwen2.5-7b-instruct-q4_k_m.gguf",
            "size": 128,
            "lfs": {
                "oid": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "size": 4_680_000_000u64
            }
        },
        {
            "type": "file",
            "path": "Q8_0/qwen2.5-7b-instruct-q8_0.gguf",
            "size": 128,
            "lfs": {
                "oid": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                "size": 14_000_000_000u64
            }
        },
        {
            "type": "file",
            "path": "qwen2.5-7b-instruct-f16.gguf",
            "size": 128,
            "lfs": {
                "oid": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
                "size": 60_000_000_000u64
            }
        }
    ]))
}

async fn handle_range_file(State(state): State<MockRangeState>, headers: HeaderMap) -> Response {
    let payload = Arc::clone(&state.payload);
    let total = payload.len();
    let current_etag = state.etag.lock().unwrap().clone();

    let requested_start = headers
        .get(RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("bytes="))
        .and_then(|s| s.strip_suffix('-'))
        .and_then(|s| s.parse::<usize>().ok());

    let if_range_matches = match headers.get(IF_RANGE).and_then(|v| v.to_str().ok()) {
        Some(tag) => tag == current_etag && !state.fail_if_range.load(Ordering::SeqCst),
        None => !state.fail_if_range.load(Ordering::SeqCst),
    };

    let (status, start) = match requested_start {
        Some(offset) if offset >= total => {
            return Response::builder()
                .status(StatusCode::RANGE_NOT_SATISFIABLE)
                .header(CONTENT_RANGE, format!("bytes */{total}"))
                .body(Body::empty())
                .unwrap();
        }
        Some(offset) if if_range_matches => {
            state.range_requests.fetch_add(1, Ordering::SeqCst);
            (StatusCode::PARTIAL_CONTENT, offset)
        }
        _ => (StatusCode::OK, 0),
    };

    let slice_len = total - start;
    let chunk_size = state.chunk_size;
    let chunk_delay = state.chunk_delay;
    let first_chunk_sent = Arc::clone(&state.first_chunk_sent);

    let stream = futures_util::stream::unfold((start, false), move |(pos, notified)| {
        let payload = Arc::clone(&payload);
        let first_chunk_sent = Arc::clone(&first_chunk_sent);
        async move {
            if pos >= payload.len() {
                return None;
            }
            let end = (pos + chunk_size).min(payload.len());
            let bytes = bytes::Bytes::copy_from_slice(&payload[pos..end]);
            if !notified {
                first_chunk_sent.notify_waiters();
            }
            if !chunk_delay.is_zero() {
                tokio::time::sleep(chunk_delay).await;
            }
            Some((Ok::<_, std::io::Error>(bytes), (end, true)))
        }
    });

    let mut builder = Response::builder()
        .status(status)
        .header(ETAG, current_etag)
        .header(CONTENT_LENGTH, slice_len.to_string());

    if status == StatusCode::PARTIAL_CONTENT {
        builder = builder.header(
            CONTENT_RANGE,
            format!("bytes {start}-{}/{total}", total - 1),
        );
    }

    builder.body(Body::from_stream(stream)).unwrap()
}

async fn wait_for_status(
    mgr: &DownloadManager,
    job_id: &str,
    target: DownloadStatus,
    timeout: Duration,
) -> DownloadJobSnapshot {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let snap = mgr.get_job(job_id).await.unwrap();
        if snap.status == target {
            return snap;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for status {target:?}; last snapshot: {snap:?}"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
}

#[tokio::test]
async fn hf_client_searches_and_computes_fit_badges() {
    let state = MockRangeState {
        payload: Arc::new(Vec::new()),
        etag: Arc::new(std::sync::Mutex::new("\"v1\"".to_string())),
        chunk_size: 4096,
        chunk_delay: Duration::ZERO,
        first_chunk_sent: Arc::new(Notify::new()),
        range_requests: Arc::new(AtomicUsize::new(0)),
        fail_if_range: Arc::new(AtomicBool::new(false)),
    };
    let base_url = start_mock_server(state).await;

    let client = HfClient::new(HfClientConfig {
        base_url: base_url.clone(),
        token: None,
        ..HfClientConfig::default()
    })
    .unwrap();

    let repos = client
        .search_gguf_repos(&HfSearchQuery {
            query: "qwen".to_string(),
            limit: Some(10),
            sort: Some(HfSort::Downloads),
            author: None,
        })
        .await
        .unwrap();
    assert_eq!(repos.len(), 2);
    assert_eq!(repos[0].repo_id, "Qwen/Qwen2.5-7B-Instruct-GGUF");
    assert!(!repos[0].gated);
    assert!(repos[1].gated);

    let hw = mock_hardware_12gb_vram();
    let files = client
        .list_repo_gguf_files(
            "Qwen/Qwen2.5-7B-Instruct-GGUF",
            Some("main"),
            Some(&hw),
            4096,
            KvCacheType::F16,
        )
        .await
        .unwrap();

    // README.md excluded, 3 GGUF files sorted ascending by size.
    assert_eq!(files.files.len(), 3);
    assert_eq!(files.files[0].quantization.as_deref(), Some("Q4_K_M"));
    assert_eq!(
        files.files[0].fit.as_ref().unwrap().tier,
        FitTier::PurrfectFit
    );

    assert_eq!(files.files[1].quantization.as_deref(), Some("Q8_0"));
    assert_eq!(
        files.files[1].local_filename,
        "qwen2.5-7b-instruct-q8_0.gguf"
    );
    assert_eq!(
        files.files[1].fit.as_ref().unwrap().tier,
        FitTier::PartialOffload
    );

    assert_eq!(files.files[2].quantization.as_deref(), Some("F16"));
    assert_eq!(
        files.files[2].fit.as_ref().unwrap().tier,
        FitTier::TooChonky
    );
}

#[tokio::test]
async fn resumable_range_download_survives_pause_and_app_restart() {
    // 512 KiB deterministic payload
    let payload: Vec<u8> = (0..(512 * 1024)).map(|i| (i % 251) as u8).collect();
    let expected_hash = sha256_hex(&payload);
    let total_len = payload.len() as u64;

    let state = MockRangeState {
        payload: Arc::new(payload.clone()),
        etag: Arc::new(std::sync::Mutex::new("\"etag-v1\"".to_string())),
        chunk_size: 16 * 1024,
        chunk_delay: Duration::from_millis(25),
        first_chunk_sent: Arc::new(Notify::new()),
        range_requests: Arc::new(AtomicUsize::new(0)),
        fail_if_range: Arc::new(AtomicBool::new(false)),
    };
    let first_chunk_sent = Arc::clone(&state.first_chunk_sent);
    let range_requests = Arc::clone(&state.range_requests);
    let base_url = start_mock_server(state).await;

    let dir = tempfile::tempdir().unwrap();

    // Session 1: start download, wait for some bytes, then pause & shut down (simulating app exit).
    let mgr1 = DownloadManager::new(DownloadManagerConfig {
        progress_throttle: Duration::from_millis(50),
        base_url: base_url.clone(),
        ..DownloadManagerConfig::default()
    })
    .unwrap();

    let job = mgr1
        .enqueue(DownloadRequest {
            repo_id: "Qwen/Qwen2.5-7B-Instruct-GGUF".to_string(),
            rfilename: "qwen2.5-7b-q4_k_m.gguf".to_string(),
            revision: Some("main".to_string()),
            destination_dir: dir.path().to_path_buf(),
            expected_size: Some(total_len),
            expected_sha256: Some(expected_hash.clone()),
            url_override: Some(format!("{base_url}/files/model.gguf")),
        })
        .await
        .unwrap();

    first_chunk_sent.notified().await;
    tokio::time::sleep(Duration::from_millis(60)).await;

    let paused = mgr1.pause(&job.id).await.unwrap();
    assert_eq!(paused.status, DownloadStatus::Paused);
    assert!(paused.downloaded_bytes > 0);
    assert!(paused.downloaded_bytes < total_len);
    assert!(paused.part_path.exists());

    // Simulate full application restart: shut down & drop mgr1.
    mgr1.shutdown().await;
    drop(mgr1);

    // Session 2: fresh DownloadManager restores from disk and resumes to 100%.
    let mgr2 = DownloadManager::new(DownloadManagerConfig {
        progress_throttle: Duration::from_millis(50),
        base_url: base_url.clone(),
        ..DownloadManagerConfig::default()
    })
    .unwrap();

    let restored = mgr2.restore_from_dir(dir.path()).await.unwrap();
    assert_eq!(restored.len(), 1);
    assert_eq!(restored[0].id, job.id);
    assert_eq!(restored[0].status, DownloadStatus::Paused);
    assert_eq!(restored[0].etag.as_deref(), Some("\"etag-v1\""));
    assert!(restored[0].downloaded_bytes > 0);

    mgr2.resume(&job.id).await.unwrap();
    let completed = wait_for_status(
        &mgr2,
        &job.id,
        DownloadStatus::Completed,
        Duration::from_secs(10),
    )
    .await;
    assert_eq!(completed.downloaded_bytes, total_len);
    assert!(
        range_requests.load(Ordering::SeqCst) >= 1,
        "expected HTTP Range resume request"
    );

    // Final file exists with exact bytes; `.part` and `.part.meta.json` cleaned up.
    assert!(completed.destination_path.exists());
    assert!(!completed.part_path.exists());
    let disk_bytes = std::fs::read(&completed.destination_path).unwrap();
    assert_eq!(disk_bytes, payload);

    mgr2.shutdown().await;
}

#[tokio::test]
async fn etag_change_triggers_clean_restart_without_corruption() {
    let payload: Vec<u8> = (0..(128 * 1024)).map(|i| ((i * 7) % 256) as u8).collect();
    let expected_hash = sha256_hex(&payload);
    let total_len = payload.len() as u64;

    let state = MockRangeState {
        payload: Arc::new(payload.clone()),
        etag: Arc::new(std::sync::Mutex::new("\"etag-v2\"".to_string())),
        chunk_size: 32 * 1024,
        chunk_delay: Duration::ZERO,
        first_chunk_sent: Arc::new(Notify::new()),
        range_requests: Arc::new(AtomicUsize::new(0)),
        fail_if_range: Arc::new(AtomicBool::new(true)), // Server rejects If-Range and sends 200 OK
    };
    let base_url = start_mock_server(state).await;

    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("changed.gguf");
    let part = dir.path().join("changed.gguf.part");
    // Seed a stale `.part` file with garbage bytes from an older version.
    std::fs::write(&part, vec![0xFFu8; 40_000]).unwrap();

    let mgr = DownloadManager::with_defaults().unwrap();
    let job = mgr
        .enqueue(DownloadRequest {
            repo_id: "Qwen/Qwen2.5-7B-Instruct-GGUF".to_string(),
            rfilename: "changed.gguf".to_string(),
            revision: Some("main".to_string()),
            destination_dir: dir.path().to_path_buf(),
            expected_size: Some(total_len),
            expected_sha256: Some(expected_hash),
            url_override: Some(format!("{base_url}/files/model.gguf")),
        })
        .await
        .unwrap();

    let completed = wait_for_status(
        &mgr,
        &job.id,
        DownloadStatus::Completed,
        Duration::from_secs(5),
    )
    .await;
    assert_eq!(completed.destination_path, dest);
    assert_eq!(std::fs::read(&dest).unwrap(), payload);
    mgr.shutdown().await;
}

#[tokio::test]
async fn checksum_mismatch_fails_and_cleans_corrupt_part() {
    let payload = vec![42u8; 64 * 1024];
    let state = MockRangeState {
        payload: Arc::new(payload.clone()),
        etag: Arc::new(std::sync::Mutex::new("\"etag-bad\"".to_string())),
        chunk_size: 32 * 1024,
        chunk_delay: Duration::ZERO,
        first_chunk_sent: Arc::new(Notify::new()),
        range_requests: Arc::new(AtomicUsize::new(0)),
        fail_if_range: Arc::new(AtomicBool::new(false)),
    };
    let base_url = start_mock_server(state).await;

    let dir = tempfile::tempdir().unwrap();
    let mgr = DownloadManager::with_defaults().unwrap();
    let job = mgr
        .enqueue(DownloadRequest {
            repo_id: "Qwen/Qwen2.5-7B-Instruct-GGUF".to_string(),
            rfilename: "corrupt.gguf".to_string(),
            revision: Some("main".to_string()),
            destination_dir: dir.path().to_path_buf(),
            expected_size: Some(payload.len() as u64),
            expected_sha256: Some("0".repeat(64)),
            url_override: Some(format!("{base_url}/files/model.gguf")),
        })
        .await
        .unwrap();

    let failed = wait_for_status(
        &mgr,
        &job.id,
        DownloadStatus::Failed,
        Duration::from_secs(5),
    )
    .await;
    assert!(failed.error.as_deref().unwrap_or("").contains("checksum"));
    assert!(!failed.destination_path.exists());
    assert!(!failed.part_path.exists());
    mgr.shutdown().await;
}

#[tokio::test]
async fn cancel_removes_part_and_metadata_files() {
    let payload = vec![7u8; 256 * 1024];
    let state = MockRangeState {
        payload: Arc::new(payload.clone()),
        etag: Arc::new(std::sync::Mutex::new("\"etag-cancel\"".to_string())),
        chunk_size: 16 * 1024,
        chunk_delay: Duration::from_millis(30),
        first_chunk_sent: Arc::new(Notify::new()),
        range_requests: Arc::new(AtomicUsize::new(0)),
        fail_if_range: Arc::new(AtomicBool::new(false)),
    };
    let first_chunk_sent = Arc::clone(&state.first_chunk_sent);
    let base_url = start_mock_server(state).await;

    let dir = tempfile::tempdir().unwrap();
    let mgr = DownloadManager::with_defaults().unwrap();
    let job = mgr
        .enqueue(DownloadRequest {
            repo_id: "Qwen/Qwen2.5-7B-Instruct-GGUF".to_string(),
            rfilename: "cancel-me.gguf".to_string(),
            revision: Some("main".to_string()),
            destination_dir: dir.path().to_path_buf(),
            expected_size: Some(payload.len() as u64),
            expected_sha256: None,
            url_override: Some(format!("{base_url}/files/model.gguf")),
        })
        .await
        .unwrap();

    first_chunk_sent.notified().await;
    let cancelled = mgr.cancel(&job.id).await.unwrap();
    assert_eq!(cancelled.status, DownloadStatus::Cancelled);
    assert!(!cancelled.part_path.exists());
    assert!(!cancelled.destination_path.exists());
    let meta_path = dir.path().join("cancel-me.gguf.part.meta.json");
    assert!(!meta_path.exists());
    mgr.shutdown().await;
}
