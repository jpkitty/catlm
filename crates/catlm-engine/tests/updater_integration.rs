use std::io::Write;
use std::sync::Arc;

use axum::extract::State;
use axum::routing::get;
use axum::{Json, Router};
use catlm_core::{CpuInfo, GpuBackend, HardwareProfile, MemoryInfo};
use catlm_engine::{
    EngineConfig, EngineError, EngineUpdater, InstallPhase, LLAMA_SERVER_BIN_NAME,
    ENGINE_MANIFEST_FILE,
};
use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

#[derive(Clone)]
struct MockReleaseState {
    base_url: String,
    tag_name: String,
    asset_name: String,
    archive_bytes: Arc<Vec<u8>>,
    sha256_sums_body: String,
    inline_digest: Option<String>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn build_zip_archive(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let mut writer = zip::ZipWriter::new(&mut cursor);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for (name, data) in files {
            writer.start_file(*name, opts).unwrap();
            writer.write_all(data).unwrap();
        }
        writer.finish().unwrap();
    }
    cursor.into_inner()
}

fn build_tar_gz_archive(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    {
        let mut builder = tar::Builder::new(&mut gz);
        for (name, data) in files {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            builder.append_data(&mut header, *name, *data).unwrap();
        }
        builder.finish().unwrap();
    }
    gz.finish().unwrap()
}

fn mock_hardware(os: &str, arch: &str, backend: GpuBackend) -> HardwareProfile {
    HardwareProfile {
        os: os.to_string(),
        cpu: CpuInfo {
            brand: "Test CPU".to_string(),
            arch: arch.to_string(),
            physical_cores: 8,
            logical_cores: 16,
            recommended_threads: 8,
        },
        memory: MemoryInfo {
            total_ram_bytes: 32 * 1024 * 1024 * 1024,
            available_ram_bytes: 24 * 1024 * 1024 * 1024,
            unified_memory: os == "macos" && arch == "aarch64",
        },
        gpus: Vec::new(),
        primary_gpu_index: None,
        recommended_backend: backend,
        effective_vram_bytes: 12 * 1024 * 1024 * 1024,
        effective_ram_bytes: 24 * 1024 * 1024 * 1024,
    }
}

async fn start_mock_server(state: MockReleaseState) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let mut state = state;
    state.base_url = base_url.clone();

    let app = Router::new()
        .route(
            "/releases/latest",
            get(|State(st): State<MockReleaseState>| async move {
                Json(json!({
                    "tag_name": st.tag_name,
                    "published_at": "2026-12-01T00:00:00Z",
                    "html_url": format!("{}/releases/tag/{}", st.base_url, st.tag_name),
                    "assets": [
                        {
                            "name": st.asset_name,
                            "browser_download_url": format!("{}/download/archive", st.base_url),
                            "size": st.archive_bytes.len(),
                            "digest": st.inline_digest,
                        },
                        {
                            "name": "SHA256SUMS",
                            "browser_download_url": format!("{}/download/SHA256SUMS", st.base_url),
                            "size": st.sha256_sums_body.len(),
                        }
                    ]
                }))
            }),
        )
        .route(
            "/download/archive",
            get(|State(st): State<MockReleaseState>| async move { (*st.archive_bytes).clone() }),
        )
        .route(
            "/download/SHA256SUMS",
            get(|State(st): State<MockReleaseState>| async move { st.sha256_sums_body.clone() }),
        )
        .with_state(state);

    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    base_url
}

#[tokio::test]
async fn updater_downloads_verifies_and_installs_zip_with_shared_libs() {
    let bin_entry = format!("build/bin/{LLAMA_SERVER_BIN_NAME}");
    let archive_bytes = build_zip_archive(&[
        (&bin_entry, b"fake-llama-server-binary-v1"),
        ("build/bin/ggml-vulkan.dll", b"fake-vulkan-dll"),
        ("build/bin/README.txt", b"ignored-doc"),
    ]);
    let digest = sha256_hex(&archive_bytes);
    let asset_name = "llama-b5100-bin-win-vulkan-x64.zip".to_string();

    let base_url = start_mock_server(MockReleaseState {
        base_url: String::new(),
        tag_name: "b5100".to_string(),
        asset_name: asset_name.clone(),
        archive_bytes: Arc::new(archive_bytes),
        sha256_sums_body: format!("{digest}  {asset_name}\n"),
        inline_digest: None,
    })
    .await;

    let temp_dir = tempfile::tempdir().unwrap();
    let install_dir = temp_dir.path().join("bin");
    let updater =
        EngineUpdater::with_endpoint(format!("{base_url}/releases/latest"), &install_dir).unwrap();
    let hw = mock_hardware("windows", "x86_64", GpuBackend::Vulkan);
    let cfg = EngineConfig::default();

    let status = updater.check_update(&hw, &cfg).await.unwrap();
    assert!(status.update_available);
    let release = status.latest.expect("latest release");
    assert_eq!(release.tag_name, "b5100");
    assert_eq!(release.backend, GpuBackend::Vulkan);
    assert_eq!(release.asset.sha256.as_deref(), Some(digest.as_str()));

    let mut phases = Vec::new();
    let installed = updater
        .install_release(
            &release,
            |p| phases.push(p.phase),
            CancellationToken::new(),
        )
        .await
        .unwrap();

    assert!(installed.managed);
    assert_eq!(installed.version.as_deref(), Some("b5100"));
    assert_eq!(installed.backend, Some(GpuBackend::Vulkan));
    assert!(installed.binary_path.is_file());
    assert_eq!(
        std::fs::read(&installed.binary_path).unwrap(),
        b"fake-llama-server-binary-v1"
    );
    // Co-located shared library was promoted; non-runtime README.txt was not.
    assert!(install_dir.join("ggml-vulkan.dll").is_file());
    assert!(!install_dir.join("README.txt").exists());
    assert!(install_dir.join(ENGINE_MANIFEST_FILE).is_file());
    assert!(phases.contains(&InstallPhase::Downloading));
    assert!(phases.contains(&InstallPhase::Verifying));
    assert!(phases.contains(&InstallPhase::Extracting));
    assert_eq!(phases.last(), Some(&InstallPhase::Installed));

    // Re-checking update now sees installed == latest.
    let status_after = updater.check_update(&hw, &cfg).await.unwrap();
    assert!(!status_after.update_available);
    assert_eq!(
        status_after.installed.as_ref().and_then(|i| i.version.as_deref()),
        Some("b5100")
    );
}

#[tokio::test]
async fn updater_extracts_tar_gz_and_rejects_checksum_mismatch() {
    let bin_entry = format!("llama-b5200/{LLAMA_SERVER_BIN_NAME}");
    let archive_bytes = build_tar_gz_archive(&[
        (&bin_entry, b"fake-tar-server-binary"),
        ("llama-b5200/libllama.so.0", b"fake-so"),
    ]);
    let valid_digest = sha256_hex(&archive_bytes);
    let asset_name = "llama-b5200-bin-ubuntu-x64.tar.gz".to_string();

    let base_url = start_mock_server(MockReleaseState {
        base_url: String::new(),
        tag_name: "b5200".to_string(),
        asset_name: asset_name.clone(),
        archive_bytes: Arc::new(archive_bytes),
        sha256_sums_body: String::new(),
        inline_digest: Some(format!("sha256:{valid_digest}")),
    })
    .await;

    let temp_dir = tempfile::tempdir().unwrap();
    let install_dir = temp_dir.path().join("bin");
    let updater =
        EngineUpdater::with_endpoint(format!("{base_url}/releases/latest"), &install_dir).unwrap();
    let hw = mock_hardware("linux", "x86_64", GpuBackend::CpuOnly);
    let cfg = EngineConfig::default();

    let status = updater.check_update(&hw, &cfg).await.unwrap();
    let mut bad_release = status.latest.clone().unwrap();
    bad_release.asset.sha256 =
        Some("0000000000000000000000000000000000000000000000000000000000000000".to_string());

    let err = updater
        .install_release(&bad_release, |_| {}, CancellationToken::new())
        .await
        .unwrap_err();
    assert!(matches!(err, EngineError::ChecksumMismatch { .. }));
    assert!(!install_dir.join(LLAMA_SERVER_BIN_NAME).exists());

    // Valid digest succeeds
    let ok_release = status.latest.unwrap();
    let installed = updater
        .install_release(&ok_release, |_| {}, CancellationToken::new())
        .await
        .unwrap();
    assert!(installed.binary_path.is_file());
    assert!(install_dir.join("libllama.so.0").is_file());
}

#[tokio::test]
async fn updater_blocks_zip_slip_archives() {
    let evil_zip = build_zip_archive(&[("../escaped.exe", b"pwned")]);
    let digest = sha256_hex(&evil_zip);
    let asset_name = "llama-b5300-bin-win-cpu-x64.zip".to_string();

    let base_url = start_mock_server(MockReleaseState {
        base_url: String::new(),
        tag_name: "b5300".to_string(),
        asset_name: asset_name.clone(),
        archive_bytes: Arc::new(evil_zip),
        sha256_sums_body: String::new(),
        inline_digest: Some(format!("sha256:{digest}")),
    })
    .await;

    let temp_dir = tempfile::tempdir().unwrap();
    let install_dir = temp_dir.path().join("bin");
    let updater =
        EngineUpdater::with_endpoint(format!("{base_url}/releases/latest"), &install_dir).unwrap();
    let hw = mock_hardware("windows", "x86_64", GpuBackend::CpuOnly);
    let status = updater
        .check_update(&hw, &EngineConfig::default())
        .await
        .unwrap();

    let err = updater
        .install_release(&status.latest.unwrap(), |_| {}, CancellationToken::new())
        .await
        .unwrap_err();
    assert!(matches!(err, EngineError::UnsafeArchivePath(_)));
    assert!(!temp_dir.path().join("escaped.exe").exists());
}
