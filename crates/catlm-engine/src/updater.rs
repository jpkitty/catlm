use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use catlm_core::{GpuBackend, HardwareProfile};
use flate2::read::GzDecoder;
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::binary::{default_managed_bin_dir, resolve_binary, LLAMA_SERVER_BIN_NAME};
use crate::error::{EngineError, Result};
use crate::types::EngineConfig;

/// Default GitHub Releases API endpoint for official `llama.cpp` prebuilt binaries.
/// Uses the recent releases list (rather than `/releases/latest`) because `ggml-org/llama.cpp`
/// publishes `bNNNN` binary builds as prereleases while `/releases/latest` may lack binaries.
pub const DEFAULT_LLAMA_CPP_RELEASE_URL: &str =
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10";

/// Manifest filename persisted alongside the managed `llama-server` binary.
pub const ENGINE_MANIFEST_FILE: &str = "engine-manifest.json";

/// Minimum interval between progress callback invocations during download.
const PROGRESS_THROTTLE: Duration = Duration::from_millis(120);

/// Target operating system for release asset selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetOs {
    Windows,
    MacOs,
    Linux,
}

impl TargetOs {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Windows => "windows",
            Self::MacOs => "macos",
            Self::Linux => "linux",
        }
    }
}

/// Target CPU architecture for release asset selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetArch {
    X86_64,
    Aarch64,
}

impl TargetArch {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
        }
    }
}

/// Host platform descriptor combining OS and CPU architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformTarget {
    pub os: TargetOs,
    pub arch: TargetArch,
}

impl PlatformTarget {
    /// Returns the compile-time target platform for the running binary.
    pub fn current() -> Self {
        let os = if cfg!(target_os = "windows") {
            TargetOs::Windows
        } else if cfg!(target_os = "macos") {
            TargetOs::MacOs
        } else {
            TargetOs::Linux
        };

        let arch = if cfg!(target_arch = "aarch64") {
            TargetArch::Aarch64
        } else {
            TargetArch::X86_64
        };

        Self { os, arch }
    }

    /// Derives a [`PlatformTarget`] from a [`HardwareProfile`], falling back to [`Self::current()`].
    pub fn from_hardware_profile(profile: &HardwareProfile) -> Self {
        let os = match profile.os.to_ascii_lowercase().as_str() {
            "windows" => TargetOs::Windows,
            "macos" | "darwin" => TargetOs::MacOs,
            "linux" => TargetOs::Linux,
            _ => Self::current().os,
        };
        let arch = match profile.cpu.arch.to_ascii_lowercase().as_str() {
            "aarch64" | "arm64" => TargetArch::Aarch64,
            "x86_64" | "amd64" => TargetArch::X86_64,
            _ => Self::current().arch,
        };
        Self { os, arch }
    }

    pub fn label(self) -> String {
        format!("{}-{}", self.os.as_str(), self.arch.as_str())
    }
}

/// A single downloadable asset in a `llama.cpp` release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAsset {
    pub name: String,
    pub download_url: String,
    pub size_bytes: u64,
    /// Optional lowercase hex SHA-256 checksum (from GitHub release digest or SHA256SUMS).
    pub sha256: Option<String>,
}

/// Selected release metadata for the host platform and optimal compute backend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineReleaseInfo {
    pub tag_name: String,
    pub published_at: Option<String>,
    pub html_url: Option<String>,
    pub asset: ReleaseAsset,
    pub backend: GpuBackend,
}

/// Metadata about the currently installed `llama-server` binary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledEngineInfo {
    pub binary_path: PathBuf,
    pub version: Option<String>,
    pub backend: Option<GpuBackend>,
    /// True if installed into CatLM's managed `<data_local_dir>/bin` directory.
    pub managed: bool,
}

/// Result of comparing the installed engine binary against the latest upstream release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineUpdateStatus {
    pub installed: Option<InstalledEngineInfo>,
    pub latest: Option<EngineReleaseInfo>,
    pub update_available: bool,
    pub recommended_backend: GpuBackend,
}

/// Lifecycle phase emitted during an engine binary download & installation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstallPhase {
    Checking,
    Downloading,
    Verifying,
    Extracting,
    Installed,
    Failed,
}

/// Progress snapshot emitted while installing or updating `llama-server`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineInstallProgress {
    pub phase: InstallPhase,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub version: String,
    pub backend: GpuBackend,
    pub message: Option<String>,
}

/// On-disk manifest written alongside CatLM's managed `llama-server` binary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineManifest {
    pub version: String,
    pub backend: GpuBackend,
    pub asset_name: String,
    pub sha256: String,
    pub installed_files: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum GitHubReleaseResponse {
    Single(GitHubRelease),
    List(Vec<GitHubRelease>),
}

#[derive(Debug, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    published_at: Option<String>,
    #[serde(default)]
    html_url: Option<String>,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

#[derive(Debug, Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
    /// GitHub Releases API digest field (e.g. `"sha256:0123abcd..."`).
    #[serde(default)]
    digest: Option<String>,
}

/// Manages checking, downloading, verifying, and extracting optimal `llama-server` binaries.
#[derive(Debug, Clone)]
pub struct EngineUpdater {
    client: Client,
    release_api_url: String,
    install_dir: PathBuf,
}

impl EngineUpdater {
    /// Creates an updater targeting official `ggml-org/llama.cpp` GitHub releases and
    /// CatLM's default managed binary directory (`<data_local_dir>/bin`).
    pub fn with_defaults() -> Result<Self> {
        Self::with_endpoint(DEFAULT_LLAMA_CPP_RELEASE_URL, default_managed_bin_dir())
    }

    /// Creates an updater with an explicit release API URL and installation directory.
    /// Useful for offline integration tests against a local mock HTTP server.
    pub fn with_endpoint(
        release_api_url: impl Into<String>,
        install_dir: impl Into<PathBuf>,
    ) -> Result<Self> {
        let client = Client::builder()
            .user_agent(format!("CatLM/{}", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(15))
            .build()?;

        Ok(Self {
            client,
            release_api_url: release_api_url.into(),
            install_dir: install_dir.into(),
        })
    }

    /// Returns the managed installation directory.
    pub fn install_dir(&self) -> &Path {
        &self.install_dir
    }

    /// Inspects the currently installed `llama-server` binary (preferring the managed
    /// installation if present, otherwise falling back to `resolve_binary`).
    pub fn installed_info(&self, engine_config: &EngineConfig) -> Option<InstalledEngineInfo> {
        let managed_bin = self.install_dir.join(LLAMA_SERVER_BIN_NAME);
        if managed_bin.is_file() {
            let manifest = read_manifest(&self.install_dir).ok();
            return Some(InstalledEngineInfo {
                binary_path: managed_bin,
                version: manifest.as_ref().map(|m| m.version.clone()),
                backend: manifest.as_ref().map(|m| m.backend),
                managed: true,
            });
        }

        let mut cfg = engine_config.clone();
        if !cfg.extra_search_dirs.iter().any(|d| d == &self.install_dir) {
            cfg.extra_search_dirs.push(self.install_dir.clone());
        }
        resolve_binary(&cfg)
            .ok()
            .map(|binary_path| InstalledEngineInfo {
                binary_path,
                version: None,
                backend: None,
                managed: false,
            })
    }

    /// Queries the release endpoint, selects the best asset for the host hardware/OS,
    /// resolves any companion SHA-256 checksums, and compares against the installed version.
    pub async fn check_update(
        &self,
        hardware: &HardwareProfile,
        engine_config: &EngineConfig,
    ) -> Result<EngineUpdateStatus> {
        let target = PlatformTarget::from_hardware_profile(hardware);
        let recommended = hardware.recommended_backend;
        let installed = self.installed_info(engine_config);

        let resp = self
            .client
            .get(&self.release_api_url)
            .header("Accept", "application/vnd.github+json")
            .send()
            .await?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(EngineError::UpstreamStatus {
                status: status.as_u16(),
                body,
            });
        }

        let releases: Vec<GitHubRelease> = match resp.json::<GitHubReleaseResponse>().await? {
            GitHubReleaseResponse::Single(rel) => vec![rel],
            GitHubReleaseResponse::List(list) => list,
        };

        let prefer_self_contained_vulkan = target.os == TargetOs::Windows
            && recommended == GpuBackend::Cuda
            && !has_local_cuda_runtime();

        let mut matched: Option<(GitHubRelease, Vec<ReleaseAsset>, ReleaseAsset, GpuBackend)> =
            None;
        for gh in releases {
            let assets: Vec<ReleaseAsset> = gh
                .assets
                .iter()
                .map(|a| ReleaseAsset {
                    name: a.name.clone(),
                    download_url: a.browser_download_url.clone(),
                    size_bytes: a.size,
                    sha256: parse_github_digest(a.digest.as_deref()),
                })
                .collect();

            let picked = if prefer_self_contained_vulkan {
                select_best_asset(target, GpuBackend::Vulkan, &assets)
                    .or_else(|| select_best_asset(target, recommended, &assets))
            } else {
                select_best_asset(target, recommended, &assets)
            };

            if let Some((selected, selected_backend)) = picked {
                matched = Some((gh, assets, selected, selected_backend));
                break;
            }
        }

        let (gh, assets, mut selected, selected_backend) =
            matched.ok_or_else(|| EngineError::UpdateAssetNotFound {
                platform: target.label(),
                backend: backend_label(recommended).to_string(),
            })?;

        // If GitHub didn't provide an inline digest, check for a companion SHA256SUMS or .sha256 asset.
        if selected.sha256.is_none() {
            if let Some(checksum_asset) = find_checksum_asset(&assets, &selected.name) {
                match self
                    .fetch_checksum_for_asset(&checksum_asset.download_url, &selected.name)
                    .await
                {
                    Ok(Some(hash)) => {
                        selected.sha256 = Some(hash);
                    }
                    Ok(None) => {
                        debug!(asset = %selected.name, "checksum asset did not contain matching entry");
                    }
                    Err(err) => {
                        warn!(error = %err, "failed to fetch companion checksum file; continuing");
                    }
                }
            }
        }

        let update_available = match &installed {
            None => true,
            Some(inst) => match (&inst.version, inst.backend) {
                (Some(v), Some(b)) => v != &gh.tag_name || b != selected_backend,
                (Some(v), None) => v != &gh.tag_name,
                (None, _) => true,
            },
        };

        let latest = EngineReleaseInfo {
            tag_name: gh.tag_name,
            published_at: gh.published_at,
            html_url: gh.html_url,
            asset: selected,
            backend: selected_backend,
        };

        Ok(EngineUpdateStatus {
            installed,
            latest: Some(latest),
            update_available,
            recommended_backend: recommended,
        })
    }

    async fn fetch_checksum_for_asset(
        &self,
        checksum_url: &str,
        asset_name: &str,
    ) -> Result<Option<String>> {
        let resp = self.client.get(checksum_url).send().await?;
        if !resp.status().is_success() {
            return Ok(None);
        }
        let body = resp.text().await?;
        Ok(parse_sha256_sums(&body, asset_name))
    }

    /// Downloads, verifies (SHA-256 & byte size), extracts, and atomically installs
    /// `llama-server` and its companion shared libraries into `self.install_dir`.
    pub async fn install_release<F>(
        &self,
        release: &EngineReleaseInfo,
        mut on_progress: F,
        cancel: CancellationToken,
    ) -> Result<InstalledEngineInfo>
    where
        F: FnMut(EngineInstallProgress),
    {
        fs::create_dir_all(&self.install_dir)?;

        let staging_root = self.install_dir.join(".staging");
        let run_dir = staging_root.join(format!("install-{}", Uuid::new_v4()));
        fs::create_dir_all(&run_dir)?;

        // RAII guard ensures staging files are always cleaned up on error, cancel, or completion.
        let _cleanup = StagingCleanup {
            path: run_dir.clone(),
        };

        let archive_path = run_dir.join(&release.asset.name);
        let extract_dir = run_dir.join("extracted");
        fs::create_dir_all(&extract_dir)?;

        let total_hint = if release.asset.size_bytes > 0 {
            Some(release.asset.size_bytes)
        } else {
            None
        };

        on_progress(EngineInstallProgress {
            phase: InstallPhase::Downloading,
            downloaded_bytes: 0,
            total_bytes: total_hint,
            version: release.tag_name.clone(),
            backend: release.backend,
            message: Some(format!("Downloading {}", release.asset.name)),
        });

        let resp = tokio::select! {
            _ = cancel.cancelled() => return Err(EngineError::Cancelled),
            res = self.client.get(&release.asset.download_url).send() => res?,
        };

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(EngineError::UpstreamStatus {
                status: status.as_u16(),
                body,
            });
        }

        let total_bytes = resp.content_length().or(total_hint);
        let mut file = tokio::fs::File::create(&archive_path).await?;
        let mut hasher = Sha256::new();
        let mut downloaded: u64 = 0;
        let mut last_emit = Instant::now();
        let mut stream = resp.bytes_stream();

        while let Some(chunk_res) = tokio::select! {
            _ = cancel.cancelled() => return Err(EngineError::Cancelled),
            next = stream.next() => next,
        } {
            let chunk = chunk_res?;
            tokio::io::AsyncWriteExt::write_all(&mut file, &chunk).await?;
            hasher.update(&chunk);
            downloaded = downloaded.saturating_add(chunk.len() as u64);

            if last_emit.elapsed() >= PROGRESS_THROTTLE {
                on_progress(EngineInstallProgress {
                    phase: InstallPhase::Downloading,
                    downloaded_bytes: downloaded,
                    total_bytes,
                    version: release.tag_name.clone(),
                    backend: release.backend,
                    message: None,
                });
                last_emit = Instant::now();
            }
        }

        tokio::io::AsyncWriteExt::flush(&mut file).await?;
        file.sync_data().await?;
        drop(file);

        // Verify SHA-256 checksum
        on_progress(EngineInstallProgress {
            phase: InstallPhase::Verifying,
            downloaded_bytes: downloaded,
            total_bytes: Some(downloaded),
            version: release.tag_name.clone(),
            backend: release.backend,
            message: Some("Verifying SHA-256 checksum".to_string()),
        });

        let actual_sha256 = hex_encode(&hasher.finalize());
        if let Some(expected) = &release.asset.sha256 {
            let expected_norm = expected.trim().to_ascii_lowercase();
            if actual_sha256 != expected_norm {
                return Err(EngineError::ChecksumMismatch {
                    expected: expected_norm,
                    actual: actual_sha256,
                });
            }
        }

        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }

        // Extract archive on blocking pool
        on_progress(EngineInstallProgress {
            phase: InstallPhase::Extracting,
            downloaded_bytes: downloaded,
            total_bytes: Some(downloaded),
            version: release.tag_name.clone(),
            backend: release.backend,
            message: Some(format!("Extracting {}", release.asset.name)),
        });

        let archive_for_extract = archive_path.clone();
        let extract_for_blocking = extract_dir.clone();
        let install_dir_for_blocking = self.install_dir.clone();
        let version_for_manifest = release.tag_name.clone();
        let asset_name_for_manifest = release.asset.name.clone();
        let backend_for_manifest = release.backend;
        let sha_for_manifest = actual_sha256.clone();

        let installed_bin = tokio::task::spawn_blocking(move || -> Result<PathBuf> {
            extract_archive(&archive_for_extract, &extract_for_blocking)?;
            promote_runtime_files(
                &extract_for_blocking,
                &install_dir_for_blocking,
                &version_for_manifest,
                backend_for_manifest,
                &asset_name_for_manifest,
                &sha_for_manifest,
            )
        })
        .await
        .map_err(|err| EngineError::ArchiveExtract(format!("extraction task panicked: {err}")))??;

        // Clean up empty `.staging` root if no other runs exist
        let _ = fs::remove_dir(&staging_root);

        info!(
            binary = %installed_bin.display(),
            version = %release.tag_name,
            backend = ?release.backend,
            "installed llama-server binary"
        );

        on_progress(EngineInstallProgress {
            phase: InstallPhase::Installed,
            downloaded_bytes: downloaded,
            total_bytes: Some(downloaded),
            version: release.tag_name.clone(),
            backend: release.backend,
            message: Some(format!("Installed {}", release.tag_name)),
        });

        Ok(InstalledEngineInfo {
            binary_path: installed_bin,
            version: Some(release.tag_name.clone()),
            backend: Some(release.backend),
            managed: true,
        })
    }
}

/// Returns true if a local CUDA Toolkit runtime is detected on Windows.
/// Without it, Windows `llama-*-win-cuda-*.zip` archives require a separate ~400 MB `cudart`
/// redistribution pack, whereas `win-vulkan-x64.zip` is ~40 MB and self-contained on NVIDIA/AMD/Intel GPUs.
fn has_local_cuda_runtime() -> bool {
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        let bin_dir = PathBuf::from(cuda_path).join("bin");
        if bin_dir.is_dir() {
            return true;
        }
    }
    false
}

/// Selects the optimal `llama.cpp` prebuilt archive for `(target, preferred_backend)`.
///
/// Falls back gracefully from GPU backends (e.g., CUDA → Vulkan → CPU) if the release
/// does not publish an exact GPU archive for this platform.
pub fn select_best_asset(
    target: PlatformTarget,
    preferred_backend: GpuBackend,
    assets: &[ReleaseAsset],
) -> Option<(ReleaseAsset, GpuBackend)> {
    let candidates: Vec<&ReleaseAsset> = assets
        .iter()
        .filter(|a| is_binary_archive_candidate(&a.name))
        .collect();

    let patterns: Vec<(&[&str], GpuBackend)> = match (target.os, target.arch, preferred_backend) {
        // macOS Apple Silicon: Metal is built into the arm64 binary
        (TargetOs::MacOs, TargetArch::Aarch64, _) => vec![
            (&["macos-arm64"][..], GpuBackend::Metal),
            (&["darwin-arm64"][..], GpuBackend::Metal),
        ],
        // macOS Intel
        (TargetOs::MacOs, TargetArch::X86_64, _) => vec![
            (&["macos-x64"][..], GpuBackend::CpuOnly),
            (&["darwin-x64"][..], GpuBackend::CpuOnly),
        ],

        // Windows x86_64
        (TargetOs::Windows, TargetArch::X86_64, GpuBackend::Cuda) => vec![
            (&["win-cuda-cu12.4", "x64"][..], GpuBackend::Cuda),
            (&["win-cuda-cu12", "x64"][..], GpuBackend::Cuda),
            (&["win-cuda", "x64"][..], GpuBackend::Cuda),
            (&["win-vulkan-x64"][..], GpuBackend::Vulkan),
            (&["win-cpu-x64"][..], GpuBackend::CpuOnly),
            (&["win-avx2-x64"][..], GpuBackend::CpuOnly),
        ],
        (TargetOs::Windows, TargetArch::X86_64, GpuBackend::Vulkan) => vec![
            (&["win-vulkan-x64"][..], GpuBackend::Vulkan),
            (&["win-cpu-x64"][..], GpuBackend::CpuOnly),
            (&["win-avx2-x64"][..], GpuBackend::CpuOnly),
        ],
        (TargetOs::Windows, TargetArch::X86_64, _) => vec![
            (&["win-cpu-x64"][..], GpuBackend::CpuOnly),
            (&["win-avx2-x64"][..], GpuBackend::CpuOnly),
            (&["win-openblas-x64"][..], GpuBackend::CpuOnly),
            (&["win-vulkan-x64"][..], GpuBackend::Vulkan),
        ],
        // Windows ARM64
        (TargetOs::Windows, TargetArch::Aarch64, _) => vec![
            (&["win-cpu-arm64"][..], GpuBackend::CpuOnly),
            (&["win-arm64"][..], GpuBackend::CpuOnly),
        ],

        // Linux x86_64
        (TargetOs::Linux, TargetArch::X86_64, GpuBackend::Cuda) => vec![
            (&["ubuntu-cuda", "x64"][..], GpuBackend::Cuda),
            (&["linux-cuda", "x64"][..], GpuBackend::Cuda),
            (&["ubuntu-vulkan-x64"][..], GpuBackend::Vulkan),
            (&["linux-vulkan-x64"][..], GpuBackend::Vulkan),
            (&["ubuntu-x64"][..], GpuBackend::CpuOnly),
            (&["linux-x64"][..], GpuBackend::CpuOnly),
        ],
        (TargetOs::Linux, TargetArch::X86_64, GpuBackend::Vulkan) => vec![
            (&["ubuntu-vulkan-x64"][..], GpuBackend::Vulkan),
            (&["linux-vulkan-x64"][..], GpuBackend::Vulkan),
            (&["ubuntu-x64"][..], GpuBackend::CpuOnly),
            (&["linux-x64"][..], GpuBackend::CpuOnly),
        ],
        (TargetOs::Linux, TargetArch::X86_64, _) => vec![
            (&["ubuntu-x64"][..], GpuBackend::CpuOnly),
            (&["linux-x64"][..], GpuBackend::CpuOnly),
            (&["ubuntu-vulkan-x64"][..], GpuBackend::Vulkan),
        ],
        // Linux ARM64
        (TargetOs::Linux, TargetArch::Aarch64, _) => vec![
            (&["ubuntu-arm64"][..], GpuBackend::CpuOnly),
            (&["linux-arm64"][..], GpuBackend::CpuOnly),
        ],
    };

    for (required_tokens, resolved_backend) in patterns {
        if let Some(found) = candidates.iter().find(|asset| {
            let lower = asset.name.to_ascii_lowercase();
            required_tokens.iter().all(|tok| lower.contains(tok))
        }) {
            return Some(((*found).clone(), resolved_backend));
        }
    }

    None
}

fn is_binary_archive_candidate(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let is_archive =
        lower.ends_with(".zip") || lower.ends_with(".tar.gz") || lower.ends_with(".tgz");
    if !is_archive {
        return false;
    }
    // Exclude CUDA runtime redistribution packs, Apple xcframeworks, debug symbols, and source tarballs.
    let excluded = [
        "cudart-",
        "xcframework",
        "symbols",
        "source",
        "sha256",
        ".sig",
        ".asc",
        "sycl",
        "rocm",
        "hip-",
        "rpc-",
    ];
    !excluded.iter().any(|bad| lower.contains(bad))
}

fn find_checksum_asset<'a>(
    assets: &'a [ReleaseAsset],
    target_asset_name: &str,
) -> Option<&'a ReleaseAsset> {
    let exact_sha = format!("{}.sha256", target_asset_name.to_ascii_lowercase());
    if let Some(exact) = assets
        .iter()
        .find(|a| a.name.to_ascii_lowercase() == exact_sha)
    {
        return Some(exact);
    }
    assets.iter().find(|a| {
        let lower = a.name.to_ascii_lowercase();
        lower == "sha256sums"
            || lower == "sha256sums.txt"
            || lower.contains("sha256") && lower.ends_with(".txt")
    })
}

/// Parses a GitHub API `digest` field such as `"sha256:<64-hex>"`.
pub fn parse_github_digest(digest: Option<&str>) -> Option<String> {
    let raw = digest?.trim();
    let hex = raw.strip_prefix("sha256:").unwrap_or(raw).trim();
    if is_valid_sha256_hex(hex) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

/// Parses a standard `SHA256SUMS` or `<asset>.sha256` file and returns the hex digest for `asset_name`.
pub fn parse_sha256_sums(body: &str, asset_name: &str) -> Option<String> {
    let target_lower = asset_name.to_ascii_lowercase();
    let mut single_bare_hash: Option<String> = None;
    let mut non_empty_lines = 0usize;

    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        non_empty_lines += 1;
        let mut parts = trimmed.split_whitespace();
        let hash = match parts.next() {
            Some(h) if is_valid_sha256_hex(h) => h.to_ascii_lowercase(),
            _ => continue,
        };

        if let Some(file_token) = parts.next() {
            let cleaned = file_token
                .trim_start_matches('*')
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(file_token)
                .to_ascii_lowercase();
            if cleaned == target_lower {
                return Some(hash);
            }
        } else {
            single_bare_hash = Some(hash);
        }
    }

    if non_empty_lines == 1 {
        return single_bare_hash;
    }

    None
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn hex_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

fn backend_label(backend: GpuBackend) -> &'static str {
    match backend {
        GpuBackend::Metal => "metal",
        GpuBackend::Cuda => "cuda",
        GpuBackend::Vulkan => "vulkan",
        GpuBackend::CpuOnly => "cpu",
    }
}

/// Validates that an archive entry path does not escape the destination directory (Zip Slip).
pub fn sanitize_archive_path(entry_path: &Path) -> Result<PathBuf> {
    let mut clean = PathBuf::new();
    for component in entry_path.components() {
        match component {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(EngineError::UnsafeArchivePath(
                    entry_path.display().to_string(),
                ));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(EngineError::UnsafeArchivePath(
            entry_path.display().to_string(),
        ));
    }
    Ok(clean)
}

/// Extracts a `.zip` or `.tar.gz`/`.tgz` archive safely into `dest_dir`.
pub fn extract_archive(archive_path: &Path, dest_dir: &Path) -> Result<()> {
    let name = archive_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

    if name.ends_with(".zip") {
        extract_zip(archive_path, dest_dir)
    } else if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        extract_tar_gz(archive_path, dest_dir)
    } else {
        Err(EngineError::ArchiveExtract(format!(
            "unsupported archive format: {name}"
        )))
    }
}

fn extract_zip(archive_path: &Path, dest_dir: &Path) -> Result<()> {
    let file = File::open(archive_path)?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|err| EngineError::ArchiveExtract(format!("invalid zip archive: {err}")))?;

    for idx in 0..archive.len() {
        let mut entry = archive
            .by_index(idx)
            .map_err(|err| EngineError::ArchiveExtract(format!("zip entry error: {err}")))?;

        let raw_name = entry.name().to_string();
        if raw_name.ends_with('/') || raw_name.ends_with('\\') {
            continue;
        }
        let rel = sanitize_archive_path(Path::new(&raw_name))?;
        let out_path = dest_dir.join(rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut out_file = File::create(&out_path)?;
        io::copy(&mut entry, &mut out_file)?;
        out_file.sync_data()?;
    }

    Ok(())
}

fn extract_tar_gz(archive_path: &Path, dest_dir: &Path) -> Result<()> {
    let file = File::open(archive_path)?;
    let gz = GzDecoder::new(file);
    let mut archive = tar::Archive::new(gz);

    let entries = archive
        .entries()
        .map_err(|err| EngineError::ArchiveExtract(format!("invalid tar.gz archive: {err}")))?;

    for entry_res in entries {
        let mut entry = entry_res
            .map_err(|err| EngineError::ArchiveExtract(format!("tar entry error: {err}")))?;

        let entry_type = entry.header().entry_type();
        if entry_type.is_dir() {
            continue;
        }
        if !entry_type.is_file() {
            // Skip symlinks/hardlinks/special devices for safety.
            continue;
        }

        let raw_path = entry
            .path()
            .map_err(|err| EngineError::ArchiveExtract(format!("invalid tar path: {err}")))?
            .into_owned();
        let rel = sanitize_archive_path(&raw_path)?;
        let out_path = dest_dir.join(rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut out_file = File::create(&out_path)?;
        io::copy(&mut entry, &mut out_file)?;
        out_file.sync_data()?;
    }

    Ok(())
}

/// Locates `llama-server[.exe]` and co-located shared libraries in `extract_dir` and promotes
/// them into `install_dir`, then writes `engine-manifest.json` atomically.
fn promote_runtime_files(
    extract_dir: &Path,
    install_dir: &Path,
    version: &str,
    backend: GpuBackend,
    asset_name: &str,
    sha256: &str,
) -> Result<PathBuf> {
    let server_src = find_file_recursive(extract_dir, LLAMA_SERVER_BIN_NAME).ok_or_else(|| {
        EngineError::ArchiveExtract(format!(
            "extracted archive did not contain {LLAMA_SERVER_BIN_NAME}"
        ))
    })?;

    let source_dir = server_src.parent().unwrap_or(extract_dir);
    let mut installed_files = Vec::new();

    for entry in fs::read_dir(source_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };

        if !should_install_runtime_file(file_name) {
            continue;
        }

        let dest = install_dir.join(file_name);
        replace_file_safely(&path, &dest)?;

        #[cfg(unix)]
        if file_name == LLAMA_SERVER_BIN_NAME {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dest, fs::Permissions::from_mode(0o755))?;
        }

        installed_files.push(file_name.to_string());
    }

    installed_files.sort();

    let manifest = EngineManifest {
        version: version.to_string(),
        backend,
        asset_name: asset_name.to_string(),
        sha256: sha256.to_string(),
        installed_files,
    };
    write_manifest_atomic(install_dir, &manifest)?;

    Ok(install_dir.join(LLAMA_SERVER_BIN_NAME))
}

fn should_install_runtime_file(file_name: &str) -> bool {
    if file_name == LLAMA_SERVER_BIN_NAME {
        return true;
    }
    let lower = file_name.to_ascii_lowercase();
    lower.ends_with(".dll")
        || lower.ends_with(".dylib")
        || lower.ends_with(".metallib")
        || lower.ends_with(".so")
        || lower.contains(".so.")
}

fn find_file_recursive(root: &Path, target_name: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(root).ok()?;
    let mut subdirs = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            if path.file_name().and_then(|n| n.to_str()) == Some(target_name) {
                return Some(path);
            }
        } else if path.is_dir() {
            subdirs.push(path);
        }
    }

    for dir in subdirs {
        if let Some(found) = find_file_recursive(&dir, target_name) {
            return Some(found);
        }
    }

    None
}

fn replace_file_safely(src: &Path, dest: &Path) -> Result<()> {
    match fs::rename(src, dest) {
        Ok(()) => Ok(()),
        #[cfg(windows)]
        Err(err)
            if err.kind() == io::ErrorKind::AlreadyExists
                || err.kind() == io::ErrorKind::PermissionDenied =>
        {
            if dest.exists() {
                if let Err(rm_err) = fs::remove_file(dest) {
                    if rm_err.kind() == io::ErrorKind::PermissionDenied {
                        return Err(EngineError::EngineBusy);
                    }
                    return Err(rm_err.into());
                }
            }
            fs::rename(src, dest)?;
            Ok(())
        }
        Err(_) => {
            // Cross-device rename fallback: copy to sibling temp file and rename.
            let tmp = dest.with_extension("catlm-tmp");
            {
                let mut reader = File::open(src)?;
                let mut writer = File::create(&tmp)?;
                let mut buf = [0u8; 64 * 1024];
                loop {
                    let n = reader.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    writer.write_all(&buf[..n])?;
                }
                writer.sync_data()?;
            }
            #[cfg(windows)]
            if dest.exists() {
                let _ = fs::remove_file(dest);
            }
            fs::rename(&tmp, dest)?;
            let _ = fs::remove_file(src);
            Ok(())
        }
    }
}

fn read_manifest(install_dir: &Path) -> Result<EngineManifest> {
    let path = install_dir.join(ENGINE_MANIFEST_FILE);
    let raw = fs::read_to_string(&path)?;
    serde_json::from_str(&raw)
        .map_err(|err| EngineError::ArchiveExtract(format!("invalid engine manifest: {err}")))
}

fn write_manifest_atomic(install_dir: &Path, manifest: &EngineManifest) -> Result<()> {
    let path = install_dir.join(ENGINE_MANIFEST_FILE);
    let tmp = install_dir.join(format!(".{ENGINE_MANIFEST_FILE}.tmp"));
    let payload = serde_json::to_string_pretty(manifest)
        .map_err(|err| EngineError::ArchiveExtract(format!("manifest serialize error: {err}")))?;
    {
        let mut f = File::create(&tmp)?;
        f.write_all(payload.as_bytes())?;
        f.write_all(b"\n")?;
        f.sync_all()?;
    }
    replace_file_safely(&tmp, &path)
}

struct StagingCleanup {
    path: PathBuf,
}

impl Drop for StagingCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_release_assets() -> Vec<ReleaseAsset> {
        let names = [
            "cudart-llama-bin-win-cuda-cu12.4-x64.zip",
            "llama-b5000-bin-win-cuda-cu12.4-x64.zip",
            "llama-b5000-bin-win-vulkan-x64.zip",
            "llama-b5000-bin-win-cpu-x64.zip",
            "llama-b5000-bin-win-cpu-arm64.zip",
            "llama-b5000-bin-macos-arm64.zip",
            "llama-b5000-bin-macos-x64.zip",
            "llama-b5000-bin-ubuntu-x64.zip",
            "llama-b5000-bin-ubuntu-vulkan-x64.zip",
            "llama-b5000-xcframework.zip",
            "SHA256SUMS",
        ];
        names
            .into_iter()
            .map(|name| ReleaseAsset {
                name: name.to_string(),
                download_url: format!("https://example.invalid/{name}"),
                size_bytes: 1024,
                sha256: None,
            })
            .collect()
    }

    #[test]
    fn select_best_asset_picks_optimal_backend_per_platform() {
        let assets = sample_release_assets();

        // Windows x64 + CUDA -> skips cudart-* and selects llama-b5000-bin-win-cuda-cu12.4-x64.zip
        let (asset, backend) = select_best_asset(
            PlatformTarget {
                os: TargetOs::Windows,
                arch: TargetArch::X86_64,
            },
            GpuBackend::Cuda,
            &assets,
        )
        .unwrap();
        assert_eq!(asset.name, "llama-b5000-bin-win-cuda-cu12.4-x64.zip");
        assert_eq!(backend, GpuBackend::Cuda);

        // Windows x64 + Vulkan
        let (asset, backend) = select_best_asset(
            PlatformTarget {
                os: TargetOs::Windows,
                arch: TargetArch::X86_64,
            },
            GpuBackend::Vulkan,
            &assets,
        )
        .unwrap();
        assert_eq!(asset.name, "llama-b5000-bin-win-vulkan-x64.zip");
        assert_eq!(backend, GpuBackend::Vulkan);

        // Windows x64 + CPU
        let (asset, backend) = select_best_asset(
            PlatformTarget {
                os: TargetOs::Windows,
                arch: TargetArch::X86_64,
            },
            GpuBackend::CpuOnly,
            &assets,
        )
        .unwrap();
        assert_eq!(asset.name, "llama-b5000-bin-win-cpu-x64.zip");
        assert_eq!(backend, GpuBackend::CpuOnly);

        // macOS Apple Silicon -> Metal
        let (asset, backend) = select_best_asset(
            PlatformTarget {
                os: TargetOs::MacOs,
                arch: TargetArch::Aarch64,
            },
            GpuBackend::Metal,
            &assets,
        )
        .unwrap();
        assert_eq!(asset.name, "llama-b5000-bin-macos-arm64.zip");
        assert_eq!(backend, GpuBackend::Metal);

        // Linux x64 + CUDA falls back cleanly to Vulkan when no ubuntu-cuda asset exists
        let (asset, backend) = select_best_asset(
            PlatformTarget {
                os: TargetOs::Linux,
                arch: TargetArch::X86_64,
            },
            GpuBackend::Cuda,
            &assets,
        )
        .unwrap();
        assert_eq!(asset.name, "llama-b5000-bin-ubuntu-vulkan-x64.zip");
        assert_eq!(backend, GpuBackend::Vulkan);
    }

    #[test]
    fn parse_sha256_sums_matches_exact_filename() {
        let hash_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let hash_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let body = format!(
            "# comment\n{hash_a}  llama-b5000-bin-win-cpu-x64.zip\n{hash_b} *dist/llama-b5000-bin-win-vulkan-x64.zip\n"
        );
        assert_eq!(
            parse_sha256_sums(&body, "llama-b5000-bin-win-cpu-x64.zip").as_deref(),
            Some(hash_a)
        );
        assert_eq!(
            parse_sha256_sums(&body, "llama-b5000-bin-win-vulkan-x64.zip").as_deref(),
            Some(hash_b)
        );
        assert_eq!(parse_sha256_sums(&body, "nonexistent.zip"), None);
    }

    #[test]
    fn sanitize_archive_path_blocks_zip_slip() {
        assert!(sanitize_archive_path(Path::new("../evil.dll")).is_err());
        assert!(sanitize_archive_path(Path::new("bin/../../evil.exe")).is_err());
        assert!(sanitize_archive_path(Path::new("/etc/passwd")).is_err());
        assert_eq!(
            sanitize_archive_path(Path::new("./bin/llama-server")).unwrap(),
            PathBuf::from("bin/llama-server")
        );
    }
}
