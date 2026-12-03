use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

use crate::error::{CatLmError, Result};

/// Current configuration schema version.
pub const CONFIG_SCHEMA_VERSION: u32 = 1;

/// Default OpenAI-compatible gateway port.
pub const DEFAULT_API_PORT: u16 = 1234;

/// Default OpenAI-compatible gateway bind host (loopback-only for security).
pub const DEFAULT_API_HOST: &str = "127.0.0.1";

/// Minimum allowed context length for inference defaults.
pub const MIN_CONTEXT_LENGTH: u32 = 256;

/// Maximum allowed context length for inference defaults.
pub const MAX_CONTEXT_LENGTH: u32 = 1_048_576;

/// Minimum allowed batch size.
pub const MIN_BATCH_SIZE: u32 = 16;

/// Maximum allowed batch size.
pub const MAX_BATCH_SIZE: u32 = 16_384;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Top-level persistent CatLM application configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// Schema version for forward-compatible config migrations.
    pub schema_version: u32,
    /// Directory where local `.gguf` models are stored and scanned.
    pub models_dir: PathBuf,
    /// Local OpenAI-compatible HTTP API gateway settings.
    pub api: ApiConfig,
    /// Default `llama-server` inference and offload parameters.
    pub inference: InferenceDefaults,
    /// Desktop UI and tray behavior preferences.
    pub ui: UiPreferences,
}

/// Local OpenAI-compatible HTTP gateway configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ApiConfig {
    /// Interface to bind the Axum gateway to (defaults to `127.0.0.1`).
    pub host: String,
    /// TCP port to listen on (defaults to `1234`).
    pub port: u16,
    /// Whether to start the local OpenAI-compatible HTTP server on launch.
    pub enabled: bool,
    /// CORS allowed origins for local tooling/web clients.
    pub cors_allowed_origins: Vec<String>,
}

/// Strategy for GPU layer offloading (`-ngl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", content = "layers", rename_all = "snake_case")]
pub enum GpuLayerMode {
    /// Automatically compute optimal GPU layers from hardware probe & model fit.
    #[default]
    Auto,
    /// Offload all layers to GPU (`-ngl 999`).
    All,
    /// Force CPU-only inference (`-ngl 0`).
    CpuOnly,
    /// Offload an exact number of transformer layers to GPU.
    Exact(u32),
}

/// KV cache quantization format (`-ctk` / `-ctv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheType {
    /// 16-bit floating point (2 bytes per element).
    #[default]
    F16,
    /// 8-bit quantized KV cache (~1 byte per element).
    Q8_0,
    /// 4-bit quantized KV cache (~0.5 bytes per element).
    Q4_0,
}

impl KvCacheType {
    /// Approximate bytes per KV cache scalar element (numerator / denominator
    /// avoided via `bytes_for_elements` for exact integer math).
    pub fn bytes_for_elements(self, elements: u64) -> u64 {
        match self {
            Self::F16 => elements.saturating_mul(2),
            Self::Q8_0 => elements,
            Self::Q4_0 => elements.div_ceil(2),
        }
    }
}

/// Default inference engine parameters passed to `llama-server`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct InferenceDefaults {
    /// GPU layer offload strategy.
    pub gpu_layers: GpuLayerMode,
    /// Default context window size (`-c`).
    pub context_length: u32,
    /// CPU thread count (`-t`). `None` uses hardware-recommended physical cores.
    pub threads: Option<u32>,
    /// Prompt evaluation batch size (`-b`).
    pub batch_size: u32,
    /// Enable Flash Attention (`-fa`) where supported.
    pub flash_attention: bool,
    /// Lock model weights in RAM (`--mlock`).
    pub mlock: bool,
    /// KV cache quantization format.
    pub kv_cache_type: KvCacheType,
}

/// Desktop theme preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    #[default]
    System,
    CalicoLight,
    MidnightPantherDark,
}

/// Desktop UI and "Cat Nap" tray preferences.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiPreferences {
    /// Active visual palette.
    pub theme: ThemeMode,
    /// Destroy WebView on window close while keeping tray + engine + API alive.
    pub minimize_to_tray: bool,
}

impl Default for ApiConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_API_HOST.to_string(),
            port: DEFAULT_API_PORT,
            enabled: true,
            cors_allowed_origins: vec!["*".to_string()],
        }
    }
}

impl Default for InferenceDefaults {
    fn default() -> Self {
        Self {
            gpu_layers: GpuLayerMode::Auto,
            context_length: 4096,
            threads: None,
            batch_size: 512,
            flash_attention: true,
            mlock: false,
            kv_cache_type: KvCacheType::F16,
        }
    }
}

impl Default for UiPreferences {
    fn default() -> Self {
        Self {
            theme: ThemeMode::System,
            minimize_to_tray: true,
        }
    }
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            schema_version: CONFIG_SCHEMA_VERSION,
            models_dir: default_models_dir(),
            api: ApiConfig::default(),
            inference: InferenceDefaults::default(),
            ui: UiPreferences::default(),
        }
    }
}

/// Returns the platform-appropriate default directory for CatLM configuration files.
pub fn default_config_path() -> PathBuf {
    if let Some(dirs) = ProjectDirs::from("ai", "catlm", "CatLM") {
        dirs.config_dir().join("config.json")
    } else {
        PathBuf::from("catlm-config.json")
    }
}

/// Returns the platform-appropriate default directory for storing local `.gguf` models.
pub fn default_models_dir() -> PathBuf {
    if let Some(dirs) = ProjectDirs::from("ai", "catlm", "CatLM") {
        dirs.data_local_dir().join("models")
    } else {
        PathBuf::from("models")
    }
}

impl AppConfig {
    /// Validates all configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version == 0 || self.schema_version > CONFIG_SCHEMA_VERSION {
            return Err(CatLmError::InvalidConfig(format!(
                "unsupported schema_version {} (supported: 1..={CONFIG_SCHEMA_VERSION})",
                self.schema_version
            )));
        }

        if self.models_dir.as_os_str().is_empty() {
            return Err(CatLmError::InvalidConfig(
                "models_dir must not be empty".to_string(),
            ));
        }

        let trimmed_host = self.api.host.trim();
        if trimmed_host.is_empty() {
            return Err(CatLmError::InvalidConfig(
                "api.host must not be empty".to_string(),
            ));
        }
        if trimmed_host.chars().any(char::is_whitespace) {
            return Err(CatLmError::InvalidConfig(format!(
                "api.host '{}' must not contain whitespace",
                self.api.host
            )));
        }

        if self.api.port == 0 {
            return Err(CatLmError::InvalidConfig(
                "api.port must be non-zero (1..=65535)".to_string(),
            ));
        }

        if !(MIN_CONTEXT_LENGTH..=MAX_CONTEXT_LENGTH).contains(&self.inference.context_length) {
            return Err(CatLmError::InvalidConfig(format!(
                "inference.context_length {} must be in {MIN_CONTEXT_LENGTH}..={MAX_CONTEXT_LENGTH}",
                self.inference.context_length
            )));
        }

        if let Some(threads) = self.inference.threads {
            if threads == 0 {
                return Err(CatLmError::InvalidConfig(
                    "inference.threads must be >= 1 when explicitly set".to_string(),
                ));
            }
        }

        if !(MIN_BATCH_SIZE..=MAX_BATCH_SIZE).contains(&self.inference.batch_size) {
            return Err(CatLmError::InvalidConfig(format!(
                "inference.batch_size {} must be in {MIN_BATCH_SIZE}..={MAX_BATCH_SIZE}",
                self.inference.batch_size
            )));
        }

        Ok(())
    }

    /// Loads and validates a configuration file from `path`.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path).map_err(|source| CatLmError::ConfigRead {
            path: path.to_path_buf(),
            source,
        })?;
        let config: Self =
            serde_json::from_str(&raw).map_err(|source| CatLmError::ConfigParse {
                path: path.to_path_buf(),
                source,
            })?;
        config.validate()?;
        Ok(config)
    }

    /// Loads configuration from `path`, or returns `AppConfig::default()` if the file
    /// does not exist yet.
    pub fn load_or_default(path: &Path) -> Result<Self> {
        match Self::load_from_path(path) {
            Ok(cfg) => Ok(cfg),
            Err(CatLmError::ConfigRead { source, .. })
                if source.kind() == std::io::ErrorKind::NotFound =>
            {
                Ok(Self::default())
            }
            Err(err) => Err(err),
        }
    }

    /// Validates and atomically writes the configuration to `path` as pretty JSON.
    ///
    /// Writes to a sibling temporary file, flushes + `sync_all()`s it, and renames it
    /// into place so an interrupted write never corrupts the existing config file.
    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        self.validate()?;

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|source| CatLmError::ConfigWrite {
                    path: path.to_path_buf(),
                    source,
                })?;
            }
        }

        let payload = serde_json::to_string_pretty(self)?;
        let temp_path = sibling_temp_path(path);

        let write_result = (|| -> std::io::Result<()> {
            let mut file = File::create(&temp_path)?;
            file.write_all(payload.as_bytes())?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            drop(file);
            replace_file_atomically(&temp_path, path)?;
            Ok(())
        })();

        if let Err(source) = write_result {
            let _ = fs::remove_file(&temp_path);
            return Err(CatLmError::ConfigWrite {
                path: path.to_path_buf(),
                source,
            });
        }

        Ok(())
    }
}

fn sibling_temp_path(target: &Path) -> PathBuf {
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config.json");
    let temp_name = format!(".{file_name}.tmp.{pid}.{seq}");
    match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(temp_name),
        _ => PathBuf::from(temp_name),
    }
}

fn replace_file_atomically(temp_path: &Path, target: &Path) -> std::io::Result<()> {
    match fs::rename(temp_path, target) {
        Ok(()) => Ok(()),
        #[cfg(windows)]
        Err(err)
            if err.kind() == std::io::ErrorKind::AlreadyExists
                || err.kind() == std::io::ErrorKind::PermissionDenied =>
        {
            // On Windows, `std::fs::rename` calls MoveFileExW(MOVEFILE_REPLACE_EXISTING),
            // which can still fail if another handle briefly holds the target or on certain
            // filesystems. Removing and renaming provides a safe fallback after temp sync.
            if target.exists() {
                fs::remove_file(target)?;
            }
            fs::rename(temp_path, target)
        }
        Err(err) => Err(err),
    }
}
