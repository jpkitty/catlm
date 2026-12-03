//! `catlm-core`: Core configuration, unified error types, cross-platform hardware
//! probing (CPU, RAM, GPU/VRAM), and model memory-fit estimation for CatLM.

pub mod config;
pub mod error;
pub mod fit;
pub mod hardware;

pub use config::{
    ApiConfig, AppConfig, GpuLayerMode, InferenceDefaults, KvCacheType, ThemeMode, UiPreferences,
};
pub use error::{CatLmError, ErrorPayload, Result};
pub use fit::{estimate_model_fit, FitEstimate, FitTier, ModelMemorySpec};
pub use hardware::{
    probe_hardware, CpuInfo, GpuBackend, GpuInfo, GpuVendor, HardwareProfile, MemoryInfo,
};
