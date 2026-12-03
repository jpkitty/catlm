use std::fs;
use std::path::PathBuf;

use catlm_core::config::{
    default_config_path, default_models_dir, CONFIG_SCHEMA_VERSION, DEFAULT_API_HOST,
    DEFAULT_API_PORT,
};
use catlm_core::fit::{estimate_kv_cache_bytes, ALL_GPU_LAYERS};
use catlm_core::hardware::recommended_cpu_threads;
use catlm_core::{
    estimate_model_fit, probe_hardware, AppConfig, CatLmError, CpuInfo, FitTier, GpuBackend,
    GpuInfo, GpuLayerMode, GpuVendor, HardwareProfile, KvCacheType, MemoryInfo, ModelMemorySpec,
    ThemeMode,
};
use tempfile::TempDir;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

fn mock_cpu(physical: usize, logical: usize) -> CpuInfo {
    CpuInfo {
        brand: "Mock CPU".to_string(),
        arch: "x86_64".to_string(),
        physical_cores: physical,
        logical_cores: logical,
        recommended_threads: recommended_cpu_threads(physical),
    }
}

fn mock_discrete_profile(vram_gib: u64, ram_gib: u64, backend: GpuBackend) -> HardwareProfile {
    let vendor = match backend {
        GpuBackend::Cuda => GpuVendor::Nvidia,
        GpuBackend::Vulkan => GpuVendor::Amd,
        GpuBackend::Metal => GpuVendor::Apple,
        GpuBackend::CpuOnly => GpuVendor::Unknown,
    };
    let gpus = if backend == GpuBackend::CpuOnly {
        vec![]
    } else {
        vec![GpuInfo {
            name: format!("Mock {vendor:?} GPU {vram_gib}GB"),
            vendor,
            backend,
            vram_total_bytes: vram_gib * GIB,
            vram_free_bytes: Some(vram_gib * GIB),
            is_integrated: false,
            is_unified: false,
            device_index: 0,
        }]
    };
    HardwareProfile::from_components(
        "windows",
        mock_cpu(8, 16),
        MemoryInfo {
            total_ram_bytes: ram_gib * GIB,
            available_ram_bytes: (ram_gib * GIB * 3) / 4,
            unified_memory: false,
        },
        gpus,
    )
}

fn mock_apple_silicon_profile(ram_gib: u64) -> HardwareProfile {
    let total_ram = ram_gib * GIB;
    let metal_budget = (total_ram * 3) / 4;
    HardwareProfile::from_components(
        "macos",
        CpuInfo {
            brand: "Apple M3 Pro".to_string(),
            arch: "aarch64".to_string(),
            physical_cores: 12,
            logical_cores: 12,
            recommended_threads: 10,
        },
        MemoryInfo {
            total_ram_bytes: total_ram,
            available_ram_bytes: (total_ram * 3) / 4,
            unified_memory: true,
        },
        vec![GpuInfo {
            name: "Apple M3 Pro GPU".to_string(),
            vendor: GpuVendor::Apple,
            backend: GpuBackend::Metal,
            vram_total_bytes: metal_budget,
            vram_free_bytes: Some(metal_budget),
            is_integrated: false,
            is_unified: true,
            device_index: 0,
        }],
    )
}

#[test]
fn config_defaults_are_valid_and_use_expected_values() {
    let cfg = AppConfig::default();
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.schema_version, CONFIG_SCHEMA_VERSION);
    assert_eq!(cfg.api.host, DEFAULT_API_HOST);
    assert_eq!(cfg.api.port, DEFAULT_API_PORT);
    assert!(cfg.api.enabled);
    assert_eq!(cfg.inference.gpu_layers, GpuLayerMode::Auto);
    assert_eq!(cfg.inference.context_length, 4096);
    assert_eq!(cfg.ui.theme, ThemeMode::System);
    assert!(cfg.ui.minimize_to_tray);
    assert!(!default_config_path().as_os_str().is_empty());
    assert!(!default_models_dir().as_os_str().is_empty());
}

#[test]
fn config_atomic_save_load_and_overwrite_leaves_no_temp_files() {
    let dir = TempDir::new().expect("create temp dir");
    let config_path = dir.path().join("nested").join("config.json");

    // Missing file yields defaults.
    let loaded_default = AppConfig::load_or_default(&config_path).expect("load_or_default");
    assert_eq!(loaded_default, AppConfig::default());

    // Save customized config.
    let mut custom = AppConfig::default();
    custom.api.port = 11434;
    custom.inference.gpu_layers = GpuLayerMode::Exact(24);
    custom.inference.context_length = 8192;
    custom.inference.kv_cache_type = KvCacheType::Q8_0;
    custom.ui.theme = ThemeMode::MidnightPantherDark;
    custom.save_to_path(&config_path).expect("save config");

    let loaded = AppConfig::load_from_path(&config_path).expect("load config");
    assert_eq!(loaded, custom);

    // Overwrite existing file cleanly.
    custom.api.port = 8080;
    custom.inference.gpu_layers = GpuLayerMode::All;
    custom
        .save_to_path(&config_path)
        .expect("overwrite config");

    let reloaded = AppConfig::load_from_path(&config_path).expect("reload config");
    assert_eq!(reloaded.api.port, 8080);
    assert_eq!(reloaded.inference.gpu_layers, GpuLayerMode::All);

    // Ensure no leftover temporary files remain in parent dir.
    let entries: Vec<_> = fs::read_dir(config_path.parent().expect("parent"))
        .expect("read dir")
        .filter_map(|e| e.ok())
        .collect();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].file_name(), "config.json");
}

#[test]
fn config_corrupt_json_returns_parse_error() {
    let dir = TempDir::new().expect("create temp dir");
    let config_path = dir.path().join("config.json");
    fs::write(&config_path, "{ not valid json").expect("write corrupt json");

    let err = AppConfig::load_or_default(&config_path).expect_err("must fail on corrupt json");
    assert_eq!(err.code(), "config_parse_error");
    assert!(matches!(err, CatLmError::ConfigParse { .. }));
    let payload = err.to_payload();
    assert_eq!(payload.code, "config_parse_error");
    assert!(!payload.message.is_empty());
}

#[test]
fn config_partial_json_fills_missing_fields_from_defaults() {
    let dir = TempDir::new().expect("create temp dir");
    let config_path = dir.path().join("config.json");
    fs::write(&config_path, r#"{ "api": { "port": 5555 } }"#).expect("write partial json");

    let cfg = AppConfig::load_from_path(&config_path).expect("load partial config");
    assert_eq!(cfg.api.port, 5555);
    assert_eq!(cfg.api.host, DEFAULT_API_HOST);
    assert_eq!(cfg.inference.context_length, 4096);
}

#[test]
fn config_validation_rejects_invalid_values() {
    let bad_schema = AppConfig {
        schema_version: 999,
        ..Default::default()
    };
    assert_eq!(
        bad_schema.validate().unwrap_err().code(),
        "invalid_config"
    );

    let bad_dir = AppConfig {
        models_dir: PathBuf::new(),
        ..Default::default()
    };
    assert!(bad_dir.validate().is_err());

    let mut bad_host = AppConfig::default();
    bad_host.api.host = "127.0.0.1 extra".to_string();
    assert!(bad_host.validate().is_err());

    let mut bad_port = AppConfig::default();
    bad_port.api.port = 0;
    assert!(bad_port.validate().is_err());

    let mut bad_ctx = AppConfig::default();
    bad_ctx.inference.context_length = 64;
    assert!(bad_ctx.validate().is_err());

    let mut bad_threads = AppConfig::default();
    bad_threads.inference.threads = Some(0);
    assert!(bad_threads.validate().is_err());

    let mut bad_batch = AppConfig::default();
    bad_batch.inference.batch_size = 4;
    assert!(bad_batch.validate().is_err());
}

#[test]
fn kv_cache_type_byte_math_and_saturation() {
    assert_eq!(KvCacheType::F16.bytes_for_elements(100), 200);
    assert_eq!(KvCacheType::Q8_0.bytes_for_elements(100), 100);
    assert_eq!(KvCacheType::Q4_0.bytes_for_elements(100), 50);
    assert_eq!(KvCacheType::Q4_0.bytes_for_elements(101), 51);
    assert_eq!(KvCacheType::F16.bytes_for_elements(u64::MAX), u64::MAX);
}

#[test]
fn hardware_primary_gpu_selection_prefers_discrete_and_higher_vram() {
    let gpus = vec![
        GpuInfo {
            name: "Intel UHD Graphics".to_string(),
            vendor: GpuVendor::Intel,
            backend: GpuBackend::Vulkan,
            vram_total_bytes: 128 * MIB,
            vram_free_bytes: None,
            is_integrated: true,
            is_unified: false,
            device_index: 0,
        },
        GpuInfo {
            name: "NVIDIA GeForce RTX 4070".to_string(),
            vendor: GpuVendor::Nvidia,
            backend: GpuBackend::Cuda,
            vram_total_bytes: 12 * GIB,
            vram_free_bytes: Some(11 * GIB),
            is_integrated: false,
            is_unified: false,
            device_index: 1,
        },
    ];

    let profile = HardwareProfile::from_components(
        "windows",
        mock_cpu(8, 16),
        MemoryInfo {
            total_ram_bytes: 32 * GIB,
            available_ram_bytes: 20 * GIB,
            unified_memory: false,
        },
        gpus,
    );

    assert_eq!(profile.primary_gpu_index, Some(1));
    assert_eq!(profile.recommended_backend, GpuBackend::Cuda);
    assert_eq!(profile.effective_vram_bytes, 12 * GIB);
    assert_eq!(
        profile.primary_gpu().expect("primary").name,
        "NVIDIA GeForce RTX 4070"
    );
}

#[test]
fn hardware_primary_gpu_tie_breaker_prefers_cuda_over_vulkan() {
    let gpus = vec![
        GpuInfo {
            name: "AMD Radeon RX 7700 XT".to_string(),
            vendor: GpuVendor::Amd,
            backend: GpuBackend::Vulkan,
            vram_total_bytes: 12 * GIB,
            vram_free_bytes: None,
            is_integrated: false,
            is_unified: false,
            device_index: 0,
        },
        GpuInfo {
            name: "NVIDIA GeForce RTX 3060".to_string(),
            vendor: GpuVendor::Nvidia,
            backend: GpuBackend::Cuda,
            vram_total_bytes: 12 * GIB,
            vram_free_bytes: None,
            is_integrated: false,
            is_unified: false,
            device_index: 1,
        },
    ];

    let profile = HardwareProfile::from_components(
        "linux",
        mock_cpu(16, 32),
        MemoryInfo {
            total_ram_bytes: 64 * GIB,
            available_ram_bytes: 48 * GIB,
            unified_memory: false,
        },
        gpus,
    );

    assert_eq!(profile.primary_gpu_index, Some(1));
    assert_eq!(profile.recommended_backend, GpuBackend::Cuda);
}

#[test]
fn hardware_ignores_tiny_vram_adapters_and_falls_back_to_cpu() {
    let gpus = vec![GpuInfo {
        name: "Tiny Integrated GPU".to_string(),
        vendor: GpuVendor::Intel,
        backend: GpuBackend::Vulkan,
        vram_total_bytes: 128 * MIB,
        vram_free_bytes: None,
        is_integrated: true,
        is_unified: false,
        device_index: 0,
    }];

    let profile = HardwareProfile::from_components(
        "windows",
        mock_cpu(4, 8),
        MemoryInfo {
            total_ram_bytes: 16 * GIB,
            available_ram_bytes: 10 * GIB,
            unified_memory: false,
        },
        gpus,
    );

    assert_eq!(profile.primary_gpu_index, None);
    assert_eq!(profile.recommended_backend, GpuBackend::CpuOnly);
    assert_eq!(profile.effective_vram_bytes, 0);
}

#[test]
fn hardware_helpers_and_live_host_probe() {
    assert_eq!(recommended_cpu_threads(0), 1);
    assert_eq!(recommended_cpu_threads(1), 1);
    assert_eq!(recommended_cpu_threads(8), 8);
    assert_eq!(recommended_cpu_threads(16), 14);

    assert_eq!(GpuVendor::from_pci_vendor_id(0x10DE), GpuVendor::Nvidia);
    assert_eq!(GpuVendor::from_pci_vendor_id(0x1002), GpuVendor::Amd);
    assert_eq!(GpuVendor::from_pci_vendor_id(0x8086), GpuVendor::Intel);
    assert_eq!(GpuVendor::from_pci_vendor_id(0x106B), GpuVendor::Apple);
    assert_eq!(GpuVendor::from_pci_vendor_id(0xFFFF), GpuVendor::Unknown);

    // Live probe against current machine.
    let host = probe_hardware();
    println!(
        "Host probe => os={}, cpu='{}' ({}P/{}L, -t {}), ram={:.2} GiB (avail {:.2} GiB), backend={:?}, primary_gpu={:?}, effective_vram={:.2} GiB, all_gpus={}",
        host.os,
        host.cpu.brand,
        host.cpu.physical_cores,
        host.cpu.logical_cores,
        host.cpu.recommended_threads,
        host.memory.total_ram_bytes as f64 / GIB as f64,
        host.memory.available_ram_bytes as f64 / GIB as f64,
        host.recommended_backend,
        host.primary_gpu().map(|g| &g.name),
        host.effective_vram_bytes as f64 / GIB as f64,
        host.gpus.len(),
    );
    assert!(!host.os.is_empty());
    assert!(!host.cpu.brand.is_empty());
    assert!(host.cpu.physical_cores >= 1);
    assert!(host.cpu.logical_cores >= 1);
    assert!(host.cpu.recommended_threads >= 1);
    assert!(host.memory.total_ram_bytes > 0);
    assert!(host.memory.available_ram_bytes <= host.memory.total_ram_bytes);
    if let Some(idx) = host.primary_gpu_index {
        assert!(idx < host.gpus.len());
        assert_ne!(host.recommended_backend, GpuBackend::CpuOnly);
        assert!(host.effective_vram_bytes > 0);
    } else {
        assert_eq!(host.recommended_backend, GpuBackend::CpuOnly);
        assert_eq!(host.effective_vram_bytes, 0);
    }
}

#[test]
fn fit_exact_kv_cache_formula_matches_llama3_8b() {
    // Llama-3 8B: 32 layers, 4096 embd, 32 attn heads, 8 kv heads (head_dim = 128).
    // At 4096 ctx: 2 * 32 * 4096 * 8 * 128 = 268,435,456 elements.
    // F16 = 512 MiB, Q8_0 = 256 MiB, Q4_0 = 128 MiB.
    let mut spec = ModelMemorySpec {
        model_size_bytes: 4_920_000_000,
        context_length: 4096,
        num_layers: Some(32),
        embedding_dim: Some(4096),
        num_kv_heads: Some(8),
        num_attention_heads: Some(32),
        kv_cache_type: KvCacheType::F16,
    };
    assert_eq!(estimate_kv_cache_bytes(&spec), 512 * MIB);

    spec.kv_cache_type = KvCacheType::Q8_0;
    assert_eq!(estimate_kv_cache_bytes(&spec), 256 * MIB);

    spec.kv_cache_type = KvCacheType::Q4_0;
    assert_eq!(estimate_kv_cache_bytes(&spec), 128 * MIB);
}

#[test]
fn fit_discrete_gpu_tiers_purrfect_partial_and_too_chonky() {
    let hw = mock_discrete_profile(8, 32, GpuBackend::Cuda);

    // 4.5 GiB model fits cleanly in 8 GiB VRAM.
    let small = ModelMemorySpec::from_file_size(4_500_000_000, 4096);
    let est_small = estimate_model_fit(&hw, &small).expect("estimate small");
    assert_eq!(est_small.tier, FitTier::PurrfectFit);
    assert_eq!(est_small.badge_label, "Purr-fect fit");
    assert_eq!(est_small.recommended_gpu_layers, ALL_GPU_LAYERS);
    assert!(est_small.vram_utilization_ratio > 0.0 && est_small.vram_utilization_ratio < 1.0);

    // 12 GiB model exceeds 8 GiB VRAM, but fits via hybrid GPU + 32 GiB RAM offload.
    let mut medium = ModelMemorySpec::from_file_size(12 * GIB, 4096);
    medium.num_layers = Some(40);
    let est_medium = estimate_model_fit(&hw, &medium).expect("estimate medium");
    assert_eq!(est_medium.tier, FitTier::PartialOffload);
    assert_eq!(est_medium.badge_label, "Partial offload");
    assert!(est_medium.recommended_gpu_layers > 0 && est_medium.recommended_gpu_layers < 40);
    assert!(est_medium.estimated_vram_usage_bytes > 0);
    assert!(est_medium.estimated_ram_usage_bytes > 0);

    // 40 GiB 70B model exceeds combined safe VRAM + RAM budget.
    let huge = ModelMemorySpec::from_file_size(40 * GIB, 4096);
    let est_huge = estimate_model_fit(&hw, &huge).expect("estimate huge");
    assert_eq!(est_huge.tier, FitTier::TooChonky);
    assert_eq!(est_huge.badge_label, "Too chonky");
    assert_eq!(est_huge.recommended_gpu_layers, 0);
}

#[test]
fn fit_apple_silicon_unified_memory_tiers() {
    let hw = mock_apple_silicon_profile(16);

    // 5 GiB fits cleanly inside 75% (12 GiB) Metal working set.
    let est_small = estimate_model_fit(&hw, &ModelMemorySpec::from_file_size(5 * GIB, 4096))
        .expect("estimate small");
    assert_eq!(est_small.tier, FitTier::PurrfectFit);

    // 10.5 GiB + KV cache + overhead (~12.4 GiB) exceeds safe unified GPU budget
    // (12 GiB - 512 MiB = 11.5 GiB) but fits in safe unified RAM (13.6 GiB).
    let est_mid = estimate_model_fit(
        &hw,
        &ModelMemorySpec::from_file_size(10 * GIB + 512 * MIB, 4096),
    )
    .expect("estimate mid");
    assert_eq!(est_mid.tier, FitTier::PartialOffload);

    // 15 GiB exceeds safe unified RAM.
    let est_large = estimate_model_fit(&hw, &ModelMemorySpec::from_file_size(15 * GIB, 4096))
        .expect("estimate large");
    assert_eq!(est_large.tier, FitTier::TooChonky);
    assert_eq!(est_large.recommended_gpu_layers, 0);
}

#[test]
fn fit_cpu_only_host_tiers() {
    let hw = mock_discrete_profile(0, 16, GpuBackend::CpuOnly);

    let est_ok = estimate_model_fit(&hw, &ModelMemorySpec::from_file_size(4 * GIB, 4096))
        .expect("estimate ok");
    assert_eq!(est_ok.tier, FitTier::PartialOffload);
    assert_eq!(est_ok.recommended_gpu_layers, 0);
    assert_eq!(est_ok.estimated_vram_usage_bytes, 0);

    let est_oom = estimate_model_fit(&hw, &ModelMemorySpec::from_file_size(15 * GIB, 4096))
        .expect("estimate oom");
    assert_eq!(est_oom.tier, FitTier::TooChonky);
}

#[test]
fn fit_validation_and_overflow_safety() {
    let hw = mock_discrete_profile(8, 32, GpuBackend::Cuda);

    let zero_size = ModelMemorySpec::from_file_size(0, 4096);
    assert_eq!(
        estimate_model_fit(&hw, &zero_size).unwrap_err().code(),
        "invalid_model_spec"
    );

    let zero_ctx = ModelMemorySpec::from_file_size(4 * GIB, 0);
    assert!(estimate_model_fit(&hw, &zero_ctx).is_err());

    let bad_heads = ModelMemorySpec {
        model_size_bytes: 4 * GIB,
        context_length: 4096,
        num_layers: Some(32),
        embedding_dim: Some(4096),
        num_kv_heads: Some(64),
        num_attention_heads: Some(32),
        kv_cache_type: KvCacheType::F16,
    };
    assert!(estimate_model_fit(&hw, &bad_heads).is_err());

    // Extreme values must saturate without panicking.
    let extreme = ModelMemorySpec {
        model_size_bytes: u64::MAX / 2,
        context_length: u32::MAX,
        num_layers: Some(u32::MAX),
        embedding_dim: Some(u32::MAX),
        num_kv_heads: Some(u32::MAX),
        num_attention_heads: Some(u32::MAX),
        kv_cache_type: KvCacheType::F16,
    };
    let est = estimate_model_fit(&hw, &extreme).expect("must not overflow");
    assert_eq!(est.tier, FitTier::TooChonky);
}
