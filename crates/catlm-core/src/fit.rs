use serde::{Deserialize, Serialize};

use crate::config::KvCacheType;
use crate::error::{CatLmError, Result};
use crate::hardware::{GpuBackend, HardwareProfile};

/// Constant sentinel used by `llama-server` (`-ngl 999`) to offload every layer to GPU.
pub const ALL_GPU_LAYERS: u32 = 999;

/// Default fallback transformer layer count when GGUF metadata is unavailable.
const DEFAULT_FALLBACK_LAYERS: u32 = 32;

/// Minimum VRAM headroom reserved for the OS compositor and display driver (512 MiB).
const MIN_VRAM_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// Minimum system RAM headroom reserved for the OS and desktop shell (2 GiB).
const MIN_RAM_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Base compute/scratch buffer overhead required by `llama.cpp` (256 MiB).
const BASE_RUNTIME_OVERHEAD_BYTES: u64 = 256 * 1024 * 1024;

/// Upper cap on proportional runtime compute scratch overhead (2 GiB).
const MAX_PROPORTIONAL_OVERHEAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Memory compatibility tier shown in local model lists and the Hugging Face browser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitTier {
    /// Model fits cleanly in GPU VRAM (or unified memory) with safe OS headroom.
    PurrfectFit,
    /// Model fits via hybrid GPU + CPU layer offload, or comfortably in CPU RAM.
    PartialOffload,
    /// Model exceeds safe combined VRAM + RAM budget (high swap/OOM risk).
    TooChonky,
}

impl FitTier {
    /// Returns the cat-themed UI badge label for this tier.
    pub fn badge_label(self) -> &'static str {
        match self {
            Self::PurrfectFit => "Purr-fect fit",
            Self::PartialOffload => "Partial offload",
            Self::TooChonky => "Too chonky",
        }
    }
}

/// Model size and optional GGUF architecture geometry used to estimate memory footprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMemorySpec {
    /// On-disk GGUF file size in bytes (closely approximates in-memory weights).
    pub model_size_bytes: u64,
    /// Requested context length (`-c`).
    pub context_length: u32,
    /// Number of transformer layers (`*.block_count`), if known from GGUF header.
    pub num_layers: Option<u32>,
    /// Embedding dimension (`*.embedding_length`), if known.
    pub embedding_dim: Option<u32>,
    /// Number of key/value attention heads (`*.attention.head_count_kv`), if known.
    pub num_kv_heads: Option<u32>,
    /// Number of query attention heads (`*.attention.head_count`), if known.
    pub num_attention_heads: Option<u32>,
    /// KV cache quantization format (`-ctk` / `-ctv`).
    pub kv_cache_type: KvCacheType,
}

impl ModelMemorySpec {
    /// Creates a specification from file size and context length alone (e.g., when browsing
    /// remote Hugging Face GGUF files before downloading headers).
    pub fn from_file_size(model_size_bytes: u64, context_length: u32) -> Self {
        Self {
            model_size_bytes,
            context_length,
            num_layers: None,
            embedding_dim: None,
            num_kv_heads: None,
            num_attention_heads: None,
            kv_cache_type: KvCacheType::F16,
        }
    }

    /// Validates that the model specification has non-zero size, valid context length,
    /// and consistent optional geometry fields.
    pub fn validate(&self) -> Result<()> {
        if self.model_size_bytes == 0 {
            return Err(CatLmError::InvalidModelSpec(
                "model_size_bytes must be greater than 0".to_string(),
            ));
        }
        if self.context_length == 0 {
            return Err(CatLmError::InvalidModelSpec(
                "context_length must be greater than 0".to_string(),
            ));
        }
        if self.num_layers == Some(0) {
            return Err(CatLmError::InvalidModelSpec(
                "num_layers must be greater than 0 when provided".to_string(),
            ));
        }
        if self.embedding_dim == Some(0) {
            return Err(CatLmError::InvalidModelSpec(
                "embedding_dim must be greater than 0 when provided".to_string(),
            ));
        }
        if self.num_kv_heads == Some(0) {
            return Err(CatLmError::InvalidModelSpec(
                "num_kv_heads must be greater than 0 when provided".to_string(),
            ));
        }
        if self.num_attention_heads == Some(0) {
            return Err(CatLmError::InvalidModelSpec(
                "num_attention_heads must be greater than 0 when provided".to_string(),
            ));
        }
        if let (Some(kv), Some(attn)) = (self.num_kv_heads, self.num_attention_heads) {
            if kv > attn {
                return Err(CatLmError::InvalidModelSpec(format!(
                    "num_kv_heads ({kv}) cannot exceed num_attention_heads ({attn})"
                )));
            }
        }
        Ok(())
    }
}

/// Detailed memory-fit estimate for running a model on a given [`HardwareProfile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitEstimate {
    /// Overall compatibility tier.
    pub tier: FitTier,
    /// Human-friendly cat-themed badge label.
    pub badge_label: String,
    /// Model weight footprint in bytes.
    pub model_weights_bytes: u64,
    /// Estimated KV cache footprint in bytes.
    pub kv_cache_bytes: u64,
    /// Estimated `llama.cpp` compute/scratch buffer overhead in bytes.
    pub runtime_overhead_bytes: u64,
    /// Total estimated memory footprint (`weights + kv_cache + runtime_overhead`).
    pub total_required_bytes: u64,
    /// Recommended `-ngl` value (`0` for CPU-only, `ALL_GPU_LAYERS` or layer count for full offload).
    pub recommended_gpu_layers: u32,
    /// Estimated bytes placed in GPU VRAM (or unified GPU pool).
    pub estimated_vram_usage_bytes: u64,
    /// Estimated bytes placed in system RAM (for unified memory, mirrors total usage).
    pub estimated_ram_usage_bytes: u64,
    /// Ratio of `estimated_vram_usage_bytes / effective_vram_bytes` (`0.0` if no GPU).
    pub vram_utilization_ratio: f32,
    /// Ratio of `estimated_ram_usage_bytes / effective_ram_bytes` (`0.0` if RAM unknown).
    pub ram_utilization_ratio: f32,
    /// Actionable human-readable notes explaining the fit decision.
    pub notes: Vec<String>,
}

/// Estimates how well a model fits on the provided [`HardwareProfile`].
pub fn estimate_model_fit(hw: &HardwareProfile, spec: &ModelMemorySpec) -> Result<FitEstimate> {
    spec.validate()?;

    let weights = spec.model_size_bytes;
    let kv_cache = estimate_kv_cache_bytes(spec);
    let runtime_overhead = estimate_runtime_overhead_bytes(weights);
    let total_required = weights
        .saturating_add(kv_cache)
        .saturating_add(runtime_overhead);

    let safe_ram = safe_ram_budget(hw.effective_ram_bytes);
    let mut notes = Vec::new();

    // Case 1: Unified memory architecture (e.g., Apple Silicon).
    // CPU and GPU share one physical RAM pool; `effective_vram_bytes` already reflects the
    // Metal recommended working-set budget (~75% of total RAM).
    if hw.memory.unified_memory && hw.recommended_backend != GpuBackend::CpuOnly {
        let safe_unified_gpu = hw
            .effective_vram_bytes
            .saturating_sub(MIN_VRAM_HEADROOM_BYTES);
        let tier = if total_required <= safe_unified_gpu {
            notes.push("Fits cleanly within Apple Silicon unified memory GPU budget.".to_string());
            FitTier::PurrfectFit
        } else if total_required <= safe_ram {
            notes.push(
                "Exceeds recommended Metal working set; may cause memory pressure or partial CPU fallback."
                    .to_string(),
            );
            FitTier::PartialOffload
        } else {
            notes.push(
                "Exceeds safe unified memory capacity; high risk of heavy swap or OOM.".to_string(),
            );
            FitTier::TooChonky
        };

        let recommended_gpu_layers = match tier {
            FitTier::PurrfectFit => spec.num_layers.unwrap_or(ALL_GPU_LAYERS),
            FitTier::PartialOffload => {
                let total_layers = spec.num_layers.unwrap_or(DEFAULT_FALLBACK_LAYERS);
                compute_partial_layers(
                    total_layers,
                    weights,
                    safe_unified_gpu,
                    kv_cache,
                    runtime_overhead,
                )
            }
            FitTier::TooChonky => 0,
        };

        let est_vram = if recommended_gpu_layers == 0 {
            0
        } else {
            total_required.min(hw.effective_vram_bytes)
        };

        return Ok(FitEstimate {
            tier,
            badge_label: tier.badge_label().to_string(),
            model_weights_bytes: weights,
            kv_cache_bytes: kv_cache,
            runtime_overhead_bytes: runtime_overhead,
            total_required_bytes: total_required,
            recommended_gpu_layers,
            estimated_vram_usage_bytes: est_vram,
            estimated_ram_usage_bytes: total_required,
            vram_utilization_ratio: safe_ratio(est_vram, hw.effective_vram_bytes),
            ram_utilization_ratio: safe_ratio(total_required, hw.effective_ram_bytes),
            notes,
        });
    }

    // Case 2: Discrete GPU (NVIDIA CUDA / AMD or Intel Vulkan) with separate VRAM + RAM pools.
    if hw.recommended_backend != GpuBackend::CpuOnly && hw.effective_vram_bytes > 0 {
        let safe_vram = safe_vram_budget(hw.effective_vram_bytes);

        if total_required <= safe_vram {
            notes.push("Full GPU offload fits with safe VRAM headroom.".to_string());
            return Ok(FitEstimate {
                tier: FitTier::PurrfectFit,
                badge_label: FitTier::PurrfectFit.badge_label().to_string(),
                model_weights_bytes: weights,
                kv_cache_bytes: kv_cache,
                runtime_overhead_bytes: runtime_overhead,
                total_required_bytes: total_required,
                recommended_gpu_layers: spec.num_layers.unwrap_or(ALL_GPU_LAYERS),
                estimated_vram_usage_bytes: total_required,
                estimated_ram_usage_bytes: BASE_RUNTIME_OVERHEAD_BYTES,
                vram_utilization_ratio: safe_ratio(total_required, hw.effective_vram_bytes),
                ram_utilization_ratio: safe_ratio(
                    BASE_RUNTIME_OVERHEAD_BYTES,
                    hw.effective_ram_bytes,
                ),
                notes,
            });
        }

        // Check hybrid GPU + RAM offload.
        let combined_safe = safe_vram.saturating_add(safe_ram);
        if total_required <= combined_safe {
            let total_layers = spec.num_layers.unwrap_or(DEFAULT_FALLBACK_LAYERS);
            let gpu_layers = compute_partial_layers(
                total_layers,
                weights,
                safe_vram,
                kv_cache,
                runtime_overhead,
            );
            let est_vram = if gpu_layers == 0 {
                0
            } else {
                let layer_bytes = weights
                    .saturating_mul(u64::from(gpu_layers))
                    .checked_div(u64::from(total_layers))
                    .unwrap_or(0);
                layer_bytes
                    .saturating_add(kv_cache)
                    .saturating_add(runtime_overhead / 2)
                    .min(safe_vram)
            };
            let est_ram = total_required.saturating_sub(est_vram);

            if est_ram <= safe_ram {
                if gpu_layers > 0 {
                    notes.push(format!(
                        "Model exceeds single-GPU VRAM; offloading ~{gpu_layers}/{total_layers} layers to GPU and remainder to system RAM."
                    ));
                } else {
                    notes.push(
                        "VRAM headroom is too small for KV cache + layers; running in system RAM."
                            .to_string(),
                    );
                }

                return Ok(FitEstimate {
                    tier: FitTier::PartialOffload,
                    badge_label: FitTier::PartialOffload.badge_label().to_string(),
                    model_weights_bytes: weights,
                    kv_cache_bytes: kv_cache,
                    runtime_overhead_bytes: runtime_overhead,
                    total_required_bytes: total_required,
                    recommended_gpu_layers: gpu_layers,
                    estimated_vram_usage_bytes: est_vram,
                    estimated_ram_usage_bytes: est_ram,
                    vram_utilization_ratio: safe_ratio(est_vram, hw.effective_vram_bytes),
                    ram_utilization_ratio: safe_ratio(est_ram, hw.effective_ram_bytes),
                    notes,
                });
            }
        }

        notes.push(
            "Model exceeds safe combined VRAM + system RAM capacity; consider a smaller quantization or shorter context."
                .to_string(),
        );
        return Ok(FitEstimate {
            tier: FitTier::TooChonky,
            badge_label: FitTier::TooChonky.badge_label().to_string(),
            model_weights_bytes: weights,
            kv_cache_bytes: kv_cache,
            runtime_overhead_bytes: runtime_overhead,
            total_required_bytes: total_required,
            recommended_gpu_layers: 0,
            estimated_vram_usage_bytes: 0,
            estimated_ram_usage_bytes: total_required,
            vram_utilization_ratio: 0.0,
            ram_utilization_ratio: safe_ratio(total_required, hw.effective_ram_bytes),
            notes,
        });
    }

    // Case 3: CPU-only host (no viable GPU).
    let tier = if total_required <= safe_ram {
        notes.push(
            "No viable GPU detected; fits cleanly in system RAM (CPU inference).".to_string(),
        );
        FitTier::PartialOffload
    } else {
        notes.push("Exceeds safe system RAM capacity on CPU-only host.".to_string());
        FitTier::TooChonky
    };

    Ok(FitEstimate {
        tier,
        badge_label: tier.badge_label().to_string(),
        model_weights_bytes: weights,
        kv_cache_bytes: kv_cache,
        runtime_overhead_bytes: runtime_overhead,
        total_required_bytes: total_required,
        recommended_gpu_layers: 0,
        estimated_vram_usage_bytes: 0,
        estimated_ram_usage_bytes: total_required,
        vram_utilization_ratio: 0.0,
        ram_utilization_ratio: safe_ratio(total_required, hw.effective_ram_bytes),
        notes,
    })
}

/// Estimates KV cache footprint in bytes using exact GGUF geometry when available,
/// or a GQA-calibrated heuristic based on model file size otherwise.
pub fn estimate_kv_cache_bytes(spec: &ModelMemorySpec) -> u64 {
    let ctx = u64::from(spec.context_length);

    if let (Some(layers), Some(embd), Some(attn_heads)) = (
        spec.num_layers,
        spec.embedding_dim,
        spec.num_attention_heads,
    ) {
        let kv_heads = spec.num_kv_heads.unwrap_or(attn_heads);
        let head_dim = (embd / attn_heads).max(1);
        // 2 tensors (K + V) * layers * ctx * kv_heads * head_dim
        let elements = 2u64
            .saturating_mul(u64::from(layers))
            .saturating_mul(ctx)
            .saturating_mul(u64::from(kv_heads))
            .saturating_mul(u64::from(head_dim));
        return spec.kv_cache_type.bytes_for_elements(elements);
    }

    // Heuristic for unknown geometry: modern GQA LLMs (e.g., Llama-3 8B Q4_K_M ~4.9 GB)
    // consume ~512 MiB of F16 KV cache at 4096 context (~128 KiB/token). Scale smoothly
    // with model size relative to a 4.5 GiB baseline, clamped to avoid absurd estimates.
    let baseline_model_bytes: u64 = 4_500_000_000;
    let baseline_elements_per_token: u64 = 65_536; // 128 KiB/token at F16 (2 bytes/elem)
    let scaled_elements_per_token = baseline_elements_per_token
        .saturating_mul(spec.model_size_bytes.max(512 * 1024 * 1024))
        / baseline_model_bytes;
    let clamped_elements_per_token = scaled_elements_per_token.clamp(16_384, 524_288);
    let total_elements = clamped_elements_per_token.saturating_mul(ctx);

    spec.kv_cache_type.bytes_for_elements(total_elements)
}

/// Estimates `llama.cpp` runtime scratch/compute buffer overhead.
fn estimate_runtime_overhead_bytes(model_size_bytes: u64) -> u64 {
    let proportional = (model_size_bytes / 20).min(MAX_PROPORTIONAL_OVERHEAD_BYTES);
    BASE_RUNTIME_OVERHEAD_BYTES.saturating_add(proportional)
}

/// Computes safe usable VRAM after reserving OS/compositor headroom.
fn safe_vram_budget(total_vram_bytes: u64) -> u64 {
    let pct_reserve = total_vram_bytes / 10; // 10%
    let reserve = pct_reserve.max(MIN_VRAM_HEADROOM_BYTES);
    total_vram_bytes.saturating_sub(reserve)
}

/// Computes safe usable system RAM after reserving OS/app headroom.
fn safe_ram_budget(total_ram_bytes: u64) -> u64 {
    let pct_reserve = (total_ram_bytes.saturating_mul(15)) / 100; // 15%
    let reserve = pct_reserve.max(MIN_RAM_HEADROOM_BYTES);
    total_ram_bytes.saturating_sub(reserve)
}

/// Computes how many transformer layers can safely reside in `safe_vram_bytes`
/// alongside KV cache and half of the compute scratch overhead.
fn compute_partial_layers(
    total_layers: u32,
    weights_bytes: u64,
    safe_vram_bytes: u64,
    kv_cache_bytes: u64,
    runtime_overhead_bytes: u64,
) -> u32 {
    if total_layers == 0 || weights_bytes == 0 {
        return 0;
    }
    let vram_for_weights = safe_vram_bytes
        .saturating_sub(kv_cache_bytes)
        .saturating_sub(runtime_overhead_bytes / 2);
    if vram_for_weights == 0 {
        return 0;
    }
    let bytes_per_layer = (weights_bytes / u64::from(total_layers)).max(1);
    let layers = vram_for_weights / bytes_per_layer;
    u32::try_from(layers)
        .unwrap_or(total_layers)
        .min(total_layers)
}

fn safe_ratio(used: u64, total: u64) -> f32 {
    if total == 0 {
        0.0
    } else {
        (used as f64 / total as f64) as f32
    }
}
