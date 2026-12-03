use catlm_core::{KvCacheType, ModelMemorySpec};
use serde::{Deserialize, Serialize};

use crate::error::{GgufError, Result};

/// Supported GGUF metadata value type tags (GGUF v2 / v3 specification).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    /// Converts a raw little-endian `u32` tag into a [`GgufValueType`].
    pub fn from_u32(tag: u32) -> Result<Self> {
        match tag {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            _ => Err(GgufError::InvalidValueType { tag }),
        }
    }

    /// Returns the fixed byte width for scalar types, or `None` for variable-length types
    /// (`String` and `Array`).
    pub fn fixed_byte_len(self) -> Option<u64> {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => Some(1),
            Self::Uint16 | Self::Int16 => Some(2),
            Self::Uint32 | Self::Int32 | Self::Float32 => Some(4),
            Self::Uint64 | Self::Int64 | Self::Float64 => Some(8),
            Self::String | Self::Array => None,
        }
    }
}

/// Canonical `general.file_type` quantization classification from `llama.cpp` (`LLAMA_FTYPE_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GgufFileType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q4_1SomeF16,
    Q8_0,
    Q5_0,
    Q5_1,
    Q2K,
    Q3KS,
    Q3KM,
    Q3KL,
    Q4KS,
    Q4KM,
    Q5KS,
    Q5KM,
    Q6K,
    Iq2Xxs,
    Iq2Xs,
    Q2KS,
    Iq3Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq3M,
    Iq2S,
    Iq2M,
    Iq4Xs,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4Moe,
    Unknown(u32),
}

impl GgufFileType {
    /// Decodes a `general.file_type` integer code into [`GgufFileType`].
    pub fn from_code(code: u32) -> Self {
        match code {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            4 => Self::Q4_1SomeF16,
            7 => Self::Q8_0,
            8 => Self::Q5_0,
            9 => Self::Q5_1,
            10 => Self::Q2K,
            11 => Self::Q3KS,
            12 => Self::Q3KM,
            13 => Self::Q3KL,
            14 => Self::Q4KS,
            15 => Self::Q4KM,
            16 => Self::Q5KS,
            17 => Self::Q5KM,
            18 => Self::Q6K,
            19 => Self::Iq2Xxs,
            20 => Self::Iq2Xs,
            21 => Self::Q2KS,
            22 => Self::Iq3Xs,
            23 => Self::Iq3Xxs,
            24 => Self::Iq1S,
            25 => Self::Iq4Nl,
            26 => Self::Iq3S,
            27 => Self::Iq3M,
            28 => Self::Iq2S,
            29 => Self::Iq2M,
            30 => Self::Iq4Xs,
            31 => Self::Iq1M,
            32 => Self::Bf16,
            36 => Self::Tq1_0,
            37 => Self::Tq2_0,
            38 => Self::Mxfp4Moe,
            other => Self::Unknown(other),
        }
    }

    /// Returns a human-readable quantization badge (e.g., `"Q4_K_M"`, `"Q8_0"`, `"F16"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q4_1SomeF16 => "Q4_1_F16",
            Self::Q8_0 => "Q8_0",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q2K => "Q2_K",
            Self::Q3KS => "Q3_K_S",
            Self::Q3KM => "Q3_K_M",
            Self::Q3KL => "Q3_K_L",
            Self::Q4KS => "Q4_K_S",
            Self::Q4KM => "Q4_K_M",
            Self::Q5KS => "Q5_K_S",
            Self::Q5KM => "Q5_K_M",
            Self::Q6K => "Q6_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Q2KS => "Q2_K_S",
            Self::Iq3Xs => "IQ3_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq3M => "IQ3_M",
            Self::Iq2S => "IQ2_S",
            Self::Iq2M => "IQ2_M",
            Self::Iq4Xs => "IQ4_XS",
            Self::Iq1M => "IQ1_M",
            Self::Bf16 => "BF16",
            Self::Tq1_0 => "TQ1_0",
            Self::Tq2_0 => "TQ2_0",
            Self::Mxfp4Moe => "MXFP4_MOE",
            Self::Unknown(_) => "UNKNOWN",
        }
    }
}

/// Parsed GGUF v2/v3 header and essential model metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GgufMetadata {
    /// GGUF format version (`2` or `3`).
    pub version: u32,
    /// Number of tensors declared in the GGUF file.
    pub tensor_count: u64,
    /// Number of key-value metadata entries declared in the GGUF header.
    pub metadata_kv_count: u64,
    /// File size in bytes.
    pub file_size_bytes: u64,
    /// Model architecture (`general.architecture`, e.g., `"llama"`, `"qwen2"`, `"gemma2"`).
    pub architecture: Option<String>,
    /// Human-readable model name (`general.name`).
    pub name: Option<String>,
    /// Model author / organization (`general.author`).
    pub author: Option<String>,
    /// Quantization / tensor file type (`general.file_type`).
    pub file_type: Option<GgufFileType>,
    /// Quantization format revision (`general.quantization_version`).
    pub quantization_version: Option<u32>,
    /// Size label (`general.size_label`, e.g., `"8B"`, `"1.5B"`, `"8x7B"`).
    pub size_label: Option<String>,
    /// Approximate or exact parameter count (`general.parameter_count` or parsed from `size_label`).
    pub parameter_count: Option<u64>,
    /// Native training context length (`{arch}.context_length`).
    pub context_length: Option<u32>,
    /// Number of transformer layers (`{arch}.block_count`).
    pub block_count: Option<u32>,
    /// Embedding dimension (`{arch}.embedding_length`).
    pub embedding_length: Option<u32>,
    /// Number of query attention heads (`{arch}.attention.head_count`).
    pub attention_head_count: Option<u32>,
    /// Number of key/value attention heads (`{arch}.attention.head_count_kv`).
    pub attention_head_count_kv: Option<u32>,
    /// Feed-forward hidden dimension (`{arch}.feed_forward_length`).
    pub feed_forward_length: Option<u32>,
    /// Number of experts for MoE models (`{arch}.expert_count`).
    pub expert_count: Option<u32>,
    /// Active experts per token for MoE models (`{arch}.expert_used_count`).
    pub expert_used_count: Option<u32>,
    /// RoPE frequency base (`{arch}.rope.freq_base`).
    pub rope_freq_base: Option<f32>,
    /// Jinja chat template (`tokenizer.chat_template`).
    pub chat_template: Option<String>,
    /// Tokenizer family (`tokenizer.ggml.model`, e.g., `"llama"`, `"gpt2"`).
    pub tokenizer_model: Option<String>,
    /// Vocabulary size inferred from `tokenizer.ggml.tokens` array length without allocating tokens.
    pub vocab_size: Option<u64>,
    /// Zero-based shard index for multi-part GGUF files (`split.no`).
    pub split_no: Option<u16>,
    /// Total shard count for multi-part GGUF files (`split.count`).
    pub split_count: Option<u16>,
    /// Total tensors across all shards (`split.tensors.count`).
    pub split_tensors_count: Option<u64>,
}

impl GgufMetadata {
    /// Returns the quantization label from `general.file_type`, if known.
    pub fn quantization_label(&self) -> Option<&'static str> {
        match self.file_type {
            Some(GgufFileType::Unknown(_)) | None => None,
            Some(ft) => Some(ft.as_str()),
        }
    }

    /// Returns `true` if this file is part of a multi-part split GGUF model (`split.count > 1`).
    pub fn is_split_shard(&self) -> bool {
        self.split_count.is_some_and(|count| count > 1)
    }

    /// Returns `true` if this file is either standalone or the primary shard (`split.no == 0`).
    pub fn is_primary_shard(&self) -> bool {
        !self.is_split_shard() || self.split_no.unwrap_or(0) == 0
    }

    /// Builds a [`ModelMemorySpec`] for `catlm_core::estimate_model_fit()`.
    ///
    /// Pass `total_model_size_bytes` when summing across multi-part GGUF shards, or
    /// `self.file_size_bytes` for single-file models.
    pub fn to_memory_spec(
        &self,
        total_model_size_bytes: u64,
        requested_context_length: u32,
        kv_cache_type: KvCacheType,
    ) -> ModelMemorySpec {
        let num_layers = self.block_count.filter(|&v| v > 0);
        let embedding_dim = self.embedding_length.filter(|&v| v > 0);
        let num_attention_heads = self.attention_head_count.filter(|&v| v > 0);
        let num_kv_heads = match (
            self.attention_head_count_kv.filter(|&v| v > 0),
            num_attention_heads,
        ) {
            (Some(kv), Some(attn)) if kv <= attn => Some(kv),
            (Some(kv), None) => Some(kv),
            _ => None,
        };

        ModelMemorySpec {
            model_size_bytes: total_model_size_bytes,
            context_length: requested_context_length,
            num_layers,
            embedding_dim,
            num_kv_heads,
            num_attention_heads,
            kv_cache_type,
        }
    }
}

/// Parses a human-readable GGUF `general.size_label` (e.g., `"8B"`, `"1.5B"`, `"500M"`, `"8x7B"`,
/// `"7B-A1B"`) into an approximate parameter count.
pub fn parse_size_label(label: &str) -> Option<u64> {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Strip active-parameter or variant suffixes such as "7B-A1B" or "8B_Instruct".
    let primary = trimmed
        .split(['-', '_', ' '])
        .next()
        .unwrap_or(trimmed)
        .trim();
    if primary.is_empty() {
        return None;
    }

    let upper = primary.to_ascii_uppercase();
    let (multiplier, body) = if let Some(rest) = upper.strip_suffix('T') {
        (1_000_000_000_000.0_f64, rest)
    } else if let Some(rest) = upper.strip_suffix('B') {
        (1_000_000_000.0_f64, rest)
    } else if let Some(rest) = upper.strip_suffix('M') {
        (1_000_000.0_f64, rest)
    } else {
        let rest = upper.strip_suffix('K')?;
        (1_000.0_f64, rest)
    };

    // Handle MoE notation like "8X7" (from "8x7B").
    let value = if let Some((lhs, rhs)) = body.split_once('X') {
        let count: f64 = lhs.parse().ok()?;
        let per_expert: f64 = rhs.parse().ok()?;
        count * per_expert
    } else {
        body.parse::<f64>().ok()?
    };

    if !value.is_finite() || value <= 0.0 {
        return None;
    }

    let params = value * multiplier;
    if !params.is_finite() || params <= 0.0 || params > u64::MAX as f64 {
        return None;
    }

    Some(params.round() as u64)
}

/// Best-effort quantization inference from a `.gguf` filename when `general.file_type` is absent.
pub fn infer_quantization_from_filename(file_name: &str) -> Option<String> {
    // Ordered longest/most-specific first so `IQ4_XS` matches before `Q4` and `Q4_K_M` before `Q4_K`.
    const KNOWN_QUANTS: &[&str] = &[
        "MXFP4_MOE",
        "IQ2_XXS",
        "IQ3_XXS",
        "IQ2_XS",
        "IQ3_XS",
        "IQ4_XS",
        "IQ4_NL",
        "IQ1_S",
        "IQ1_M",
        "IQ2_S",
        "IQ2_M",
        "IQ3_S",
        "IQ3_M",
        "Q2_K_S",
        "Q3_K_S",
        "Q3_K_M",
        "Q3_K_L",
        "Q4_K_S",
        "Q4_K_M",
        "Q5_K_S",
        "Q5_K_M",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "Q4_0",
        "Q4_1",
        "Q5_0",
        "Q5_1",
        "Q8_0",
        "TQ1_0",
        "TQ2_0",
        "BF16",
        "F16",
        "F32",
    ];

    let upper = file_name.to_ascii_uppercase();
    for &quant in KNOWN_QUANTS {
        if contains_token(&upper, quant) {
            return Some(quant.to_string());
        }
    }
    None
}

fn contains_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(offset) = haystack[start..].find(needle) {
        let idx = start + offset;
        let end = idx + needle.len();
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}
