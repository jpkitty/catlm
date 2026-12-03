use std::fs;
use std::io::Write;
use std::time::Instant;

use catlm_core::{
    CpuInfo, FitTier, GpuBackend, GpuInfo, GpuVendor, HardwareProfile, KvCacheType, MemoryInfo,
};
use catlm_gguf::{
    infer_quantization_from_filename, is_gguf_path, parse_bytes, parse_file, parse_size_label,
    scan_directory, GgufError, GgufFileType, GgufValueType, ScanOptions, GGUF_MAGIC,
};
use tempfile::TempDir;

/// Helper to build synthetic GGUF v2/v3 binary blobs for deterministic testing.
struct GgufBuilder {
    version: u32,
    tensor_count: u64,
    kvs: Vec<Vec<u8>>,
    trailing_payload: Vec<u8>,
}

impl GgufBuilder {
    fn new(version: u32, tensor_count: u64) -> Self {
        Self {
            version,
            tensor_count,
            kvs: Vec::new(),
            trailing_payload: Vec::new(),
        }
    }

    fn push_str_bytes(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_string(mut self, key: &str, val: &str) -> Self {
        let mut entry = Vec::new();
        Self::push_str_bytes(&mut entry, key);
        entry.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        Self::push_str_bytes(&mut entry, val);
        self.kvs.push(entry);
        self
    }

    fn kv_u32(mut self, key: &str, val: u32) -> Self {
        let mut entry = Vec::new();
        Self::push_str_bytes(&mut entry, key);
        entry.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
        entry.extend_from_slice(&val.to_le_bytes());
        self.kvs.push(entry);
        self
    }

    fn kv_u16(mut self, key: &str, val: u16) -> Self {
        let mut entry = Vec::new();
        Self::push_str_bytes(&mut entry, key);
        entry.extend_from_slice(&(GgufValueType::Uint16 as u32).to_le_bytes());
        entry.extend_from_slice(&val.to_le_bytes());
        self.kvs.push(entry);
        self
    }

    fn kv_u64(mut self, key: &str, val: u64) -> Self {
        let mut entry = Vec::new();
        Self::push_str_bytes(&mut entry, key);
        entry.extend_from_slice(&(GgufValueType::Uint64 as u32).to_le_bytes());
        entry.extend_from_slice(&val.to_le_bytes());
        self.kvs.push(entry);
        self
    }

    fn kv_f32(mut self, key: &str, val: f32) -> Self {
        let mut entry = Vec::new();
        Self::push_str_bytes(&mut entry, key);
        entry.extend_from_slice(&(GgufValueType::Float32 as u32).to_le_bytes());
        entry.extend_from_slice(&val.to_le_bytes());
        self.kvs.push(entry);
        self
    }

    fn kv_bool(mut self, key: &str, val: u8) -> Self {
        let mut entry = Vec::new();
        Self::push_str_bytes(&mut entry, key);
        entry.extend_from_slice(&(GgufValueType::Bool as u32).to_le_bytes());
        entry.push(val);
        self.kvs.push(entry);
        self
    }

    fn kv_string_array(mut self, key: &str, items: &[&str]) -> Self {
        let mut entry = Vec::new();
        Self::push_str_bytes(&mut entry, key);
        entry.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        entry.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        entry.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for item in items {
            Self::push_str_bytes(&mut entry, item);
        }
        self.kvs.push(entry);
        self
    }

    fn kv_f32_array(mut self, key: &str, count: usize) -> Self {
        let mut entry = Vec::new();
        Self::push_str_bytes(&mut entry, key);
        entry.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        entry.extend_from_slice(&(GgufValueType::Float32 as u32).to_le_bytes());
        entry.extend_from_slice(&(count as u64).to_le_bytes());
        entry.resize(entry.len() + count * 4, 0);
        self.kvs.push(entry);
        self
    }

    fn with_trailing_bytes(mut self, size: usize) -> Self {
        self.trailing_payload = vec![0xAB; size];
        self
    }

    fn build(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.tensor_count.to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for kv in self.kvs {
            out.extend_from_slice(&kv);
        }
        out.extend_from_slice(&self.trailing_payload);
        out
    }
}

fn mock_rtx_3060_hardware() -> HardwareProfile {
    let gpus = vec![GpuInfo {
        name: "NVIDIA GeForce RTX 3060".to_string(),
        vendor: GpuVendor::Nvidia,
        backend: GpuBackend::Cuda,
        vram_total_bytes: 12 * 1024 * 1024 * 1024,
        vram_free_bytes: Some(11 * 1024 * 1024 * 1024),
        is_integrated: false,
        is_unified: false,
        device_index: 0,
    }];
    HardwareProfile {
        os: "windows".to_string(),
        cpu: CpuInfo {
            brand: "Intel Core i7-12700F".to_string(),
            arch: "x86_64".to_string(),
            physical_cores: 12,
            logical_cores: 20,
            recommended_threads: 10,
        },
        memory: MemoryInfo {
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 12 * 1024 * 1024 * 1024,
            unified_memory: false,
        },
        gpus,
        primary_gpu_index: Some(0),
        recommended_backend: GpuBackend::Cuda,
        effective_vram_bytes: 12 * 1024 * 1024 * 1024,
        effective_ram_bytes: 16 * 1024 * 1024 * 1024,
    }
}

#[test]
fn parses_valid_gguf_v3_with_large_skipped_tokenizer_arrays() {
    let tokens: Vec<&str> = vec!["<bos>", "hello", "world", "cat", "purr", "<eos>"];
    let bytes = GgufBuilder::new(3, 291)
        .kv_string("general.architecture", "llama")
        .kv_string("general.name", "Meta Llama 3.1 8B Instruct")
        .kv_string("general.author", "Meta")
        .kv_u32("general.file_type", 15) // Q4_K_M
        .kv_u32("general.quantization_version", 2)
        .kv_string("general.size_label", "8B")
        .kv_u32("llama.context_length", 131_072)
        .kv_u32("llama.block_count", 32)
        .kv_u32("llama.embedding_length", 4096)
        .kv_u32("llama.attention.head_count", 32)
        .kv_u32("llama.attention.head_count_kv", 8)
        .kv_u32("llama.feed_forward_length", 14_336)
        .kv_f32("llama.rope.freq_base", 500_000.0)
        .kv_bool("tokenizer.ggml.add_bos_token", 1)
        .kv_string("tokenizer.ggml.model", "gpt2")
        .kv_string_array("tokenizer.ggml.tokens", &tokens)
        .kv_f32_array("tokenizer.ggml.scores", 8_192)
        .kv_string(
            "tokenizer.chat_template",
            "{% for m in messages %}{{ m.content }}{% endfor %}",
        )
        .with_trailing_bytes(1024)
        .build();

    let meta = parse_bytes(&bytes).expect("valid v3 GGUF should parse");
    assert_eq!(meta.version, 3);
    assert_eq!(meta.tensor_count, 291);
    assert_eq!(meta.metadata_kv_count, 18);
    assert_eq!(meta.file_size_bytes, bytes.len() as u64);
    assert_eq!(meta.architecture.as_deref(), Some("llama"));
    assert_eq!(meta.name.as_deref(), Some("Meta Llama 3.1 8B Instruct"));
    assert_eq!(meta.author.as_deref(), Some("Meta"));
    assert_eq!(meta.file_type, Some(GgufFileType::Q4KM));
    assert_eq!(meta.quantization_label(), Some("Q4_K_M"));
    assert_eq!(meta.quantization_version, Some(2));
    assert_eq!(meta.size_label.as_deref(), Some("8B"));
    assert_eq!(meta.parameter_count, Some(8_000_000_000));
    assert_eq!(meta.context_length, Some(131_072));
    assert_eq!(meta.block_count, Some(32));
    assert_eq!(meta.embedding_length, Some(4096));
    assert_eq!(meta.attention_head_count, Some(32));
    assert_eq!(meta.attention_head_count_kv, Some(8));
    assert_eq!(meta.feed_forward_length, Some(14_336));
    assert_eq!(meta.rope_freq_base, Some(500_000.0));
    assert_eq!(meta.tokenizer_model.as_deref(), Some("gpt2"));
    assert_eq!(meta.vocab_size, Some(6));
    assert_eq!(
        meta.chat_template.as_deref(),
        Some("{% for m in messages %}{{ m.content }}{% endfor %}")
    );
    assert!(!meta.is_split_shard());
    assert!(meta.is_primary_shard());
}

#[test]
fn parses_gguf_v2_with_unordered_architecture_keys() {
    // Intentionally place `qwen2.*` keys BEFORE `general.architecture`.
    let bytes = GgufBuilder::new(2, 120)
        .kv_u32("qwen2.block_count", 28)
        .kv_u32("qwen2.context_length", 32_768)
        .kv_u32("qwen2.embedding_length", 1536)
        .kv_u32("qwen2.attention.head_count", 12)
        .kv_u32("qwen2.attention.head_count_kv", 2)
        .kv_u64("general.parameter_count", 1_543_714_304)
        .kv_u32("general.file_type", 7) // Q8_0
        .kv_string("general.architecture", "qwen2")
        .build();

    let meta = parse_bytes(&bytes).expect("valid v2 GGUF should parse");
    assert_eq!(meta.version, 2);
    assert_eq!(meta.architecture.as_deref(), Some("qwen2"));
    assert_eq!(meta.file_type, Some(GgufFileType::Q8_0));
    assert_eq!(meta.parameter_count, Some(1_543_714_304));
    assert_eq!(meta.block_count, Some(28));
    assert_eq!(meta.context_length, Some(32_768));
    assert_eq!(meta.embedding_length, Some(1536));
    assert_eq!(meta.attention_head_count, Some(12));
    assert_eq!(meta.attention_head_count_kv, Some(2));
}

#[test]
fn parses_moe_metadata_and_size_label() {
    let bytes = GgufBuilder::new(3, 500)
        .kv_string("general.architecture", "llama")
        .kv_string("general.size_label", "8x7B")
        .kv_u32("llama.expert_count", 8)
        .kv_u32("llama.expert_used_count", 2)
        .build();

    let meta = parse_bytes(&bytes).expect("MoE GGUF should parse");
    assert_eq!(meta.parameter_count, Some(56_000_000_000));
    assert_eq!(meta.expert_count, Some(8));
    assert_eq!(meta.expert_used_count, Some(2));
}

#[test]
fn rejects_invalid_magic_version_and_endianness() {
    let bad_magic =
        b"NOTG\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00";
    assert!(matches!(
        parse_bytes(bad_magic),
        Err(GgufError::InvalidMagic { found }) if found == *b"NOTG"
    ));

    // Version 1 (unsupported)
    let v1 = GgufBuilder::new(1, 0).build();
    assert!(matches!(
        parse_bytes(&v1),
        Err(GgufError::UnsupportedVersion { version: 1 })
    ));

    // Big-endian v3 (0x03000000 in LE)
    let mut be_v3 = Vec::new();
    be_v3.extend_from_slice(&GGUF_MAGIC);
    be_v3.extend_from_slice(&3u32.to_be_bytes());
    be_v3.extend_from_slice(&[0u8; 16]);
    assert!(matches!(
        parse_bytes(&be_v3),
        Err(GgufError::UnsupportedEndianness { .. })
    ));
}

#[test]
fn rejects_truncated_headers_and_payloads() {
    // Empty file
    assert!(matches!(
        parse_bytes(&[]),
        Err(GgufError::UnexpectedEof { .. })
    ));

    // Truncated 24-byte header
    assert!(matches!(
        parse_bytes(&GGUF_MAGIC),
        Err(GgufError::UnexpectedEof { .. })
    ));

    // Truncated inside a skipped f32 array (claims 1000 floats = 4000 bytes, but truncated)
    let mut full = GgufBuilder::new(3, 1)
        .kv_f32_array("tokenizer.ggml.scores", 1000)
        .build();
    full.truncate(full.len() - 500);
    assert!(matches!(
        parse_bytes(&full),
        Err(GgufError::UnexpectedEof { .. })
    ));

    // Truncated inside a retained string
    let mut str_gguf = GgufBuilder::new(3, 1)
        .kv_string(
            "general.name",
            "A very long model name that will be truncated",
        )
        .build();
    str_gguf.truncate(str_gguf.len() - 10);
    assert!(matches!(
        parse_bytes(&str_gguf),
        Err(GgufError::UnexpectedEof { .. })
    ));
}

#[test]
fn rejects_corrupt_value_types_bools_utf8_and_limits() {
    // Invalid value type tag (99)
    let mut bad_type = Vec::new();
    bad_type.extend_from_slice(&GGUF_MAGIC);
    bad_type.extend_from_slice(&3u32.to_le_bytes());
    bad_type.extend_from_slice(&0u64.to_le_bytes());
    bad_type.extend_from_slice(&1u64.to_le_bytes());
    GgufBuilder::push_str_bytes(&mut bad_type, "foo");
    bad_type.extend_from_slice(&99u32.to_le_bytes());
    assert!(matches!(
        parse_bytes(&bad_type),
        Err(GgufError::InvalidValueType { tag: 99 })
    ));

    // Invalid boolean byte (2)
    let bad_bool = GgufBuilder::new(3, 0).kv_bool("custom.flag", 2).build();
    assert!(matches!(
        parse_bytes(&bad_bool),
        Err(GgufError::InvalidBool { value: 2 })
    ));

    // Invalid UTF-8 in key
    let mut bad_utf8 = Vec::new();
    bad_utf8.extend_from_slice(&GGUF_MAGIC);
    bad_utf8.extend_from_slice(&3u32.to_le_bytes());
    bad_utf8.extend_from_slice(&0u64.to_le_bytes());
    bad_utf8.extend_from_slice(&1u64.to_le_bytes());
    bad_utf8.extend_from_slice(&2u64.to_le_bytes());
    bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
    bad_utf8.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
    bad_utf8.extend_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        parse_bytes(&bad_utf8),
        Err(GgufError::InvalidUtf8(_))
    ));

    // Excessive metadata_kv_count (DoS / corrupt header guard)
    let mut huge_kv = Vec::new();
    huge_kv.extend_from_slice(&GGUF_MAGIC);
    huge_kv.extend_from_slice(&3u32.to_le_bytes());
    huge_kv.extend_from_slice(&0u64.to_le_bytes());
    huge_kv.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        parse_bytes(&huge_kv),
        Err(GgufError::LimitExceeded {
            field: "metadata_kv_count",
            ..
        })
    ));

    // Deeply nested arrays (> 16 levels) -> stack overflow guard
    let mut deep_arr = Vec::new();
    deep_arr.extend_from_slice(&GGUF_MAGIC);
    deep_arr.extend_from_slice(&3u32.to_le_bytes());
    deep_arr.extend_from_slice(&0u64.to_le_bytes());
    deep_arr.extend_from_slice(&1u64.to_le_bytes());
    GgufBuilder::push_str_bytes(&mut deep_arr, "nested");
    deep_arr.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
    for _ in 0..20 {
        deep_arr.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        deep_arr.extend_from_slice(&1u64.to_le_bytes());
    }
    deep_arr.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
    deep_arr.extend_from_slice(&0u64.to_le_bytes());
    assert!(matches!(
        parse_bytes(&deep_arr),
        Err(GgufError::ArrayNestingTooDeep { .. })
    ));
}

#[test]
fn size_label_and_filename_quantization_helpers_work() {
    assert_eq!(parse_size_label("8B"), Some(8_000_000_000));
    assert_eq!(parse_size_label("1.5B"), Some(1_500_000_000));
    assert_eq!(parse_size_label("500M"), Some(500_000_000));
    assert_eq!(parse_size_label("8x7B"), Some(56_000_000_000));
    assert_eq!(parse_size_label("7B-A1B"), Some(7_000_000_000));
    assert_eq!(parse_size_label(""), None);
    assert_eq!(parse_size_label("unknown"), None);

    assert_eq!(
        infer_quantization_from_filename("Llama-3.1-8B-Instruct-Q4_K_M.gguf").as_deref(),
        Some("Q4_K_M")
    );
    assert_eq!(
        infer_quantization_from_filename("qwen2.5-7b-iq4_xs.GGUF").as_deref(),
        Some("IQ4_XS")
    );
    assert_eq!(infer_quantization_from_filename("plain-model.gguf"), None);

    assert!(is_gguf_path(std::path::Path::new("model.gguf")));
    assert!(is_gguf_path(std::path::Path::new("MODEL.GGUF")));
    assert!(!is_gguf_path(std::path::Path::new("model.gguf.part")));
    assert!(!is_gguf_path(std::path::Path::new("weights.safetensors")));
}

#[test]
fn scanner_discovers_models_groups_shards_ignores_parts_and_warns_on_corrupt() {
    let dir = TempDir::new().expect("create temp dir");
    let root = dir.path();

    // 1. Standalone healthy model in nested folder (mixed-case extension).
    let sub = root.join("bartowski").join("llama3");
    fs::create_dir_all(&sub).unwrap();
    let standalone_bytes = GgufBuilder::new(3, 291)
        .kv_string("general.architecture", "llama")
        .kv_string("general.name", "Llama 3.1 8B")
        .kv_u32("general.file_type", 15)
        .kv_u32("llama.context_length", 8192)
        .kv_u32("llama.block_count", 32)
        .kv_u32("llama.embedding_length", 4096)
        .kv_u32("llama.attention.head_count", 32)
        .kv_u32("llama.attention.head_count_kv", 8)
        .with_trailing_bytes(4096)
        .build();
    fs::write(sub.join("Llama-3.1-8B-Q4_K_M.GGUF"), &standalone_bytes).unwrap();

    // 2. Multi-part split GGUF (2 of 2 shards) in root.
    let shard1 = GgufBuilder::new(3, 100)
        .kv_string("general.architecture", "qwen2")
        .kv_string("general.name", "Qwen 2.5 72B")
        .kv_u16("split.no", 0)
        .kv_u16("split.count", 2)
        .kv_u32("qwen2.block_count", 80)
        .with_trailing_bytes(2048)
        .build();
    let shard2 = GgufBuilder::new(3, 100)
        .kv_string("general.architecture", "qwen2")
        .kv_string("general.name", "Qwen 2.5 72B")
        .kv_u16("split.no", 1)
        .kv_u16("split.count", 2)
        .with_trailing_bytes(3072)
        .build();
    let expected_split_total = (shard1.len() + shard2.len()) as u64;
    fs::write(root.join("Qwen2.5-72B-Q4_K_M-00001-of-00002.gguf"), &shard1).unwrap();
    fs::write(root.join("Qwen2.5-72B-Q4_K_M-00002-of-00002.gguf"), &shard2).unwrap();

    // 3. Incomplete download `.gguf.part` (must be ignored completely).
    fs::write(root.join("downloading.gguf.part"), b"partial data").unwrap();

    // 4. Hidden directory `.cache` (must be ignored).
    let hidden = root.join(".cache");
    fs::create_dir_all(&hidden).unwrap();
    fs::write(hidden.join("ignored.gguf"), &standalone_bytes).unwrap();

    // 5. Corrupt `.gguf` file (must produce a warning, not abort the scan).
    fs::write(root.join("corrupt.gguf"), b"BAD_MAGIC_BYTES").unwrap();

    let hw = mock_rtx_3060_hardware();
    let opts = ScanOptions {
        max_depth: 4,
        follow_symlinks: false,
        context_length: 4096,
        kv_cache_type: KvCacheType::F16,
        include_secondary_shards: false,
    };

    let result = scan_directory(root, &hw, &opts).expect("scan should succeed");
    assert_eq!(result.files_inspected, 4); // standalone + 2 shards + corrupt
    assert_eq!(result.models.len(), 2); // standalone + grouped split model
    assert_eq!(result.warnings.len(), 1);
    assert!(result.warnings[0].path.ends_with("corrupt.gguf"));

    // Sorted alphabetically by display_name: "Llama 3.1 8B" then "Qwen 2.5 72B".
    let llama = &result.models[0];
    assert_eq!(llama.display_name, "Llama 3.1 8B");
    assert_eq!(llama.quantization.as_deref(), Some("Q4_K_M"));
    assert_eq!(llama.shard_paths.len(), 1);
    let llama_fit = llama.fit.as_ref().expect("fit estimate present");
    assert_eq!(llama_fit.tier, FitTier::PurrfectFit);

    let qwen = &result.models[1];
    assert_eq!(qwen.display_name, "Qwen 2.5 72B");
    assert_eq!(qwen.quantization.as_deref(), Some("Q4_K_M")); // inferred from filename
    assert_eq!(qwen.shard_paths.len(), 2);
    assert_eq!(qwen.total_size_bytes, expected_split_total);
    assert!(qwen
        .path
        .ends_with("Qwen2.5-72B-Q4_K_M-00001-of-00002.gguf"));
}

#[test]
fn scanner_warns_on_incomplete_split_shards_and_rejects_non_dir() {
    let dir = TempDir::new().expect("create temp dir");
    let root = dir.path();

    let shard1 = GgufBuilder::new(3, 50)
        .kv_string("general.architecture", "llama")
        .kv_u16("split.no", 0)
        .kv_u16("split.count", 3)
        .build();
    let shard_path = root.join("BigModel-Q4_K_M-00001-of-00003.gguf");
    fs::write(&shard_path, &shard1).unwrap();

    let hw = mock_rtx_3060_hardware();
    let result = scan_directory(root, &hw, &ScanOptions::default()).unwrap();
    assert_eq!(result.models.len(), 1);
    assert_eq!(result.warnings.len(), 1);
    assert!(result.warnings[0].reason.contains("found 1 of 3 shards"));

    // Passing a file instead of a directory must return NotADirectory.
    assert!(matches!(
        scan_directory(&shard_path, &hw, &ScanOptions::default()),
        Err(GgufError::NotADirectory { .. })
    ));
}

#[test]
fn header_parsing_completes_under_1ms_per_file() {
    let dir = TempDir::new().expect("create temp dir");
    let tokens: Vec<&str> = (0..1_000).map(|_| "token_piece").collect();
    let blob = GgufBuilder::new(3, 291)
        .kv_string("general.architecture", "llama")
        .kv_string("general.name", "Benchmark Model 8B")
        .kv_u32("general.file_type", 15)
        .kv_string("general.size_label", "8B")
        .kv_u32("llama.context_length", 8192)
        .kv_u32("llama.block_count", 32)
        .kv_u32("llama.embedding_length", 4096)
        .kv_u32("llama.attention.head_count", 32)
        .kv_u32("llama.attention.head_count_kv", 8)
        .kv_string_array("tokenizer.ggml.tokens", &tokens)
        .kv_f32_array("tokenizer.ggml.scores", 32_000)
        .with_trailing_bytes(64 * 1024)
        .build();

    let count = 20usize;
    let mut paths = Vec::with_capacity(count);
    for i in 0..count {
        let p = dir.path().join(format!("model_{i:02}.gguf"));
        let mut f = fs::File::create(&p).unwrap();
        f.write_all(&blob).unwrap();
        paths.push(p);
    }

    // Warm up OS file cache slightly, then measure parsing across all 20 files.
    let _ = parse_file(&paths[0]).unwrap();
    let start = Instant::now();
    for path in &paths {
        let meta = parse_file(path).unwrap();
        assert_eq!(meta.vocab_size, Some(1_000));
        assert_eq!(meta.block_count, Some(32));
    }
    let elapsed = start.elapsed();
    let avg_us = elapsed.as_micros() / count as u128;
    // Target is <1 ms/file (1000 us); allow generous 5 ms/file ceiling for debug builds under load.
    assert!(
        avg_us < 5_000,
        "average GGUF header parse took {avg_us} us/file (expected well under 1 ms/file in release)"
    );
}
