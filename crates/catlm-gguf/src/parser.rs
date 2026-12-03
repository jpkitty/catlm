use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek};
use std::path::Path;

use crate::error::{GgufError, Result};
use crate::types::{parse_size_label, GgufFileType, GgufMetadata, GgufValueType};

/// 4-byte ASCII magic header for GGUF files.
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Minimum valid GGUF v2/v3 header length: magic (4) + version (4) + tensor_count (8) + kv_count (8).
pub const GGUF_HEADER_MIN_BYTES: u64 = 24;

/// Buffered reader size tuned for fast header streaming with minimal RAM footprint (16 KiB).
const READER_BUFFER_BYTES: usize = 16 * 1024;

/// Safety limits protecting against corrupt or malicious GGUF files.
const MAX_TENSOR_COUNT: u64 = 1_000_000;
const MAX_METADATA_KV_COUNT: u64 = 65_536;
const MAX_KEY_BYTES: u64 = 4 * 1024;
const MAX_RETAINED_STRING_BYTES: u64 = 4 * 1024 * 1024;
const MAX_ARRAY_LEN: u64 = 16_000_000;
const MAX_ARRAY_NESTING_DEPTH: usize = 16;

/// Parses GGUF v2/v3 header metadata directly from a file on disk.
///
/// The file handle is closed as soon as the metadata header has been read; tensor payloads are
/// never read into memory.
pub fn parse_file(path: &Path) -> Result<GgufMetadata> {
    let file = File::open(path).map_err(|source| GgufError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file_size_bytes = file
        .metadata()
        .map_err(|source| GgufError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();

    parse_reader(file, file_size_bytes)
}

/// Parses GGUF v2/v3 header metadata from an in-memory byte slice.
pub fn parse_bytes(bytes: &[u8]) -> Result<GgufMetadata> {
    parse_reader(Cursor::new(bytes), bytes.len() as u64)
}

/// Parses GGUF v2/v3 header metadata from any seekable reader.
///
/// `stream_len` must reflect the total available length of the stream in bytes so that seeking
/// over skipped metadata payloads cannot silently jump past EOF.
pub fn parse_reader<R: Read + Seek>(reader: R, stream_len: u64) -> Result<GgufMetadata> {
    let mut r = BoundedReader::new(reader, stream_len);

    // 1. Fixed 24-byte header.
    let magic = r.read_exact_array::<4>("magic header")?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::InvalidMagic { found: magic });
    }

    let version = r.read_u32_le("version")?;
    // Detect big-endian GGUF v2/v3 (version bytes reversed: 0x02000000 or 0x03000000).
    if version == 2u32.swap_bytes() || version == 3u32.swap_bytes() {
        return Err(GgufError::UnsupportedEndianness {
            raw_version: version,
        });
    }
    if version != 2 && version != 3 {
        return Err(GgufError::UnsupportedVersion { version });
    }

    let tensor_count = r.read_u64_le("tensor_count")?;
    if tensor_count > MAX_TENSOR_COUNT {
        return Err(GgufError::LimitExceeded {
            field: "tensor_count",
            value: tensor_count,
            limit: MAX_TENSOR_COUNT,
        });
    }

    let metadata_kv_count = r.read_u64_le("metadata_kv_count")?;
    if metadata_kv_count > MAX_METADATA_KV_COUNT {
        return Err(GgufError::LimitExceeded {
            field: "metadata_kv_count",
            value: metadata_kv_count,
            limit: MAX_METADATA_KV_COUNT,
        });
    }

    // 2. Stream metadata KV pairs, retaining only fields CatLM needs and skipping huge arrays
    // (such as `tokenizer.ggml.tokens` and `tokenizer.ggml.merges`) without allocating them.
    let mut acc = MetadataAccumulator {
        version,
        tensor_count,
        metadata_kv_count,
        file_size_bytes: stream_len,
        ..MetadataAccumulator::default()
    };

    for _ in 0..metadata_kv_count {
        let key = r.read_string(MAX_KEY_BYTES, "metadata key")?;
        let raw_type = r.read_u32_le("metadata value type")?;
        let value_type = GgufValueType::from_u32(raw_type)?;
        acc.consume_kv(&mut r, &key, value_type)?;
    }

    Ok(acc.finalize())
}

/// Architecture-prefixed numeric properties buffered until `general.architecture` is known,
/// since GGUF does not mandate any ordering of KV entries.
#[derive(Debug, Default)]
struct ArchGeometry {
    context_length: Option<u32>,
    block_count: Option<u32>,
    embedding_length: Option<u32>,
    attention_head_count: Option<u32>,
    attention_head_count_kv: Option<u32>,
    feed_forward_length: Option<u32>,
    expert_count: Option<u32>,
    expert_used_count: Option<u32>,
    rope_freq_base: Option<f32>,
}

#[derive(Debug, Default)]
struct MetadataAccumulator {
    version: u32,
    tensor_count: u64,
    metadata_kv_count: u64,
    file_size_bytes: u64,
    architecture: Option<String>,
    name: Option<String>,
    author: Option<String>,
    file_type: Option<GgufFileType>,
    quantization_version: Option<u32>,
    size_label: Option<String>,
    parameter_count: Option<u64>,
    chat_template: Option<String>,
    tokenizer_model: Option<String>,
    vocab_size: Option<u64>,
    split_no: Option<u16>,
    split_count: Option<u16>,
    split_tensors_count: Option<u64>,
    arch_map: HashMap<String, ArchGeometry>,
}

impl MetadataAccumulator {
    fn consume_kv<R: Read + Seek>(
        &mut self,
        r: &mut BoundedReader<R>,
        key: &str,
        value_type: GgufValueType,
    ) -> Result<()> {
        match key {
            "general.architecture" => {
                if let Some(s) = r.read_string_or_skip(value_type, MAX_RETAINED_STRING_BYTES)? {
                    self.architecture = Some(s);
                }
            }
            "general.name" => {
                if let Some(s) = r.read_string_or_skip(value_type, MAX_RETAINED_STRING_BYTES)? {
                    self.name = Some(s);
                }
            }
            "general.author" => {
                if let Some(s) = r.read_string_or_skip(value_type, MAX_RETAINED_STRING_BYTES)? {
                    self.author = Some(s);
                }
            }
            "general.size_label" => {
                if let Some(s) = r.read_string_or_skip(value_type, MAX_RETAINED_STRING_BYTES)? {
                    self.size_label = Some(s);
                }
            }
            "general.file_type" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(code) = u32::try_from(v) {
                        self.file_type = Some(GgufFileType::from_code(code));
                    }
                }
            }
            "general.quantization_version" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(qv) = u32::try_from(v) {
                        self.quantization_version = Some(qv);
                    }
                }
            }
            "general.parameter_count" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    self.parameter_count = Some(v);
                }
            }
            "tokenizer.chat_template" => {
                if let Some(s) = r.read_string_or_skip(value_type, MAX_RETAINED_STRING_BYTES)? {
                    self.chat_template = Some(s);
                }
            }
            "tokenizer.ggml.model" => {
                if let Some(s) = r.read_string_or_skip(value_type, MAX_RETAINED_STRING_BYTES)? {
                    self.tokenizer_model = Some(s);
                }
            }
            "tokenizer.ggml.tokens" => {
                // Capture vocabulary size from the array header, then skip elements in streaming
                // mode without allocating a single token string.
                if value_type == GgufValueType::Array {
                    let len = r.skip_array_returning_len(0)?;
                    self.vocab_size = Some(len);
                } else {
                    r.skip_value(value_type, 0)?;
                }
            }
            "split.no" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(n) = u16::try_from(v) {
                        self.split_no = Some(n);
                    }
                }
            }
            "split.count" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(n) = u16::try_from(v) {
                        self.split_count = Some(n);
                    }
                }
            }
            "split.tensors.count" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    self.split_tensors_count = Some(v);
                }
            }
            _ => {
                if !self.try_consume_arch_key(r, key, value_type)? {
                    r.skip_value(value_type, 0)?;
                }
            }
        }
        Ok(())
    }

    /// Captures `{arch}.<property>` keys without requiring `general.architecture` to appear first.
    /// Returns `Ok(true)` if the key was consumed, `Ok(false)` if the caller should skip its value.
    fn try_consume_arch_key<R: Read + Seek>(
        &mut self,
        r: &mut BoundedReader<R>,
        key: &str,
        value_type: GgufValueType,
    ) -> Result<bool> {
        let Some((prefix, suffix)) = key.split_once('.') else {
            return Ok(false);
        };
        if prefix.is_empty() || prefix == "general" || prefix == "tokenizer" || prefix == "split" {
            return Ok(false);
        }

        match suffix {
            "context_length" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(n) = u32::try_from(v) {
                        self.arch_map
                            .entry(prefix.to_string())
                            .or_default()
                            .context_length = Some(n);
                    }
                }
                Ok(true)
            }
            "block_count" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(n) = u32::try_from(v) {
                        self.arch_map
                            .entry(prefix.to_string())
                            .or_default()
                            .block_count = Some(n);
                    }
                }
                Ok(true)
            }
            "embedding_length" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(n) = u32::try_from(v) {
                        self.arch_map
                            .entry(prefix.to_string())
                            .or_default()
                            .embedding_length = Some(n);
                    }
                }
                Ok(true)
            }
            "attention.head_count" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(n) = u32::try_from(v) {
                        self.arch_map
                            .entry(prefix.to_string())
                            .or_default()
                            .attention_head_count = Some(n);
                    }
                }
                Ok(true)
            }
            "attention.head_count_kv" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(n) = u32::try_from(v) {
                        self.arch_map
                            .entry(prefix.to_string())
                            .or_default()
                            .attention_head_count_kv = Some(n);
                    }
                }
                Ok(true)
            }
            "feed_forward_length" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(n) = u32::try_from(v) {
                        self.arch_map
                            .entry(prefix.to_string())
                            .or_default()
                            .feed_forward_length = Some(n);
                    }
                }
                Ok(true)
            }
            "expert_count" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(n) = u32::try_from(v) {
                        self.arch_map
                            .entry(prefix.to_string())
                            .or_default()
                            .expert_count = Some(n);
                    }
                }
                Ok(true)
            }
            "expert_used_count" => {
                if let Some(v) = r.read_u64_or_skip(value_type)? {
                    if let Ok(n) = u32::try_from(v) {
                        self.arch_map
                            .entry(prefix.to_string())
                            .or_default()
                            .expert_used_count = Some(n);
                    }
                }
                Ok(true)
            }
            "rope.freq_base" => {
                if let Some(v) = r.read_f32_or_skip(value_type)? {
                    self.arch_map
                        .entry(prefix.to_string())
                        .or_default()
                        .rope_freq_base = Some(v);
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn finalize(mut self) -> GgufMetadata {
        let geom = if let Some(ref arch) = self.architecture {
            self.arch_map.remove(arch).unwrap_or_default()
        } else if self.arch_map.len() == 1 {
            // If `general.architecture` was omitted but a single architecture prefix was present,
            // recover its geometry cleanly.
            self.arch_map.into_values().next().unwrap_or_default()
        } else {
            ArchGeometry::default()
        };

        let parameter_count = self
            .parameter_count
            .or_else(|| self.size_label.as_deref().and_then(parse_size_label));

        GgufMetadata {
            version: self.version,
            tensor_count: self.tensor_count,
            metadata_kv_count: self.metadata_kv_count,
            file_size_bytes: self.file_size_bytes,
            architecture: self.architecture,
            name: self.name,
            author: self.author,
            file_type: self.file_type,
            quantization_version: self.quantization_version,
            size_label: self.size_label,
            parameter_count,
            context_length: geom.context_length,
            block_count: geom.block_count,
            embedding_length: geom.embedding_length,
            attention_head_count: geom.attention_head_count,
            attention_head_count_kv: geom.attention_head_count_kv,
            feed_forward_length: geom.feed_forward_length,
            expert_count: geom.expert_count,
            expert_used_count: geom.expert_used_count,
            rope_freq_base: geom.rope_freq_base,
            chat_template: self.chat_template,
            tokenizer_model: self.tokenizer_model,
            vocab_size: self.vocab_size,
            split_no: self.split_no,
            split_count: self.split_count,
            split_tensors_count: self.split_tensors_count,
        }
    }
}

/// Seek-aware buffered reader that tracks exact stream position against `stream_len` so that
/// skipping bytes can never silently seek past EOF.
struct BoundedReader<R: Read + Seek> {
    inner: BufReader<R>,
    pos: u64,
    stream_len: u64,
}

impl<R: Read + Seek> BoundedReader<R> {
    fn new(reader: R, stream_len: u64) -> Self {
        Self {
            inner: BufReader::with_capacity(READER_BUFFER_BYTES, reader),
            pos: 0,
            stream_len,
        }
    }

    fn ensure_available(&self, bytes: u64, context: &'static str) -> Result<()> {
        let end = self
            .pos
            .checked_add(bytes)
            .ok_or(GgufError::UnexpectedEof { context })?;
        if end > self.stream_len {
            return Err(GgufError::UnexpectedEof { context });
        }
        Ok(())
    }

    fn read_exact_array<const N: usize>(&mut self, context: &'static str) -> Result<[u8; N]> {
        self.ensure_available(N as u64, context)?;
        let mut buf = [0u8; N];
        self.inner.read_exact(&mut buf).map_err(|err| {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                GgufError::UnexpectedEof { context }
            } else {
                GgufError::StreamIo(err)
            }
        })?;
        self.pos += N as u64;
        Ok(buf)
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8> {
        Ok(self.read_exact_array::<1>(context)?[0])
    }

    fn read_i8(&mut self, context: &'static str) -> Result<i8> {
        Ok(i8::from_le_bytes(self.read_exact_array::<1>(context)?))
    }

    fn read_u16_le(&mut self, context: &'static str) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_exact_array::<2>(context)?))
    }

    fn read_i16_le(&mut self, context: &'static str) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_exact_array::<2>(context)?))
    }

    fn read_u32_le(&mut self, context: &'static str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact_array::<4>(context)?))
    }

    fn read_i32_le(&mut self, context: &'static str) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_exact_array::<4>(context)?))
    }

    fn read_u64_le(&mut self, context: &'static str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact_array::<8>(context)?))
    }

    fn read_i64_le(&mut self, context: &'static str) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_exact_array::<8>(context)?))
    }

    fn read_f32_le(&mut self, context: &'static str) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_exact_array::<4>(context)?))
    }

    fn read_f64_le(&mut self, context: &'static str) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_exact_array::<8>(context)?))
    }

    fn skip_bytes(&mut self, mut count: u64, context: &'static str) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.ensure_available(count, context)?;
        while count > 0 {
            let step = count.min(i64::MAX as u64);
            self.inner.seek_relative(step as i64)?;
            self.pos += step;
            count -= step;
        }
        Ok(())
    }

    fn read_string(&mut self, max_len: u64, context: &'static str) -> Result<String> {
        let len = self.read_u64_le(context)?;
        if len > max_len {
            return Err(GgufError::LimitExceeded {
                field: context,
                value: len,
                limit: max_len,
            });
        }
        self.ensure_available(len, context)?;
        let len_usize = usize::try_from(len).map_err(|_| GgufError::LimitExceeded {
            field: context,
            value: len,
            limit: max_len,
        })?;
        let mut buf = vec![0u8; len_usize];
        self.inner.read_exact(&mut buf).map_err(|err| {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                GgufError::UnexpectedEof { context }
            } else {
                GgufError::StreamIo(err)
            }
        })?;
        self.pos += len;
        Ok(String::from_utf8(buf)?)
    }

    fn skip_string(&mut self) -> Result<()> {
        let len = self.read_u64_le("skipped string length")?;
        self.skip_bytes(len, "skipped string payload")
    }

    fn read_string_or_skip(
        &mut self,
        value_type: GgufValueType,
        max_len: u64,
    ) -> Result<Option<String>> {
        if value_type == GgufValueType::String {
            Ok(Some(self.read_string(max_len, "metadata string")?))
        } else {
            self.skip_value(value_type, 0)?;
            Ok(None)
        }
    }

    fn read_u64_or_skip(&mut self, value_type: GgufValueType) -> Result<Option<u64>> {
        let val = match value_type {
            GgufValueType::Uint8 => Some(u64::from(self.read_u8("u8 value")?)),
            GgufValueType::Int8 => u64::try_from(self.read_i8("i8 value")?).ok(),
            GgufValueType::Uint16 => Some(u64::from(self.read_u16_le("u16 value")?)),
            GgufValueType::Int16 => u64::try_from(self.read_i16_le("i16 value")?).ok(),
            GgufValueType::Uint32 => Some(u64::from(self.read_u32_le("u32 value")?)),
            GgufValueType::Int32 => u64::try_from(self.read_i32_le("i32 value")?).ok(),
            GgufValueType::Uint64 => Some(self.read_u64_le("u64 value")?),
            GgufValueType::Int64 => u64::try_from(self.read_i64_le("i64 value")?).ok(),
            _ => {
                self.skip_value(value_type, 0)?;
                None
            }
        };
        Ok(val)
    }

    fn read_f32_or_skip(&mut self, value_type: GgufValueType) -> Result<Option<f32>> {
        let val = match value_type {
            GgufValueType::Float32 => Some(self.read_f32_le("f32 value")?),
            GgufValueType::Float64 => Some(self.read_f64_le("f64 value")? as f32),
            GgufValueType::Uint32 => Some(self.read_u32_le("u32 float value")? as f32),
            GgufValueType::Int32 => Some(self.read_i32_le("i32 float value")? as f32),
            _ => {
                self.skip_value(value_type, 0)?;
                None
            }
        };
        Ok(val)
    }

    fn skip_value(&mut self, value_type: GgufValueType, depth: usize) -> Result<()> {
        match value_type {
            GgufValueType::Bool => {
                let b = self.read_u8("bool value")?;
                if b > 1 {
                    return Err(GgufError::InvalidBool { value: b });
                }
                Ok(())
            }
            GgufValueType::String => self.skip_string(),
            GgufValueType::Array => {
                let _ = self.skip_array_returning_len(depth)?;
                Ok(())
            }
            scalar => {
                let byte_len = scalar
                    .fixed_byte_len()
                    .expect("all non-String/non-Array types have a fixed byte width");
                self.skip_bytes(byte_len, "scalar value")
            }
        }
    }

    fn skip_array_returning_len(&mut self, depth: usize) -> Result<u64> {
        if depth >= MAX_ARRAY_NESTING_DEPTH {
            return Err(GgufError::ArrayNestingTooDeep {
                limit: MAX_ARRAY_NESTING_DEPTH,
            });
        }
        let raw_elem_type = self.read_u32_le("array element type")?;
        let elem_type = GgufValueType::from_u32(raw_elem_type)?;
        let len = self.read_u64_le("array length")?;
        if len > MAX_ARRAY_LEN {
            return Err(GgufError::LimitExceeded {
                field: "array_length",
                value: len,
                limit: MAX_ARRAY_LEN,
            });
        }

        if let Some(elem_width) = elem_type.fixed_byte_len() {
            // Fast O(1) seek over numeric/bool arrays (e.g., tokenizer.ggml.scores / token_type).
            let total_bytes = len
                .checked_mul(elem_width)
                .ok_or(GgufError::UnexpectedEof {
                    context: "array byte length overflow",
                })?;
            self.skip_bytes(total_bytes, "fixed-size array payload")?;
            return Ok(len);
        }

        // Variable-length elements (strings or nested arrays): stream-skip without allocating.
        for _ in 0..len {
            self.skip_value(elem_type, depth + 1)?;
        }
        Ok(len)
    }
}
