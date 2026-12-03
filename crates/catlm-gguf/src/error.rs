use std::path::PathBuf;

use thiserror::Error;

/// Unified result alias for `catlm-gguf`.
pub type Result<T> = std::result::Result<T, GgufError>;

/// Errors returned while parsing GGUF headers or scanning local model directories.
#[derive(Debug, Error)]
pub enum GgufError {
    /// Failed to open, read, or inspect a file or directory.
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Generic stream I/O error when parsing from an in-memory or abstract reader.
    #[error("stream I/O error: {0}")]
    StreamIo(#[from] std::io::Error),

    /// File does not begin with the 4-byte `GGUF` magic header.
    #[error("invalid GGUF magic bytes: expected \"GGUF\", found {found:?}")]
    InvalidMagic { found: [u8; 4] },

    /// GGUF version is not supported (only v2 and v3 little-endian are supported).
    #[error("unsupported GGUF version: {version} (supported: 2, 3)")]
    UnsupportedVersion { version: u32 },

    /// File appears to be big-endian GGUF (byte-swapped version field).
    #[error("big-endian GGUF files are not supported (raw version: 0x{raw_version:08x})")]
    UnsupportedEndianness { raw_version: u32 },

    /// Encountered an unknown GGUF metadata value type tag.
    #[error("invalid GGUF value type tag: {tag}")]
    InvalidValueType { tag: u32 },

    /// Encountered a GGUF boolean byte that is neither `0` nor `1`.
    #[error("invalid GGUF boolean value: {value} (expected 0 or 1)")]
    InvalidBool { value: u8 },

    /// Encountered invalid UTF-8 in a GGUF metadata key or retained string value.
    #[error("invalid UTF-8 in GGUF string: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),

    /// Stream ended before the declared header, key, string, or array payload completed.
    #[error("unexpected end of GGUF stream: {context}")]
    UnexpectedEof { context: &'static str },

    /// A header count or field length exceeded safety limits (likely corrupt or malicious file).
    #[error("GGUF safety limit exceeded for {field}: value {value} > limit {limit}")]
    LimitExceeded {
        field: &'static str,
        value: u64,
        limit: u64,
    },

    /// Nested array depth exceeded the maximum allowed recursion limit.
    #[error("GGUF array nesting depth exceeded limit ({limit})")]
    ArrayNestingTooDeep { limit: usize },

    /// Target scan path is not a directory.
    #[error("scan path is not a directory: {path}")]
    NotADirectory { path: PathBuf },
}
