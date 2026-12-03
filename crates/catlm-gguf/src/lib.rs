//! `catlm-gguf`: Zero-dependency streaming GGUF v2/v3 binary header parser and
//! fast local `.gguf` model directory scanner paired with `catlm-core` memory-fit estimation.

pub mod error;
pub mod parser;
pub mod scanner;
pub mod types;

pub use error::{GgufError, Result};
pub use parser::{parse_bytes, parse_file, parse_reader, GGUF_HEADER_MIN_BYTES, GGUF_MAGIC};
pub use scanner::{
    is_gguf_path, scan_directory, LocalModelEntry, ScanOptions, ScanResult, ScanWarning,
};
pub use types::{
    infer_quantization_from_filename, parse_size_label, GgufFileType, GgufMetadata, GgufValueType,
};
