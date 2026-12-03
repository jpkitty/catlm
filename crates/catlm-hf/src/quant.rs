use std::path::Path;

use crate::error::{HfError, Result};

/// Known GGUF quantization tokens ordered from longest/most-specific to shortest so
/// substring/token matching never truncates `Q4_K_M` to `Q4_K` or `IQ4_XS` to `IQ4`.
const KNOWN_QUANTS: &[&str] = &[
    "Q8_K_XL",
    "Q6_K_XL",
    "Q6_K_L",
    "Q5_K_XL",
    "Q5_K_L",
    "Q5_K_M",
    "Q5_K_S",
    "Q4_K_XL",
    "Q4_K_L",
    "Q4_K_M",
    "Q4_K_S",
    "Q3_K_XL",
    "Q3_K_L",
    "Q3_K_M",
    "Q3_K_S",
    "Q2_K_L",
    "Q2_K_S",
    "Q2_K_XS",
    "IQ4_NL",
    "IQ4_XS",
    "IQ3_XXS",
    "IQ3_XS",
    "IQ3_M",
    "IQ3_S",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_M",
    "IQ2_S",
    "IQ1_M",
    "IQ1_S",
    "MXFP4_MOE",
    "MXFP4",
    "TQ2_0",
    "TQ1_0",
    "Q8_0",
    "Q6_K",
    "Q5_K",
    "Q5_1",
    "Q5_0",
    "Q4_K",
    "Q4_1",
    "Q4_0",
    "Q3_K",
    "Q2_K",
    "BF16",
    "FP16",
    "F16",
    "F32",
    "FP32",
];

/// Windows reserved device filenames (case-insensitive, stem only).
const WINDOWS_RESERVED_NAMES: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// Returns `true` if `path` ends with `.gguf` (case-insensitive).
pub fn is_gguf_file(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".gguf")
}

/// Extracts and normalizes the GGUF quantization tag (e.g., `"Q4_K_M"`, `"IQ4_XS"`, `"Q8_0"`)
/// from a repository filename.
pub fn extract_quantization(filename: &str) -> Option<String> {
    let base = Path::new(filename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(filename);
    let stem = base
        .strip_suffix(".gguf")
        .or_else(|| base.strip_suffix(".GGUF"))
        .unwrap_or(base);

    let upper = stem.to_ascii_uppercase();

    // Split on common delimiters (`.`, `-`, `/`, whitespace) while keeping `_` intact
    // because quantization tags contain underscores (`Q4_K_M`, `IQ3_XXS`).
    let tokens: Vec<&str> = upper
        .split(['.', '-', '/', '\\', ' '])
        .filter(|t| !t.is_empty())
        .collect();

    // First pass: exact token match against known quants (highest precision).
    for quant in KNOWN_QUANTS {
        if tokens.contains(quant) {
            return Some((*quant).to_string());
        }
    }

    // Second pass: underscore-delimited suffix/segment match (e.g. `model_Q4_K_M` or
    // `model_Q4_K_M_00001_of_00002`).
    for quant in KNOWN_QUANTS {
        if let Some(idx) = upper.find(quant) {
            let before_ok = idx == 0
                || matches!(
                    upper.as_bytes()[idx - 1],
                    b'-' | b'.' | b'_' | b'/' | b'\\' | b' '
                );
            let after_idx = idx + quant.len();
            let after_ok = after_idx == upper.len()
                || matches!(
                    upper.as_bytes()[after_idx],
                    b'-' | b'.' | b'_' | b'/' | b'\\' | b' '
                );
            if before_ok && after_ok {
                return Some((*quant).to_string());
            }
        }
    }

    None
}

/// Validates a Hugging Face `owner/repo` identifier.
pub fn validate_repo_id(repo_id: &str) -> Result<(&str, &str)> {
    let trimmed = repo_id.trim();
    let mut parts = trimmed.split('/');
    let owner = parts.next().unwrap_or("");
    let name = parts.next().unwrap_or("");
    if owner.is_empty() || name.is_empty() || parts.next().is_some() {
        return Err(HfError::InvalidRepoId(repo_id.to_string()));
    }
    let valid_part = |s: &str| {
        !s.starts_with('.')
            && s != ".."
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    };
    if !valid_part(owner) || !valid_part(name) {
        return Err(HfError::InvalidRepoId(repo_id.to_string()));
    }
    Ok((owner, name))
}

/// Sanitizes a repository relative filename (`rfilename`) into a safe, flat local filename
/// free of path traversal, null bytes, and Windows-illegal characters.
pub fn sanitize_local_filename(rfilename: &str) -> Result<String> {
    let trimmed = rfilename.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(HfError::InvalidFilename(rfilename.to_string()));
    }

    // Reject path traversal segments anywhere in the input.
    for segment in trimmed.split(['/', '\\']) {
        if segment == ".." {
            return Err(HfError::InvalidFilename(rfilename.to_string()));
        }
    }

    // Take the final path segment (flattening nested repo folders like `Q4_K_M/model.gguf`).
    let leaf = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .trim();

    if leaf.is_empty() || leaf == "." || leaf == ".." {
        return Err(HfError::InvalidFilename(rfilename.to_string()));
    }

    // Replace any Windows-illegal or control characters with `_`.
    let mut cleaned: String = leaf
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
                '_'
            } else {
                c
            }
        })
        .collect();

    // Windows forbids trailing dots or spaces in filenames.
    while cleaned.ends_with(['.', ' ']) {
        cleaned.pop();
    }

    if cleaned.is_empty() {
        return Err(HfError::InvalidFilename(rfilename.to_string()));
    }

    let stem_upper = Path::new(&cleaned)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_uppercase();
    if WINDOWS_RESERVED_NAMES.contains(&stem_upper.as_str()) {
        cleaned.insert(0, '_');
    }

    Ok(cleaned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_common_quantization_tags() {
        assert_eq!(
            extract_quantization("Qwen2.5-7B-Instruct-Q4_K_M.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            extract_quantization("DeepSeek-R1-Distill-Qwen-7B-IQ4_XS.gguf").as_deref(),
            Some("IQ4_XS")
        );
        assert_eq!(
            extract_quantization("Q8_0/llama-3.2-3b.q8_0.gguf").as_deref(),
            Some("Q8_0")
        );
        assert_eq!(
            extract_quantization("model_bf16-00001-of-00002.gguf").as_deref(),
            Some("BF16")
        );
        assert_eq!(
            extract_quantization("model-IQ3_XXS.gguf").as_deref(),
            Some("IQ3_XXS")
        );
        assert_eq!(extract_quantization("plain-weights.gguf"), None);
    }

    #[test]
    fn validates_repo_ids() {
        assert_eq!(
            validate_repo_id("Qwen/Qwen2.5-7B-Instruct-GGUF").unwrap(),
            ("Qwen", "Qwen2.5-7B-Instruct-GGUF")
        );
        assert!(validate_repo_id("single-part").is_err());
        assert!(validate_repo_id("../escape/repo").is_err());
        assert!(validate_repo_id("owner/repo/extra").is_err());
        assert!(validate_repo_id("owner/bad repo").is_err());
    }

    #[test]
    fn sanitizes_filenames_across_platforms() {
        assert_eq!(
            sanitize_local_filename("Q4_K_M/qwen2.5-7b-q4_k_m.gguf").unwrap(),
            "qwen2.5-7b-q4_k_m.gguf"
        );
        assert!(sanitize_local_filename("../../etc/passwd").is_err());
        assert!(sanitize_local_filename("a/../b.gguf").is_err());
        assert!(sanitize_local_filename("").is_err());
        assert_eq!(
            sanitize_local_filename("model:v1?.gguf").unwrap(),
            "model_v1_.gguf"
        );
        assert_eq!(sanitize_local_filename("CON.gguf").unwrap(), "_CON.gguf");
    }
}
