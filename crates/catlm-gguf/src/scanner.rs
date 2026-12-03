use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

use catlm_core::{estimate_model_fit, FitEstimate, HardwareProfile, KvCacheType};
use serde::{Deserialize, Serialize};

use crate::error::{GgufError, Result};
use crate::parser::parse_file;
use crate::types::{infer_quantization_from_filename, GgufMetadata};

/// Configuration options for [`scan_directory`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanOptions {
    /// Maximum subdirectory recursion depth (`0` scans only the root directory).
    pub max_depth: usize,
    /// Whether to follow symbolic links when walking directories (disabled by default to avoid loops).
    pub follow_symlinks: bool,
    /// Target context length (`-c`) used when computing [`FitEstimate`] for each discovered model.
    pub context_length: u32,
    /// KV cache quantization format used when computing [`FitEstimate`].
    pub kv_cache_type: KvCacheType,
    /// If `false` (default), multi-part split GGUF shards (`split.count > 1`) are grouped into a
    /// single [`LocalModelEntry`] with combined `total_size_bytes`.
    pub include_secondary_shards: bool,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            max_depth: 4,
            follow_symlinks: false,
            context_length: 4096,
            kv_cache_type: KvCacheType::F16,
            include_secondary_shards: false,
        }
    }
}

/// A discovered local `.gguf` model paired with its parsed header metadata and memory-fit estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalModelEntry {
    /// Path to the model file (or primary shard `split.no == 0` for multi-part GGUF models).
    pub path: PathBuf,
    /// File name of `path`.
    pub file_name: String,
    /// Human-friendly display name (`general.name` if present, otherwise cleaned file stem).
    pub display_name: String,
    /// Canonical quantization label (`general.file_type`, or inferred from filename).
    pub quantization: Option<String>,
    /// Total model weight size in bytes (sum of all discovered shards for split models).
    pub total_size_bytes: u64,
    /// All file paths belonging to this model (1 entry for standalone files, N for split shards).
    pub shard_paths: Vec<PathBuf>,
    /// Last modification timestamp in Unix seconds, if available from filesystem metadata.
    pub modified_unix_secs: Option<u64>,
    /// Parsed GGUF header metadata.
    pub metadata: GgufMetadata,
    /// Hardware memory-fit estimate from `catlm-core`, if computable.
    pub fit: Option<FitEstimate>,
}

/// Non-fatal issue encountered while scanning a directory (e.g., corrupt `.gguf` header or
/// unreadable subdirectory).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanWarning {
    pub path: PathBuf,
    pub reason: String,
}

/// Output of [`scan_directory`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanResult {
    /// Discovered valid GGUF models, sorted deterministically by display name then path.
    pub models: Vec<LocalModelEntry>,
    /// Non-fatal warnings for corrupt/truncated `.gguf` files, missing shards, or unreadable dirs.
    pub warnings: Vec<ScanWarning>,
    /// Total number of `.gguf` files whose headers were inspected.
    pub files_inspected: usize,
    /// Wall-clock scan duration in milliseconds.
    pub elapsed_ms: u64,
}

struct DiscoveredFile {
    path: PathBuf,
    file_name: String,
    modified_unix_secs: Option<u64>,
    metadata: GgufMetadata,
}

/// Scans `root` for `.gguf` files, parses each header, optionally groups multi-part shards, and
/// computes `catlm_core::estimate_model_fit` against `hardware`.
///
/// Corrupt or unreadable `.gguf` files are recorded in [`ScanResult::warnings`] rather than
/// aborting the scan.
pub fn scan_directory(
    root: &Path,
    hardware: &HardwareProfile,
    options: &ScanOptions,
) -> Result<ScanResult> {
    let started = Instant::now();

    let root_meta = fs::metadata(root).map_err(|source| GgufError::Io {
        path: root.to_path_buf(),
        source,
    })?;
    if !root_meta.is_dir() {
        return Err(GgufError::NotADirectory {
            path: root.to_path_buf(),
        });
    }

    let mut warnings = Vec::new();
    let mut discovered = Vec::new();
    let mut files_inspected = 0usize;

    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
    if options.follow_symlinks {
        if let Ok(canon) = fs::canonicalize(root) {
            visited_dirs.insert(canon);
        }
    }

    // Iterative DFS stack avoids recursion stack overflow on deep directory trees.
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.to_path_buf(), 0)];

    while let Some((dir, depth)) = stack.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) => {
                warnings.push(ScanWarning {
                    path: dir,
                    reason: format!("failed to read directory: {err}"),
                });
                continue;
            }
        };

        for entry_res in entries {
            let entry = match entry_res {
                Ok(entry) => entry,
                Err(err) => {
                    warnings.push(ScanWarning {
                        path: dir.clone(),
                        reason: format!("failed to read directory entry: {err}"),
                    });
                    continue;
                }
            };

            let path = entry.path();
            let file_type = match entry.file_type() {
                Ok(ft) => ft,
                Err(err) => {
                    warnings.push(ScanWarning {
                        path,
                        reason: format!("failed to inspect file type: {err}"),
                    });
                    continue;
                }
            };

            let (is_dir, is_file) = if file_type.is_symlink() {
                if !options.follow_symlinks {
                    continue;
                }
                match fs::metadata(&path) {
                    Ok(meta) => (meta.is_dir(), meta.is_file()),
                    Err(err) => {
                        warnings.push(ScanWarning {
                            path,
                            reason: format!("broken or unreadable symlink: {err}"),
                        });
                        continue;
                    }
                }
            } else {
                (file_type.is_dir(), file_type.is_file())
            };

            if is_dir {
                if depth >= options.max_depth {
                    continue;
                }
                if is_hidden_name(&entry.file_name()) {
                    continue;
                }
                if options.follow_symlinks {
                    match fs::canonicalize(&path) {
                        Ok(canon) => {
                            if !visited_dirs.insert(canon) {
                                continue;
                            }
                        }
                        Err(err) => {
                            warnings.push(ScanWarning {
                                path,
                                reason: format!(
                                    "failed to canonicalize symlinked directory: {err}"
                                ),
                            });
                            continue;
                        }
                    }
                }
                stack.push((path, depth + 1));
                continue;
            }

            if !is_file || !is_gguf_path(&path) {
                continue;
            }

            files_inspected += 1;
            match parse_file(&path) {
                Ok(metadata) => {
                    let modified_unix_secs = fs::metadata(&path)
                        .ok()
                        .and_then(|m| m.modified().ok())
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs());
                    let file_name = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    discovered.push(DiscoveredFile {
                        path,
                        file_name,
                        modified_unix_secs,
                        metadata,
                    });
                }
                Err(err) => {
                    warnings.push(ScanWarning {
                        path,
                        reason: err.to_string(),
                    });
                }
            }
        }
    }

    let mut models = build_model_entries(discovered, hardware, options, &mut warnings);
    models.sort_by(|a, b| {
        a.display_name
            .to_ascii_lowercase()
            .cmp(&b.display_name.to_ascii_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    warnings.sort_by(|a, b| a.path.cmp(&b.path));

    Ok(ScanResult {
        models,
        warnings,
        files_inspected,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

/// Returns `true` if `path` has a `.gguf` extension (case-insensitive).
///
/// Incomplete download files such as `model.gguf.part` have extension `.part` and return `false`.
pub fn is_gguf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

fn is_hidden_name(name: &std::ffi::OsStr) -> bool {
    name.to_string_lossy().starts_with('.')
}

fn build_model_entries(
    discovered: Vec<DiscoveredFile>,
    hardware: &HardwareProfile,
    options: &ScanOptions,
    warnings: &mut Vec<ScanWarning>,
) -> Vec<LocalModelEntry> {
    if options.include_secondary_shards {
        return discovered
            .into_iter()
            .map(|f| {
                let size = f.metadata.file_size_bytes;
                let shards = vec![f.path.clone()];
                make_entry(f, size, shards, hardware, options)
            })
            .collect();
    }

    let mut standalone = Vec::new();
    let mut split_groups: BTreeMap<(PathBuf, String, u16), Vec<DiscoveredFile>> = BTreeMap::new();

    for file in discovered {
        if file.metadata.is_split_shard() {
            let split_count = file.metadata.split_count.unwrap_or(1);
            let parent = file.path.parent().unwrap_or(Path::new("")).to_path_buf();
            let stem_key = normalize_split_stem(&file.file_name);
            split_groups
                .entry((parent, stem_key, split_count))
                .or_default()
                .push(file);
        } else {
            standalone.push(file);
        }
    }

    let mut models = Vec::with_capacity(standalone.len() + split_groups.len());

    for file in standalone {
        let size = file.metadata.file_size_bytes;
        let shards = vec![file.path.clone()];
        models.push(make_entry(file, size, shards, hardware, options));
    }

    for ((_, _, expected_count), mut group) in split_groups {
        group.sort_by(|a, b| {
            a.metadata
                .split_no
                .unwrap_or(u16::MAX)
                .cmp(&b.metadata.split_no.unwrap_or(u16::MAX))
                .then_with(|| a.path.cmp(&b.path))
        });

        let total_size_bytes = group.iter().fold(0u64, |acc, f| {
            acc.saturating_add(f.metadata.file_size_bytes)
        });
        let shard_paths: Vec<PathBuf> = group.iter().map(|f| f.path.clone()).collect();
        let primary = group.remove(0);

        if shard_paths.len() < usize::from(expected_count) {
            warnings.push(ScanWarning {
                path: primary.path.clone(),
                reason: format!(
                    "incomplete split GGUF model: found {} of {} shards",
                    shard_paths.len(),
                    expected_count
                ),
            });
        }

        models.push(make_entry(
            primary,
            total_size_bytes,
            shard_paths,
            hardware,
            options,
        ));
    }

    models
}

fn make_entry(
    file: DiscoveredFile,
    total_size_bytes: u64,
    shard_paths: Vec<PathBuf>,
    hardware: &HardwareProfile,
    options: &ScanOptions,
) -> LocalModelEntry {
    let quantization = file
        .metadata
        .quantization_label()
        .map(str::to_string)
        .or_else(|| infer_quantization_from_filename(&file.file_name));

    let display_name = file
        .metadata
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| normalize_split_stem(&file.file_name));

    let effective_ctx = match file.metadata.context_length {
        Some(model_max) if model_max > 0 => options.context_length.min(model_max).max(1),
        _ => options.context_length.max(1),
    };

    let fit = if total_size_bytes > 0 {
        let spec =
            file.metadata
                .to_memory_spec(total_size_bytes, effective_ctx, options.kv_cache_type);
        estimate_model_fit(hardware, &spec).ok()
    } else {
        None
    };

    LocalModelEntry {
        path: file.path,
        file_name: file.file_name,
        display_name,
        quantization,
        total_size_bytes,
        shard_paths,
        modified_unix_secs: file.modified_unix_secs,
        metadata: file.metadata,
        fit,
    }
}

/// Strips the `.gguf` extension and any trailing `-00001-of-00003` split-shard suffix.
fn normalize_split_stem(file_name: &str) -> String {
    let stem = file_name
        .rsplit_once('.')
        .map(|(s, _)| s)
        .unwrap_or(file_name);

    // Match trailing `-<digits>-of-<digits>` (case-insensitive).
    let lower = stem.to_ascii_lowercase();
    if let Some(of_idx) = lower.rfind("-of-") {
        let after_of = &stem[of_idx + 4..];
        let before_of = &stem[..of_idx];
        if !after_of.is_empty() && after_of.bytes().all(|b| b.is_ascii_digit()) {
            if let Some(dash_idx) = before_of.rfind('-') {
                let shard_digits = &before_of[dash_idx + 1..];
                if !shard_digits.is_empty()
                    && shard_digits.bytes().all(|b| b.is_ascii_digit())
                    && dash_idx > 0
                {
                    return stem[..dash_idx].to_string();
                }
            }
        }
    }

    stem.to_string()
}
