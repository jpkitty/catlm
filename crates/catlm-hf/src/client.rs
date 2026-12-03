use std::time::Duration;

use catlm_core::{estimate_model_fit, HardwareProfile, KvCacheType, ModelMemorySpec};
use reqwest::header::{AUTHORIZATION, USER_AGENT};
use serde::Deserialize;

use crate::error::{HfError, Result};
use crate::quant::{extract_quantization, is_gguf_file, sanitize_local_filename, validate_repo_id};
use crate::types::{HfGgufFile, HfRepoFiles, HfRepoSummary, HfSearchQuery, HfSort};

/// Default Hugging Face Hub base URL.
pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";

/// Configuration for [`HfClient`].
#[derive(Debug, Clone)]
pub struct HfClientConfig {
    /// Base URL of the Hugging Face Hub (or mirror / local mock server in tests).
    pub base_url: String,
    /// Optional Bearer token for gated repositories (`hf_...`).
    pub token: Option<String>,
    /// User-Agent header sent with API requests.
    pub user_agent: String,
    /// Timeout for JSON metadata API calls.
    pub request_timeout: Duration,
}

impl Default for HfClientConfig {
    fn default() -> Self {
        let env_token = std::env::var("HF_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            base_url: DEFAULT_HF_BASE_URL.to_string(),
            token: env_token,
            user_agent: format!("CatLM/{}", env!("CARGO_PKG_VERSION")),
            request_timeout: Duration::from_secs(30),
        }
    }
}

/// Async client for querying Hugging Face Hub GGUF repositories and file metadata.
#[derive(Debug, Clone)]
pub struct HfClient {
    http: reqwest::Client,
    config: HfClientConfig,
}

impl HfClient {
    /// Creates a new [`HfClient`] with the given configuration.
    pub fn new(config: HfClientConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(config.request_timeout)
            .build()?;
        Ok(Self { http, config })
    }

    /// Creates a new [`HfClient`] using [`HfClientConfig::default()`].
    pub fn with_defaults() -> Result<Self> {
        Self::new(HfClientConfig::default())
    }

    /// Returns the normalized base URL (without trailing slash).
    pub fn base_url(&self) -> &str {
        self.config.base_url.trim_end_matches('/')
    }

    /// Builds the direct resolve download URL for a file in a repository.
    pub fn resolve_download_url(&self, repo_id: &str, revision: &str, rfilename: &str) -> String {
        let encoded_path = encode_url_path_segments(rfilename);
        let encoded_rev = encode_url_segment(revision);
        format!(
            "{}/{}/resolve/{}/{}?download=true",
            self.base_url(),
            repo_id.trim(),
            encoded_rev,
            encoded_path
        )
    }

    /// Searches Hugging Face Hub for repositories tagged with `gguf`.
    pub async fn search_gguf_repos(&self, query: &HfSearchQuery) -> Result<Vec<HfRepoSummary>> {
        let limit = query.limit.unwrap_or(20).clamp(1, 50);
        let sort = query.sort.unwrap_or(HfSort::Downloads);

        let url = format!("{}/api/models", self.base_url());
        let mut params: Vec<(&str, String)> = vec![
            ("filter", "gguf".to_string()),
            ("sort", sort.as_api_param().to_string()),
            ("direction", "-1".to_string()),
            ("limit", limit.to_string()),
        ];

        let trimmed_q = query.query.trim();
        if !trimmed_q.is_empty() {
            params.push(("search", trimmed_q.to_string()));
        }
        if let Some(author) = query
            .author
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            params.push(("author", author.to_string()));
        }

        let mut req = self
            .http
            .get(&url)
            .query(&params)
            .header(USER_AGENT, &self.config.user_agent);
        if let Some(ref token) = self.config.token {
            req = req.header(AUTHORIZATION, format!("Bearer {token}"));
        }

        let resp = req.send().await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(HfError::ApiStatus {
                status: status.as_u16(),
                url,
                body: truncate_error_body(&body),
            });
        }

        let raw: Vec<RawHfModel> = resp.json().await?;
        let summaries = raw
            .into_iter()
            .filter_map(|item| {
                let repo_id = item.id?;
                let (fallback_author, name) = match repo_id.split_once('/') {
                    Some((a, n)) => (a.to_string(), n.to_string()),
                    None => (String::new(), repo_id.clone()),
                };
                let author = item
                    .author
                    .filter(|a| !a.is_empty())
                    .unwrap_or(fallback_author);
                Some(HfRepoSummary {
                    repo_id,
                    author,
                    name,
                    downloads: item.downloads.unwrap_or(0),
                    likes: item.likes.unwrap_or(0),
                    tags: item.tags.unwrap_or_default(),
                    last_modified: item.last_modified,
                    gated: item.gated,
                    pipeline_tag: item.pipeline_tag,
                })
            })
            .collect();

        Ok(summaries)
    }

    /// Lists all `.gguf` files in a Hugging Face repository with LFS size, SHA-256,
    /// extracted quantization tag, and optional hardware fit estimates.
    pub async fn list_repo_gguf_files(
        &self,
        repo_id: &str,
        revision: Option<&str>,
        hardware: Option<&HardwareProfile>,
        context_length: u32,
        kv_cache_type: KvCacheType,
    ) -> Result<HfRepoFiles> {
        let (owner, name) = validate_repo_id(repo_id)?;
        let normalized_repo = format!("{owner}/{name}");
        let rev = revision
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("main");

        let url = format!(
            "{}/api/models/{}/{}/tree/{}",
            self.base_url(),
            owner,
            name,
            encode_url_segment(rev)
        );

        let mut req = self
            .http
            .get(&url)
            .query(&[("recursive", "true")])
            .header(USER_AGENT, &self.config.user_agent);
        if let Some(ref token) = self.config.token {
            req = req.header(AUTHORIZATION, format!("Bearer {token}"));
        }

        let resp = req.send().await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(HfError::ApiStatus {
                status: status.as_u16(),
                url,
                body: truncate_error_body(&body),
            });
        }

        let entries: Vec<RawTreeEntry> = resp.json().await?;
        let mut files = Vec::new();
        let ctx = context_length.max(256);

        for entry in entries {
            if entry.entry_type.as_deref() != Some("file") {
                continue;
            }
            if !is_gguf_file(&entry.path) {
                continue;
            }
            let Ok(local_filename) = sanitize_local_filename(&entry.path) else {
                continue;
            };

            let size_bytes = entry
                .lfs
                .as_ref()
                .and_then(|l| l.size)
                .or(entry.size)
                .unwrap_or(0);

            let sha256 = entry
                .lfs
                .as_ref()
                .and_then(|l| l.oid.as_deref())
                .and_then(normalize_sha256);

            let quantization = extract_quantization(&entry.path);
            let download_url = self.resolve_download_url(&normalized_repo, rev, &entry.path);

            let fit = if let (Some(hw), true) = (hardware, size_bytes > 0) {
                let mut spec = ModelMemorySpec::from_file_size(size_bytes, ctx);
                spec.kv_cache_type = kv_cache_type;
                estimate_model_fit(hw, &spec).ok()
            } else {
                None
            };

            files.push(HfGgufFile {
                repo_id: normalized_repo.clone(),
                revision: rev.to_string(),
                rfilename: entry.path,
                local_filename,
                size_bytes,
                sha256,
                quantization,
                download_url,
                fit,
            });
        }

        files.sort_by(|a, b| {
            a.size_bytes
                .cmp(&b.size_bytes)
                .then_with(|| a.rfilename.cmp(&b.rfilename))
        });

        Ok(HfRepoFiles {
            repo_id: normalized_repo,
            revision: rev.to_string(),
            files,
        })
    }
}

#[derive(Debug, Deserialize)]
struct RawHfModel {
    id: Option<String>,
    author: Option<String>,
    downloads: Option<u64>,
    likes: Option<u64>,
    tags: Option<Vec<String>>,
    #[serde(rename = "lastModified")]
    last_modified: Option<String>,
    #[serde(default, deserialize_with = "deserialize_hf_gated")]
    gated: bool,
    pipeline_tag: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawTreeEntry {
    #[serde(rename = "type")]
    entry_type: Option<String>,
    path: String,
    size: Option<u64>,
    lfs: Option<RawLfsInfo>,
}

#[derive(Debug, Deserialize)]
struct RawLfsInfo {
    oid: Option<String>,
    size: Option<u64>,
}

/// Hugging Face returns `gated` as `false`, `true`, `"auto"`, `"manual"`, or omitted.
fn deserialize_hf_gated<'de, D>(deserializer: D) -> std::result::Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value: Option<serde_json::Value> = Option::deserialize(deserializer)?;
    Ok(match value {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => b,
        Some(serde_json::Value::String(s)) => !s.is_empty() && !s.eq_ignore_ascii_case("false"),
        Some(_) => true,
    })
}

fn normalize_sha256(oid: &str) -> Option<String> {
    let trimmed = oid.trim().strip_prefix("sha256:").unwrap_or(oid.trim());
    if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(trimmed.to_ascii_lowercase())
    } else {
        None
    }
}

fn encode_url_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        let unreserved = byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~');
        if unreserved {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn encode_url_path_segments(path: &str) -> String {
    path.split('/')
        .map(encode_url_segment)
        .collect::<Vec<_>>()
        .join("/")
}

fn truncate_error_body(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.chars().count() <= 240 {
        trimmed.to_string()
    } else {
        let prefix: String = trimmed.chars().take(240).collect();
        format!("{prefix}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate_error_body_is_utf8_safe() {
        let multibyte = "🐱".repeat(300);
        let truncated = truncate_error_body(&multibyte);
        assert!(truncated.ends_with("..."));
        assert_eq!(truncated.chars().count(), 243);
    }
}
