use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use catlm_core::config::KvCacheType;
use directories::ProjectDirs;

use crate::error::{EngineError, Result};
use crate::types::{EngineConfig, LoadOptions};

/// Environment variable that overrides `llama-server` binary discovery.
pub const ENV_LLAMA_SERVER_BIN: &str = "CATLM_LLAMA_SERVER_BIN";

/// Platform-specific executable filename for `llama-server`.
#[cfg(windows)]
pub const LLAMA_SERVER_BIN_NAME: &str = "llama-server.exe";

/// Platform-specific executable filename for `llama-server`.
#[cfg(not(windows))]
pub const LLAMA_SERVER_BIN_NAME: &str = "llama-server";

/// Returns the default managed directory where CatLM downloads and updates `llama-server`
/// and its companion shared libraries (`<data_local_dir>/bin`).
pub fn default_managed_bin_dir() -> PathBuf {
    if let Some(dirs) = ProjectDirs::from("ai", "catlm", "CatLM") {
        dirs.data_local_dir().join("bin")
    } else {
        PathBuf::from("bin")
    }
}

/// Resolves the `llama-server` executable using the following precedence order:
/// 1. `config.binary_path` (explicit override)
/// 2. `CATLM_LLAMA_SERVER_BIN` environment variable
/// 3. `config.extra_search_dirs`
/// 4. Platform app data directory (`<data_local_dir>/bin/llama-server[.exe]`)
/// 5. Current executable's directory (and `<exe_dir>/binaries/`)
/// 6. System `PATH`
pub fn resolve_binary(config: &EngineConfig) -> Result<PathBuf> {
    let mut searched = Vec::new();

    if let Some(explicit) = &config.binary_path {
        if is_executable_file(explicit) {
            return Ok(explicit.clone());
        }
        searched.push(explicit.clone());
    }

    if let Some(env_val) = env::var_os(ENV_LLAMA_SERVER_BIN) {
        if !env_val.is_empty() {
            let env_path = PathBuf::from(env_val);
            if is_executable_file(&env_path) {
                return Ok(env_path);
            }
            searched.push(env_path);
        }
    }

    for dir in &config.extra_search_dirs {
        let candidate = dir.join(LLAMA_SERVER_BIN_NAME);
        if is_executable_file(&candidate) {
            return Ok(candidate);
        }
        searched.push(candidate);
    }

    if let Some(dirs) = ProjectDirs::from("ai", "catlm", "CatLM") {
        let candidate = dirs
            .data_local_dir()
            .join("bin")
            .join(LLAMA_SERVER_BIN_NAME);
        if is_executable_file(&candidate) {
            return Ok(candidate);
        }
        searched.push(candidate);
    }

    if let Ok(current_exe) = env::current_exe() {
        if let Some(exe_dir) = current_exe.parent() {
            for rel in [
                exe_dir.join(LLAMA_SERVER_BIN_NAME),
                exe_dir.join("binaries").join(LLAMA_SERVER_BIN_NAME),
            ] {
                if is_executable_file(&rel) {
                    return Ok(rel);
                }
                searched.push(rel);
            }
        }
    }

    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let candidate = dir.join(LLAMA_SERVER_BIN_NAME);
            if is_executable_file(&candidate) {
                return Ok(candidate);
            }
        }
        searched.push(PathBuf::from(format!("$PATH/{LLAMA_SERVER_BIN_NAME}")));
    }

    Err(EngineError::BinaryNotFound(searched))
}

/// Builds the exact CLI argument list for spawning `llama-server`.
///
/// The sidecar is strictly bound to `127.0.0.1:<port>` with a per-launch
/// `--api-key` so no external network interface or unauthorized local process
/// can query the engine directly.
pub fn build_server_args(options: &LoadOptions, port: u16, api_key: &str) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::with_capacity(24 + options.extra_args.len());

    args.push("-m".into());
    args.push(options.model_path.as_os_str().to_os_string());

    args.push("--host".into());
    args.push("127.0.0.1".into());

    args.push("--port".into());
    args.push(port.to_string().into());

    args.push("--api-key".into());
    args.push(api_key.into());

    args.push("--alias".into());
    args.push(options.resolved_model_id().into());

    args.push("-ngl".into());
    args.push(options.resolved_gpu_layers().to_string().into());

    args.push("-c".into());
    args.push(options.context_length.to_string().into());

    args.push("-b".into());
    args.push(options.batch_size.to_string().into());

    if let Some(threads) = options.threads {
        args.push("-t".into());
        args.push(threads.to_string().into());
    }

    if options.flash_attention {
        args.push("-fa".into());
        args.push("on".into());
    }

    if options.mlock {
        args.push("--mlock".into());
    }

    if options.kv_cache_type != KvCacheType::F16 {
        let kv_flag = kv_cache_cli_value(options.kv_cache_type);
        args.push("-ctk".into());
        args.push(kv_flag.into());
        args.push("-ctv".into());
        args.push(kv_flag.into());
    }

    for extra in &options.extra_args {
        args.push(extra.into());
    }

    args
}

fn kv_cache_cli_value(kv: KvCacheType) -> &'static str {
    match kv {
        KvCacheType::F16 => "f16",
        KvCacheType::Q8_0 => "q8_0",
        KvCacheType::Q4_0 => "q4_0",
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && (meta.permissions().mode() & 0o111 != 0)
    }

    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use catlm_core::config::GpuLayerMode;

    #[test]
    fn build_args_includes_security_and_offload_flags() {
        let mut opts = LoadOptions::from_defaults(
            PathBuf::from("/models/qwen2.5-7b-q4_k_m.gguf"),
            &catlm_core::InferenceDefaults::default(),
        );
        opts.gpu_layers = GpuLayerMode::Exact(28);
        opts.context_length = 8192;
        opts.threads = Some(8);
        opts.batch_size = 1024;
        opts.flash_attention = true;
        opts.mlock = true;
        opts.kv_cache_type = KvCacheType::Q8_0;
        opts.extra_args = vec!["--metrics".to_string()];

        let args: Vec<String> = build_server_args(&opts, 54321, "secret-key-123")
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();

        assert_eq!(
            args,
            vec![
                "-m",
                "/models/qwen2.5-7b-q4_k_m.gguf",
                "--host",
                "127.0.0.1",
                "--port",
                "54321",
                "--api-key",
                "secret-key-123",
                "--alias",
                "qwen2.5-7b-q4_k_m",
                "-ngl",
                "28",
                "-c",
                "8192",
                "-b",
                "1024",
                "-t",
                "8",
                "-fa",
                "on",
                "--mlock",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
                "--metrics",
            ]
        );
    }

    #[test]
    fn build_args_omits_optional_flags_when_disabled() {
        let mut opts = LoadOptions::from_defaults(
            PathBuf::from("model.gguf"),
            &catlm_core::InferenceDefaults::default(),
        );
        opts.gpu_layers = GpuLayerMode::CpuOnly;
        opts.flash_attention = false;
        opts.mlock = false;
        opts.threads = None;
        opts.kv_cache_type = KvCacheType::F16;

        let args: Vec<String> = build_server_args(&opts, 40000, "k")
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();

        assert!(!args.iter().any(|a| a == "-fa"));
        assert!(!args.iter().any(|a| a == "--mlock"));
        assert!(!args.iter().any(|a| a == "-t"));
        assert!(!args.iter().any(|a| a == "-ctk"));
        assert!(args.windows(2).any(|w| w == ["-ngl", "0"]));
    }

    #[test]
    fn resolve_binary_prefers_explicit_path() {
        let dir = tempfile::tempdir().unwrap();
        let fake_bin = dir.path().join(LLAMA_SERVER_BIN_NAME);
        std::fs::write(&fake_bin, b"stub").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&fake_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let cfg = EngineConfig {
            binary_path: Some(fake_bin.clone()),
            extra_search_dirs: Vec::new(),
        };
        assert_eq!(resolve_binary(&cfg).unwrap(), fake_bin);
    }
}
