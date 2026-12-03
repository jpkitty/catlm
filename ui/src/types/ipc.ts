// Strict TypeScript mirrors of CatLM Rust serde types (catlm-core, catlm-gguf,
// catlm-engine, catlm-server, catlm-db, and src-tauri).

export interface RustDuration {
  secs: number;
  nanos: number;
}

export interface IpcError {
  code: string;
  message: string;
}

export type GpuLayerMode =
  | { mode: "auto" }
  | { mode: "all" }
  | { mode: "cpu_only" }
  | { mode: "exact"; layers: number };

export type KvCacheType = "f16" | "q8_0" | "q4_0";

export type ThemeMode = "system" | "calico_light" | "midnight_panther_dark";

export interface ApiConfig {
  host: string;
  port: number;
  enabled: boolean;
  cors_allowed_origins: string[];
}

export interface InferenceDefaults {
  gpu_layers: GpuLayerMode;
  context_length: number;
  threads: number | null;
  batch_size: number;
  flash_attention: boolean;
  mlock: boolean;
  kv_cache_type: KvCacheType;
}

export interface UiPreferences {
  theme: ThemeMode;
  minimize_to_tray: boolean;
}

export interface AppConfig {
  schema_version: number;
  models_dir: string;
  api: ApiConfig;
  inference: InferenceDefaults;
  ui: UiPreferences;
}

export type GpuVendor = "nvidia" | "amd" | "intel" | "apple" | "unknown";

export type GpuBackend = "metal" | "cuda" | "vulkan" | "cpu_only";

export interface CpuInfo {
  brand: string;
  arch: string;
  physical_cores: number;
  logical_cores: number;
  recommended_threads: number;
}

export interface MemoryInfo {
  total_ram_bytes: number;
  available_ram_bytes: number;
  unified_memory: boolean;
}

export interface GpuInfo {
  name: string;
  vendor: GpuVendor;
  backend: GpuBackend;
  vram_total_bytes: number;
  vram_free_bytes: number | null;
  is_integrated: boolean;
  is_unified: boolean;
  device_index: number;
}

export interface HardwareProfile {
  os: string;
  cpu: CpuInfo;
  memory: MemoryInfo;
  gpus: GpuInfo[];
  primary_gpu_index: number | null;
  recommended_backend: GpuBackend;
  effective_vram_bytes: number;
  effective_ram_bytes: number;
}

export type FitTier = "purrfect_fit" | "partial_offload" | "too_chonky";

export interface FitEstimate {
  tier: FitTier;
  badge_label: string;
  model_weights_bytes: number;
  kv_cache_bytes: number;
  runtime_overhead_bytes: number;
  total_required_bytes: number;
  recommended_gpu_layers: number;
  estimated_vram_usage_bytes: number;
  estimated_ram_usage_bytes: number;
  vram_utilization_ratio: number;
  ram_utilization_ratio: number;
  notes: string[];
}

export interface GgufMetadata {
  version: number;
  tensor_count: number;
  metadata_kv_count: number;
  file_size_bytes: number;
  architecture: string | null;
  name: string | null;
  author: string | null;
  file_type: string | { UNKNOWN: number } | null;
  quantization_version: number | null;
  size_label: string | null;
  parameter_count: number | null;
  context_length: number | null;
  block_count: number | null;
  embedding_length: number | null;
  attention_head_count: number | null;
  attention_head_count_kv: number | null;
  feed_forward_length: number | null;
  expert_count: number | null;
  expert_used_count: number | null;
  rope_freq_base: number | null;
  chat_template: string | null;
  tokenizer_model: string | null;
  vocab_size: number | null;
  split_no: number | null;
  split_count: number | null;
  split_tensors_count: number | null;
}

export interface LocalModelEntry {
  path: string;
  file_name: string;
  display_name: string;
  quantization: string | null;
  total_size_bytes: number;
  shard_paths: string[];
  modified_unix_secs: number | null;
  metadata: GgufMetadata;
  fit: FitEstimate | null;
}

export interface ScanWarning {
  path: string;
  reason: string;
}

export interface ScanResult {
  models: LocalModelEntry[];
  warnings: ScanWarning[];
  files_inspected: number;
  elapsed_ms: number;
}

export interface LocalModelRecord {
  path: string;
  file_name: string;
  display_name: string;
  architecture: string | null;
  quantization: string | null;
  parameter_count: number | null;
  context_length: number | null;
  total_size_bytes: number;
  modified_unix_secs: number | null;
  metadata_json: string;
  last_scanned_at_ms: number;
}

export interface ActiveModelInfo {
  model_path: string;
  model_id: string;
  gpu_layers: number;
  context_length: number;
  threads: number | null;
  batch_size: number;
  flash_attention: boolean;
  kv_cache_type: KvCacheType;
}

export interface EngineEndpointInfo {
  base_url: string;
  port: number;
  pid: number;
}

export type EngineState =
  | { status: "napping" }
  | {
      status: "waking";
      model: ActiveModelInfo;
      started_at_ms: number;
    }
  | {
      status: "purring";
      model: ActiveModelInfo;
      endpoint: EngineEndpointInfo;
      loaded_at_ms: number;
    }
  | {
      status: "error";
      message: string;
      last_stderr: string | null;
      failed_at_ms: number;
    };

export interface LoadOptions {
  model_path: string;
  model_id: string | null;
  gpu_layers: GpuLayerMode;
  recommended_gpu_layers: number | null;
  context_length: number;
  threads: number | null;
  batch_size: number;
  flash_attention: boolean;
  mlock: boolean;
  kv_cache_type: KvCacheType;
  extra_args: string[];
  startup_timeout: RustDuration;
  health_poll_interval: RustDuration;
  graceful_shutdown_timeout: RustDuration;
}

export interface ChatSession {
  id: string;
  title: string;
  model_id: string | null;
  system_prompt: string | null;
  created_at_ms: number;
  updated_at_ms: number;
  archived: boolean;
  message_count: number;
}

export interface NewSession {
  id?: string | null;
  title?: string | null;
  model_id?: string | null;
  system_prompt?: string | null;
}

export interface UpdateSession {
  title?: string;
  model_id?: string | null;
  system_prompt?: string | null;
  archived?: boolean;
}

export interface ChatMessageRecord {
  id: string;
  session_id: string;
  role: "system" | "user" | "assistant" | string;
  content: string;
  reasoning: string | null;
  model_id: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  ttft_ms: number | null;
  tokens_per_sec: number | null;
  finish_reason: string | null;
  aborted: boolean;
  created_at_ms: number;
}

export interface ChatSearchHit {
  session_id: string;
  session_title: string;
  message_id: string;
  role: string;
  snippet: string;
  created_at_ms: number;
  rank: number;
}

export interface TokenUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export type ChatStreamEvent =
  | {
      event: "started";
      data: {
        request_id: string;
        session_id: string;
        user_message: ChatMessageRecord;
        model_id: string;
      };
    }
  | {
      event: "delta";
      data: {
        request_id: string;
        delta: string;
        reasoning_delta: string | null;
        ttft_ms: number | null;
        tokens_per_sec: number | null;
      };
    }
  | {
      event: "finished";
      data: {
        request_id: string;
        assistant_message: ChatMessageRecord;
        usage: TokenUsage | null;
      };
    }
  | {
      event: "aborted";
      data: {
        request_id: string;
        assistant_message: ChatMessageRecord | null;
      };
    }
  | {
      event: "error";
      data: {
        request_id: string;
        code: string;
        message: string;
      };
    };

export interface ChatRequestOptions {
  request_id?: string;
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  stop?: string[];
}

export interface RequestTelemetry {
  request_id: string;
  model: string;
  is_streaming: boolean;
  ttft_ms: number | null;
  completion_tokens: number;
  tokens_per_sec: number | null;
  total_duration_ms: number;
  aborted: boolean;
}

export interface TelemetrySnapshot {
  active_requests: number;
  total_requests: number;
  aborted_requests: number;
  last_request: RequestTelemetry | null;
}

export interface GatewayStatus {
  running: boolean;
  base_url: string | null;
  host: string;
  port: number;
  enabled: boolean;
  telemetry: TelemetrySnapshot | null;
}

// ---------------------------------------------------------------------------
// Hugging Face Hub Browser & Resumable Downloader (catlm-hf)
// ---------------------------------------------------------------------------

export type HfSort = "downloads" | "likes" | "last_modified" | "trending";

export interface HfSearchQuery {
  query: string;
  limit?: number;
  sort?: HfSort;
  author?: string | null;
}

export interface HfRepoSummary {
  repo_id: string;
  author: string;
  name: string;
  downloads: number;
  likes: number;
  tags: string[];
  last_modified: string | null;
  gated: boolean;
  pipeline_tag: string | null;
}

export interface HfGgufFile {
  repo_id: string;
  revision: string;
  rfilename: string;
  local_filename: string;
  size_bytes: number;
  sha256: string | null;
  quantization: string | null;
  download_url: string;
  fit: FitEstimate | null;
}

export interface HfRepoFiles {
  repo_id: string;
  revision: string;
  files: HfGgufFile[];
}

export type DownloadStatus =
  | "queued"
  | "downloading"
  | "paused"
  | "verifying"
  | "completed"
  | "failed"
  | "cancelled";

export interface StartDownloadInput {
  repo_id: string;
  rfilename: string;
  revision?: string | null;
  destination_dir?: string | null;
  expected_size?: number | null;
  expected_sha256?: string | null;
  url_override?: string | null;
}

export interface DownloadJobSnapshot {
  id: string;
  repo_id: string;
  rfilename: string;
  local_filename: string;
  revision: string;
  url: string;
  destination_path: string;
  part_path: string;
  status: DownloadStatus;
  downloaded_bytes: number;
  total_bytes: number | null;
  expected_sha256: string | null;
  etag: string | null;
  speed_bytes_per_sec: number;
  eta_secs: number | null;
  error: string | null;
  updated_at_ms: number;
}

export interface ReleaseAsset {
  name: string;
  download_url: string;
  size_bytes: number;
  sha256: string | null;
}

export interface EngineReleaseInfo {
  tag_name: string;
  published_at: string | null;
  html_url: string | null;
  asset: ReleaseAsset;
  backend: GpuBackend;
}

export interface InstalledEngineInfo {
  binary_path: string;
  version: string | null;
  backend: GpuBackend | null;
  managed: boolean;
}

export interface EngineBinaryStatus {
  installed: InstalledEngineInfo | null;
  recommended_backend: GpuBackend;
  managed_bin_dir: string;
}

export interface EngineUpdateStatus {
  installed: InstalledEngineInfo | null;
  latest: EngineReleaseInfo | null;
  update_available: boolean;
  recommended_backend: GpuBackend;
}

export type InstallPhase =
  | "checking"
  | "downloading"
  | "verifying"
  | "extracting"
  | "installed"
  | "failed";

export interface EngineInstallProgress {
  phase: InstallPhase;
  downloaded_bytes: number;
  total_bytes: number | null;
  version: string;
  backend: GpuBackend;
  message: string | null;
}

export interface ProcessMemoryStats {
  app_pid: number;
  app_rss_bytes: number;
  sidecar_pid: number | null;
  sidecar_rss_bytes: number | null;
  tray_available: boolean;
  minimize_to_tray: boolean;
}
