import { Channel, invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import type {
  AppConfig,
  ChatMessageRecord,
  ChatRequestOptions,
  ChatSearchHit,
  ChatSession,
  ChatStreamEvent,
  DownloadJobSnapshot,
  EngineBinaryStatus,
  EngineInstallProgress,
  EngineReleaseInfo,
  EngineState,
  EngineUpdateStatus,
  GatewayStatus,
  HardwareProfile,
  HfRepoFiles,
  HfRepoSummary,
  HfSearchQuery,
  InferenceDefaults,
  InstalledEngineInfo,
  IpcError,
  LoadOptions,
  LocalModelEntry,
  LocalModelRecord,
  NewSession,
  ProcessMemoryStats,
  ScanResult,
  StartDownloadInput,
  UpdateSession,
} from "../types/ipc";

export const ENGINE_STATE_EVENT = "engine://state";
export const DOWNLOAD_PROGRESS_EVENT = "hf://download-progress";
export const ENGINE_INSTALL_PROGRESS_EVENT = "engine://install-progress";

export const DEFAULT_STARTUP_TIMEOUT = { secs: 120, nanos: 0 } as const;
export const DEFAULT_HEALTH_POLL_INTERVAL = { secs: 0, nanos: 100_000_000 } as const;
export const DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT = { secs: 5, nanos: 0 } as const;

export function isTauriRuntime(): boolean {
  return (
    typeof window !== "undefined" &&
    ("__TAURI_INTERNALS__" in window || "__TAURI__" in window)
  );
}

export function normalizeIpcError(err: unknown): IpcError {
  if (err && typeof err === "object") {
    const record = err as Record<string, unknown>;
    if (typeof record.code === "string" && typeof record.message === "string") {
      return { code: record.code, message: record.message };
    }
    if (typeof record.message === "string") {
      return { code: "unknown_error", message: record.message };
    }
  }
  if (typeof err === "string") {
    return { code: "ipc_error", message: err };
  }
  return { code: "unknown_error", message: "An unexpected error occurred." };
}

export function buildLoadOptions(
  modelPath: string,
  modelId: string | null,
  inference: InferenceDefaults,
  recommendedGpuLayers: number | null = null
): LoadOptions {
  return {
    model_path: modelPath,
    model_id: modelId,
    gpu_layers: inference.gpu_layers,
    recommended_gpu_layers: recommendedGpuLayers,
    context_length: inference.context_length,
    threads: inference.threads,
    batch_size: inference.batch_size,
    flash_attention: inference.flash_attention,
    mlock: inference.mlock,
    kv_cache_type: inference.kv_cache_type,
    extra_args: [],
    startup_timeout: { ...DEFAULT_STARTUP_TIMEOUT },
    health_poll_interval: { ...DEFAULT_HEALTH_POLL_INTERVAL },
    graceful_shutdown_timeout: { ...DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT },
  };
}

/**
 * Converts a cached SQLite `LocalModelRecord` into a `LocalModelEntry` so the UI
 * can display previously scanned models immediately before a fresh disk scan completes.
 */
export function cachedRecordToEntry(record: LocalModelRecord): LocalModelEntry {
  let parsedMeta: Partial<LocalModelEntry["metadata"]> = {};
  try {
    parsedMeta = JSON.parse(record.metadata_json) as Partial<LocalModelEntry["metadata"]>;
  } catch {
    parsedMeta = {};
  }

  return {
    path: record.path,
    file_name: record.file_name,
    display_name: record.display_name,
    quantization: record.quantization,
    total_size_bytes: record.total_size_bytes,
    shard_paths: [record.path],
    modified_unix_secs: record.modified_unix_secs,
    metadata: {
      version: parsedMeta.version ?? 3,
      tensor_count: parsedMeta.tensor_count ?? 0,
      metadata_kv_count: parsedMeta.metadata_kv_count ?? 0,
      file_size_bytes: parsedMeta.file_size_bytes ?? record.total_size_bytes,
      architecture: parsedMeta.architecture ?? record.architecture,
      name: parsedMeta.name ?? record.display_name,
      author: parsedMeta.author ?? null,
      file_type: parsedMeta.file_type ?? null,
      quantization_version: parsedMeta.quantization_version ?? null,
      size_label: parsedMeta.size_label ?? null,
      parameter_count: parsedMeta.parameter_count ?? record.parameter_count,
      context_length: parsedMeta.context_length ?? record.context_length,
      block_count: parsedMeta.block_count ?? null,
      embedding_length: parsedMeta.embedding_length ?? null,
      attention_head_count: parsedMeta.attention_head_count ?? null,
      attention_head_count_kv: parsedMeta.attention_head_count_kv ?? null,
      feed_forward_length: parsedMeta.feed_forward_length ?? null,
      expert_count: parsedMeta.expert_count ?? null,
      expert_used_count: parsedMeta.expert_used_count ?? null,
      rope_freq_base: parsedMeta.rope_freq_base ?? null,
      chat_template: parsedMeta.chat_template ?? null,
      tokenizer_model: parsedMeta.tokenizer_model ?? null,
      vocab_size: parsedMeta.vocab_size ?? null,
      split_no: parsedMeta.split_no ?? null,
      split_count: parsedMeta.split_count ?? null,
      split_tensors_count: parsedMeta.split_tensors_count ?? null,
    },
    fit: null,
  };
}

// ---------------------------------------------------------------------------
// Typed Tauri v2 IPC Commands
// ---------------------------------------------------------------------------

export const api = {
  getHardwareProfile: () => invoke<HardwareProfile>("get_hardware_profile"),
  refreshHardwareProfile: () => invoke<HardwareProfile>("refresh_hardware_profile"),

  getConfig: () => invoke<AppConfig>("get_config"),
  updateConfig: (config: AppConfig) => invoke<AppConfig>("update_config", { config }),

  scanLocalModels: (dir?: string | null) =>
    invoke<ScanResult>("scan_local_models", { dir: dir ?? null }),
  listCachedModels: () => invoke<LocalModelRecord[]>("list_cached_models"),

  getEngineState: () => invoke<EngineState>("get_engine_state"),
  loadModel: (options: LoadOptions) => invoke<EngineState>("load_model", { options }),
  unloadModel: () => invoke<EngineState>("unload_model"),

  streamChatMessage: (
    sessionId: string,
    content: string,
    options: ChatRequestOptions | undefined,
    onEvent: (event: ChatStreamEvent) => void
  ): Promise<string> => {
    const channel = new Channel<ChatStreamEvent>();
    channel.onmessage = onEvent;
    return invoke<string>("stream_chat_message", {
      sessionId,
      content,
      options: options ?? null,
      onEvent: channel,
    });
  },

  abortGeneration: (requestId: string) =>
    invoke<boolean>("abort_generation", { requestId }),
  abortAllGenerations: () => invoke<number>("abort_all_generations"),

  createSession: (input?: NewSession) =>
    invoke<ChatSession>("create_session", { input: input ?? null }),
  listSessions: (includeArchived = false) =>
    invoke<ChatSession[]>("list_sessions", { includeArchived }),
  getSession: (sessionId: string) =>
    invoke<ChatSession>("get_session", { sessionId }),
  updateSession: (sessionId: string, patch: UpdateSession) =>
    invoke<ChatSession>("update_session", { sessionId, patch }),
  deleteSession: (sessionId: string) =>
    invoke<void>("delete_session", { sessionId }),

  getSessionMessages: (sessionId: string) =>
    invoke<ChatMessageRecord[]>("get_session_messages", { sessionId }),
  deleteMessage: (messageId: string) =>
    invoke<void>("delete_message", { messageId }),
  searchChats: (query: string, limit = 30) =>
    invoke<ChatSearchHit[]>("search_chats", { query, limit }),

  getGatewayStatus: () => invoke<GatewayStatus>("get_gateway_status"),
  restartGateway: () => invoke<GatewayStatus>("restart_gateway"),

  hfSearchModels: (query: HfSearchQuery) =>
    invoke<HfRepoSummary[]>("hf_search_models", { query }),
  hfListRepoFiles: (repoId: string, revision?: string | null) =>
    invoke<HfRepoFiles>("hf_list_repo_files", { repoId, revision: revision ?? null }),
  hfStartDownload: (input: StartDownloadInput) =>
    invoke<DownloadJobSnapshot>("hf_start_download", { input }),
  hfPauseDownload: (jobId: string) =>
    invoke<DownloadJobSnapshot>("hf_pause_download", { jobId }),
  hfResumeDownload: (jobId: string) =>
    invoke<DownloadJobSnapshot>("hf_resume_download", { jobId }),
  hfCancelDownload: (jobId: string) =>
    invoke<DownloadJobSnapshot>("hf_cancel_download", { jobId }),
  hfListDownloads: () => invoke<DownloadJobSnapshot[]>("hf_list_downloads"),
  hfClearFinishedDownloads: () => invoke<number>("hf_clear_finished_downloads"),

  getEngineBinaryStatus: () => invoke<EngineBinaryStatus>("get_engine_binary_status"),
  checkEngineUpdate: () => invoke<EngineUpdateStatus>("check_engine_update"),
  installEngineBinary: (release?: EngineReleaseInfo | null) =>
    invoke<InstalledEngineInfo>("install_engine_binary", { release: release ?? null }),
  cancelEngineInstall: () => invoke<boolean>("cancel_engine_install"),
  enterCatNap: () => invoke<boolean>("enter_cat_nap"),
  getMemoryDiagnostics: () => invoke<ProcessMemoryStats>("get_memory_diagnostics"),

  onEngineState: (handler: (state: EngineState) => void): Promise<UnlistenFn> =>
    listen<EngineState>(ENGINE_STATE_EVENT, (event) => {
      handler(event.payload);
    }),

  onDownloadProgress: (
    handler: (snapshot: DownloadJobSnapshot) => void
  ): Promise<UnlistenFn> =>
    listen<DownloadJobSnapshot>(DOWNLOAD_PROGRESS_EVENT, (event) => {
      handler(event.payload);
    }),

  onEngineInstallProgress: (
    handler: (progress: EngineInstallProgress) => void
  ): Promise<UnlistenFn> =>
    listen<EngineInstallProgress>(ENGINE_INSTALL_PROGRESS_EVENT, (event) => {
      handler(event.payload);
    }),

  pickModelsDirectory: async (defaultPath?: string): Promise<string | null> => {
    const selected = await openDialog({
      directory: true,
      multiple: false,
      defaultPath,
      title: "Select Local GGUF Models Folder",
    });
    if (typeof selected === "string" && selected.length > 0) {
      return selected;
    }
    return null;
  },
};
