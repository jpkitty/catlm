import { fireEvent, render, screen, waitFor } from "@solidjs/testing-library";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type {
  AppConfig,
  ChatMessageRecord,
  ChatSession,
  ChatStreamEvent,
  DownloadJobSnapshot,
  EngineState,
  GatewayStatus,
  HardwareProfile,
  HfRepoFiles,
  HfRepoSummary,
  ScanResult,
} from "./types/ipc";

type InvokeHandler = (cmd: string, args?: Record<string, unknown>) => Promise<unknown>;

let invokeMock: ReturnType<typeof vi.fn<InvokeHandler>>;
let engineListener: ((event: { payload: EngineState }) => void) | null = null;
let downloadListener: ((event: { payload: DownloadJobSnapshot }) => void) | null = null;
const unlistenSpy = vi.fn();

vi.mock("@tauri-apps/api/core", () => {
  class MockChannel<T> {
    onmessage: ((msg: T) => void) | null = null;
  }
  return {
    Channel: MockChannel,
    invoke: (cmd: string, args?: Record<string, unknown>) => invokeMock(cmd, args),
  };
});

vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn(async (event: string, cb: (event: { payload: unknown }) => void) => {
    if (event === "engine://state") {
      engineListener = cb as (event: { payload: EngineState }) => void;
    } else if (event === "hf://download-progress") {
      downloadListener = cb as (event: { payload: DownloadJobSnapshot }) => void;
    }
    return unlistenSpy;
  }),
}));

vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: vi.fn(async () => "/custom/models"),
}));

vi.mock("@tauri-apps/api/window", () => ({
  getCurrentWindow: () => ({
    isFullscreen: vi.fn(async () => false),
    setFullscreen: vi.fn(async () => {}),
  }),
}));

import { App } from "./App";

const mockConfig: AppConfig = {
  schema_version: 1,
  models_dir: "/models",
  api: { host: "127.0.0.1", port: 1234, enabled: true, cors_allowed_origins: ["*"] },
  inference: {
    gpu_layers: { mode: "auto" },
    context_length: 4096,
    threads: null,
    batch_size: 512,
    flash_attention: true,
    mlock: false,
    kv_cache_type: "f16",
  },
  ui: { theme: "calico_light", minimize_to_tray: true },
};

const mockHardware: HardwareProfile = {
  os: "windows",
  cpu: {
    brand: "Test CPU",
    arch: "x86_64",
    physical_cores: 8,
    logical_cores: 16,
    recommended_threads: 8,
  },
  memory: {
    total_ram_bytes: 32 * 1024 ** 3,
    available_ram_bytes: 20 * 1024 ** 3,
    unified_memory: false,
  },
  gpus: [
    {
      name: "RTX Test",
      vendor: "nvidia",
      backend: "cuda",
      vram_total_bytes: 12 * 1024 ** 3,
      vram_free_bytes: 11 * 1024 ** 3,
      is_integrated: false,
      is_unified: false,
      device_index: 0,
    },
  ],
  primary_gpu_index: 0,
  recommended_backend: "cuda",
  effective_vram_bytes: 12 * 1024 ** 3,
  effective_ram_bytes: 32 * 1024 ** 3,
};

const mockGateway: GatewayStatus = {
  running: true,
  base_url: "http://127.0.0.1:1234",
  host: "127.0.0.1",
  port: 1234,
  enabled: true,
  telemetry: null,
};

const mockSession: ChatSession = {
  id: "sess-1",
  title: "New Chat",
  model_id: null,
  system_prompt: null,
  created_at_ms: Date.now(),
  updated_at_ms: Date.now(),
  archived: false,
  message_count: 0,
};

const mockPurringState: EngineState = {
  status: "purring",
  loaded_at_ms: Date.now(),
  endpoint: { base_url: "http://127.0.0.1:54321", port: 54321, pid: 999 },
  model: {
    model_path: "/models/qwen2.5-7b-q4.gguf",
    model_id: "Qwen2.5 7B",
    gpu_layers: 32,
    context_length: 4096,
    threads: 8,
    batch_size: 512,
    flash_attention: true,
    kv_cache_type: "f16",
  },
};

const mockScanResult: ScanResult = {
  files_inspected: 1,
  elapsed_ms: 2,
  warnings: [],
  models: [
    {
      path: "/models/qwen2.5-7b-q4.gguf",
      file_name: "qwen2.5-7b-q4.gguf",
      display_name: "Qwen2.5 7B",
      quantization: "Q4_K_M",
      total_size_bytes: 4.7 * 1024 ** 3,
      shard_paths: ["/models/qwen2.5-7b-q4.gguf"],
      modified_unix_secs: 1700000000,
      metadata: {
        version: 3,
        tensor_count: 291,
        metadata_kv_count: 24,
        file_size_bytes: 4.7 * 1024 ** 3,
        architecture: "qwen2",
        name: "Qwen2.5 7B",
        author: null,
        file_type: "Q4_K_M",
        quantization_version: 2,
        size_label: "7B",
        parameter_count: 7_600_000_000,
        context_length: 32768,
        block_count: 28,
        embedding_length: 3584,
        attention_head_count: 28,
        attention_head_count_kv: 4,
        feed_forward_length: 18944,
        expert_count: null,
        expert_used_count: null,
        rope_freq_base: null,
        chat_template: null,
        tokenizer_model: null,
        vocab_size: null,
        split_no: null,
        split_count: null,
        split_tensors_count: null,
      },
      fit: {
        tier: "purrfect_fit",
        badge_label: "Purr-fect fit",
        model_weights_bytes: 4.7 * 1024 ** 3,
        kv_cache_bytes: 512 * 1024 ** 2,
        runtime_overhead_bytes: 512 * 1024 ** 2,
        total_required_bytes: 5.7 * 1024 ** 3,
        recommended_gpu_layers: 28,
        estimated_vram_usage_bytes: 5.7 * 1024 ** 3,
        estimated_ram_usage_bytes: 256 * 1024 ** 2,
        vram_utilization_ratio: 0.48,
        ram_utilization_ratio: 0.01,
        notes: ["Full GPU offload fits with safe VRAM headroom."],
      },
    },
  ],
};

describe("App integration", () => {
  beforeEach(() => {
    engineListener = null;
    unlistenSpy.mockClear();

    invokeMock = vi.fn<InvokeHandler>(async (cmd, args) => {
      switch (cmd) {
        case "get_config":
          return structuredClone(mockConfig);
        case "update_config":
          return args?.config;
        case "get_hardware_profile":
          return mockHardware;
        case "get_engine_state":
          return { status: "napping" } satisfies EngineState;
        case "get_gateway_status":
          return mockGateway;
        case "list_sessions":
          return [mockSession];
        case "get_session_messages":
          return [] as ChatMessageRecord[];
        case "list_cached_models":
          return [];
        case "scan_local_models":
          return mockScanResult;
        case "load_model":
          return mockPurringState;
        case "unload_model":
          return { status: "napping" } satisfies EngineState;
        case "update_session":
          return { ...mockSession, title: (args?.patch as { title?: string })?.title ?? mockSession.title };
        case "search_chats":
          return [
            {
              session_id: "sess-1",
              session_title: "Rust tips",
              message_id: "m-1",
              role: "assistant",
              snippet: "Use <mark>tokio</mark> channels",
              created_at_ms: Date.now(),
              rank: -1.5,
            },
          ];
        case "stream_chat_message": {
          const channel = args?.onEvent as { onmessage?: (e: ChatStreamEvent) => void };
          const userMsg: ChatMessageRecord = {
            id: "u-1",
            session_id: "sess-1",
            role: "user",
            content: String(args?.content ?? ""),
            reasoning: null,
            model_id: null,
            prompt_tokens: null,
            completion_tokens: null,
            ttft_ms: null,
            tokens_per_sec: null,
            finish_reason: null,
            aborted: false,
            created_at_ms: Date.now(),
          };
          const assistantMsg: ChatMessageRecord = {
            id: "a-1",
            session_id: "sess-1",
            role: "assistant",
            content: "Purr! Here is `rust` code.",
            reasoning: null,
            model_id: "Qwen2.5 7B",
            prompt_tokens: 10,
            completion_tokens: 6,
            ttft_ms: 35,
            tokens_per_sec: 72.4,
            finish_reason: "stop",
            aborted: false,
            created_at_ms: Date.now(),
          };
          channel.onmessage?.({
            event: "started",
            data: {
              request_id: "req-1",
              session_id: "sess-1",
              user_message: userMsg,
              model_id: "Qwen2.5 7B",
            },
          });
          channel.onmessage?.({
            event: "delta",
            data: {
              request_id: "req-1",
              delta: "Purr! ",
              reasoning_delta: null,
              ttft_ms: 35,
              tokens_per_sec: 72.4,
            },
          });
          channel.onmessage?.({
            event: "finished",
            data: {
              request_id: "req-1",
              assistant_message: assistantMsg,
              usage: { prompt_tokens: 10, completion_tokens: 6, total_tokens: 16 },
            },
          });
          return "req-1";
        }
        case "get_engine_binary_status":
          return {
            installed: null,
            recommended_backend: "cuda",
            managed_bin_dir: "/app/bin",
          };
        case "install_engine_binary":
          return {
            binary_path: "/app/bin/llama-server",
            version: "b5100",
            backend: "cuda",
            managed: true,
          };
        case "enter_cat_nap":
          return true;
        default:
          return null;
      }
    });
  });

  it("boots, switches themes, scans & loads a model, streams chat, and cleans up listener", async () => {
    const { unmount } = render(() => <App />);

    // Initial boot shows empty state, RTX hardware without :1234 port, and clean Models trigger
    await waitFor(() => {
      expect(screen.getByText("No model loaded")).toBeTruthy();
      expect(screen.getByText(/RTX Test/)).toBeTruthy();
      expect(screen.queryByText(":1234")).toBeNull();
    });

    // Toggle theme via top-left Sun/Moon slider to Night mode
    fireEvent.click(screen.getByRole("switch", { name: /Switch to night mode/i }));
    await waitFor(() => {
      expect(document.documentElement.getAttribute("data-theme")).toBe(
        "midnight_panther_dark"
      );
      expect(invokeMock).toHaveBeenCalledWith(
        "update_config",
        expect.objectContaining({
          config: expect.objectContaining({
            ui: expect.objectContaining({ theme: "midnight_panther_dark" }),
          }),
        })
      );
    });

    // Toggle fullscreen mode via top-right header button
    const fsBtn = screen.getByRole("button", { name: /Enter fullscreen/i });
    fireEvent.click(fsBtn);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Exit fullscreen/i })).toBeTruthy();
    });

    // Open Models drawer, scan, and load Qwen2.5 7B
    fireEvent.click(screen.getByRole("button", { name: /^Models$/i }));
    expect(screen.getByText(/Discovered GGUF Models/i)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Scan" }));

    await waitFor(() => {
      expect(screen.getByText("Qwen2.5 7B")).toBeTruthy();
      expect(screen.getByText("Fits in VRAM")).toBeTruthy();
    });

    fireEvent.click(screen.getByText("Load"));

    await waitFor(() => {
      expect(screen.getByText("Ready")).toBeTruthy();
    });

    // Send a chat message and verify streamed assistant response renders
    const input = screen.getByLabelText("Chat message") as HTMLTextAreaElement;
    fireEvent.input(input, { target: { value: "Hello cat!" } });
    fireEvent.click(screen.getByText("Send"));

    await waitFor(() => {
      expect(screen.getByText("Hello cat!")).toBeTruthy();
      expect(screen.getByText(/Purr! Here is/)).toBeTruthy();
      expect(screen.getByText("72.4 tok/s")).toBeTruthy();
    });

    // Verify FTS5 search renders sanitized snippet
    const searchInput = screen.getByLabelText("Search chats") as HTMLInputElement;
    fireEvent.input(searchInput, { target: { value: "tokio" } });

    await waitFor(() => {
      expect(screen.getByText("Rust tips")).toBeTruthy();
      expect(screen.getByText("Use tokio channels")).toBeTruthy();
    });

    // Verify engine://state listener is registered and cleaned up on unmount
    expect(engineListener).not.toBeNull();
    unmount();
    expect(unlistenSpy).toHaveBeenCalledTimes(3);
  });

  it("supports mid-stream Stop Generation abort via abort_generation IPC", async () => {
    let resolveStream!: (id: string) => void;
    let streamChannel: { onmessage?: (e: ChatStreamEvent) => void } | null = null;

    invokeMock = vi.fn<InvokeHandler>(async (cmd, args) => {
      switch (cmd) {
        case "get_config":
          return structuredClone(mockConfig);
        case "get_hardware_profile":
          return mockHardware;
        case "get_engine_state":
          return mockPurringState;
        case "get_gateway_status":
          return mockGateway;
        case "list_sessions":
          return [mockSession];
        case "get_session_messages":
          return [] as ChatMessageRecord[];
        case "list_cached_models":
          return [];
        case "update_session":
          return mockSession;
        case "stream_chat_message": {
          streamChannel = args?.onEvent as { onmessage?: (e: ChatStreamEvent) => void };
          streamChannel.onmessage?.({
            event: "started",
            data: {
              request_id: "req-abort-1",
              session_id: "sess-1",
              user_message: {
                id: "u-abort",
                session_id: "sess-1",
                role: "user",
                content: "Write a long poem",
                reasoning: null,
                model_id: null,
                prompt_tokens: null,
                completion_tokens: null,
                ttft_ms: null,
                tokens_per_sec: null,
                finish_reason: null,
                aborted: false,
                created_at_ms: Date.now(),
              },
              model_id: "Qwen2.5 7B",
            },
          });
          streamChannel.onmessage?.({
            event: "delta",
            data: {
              request_id: "req-abort-1",
              delta: "Partial verse...",
              reasoning_delta: null,
              ttft_ms: 20,
              tokens_per_sec: 55,
            },
          });
          return new Promise<string>((resolve) => {
            resolveStream = resolve;
          });
        }
        case "abort_generation": {
          streamChannel?.onmessage?.({
            event: "aborted",
            data: {
              request_id: "req-abort-1",
              assistant_message: {
                id: "a-abort",
                session_id: "sess-1",
                role: "assistant",
                content: "Partial verse...",
                reasoning: null,
                model_id: "Qwen2.5 7B",
                prompt_tokens: 5,
                completion_tokens: 3,
                ttft_ms: 20,
                tokens_per_sec: 55,
                finish_reason: "aborted",
                aborted: true,
                created_at_ms: Date.now(),
              },
            },
          });
          resolveStream("req-abort-1");
          return true;
        }
        case "get_engine_binary_status":
          return {
            installed: null,
            recommended_backend: "cuda",
            managed_bin_dir: "/app/bin",
          };
        case "install_engine_binary":
          return {
            binary_path: "/app/bin/llama-server",
            version: "b5100",
            backend: "cuda",
            managed: true,
          };
        case "enter_cat_nap":
          return true;
        default:
          return null;
      }
    });

    const { unmount } = render(() => <App />);

    await waitFor(() => {
      expect(screen.getByText("Ready")).toBeTruthy();
    });

    const input = screen.getByLabelText("Chat message") as HTMLTextAreaElement;
    fireEvent.input(input, { target: { value: "Write a long poem" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    const stopBtn = await screen.findByRole("button", { name: "Stop" });
    fireEvent.click(stopBtn);

    await waitFor(() => {
      expect(invokeMock).toHaveBeenCalledWith("abort_generation", {
        requestId: "req-abort-1",
      });
      expect(screen.getByText("Stopped")).toBeTruthy();
      expect(screen.getByText("Partial verse...")).toBeTruthy();
    });

    unmount();
  });

  it("browses Hugging Face GGUF repos, inspects fit badges, and manages pause/resume/load downloads", async () => {
    downloadListener = null;

    const mockRepos: HfRepoSummary[] = [
      {
        repo_id: "Qwen/Qwen2.5-7B-Instruct-GGUF",
        author: "Qwen",
        name: "Qwen2.5-7B-Instruct-GGUF",
        downloads: 125000,
        likes: 940,
        tags: ["gguf"],
        last_modified: null,
        gated: false,
        pipeline_tag: "text-generation",
      },
    ];

    const mockFiles: HfRepoFiles = {
      repo_id: "Qwen/Qwen2.5-7B-Instruct-GGUF",
      revision: "main",
      files: [
        {
          repo_id: "Qwen/Qwen2.5-7B-Instruct-GGUF",
          revision: "main",
          rfilename: "qwen2.5-7b-q4_k_m.gguf",
          local_filename: "qwen2.5-7b-q4_k_m.gguf",
          size_bytes: 4_680_000_000,
          sha256: "a".repeat(64),
          quantization: "Q4_K_M",
          download_url: "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-q4_k_m.gguf",
          fit: {
            tier: "purrfect_fit",
            badge_label: "Purr-fect fit",
            model_weights_bytes: 4_680_000_000,
            kv_cache_bytes: 536_870_912,
            runtime_overhead_bytes: 500_000_000,
            total_required_bytes: 5_716_870_912,
            recommended_gpu_layers: 999,
            estimated_vram_usage_bytes: 5_716_870_912,
            estimated_ram_usage_bytes: 268_435_456,
            vram_utilization_ratio: 0.45,
            ram_utilization_ratio: 0.01,
            notes: ["Full GPU offload fits with safe VRAM headroom."],
          },
        },
      ],
    };

    const baseJob: DownloadJobSnapshot = {
      id: "dl-1",
      repo_id: "Qwen/Qwen2.5-7B-Instruct-GGUF",
      rfilename: "qwen2.5-7b-q4_k_m.gguf",
      local_filename: "qwen2.5-7b-q4_k_m.gguf",
      revision: "main",
      url: mockFiles.files[0].download_url,
      destination_path: "/models/qwen2.5-7b-q4_k_m.gguf",
      part_path: "/models/qwen2.5-7b-q4_k_m.gguf.part",
      status: "downloading",
      downloaded_bytes: 1_000_000_000,
      total_bytes: 4_680_000_000,
      expected_sha256: "a".repeat(64),
      etag: "\"etag-1\"",
      speed_bytes_per_sec: 50_000_000,
      eta_secs: 73,
      error: null,
      updated_at_ms: Date.now(),
    };

    invokeMock.mockImplementation(async (cmd: string) => {
      switch (cmd) {
        case "get_config":
          return mockConfig;
        case "get_hardware_profile":
          return mockHardware;
        case "get_engine_state":
          return { status: "napping" };
        case "get_gateway_status":
          return mockGateway;
        case "list_sessions":
          return [mockSession];
        case "list_cached_models":
          return [];
        case "get_session_messages":
          return [];
        case "hf_list_downloads":
          return [];
        case "hf_search_models":
          return mockRepos;
        case "hf_list_repo_files":
          return mockFiles;
        case "hf_start_download":
          return baseJob;
        case "hf_pause_download":
          return { ...baseJob, status: "paused", speed_bytes_per_sec: 0, eta_secs: null };
        case "hf_resume_download":
          return { ...baseJob, status: "downloading" };
        case "scan_local_models":
          return { models: [], warnings: [], files_inspected: 1, elapsed_ms: 1 } as ScanResult;
        case "load_model":
          return mockPurringState;
        case "get_engine_binary_status":
          return {
            installed: null,
            recommended_backend: "cuda",
            managed_bin_dir: "/app/bin",
          };
        case "install_engine_binary":
          return {
            binary_path: "/app/bin/llama-server",
            version: "b5100",
            backend: "cuda",
            managed: true,
          };
        case "enter_cat_nap":
          return true;
        default:
          return null;
      }
    });

    const { unmount } = render(() => <App />);

    // Switch to Discover tab
    const discoverTab = await screen.findByRole("tab", { name: /Discover/i });
    fireEvent.click(discoverTab);

    // Repo list auto-loads and clicking repo shows GGUF file + Purr-fect fit badge
    const repoBtn = await screen.findByText("Qwen2.5-7B-Instruct-GGUF");
    fireEvent.click(repoBtn);

    await waitFor(() => {
      expect(screen.getByText("Q4_K_M")).toBeTruthy();
      expect(screen.getByText("Fits in VRAM")).toBeTruthy();
    });

    // Start download
    fireEvent.click(screen.getByRole("button", { name: /Download/i }));
    const pauseBtn = await screen.findByRole("button", {
      name: "Pause qwen2.5-7b-q4_k_m.gguf",
    });

    // Pause -> Resume
    fireEvent.click(pauseBtn);
    const resumeBtn = await screen.findByRole("button", {
      name: "Resume qwen2.5-7b-q4_k_m.gguf",
    });
    fireEvent.click(resumeBtn);

    // Wait for resume IPC to settle before emitting completion
    await screen.findByRole("button", {
      name: "Pause qwen2.5-7b-q4_k_m.gguf",
    });

    // Emit completion event from Rust backend
    const emitDownload = downloadListener as
      | ((event: { payload: DownloadJobSnapshot }) => void)
      | null;
    emitDownload?.({
      payload: {
        ...baseJob,
        status: "completed",
        downloaded_bytes: 4_680_000_000,
        speed_bytes_per_sec: 0,
        eta_secs: 0,
      },
    });

    const loadButtons = await screen.findAllByRole("button", { name: /^Load$/i });
    fireEvent.click(loadButtons[0]);

    await waitFor(() => {
      expect(invokeMock).toHaveBeenCalledWith(
        "load_model",
        expect.objectContaining({
          options: expect.objectContaining({
            model_path: "/models/qwen2.5-7b-q4_k_m.gguf",
          }),
        })
      );
      expect(screen.getByText("Ready")).toBeTruthy();
    });

    unmount();
  });

  it("displays engine runtime status and triggers install & tray hide IPC commands", async () => {
    const { unmount } = render(() => <App />);

    await waitFor(() => {
      expect(screen.getByText("No model loaded")).toBeTruthy();
    });

    // Open the Local Models drawer
    const modelsBtn = screen.getByRole("button", { name: /^Models$/i });
    fireEvent.click(modelsBtn);

    await waitFor(() => {
      expect(screen.getByText("Engine Runtime & Tray")).toBeTruthy();
    });

    // Dropdowns below Discovered GGUF Models are collapsed by default; expand Engine Runtime & Tray
    const engineSummary = screen.getByText("Engine Runtime & Tray").closest("summary")!;
    const engineDetails = engineSummary.closest("details")!;
    expect(engineDetails.open).toBe(false);
    fireEvent.click(engineSummary);

    const installBtn = screen.getByRole("button", { name: /Install engine/i });
    fireEvent.click(installBtn);

    await waitFor(() => {
      expect(invokeMock).toHaveBeenCalledWith("install_engine_binary", { release: null });
    });

    const hideBtn = screen.getByRole("button", { name: /Hide to tray/i });
    fireEvent.click(hideBtn);

    await waitFor(() => {
      expect(invokeMock).toHaveBeenCalledWith("enter_cat_nap", undefined);
    });

    unmount();
  });
});
