import { describe, expect, it } from "vitest";
import {
  baseName,
  engineStatusMeta,
  fitTierLabel,
  formatBytes,
  formatParams,
  formatTps,
} from "./format";
import { buildLoadOptions, normalizeIpcError } from "./ipc";
import type { EngineState, InferenceDefaults } from "../types/ipc";

describe("format utilities", () => {
  it("formats byte sizes human-readably", () => {
    expect(formatBytes(0)).toBe("0 B");
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(1024 * 1024 * 512)).toBe("512 MiB");
    expect(formatBytes(4.5 * 1024 ** 3)).toBe("4.50 GiB");
  });

  it("formats parameter counts and throughput", () => {
    expect(formatParams(8_030_000_000)).toBe("8.0B");
    expect(formatParams(14_000_000_000)).toBe("14B");
    expect(formatParams(500_000_000)).toBe("500M");
    expect(formatParams(null)).toBe("—");
    expect(formatTps(42.34)).toBe("42.3 tok/s");
    expect(formatTps(null)).toBe("");
  });

  it("extracts basenames across Windows and POSIX paths", () => {
    expect(baseName("C:\\Users\\cat\\models\\qwen.gguf")).toBe("qwen.gguf");
    expect(baseName("/home/cat/models/llama.gguf")).toBe("llama.gguf");
  });

  it("maps EngineState and generation flag to literal status labels", () => {
    const napping: EngineState = { status: "napping" };
    expect(engineStatusMeta(napping, false).label).toBe("No model");

    const purring: EngineState = {
      status: "purring",
      loaded_at_ms: 1,
      endpoint: { base_url: "http://127.0.0.1:5000", port: 5000, pid: 10 },
      model: {
        model_path: "/m/qwen.gguf",
        model_id: "qwen-7b",
        gpu_layers: 999,
        context_length: 4096,
        threads: null,
        batch_size: 512,
        flash_attention: true,
        kv_cache_type: "f16",
      },
    };
    expect(engineStatusMeta(purring, false).label).toBe("Ready");
    expect(engineStatusMeta(purring, true).label).toBe("Generating…");

    expect(fitTierLabel("purrfect_fit")).toBe("Fits in VRAM");
    expect(fitTierLabel("partial_offload")).toBe("Partial offload");
    expect(fitTierLabel("too_chonky")).toBe("Over budget");
  });
});

describe("IPC helpers", () => {
  it("builds Rust-compatible LoadOptions including Duration structs", () => {
    const defaults: InferenceDefaults = {
      gpu_layers: { mode: "exact", layers: 24 },
      context_length: 8192,
      threads: 6,
      batch_size: 512,
      flash_attention: true,
      mlock: false,
      kv_cache_type: "q8_0",
    };

    const opts = buildLoadOptions("/models/test.gguf", "test-model", defaults, 28);
    expect(opts.model_path).toBe("/models/test.gguf");
    expect(opts.gpu_layers).toEqual({ mode: "exact", layers: 24 });
    expect(opts.recommended_gpu_layers).toBe(28);
    expect(opts.startup_timeout).toEqual({ secs: 120, nanos: 0 });
    expect(opts.health_poll_interval).toEqual({ secs: 0, nanos: 100_000_000 });
    expect(opts.graceful_shutdown_timeout).toEqual({ secs: 5, nanos: 0 });
  });

  it("normalizes structured and unstructured IPC errors", () => {
    expect(normalizeIpcError({ code: "engine_napping", message: "No model" })).toEqual({
      code: "engine_napping",
      message: "No model",
    });
    expect(normalizeIpcError("boom")).toEqual({ code: "ipc_error", message: "boom" });
  });
});
