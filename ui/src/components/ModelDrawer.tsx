import { For, Show, createEffect, createSignal, type JSX } from "solid-js";
import type {
  AppConfig,
  EngineBinaryStatus,
  EngineInstallProgress,
  EngineState,
  GpuLayerMode,
  HardwareProfile,
  InferenceDefaults,
  KvCacheType,
  LocalModelEntry,
} from "../types/ipc";
import {
  fitTierClass,
  fitTierLabel,
  formatBytes,
  formatFitSummary,
  formatParams,
} from "../lib/format";
import { ChevronDownIcon, CloseIcon, FolderIcon, RefreshIcon } from "./CatIcons";

interface ModelDrawerProps {
  config: AppConfig | null;
  hardware: HardwareProfile | null;
  engineState: EngineState;
  engineBinary: EngineBinaryStatus | null;
  engineInstallProgress: EngineInstallProgress | null;
  installingEngine: boolean;
  models: LocalModelEntry[];
  scanning: boolean;
  loadingModelPath: string | null;
  onClose: () => void;
  onPickModelsDir: () => void;
  onScanModels: () => void;
  onLoadModel: (model: LocalModelEntry, inference: InferenceDefaults) => void;
  onUnloadModel: () => void;
  onSaveInferenceDefaults: (inference: InferenceDefaults) => void;
  onInstallEngine: () => void;
  onToggleMinimizeToTray: (enabled: boolean) => void;
  onEnterCatNap: () => void;
}

const CONTEXT_PRESETS = [2048, 4096, 8192, 16384, 32768];

export function ModelDrawer(props: ModelDrawerProps): JSX.Element {
  const [gpuMode, setGpuMode] = createSignal<"auto" | "all" | "cpu_only" | "exact">("auto");
  const [exactLayers, setExactLayers] = createSignal(32);
  const [contextLength, setContextLength] = createSignal(4096);
  const [threads, setThreads] = createSignal<string>("");
  const [kvCacheType, setKvCacheType] = createSignal<KvCacheType>("f16");
  const [flashAttention, setFlashAttention] = createSignal(true);
  const [mlock, setMlock] = createSignal(false);
  const [batchSize, setBatchSize] = createSignal(512);

  createEffect(() => {
    const inf = props.config?.inference;
    if (!inf) return;
    setGpuMode(inf.gpu_layers.mode);
    if (inf.gpu_layers.mode === "exact") {
      setExactLayers(inf.gpu_layers.layers);
    }
    setContextLength(inf.context_length);
    setThreads(inf.threads != null ? String(inf.threads) : "");
    setKvCacheType(inf.kv_cache_type);
    setFlashAttention(inf.flash_attention);
    setMlock(inf.mlock);
    setBatchSize(inf.batch_size);
  });

  const buildInference = (): InferenceDefaults => {
    let gpu_layers: GpuLayerMode;
    switch (gpuMode()) {
      case "all":
        gpu_layers = { mode: "all" };
        break;
      case "cpu_only":
        gpu_layers = { mode: "cpu_only" };
        break;
      case "exact":
        gpu_layers = { mode: "exact", layers: Math.max(0, Math.round(exactLayers())) };
        break;
      default:
        gpu_layers = { mode: "auto" };
        break;
    }

    const parsedThreads = threads().trim() === "" ? null : Math.max(1, Number(threads()));

    return {
      gpu_layers,
      context_length: Math.max(256, Math.round(contextLength())),
      threads: parsedThreads && Number.isFinite(parsedThreads) ? Math.round(parsedThreads) : null,
      batch_size: Math.max(16, Math.round(batchSize())),
      flash_attention: flashAttention(),
      mlock: mlock(),
      kv_cache_type: kvCacheType(),
    };
  };

  const activeModelPath = () => {
    const st = props.engineState;
    if (st.status === "purring" || st.status === "waking") {
      return st.model.model_path;
    }
    return null;
  };

  const isEngineBusy = () =>
    props.engineState.status === "waking" || props.loadingModelPath !== null;

  const primaryGpu = () => {
    const hw = props.hardware;
    if (!hw || hw.primary_gpu_index === null) return null;
    return hw.gpus[hw.primary_gpu_index] ?? null;
  };

  const gpuModeSummary = () => {
    switch (gpuMode()) {
      case "all":
        return "All GPU";
      case "cpu_only":
        return "CPU only";
      case "exact":
        return `${exactLayers()} layers`;
      default:
        return "Auto";
    }
  };

  return (
    <aside class="model-drawer" aria-label="Local models and offload controls">
      <div class="drawer-header">
        <h2>Local Models</h2>
        <button
          type="button"
          class="btn-icon"
          onClick={() => props.onClose()}
          aria-label="Close models panel"
        >
          <CloseIcon size={15} />
        </button>
      </div>

      <div class="drawer-body">
        <section class="drawer-section">
          <div class="drawer-section-title">
            <span>Discovered GGUF Models ({props.models.length})</span>
            <div class="drawer-section-actions">
              <button
                type="button"
                class="btn-secondary-sm"
                disabled={props.scanning}
                onClick={() => props.onScanModels()}
              >
                <RefreshIcon size={13} class={props.scanning ? "spin" : undefined} />
                <span>{props.scanning ? "Scanning…" : "Scan"}</span>
              </button>
              <Show
                when={
                  props.engineState.status === "purring" ||
                  props.engineState.status === "waking"
                }
              >
                <button
                  type="button"
                  class="btn-danger-soft"
                  onClick={() => props.onUnloadModel()}
                >
                  Unload
                </button>
              </Show>
            </div>
          </div>

          <Show
            when={props.models.length > 0}
            fallback={
              <div class="drawer-empty-note">
                No local <code>.gguf</code> models found. Click <strong>Scan</strong> or choose
                your models folder in <strong>Device &amp; Folder</strong> below.
              </div>
            }
          >
            <div class="model-list">
              <For each={props.models}>
                {(model) => {
                  const isLoaded = () => activeModelPath() === model.path;
                  const isLoadingThis = () => props.loadingModelPath === model.path;

                  return (
                    <div class={`model-row ${isLoaded() ? "loaded" : ""}`}>
                      <div class="model-card-top">
                        <div class="model-name">{model.display_name}</div>
                        <Show
                          when={isLoaded()}
                          fallback={
                            <button
                              type="button"
                              class="btn-primary-sm"
                              disabled={isEngineBusy()}
                              onClick={() => props.onLoadModel(model, buildInference())}
                            >
                              {isLoadingThis() ? "Loading…" : "Load"}
                            </button>
                          }
                        >
                          <button
                            type="button"
                            class="btn-danger-soft"
                            onClick={() => props.onUnloadModel()}
                          >
                            Unload
                          </button>
                        </Show>
                      </div>

                      <div class="model-tags">
                        <Show when={model.quantization}>
                          <span class="tag-pill">{model.quantization}</span>
                        </Show>
                        <span class="tag-pill">{formatBytes(model.total_size_bytes)}</span>
                        <Show when={model.metadata.parameter_count}>
                          <span class="tag-pill">
                            {formatParams(model.metadata.parameter_count)}
                          </span>
                        </Show>
                      </div>

                      <Show when={model.fit}>
                        {(fit) => (
                          <div class="model-fit-line" title={fit().notes.join(" ")}>
                            <span class={fitTierClass(fit().tier)}>
                              {fitTierLabel(fit().tier)}
                            </span>
                            <span class="fit-mem-detail">{formatFitSummary(fit())}</span>
                          </div>
                        )}
                      </Show>
                    </div>
                  );
                }}
              </For>
            </div>
          </Show>
        </section>

        <details class="drawer-dropdown">
          <summary class="drawer-dropdown-summary">
            <span>Device &amp; Folder</span>
            <span class="drawer-dropdown-summary-meta">
              <Show when={primaryGpu()} fallback={<span>{props.hardware ? `${props.hardware.cpu.physical_cores}C CPU` : ""}</span>}>
                {(gpu) => <span>{gpu().name}</span>}
              </Show>
              <span class="drawer-dropdown-chevron" aria-hidden="true">
                <ChevronDownIcon size={14} />
              </span>
            </span>
          </summary>

          <div class="drawer-dropdown-body">
            <Show when={props.hardware}>
              {(hw) => (
                <div class="device-budget-bar">
                  <span>
                    <Show
                      when={primaryGpu()}
                      fallback={<strong>{hw().cpu.physical_cores}C CPU</strong>}
                    >
                      {(gpu) => <strong>{gpu().name}</strong>}
                    </Show>
                  </span>
                  <span class="fit-mem-detail">
                    {hw().effective_vram_bytes > 0
                      ? `${formatBytes(hw().effective_vram_bytes)} VRAM · ${formatBytes(hw().effective_ram_bytes)} RAM`
                      : `${formatBytes(hw().effective_ram_bytes)} RAM`}
                  </span>
                </div>
              )}
            </Show>

            <div class="dir-row">
              <span class="dir-path" title={props.config?.models_dir ?? ""}>
                {props.config?.models_dir ?? "Loading…"}
              </span>
              <button
                type="button"
                class="btn-secondary-sm"
                onClick={() => props.onPickModelsDir()}
                title="Choose models folder"
                aria-label="Choose models folder"
              >
                <FolderIcon size={13} />
              </button>
            </div>
          </div>
        </details>

        <details class="drawer-dropdown">
          <summary class="drawer-dropdown-summary">
            <span>Load Settings</span>
            <span class="drawer-dropdown-summary-meta">
              <span>
                {gpuModeSummary()} · {contextLength().toLocaleString()} ctx
              </span>
              <span class="drawer-dropdown-chevron" aria-hidden="true">
                <ChevronDownIcon size={14} />
              </span>
            </span>
          </summary>

          <div class="drawer-dropdown-body">
            <div class="form-grid">
              <div class="field">
                <label for="ngl-mode">
                  GPU layers <span class="flag-hint">-ngl</span>
                </label>
                <select
                  id="ngl-mode"
                  value={gpuMode()}
                  onChange={(e) =>
                    setGpuMode(e.currentTarget.value as "auto" | "all" | "cpu_only" | "exact")
                  }
                >
                  <option value="auto">Auto (recommended fit)</option>
                  <option value="all">All GPU layers</option>
                  <option value="cpu_only">CPU only</option>
                  <option value="exact">Custom layer count</option>
                </select>
              </div>

              <Show when={gpuMode() === "exact"}>
                <div class="field">
                  <div class="field-row">
                    <label for="ngl-exact">Offload layers</label>
                    <span class="tag-pill">{exactLayers()}</span>
                  </div>
                  <input
                    id="ngl-exact"
                    type="range"
                    min={0}
                    max={128}
                    step={1}
                    value={exactLayers()}
                    onInput={(e) => setExactLayers(Number(e.currentTarget.value))}
                  />
                </div>
              </Show>

              <div class="field">
                <div class="field-row">
                  <label for="ctx-length">
                    Context length <span class="flag-hint">-c</span>
                  </label>
                  <span class="tag-pill">{contextLength().toLocaleString()}</span>
                </div>
                <select
                  id="ctx-length"
                  value={String(contextLength())}
                  onChange={(e) => setContextLength(Number(e.currentTarget.value))}
                >
                  <For each={CONTEXT_PRESETS}>
                    {(preset) => (
                      <option value={String(preset)}>{preset.toLocaleString()} tokens</option>
                    )}
                  </For>
                </select>
              </div>

              <div class="field">
                <div class="field-row">
                  <label for="cpu-threads">
                    CPU threads <span class="flag-hint">-t</span>
                  </label>
                  <span class="tag-pill">
                    rec: {props.hardware?.cpu.recommended_threads ?? "auto"}
                  </span>
                </div>
                <input
                  id="cpu-threads"
                  type="number"
                  min={1}
                  max={props.hardware?.cpu.logical_cores ?? 128}
                  placeholder={`Auto (${props.hardware?.cpu.recommended_threads ?? "default"})`}
                  value={threads()}
                  onInput={(e) => setThreads(e.currentTarget.value)}
                />
              </div>

              <div class="field">
                <label for="kv-cache">KV cache quantization</label>
                <select
                  id="kv-cache"
                  value={kvCacheType()}
                  onChange={(e) => setKvCacheType(e.currentTarget.value as KvCacheType)}
                >
                  <option value="f16">F16 (highest quality)</option>
                  <option value="q8_0">Q8_0 (balanced VRAM)</option>
                  <option value="q4_0">Q4_0 (lowest VRAM)</option>
                </select>
              </div>

              <label class="checkbox-row">
                <span>
                  Flash Attention <span class="flag-hint">-fa</span>
                </span>
                <input
                  type="checkbox"
                  checked={flashAttention()}
                  onChange={(e) => setFlashAttention(e.currentTarget.checked)}
                />
              </label>

              <label class="checkbox-row">
                <span>
                  Lock weights in RAM <span class="flag-hint">--mlock</span>
                </span>
                <input
                  type="checkbox"
                  checked={mlock()}
                  onChange={(e) => setMlock(e.currentTarget.checked)}
                />
              </label>

              <div class="field-row">
                <span />
                <button
                  type="button"
                  class="btn-secondary-sm"
                  onClick={() => props.onSaveInferenceDefaults(buildInference())}
                >
                  Save defaults
                </button>
              </div>
            </div>
          </div>
        </details>

        <details class="drawer-dropdown">
          <summary class="drawer-dropdown-summary">
            <span>Engine Runtime &amp; Tray</span>
            <span class="drawer-dropdown-summary-meta">
              <span>{props.engineBinary?.installed ? "Installed" : "Not installed"}</span>
              <span class="drawer-dropdown-chevron" aria-hidden="true">
                <ChevronDownIcon size={14} />
              </span>
            </span>
          </summary>

          <div class="drawer-dropdown-body">
            <div class="field-row">
              <div class="model-tags">
                <span class="tag-pill">
                  Backend:{" "}
                  {props.engineBinary?.recommended_backend ??
                    props.hardware?.recommended_backend ??
                    "cpu_only"}
                </span>
                <span class="tag-pill">
                  {props.engineBinary?.installed
                    ? `llama-server ${props.engineBinary.installed.version ?? "(local)"}`
                    : "Not installed"}
                </span>
              </div>
              <button
                type="button"
                class="btn-secondary-sm"
                disabled={props.installingEngine}
                onClick={() => props.onInstallEngine()}
              >
                <span>
                  {props.installingEngine
                    ? "Installing…"
                    : props.engineBinary?.installed
                      ? "Update engine"
                      : "Install engine"}
                </span>
              </button>
            </div>

            <Show when={props.engineInstallProgress}>
              {(prog) => (
                <div class="drawer-empty-note">
                  {prog().message ?? prog().phase}
                  {prog().total_bytes
                    ? ` (${formatBytes(prog().downloaded_bytes)} / ${formatBytes(prog().total_bytes!)})`
                    : ""}
                </div>
              )}
            </Show>

            <div class="toggle-row">
              <label class="checkbox-field">
                <input
                  type="checkbox"
                  checked={props.config?.ui.minimize_to_tray ?? true}
                  onChange={(e) => props.onToggleMinimizeToTray(e.currentTarget.checked)}
                />
                <span>Keep running in tray when closed</span>
              </label>
              <button
                type="button"
                class="btn-secondary-sm"
                onClick={() => props.onEnterCatNap()}
                title="Close this window while keeping the local API server running in the system tray"
              >
                Hide to tray
              </button>
            </div>
          </div>
        </details>
      </div>
    </aside>
  );
}
