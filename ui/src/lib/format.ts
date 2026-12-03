import type { EngineState, FitEstimate, FitTier } from "../types/ipc";

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let value = bytes;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  const decimals = idx === 0 ? 0 : value >= 100 ? 0 : value >= 10 ? 1 : 2;
  return `${value.toFixed(decimals)} ${units[idx]}`;
}

export function formatCount(count: number): string {
  if (!Number.isFinite(count) || count <= 0) return "0";
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(1)}M`;
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}k`;
  return `${Math.floor(count)}`;
}

export function formatEta(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds <= 0) return "";
  if (seconds < 60) return `${Math.ceil(seconds)}s left`;
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  if (mins < 60) return `${mins}m ${secs}s left`;
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return `${hrs}h ${remMins}m left`;
}

export function formatParams(params: number | null | undefined): string {
  if (!params || !Number.isFinite(params) || params <= 0) return "—";
  if (params >= 1e9) return `${(params / 1e9).toFixed(params >= 10e9 ? 0 : 1)}B`;
  if (params >= 1e6) return `${(params / 1e6).toFixed(0)}M`;
  return `${params}`;
}

export function formatTps(tps: number | null | undefined): string {
  if (tps == null || !Number.isFinite(tps) || tps <= 0) return "";
  return `${tps.toFixed(1)} tok/s`;
}

export function formatRelativeTime(timestampMs: number, nowMs = Date.now()): string {
  const diffSec = Math.max(0, Math.floor((nowMs - timestampMs) / 1000));
  if (diffSec < 60) return "just now";
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHour = Math.floor(diffMin / 60);
  if (diffHour < 24) return `${diffHour}h ago`;
  const diffDay = Math.floor(diffHour / 24);
  if (diffDay < 7) return `${diffDay}d ago`;
  return new Date(timestampMs).toLocaleDateString();
}

export function baseName(filePath: string): string {
  const parts = filePath.split(/[\\/]/);
  return parts[parts.length - 1] || filePath;
}

export type CatStatusKind = "napping" | "waking" | "purring" | "hunting" | "error";

export interface EngineStatusMeta {
  kind: CatStatusKind;
  label: string;
  detail: string;
}

export function engineStatusMeta(
  state: EngineState,
  isGenerating: boolean
): EngineStatusMeta {
  if (state.status === "purring" && isGenerating) {
    return {
      kind: "hunting",
      label: "Generating…",
      detail: state.model.model_id,
    };
  }

  switch (state.status) {
    case "napping":
      return {
        kind: "napping",
        label: "No model",
        detail: "No model loaded",
      };
    case "waking":
      return {
        kind: "waking",
        label: "Loading model…",
        detail: state.model.model_id,
      };
    case "purring":
      return {
        kind: "purring",
        label: "Ready",
        detail: state.model.model_id,
      };
    case "error":
      return {
        kind: "error",
        label: "Error",
        detail: state.message,
      };
  }
}

export function fitTierClass(tier: FitTier | undefined | null): string {
  switch (tier) {
    case "purrfect_fit":
      return "fit-badge fit-purrfect";
    case "partial_offload":
      return "fit-badge fit-partial";
    case "too_chonky":
      return "fit-badge fit-chonky";
    default:
      return "fit-badge fit-unknown";
  }
}

export function fitTierLabel(tier: FitTier | undefined | null): string {
  switch (tier) {
    case "purrfect_fit":
      return "Fits in VRAM";
    case "partial_offload":
      return "Partial offload";
    case "too_chonky":
      return "Over budget";
    default:
      return "Unknown";
  }
}

export function formatFitSummary(fit: FitEstimate): string {
  const vram = fit.estimated_vram_usage_bytes;
  const ram = fit.estimated_ram_usage_bytes;
  if (vram > 0 && ram >= 512 * 1024 * 1024) {
    return `${formatBytes(vram)} VRAM · ${formatBytes(ram)} RAM`;
  }
  if (vram > 0) {
    return `${formatBytes(vram)} VRAM`;
  }
  return `${formatBytes(fit.total_required_bytes)} RAM`;
}

/**
 * Cross-platform clipboard copy with fallback for WebKitGTK / non-secure contexts.
 */
export async function copyToClipboard(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback
    }
  }

  if (typeof document === "undefined") return false;
  try {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.setAttribute("readonly", "");
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    textarea.style.pointerEvents = "none";
    document.body.appendChild(textarea);
    textarea.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(textarea);
    return ok;
  } catch {
    return false;
  }
}
