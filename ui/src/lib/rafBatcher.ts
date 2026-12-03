export interface TokenDeltaBatch {
  delta: string;
  reasoningDelta: string;
  ttftMs: number | null;
  tokensPerSec: number | null;
}

export interface RafScheduler {
  requestFrame: (cb: () => void) => number;
  cancelFrame: (id: number) => void;
}

const defaultScheduler: RafScheduler = {
  requestFrame: (cb) => {
    if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
      return window.requestAnimationFrame(cb);
    }
    return setTimeout(cb, 16) as unknown as number;
  },
  cancelFrame: (id) => {
    if (typeof window !== "undefined" && typeof window.cancelAnimationFrame === "function") {
      window.cancelAnimationFrame(id);
      return;
    }
    clearTimeout(id as unknown as ReturnType<typeof setTimeout>);
  },
};

export interface RafTokenBatcher {
  push: (chunk: {
    delta?: string;
    reasoningDelta?: string | null;
    ttftMs?: number | null;
    tokensPerSec?: number | null;
  }) => void;
  flush: () => void;
  cancel: () => void;
  hasPending: () => boolean;
}

/**
 * Coalesces high-frequency SSE token deltas into a single flush per animation frame (~60fps)
 * so reactive UI updates stay O(1) per frame without dropping any characters.
 */
export function createRafTokenBatcher(
  onFlush: (batch: TokenDeltaBatch) => void,
  scheduler: RafScheduler = defaultScheduler
): RafTokenBatcher {
  let pendingDelta = "";
  let pendingReasoning = "";
  let pendingTtft: number | null = null;
  let pendingTps: number | null = null;
  let frameId: number | null = null;
  let dirty = false;

  const drain = (): void => {
    frameId = null;
    if (!dirty) return;

    const batch: TokenDeltaBatch = {
      delta: pendingDelta,
      reasoningDelta: pendingReasoning,
      ttftMs: pendingTtft,
      tokensPerSec: pendingTps,
    };

    pendingDelta = "";
    pendingReasoning = "";
    pendingTtft = null;
    pendingTps = null;
    dirty = false;

    onFlush(batch);
  };

  const push: RafTokenBatcher["push"] = (chunk) => {
    if (chunk.delta) {
      pendingDelta += chunk.delta;
      dirty = true;
    }
    if (chunk.reasoningDelta) {
      pendingReasoning += chunk.reasoningDelta;
      dirty = true;
    }
    if (chunk.ttftMs != null && pendingTtft == null) {
      pendingTtft = chunk.ttftMs;
      dirty = true;
    }
    if (chunk.tokensPerSec != null) {
      pendingTps = chunk.tokensPerSec;
      dirty = true;
    }

    if (dirty && frameId === null) {
      frameId = scheduler.requestFrame(drain);
    }
  };

  const flush = (): void => {
    if (frameId !== null) {
      scheduler.cancelFrame(frameId);
      frameId = null;
    }
    drain();
  };

  const cancel = (): void => {
    if (frameId !== null) {
      scheduler.cancelFrame(frameId);
      frameId = null;
    }
    pendingDelta = "";
    pendingReasoning = "";
    pendingTtft = null;
    pendingTps = null;
    dirty = false;
  };

  const hasPending = (): boolean => dirty;

  return { push, flush, cancel, hasPending };
}
