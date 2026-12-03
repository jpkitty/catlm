import { describe, expect, it, vi } from "vitest";
import { createRafTokenBatcher, type RafScheduler, type TokenDeltaBatch } from "./rafBatcher";

function createManualScheduler() {
  let nextId = 1;
  const callbacks = new Map<number, () => void>();
  const scheduler: RafScheduler = {
    requestFrame: (cb) => {
      const id = nextId++;
      callbacks.set(id, cb);
      return id;
    },
    cancelFrame: (id) => {
      callbacks.delete(id);
    },
  };

  return {
    scheduler,
    pendingCount: () => callbacks.size,
    tick: () => {
      const snapshot = [...callbacks.entries()];
      callbacks.clear();
      for (const [, cb] of snapshot) {
        cb();
      }
    },
  };
}

describe("createRafTokenBatcher", () => {
  it("coalesces multiple token deltas into a single animation frame", () => {
    const { scheduler, pendingCount, tick } = createManualScheduler();
    const batches: TokenDeltaBatch[] = [];
    const batcher = createRafTokenBatcher((b) => batches.push(b), scheduler);

    batcher.push({ delta: "Hello", ttftMs: 42 });
    batcher.push({ delta: ", " });
    batcher.push({ delta: "cat!", reasoningDelta: "thinking", tokensPerSec: 88.5 });

    expect(pendingCount()).toBe(1);
    expect(batcher.hasPending()).toBe(true);
    expect(batches).toHaveLength(0);

    tick();

    expect(batches).toEqual([
      {
        delta: "Hello, cat!",
        reasoningDelta: "thinking",
        ttftMs: 42,
        tokensPerSec: 88.5,
      },
    ]);
    expect(batcher.hasPending()).toBe(false);
  });

  it("synchronously drains pending deltas on flush() and cancels scheduled frame", () => {
    const { scheduler, pendingCount, tick } = createManualScheduler();
    const onFlush = vi.fn();
    const batcher = createRafTokenBatcher(onFlush, scheduler);

    batcher.push({ delta: "final" });
    expect(pendingCount()).toBe(1);

    batcher.flush();
    expect(onFlush).toHaveBeenCalledTimes(1);
    expect(onFlush).toHaveBeenCalledWith({
      delta: "final",
      reasoningDelta: "",
      ttftMs: null,
      tokensPerSec: null,
    });
    expect(pendingCount()).toBe(0);

    tick();
    expect(onFlush).toHaveBeenCalledTimes(1);
  });

  it("discards pending deltas and cancels frame on cancel()", () => {
    const { scheduler, pendingCount, tick } = createManualScheduler();
    const onFlush = vi.fn();
    const batcher = createRafTokenBatcher(onFlush, scheduler);

    batcher.push({ delta: "stale" });
    batcher.cancel();

    expect(pendingCount()).toBe(0);
    expect(batcher.hasPending()).toBe(false);

    tick();
    expect(onFlush).not.toHaveBeenCalled();
  });
});
