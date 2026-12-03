import { For, Show, createEffect, createSignal, onCleanup, type JSX } from "solid-js";
import type { ChatMessageRecord, ChatSession, EngineState } from "../types/ipc";
import { copyToClipboard, engineStatusMeta, formatTps } from "../lib/format";
import {
  CatLogoIcon,
  MaximizeIcon,
  MinimizeIcon,
  SendIcon,
  SlidersIcon,
  StopIcon,
} from "./CatIcons";
import { MarkdownView } from "./MarkdownView";

export interface StreamingDraft {
  requestId: string | null;
  sessionId: string;
  content: string;
  reasoning: string;
  ttftMs: number | null;
  tokensPerSec: number | null;
}

interface ChatViewProps {
  session: ChatSession | null;
  messages: ChatMessageRecord[];
  engineState: EngineState;
  streaming: StreamingDraft | null;
  drawerOpen: boolean;
  isFullscreen: boolean;
  onSendMessage: (content: string) => void;
  onStopGeneration: () => void;
  onToggleDrawer: () => void;
  onToggleFullscreen: () => void;
}

const STARTER_PROMPTS = [
  "Explain GGUF quantization tradeoffs",
  "Summarize a passage into bullet points",
  "Help me debug a piece of code",
];

export function ChatView(props: ChatViewProps): JSX.Element {
  const [input, setInput] = createSignal("");
  const [stickToBottom, setStickToBottom] = createSignal(true);
  let scrollEl: HTMLDivElement | undefined;
  let textareaEl: HTMLTextAreaElement | undefined;
  const copyTimers = new Set<ReturnType<typeof setTimeout>>();

  onCleanup(() => {
    for (const timer of copyTimers) {
      clearTimeout(timer);
    }
    copyTimers.clear();
  });

  const isGeneratingHere = () =>
    props.streaming !== null &&
    props.session !== null &&
    props.streaming.sessionId === props.session.id;

  const isAnyGenerating = () => props.streaming !== null;
  const statusMeta = () => engineStatusMeta(props.engineState, isAnyGenerating());

  const scrollToBottom = (smooth = false) => {
    if (!scrollEl) return;
    setStickToBottom(true);
    if (smooth && typeof scrollEl.scrollTo === "function") {
      scrollEl.scrollTo({ top: scrollEl.scrollHeight, behavior: "smooth" });
    } else {
      scrollEl.scrollTop = scrollEl.scrollHeight;
    }
  };

  const handleScroll = () => {
    if (!scrollEl) return;
    const distanceFromBottom =
      scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight;
    setStickToBottom(distanceFromBottom < 80);
  };

  // Auto-scroll when messages arrive or streaming draft grows, only if stuck to bottom.
  createEffect(() => {
    void props.messages.length;
    void props.streaming?.content.length;
    void props.streaming?.reasoning.length;
    if (stickToBottom() && scrollEl) {
      scrollEl.scrollTop = scrollEl.scrollHeight;
    }
  });

  // Reset stick-to-bottom on session switch.
  createEffect(() => {
    void props.session?.id;
    setStickToBottom(true);
    if (scrollEl) {
      scrollEl.scrollTop = scrollEl.scrollHeight;
    }
  });

  const resizeTextarea = () => {
    if (!textareaEl) return;
    textareaEl.style.height = "auto";
    textareaEl.style.height = `${Math.min(textareaEl.scrollHeight, 180)}px`;
  };

  const applyStarterPrompt = (prompt: string) => {
    setInput(prompt);
    queueMicrotask(() => {
      resizeTextarea();
      textareaEl?.focus();
    });
  };

  const submit = () => {
    const trimmed = input().trim();
    if (!trimmed || isAnyGenerating() || props.engineState.status !== "purring") {
      return;
    }
    setInput("");
    if (textareaEl) {
      textareaEl.style.height = "auto";
    }
    setStickToBottom(true);
    props.onSendMessage(trimmed);
  };

  // Delegated copy-code handler: zero per-block DOM listeners, zero leaks.
  const handleMessagesClick = async (event: MouseEvent) => {
    const target = event.target as HTMLElement | null;
    const btn = target?.closest<HTMLButtonElement>("button[data-copy-code]");
    if (!btn) return;
    const codeEl = btn.closest(".code-block")?.querySelector("pre code");
    const text = codeEl?.textContent ?? "";
    if (!text) return;

    const ok = await copyToClipboard(text);
    btn.textContent = ok ? "Copied" : "Failed";
    const timer = setTimeout(() => {
      btn.textContent = "Copy";
      copyTimers.delete(timer);
    }, 1400);
    copyTimers.add(timer);
  };

  const canSend = () =>
    input().trim().length > 0 &&
    !isAnyGenerating() &&
    props.engineState.status === "purring";

  const showModelDetailInHeader = () =>
    props.engineState.status === "purring" || props.engineState.status === "waking";

  const unloadedHeading = () => {
    switch (props.engineState.status) {
      case "waking":
        return "Loading model…";
      case "error":
        return "Model failed to load";
      default:
        return "No model loaded";
    }
  };

  const unloadedDescription = () => {
    switch (props.engineState.status) {
      case "waking":
        return `Starting ${props.engineState.model.model_id} on your local hardware.`;
      case "error":
        return props.engineState.message;
      default:
        return "Run GGUF language models privately on this device. Choose a local model to begin.";
    }
  };

  return (
    <main class="chat-main">
      <header class="chat-header">
        <div class="chat-header-left">
          <h1 class="chat-session-title">{props.session?.title ?? "CatLM"}</h1>
        </div>

        <div class="chat-header-right">
          <button
            type="button"
            class={`model-trigger ${props.engineState.status !== "napping" ? `status-${statusMeta().kind}` : ""}`}
            onClick={() => props.onToggleDrawer()}
            aria-expanded={props.drawerOpen}
            aria-label={
              props.engineState.status === "napping"
                ? "Models"
                : `Models: ${statusMeta().label}${showModelDetailInHeader() ? `, ${statusMeta().detail}` : ""}`
            }
            title={
              props.engineState.status === "napping"
                ? "Open local models"
                : statusMeta().detail
            }
          >
            <Show
              when={props.engineState.status !== "napping"}
              fallback={<span class="model-trigger-label">Models</span>}
            >
              <span class="status-dot" aria-hidden="true" />
              <span class="model-trigger-label">{statusMeta().label}</span>
              <Show when={showModelDetailInHeader()}>
                <span class="status-detail">· {statusMeta().detail}</span>
              </Show>
            </Show>
            <span class="model-trigger-icon">
              <SlidersIcon size={15} />
            </span>
          </button>

          <button
            type="button"
            class="header-icon-btn"
            aria-pressed={props.isFullscreen}
            aria-label={props.isFullscreen ? "Exit fullscreen" : "Enter fullscreen"}
            title={props.isFullscreen ? "Exit Fullscreen (F11)" : "Enter Fullscreen (F11)"}
            onClick={() => props.onToggleFullscreen()}
          >
            <Show when={props.isFullscreen} fallback={<MaximizeIcon size={14} />}>
              <MinimizeIcon size={14} />
            </Show>
          </button>
        </div>
      </header>

      <div
        class="messages-scroll"
        ref={scrollEl}
        onScroll={handleScroll}
        onClick={handleMessagesClick}
      >
        <div class="messages-inner">
          <Show
            when={props.messages.length > 0 || isGeneratingHere()}
            fallback={
              <div class="empty-state">
                <Show
                  when={props.engineState.status === "purring" ? props.engineState : null}
                  fallback={
                    <>
                      <div class="empty-state-cat">
                        <CatLogoIcon size={34} />
                      </div>
                      <h2>{unloadedHeading()}</h2>
                      <p>{unloadedDescription()}</p>
                      <button
                        type="button"
                        class="btn-primary-sm"
                        onClick={() => props.onToggleDrawer()}
                      >
                        Choose a model
                      </button>
                    </>
                  }
                >
                  {(ready) => (
                    <>
                      <div class="empty-state-cat">
                        <CatLogoIcon size={34} />
                      </div>
                      <h2>{ready().model.model_id}</h2>
                      <div class="empty-model-specs">
                        Context {ready().model.context_length.toLocaleString()} ·{" "}
                        {ready().model.gpu_layers} GPU layers
                      </div>
                      <div class="starter-prompts">
                        <For each={STARTER_PROMPTS}>
                          {(prompt) => (
                            <button
                              type="button"
                              class="starter-chip"
                              onClick={() => applyStarterPrompt(prompt)}
                            >
                              {prompt}
                            </button>
                          )}
                        </For>
                      </div>
                    </>
                  )}
                </Show>
              </div>
            }
          >
            <For each={props.messages}>
              {(msg) => (
                <article class={`message-row ${msg.role}`}>
                  <div class="message-bubble">
                    <Show when={msg.role === "assistant"} fallback={msg.content}>
                      <Show when={msg.reasoning}>
                        {(reasoning) => (
                          <details class="reasoning-box">
                            <summary>Model reasoning</summary>
                            <div class="reasoning-content">{reasoning()}</div>
                          </details>
                        )}
                      </Show>
                      <MarkdownView content={msg.content} />
                    </Show>
                  </div>

                  <Show when={msg.role === "assistant"}>
                    <div class="message-meta">
                      <Show when={msg.model_id}>
                        <span>{msg.model_id}</span>
                      </Show>
                      <Show when={msg.ttft_ms != null}>
                        <span class="meta-sep">·</span>
                        <span>First token {msg.ttft_ms} ms</span>
                      </Show>
                      <Show when={msg.tokens_per_sec != null}>
                        <span class="meta-sep">·</span>
                        <span>{formatTps(msg.tokens_per_sec)}</span>
                      </Show>
                      <Show when={msg.aborted}>
                        <span class="meta-sep">·</span>
                        <span class="aborted-tag">Stopped</span>
                      </Show>
                    </div>
                  </Show>
                </article>
              )}
            </For>

            <Show when={isGeneratingHere() && props.streaming}>
              {(draft) => {
                const isWaitingForFirstToken = () =>
                  draft().content.length === 0 && draft().reasoning.length === 0;
                return (
                  <article class="message-row assistant" aria-busy="true">
                    <div class="message-bubble">
                      <Show when={draft().reasoning.length > 0}>
                        <details class="reasoning-box">
                          <summary>Model reasoning…</summary>
                          <div class="reasoning-content">{draft().reasoning}</div>
                        </details>
                      </Show>
                      <Show
                        when={!isWaitingForFirstToken()}
                        fallback={
                          <div class="streaming-status-line">
                            <span>Waiting for first token…</span>
                          </div>
                        }
                      >
                        <Show when={draft().content.length > 0}>
                          <MarkdownView content={draft().content} streaming />
                        </Show>
                      </Show>
                    </div>
                    <Show when={!isWaitingForFirstToken()}>
                      <div class="message-meta">
                        <span>Generating…</span>
                        <Show when={draft().ttftMs != null}>
                          <span class="meta-sep">·</span>
                          <span>First token {draft().ttftMs} ms</span>
                        </Show>
                        <Show when={draft().tokensPerSec != null}>
                          <span class="meta-sep">·</span>
                          <span>{formatTps(draft().tokensPerSec)}</span>
                        </Show>
                      </div>
                    </Show>
                  </article>
                );
              }}
            </Show>
          </Show>
        </div>
      </div>

      <Show when={!stickToBottom() && (props.messages.length > 0 || isGeneratingHere())}>
        <button
          type="button"
          class="jump-latest-btn"
          onClick={() => scrollToBottom(true)}
        >
          ↓ Jump to latest
        </button>
      </Show>

      <div class="composer-wrap">
        <Show
          when={props.engineState.status === "purring"}
          fallback={
            <div class="composer-box inactive">
              <span class="composer-inactive-text">
                {props.engineState.status === "waking"
                  ? `Loading ${props.engineState.model.model_id}…`
                  : "Load a local model to start messaging."}
              </span>
              <button
                type="button"
                class="btn-primary-sm"
                onClick={() => props.onToggleDrawer()}
              >
                Choose a model
              </button>
            </div>
          }
        >
          <div class="composer-box">
            <textarea
              ref={textareaEl}
              class="composer-input"
              rows={1}
              placeholder="Message your local model…"
              aria-label="Chat message"
              value={input()}
              onInput={(e) => {
                setInput(e.currentTarget.value);
                resizeTextarea();
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submit();
                } else if (e.key === "Escape" && isAnyGenerating()) {
                  e.preventDefault();
                  props.onStopGeneration();
                }
              }}
            />

            <div class="composer-actions">
              <Show
                when={isAnyGenerating()}
                fallback={
                  <button
                    type="button"
                    class="btn-send"
                    disabled={!canSend()}
                    onClick={submit}
                  >
                    <SendIcon size={14} />
                    <span>Send</span>
                  </button>
                }
              >
                <button
                  type="button"
                  class="btn-stop"
                  onClick={() => props.onStopGeneration()}
                  title="Stop generation (Esc)"
                >
                  <StopIcon size={12} />
                  <span>Stop</span>
                </button>
              </Show>
            </div>
          </div>
        </Show>

        <div class="composer-hint">
          <span>
            {props.engineState.status === "purring"
              ? `Context: ${props.engineState.model.context_length.toLocaleString()} · GPU layers: ${props.engineState.model.gpu_layers}`
              : "Local inference on this device"}
          </span>
          <span>
            {isAnyGenerating()
              ? "Esc to stop"
              : props.engineState.status === "purring"
                ? "Enter to send · Shift+Enter for newline"
                : "Ctrl+K to search chats"}
          </span>
        </div>
      </div>
    </main>
  );
}
