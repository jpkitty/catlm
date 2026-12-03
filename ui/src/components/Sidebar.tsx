import { For, Show, createEffect, createSignal, onCleanup, type JSX } from "solid-js";
import type {
  ChatSearchHit,
  ChatSession,
  GatewayStatus,
  HardwareProfile,
  ThemeMode,
} from "../types/ipc";
import { formatBytes, formatRelativeTime } from "../lib/format";
import {
  CatLogoIcon,
  ChatIcon,
  CloseIcon,
  CompassIcon,
  MoonIcon,
  PlusIcon,
  SearchIcon,
  SunIcon,
  TrashIcon,
} from "./CatIcons";

export type AppTab = "chat" | "discover";

interface SidebarProps {
  activeTab: AppTab;
  activeDownloadCount: number;
  sessions: ChatSession[];
  activeSessionId: string | null;
  searchQuery: string;
  searchHits: ChatSearchHit[];
  searching: boolean;
  hardware: HardwareProfile | null;
  gateway: GatewayStatus | null;
  theme: ThemeMode;
  searchInputRef?: (el: HTMLInputElement) => void;
  onTabChange: (tab: AppTab) => void;
  onNewChat: () => void;
  onSelectSession: (sessionId: string) => void;
  onDeleteSession: (sessionId: string) => void;
  onSearchChange: (query: string) => void;
  onThemeChange: (theme: ThemeMode) => void;
}

export function Sidebar(props: SidebarProps): JSX.Element {
  const [localQuery, setLocalQuery] = createSignal(props.searchQuery);
  let debounceTimer: ReturnType<typeof setTimeout> | null = null;

  createEffect(() => {
    setLocalQuery(props.searchQuery);
  });

  onCleanup(() => {
    if (debounceTimer !== null) {
      clearTimeout(debounceTimer);
    }
  });

  const handleInput = (value: string) => {
    setLocalQuery(value);
    if (debounceTimer !== null) {
      clearTimeout(debounceTimer);
    }
    debounceTimer = setTimeout(() => {
      props.onSearchChange(value);
    }, 180);
  };

  const clearSearch = () => {
    if (debounceTimer !== null) {
      clearTimeout(debounceTimer);
      debounceTimer = null;
    }
    setLocalQuery("");
    props.onSearchChange("");
  };

  const hardwareSummary = () => {
    const hw = props.hardware;
    if (!hw) return "Probing hardware...";
    const primaryGpu =
      hw.primary_gpu_index !== null ? hw.gpus[hw.primary_gpu_index] : null;
    if (primaryGpu) {
      return `${primaryGpu.name} · ${formatBytes(hw.effective_vram_bytes)}`;
    }
    return `${hw.cpu.physical_cores}C CPU · ${formatBytes(hw.effective_ram_bytes)}`;
  };

  const isSearchingMode = () => localQuery().trim().length > 0;

  const isDark = () => {
    if (props.theme === "midnight_panther_dark") return true;
    if (props.theme === "calico_light") return false;
    return (
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches
    );
  };

  const toggleTheme = () => {
    props.onThemeChange(isDark() ? "calico_light" : "midnight_panther_dark");
  };

  return (
    <aside class="sidebar" aria-label="Chat history">
      <div class="sidebar-header">
        <div class="brand">
          <span class="brand-icon">
            <CatLogoIcon size={22} />
          </span>
          <span>CatLM</span>
        </div>

        <button
          type="button"
          role="switch"
          aria-checked={isDark()}
          class={`theme-slider ${isDark() ? "is-dark" : ""}`}
          onClick={toggleTheme}
          aria-label={isDark() ? "Switch to day mode" : "Switch to night mode"}
          title={isDark() ? "Night mode (click for Day)" : "Day mode (click for Night)"}
        >
          <span class="theme-slider-icon sun" aria-hidden="true">
            <SunIcon size={11} />
          </span>
          <span class="theme-slider-icon moon" aria-hidden="true">
            <MoonIcon size={11} />
          </span>
          <span class="theme-slider-thumb" aria-hidden="true" />
        </button>
      </div>

      <div class="sidebar-actions">
        <button
          type="button"
          class="btn-primary-sm btn-new-chat"
          onClick={() => props.onNewChat()}
          title="New Chat (Ctrl+N)"
        >
          <PlusIcon size={14} />
          <span>New Chat</span>
        </button>
      </div>

      <div class="sidebar-nav" role="tablist" aria-label="Workspace view">
        <button
          type="button"
          role="tab"
          aria-selected={props.activeTab === "chat"}
          class={`nav-tab ${props.activeTab === "chat" ? "active" : ""}`}
          onClick={() => props.onTabChange("chat")}
        >
          <ChatIcon size={15} />
          <span>Chat</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={props.activeTab === "discover"}
          class={`nav-tab ${props.activeTab === "discover" ? "active" : ""}`}
          onClick={() => props.onTabChange("discover")}
        >
          <CompassIcon size={15} />
          <span>Discover</span>
          <Show when={props.activeDownloadCount > 0}>
            <span class="nav-badge">{props.activeDownloadCount}</span>
          </Show>
        </button>
      </div>

      <div class="sidebar-search">
        <div class="search-box">
          <SearchIcon size={14} />
          <input
            ref={props.searchInputRef}
            type="text"
            placeholder="Search chats (Ctrl+K)"
            aria-label="Search chats"
            value={localQuery()}
            onInput={(e) => handleInput(e.currentTarget.value)}
          />
          <Show when={localQuery().length > 0}>
            <button
              type="button"
              class="btn-icon"
              style={{ width: "20px", height: "20px" }}
              onClick={clearSearch}
              aria-label="Clear search"
            >
              <CloseIcon size={12} />
            </button>
          </Show>
        </div>
      </div>

      <div class="sidebar-list">
        <Show
          when={isSearchingMode()}
          fallback={
            <Show
              when={props.sessions.length > 0}
              fallback={
                <div class="sidebar-empty">
                  No conversations yet. Start a new chat.
                </div>
              }
            >
              <For each={props.sessions}>
                {(session) => (
                  <div
                    class={`session-item ${props.activeSessionId === session.id ? "active" : ""}`}
                    onClick={() => props.onSelectSession(session.id)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        props.onSelectSession(session.id);
                      }
                    }}
                  >
                    <div class="session-item-body">
                      <div class="session-title">{session.title}</div>
                      <div class="session-meta">
                        <span>{session.message_count} msg</span>
                        <span>·</span>
                        <span>{formatRelativeTime(session.updated_at_ms)}</span>
                      </div>
                    </div>
                    <button
                      type="button"
                      class="btn-icon session-delete"
                      aria-label={`Delete ${session.title}`}
                      title="Delete chat"
                      onClick={(e) => {
                        e.stopPropagation();
                        props.onDeleteSession(session.id);
                      }}
                    >
                      <TrashIcon size={13} />
                    </button>
                  </div>
                )}
              </For>
            </Show>
          }
        >
          <Show
            when={!props.searching}
            fallback={<div class="sidebar-empty">Searching…</div>}
          >
            <Show
              when={props.searchHits.length > 0}
              fallback={<div class="sidebar-empty">No matching messages found.</div>}
            >
              <For each={props.searchHits}>
                {(hit) => (
                  <button
                    type="button"
                    class="search-hit"
                    onClick={() => {
                      props.onSelectSession(hit.session_id);
                    }}
                  >
                    <span class="search-hit-title">{hit.session_title}</span>
                    <span class="search-hit-snippet">
                      {hit.snippet.replace(/<\/?mark>/gi, "")}
                    </span>
                  </button>
                )}
              </For>
            </Show>
          </Show>
        </Show>
      </div>

      <div class="sidebar-footer">
        <div class="hw-pill" title={hardwareSummary()}>
          <span class="hw-pill-label">{hardwareSummary()}</span>
        </div>
      </div>
    </aside>
  );
}
