import { Show, createEffect, createSignal, onCleanup, onMount, type JSX } from "solid-js";
import type { UnlistenFn } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import type {
  AppConfig,
  ChatMessageRecord,
  ChatSearchHit,
  ChatSession,
  DownloadJobSnapshot,
  EngineBinaryStatus,
  EngineInstallProgress,
  EngineState,
  GatewayStatus,
  HardwareProfile,
  HfGgufFile,
  InferenceDefaults,
  IpcError,
  LocalModelEntry,
  ThemeMode,
} from "./types/ipc";
import {
  api,
  buildLoadOptions,
  cachedRecordToEntry,
  normalizeIpcError,
} from "./lib/ipc";
import { createRafTokenBatcher, type RafTokenBatcher } from "./lib/rafBatcher";
import { ChatView, type StreamingDraft } from "./components/ChatView";
import { CloseIcon } from "./components/CatIcons";
import { HfBrowser } from "./components/HfBrowser";
import { ModelDrawer } from "./components/ModelDrawer";
import { Sidebar, type AppTab } from "./components/Sidebar";

export function App(): JSX.Element {
  const [config, setConfig] = createSignal<AppConfig | null>(null);
  const [hardware, setHardware] = createSignal<HardwareProfile | null>(null);
  const [gateway, setGateway] = createSignal<GatewayStatus | null>(null);
  const [engineState, setEngineState] = createSignal<EngineState>({ status: "napping" });

  const [sessions, setSessions] = createSignal<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = createSignal<string | null>(null);
  const [messages, setMessages] = createSignal<ChatMessageRecord[]>([]);

  const [searchQuery, setSearchQuery] = createSignal("");
  const [searchHits, setSearchHits] = createSignal<ChatSearchHit[]>([]);
  const [searching, setSearching] = createSignal(false);

  const [models, setModels] = createSignal<LocalModelEntry[]>([]);
  const [scanning, setScanning] = createSignal(false);
  const [loadingModelPath, setLoadingModelPath] = createSignal<string | null>(null);
  const [drawerOpen, setDrawerOpen] = createSignal(false);

  const [activeTab, setActiveTab] = createSignal<AppTab>("chat");
  const [downloads, setDownloads] = createSignal<DownloadJobSnapshot[]>([]);

  const [engineBinary, setEngineBinary] = createSignal<EngineBinaryStatus | null>(null);
  const [engineInstallProgress, setEngineInstallProgress] =
    createSignal<EngineInstallProgress | null>(null);
  const [installingEngine, setInstallingEngine] = createSignal(false);

  const [streaming, setStreaming] = createSignal<StreamingDraft | null>(null);
  const [errorBanner, setErrorBanner] = createSignal<IpcError | null>(null);
  const [isFullscreen, setIsFullscreen] = createSignal(false);

  let searchSeq = 0;
  let searchInputEl: HTMLInputElement | undefined;
  let activeBatcher: RafTokenBatcher | null = null;
  let disposed = false;

  const activeSession = () =>
    sessions().find((s) => s.id === activeSessionId()) ?? null;

  const currentTheme = (): ThemeMode => config()?.ui.theme ?? "system";

  // Synchronize theme token attribute on <html>
  createEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.setAttribute("data-theme", currentTheme());
    }
  });

  const reportError = (err: unknown) => {
    setErrorBanner(normalizeIpcError(err));
  };

  const refreshSessions = async () => {
    const list = await api.listSessions(false);
    setSessions(list);
    return list;
  };

  const loadSessionMessages = async (sessionId: string) => {
    try {
      const msgs = await api.getSessionMessages(sessionId);
      if (activeSessionId() === sessionId) {
        setMessages(msgs);
      }
    } catch (err) {
      reportError(err);
    }
  };

  const selectSession = async (sessionId: string) => {
    setActiveSessionId(sessionId);
    await loadSessionMessages(sessionId);
  };

  const createNewChat = async (): Promise<ChatSession | null> => {
    try {
      const activeModel =
        engineState().status === "purring"
          ? (engineState() as Extract<EngineState, { status: "purring" }>).model.model_id
          : null;
      const created = await api.createSession({ model_id: activeModel });
      setSessions((prev) => [created, ...prev]);
      setActiveSessionId(created.id);
      setMessages([]);
      return created;
    } catch (err) {
      reportError(err);
      return null;
    }
  };

  const handleDeleteSession = async (sessionId: string) => {
    try {
      await api.deleteSession(sessionId);
      const remaining = sessions().filter((s) => s.id !== sessionId);
      setSessions(remaining);
      if (activeSessionId() === sessionId) {
        if (remaining.length > 0) {
          await selectSession(remaining[0].id);
        } else {
          setActiveSessionId(null);
          setMessages([]);
        }
      }
    } catch (err) {
      reportError(err);
    }
  };

  const handleSearchChange = async (query: string) => {
    setSearchQuery(query);
    const trimmed = query.trim();
    if (!trimmed) {
      searchSeq += 1;
      setSearchHits([]);
      setSearching(false);
      return;
    }

    const seq = ++searchSeq;
    setSearching(true);
    try {
      const hits = await api.searchChats(trimmed, 30);
      if (seq === searchSeq) {
        setSearchHits(hits);
      }
    } catch (err) {
      if (seq === searchSeq) {
        reportError(err);
      }
    } finally {
      if (seq === searchSeq) {
        setSearching(false);
      }
    }
  };

  const handleThemeChange = async (theme: ThemeMode) => {
    const cfg = config();
    if (!cfg) return;
    const next: AppConfig = {
      ...cfg,
      ui: { ...cfg.ui, theme },
    };
    setConfig(next);
    try {
      const saved = await api.updateConfig(next);
      setConfig(saved);
    } catch (err) {
      setConfig(cfg);
      reportError(err);
    }
  };

  const handleSaveInferenceDefaults = async (inference: InferenceDefaults) => {
    const cfg = config();
    if (!cfg) return;
    const next: AppConfig = { ...cfg, inference };
    try {
      const saved = await api.updateConfig(next);
      setConfig(saved);
    } catch (err) {
      reportError(err);
    }
  };

  const handleScanModels = async (dirOverride?: string) => {
    setScanning(true);
    try {
      const res = await api.scanLocalModels(dirOverride ?? null);
      setModels(res.models);
    } catch (err) {
      reportError(err);
    } finally {
      setScanning(false);
    }
  };

  const handlePickModelsDir = async () => {
    try {
      const chosen = await api.pickModelsDirectory(config()?.models_dir);
      if (!chosen) return;
      const cfg = config();
      if (cfg) {
        const saved = await api.updateConfig({ ...cfg, models_dir: chosen });
        setConfig(saved);
      }
      await handleScanModels(chosen);
    } catch (err) {
      reportError(err);
    }
  };

  const handleLoadModel = async (
    model: LocalModelEntry,
    inference: InferenceDefaults
  ) => {
    setLoadingModelPath(model.path);
    setErrorBanner(null);
    try {
      const options = buildLoadOptions(
        model.path,
        model.display_name,
        inference,
        model.fit?.recommended_gpu_layers ?? null
      );
      const nextState = await api.loadModel(options);
      setEngineState(nextState);
    } catch (err) {
      reportError(err);
    } finally {
      setLoadingModelPath(null);
    }
  };

  const handleUnloadModel = async () => {
    try {
      const nextState = await api.unloadModel();
      setEngineState(nextState);
    } catch (err) {
      reportError(err);
    }
  };

  const upsertDownload = (snapshot: DownloadJobSnapshot) => {
    setDownloads((prev) => {
      const idx = prev.findIndex((j) => j.id === snapshot.id);
      if (idx === -1) {
        return [snapshot, ...prev];
      }
      const next = [...prev];
      next[idx] = snapshot;
      return next;
    });
  };

  const activeDownloadCount = () =>
    downloads().filter(
      (j) =>
        j.status === "queued" ||
        j.status === "downloading" ||
        j.status === "verifying" ||
        j.status === "paused"
    ).length;

  const handleStartDownload = async (file: HfGgufFile) => {
    setErrorBanner(null);
    try {
      const snap = await api.hfStartDownload({
        repo_id: file.repo_id,
        rfilename: file.rfilename,
        revision: file.revision,
        expected_size: file.size_bytes > 0 ? file.size_bytes : null,
        expected_sha256: file.sha256,
        url_override: file.download_url,
      });
      upsertDownload(snap);
    } catch (err) {
      reportError(err);
    }
  };

  const handlePauseDownload = async (jobId: string) => {
    try {
      const snap = await api.hfPauseDownload(jobId);
      upsertDownload(snap);
    } catch (err) {
      reportError(err);
    }
  };

  const handleResumeDownload = async (jobId: string) => {
    try {
      const snap = await api.hfResumeDownload(jobId);
      upsertDownload(snap);
    } catch (err) {
      reportError(err);
    }
  };

  const handleCancelDownload = async (jobId: string) => {
    try {
      const snap = await api.hfCancelDownload(jobId);
      upsertDownload(snap);
    } catch (err) {
      reportError(err);
    }
  };

  const handleClearFinishedDownloads = async () => {
    try {
      await api.hfClearFinishedDownloads();
      const remaining = await api.hfListDownloads();
      setDownloads(remaining);
    } catch (err) {
      reportError(err);
    }
  };

  const handleLoadDownloadedPath = async (modelPath: string, displayName: string) => {
    const cfg = config();
    if (!cfg) return;
    setErrorBanner(null);
    setLoadingModelPath(modelPath);
    try {
      const options = buildLoadOptions(modelPath, displayName, cfg.inference, null);
      const nextState = await api.loadModel(options);
      setEngineState(nextState);
      setActiveTab("chat");
    } catch (err) {
      reportError(err);
    } finally {
      setLoadingModelPath(null);
    }
  };

  const handleSendMessage = async (content: string) => {
    let targetSession = activeSession();
    if (!targetSession) {
      targetSession = await createNewChat();
      if (!targetSession) return;
    }

    const sessionId = targetSession.id;
    const shouldAutoTitle =
      targetSession.title === "New Chat" && targetSession.message_count === 0;

    setErrorBanner(null);
    setStreaming({
      requestId: null,
      sessionId,
      content: "",
      reasoning: "",
      ttftMs: null,
      tokensPerSec: null,
    });

    activeBatcher?.cancel();
    const batcher = createRafTokenBatcher((batch) => {
      setStreaming((prev) => {
        if (!prev || prev.sessionId !== sessionId) return prev;
        return {
          ...prev,
          content: prev.content + batch.delta,
          reasoning: prev.reasoning + batch.reasoningDelta,
          ttftMs: prev.ttftMs ?? batch.ttftMs,
          tokensPerSec: batch.tokensPerSec ?? prev.tokensPerSec,
        };
      });
    });
    activeBatcher = batcher;

    try {
      await api.streamChatMessage(sessionId, content, undefined, (event) => {
        switch (event.event) {
          case "started": {
            setStreaming((prev) =>
              prev && prev.sessionId === sessionId
                ? { ...prev, requestId: event.data.request_id }
                : prev
            );
            if (activeSessionId() === sessionId) {
              setMessages((prev) => [...prev, event.data.user_message]);
            }
            if (shouldAutoTitle) {
              const title = content.trim().slice(0, 48);
              void api
                .updateSession(sessionId, { title })
                .then((updated) => {
                  setSessions((prev) =>
                    prev.map((s) => (s.id === updated.id ? updated : s))
                  );
                })
                .catch(() => {});
            }
            break;
          }
          case "delta": {
            batcher.push({
              delta: event.data.delta,
              reasoningDelta: event.data.reasoning_delta,
              ttftMs: event.data.ttft_ms,
              tokensPerSec: event.data.tokens_per_sec,
            });
            break;
          }
          case "finished": {
            batcher.flush();
            setStreaming(null);
            if (activeSessionId() === sessionId) {
              setMessages((prev) => [...prev, event.data.assistant_message]);
            }
            void refreshSessions().catch(() => {});
            break;
          }
          case "aborted": {
            batcher.flush();
            setStreaming(null);
            if (event.data.assistant_message && activeSessionId() === sessionId) {
              const saved = event.data.assistant_message;
              setMessages((prev) => [...prev, saved]);
            }
            void refreshSessions().catch(() => {});
            break;
          }
          case "error": {
            batcher.flush();
            setStreaming(null);
            setErrorBanner({
              code: event.data.code,
              message: event.data.message,
            });
            break;
          }
        }
      });
    } catch (err) {
      batcher.cancel();
      setStreaming(null);
      reportError(err);
    } finally {
      if (activeBatcher === batcher) {
        activeBatcher = null;
      }
    }
  };

  const handleStopGeneration = async () => {
    const reqId = streaming()?.requestId;
    try {
      if (reqId) {
        await api.abortGeneration(reqId);
      } else {
        await api.abortAllGenerations();
      }
    } catch (err) {
      reportError(err);
    }
  };

  const handleInstallEngine = async () => {
    if (installingEngine()) return;
    setInstallingEngine(true);
    setEngineInstallProgress(null);
    try {
      await api.installEngineBinary(null);
      const updated = await api.getEngineBinaryStatus();
      setEngineBinary(updated);
    } catch (err) {
      reportError(err);
    } finally {
      setInstallingEngine(false);
    }
  };

  const handleToggleMinimizeToTray = async (enabled: boolean) => {
    const cfg = config();
    if (!cfg) return;
    try {
      const updated = await api.updateConfig({
        ...cfg,
        ui: { ...cfg.ui, minimize_to_tray: enabled },
      });
      setConfig(updated);
    } catch (err) {
      reportError(err);
    }
  };

  const handleEnterCatNap = async () => {
    try {
      await api.enterCatNap();
    } catch (err) {
      reportError(err);
    }
  };

  const isTauriRuntime = () =>
    typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

  const toggleFullscreen = async () => {
    const next = !isFullscreen();
    try {
      if (isTauriRuntime()) {
        const win = getCurrentWindow();
        const current = await win.isFullscreen();
        await win.setFullscreen(!current);
        setIsFullscreen(!current);
      } else if (typeof document !== "undefined") {
        if (!document.fullscreenElement && document.documentElement.requestFullscreen) {
          await document.documentElement.requestFullscreen();
          setIsFullscreen(true);
        } else if (document.fullscreenElement && document.exitFullscreen) {
          await document.exitFullscreen();
          setIsFullscreen(false);
        } else {
          setIsFullscreen(next);
        }
      }
    } catch (err) {
      reportError(err);
    }
  };

  onMount(() => {
    let unlistenEngine: UnlistenFn | null = null;
    let unlistenDownloads: UnlistenFn | null = null;
    let unlistenEngineInstall: UnlistenFn | null = null;

    void api
      .onEngineState((next) => {
        if (!disposed) {
          setEngineState(next);
        }
      })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlistenEngine = fn;
        }
      })
      .catch(() => {});

    void api
      .onDownloadProgress((snapshot) => {
        if (disposed) return;
        upsertDownload(snapshot);
        if (snapshot.status === "completed") {
          void handleScanModels().catch(() => {});
        }
      })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlistenDownloads = fn;
        }
      })
      .catch(() => {});

    void api
      .onEngineInstallProgress((progress) => {
        if (!disposed) {
          setEngineInstallProgress(progress);
        }
      })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlistenEngineInstall = fn;
        }
      })
      .catch(() => {});

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "F11") {
        e.preventDefault();
        void toggleFullscreen();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        searchInputEl?.focus();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "n") {
        e.preventDefault();
        setActiveTab("chat");
        void createNewChat();
      } else if (e.key === "Escape" && drawerOpen() && !streaming()) {
        e.preventDefault();
        setDrawerOpen(false);
      }
    };
    const onFullscreenChange = () => {
      if (!isTauriRuntime() && typeof document !== "undefined") {
        setIsFullscreen(Boolean(document.fullscreenElement));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    document.addEventListener("fullscreenchange", onFullscreenChange);

    if (isTauriRuntime()) {
      void getCurrentWindow()
        .isFullscreen()
        .then((fs) => {
          if (!disposed) setIsFullscreen(fs);
        })
        .catch(() => {});
    }

    onCleanup(() => {
      disposed = true;
      activeBatcher?.cancel();
      activeBatcher = null;
      window.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("fullscreenchange", onFullscreenChange);
      if (unlistenEngine) {
        unlistenEngine();
      }
      if (unlistenDownloads) {
        unlistenDownloads();
      }
      if (unlistenEngineInstall) {
        unlistenEngineInstall();
      }
    });

    // Initial parallel bootstrap
    void (async () => {
      try {
        const [cfg, hw, eng, gw, sessList, cached, initialDownloads, binStatus] = await Promise.all([
          api.getConfig(),
          api.getHardwareProfile(),
          api.getEngineState(),
          api.getGatewayStatus(),
          api.listSessions(false),
          api.listCachedModels(),
          api.hfListDownloads().catch(() => [] as DownloadJobSnapshot[]),
          api.getEngineBinaryStatus().catch(() => null as EngineBinaryStatus | null),
        ]);

        if (disposed) return;
        setConfig(cfg);
        setHardware(hw);
        setEngineState(eng);
        setGateway(gw);
        setSessions(sessList);
        setModels(cached.map(cachedRecordToEntry));
        setDownloads(Array.isArray(initialDownloads) ? initialDownloads : []);
        setEngineBinary(binStatus);

        if (sessList.length > 0) {
          await selectSession(sessList[0].id);
        } else {
          await createNewChat();
        }
      } catch (err) {
        if (!disposed) {
          reportError(err);
        }
      }
    })();
  });

  return (
    <div class="app-shell">
      <Sidebar
        activeTab={activeTab()}
        activeDownloadCount={activeDownloadCount()}
        sessions={sessions()}
        activeSessionId={activeSessionId()}
        searchQuery={searchQuery()}
        searchHits={searchHits()}
        searching={searching()}
        hardware={hardware()}
        gateway={gateway()}
        theme={currentTheme()}
        searchInputRef={(el) => {
          searchInputEl = el;
        }}
        onTabChange={(tab) => setActiveTab(tab)}
        onNewChat={() => {
          setActiveTab("chat");
          void createNewChat();
        }}
        onSelectSession={(id) => {
          setActiveTab("chat");
          void selectSession(id);
        }}
        onDeleteSession={(id) => void handleDeleteSession(id)}
        onSearchChange={(q) => void handleSearchChange(q)}
        onThemeChange={(t) => void handleThemeChange(t)}
      />

      <Show
        when={activeTab() === "chat"}
        fallback={
          <HfBrowser
            downloads={downloads()}
            modelsDir={config()?.models_dir ?? null}
            isFullscreen={isFullscreen()}
            onToggleFullscreen={() => void toggleFullscreen()}
            onStartDownload={(file) => void handleStartDownload(file)}
            onPauseDownload={(id) => void handlePauseDownload(id)}
            onResumeDownload={(id) => void handleResumeDownload(id)}
            onCancelDownload={(id) => void handleCancelDownload(id)}
            onClearFinished={() => void handleClearFinishedDownloads()}
            onLoadDownloadedPath={(p, name) => void handleLoadDownloadedPath(p, name)}
            onError={reportError}
          />
        }
      >
        <ChatView
          session={activeSession()}
          messages={messages()}
          engineState={engineState()}
          streaming={streaming()}
          drawerOpen={drawerOpen()}
          isFullscreen={isFullscreen()}
          onSendMessage={(text) => void handleSendMessage(text)}
          onStopGeneration={() => void handleStopGeneration()}
          onToggleDrawer={() => setDrawerOpen((prev) => !prev)}
          onToggleFullscreen={() => void toggleFullscreen()}
        />
      </Show>

      <Show when={drawerOpen()}>
        <div
          class="drawer-backdrop"
          onClick={() => setDrawerOpen(false)}
          aria-hidden="true"
        />
        <ModelDrawer
          config={config()}
          hardware={hardware()}
          engineState={engineState()}
          engineBinary={engineBinary()}
          engineInstallProgress={engineInstallProgress()}
          installingEngine={installingEngine()}
          models={models()}
          scanning={scanning()}
          loadingModelPath={loadingModelPath()}
          onClose={() => setDrawerOpen(false)}
          onPickModelsDir={() => void handlePickModelsDir()}
          onScanModels={() => void handleScanModels()}
          onLoadModel={(m, inf) => void handleLoadModel(m, inf)}
          onUnloadModel={() => void handleUnloadModel()}
          onSaveInferenceDefaults={(inf) => void handleSaveInferenceDefaults(inf)}
          onInstallEngine={() => void handleInstallEngine()}
          onToggleMinimizeToTray={(en) => void handleToggleMinimizeToTray(en)}
          onEnterCatNap={() => void handleEnterCatNap()}
        />
      </Show>

      <Show when={errorBanner()}>
        {(err) => (
          <div class="toast-error" role="alert">
            <div class="toast-error-body">
              <div class="toast-error-code">{err().code}</div>
              <div>{err().message}</div>
            </div>
            <button
              type="button"
              class="btn-icon"
              onClick={() => setErrorBanner(null)}
              aria-label="Dismiss error"
            >
              <CloseIcon size={14} />
            </button>
          </div>
        )}
      </Show>
    </div>
  );
}
