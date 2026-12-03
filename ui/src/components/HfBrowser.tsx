import { For, Show, createEffect, createSignal, onMount, type JSX } from "solid-js";
import type {
  DownloadJobSnapshot,
  HfGgufFile,
  HfRepoFiles,
  HfRepoSummary,
  HfSort,
} from "../types/ipc";
import { api } from "../lib/ipc";
import {
  fitTierClass,
  fitTierLabel,
  formatBytes,
  formatCount,
  formatEta,
  formatFitSummary,
} from "../lib/format";
import {
  CloseIcon,
  DownloadIcon,
  MaximizeIcon,
  MinimizeIcon,
  PauseIcon,
  PlayIcon,
  RefreshIcon,
  SearchIcon,
} from "./CatIcons";

interface HfBrowserProps {
  downloads: DownloadJobSnapshot[];
  modelsDir: string | null;
  isFullscreen: boolean;
  onToggleFullscreen: () => void;
  onStartDownload: (file: HfGgufFile) => void;
  onPauseDownload: (jobId: string) => void;
  onResumeDownload: (jobId: string) => void;
  onCancelDownload: (jobId: string) => void;
  onClearFinished: () => void;
  onLoadDownloadedPath: (path: string, displayName: string) => void;
  onError: (err: unknown) => void;
}

export function HfBrowser(props: HfBrowserProps): JSX.Element {
  const [query, setQuery] = createSignal("");
  const [sort, setSort] = createSignal<HfSort>("downloads");
  const [repos, setRepos] = createSignal<HfRepoSummary[]>([]);
  const [searching, setSearching] = createSignal(false);

  const [selectedRepo, setSelectedRepo] = createSignal<HfRepoSummary | null>(null);
  const [repoFiles, setRepoFiles] = createSignal<HfRepoFiles | null>(null);
  const [loadingFiles, setLoadingFiles] = createSignal(false);
  const [queueCollapsed, setQueueCollapsed] = createSignal(false);

  let searchSeq = 0;
  let filesSeq = 0;
  let prevDownloadCount = 0;

  // Automatically expand queue when a new download is added.
  createEffect(() => {
    const count = props.downloads.length;
    if (count > prevDownloadCount) {
      setQueueCollapsed(false);
    }
    prevDownloadCount = count;
  });

  const runSearch = async (q = query(), s = sort()) => {
    const seq = ++searchSeq;
    setSearching(true);
    try {
      const results = await api.hfSearchModels({
        query: q.trim(),
        limit: 24,
        sort: s,
      });
      if (seq === searchSeq) {
        setRepos(results);
      }
    } catch (err) {
      if (seq === searchSeq) {
        props.onError(err);
      }
    } finally {
      if (seq === searchSeq) {
        setSearching(false);
      }
    }
  };

  const selectRepo = async (repo: HfRepoSummary) => {
    setSelectedRepo(repo);
    const seq = ++filesSeq;
    setLoadingFiles(true);
    setRepoFiles(null);
    try {
      const listing = await api.hfListRepoFiles(repo.repo_id, "main");
      if (seq === filesSeq) {
        setRepoFiles(listing);
      }
    } catch (err) {
      if (seq === filesSeq) {
        props.onError(err);
      }
    } finally {
      if (seq === filesSeq) {
        setLoadingFiles(false);
      }
    }
  };

  onMount(() => {
    void runSearch("", sort());
  });

  const findJobForFile = (file: HfGgufFile): DownloadJobSnapshot | undefined =>
    props.downloads.find(
      (j) =>
        j.repo_id === file.repo_id &&
        j.rfilename === file.rfilename &&
        j.status !== "cancelled"
    );

  const hasFinishedJobs = () =>
    props.downloads.some(
      (j) => j.status === "completed" || j.status === "failed" || j.status === "cancelled"
    );

  const progressPct = (job: DownloadJobSnapshot): number => {
    if (job.status === "completed") return 100;
    if (!job.total_bytes || job.total_bytes <= 0) return 0;
    return Math.min(100, Math.max(0, (job.downloaded_bytes / job.total_bytes) * 100));
  };

  const statusLabel = (status: DownloadJobSnapshot["status"]): string => {
    switch (status) {
      case "queued":
        return "Queued";
      case "downloading":
        return "Downloading";
      case "paused":
        return "Paused";
      case "verifying":
        return "Verifying SHA-256";
      case "completed":
        return "Ready";
      case "failed":
        return "Failed";
      case "cancelled":
        return "Cancelled";
    }
  };

  const isQueueExpanded = () => props.downloads.length > 0 && !queueCollapsed();

  return (
    <main class="hf-main" aria-label="Hugging Face GGUF Browser">
      <header class="hf-topbar">
        <div class="hf-topbar-title">
          <h2>Discover GGUF Models</h2>
          <div class="chat-header-right">
            <Show when={props.modelsDir}>
              {(dir) => (
                <span class="hf-dir-hint" title={dir()}>
                  Saving to {dir()}
                </span>
              )}
            </Show>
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
        </div>

        <form
          class="hf-search-bar"
          onSubmit={(e) => {
            e.preventDefault();
            void runSearch();
          }}
        >
          <div class="search-box hf-search-input">
            <SearchIcon size={14} />
            <input
              type="text"
              placeholder="Search Hugging Face GGUF (e.g. qwen2.5, llama 3.2, bartowski)…"
              aria-label="Search Hugging Face GGUF models"
              value={query()}
              onInput={(e) => setQuery(e.currentTarget.value)}
            />
          </div>
          <select
            class="hf-sort-select"
            aria-label="Sort repositories"
            value={sort()}
            onChange={(e) => {
              const next = e.currentTarget.value as HfSort;
              setSort(next);
              void runSearch(query(), next);
            }}
          >
            <option value="downloads">Most Downloads</option>
            <option value="likes">Most Likes</option>
            <option value="trending">Trending</option>
            <option value="last_modified">Recently Updated</option>
          </select>
          <button type="submit" class="btn-primary-sm" disabled={searching()}>
            <Show when={searching()} fallback={<span>Search</span>}>
              <RefreshIcon size={13} class="spin" />
              <span>Searching…</span>
            </Show>
          </button>
        </form>
      </header>

      <div class="hf-workspace">
        <section class="hf-repo-list" aria-label="Hugging Face repositories">
          <Show
            when={!searching() || repos().length > 0}
            fallback={<div class="hf-empty">Searching models…</div>}
          >
            <Show
              when={repos().length > 0}
              fallback={
                <div class="hf-empty">
                  No matching models. Try a model family or creator name.
                </div>
              }
            >
              <For each={repos()}>
                {(repo) => {
                  const active = () => selectedRepo()?.repo_id === repo.repo_id;
                  return (
                    <button
                      type="button"
                      class={`hf-repo-card ${active() ? "active" : ""}`}
                      onClick={() => void selectRepo(repo)}
                    >
                      <div class="hf-repo-header">
                        <span class="hf-repo-name">{repo.name}</span>
                        <Show when={repo.gated}>
                          <span class="tag-pill hf-gated-pill">Gated</span>
                        </Show>
                      </div>
                      <div class="hf-repo-author">{repo.author}</div>
                      <div class="hf-repo-stats">
                        <span>↓ {formatCount(repo.downloads)}</span>
                        <span>♥ {formatCount(repo.likes)}</span>
                      </div>
                    </button>
                  );
                }}
              </For>
            </Show>
          </Show>
        </section>

        <section class="hf-files-pane" aria-label="GGUF quantization files">
          <Show
            when={selectedRepo()}
            fallback={
              <div class="hf-empty">
                Select a repository to view available GGUF files and memory fit estimates.
              </div>
            }
          >
            {(repo) => (
              <>
                <div class="hf-files-header">
                  <div>
                    <div class="hf-files-title">{repo().repo_id}</div>
                    <Show when={repoFiles()}>
                      {(listing) => (
                        <div class="hf-files-subtitle">
                          {listing().files.length}{" "}
                          {listing().files.length === 1 ? "GGUF file" : "GGUF files"}
                        </div>
                      )}
                    </Show>
                  </div>
                </div>

                <Show
                  when={!loadingFiles()}
                  fallback={<div class="hf-empty">Loading files…</div>}
                >
                  <Show
                    when={(repoFiles()?.files.length ?? 0) > 0}
                    fallback={
                      <div class="hf-empty">No .gguf files found in this repository.</div>
                    }
                  >
                    <div class="hf-file-list">
                      <For each={repoFiles()?.files ?? []}>
                        {(file) => {
                          const existingJob = () => findJobForFile(file);
                          return (
                            <div class="hf-file-row">
                              <div class="hf-file-info">
                                <div class="hf-file-name" title={file.rfilename}>
                                  {file.local_filename}
                                </div>
                                <div class="hf-file-meta">
                                  <Show when={file.quantization}>
                                    {(q) => <span class="tag-pill">{q()}</span>}
                                  </Show>
                                  <span class="tag-pill">{formatBytes(file.size_bytes)}</span>
                                  <Show when={file.fit}>
                                    {(fit) => (
                                      <>
                                        <span class={fitTierClass(fit().tier)}>
                                          {fitTierLabel(fit().tier)}
                                        </span>
                                        <span class="fit-mem-detail">
                                          {formatFitSummary(fit())}
                                        </span>
                                      </>
                                    )}
                                  </Show>
                                </div>
                                <Show when={file.fit?.notes[0]}>
                                  {(note) => <div class="hf-file-fit-note">{note()}</div>}
                                </Show>
                              </div>

                              <div class="hf-file-actions">
                                <Show
                                  when={existingJob()}
                                  fallback={
                                    <button
                                      type="button"
                                      class="btn-primary-sm"
                                      onClick={() => props.onStartDownload(file)}
                                    >
                                      <DownloadIcon size={13} />
                                      <span>Download</span>
                                    </button>
                                  }
                                >
                                  {(job) => (
                                    <Show
                                      when={job().status === "completed"}
                                      fallback={
                                        <Show
                                          when={job().status === "failed"}
                                          fallback={
                                            <span class="tag-pill">
                                              {statusLabel(job().status)} ·{" "}
                                              {progressPct(job()).toFixed(0)}%
                                            </span>
                                          }
                                        >
                                          <button
                                            type="button"
                                            class="btn-secondary-sm"
                                            onClick={() => props.onResumeDownload(job().id)}
                                          >
                                            Retry
                                          </button>
                                        </Show>
                                      }
                                    >
                                      <button
                                        type="button"
                                        class="btn-primary-sm"
                                        onClick={() =>
                                          props.onLoadDownloadedPath(
                                            job().destination_path,
                                            file.local_filename.replace(/\.gguf$/i, "")
                                          )
                                        }
                                      >
                                        <PlayIcon size={12} />
                                        <span>Load</span>
                                      </button>
                                    </Show>
                                  )}
                                </Show>
                              </div>
                            </div>
                          );
                        }}
                      </For>
                    </div>
                  </Show>
                </Show>
              </>
            )}
          </Show>
        </section>
      </div>

      <section
        class={`hf-queue ${isQueueExpanded() ? "" : "collapsed"}`}
        aria-label="Download queue"
      >
        <div class="hf-queue-header">
          <div class="hf-queue-title">
            <span>Downloads</span>
            <Show
              when={props.downloads.length > 0}
              fallback={
                <span
                  class="hf-queue-empty"
                  title="Downloads support pause, app restart, and HTTP Range resume"
                >
                  No downloads
                </span>
              }
            >
              <span class="tag-pill">{props.downloads.length}</span>
            </Show>
          </div>

          <div class="hf-queue-header-actions">
            <Show when={hasFinishedJobs()}>
              <button
                type="button"
                class="btn-secondary-sm"
                onClick={() => props.onClearFinished()}
              >
                Clear finished
              </button>
            </Show>
            <Show when={props.downloads.length > 0}>
              <button
                type="button"
                class="btn-secondary-sm"
                onClick={() => setQueueCollapsed((prev) => !prev)}
                aria-expanded={isQueueExpanded()}
              >
                {isQueueExpanded() ? "Hide" : "Show"}
              </button>
            </Show>
          </div>
        </div>

        <Show when={isQueueExpanded()}>
          <div class="hf-queue-list">
            <For each={props.downloads}>
              {(job) => {
                const pct = () => progressPct(job);
                const isActive = () =>
                  job.status === "queued" || job.status === "downloading";
                const canResume = () =>
                  job.status === "paused" || job.status === "failed";
                return (
                  <div class="hf-queue-item">
                    <div class="hf-queue-item-top">
                      <div class="hf-queue-item-name" title={job.destination_path}>
                        <strong>{job.local_filename}</strong>
                        <span class="hf-queue-repo">{job.repo_id}</span>
                      </div>
                      <div class="hf-queue-controls">
                        <span class={`hf-dl-status hf-dl-${job.status}`}>
                          {statusLabel(job.status)}
                        </span>
                        <Show when={isActive()}>
                          <button
                            type="button"
                            class="btn-secondary-sm"
                            onClick={() => props.onPauseDownload(job.id)}
                            aria-label={`Pause ${job.local_filename}`}
                          >
                            <PauseIcon size={11} />
                            <span>Pause</span>
                          </button>
                        </Show>
                        <Show when={canResume()}>
                          <button
                            type="button"
                            class="btn-primary-sm"
                            onClick={() => props.onResumeDownload(job.id)}
                            aria-label={`Resume ${job.local_filename}`}
                          >
                            <PlayIcon size={11} />
                            <span>{job.status === "failed" ? "Retry" : "Resume"}</span>
                          </button>
                        </Show>
                        <Show when={job.status === "completed"}>
                          <button
                            type="button"
                            class="btn-primary-sm"
                            onClick={() =>
                              props.onLoadDownloadedPath(
                                job.destination_path,
                                job.local_filename.replace(/\.gguf$/i, "")
                              )
                            }
                          >
                            <PlayIcon size={11} />
                            <span>Load</span>
                          </button>
                        </Show>
                        <Show when={job.status !== "completed" && job.status !== "cancelled"}>
                          <button
                            type="button"
                            class="btn-icon"
                            onClick={() => props.onCancelDownload(job.id)}
                            aria-label={`Cancel ${job.local_filename}`}
                            title="Cancel and delete partial file"
                          >
                            <CloseIcon size={13} />
                          </button>
                        </Show>
                      </div>
                    </div>

                    <div
                      class="hf-progress-track"
                      role="progressbar"
                      aria-valuenow={Math.round(pct())}
                      aria-valuemin={0}
                      aria-valuemax={100}
                    >
                      <div
                        class={`hf-progress-fill hf-progress-${job.status}`}
                        style={{ width: `${pct().toFixed(1)}%` }}
                      />
                    </div>

                    <div class="hf-queue-item-meta">
                      <span>
                        {formatBytes(job.downloaded_bytes)}
                        {job.total_bytes ? ` / ${formatBytes(job.total_bytes)}` : ""} (
                        {pct().toFixed(1)}%)
                      </span>
                      <Show when={job.status === "downloading" && job.speed_bytes_per_sec > 0}>
                        <span>
                          {formatBytes(job.speed_bytes_per_sec)}/s
                          {job.eta_secs ? ` · ${formatEta(job.eta_secs)}` : ""}
                        </span>
                      </Show>
                      <Show when={job.error}>
                        {(err) => <span class="hf-queue-error">{err()}</span>}
                      </Show>
                    </div>
                  </div>
                );
              }}
            </For>
          </div>
        </Show>
      </section>
    </main>
  );
}
