# CatLM Architecture

## Design Goals

CatLM is designed to be a fast, agile, cross-platform (Windows, macOS, Linux) local LLM desktop studio with minimal resource overhead:

- **Performance First:** Minimize RAM overhead (<85 MB with UI open, <20 MB in headless tray mode), installer size (~4–8 MB), and idle CPU usage (~0%), leaving maximum RAM and VRAM for model inference.
- **No Bloat:** Zero heavy UI component libraries, zero CSS-in-JS/animation frameworks, zero OpenSSL dependencies (`rustls` everywhere).
- **Crash & Memory Isolation:** GPU/driver faults or model unloads never crash the desktop app or leak VRAM.

---

## Tech Stack

- **Backend:** Rust Cargo workspace with 6 decoupled core crates.
- **Inference Engine:** Managed `llama-server` sidecar process (`llama.cpp`) behind a thin Rust `axum` OpenAI-compatible HTTP gateway (`http://127.0.0.1:1234/v1/*`, configurable).
  - Sidecar binds strictly to `127.0.0.1:<ephemeral-port>` with a random per-launch `--api-key`.
  - OS-enforced orphan protection: Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) on Windows; `PR_SET_PDEATHSIG` / process group teardown on Unix.
- **Desktop UI:** Tauri v2 + SolidJS + TypeScript + pure CSS custom properties + inline SVG icons.
  - **"Cat Nap" Tray Mode:** Closing the window with `minimize_to_tray` enabled destroys the `"main"` WebView (releasing WebView2/WebKit/WebKitGTK memory) while keeping the Rust tray, `axum` gateway, and `llama-server` alive. Clicking the tray icon recreates the window cleanly from config.

---

## System Architecture

```text
Frontend (Tauri WebView: SolidJS + Incremental Markdown + Pure CSS)
   ↕  Tauri IPC: invoke(), Channel<StreamEvent>, throttled events
Rust Core (Arc<AppState> / Tokio)
   ├── catlm-core   : Config, errors, cross-platform CPU/RAM/VRAM probe & fit estimator
   ├── catlm-gguf   : Zero-dependency GGUF binary header parser (<1 ms/file)
   ├── catlm-db     : SQLite (WAL + FTS5) chat sessions, messages, local model index
   ├── catlm-hf     : HF Hub search, GGUF inspector, resumable HTTP Range downloader
   ├── catlm-server : Axum OpenAI-compatible gateway (127.0.0.1:1234/v1/*)
   └── catlm-engine : llama-server sidecar lifecycle, OS process guard, binary auto-manager
          ↕  127.0.0.1:<ephemeral-port> + session bearer key
Managed `llama-server` Sidecar (Metal | CUDA | Vulkan | CPU)
```

---

## Concurrency & Data Model

- **Engine State Machine:** `tokio::sync::Mutex` serializes `load`/`unload` transitions; `tokio::sync::watch` broadcasts engine state (`Napping | Waking | Purring | Error`) lock-free to subscribers.
- **Token Streaming:** `tauri::ipc::Channel<StreamChunk>` paired with a `CancellationToken` enables instant generation abort. The frontend batches tokens via `requestAnimationFrame` and freezes completed Markdown blocks for $O(1)$ per-token render cost.
- **Persistence:** SQLite runs in WAL mode with FTS5 full-text search via `tokio::task::spawn_blocking`. Assistant responses are persisted once on completion or abort.
- **Downloads:** Each Hugging Face download runs in its own `tokio::spawn` task with a `CancellationToken`, writing to `.part` files through a 256 KB `BufWriter`, supporting HTTP `Range` + `ETag` resume, 150 ms throttled progress events, size/SHA-256 verification, and atomic rename.
- **Safe Engine Updates on Windows:** `AppState::install_engine_binary` automatically unloads any active `llama-server` process before replacing `llama-server.exe` and co-located `.dll` files to prevent file-lock errors.
