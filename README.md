# CatLM

**Fast, agile, ultra-lightweight local LLM desktop studio** — built with Rust, Tauri v2, SolidJS, and `llama.cpp`.

CatLM runs local `.gguf` language models privately on your CPU or GPU with minimal memory overhead, leaving maximum RAM and VRAM for your models.

---

## Highlights

- **Ultra-Lightweight Footprint:** Built with Rust + Tauri v2 + SolidJS and pure CSS — ~67 kB gzipped frontend, ~8.8 MB stripped desktop binary, and zero Electron bloat.
- **"Cat Nap" Headless Tray Mode:** Closing the window destroys the WebView to free UI memory while keeping the local OpenAI-compatible API gateway and `llama-server` engine running in the system tray (<20 MB RSS excluding model weights).
- **Managed `llama-server` Sidecar:** Runs `llama-server` on an ephemeral localhost port with a per-session bearer key and OS-enforced orphan protection (Win32 Job Objects on Windows, `PR_SET_PDEATHSIG`/process groups on Unix) so no zombie processes or leaked VRAM remain on exit.
- **Built-in Engine Auto-Manager:** Automatically detects your hardware (Metal, CUDA, Vulkan, or CPU) and downloads or updates the optimal `llama-server` binary.
- **OpenAI-Compatible Local API:** Serves `/v1/chat/completions`, `/v1/models`, and `/health` on `http://127.0.0.1:1234` (configurable) with zero-copy SSE streaming and TTFT / tokens-per-second telemetry.
- **Built-in Hugging Face GGUF Browser & Resumable Downloader:** Search GGUF repos, inspect quantization files with live RAM/VRAM compatibility estimates, and download with HTTP `Range` + `ETag` pause/resume and SHA-256 verification.
- **Fast Local GGUF Scanner:** Zero-dependency binary GGUF v2/v3 header parser reads architecture, quantization, context length, and parameter metadata in <1 ms per file.
- **Private Local History:** SQLite (WAL mode + FTS5 full-text search) stores all chats and settings locally.
- **Minimalist Day & Night Themes:** Clean *Calico Light* and *Midnight Panther Dark* themes with fullscreen mode (`F11`) and incremental Markdown + syntax-highlighted code rendering.

---

## Installation

### Prebuilt Installers (Recommended)

Download the latest installer for **Windows** (`.exe` / `.msi`), **macOS** (`.dmg`), or **Linux** (`.AppImage` / `.deb`) from the [GitHub Releases](https://github.com/japyw/catLM/releases) page.

### Building from Source

#### Prerequisites

- **Rust** `1.78+` ([rustup.rs](https://rustup.rs))
- **Node.js** `20+` and `npm`
- **Tauri v2 CLI:**
  ```bash
  cargo install tauri-cli --version "^2"
  ```
- **Platform system dependencies:** Follow the [Tauri v2 prerequisites](https://v2.tauri.app/start/prerequisites/) for your OS (Visual Studio C++ Build Tools / WebView2 on Windows, Xcode Command Line Tools on macOS, or `libwebkit2gtk-4.1-dev` / `libayatana-appindicator3-dev` on Debian/Ubuntu).

#### Run in Development Mode

```bash
git clone https://github.com/japyw/catLM.git
cd catLM
npm --prefix ui install
cargo tauri dev
```

#### Build a Release Bundle

```bash
npm --prefix ui install
cargo tauri build
```

Installers will be output under `target/release/bundle/`.

---

## Local OpenAI-Compatible API

Once a model is loaded in CatLM, any OpenAI-compatible client (Cursor, Continue, Python `openai` SDK, `curl`, etc.) can connect to `http://127.0.0.1:1234/v1`:

```bash
curl http://127.0.0.1:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Hello from CatLM!"}],
    "stream": true
  }'
```

---

## Workspace Overview

CatLM is organized as a modular Cargo workspace with a thin Tauri shell and SolidJS frontend:

```text
catLM/
├── crates/
│   ├── catlm-core/     # Config, unified errors, cross-platform RAM/VRAM probe & fit estimator
│   ├── catlm-gguf/     # Zero-dependency GGUF v2/v3 binary header parser & scanner
│   ├── catlm-engine/   # llama-server sidecar lifecycle, orphan guard, binary auto-manager
│   ├── catlm-server/   # Axum OpenAI-compatible HTTP gateway (127.0.0.1:1234/v1/*)
│   ├── catlm-hf/       # Hugging Face GGUF search & resumable HTTP Range downloader
│   └── catlm-db/       # SQLite (WAL + FTS5) persistence for chats, models, and settings
├── src-tauri/          # Thin Tauri v2 shell (IPC commands, channels, system tray)
└── ui/                 # SolidJS + TypeScript + Vite + pure CSS frontend
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full architectural design and concurrency model.

---

## Development & Testing

```bash
# Rust workspace checks & tests
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Frontend typecheck, unit/integration tests, and production build
npm --prefix ui run typecheck
npm --prefix ui test
npm --prefix ui run build
```

---

## Contributing

Contributions, bug reports, and feature ideas are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Security

To report a security vulnerability, please see [SECURITY.md](SECURITY.md).

## License

Dual-licensed under either of:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
