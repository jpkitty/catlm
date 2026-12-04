# CatLM

A lightweight, subtly cat-themed desktop app for running local GGUF models.

CatLM runs `llama.cpp` locally behind a small Rust + Tauri v2 + SolidJS interface so more of your RAM and VRAM stays free for models. It also exposes an OpenAI-compatible local API and can sit quietly in the system tray when you close the window.

## What it does

- Runs `llama-server` as a managed sidecar (auto-picks Metal, CUDA, Vulkan, or CPU and cleans up on exit).
- Closes to the system tray to drop WebView memory while keeping the model and local API alive.
- Exposes an OpenAI-compatible API at `http://127.0.0.1:1234/v1` with streaming.
- Scans local `.gguf` folders and lets you browse/download models from Hugging Face with pause/resume.
- Stores chat history locally in SQLite with full-text search.

## Quick start

You'll need [Rust](https://rustup.rs) 1.78+, [Node.js](https://nodejs.org) 20+, the Tauri CLI (`cargo install tauri-cli --version "^2"`), and the [Tauri platform prerequisites](https://v2.tauri.app/start/prerequisites/).

```bash
git clone https://github.com/jpkitty/catlm.git
cd catlm
npm --prefix ui install

# dev
cargo tauri dev

# release build (outputs to target/release/bundle/)
cargo tauri build
```

### Models

Drop `.gguf` files into the default models folder, pick any folder in the **Models** drawer, or download directly from Hugging Face inside the app:

- Windows: `%LOCALAPPDATA%\catlm\CatLM\data\models`
- macOS: `~/Library/Application Support/ai.catlm.CatLM/models`
- Linux: `~/.local/share/catlm/models`

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
