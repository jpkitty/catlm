# Contributing to CatLM

Thank you for your interest in contributing to CatLM! Whether you're fixing a bug, improving hardware detection, refining the UI, or updating documentation, we're glad you're here.

## Development Setup

1. Install [Rust](https://rustup.rs) (`1.78+`), [Node.js](https://nodejs.org) (`20+`), and the [Tauri v2 prerequisites](https://v2.tauri.app/start/prerequisites/) for your OS.
2. Fork the repository and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/catLM.git
   cd catLM
   npm --prefix ui install
   ```
3. Run the app in development mode:
   ```bash
   cargo tauri dev
   ```

## Before Opening a Pull Request

Please make sure all checks pass locally:

```bash
# Rust formatting, lints, and tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Frontend typecheck, tests, and production build
npm --prefix ui run typecheck
npm --prefix ui test
npm --prefix ui run build
```

## Guidelines

- **Keep it lightweight:** Avoid adding heavy dependencies or UI frameworks unless there is a clear, strong benefit.
- **Keep crates decoupled:** Core logic belongs in `crates/catlm-*`; `src-tauri` should remain a thin IPC and lifecycle shell.
- **Write tests:** Add unit or integration tests for bug fixes and new behavior.
- **Small, focused PRs:** One feature or fix per pull request makes review much faster.

## License

By contributing to CatLM, you agree that your contributions will be dual-licensed under the [MIT License](LICENSE-MIT) and [Apache License, Version 2.0](LICENSE-APACHE).
