# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in CatLM — such as a local API auth bypass, sidecar process isolation bug, path traversal during model/engine downloads, or WebView/IPC privilege issue — **please do not open a public GitHub issue**.

Instead, please report it privately using [GitHub Security Advisories](https://github.com/jpkitty/catlm/security/advisories/new).

Please include:
- A clear description of the vulnerability and its potential impact.
- Steps to reproduce or a proof of concept.
- Your OS, CatLM version, and relevant logs if applicable.

We will acknowledge receipt and work with you to verify and release a fix as promptly as possible.

## Security Design Notes

- The local OpenAI-compatible gateway (`catlm-server`) binds to `127.0.0.1` by default and is intended for local use only.
- The managed `llama-server` sidecar binds to `127.0.0.1:<ephemeral-port>` and requires a random per-launch bearer API key.
- Downloaded `.gguf` models and engine archives are verified before atomic installation.
