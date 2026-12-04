# LocalLLM (Air-Gapped Offline USB Chat)

[![CI](https://github.com/Charleschtsoi/localLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/Charleschtsoi/localLLM/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-Lint%20%26%20Format-D7FF64?logo=ruff&logoColor=black)
![Mypy](https://img.shields.io/badge/Mypy-Strict-2A6DB2)
![Pytest](https://img.shields.io/badge/Pytest-Unit%20%26%20CLI-0A9EDC?logo=pytest&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

**LocalLLM** is a **fully offline, zero-persistence local LLM chat assistant** engineered to run directly from a USB drive on restricted Windows machines (via portable **WinPython** + `llama-cpp-python`) as well as standard macOS/Linux terminals.

It combines portable runtime isolation, pre-flight GGUF binary & SHA-256 verification, role-preserving token-aware context budgeting, and a **zero-dependency `--demo` mode** so anyone can evaluate the CLI instantly without downloading multi-gigabyte model weights.

---

## Architecture Overview

```mermaid
flowchart LR
    U[User Terminal<br/>Windows USB / macOS / Linux] --> L[Launcher<br/>Start_AI.bat / start_ai.sh<br/>PYTHONNOUSERSITE + NO BYTECODE]
    L --> CLI[CLI & REPL<br/>src/local_llm/cli.py<br/>Validated AppConfig]

    CLI -->|--check / Production| ML[Model Loader<br/>Path Guard + GGUF Header Check<br/>+ Optional SHA-256]
    CLI --> CTX[Context Manager<br/>Role-Preserving Pruning +<br/>Binary-Search Token Truncation]

    ML --> LLAMA[LlamaCppBackend<br/>Lazy llama-cpp-python<br/>Streaming GGUF Inference]
    CLI -->|--demo| DEMO[DemoBackend<br/>Zero-Dep Simulated Tutor<br/>for Walkthroughs & CI]

    CTX --> LLAMA
    CTX --> DEMO
```

- **Hardened USB isolation**: `Start_AI.bat` enforces `PYTHONNOUSERSITE=1`, `PYTHONDONTWRITEBYTECODE=1`, and `PYTHONUTF8=1` so portable Python never collides with host packages or leaves `.pyc` artifacts on read-only media.
- **Pre-flight GGUF safety**: Validates relative path containment, `GGUF` magic bytes (`v1`–`v3`), header counts, and optional SHA-256 checksums (`--verify-sha256` or `<model>.gguf.sha256`) before invoking native C++ `llama.cpp`.
- **Mathematically bounded context window**: Deep-copies chat history, prunes oldest `(user, assistant)` pairs to keep strict chat-template alternation intact, and binary-searches oversized inputs against the tokenizer so dense ASCII/CJK/code pastes never overflow `n_ctx`.

Read the full deep dive in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/USB_DEPLOYMENT.md`](docs/USB_DEPLOYMENT.md).

---

## Try Instantly (Zero-Setup `--demo` Mode)

No `.gguf` weights or `llama-cpp-python` installed? Run the full streaming CLI, slash commands, and token budgeting immediately with standard library Python 3.10+:

```bash
# Interactive demo session (streaming output, /stats, /models, /clear, /help)
python3 src/chat.py --demo

# Single-shot non-interactive query (useful for scripts & CI smoke checks)
python3 src/chat.py --demo --prompt "Explain gradient descent"

# Preflight environment & GGUF diagnostics
python3 src/chat.py --check --demo
```

---

## Quick Start (Real Local GGUF Models)

### Windows USB (Restricted / Offline PC)

1. Place at least one `.gguf` model file inside `models\` (see [`models/README.md`](models/README.md) for RAM sizing).
2. Extract portable WinPython under `WinPython\` (e.g., `WinPython\python-3.10.x.amd64\python.exe`).
3. Install `llama-cpp-python` into that portable Python (online once or from offline `wheels\`):
   ```bat
   WinPython\python-3.10.x.amd64\python.exe -m pip install -r requirements.txt
   ```
4. Verify your USB setup and launch:
   ```bat
   Start_AI.bat --check
   Start_AI.bat
   ```

See [`docs/USB_DEPLOYMENT.md`](docs/USB_DEPLOYMENT.md) for offline wheel staging, SHA-256 sidecar checksums, and troubleshooting.

### macOS / Linux

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Place a .gguf model in models/, then run:
./start_ai.sh --check
./start_ai.sh
```

---

## Interactive Commands & CLI Flags

### In-Session REPL Commands

| Command | Action |
|---|---|
| `/help` | Show available commands and Ctrl+C interruption tip |
| `/stats` | Show active model, persona, token budget, and live context utilization % |
| `/models` | List discovered `.gguf` files in `models/` with parsed GGUF header metadata |
| `/clear` or `clear` | Reset in-memory conversation history (zero disk persistence) |
| `/exit`, `/quit`, `exit`, `quit` | Exit cleanly |

*Press `Ctrl+C` mid-stream to interrupt the current reply without exiting the session.*

### Key CLI Flags & Environment Variables

See [`.env.example`](.env.example) for the complete reference. CLI flags override environment variables:

| CLI Flag | Env Variable | Default | Description |
|---|---|---|---|
| `--model` | `LOCAL_LLM_MODEL` | First sorted `.gguf` | Model filename inside `models/` or absolute `.gguf` path |
| `--verify-sha256` | `LOCAL_LLM_MODEL_SHA256` | Optional / `.sha256` sidecar | Verify 64-char SHA-256 digest before loading |
| `--ctx` | `LOCAL_LLM_CTX` | `4096` | Context window size (`256`–`131072`) |
| `--max-tokens` | `LOCAL_LLM_MAX_NEW_TOKENS` | `512` | Max generated tokens per reply |
| `--context-reserve` | `LOCAL_LLM_CONTEXT_RESERVE` | `256` | Token buffer reserved for chat template overhead |
| `--temperature` | `LOCAL_LLM_TEMPERATURE` | `0.2` | Sampling temperature (`0.0`–`2.0`) |
| `--top-p` | `LOCAL_LLM_TOP_P` | `0.95` | Nucleus sampling (`0.0`–`1.0`) |
| `--threads` | `LOCAL_LLM_THREADS` | `max(1, cpu_count - 1)` | CPU threads allocated to `llama.cpp` |
| `--gpu-layers` | `LOCAL_LLM_GPU_LAYERS` | `0` | GPU offload layers (`0` = CPU-only, `-1` = all layers) |
| `--persona` | `LOCAL_LLM_PERSONA` | `tutor` | Built-in system prompt preset (`tutor`, `concise`, `code`) |
| `--system-prompt-file` | — | — | Custom UTF-8 system prompt file (max 8,000 chars) |
| `--demo` | — | `false` | Zero-dependency offline demo backend |
| `--prompt` | — | — | Single-shot non-interactive query |
| `--check` | — | `false` | Preflight diagnostics for runtime, deps, and GGUF headers |

---

## Testing & Quality Checks

```bash
# Lint & formatting check (Ruff)
ruff check src tests
ruff format --check src tests

# Strict static type checking (Mypy)
mypy src tests

# Unit & integration test suite (Pytest)
pytest -v

# End-to-end CLI smoke check (zero external deps)
python3 src/chat.py --demo --demo-delay-ms 0 --prompt "Explain GGUF quantization"
```

---

## License

Licensed under the **MIT License** — see [`LICENSE`](LICENSE) (Copyright © 2026 Chung Him TSOI).
