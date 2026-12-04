# LocalLLM Architecture

This document explains the system design, engineering trade-offs, context-window management algorithm, and offline security posture of **LocalLLM**.

---

## 1. Design Goals & Constraints

LocalLLM was built for **air-gapped or restricted Windows environments** (e.g., lab PCs, exam/study workstations, or offline laptops without admin privileges):

1. **Zero network dependency at runtime**: No cloud APIs, no telemetry, no package downloads after USB staging.
2. **Host isolation**: Running from a portable USB drive must not depend on (or be broken by) whatever Python version or user-site packages happen to exist on the host machine.
3. **Graceful resource handling**: Quantized local models have finite context windows (`n_ctx`) and CPU-bound inference; oversized pasted text or long conversations must never crash `llama.cpp`.
4. **Zero-friction testability & demos**: Developers, reviewers, and CI must be able to exercise the full CLI, streaming loop, and context budgeting without downloading multi-gigabyte `.gguf` weights or compiling C++ bindings.

---

## 2. System Flow

```mermaid
sequenceDiagram
    participant User
    participant Launcher as Start_AI.bat / start_ai.sh
    participant CLI as local_llm.cli
    participant Loader as local_llm.model_loader
    participant Ctx as local_llm.context
    participant Backend as ChatBackend (LlamaCpp / Demo)

    User->>Launcher: Double-click / run with flags
    Note over Launcher: Sets PYTHONNOUSERSITE=1,<br/>PYTHONDONTWRITEBYTECODE=1, PYTHONUTF8=1
    Launcher->>CLI: Launches src/chat.py %*
    CLI->>CLI: Parse & validate AppConfig (env + CLI args)

    alt Production Mode (GGUF)
        CLI->>Loader: validate_model(models_dir, model_spec, sha256)
        Note over Loader: Path traversal guard + GGUF magic bytes<br/>& header version check + optional SHA-256
        Loader-->>CLI: GgufMetadata
        CLI->>Backend: Lazy-load LlamaCppBackend
    else Demo Mode (--demo)
        CLI->>Backend: DemoBackend (zero external deps)
    end

    loop Interactive REPL
        User->>CLI: Prompt or /command (/stats, /models, /clear, /help)
        CLI->>Ctx: prune_messages_to_fit(backend, history, budget)
        Note over Ctx: Deep-copy + drop oldest (user, assistant)<br/>pairs + binary-search token truncation
        Ctx-->>CLI: safe_messages, ContextStats
        CLI->>Backend: stream_chat(safe_messages)
        Backend-->>User: Streamed tokens (Ctrl+C interrupts cleanly)
        Note over CLI: On backend error, roll back uncommitted user turn
    end
```

---

## 3. Token-Aware Context Window Management

A common failure mode in local LLM CLI wrappers is **context overflow** or **corrupted chat-template role alternation**:

| Naive Approach | Failure Mode | LocalLLM Solution (`src/local_llm/context.py`) |
|---|---|---|
| Shallow-copy list (`list(messages)`) + edit `content` | Mutates caller's dictionaries in-place | Explicit deep copy of every `ChatMessage` dict before pruning |
| Pop index `1` one message at a time | Leaves `[system, assistant, user, ...]` — breaks strict Jinja chat templates (Llama-3, Mistral, Qwen) | Drops oldest `(user, assistant)` pairs together and strips any orphaned leading `assistant` turn |
| Hardcoded tail slice (`text[-4000:]`) | Fails on smaller `n_ctx` (512–1024) or high token-density inputs (CJK, minified code) where 4000 chars > budget | **Binary search** over the tail suffix against `estimate_messages_tokens`, mathematically guaranteeing `tokens <= budget` |
| Append `user` turn before generation without rollback | Backend errors leave two consecutive `user` turns in history | Commit `(safe_messages + assistant)` only after generation completes; roll back on exception |

### Prompt Budget Formula

$$\text{budget} = \max\left(128,\; n_{\text{ctx}} - \text{max\_new\_tokens} - \text{context\_reserve}\right)$$

- `n_ctx` (default `4096`): total model context capacity.
- `max_new_tokens` (default `512`): guaranteed headroom for the assistant's reply.
- `context_reserve` (default `256`): safety buffer for model-specific chat-template delimiters and special tokens.

Users can inspect real-time utilization at any point in the session via `/stats`.

---

## 4. Security & Offline Isolation Posture

- **Portable Python runtime isolation (`Start_AI.bat` & `start_ai.sh`)**:
  - `PYTHONNOUSERSITE=1` prevents host-machine user site-packages from shadowing or poisoning portable WinPython dependencies.
  - `PYTHONDONTWRITEBYTECODE=1` avoids writing `__pycache__/*.pyc` files onto USB drives (supporting read-only mounts and reducing flash wear).
  - `PYTHONUTF8=1` prevents Windows legacy `cp1252` encoding crashes on Unicode / CJK prompts.
- **Pre-flight GGUF binary validation (`src/local_llm/model_loader.py`)**:
  - Relative `--model` / `LOCAL_LLM_MODEL` specs are resolved strictly within `models/` via `Path.is_relative_to(...)` to block directory traversal (`../`).
  - Before invoking native C++ `llama.cpp`, `inspect_gguf_header()` validates the `b"GGUF"` 4-byte magic signature, little-endian format version (`1`, `2`, or `3`), and non-truncated header counts (`tensor_count`, `metadata_kv_count`).
  - Optional **SHA-256 supply-chain verification** via `--verify-sha256`, `LOCAL_LLM_MODEL_SHA256`, or a `<model>.gguf.sha256` sidecar file using constant-time `hmac.compare_digest`.
- **Zero disk persistence by default**: Conversation history lives strictly in RAM and disappears when the terminal closes or `/clear` is run — safe for shared workstations.
- **Validated configuration (`src/local_llm/config.py`)**: All environment variables and CLI flags are parsed into an immutable, range-checked `AppConfig` dataclass instead of failing at module import time.

---

## 5. Module Layout

```text
├── .github/workflows/ci.yml        # Ruff, strict Mypy, Pytest, CLI smoke across Python 3.10–3.12
├── docs/
│   ├── ARCHITECTURE.md             # System design, context algorithm & security posture
│   └── USB_DEPLOYMENT.md           # Offline WinPython & wheel packaging guide
├── models/
│   └── README.md                   # Model sizing table & optional .sha256 sidecar instructions
├── src/
│   ├── chat.py                     # Thin backwards-compatible entry point for Start_AI.bat
│   └── local_llm/
│       ├── __init__.py             # Package version metadata
│       ├── backends.py             # ChatBackend protocol, lazy LlamaCppBackend & DemoBackend
│       ├── cli.py                  # Interactive REPL, slash commands, --check, --prompt, --demo
│       ├── config.py               # Frozen validated AppConfig & persona presets
│       ├── context.py              # Token estimator, role-preserving pruner & binary-search truncator
│       └── model_loader.py         # Safe model discovery, GGUF binary header check & SHA-256 verifier
├── tests/                          # Unit & integration tests (config, model_loader, context, CLI/backends)
├── Start_AI.bat                    # Hardened Windows portable WinPython launcher
└── start_ai.sh                     # Cross-platform macOS / Linux launcher
```
