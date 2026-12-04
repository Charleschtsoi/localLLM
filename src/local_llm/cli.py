"""Command-line interface, interactive REPL, and preflight diagnostics for LocalLLM."""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from local_llm import __version__
from local_llm.backends import BackendError, ChatBackend, DemoBackend, LlamaCppBackend
from local_llm.config import PERSONAS, AppConfig, ConfigError
from local_llm.context import (
    ChatMessage,
    ContextStats,
    estimate_messages_tokens,
    prune_messages_to_fit,
)
from local_llm.model_loader import (
    ModelLoadError,
    inspect_gguf_header,
    list_available_models,
    validate_model,
)

FALLBACK_EMPTY_REPLY = "I could not generate a response. Please try rephrasing your question."


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for LocalLLM."""
    parser = argparse.ArgumentParser(
        prog="local-llm",
        description=(
            "Air-gapped offline local LLM chat assistant powered by llama-cpp-python "
            "and GGUF models."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run in zero-dependency offline demo mode (no .gguf weights or llama-cpp-python required).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run preflight diagnostics (Python runtime, llama-cpp-python, models/, GGUF headers) and exit.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Run a single non-interactive prompt, stream the response, and exit.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="GGUF model filename inside models/ or an explicit absolute path to a .gguf file.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Override the models/ directory used to discover .gguf files.",
    )
    parser.add_argument(
        "--verify-sha256",
        type=str,
        default=None,
        help="Expected 64-character SHA-256 hex digest to verify before loading the GGUF model.",
    )
    parser.add_argument(
        "--persona",
        choices=sorted(PERSONAS.keys()),
        default=None,
        help="Built-in system prompt preset (default: tutor).",
    )
    parser.add_argument(
        "--system-prompt-file",
        type=Path,
        default=None,
        help="Path to a UTF-8 text file containing a custom system prompt (overrides --persona).",
    )
    parser.add_argument("--ctx", type=int, default=None, help="Context window size in tokens.")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum generated tokens per response.",
    )
    parser.add_argument(
        "--context-reserve",
        type=int,
        default=None,
        help="Reserve tokens kept free for chat-template overhead.",
    )
    parser.add_argument(
        "--temperature", type=float, default=None, help="Sampling temperature [0.0..2.0]."
    )
    parser.add_argument(
        "--top-p", type=float, default=None, help="Nucleus sampling top-p (0.0..1.0]."
    )
    parser.add_argument("--threads", type=int, default=None, help="CPU thread count for inference.")
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=None,
        help="Layers to offload to GPU (0 = CPU-only, -1 = all layers).",
    )
    parser.add_argument(
        "--demo-delay-ms",
        type=int,
        default=12,
        help="Per-token streaming delay in ms during --demo mode (default: 12; use 0 for instant).",
    )
    return parser


def stream_reply(
    backend: ChatBackend,
    messages: Sequence[ChatMessage],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    out: TextIO,
) -> tuple[str, bool]:
    """Stream assistant tokens to `out`. Returns `(collected_text, was_interrupted)`."""
    collected: list[str] = []
    interrupted = False
    try:
        for piece in backend.stream_chat(
            messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        ):
            out.write(piece)
            out.flush()
            collected.append(piece)
    except KeyboardInterrupt:
        interrupted = True
        out.write("\n[Generation interrupted]\n")
        out.flush()
    else:
        out.write("\n")
        out.flush()
    return "".join(collected).strip(), interrupted


def _format_help() -> str:
    return (
        "Commands:\n"
        "  /help              Show this help message\n"
        "  /stats             Show context token usage, budget, and active model info\n"
        "  /models            List .gguf files found in the models/ directory\n"
        "  /clear  (or clear) Reset conversation memory\n"
        "  /exit   (or quit)  Exit the chat session\n"
        "Tip: Press Ctrl+C while the AI is responding to interrupt generation without exiting."
    )


def _format_stats(
    backend: ChatBackend,
    config: AppConfig,
    messages: Sequence[ChatMessage],
    last_stats: ContextStats | None,
) -> str:
    est_tokens = estimate_messages_tokens(backend, messages)
    budget = config.prompt_budget
    pct = round((est_tokens / budget) * 100.0, 1) if budget > 0 else 0.0
    turns = sum(1 for m in messages if m["role"] == "user")
    lines = [
        f"Model:          {backend.model_name}",
        f"Persona:        {config.persona}",
        f"Context window: {config.n_ctx} tokens (prompt budget: {budget}, max reply: {config.max_new_tokens}, reserve: {config.context_reserve})",
        f"Current usage:  ~{est_tokens} / {budget} tokens ({pct}%), {turns} user turn(s) in memory",
        f"Sampling:       temperature={config.temperature}, top_p={config.top_p}, threads={config.n_threads}, gpu_layers={config.n_gpu_layers}",
    ]
    if last_stats is not None and (
        last_stats.dropped_messages > 0 or last_stats.truncated_last_user
    ):
        lines.append(
            f"Last prune:     dropped {last_stats.dropped_messages} older message(s), "
            f"truncated_last_user={last_stats.truncated_last_user}"
        )
    return "\n".join(lines)


def _format_models_list(models_dir: Path) -> str:
    models = list_available_models(models_dir)
    if not models:
        return f"No .gguf models found in {models_dir}."
    lines = [f"Models in {models_dir}:"]
    for path in models:
        try:
            meta = inspect_gguf_header(path)
            lines.append(
                f"  - {path.name} ({meta.size_human}, GGUF v{meta.version}, {meta.tensor_count} tensors)"
            )
        except ModelLoadError as exc:
            lines.append(f"  - {path.name} [INVALID: {exc}]")
    return "\n".join(lines)


def run_preflight_check(config: AppConfig, *, out: TextIO) -> int:
    """Print environment, dependency, and GGUF readiness diagnostics."""
    out.write(f"LocalLLM v{__version__} — Preflight Check\n")
    out.write(f"Python:        {platform.python_version()} ({sys.executable})\n")
    out.write(f"Platform:      {platform.system()} {platform.release()} ({platform.machine()})\n")
    out.write(
        f"CPU threads:   {config.n_threads} configured / {os.cpu_count() or 1} logical cores\n"
    )
    out.write(
        f"Context cfg:   n_ctx={config.n_ctx}, max_new_tokens={config.max_new_tokens}, "
        f"reserve={config.context_reserve}, prompt_budget={config.prompt_budget}\n"
    )

    llama_available = importlib.util.find_spec("llama_cpp") is not None
    out.write(
        f"llama-cpp:     {'INSTALLED' if llama_available else 'MISSING (install via requirements.txt or use --demo)'}\n"
    )

    out.write(f"Models dir:    {config.models_dir}\n")
    models = list_available_models(config.models_dir)
    if not models:
        out.write("Models found:  0 (place a .gguf file in models/ or run with --demo)\n")
        return 0 if config.demo_mode else 1

    all_valid = True
    out.write(f"Models found:  {len(models)}\n")
    for path in models:
        try:
            meta = inspect_gguf_header(path)
            out.write(
                f"  [OK] {path.name} — {meta.size_human}, GGUF v{meta.version}, "
                f"{meta.tensor_count} tensors, {meta.metadata_kv_count} KV pairs\n"
            )
        except ModelLoadError as exc:
            all_valid = False
            out.write(f"  [ERR] {path.name} — {exc}\n")

    if config.expected_sha256:
        try:
            verified = validate_model(
                config.models_dir,
                config.model_spec,
                expected_sha256=config.expected_sha256,
            )
            out.write(f"SHA-256 check: [OK] {verified.path.name} ({verified.sha256})\n")
        except ModelLoadError as exc:
            all_valid = False
            out.write(f"SHA-256 check: [ERR] {exc}\n")

    return 0 if (llama_available and all_valid) or config.demo_mode else 1


def create_backend(config: AppConfig, *, out: TextIO) -> ChatBackend:
    """Instantiate either DemoBackend or validated LlamaCppBackend."""
    if config.demo_mode:
        return DemoBackend(delay_ms=config.demo_delay_ms)

    meta = validate_model(
        config.models_dir,
        config.model_spec,
        expected_sha256=config.expected_sha256,
    )
    sha_note = " [SHA-256 verified]" if meta.sha256 else ""
    out.write(
        f"Loading model: {meta.path.name} ({meta.size_human}, GGUF v{meta.version}){sha_note}\n"
    )
    out.flush()
    return LlamaCppBackend(
        meta.path,
        n_ctx=config.n_ctx,
        n_threads=config.n_threads,
        n_gpu_layers=config.n_gpu_layers,
    )


def run_single_prompt(
    backend: ChatBackend,
    config: AppConfig,
    prompt_text: str,
    *,
    out: TextIO,
    err: TextIO,
) -> int:
    """Execute one non-interactive prompt and return a process exit code."""
    cleaned = prompt_text.strip()
    if not cleaned:
        err.write("[Error] --prompt cannot be empty.\n")
        return 2

    messages: list[ChatMessage] = [
        {"role": "system", "content": config.system_prompt},
        {"role": "user", "content": cleaned},
    ]
    safe_messages, _stats = prune_messages_to_fit(
        backend,
        messages,
        n_ctx=config.n_ctx,
        max_new_tokens=config.max_new_tokens,
        reserve=config.context_reserve,
    )
    try:
        answer, interrupted = stream_reply(
            backend,
            safe_messages,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_new_tokens,
            out=out,
        )
    except Exception as exc:  # noqa: BLE001
        err.write(f"[Error] Generation failed: {exc}\n")
        return 1

    if interrupted:
        return 130
    if not answer:
        out.write(f"{FALLBACK_EMPTY_REPLY}\n")
    return 0


def run_repl(
    backend: ChatBackend,
    config: AppConfig,
    *,
    input_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
) -> int:
    """Run the interactive streaming chat loop."""
    mode_tag = " [DEMO MODE]" if config.demo_mode else ""
    out.write(f"LocalLLM v{__version__}{mode_tag} — Offline ML Tutor is ready.\n")
    out.write(f"Model: {backend.model_name}\n")
    out.write(
        "Type a question, '/help' for commands, 'clear' to reset, or 'exit'/'quit' to leave.\n"
    )
    out.flush()

    messages: list[ChatMessage] = [{"role": "system", "content": config.system_prompt}]
    last_stats: ContextStats | None = None

    while True:
        try:
            user_text = input_fn("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            out.write("\nExiting.\n")
            return 0

        if not user_text:
            continue

        cmd = user_text.lower()
        if cmd in {"exit", "quit", "/exit", "/quit"}:
            out.write("Goodbye.\n")
            return 0
        if cmd in {"clear", "/clear"}:
            messages = [{"role": "system", "content": config.system_prompt}]
            last_stats = None
            out.write("Conversation cleared.\n")
            continue
        if cmd == "/help":
            out.write(f"{_format_help()}\n")
            continue
        if cmd == "/stats":
            out.write(f"{_format_stats(backend, config, messages, last_stats)}\n")
            continue
        if cmd == "/models":
            out.write(f"{_format_models_list(config.models_dir)}\n")
            continue

        candidate_messages: list[ChatMessage] = [
            *messages,
            {"role": "user", "content": user_text},
        ]
        safe_messages, stats = prune_messages_to_fit(
            backend,
            candidate_messages,
            n_ctx=config.n_ctx,
            max_new_tokens=config.max_new_tokens,
            reserve=config.context_reserve,
        )
        last_stats = stats

        if stats.dropped_messages > 0 or stats.truncated_last_user:
            notes: list[str] = []
            if stats.dropped_messages > 0:
                notes.append(f"pruned {stats.dropped_messages} older message(s)")
            if stats.truncated_last_user:
                notes.append("truncated long input to fit token budget")
            out.write(
                f"[Context] {'; '.join(notes)} (~{stats.estimated_tokens}/{stats.budget} tokens)\n"
            )

        out.write("AI: ")
        out.flush()
        try:
            answer, _interrupted = stream_reply(
                backend,
                safe_messages,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_new_tokens,
                out=out,
            )
        except Exception as exc:  # noqa: BLE001
            # Roll back the uncommitted user turn so role alternation stays valid.
            err.write(f"\n[Error] Generation failed: {exc}\n")
            continue

        messages = safe_messages
        messages.append(
            {
                "role": "assistant",
                "content": answer if answer else FALLBACK_EMPTY_REPLY,
            }
        )


def main(
    argv: Sequence[str] | None = None,
    *,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
    input_fn: Callable[[str], str] = input,
) -> int:
    """CLI entrypoint used by both `python src/chat.py` and `local-llm`."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = AppConfig.from_env(
            models_dir=args.models_dir,
            model_spec=args.model,
            expected_sha256=args.verify_sha256,
            n_ctx=args.ctx,
            max_new_tokens=args.max_tokens,
            context_reserve=args.context_reserve,
            temperature=args.temperature,
            top_p=args.top_p,
            n_threads=args.threads,
            n_gpu_layers=args.gpu_layers,
            persona=args.persona,
            system_prompt_file=args.system_prompt_file,
            demo_mode=args.demo,
            check_only=args.check,
            single_prompt=args.prompt,
            demo_delay_ms=args.demo_delay_ms,
        )
    except ConfigError as exc:
        err.write(f"[Config Error] {exc}\n")
        return 2

    if config.check_only:
        return run_preflight_check(config, out=out)

    try:
        backend = create_backend(config, out=out)
    except (ModelLoadError, BackendError) as exc:
        err.write(f"[Error] {exc}\n")
        return 1

    if config.single_prompt is not None:
        return run_single_prompt(
            backend,
            config,
            config.single_prompt,
            out=out,
            err=err,
        )

    return run_repl(backend, config, input_fn=input_fn, out=out, err=err)


if __name__ == "__main__":
    sys.exit(main())
