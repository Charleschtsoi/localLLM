from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

from llama_cpp import Llama


SYSTEM_PROMPT = (
    "You are an expert university Machine Learning tutor. "
    "Explain concepts clearly, use step-by-step reasoning when useful, "
    "and include concise examples. Adapt depth to the student's question."
)

DEFAULT_N_CTX = int(os.environ.get("LOCAL_LLM_CTX", "4096"))
MAX_NEW_TOKENS = int(os.environ.get("LOCAL_LLM_MAX_NEW_TOKENS", "512"))
CONTEXT_RESERVE = int(os.environ.get("LOCAL_LLM_CONTEXT_RESERVE", "256"))


def find_model_path() -> Path:
    script_dir = Path(__file__).resolve().parent
    model_dir = (script_dir / "../models").resolve()
    if not model_dir.exists():
        raise FileNotFoundError(f"Model folder not found: {model_dir}")

    candidates = sorted(model_dir.glob("*.gguf"))
    if not candidates:
        raise FileNotFoundError(f"No .gguf model found in: {model_dir}")

    return candidates[0]


def estimate_messages_tokens(llm: Llama, messages: List[Dict[str, str]]) -> int:
    # Approximate chat token usage by tokenizing a compact JSON payload.
    payload = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return len(llm.tokenize(payload.encode("utf-8"), add_bos=True))


def prune_messages_to_fit(
    llm: Llama,
    messages: List[Dict[str, str]],
    *,
    n_ctx: int,
    max_new_tokens: int,
    reserve: int,
) -> List[Dict[str, str]]:
    budget = max(256, n_ctx - max_new_tokens - reserve)
    pruned = list(messages)

    while len(pruned) > 2 and estimate_messages_tokens(llm, pruned) > budget:
        # Keep system prompt at index 0 and remove oldest conversation turns first.
        pruned.pop(1)

    if estimate_messages_tokens(llm, pruned) > budget:
        last_user_idx = None
        for idx in range(len(pruned) - 1, -1, -1):
            if pruned[idx].get("role") == "user":
                last_user_idx = idx
                break
        if last_user_idx is not None:
            original = pruned[last_user_idx]["content"]
            pruned[last_user_idx]["content"] = original[-4000:]

    return pruned


def stream_reply(llm: Llama, messages: List[Dict[str, str]]) -> str:
    chunks = llm.create_chat_completion(
        messages=messages,
        temperature=0.2,
        top_p=0.95,
        max_tokens=MAX_NEW_TOKENS,
        stream=True,
    )

    collected: List[str] = []
    for chunk in chunks:
        choice = chunk["choices"][0]
        delta = choice.get("delta", {})
        piece = delta.get("content")
        if piece:
            print(piece, end="", flush=True)
            collected.append(piece)
    print()
    return "".join(collected).strip()


def main() -> int:
    try:
        model_path = find_model_path()
    except FileNotFoundError as exc:
        print(f"[Error] {exc}")
        return 1

    print(f"Loading model: {model_path.name}")
    try:
        llm = Llama(
            model_path=str(model_path),
            n_ctx=DEFAULT_N_CTX,
            n_threads=max(1, (os.cpu_count() or 1) - 1),
            verbose=False,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[Error] Failed to load model: {exc}")
        return 1

    print("Offline ML Tutor is ready.")
    print("Type your question, 'clear' to reset chat, or 'exit'/'quit' to leave.")

    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return 0
        if user_text.lower() == "clear":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("Conversation cleared.")
            continue

        messages.append({"role": "user", "content": user_text})
        safe_messages = prune_messages_to_fit(
            llm,
            messages,
            n_ctx=DEFAULT_N_CTX,
            max_new_tokens=MAX_NEW_TOKENS,
            reserve=CONTEXT_RESERVE,
        )

        # Keep internal history aligned to what is actually sent to the model.
        messages = safe_messages

        print("AI: ", end="", flush=True)
        try:
            answer = stream_reply(llm, messages)
        except Exception as exc:  # noqa: BLE001
            print(f"[Error] Generation failed: {exc}")
            continue

        if answer:
            messages.append({"role": "assistant", "content": answer})
        else:
            messages.append(
                {
                    "role": "assistant",
                    "content": "I could not generate a response. Please try rephrasing your question.",
                }
            )


if __name__ == "__main__":
    sys.exit(main())
