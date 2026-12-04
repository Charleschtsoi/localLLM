"""Token-aware context window budgeting, role-preserving pruning, and safe truncation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict

TRUNCATION_NOTICE = "[...earlier text truncated to fit context window...]\n"


class ChatMessage(TypedDict):
    """Single chat turn matching OpenAI / llama-cpp-python message schema."""

    role: str
    content: str


class TokenCounter(Protocol):
    """Minimal tokenizer interface used for context budgeting."""

    def count_tokens(self, text: str) -> int:
        """Return token count for UTF-8 text."""
        ...


@dataclass(frozen=True)
class ContextStats:
    """Telemetry describing the active context window after pruning."""

    estimated_tokens: int
    budget: int
    n_ctx: int
    max_new_tokens: int
    reserve: int
    dropped_messages: int
    truncated_last_user: bool
    turn_count: int

    @property
    def utilization_pct(self) -> float:
        """Percentage of prompt token budget currently occupied."""
        if self.budget <= 0:
            return 0.0
        return round((self.estimated_tokens / self.budget) * 100.0, 1)


def estimate_messages_tokens(
    tokenizer: TokenCounter,
    messages: Sequence[ChatMessage],
) -> int:
    """Estimate chat prompt tokens by tokenizing the compact serialized message list."""
    payload = json.dumps(list(messages), ensure_ascii=False, separators=(",", ":"))
    return tokenizer.count_tokens(payload)


def _count_turns(messages: Sequence[ChatMessage]) -> int:
    """Count user messages in the current conversation history."""
    return sum(1 for msg in messages if msg.get("role") == "user")


def _truncate_text_to_fit(
    tokenizer: TokenCounter,
    messages: list[ChatMessage],
    target_idx: int,
    budget: int,
) -> str:
    """Binary-search the longest suffix of messages[target_idx]['content'] fitting within budget."""
    original = messages[target_idx]["content"]
    if not original:
        return original

    def fits(candidate_content: str) -> bool:
        messages[target_idx]["content"] = candidate_content
        return estimate_messages_tokens(tokenizer, messages) <= budget

    # Try keeping a short truncation notice prefix when budget allows.
    prefix = TRUNCATION_NOTICE if fits(TRUNCATION_NOTICE) else ""

    lo = 0
    hi = len(original)
    best = prefix

    while lo <= hi:
        mid = (lo + hi) // 2
        tail = original[-mid:] if mid > 0 else ""
        candidate = f"{prefix}{tail}" if mid < len(original) else original
        if fits(candidate):
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1

    messages[target_idx]["content"] = best
    return best


def prune_messages_to_fit(
    tokenizer: TokenCounter,
    messages: Sequence[ChatMessage],
    *,
    n_ctx: int,
    max_new_tokens: int,
    reserve: int,
) -> tuple[list[ChatMessage], ContextStats]:
    """Return a deep-copied message history guaranteed to fit within the prompt token budget.

    Guarantees:
    1. Never mutates the caller's message list or individual message dictionaries.
    2. Preserves the leading system prompt (index 0) whenever present.
    3. Drops oldest (user, assistant) pairs first so strict Jinja chat templates that require
       alternating user/assistant roles never see an orphaned assistant message after system.
    4. If a single oversized user message still exceeds the token budget, applies binary-search
       token-aware tail truncation so the resulting prompt fits even for dense CJK/code inputs.
    """
    budget = max(128, n_ctx - max_new_tokens - reserve)
    pruned: list[ChatMessage] = [
        {"role": msg["role"], "content": msg["content"]} for msg in messages
    ]

    has_system = bool(pruned) and pruned[0]["role"] == "system"
    history_start = 1 if has_system else 0
    min_keep = history_start + 1  # Keep system (if present) + latest message.

    dropped = 0
    truncated = False

    while len(pruned) > min_keep and estimate_messages_tokens(tokenizer, pruned) > budget:
        # Prefer dropping an oldest (user, assistant) pair to preserve role alternation.
        if (
            len(pruned) - history_start >= 3
            and pruned[history_start]["role"] == "user"
            and pruned[history_start + 1]["role"] == "assistant"
        ):
            del pruned[history_start : history_start + 2]
            dropped += 2
        else:
            del pruned[history_start]
            dropped += 1

    # Strip any orphaned leading assistant turn immediately after system prompt.
    while len(pruned) > min_keep and pruned[history_start]["role"] == "assistant":
        del pruned[history_start]
        dropped += 1

    # If the remaining messages still exceed the token budget, binary-search truncate last user turn.
    if estimate_messages_tokens(tokenizer, pruned) > budget:
        last_user_idx = None
        for idx in range(len(pruned) - 1, -1, -1):
            if pruned[idx]["role"] == "user":
                last_user_idx = idx
                break
        if last_user_idx is not None:
            before = pruned[last_user_idx]["content"]
            after = _truncate_text_to_fit(tokenizer, pruned, last_user_idx, budget)
            truncated = after != before

    final_tokens = estimate_messages_tokens(tokenizer, pruned)
    stats = ContextStats(
        estimated_tokens=final_tokens,
        budget=budget,
        n_ctx=n_ctx,
        max_new_tokens=max_new_tokens,
        reserve=reserve,
        dropped_messages=dropped,
        truncated_last_user=truncated,
        turn_count=_count_turns(pruned),
    )
    return pruned, stats
