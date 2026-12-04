"""Unit tests for token-aware context pruning and binary-search truncation."""

from __future__ import annotations

from local_llm.context import (
    ChatMessage,
    estimate_messages_tokens,
    prune_messages_to_fit,
)


class CharTokenCounter:
    """Strict 1-char = 1-token tokenizer to stress-test dense inputs (CJK/code)."""

    def count_tokens(self, text: str) -> int:
        return len(text) + 1


def test_prune_does_not_mutate_caller_messages() -> None:
    tokenizer = CharTokenCounter()
    original: list[ChatMessage] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "A" * 1000},
    ]
    snapshot = [dict(m) for m in original]

    pruned, stats = prune_messages_to_fit(
        tokenizer,
        original,
        n_ctx=384,
        max_new_tokens=128,
        reserve=64,
    )

    assert original == snapshot
    assert stats.truncated_last_user is True
    assert estimate_messages_tokens(tokenizer, pruned) <= stats.budget


def test_prune_drops_user_assistant_pairs_preserving_role_alternation() -> None:
    tokenizer = CharTokenCounter()
    messages: list[ChatMessage] = [
        {"role": "system", "content": "You are an ML tutor."},
        {"role": "user", "content": "Turn 1 question " + ("x" * 60)},
        {"role": "assistant", "content": "Turn 1 answer " + ("y" * 60)},
        {"role": "user", "content": "Turn 2 question " + ("a" * 60)},
        {"role": "assistant", "content": "Turn 2 answer " + ("b" * 60)},
        {"role": "user", "content": "Turn 3 latest question"},
    ]

    pruned, stats = prune_messages_to_fit(
        tokenizer,
        messages,
        n_ctx=500,
        max_new_tokens=150,
        reserve=50,  # budget = 300 chars
    )

    assert estimate_messages_tokens(tokenizer, pruned) <= stats.budget
    assert pruned[0]["role"] == "system"
    # First non-system message must be a user turn (no orphaned assistant turn).
    assert pruned[1]["role"] == "user"
    assert pruned[-1]["content"] == "Turn 3 latest question"
    assert stats.dropped_messages >= 2
    assert stats.dropped_messages % 2 == 0


def test_prune_strips_orphaned_leading_assistant_message() -> None:
    tokenizer = CharTokenCounter()
    messages: list[ChatMessage] = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "stale reply"},
        {"role": "user", "content": "hello"},
    ]

    pruned, stats = prune_messages_to_fit(
        tokenizer,
        messages,
        n_ctx=512,
        max_new_tokens=128,
        reserve=64,
    )

    assert [m["role"] for m in pruned] == ["system", "user"]
    assert stats.dropped_messages == 1


def test_binary_search_truncation_handles_dense_unicode_input() -> None:
    tokenizer = CharTokenCounter()
    dense_cjk = "機器學習梯度下降演算法" * 200  # 2200 chars, each counted as 1 token
    messages: list[ChatMessage] = [
        {"role": "system", "content": "ML Tutor"},
        {"role": "user", "content": dense_cjk},
    ]

    pruned, stats = prune_messages_to_fit(
        tokenizer,
        messages,
        n_ctx=384,
        max_new_tokens=128,
        reserve=64,  # budget = 192 tokens
    )

    assert stats.budget == 192
    assert stats.truncated_last_user is True
    assert estimate_messages_tokens(tokenizer, pruned) <= stats.budget
    assert pruned[-1]["content"].endswith("演算法")
    assert 0.0 < stats.utilization_pct <= 100.0
