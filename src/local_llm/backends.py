"""Inference backend protocol, llama-cpp-python adapter, and zero-dependency demo backend."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

from local_llm.context import ChatMessage

_WORD_OR_PUNCT_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class BackendError(RuntimeError):
    """Raised when an inference backend cannot be initialized or fails to generate."""


class ChatBackend(Protocol):
    """Unified interface for local GGUF and offline demo chat backends."""

    @property
    def model_name(self) -> str:
        """Human-readable identifier of the loaded model or backend."""
        ...

    def count_tokens(self, text: str) -> int:
        """Count tokens for a UTF-8 string using the backend's tokenizer."""
        ...

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> Iterator[str]:
        """Yield incremental assistant text chunks for the given message history."""
        ...


def extract_chunk_content(chunk: Any) -> str | None:
    """Safely extract streamed delta text from a llama-cpp-python chunk payload."""
    if not isinstance(chunk, dict):
        return None
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    delta = first.get("delta")
    if not isinstance(delta, dict):
        return None
    content = delta.get("content")
    return content if isinstance(content, str) and content else None


class LlamaCppBackend:
    """Production offline backend wrapping llama-cpp-python with lazy import."""

    def __init__(
        self,
        model_path: Path,
        *,
        n_ctx: int,
        n_threads: int,
        n_gpu_layers: int = 0,
        llama_instance: Any | None = None,
    ) -> None:
        self._model_path = model_path
        if llama_instance is not None:
            self._llm = llama_instance
            return

        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise BackendError(
                "llama-cpp-python is not installed in this Python environment. "
                "Install it with `pip install -r requirements.txt` (or from local wheels; "
                "see docs/USB_DEPLOYMENT.md), or run with `--demo` to test without weights."
            ) from exc

        try:
            self._llm = Llama(
                model_path=str(model_path),
                n_ctx=n_ctx,
                n_threads=n_threads,
                n_gpu_layers=n_gpu_layers,
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001
            raise BackendError(f"Failed to load GGUF model {model_path.name}: {exc}") from exc

    @property
    def model_name(self) -> str:
        return self._model_path.name

    def count_tokens(self, text: str) -> int:
        tokens = self._llm.tokenize(text.encode("utf-8"), add_bos=True)
        return len(tokens)

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> Iterator[str]:
        chunks = self._llm.create_chat_completion(
            messages=[dict(m) for m in messages],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in chunks:
            piece = extract_chunk_content(chunk)
            if piece:
                yield piece


_DEMO_TOPICS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("gradient descent", "learning rate", "sgd", "optimizer"),
        (
            "Gradient descent minimizes a differentiable loss function L(theta) by iteratively "
            "stepping opposite to the gradient:\n"
            "  theta <- theta - eta * grad_theta L(theta)\n\n"
            "Key intuition:\n"
            "1. The gradient points uphill (steepest increase), so subtracting moves downhill.\n"
            "2. The learning rate (eta) controls step size: too large overshoots/diverges; "
            "too small converges slowly.\n"
            "3. Mini-batch SGD estimates the gradient on small random batches to trade exactness "
            "for much faster updates and implicit regularization."
        ),
    ),
    (
        ("overfit", "regulariz", "dropout", "l2", "weight decay", "bias-variance", "bias variance"),
        (
            "Overfitting occurs when a model memorizes training noise rather than the underlying "
            "signal, giving low training loss but poor validation generalization (high variance).\n\n"
            "Common mitigations:\n"
            "1. Collect more diverse training data or apply data augmentation.\n"
            "2. Regularize capacity (L2 weight decay, dropout, early stopping).\n"
            "3. Simplify the hypothesis class and validate hyperparameters on a held-out set."
        ),
    ),
    (
        ("transformer", "attention", "self-attention", "qkv", "kv cache"),
        (
            "Scaled dot-product self-attention lets every token attend to all relevant positions "
            "in parallel:\n"
            "  Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V\n\n"
            "Why divide by sqrt(d_k)? Without scaling, dot products grow with dimension d_k, "
            "pushing softmax into saturated regions with vanishing gradients.\n"
            "During autoregressive decoding (as in llama.cpp), caching past K and V tensors "
            "(KV cache) avoids recomputing earlier tokens at each new step."
        ),
    ),
    (
        ("gguf", "quantiz", "q4_k_m", "llama.cpp", "offline", "usb"),
        (
            "GGUF (GGML Unified Format) packages model weights, architecture hyperparameters, "
            "and tokenizer metadata into a single self-contained binary file.\n\n"
            "Why 4-bit quantization (e.g. Q4_K_M) works well on offline CPUs:\n"
            "1. Memory bandwidth is the bottleneck during token generation, so shrinking weights "
            "~4x from FP16 directly accelerates tokens/sec.\n"
            "2. K-quants keep sensitive attention/output layers at slightly higher precision, "
            "preserving most reasoning quality while fitting a 7B model in ~4.5 GB of RAM."
        ),
    ),
    (
        ("backprop", "chain rule", "vanishing gradient"),
        (
            "Backpropagation applies the multivariable chain rule from the scalar loss backward "
            "through the computation graph to compute dL/dW for every parameter in O(1) backward "
            "pass.\n\n"
            "Each layer caches its forward activations, multiplies the incoming upstream gradient "
            "by its local Jacobian, and passes the result to earlier layers."
        ),
    ),
)


class DemoBackend:
    """Zero-dependency offline demo backend for instant walkthroughs and CI smoke tests."""

    def __init__(self, *, delay_ms: int = 12) -> None:
        self._delay_sec = max(0, delay_ms) / 1000.0

    @property
    def model_name(self) -> str:
        return "demo-ml-tutor (offline simulated — no GGUF required)"

    def count_tokens(self, text: str) -> int:
        """Approximate subword token count deterministically without external deps."""
        if not text:
            return 1
        pieces = _WORD_OR_PUNCT_RE.findall(text)
        # Long words split into roughly 4-char subwords; add +1 for BOS token.
        total = 1
        for piece in pieces:
            total += max(1, (len(piece) + 3) // 4)
        return total

    def _build_reply(self, messages: Sequence[ChatMessage]) -> str:
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = msg.get("content", "")
                break

        lowered = last_user.lower()
        for keywords, response in _DEMO_TOPICS:
            if any(keyword in lowered for keyword in keywords):
                return response

        turns = sum(1 for msg in messages if msg.get("role") == "user")
        preview = last_user.strip().replace("\n", " ")[:120]
        return (
            f'[Demo ML Tutor — turn #{turns}] Received: "{preview}"\n\n'
            "This offline demo backend simulates streaming output and real context-window "
            "pruning without requiring a multi-GB .gguf file.\n"
            "Try asking about: gradient descent, overfitting, transformers/attention, "
            "backpropagation, or GGUF quantization — or run `/stats` to inspect token budgeting."
        )

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,  # noqa: ARG002
        top_p: float,  # noqa: ARG002
        max_tokens: int,
    ) -> Iterator[str]:
        reply = self._build_reply(messages)
        tokens_emitted = 0
        for piece in re.findall(r"\S+\s*|\n+", reply):
            if tokens_emitted >= max_tokens:
                break
            tokens_emitted += max(1, (len(piece.strip()) + 3) // 4)
            if self._delay_sec > 0:
                time.sleep(self._delay_sec)
            yield piece
