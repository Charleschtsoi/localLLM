"""Unit & integration tests for backends, REPL slash commands, error rollback, and CLI modes."""

from __future__ import annotations

import io
import struct
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from local_llm.backends import DemoBackend, LlamaCppBackend, extract_chunk_content
from local_llm.cli import main, run_repl, run_single_prompt
from local_llm.config import AppConfig
from local_llm.context import ChatMessage
from local_llm.model_loader import GGUF_MAGIC


class FakeLlama:
    """Minimal stand-in for llama_cpp.Llama to test adapter behavior without native weights."""

    def tokenize(self, data: bytes, *, add_bos: bool = True) -> list[int]:
        base = max(1, len(data) // 4)
        return list(range(base + (1 if add_bos else 0)))

    def create_chat_completion(
        self,
        *,
        messages: list[dict[str, str]],  # noqa: ARG002
        temperature: float,  # noqa: ARG002
        top_p: float,  # noqa: ARG002
        max_tokens: int,  # noqa: ARG002
        stream: bool,  # noqa: ARG002
    ) -> list[dict[str, Any]]:
        return [
            {"choices": []},  # Usage-only or empty chunk should be ignored safely
            {"choices": [{"delta": {"role": "assistant"}}]},  # No content yet
            {"choices": [{"delta": {"content": "Hello "}}]},
            {"choices": [{"delta": {"content": "world!"}}]},
            {"choices": [{"delta": {"content": None}}]},
        ]


class FlakyBackend:
    """Backend that can raise an error or KeyboardInterrupt mid-stream."""

    def __init__(self, *, fail_once: bool = False, interrupt_mid_stream: bool = False) -> None:
        self.fail_once = fail_once
        self.interrupt_mid_stream = interrupt_mid_stream
        self.seen_histories: list[list[ChatMessage]] = []

    @property
    def model_name(self) -> str:
        return "flaky-test-backend"

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,  # noqa: ARG002
        top_p: float,  # noqa: ARG002
        max_tokens: int,  # noqa: ARG002
    ) -> Iterator[str]:
        self.seen_histories.append([{"role": m["role"], "content": m["content"]} for m in messages])
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("simulated inference crash")
        if self.interrupt_mid_stream:
            self.interrupt_mid_stream = False
            yield "Partial "
            raise KeyboardInterrupt
        yield "Clean response."


def test_extract_chunk_content_edge_cases() -> None:
    assert extract_chunk_content(None) is None
    assert extract_chunk_content({"choices": []}) is None
    assert extract_chunk_content({"choices": [{}]}) is None
    assert extract_chunk_content({"choices": [{"delta": {"content": ""}}]}) is None
    assert extract_chunk_content({"choices": [{"delta": {"content": "ok"}}]}) == "ok"


def test_llama_cpp_backend_adapter_with_fake_llama(tmp_path: Path) -> None:
    backend = LlamaCppBackend(
        tmp_path / "dummy.gguf",
        n_ctx=2048,
        n_threads=2,
        llama_instance=FakeLlama(),
    )
    assert backend.model_name == "dummy.gguf"
    assert backend.count_tokens("gradient descent") > 0
    chunks = list(
        backend.stream_chat(
            [{"role": "user", "content": "hi"}],
            temperature=0.2,
            top_p=0.95,
            max_tokens=64,
        )
    )
    assert "".join(chunks) == "Hello world!"


def test_demo_backend_topics_and_token_limit() -> None:
    backend = DemoBackend(delay_ms=0)
    reply = "".join(
        backend.stream_chat(
            [{"role": "user", "content": "Explain gradient descent"}],
            temperature=0.2,
            top_p=0.95,
            max_tokens=512,
        )
    )
    assert "Gradient descent" in reply
    assert backend.count_tokens(reply) > 10

    short_reply = "".join(
        backend.stream_chat(
            [{"role": "user", "content": "Explain transformer attention"}],
            temperature=0.2,
            top_p=0.95,
            max_tokens=5,
        )
    )
    assert len(short_reply) < len(reply)


def test_repl_commands_and_multi_turn_flow(tmp_path: Path) -> None:
    cfg = AppConfig.from_env({}, project_root=tmp_path, demo_mode=True, demo_delay_ms=0)
    backend = DemoBackend(delay_ms=0)
    inputs = iter(
        [
            "/help",
            "/models",
            "What is GGUF quantization?",
            "/stats",
            "/clear",
            "/exit",
        ]
    )
    out = io.StringIO()
    err = io.StringIO()

    code = run_repl(backend, cfg, input_fn=lambda _p: next(inputs), out=out, err=err)
    text = out.getvalue()
    assert code == 0
    assert "Commands:" in text
    assert "GGUF (GGML Unified Format)" in text
    assert "Current usage:" in text
    assert "Conversation cleared." in text
    assert "Goodbye." in text
    assert err.getvalue() == ""


def test_repl_rolls_back_failed_turn_and_survives_mid_stream_interrupt(tmp_path: Path) -> None:
    cfg = AppConfig.from_env({}, project_root=tmp_path, demo_mode=True, demo_delay_ms=0)
    backend = FlakyBackend(fail_once=True, interrupt_mid_stream=True)
    inputs = iter(["first fails", "second interrupts", "third succeeds", "quit"])
    out = io.StringIO()
    err = io.StringIO()

    code = run_repl(backend, cfg, input_fn=lambda _p: next(inputs), out=out, err=err)
    assert code == 0
    assert "simulated inference crash" in err.getvalue()
    assert "[Generation interrupted]" in out.getvalue()

    # On the 2nd attempt, the failed 1st user turn must NOT remain in history.
    second_history = backend.seen_histories[1]
    assert [m["role"] for m in second_history] == ["system", "user"]
    assert second_history[1]["content"] == "second interrupts"

    # On the 3rd attempt, the interrupted partial reply was preserved cleanly.
    third_history = backend.seen_histories[2]
    assert [m["role"] for m in third_history] == ["system", "user", "assistant", "user"]
    assert third_history[2]["content"] == "Partial"


def test_single_prompt_and_cli_entry_modes(tmp_path: Path) -> None:
    out = io.StringIO()
    err = io.StringIO()
    code = main(
        ["--demo", "--demo-delay-ms", "0", "--prompt", "Explain overfitting"],
        out=out,
        err=err,
    )
    assert code == 0
    assert "Overfitting" in out.getvalue()
    assert err.getvalue() == ""

    # Empty prompt returns exit code 2.
    cfg = AppConfig.from_env({}, project_root=tmp_path, demo_mode=True, demo_delay_ms=0)
    err_empty = io.StringIO()
    assert (
        run_single_prompt(DemoBackend(delay_ms=0), cfg, "   ", out=io.StringIO(), err=err_empty)
        == 2
    )

    # Invalid config returns exit code 2.
    err_cfg = io.StringIO()
    assert main(["--demo", "--ctx", "10"], out=io.StringIO(), err=err_cfg) == 2
    assert "[Config Error]" in err_cfg.getvalue()

    # Preflight --check --demo reports GGUF header metadata cleanly.
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "tiny-test.gguf").write_bytes(
        GGUF_MAGIC + struct.pack("<IQQ", 3, 12, 8) + b"\x00" * 32
    )
    check_out = io.StringIO()
    check_code = main(
        ["--check", "--demo", "--models-dir", str(models_dir)],
        out=check_out,
        err=io.StringIO(),
    )
    assert check_code == 0
    assert "Preflight Check" in check_out.getvalue()
    assert "[OK] tiny-test.gguf" in check_out.getvalue()
