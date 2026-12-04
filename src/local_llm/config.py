"""Validated runtime configuration parsed from environment variables and CLI args."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

PERSONAS: dict[str, str] = {
    "tutor": (
        "You are an expert university Machine Learning tutor. "
        "Explain concepts clearly, use step-by-step reasoning when useful, "
        "and include concise examples. Adapt depth to the student's question."
    ),
    "concise": (
        "You are a concise, technically accurate engineering assistant. "
        "Give direct answers with minimal filler and clear bullet points when helpful."
    ),
    "code": (
        "You are a senior software engineer helping review and debug code offline. "
        "Identify root causes, edge cases, and minimal targeted fixes clearly."
    ),
}

DEFAULT_PERSONA = "tutor"
DEFAULT_SYSTEM_PROMPT = PERSONAS[DEFAULT_PERSONA]

MIN_N_CTX = 256
MAX_N_CTX = 131_072
MIN_MAX_NEW_TOKENS = 16
MAX_SYSTEM_PROMPT_CHARS = 8_000
SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class ConfigError(ValueError):
    """Raised when configuration values from env vars or CLI arguments are invalid."""


def default_project_root() -> Path:
    """Resolve the repository/USB root directory relative to this module."""
    return Path(__file__).resolve().parents[2]


def default_thread_count() -> int:
    """Leave one CPU core free for OS responsiveness on restricted machines."""
    return max(1, (os.cpu_count() or 1) - 1)


def _parse_int_env(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Invalid integer for {name}: {raw!r}") from exc


def _parse_float_env(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Invalid float for {name}: {raw!r}") from exc


def load_system_prompt(
    *,
    persona: str = DEFAULT_PERSONA,
    prompt_file: Path | None = None,
) -> str:
    """Load system prompt from a persona preset or a UTF-8 text file."""
    if prompt_file is not None:
        if not prompt_file.is_file():
            raise ConfigError(f"System prompt file not found: {prompt_file}")
        text = prompt_file.read_text(encoding="utf-8").strip()
        if not text:
            raise ConfigError(f"System prompt file is empty: {prompt_file}")
        if len(text) > MAX_SYSTEM_PROMPT_CHARS:
            raise ConfigError(
                f"System prompt exceeds {MAX_SYSTEM_PROMPT_CHARS} characters "
                f"({len(text)} chars): {prompt_file}"
            )
        return text

    key = persona.strip().lower()
    if key not in PERSONAS:
        allowed = ", ".join(sorted(PERSONAS))
        raise ConfigError(f"Unknown persona {persona!r}. Choose from: {allowed}")
    return PERSONAS[key]


@dataclass(frozen=True)
class AppConfig:
    """Immutable, validated runtime configuration for LocalLLM."""

    project_root: Path
    models_dir: Path
    model_spec: str | None = None
    expected_sha256: str | None = None
    n_ctx: int = 4096
    max_new_tokens: int = 512
    context_reserve: int = 256
    temperature: float = 0.2
    top_p: float = 0.95
    n_threads: int = 1
    n_gpu_layers: int = 0
    persona: str = DEFAULT_PERSONA
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    demo_mode: bool = False
    check_only: bool = False
    single_prompt: str | None = None
    demo_delay_ms: int = 12

    def __post_init__(self) -> None:
        if not (MIN_N_CTX <= self.n_ctx <= MAX_N_CTX):
            raise ConfigError(
                f"n_ctx must be between {MIN_N_CTX} and {MAX_N_CTX}, got {self.n_ctx}"
            )
        if not (MIN_MAX_NEW_TOKENS <= self.max_new_tokens < self.n_ctx):
            raise ConfigError(
                f"max_new_tokens must be in [{MIN_MAX_NEW_TOKENS}, n_ctx), "
                f"got {self.max_new_tokens} with n_ctx={self.n_ctx}"
            )
        if self.context_reserve < 0:
            raise ConfigError(f"context_reserve must be >= 0, got {self.context_reserve}")
        available = self.n_ctx - self.max_new_tokens - self.context_reserve
        if available < 128:
            raise ConfigError(
                "Context budget (n_ctx - max_new_tokens - context_reserve) must be >= 128 tokens; "
                f"got {available} (n_ctx={self.n_ctx}, max_new_tokens={self.max_new_tokens}, "
                f"context_reserve={self.context_reserve})"
            )
        if not (0.0 <= self.temperature <= 2.0):
            raise ConfigError(f"temperature must be between 0.0 and 2.0, got {self.temperature}")
        if not (0.0 < self.top_p <= 1.0):
            raise ConfigError(f"top_p must be in (0.0, 1.0], got {self.top_p}")
        if self.n_threads < 1:
            raise ConfigError(f"n_threads must be >= 1, got {self.n_threads}")
        if self.n_gpu_layers < -1:
            raise ConfigError(
                f"n_gpu_layers must be >= -1 (-1 offloads all layers), got {self.n_gpu_layers}"
            )
        if self.expected_sha256 is not None and not SHA256_HEX_RE.match(self.expected_sha256):
            raise ConfigError("expected_sha256 must be a 64-character hexadecimal SHA-256 digest")
        if not (0 <= self.demo_delay_ms <= 500):
            raise ConfigError(f"demo_delay_ms must be between 0 and 500, got {self.demo_delay_ms}")
        if not self.system_prompt.strip():
            raise ConfigError("system_prompt cannot be empty")

    @property
    def prompt_budget(self) -> int:
        """Maximum tokens reserved for system prompt + conversation history."""
        return self.n_ctx - self.max_new_tokens - self.context_reserve

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        project_root: Path | None = None,
        models_dir: Path | None = None,
        model_spec: str | None = None,
        expected_sha256: str | None = None,
        n_ctx: int | None = None,
        max_new_tokens: int | None = None,
        context_reserve: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        n_threads: int | None = None,
        n_gpu_layers: int | None = None,
        persona: str | None = None,
        system_prompt_file: Path | None = None,
        demo_mode: bool = False,
        check_only: bool = False,
        single_prompt: str | None = None,
        demo_delay_ms: int = 12,
    ) -> AppConfig:
        """Build and validate AppConfig, letting explicit overrides beat env vars."""
        source = os.environ if env is None else env
        root = (project_root or default_project_root()).resolve()
        resolved_models_dir = (
            models_dir.resolve() if models_dir is not None else (root / "models").resolve()
        )

        env_model = source.get("LOCAL_LLM_MODEL", "").strip() or None
        env_sha = source.get("LOCAL_LLM_MODEL_SHA256", "").strip() or None
        env_persona = source.get("LOCAL_LLM_PERSONA", "").strip() or DEFAULT_PERSONA

        chosen_persona = persona if persona is not None else env_persona
        prompt_text = load_system_prompt(
            persona=chosen_persona,
            prompt_file=system_prompt_file,
        )

        return cls(
            project_root=root,
            models_dir=resolved_models_dir,
            model_spec=model_spec if model_spec is not None else env_model,
            expected_sha256=(
                expected_sha256.strip()
                if expected_sha256 is not None and expected_sha256.strip()
                else env_sha
            ),
            n_ctx=(n_ctx if n_ctx is not None else _parse_int_env(source, "LOCAL_LLM_CTX", 4096)),
            max_new_tokens=(
                max_new_tokens
                if max_new_tokens is not None
                else _parse_int_env(source, "LOCAL_LLM_MAX_NEW_TOKENS", 512)
            ),
            context_reserve=(
                context_reserve
                if context_reserve is not None
                else _parse_int_env(source, "LOCAL_LLM_CONTEXT_RESERVE", 256)
            ),
            temperature=(
                temperature
                if temperature is not None
                else _parse_float_env(source, "LOCAL_LLM_TEMPERATURE", 0.2)
            ),
            top_p=(
                top_p if top_p is not None else _parse_float_env(source, "LOCAL_LLM_TOP_P", 0.95)
            ),
            n_threads=(
                n_threads
                if n_threads is not None
                else _parse_int_env(source, "LOCAL_LLM_THREADS", default_thread_count())
            ),
            n_gpu_layers=(
                n_gpu_layers
                if n_gpu_layers is not None
                else _parse_int_env(source, "LOCAL_LLM_GPU_LAYERS", 0)
            ),
            persona=chosen_persona if system_prompt_file is None else "custom",
            system_prompt=prompt_text,
            demo_mode=demo_mode,
            check_only=check_only,
            single_prompt=single_prompt,
            demo_delay_ms=demo_delay_ms,
        )
