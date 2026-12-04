"""Unit tests for validated AppConfig and environment/CLI parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_llm.config import (
    DEFAULT_SYSTEM_PROMPT,
    MAX_SYSTEM_PROMPT_CHARS,
    PERSONAS,
    AppConfig,
    ConfigError,
)


def test_default_config_from_empty_env(tmp_path: Path) -> None:
    cfg = AppConfig.from_env({}, project_root=tmp_path)
    assert cfg.project_root == tmp_path.resolve()
    assert cfg.models_dir == (tmp_path / "models").resolve()
    assert cfg.n_ctx == 4096
    assert cfg.max_new_tokens == 512
    assert cfg.context_reserve == 256
    assert cfg.prompt_budget == 4096 - 512 - 256
    assert cfg.temperature == 0.2
    assert cfg.top_p == 0.95
    assert cfg.n_gpu_layers == 0
    assert cfg.system_prompt == DEFAULT_SYSTEM_PROMPT


def test_env_parsing_and_cli_override_precedence(tmp_path: Path) -> None:
    env = {
        "LOCAL_LLM_CTX": "2048",
        "LOCAL_LLM_MAX_NEW_TOKENS": "256",
        "LOCAL_LLM_CONTEXT_RESERVE": "128",
        "LOCAL_LLM_TEMPERATURE": "0.7",
        "LOCAL_LLM_TOP_P": "0.9",
        "LOCAL_LLM_THREADS": "4",
        "LOCAL_LLM_GPU_LAYERS": "-1",
        "LOCAL_LLM_PERSONA": "concise",
        "LOCAL_LLM_MODEL": "env-model.gguf",
    }
    cfg = AppConfig.from_env(
        env,
        project_root=tmp_path,
        n_ctx=8192,
        model_spec="cli-model.gguf",
    )
    assert cfg.n_ctx == 8192  # CLI override wins
    assert cfg.model_spec == "cli-model.gguf"  # CLI override wins
    assert cfg.max_new_tokens == 256
    assert cfg.context_reserve == 128
    assert cfg.temperature == 0.7
    assert cfg.top_p == 0.9
    assert cfg.n_threads == 4
    assert cfg.n_gpu_layers == -1
    assert cfg.system_prompt == PERSONAS["concise"]


@pytest.mark.parametrize(
    ("env", "kwargs"),
    [
        ({"LOCAL_LLM_CTX": "not-an-int"}, {}),
        ({"LOCAL_LLM_TEMPERATURE": "warm"}, {}),
        ({}, {"n_ctx": 100}),
        ({}, {"n_ctx": 512, "max_new_tokens": 512}),
        ({}, {"n_ctx": 512, "max_new_tokens": 400, "context_reserve": 100}),
        ({}, {"temperature": -0.1}),
        ({}, {"temperature": 2.5}),
        ({}, {"top_p": 0.0}),
        ({}, {"top_p": 1.1}),
        ({}, {"n_threads": 0}),
        ({}, {"n_gpu_layers": -2}),
        ({}, {"expected_sha256": "not-a-valid-sha256"}),
        ({}, {"persona": "unknown-persona"}),
        ({}, {"demo_delay_ms": -1}),
    ],
)
def test_invalid_configs_raise_config_error(
    tmp_path: Path,
    env: dict[str, str],
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ConfigError):
        AppConfig.from_env(env, project_root=tmp_path, **kwargs)  # type: ignore[arg-type]


def test_custom_system_prompt_file(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("You are a strict robotics TA.\n", encoding="utf-8")

    cfg = AppConfig.from_env({}, project_root=tmp_path, system_prompt_file=prompt_file)
    assert cfg.persona == "custom"
    assert cfg.system_prompt == "You are a strict robotics TA."


def test_custom_system_prompt_file_validation(tmp_path: Path) -> None:
    missing = tmp_path / "missing.txt"
    with pytest.raises(ConfigError, match="not found"):
        AppConfig.from_env({}, project_root=tmp_path, system_prompt_file=missing)

    empty = tmp_path / "empty.txt"
    empty.write_text("   \n", encoding="utf-8")
    with pytest.raises(ConfigError, match="empty"):
        AppConfig.from_env({}, project_root=tmp_path, system_prompt_file=empty)

    huge = tmp_path / "huge.txt"
    huge.write_text("x" * (MAX_SYSTEM_PROMPT_CHARS + 1), encoding="utf-8")
    with pytest.raises(ConfigError, match="exceeds"):
        AppConfig.from_env({}, project_root=tmp_path, system_prompt_file=huge)
