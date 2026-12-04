"""Backwards-compatible CLI entry point invoked directly by Start_AI.bat and `python src/chat.py`."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from local_llm.cli import main  # noqa: E402
from local_llm.config import DEFAULT_SYSTEM_PROMPT as SYSTEM_PROMPT  # noqa: E402
from local_llm.context import (  # noqa: E402
    estimate_messages_tokens,
    prune_messages_to_fit,
)
from local_llm.model_loader import resolve_model_path as find_model_path  # noqa: E402

__all__ = [
    "SYSTEM_PROMPT",
    "estimate_messages_tokens",
    "find_model_path",
    "main",
    "prune_messages_to_fit",
]

if __name__ == "__main__":
    sys.exit(main())
