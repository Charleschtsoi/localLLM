"""Unit tests for GGUF header verification, path safety, and SHA-256 checks."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest

from local_llm.model_loader import (
    GGUF_MAGIC,
    ModelLoadError,
    compute_file_sha256,
    inspect_gguf_header,
    list_available_models,
    resolve_model_path,
    validate_model,
)


def _write_fake_gguf(
    path: Path,
    *,
    version: int = 3,
    tensor_count: int = 128,
    metadata_kv_count: int = 24,
    extra_payload: bytes = b"\x00" * 64,
) -> Path:
    if version == 1:
        header = GGUF_MAGIC + struct.pack("<III", version, tensor_count, metadata_kv_count)
    else:
        header = GGUF_MAGIC + struct.pack("<IQQ", version, tensor_count, metadata_kv_count)
    path.write_bytes(header + extra_payload)
    return path


@pytest.mark.parametrize("version", [1, 2, 3])
def test_inspect_valid_gguf_versions(tmp_path: Path, version: int) -> None:
    model = _write_fake_gguf(
        tmp_path / f"sample-v{version}.gguf",
        version=version,
        tensor_count=42,
        metadata_kv_count=17,
    )
    meta = inspect_gguf_header(model)
    assert meta.path == model
    assert meta.version == version
    assert meta.tensor_count == 42
    assert meta.metadata_kv_count == 17
    assert meta.size_bytes == model.stat().st_size
    assert meta.size_human.endswith("B")


def test_inspect_rejects_bad_magic_and_truncated_files(tmp_path: Path) -> None:
    bad_magic = tmp_path / "fake.gguf"
    bad_magic.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    with pytest.raises(ModelLoadError, match="Invalid GGUF magic bytes"):
        inspect_gguf_header(bad_magic)

    tiny = tmp_path / "tiny.gguf"
    tiny.write_bytes(b"GGUF\x03\x00")
    with pytest.raises(ModelLoadError, match="too small"):
        inspect_gguf_header(tiny)

    truncated_v3 = tmp_path / "trunc.gguf"
    truncated_v3.write_bytes(GGUF_MAGIC + struct.pack("<I", 3) + b"\x00" * 8)
    with pytest.raises(ModelLoadError, match="Truncated GGUF v3"):
        inspect_gguf_header(truncated_v3)

    bad_ver = tmp_path / "future.gguf"
    bad_ver.write_bytes(GGUF_MAGIC + struct.pack("<IQQ", 99, 1, 1))
    with pytest.raises(ModelLoadError, match="Unsupported GGUF version 99"):
        inspect_gguf_header(bad_ver)


def test_resolve_model_path_discovery_and_traversal_guard(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    _write_fake_gguf(models_dir / "b-model.gguf")
    _write_fake_gguf(models_dir / "a-model.gguf")

    # Picks sorted first model when unspecified.
    assert resolve_model_path(models_dir).name == "a-model.gguf"
    assert [p.name for p in list_available_models(models_dir)] == [
        "a-model.gguf",
        "b-model.gguf",
    ]

    # Explicit relative filename inside models_dir works.
    assert resolve_model_path(models_dir, "b-model.gguf").name == "b-model.gguf"

    # Path traversal outside models_dir is rejected.
    outside = _write_fake_gguf(tmp_path / "escape.gguf")
    with pytest.raises(ModelLoadError, match="escaping models directory"):
        resolve_model_path(models_dir, "../escape.gguf")

    # Explicit absolute path to a .gguf file is permitted.
    assert resolve_model_path(models_dir, str(outside)) == outside.resolve()

    # Non-.gguf file is rejected.
    txt = models_dir / "notes.txt"
    txt.write_text("hello", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="Unsupported model extension"):
        resolve_model_path(models_dir, "notes.txt")


def test_sha256_verification_explicit_and_sidecar(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model = _write_fake_gguf(models_dir / "verified.gguf", extra_payload=b"weights-12345")
    expected = hashlib.sha256(model.read_bytes()).hexdigest()

    assert compute_file_sha256(model) == expected

    # Explicit digest match succeeds.
    meta = validate_model(models_dir, "verified.gguf", expected_sha256=expected)
    assert meta.sha256 == expected

    # Explicit digest mismatch fails.
    with pytest.raises(ModelLoadError, match="SHA-256 mismatch"):
        validate_model(models_dir, "verified.gguf", expected_sha256="0" * 64)

    # Sidecar sha256sum format auto-verifies.
    sidecar = Path(f"{model}.sha256")
    sidecar.write_text(f"{expected}  verified.gguf\n", encoding="utf-8")
    meta_sidecar = validate_model(models_dir, "verified.gguf")
    assert meta_sidecar.sha256 == expected

    # Corrupted sidecar raises ModelLoadError.
    sidecar.write_text("not-a-digest\n", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="Malformed SHA-256"):
        validate_model(models_dir, "verified.gguf")
