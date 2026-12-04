"""Safe GGUF model discovery, binary header verification, and optional SHA-256 checks."""

from __future__ import annotations

import hashlib
import hmac
import struct
from dataclasses import dataclass
from pathlib import Path

GGUF_MAGIC = b"GGUF"
SUPPORTED_GGUF_VERSIONS = (1, 2, 3)


class ModelLoadError(RuntimeError):
    """Raised when a model file cannot be found, fails GGUF header checks, or fails SHA-256."""


@dataclass(frozen=True)
class GgufMetadata:
    """Parsed header metadata for a validated GGUF model file."""

    path: Path
    size_bytes: int
    version: int
    tensor_count: int
    metadata_kv_count: int
    sha256: str | None = None

    @property
    def size_human(self) -> str:
        """Format model size in human-readable binary units."""
        size = float(self.size_bytes)
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if size < 1024.0 or unit == "TB":
                return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
            size /= 1024.0
        return f"{self.size_bytes} B"


def list_available_models(models_dir: Path) -> list[Path]:
    """Return all sorted .gguf files inside models_dir (empty if directory does not exist)."""
    if not models_dir.is_dir():
        return []
    return sorted(p for p in models_dir.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")


def resolve_model_path(models_dir: Path, model_spec: str | None = None) -> Path:
    """Resolve a target .gguf model safely, blocking relative path traversal outside models_dir."""
    resolved_dir = models_dir.resolve()

    if model_spec is None:
        if not resolved_dir.exists():
            raise ModelLoadError(f"Model folder not found: {resolved_dir}")
        candidates = list_available_models(resolved_dir)
        if not candidates:
            raise ModelLoadError(f"No .gguf model found in: {resolved_dir}")
        return candidates[0]

    spec = model_spec.strip()
    if not spec:
        raise ModelLoadError("Model path/name cannot be empty.")

    candidate = Path(spec)
    if candidate.is_absolute():
        target = candidate.resolve()
    else:
        target = (resolved_dir / candidate).resolve()
        if not target.is_relative_to(resolved_dir):
            raise ModelLoadError(f"Rejected model path escaping models directory: {model_spec!r}")

    if not target.exists():
        raise ModelLoadError(f"Model file not found: {target}")
    if not target.is_file():
        raise ModelLoadError(f"Model path is not a regular file: {target}")
    if target.suffix.lower() != ".gguf":
        raise ModelLoadError(
            f"Unsupported model extension {target.suffix!r} (expected '.gguf'): {target.name}"
        )
    return target


def inspect_gguf_header(path: Path) -> GgufMetadata:
    """Verify GGUF magic bytes and binary header version before handing file to llama.cpp."""
    if not path.is_file():
        raise ModelLoadError(f"Model file not found: {path}")
    if path.suffix.lower() != ".gguf":
        raise ModelLoadError(f"Expected a .gguf file, got: {path.name}")

    size_bytes = path.stat().st_size
    if size_bytes < 16:
        raise ModelLoadError(
            f"Model file is too small to be a valid GGUF binary ({size_bytes} bytes): {path.name}"
        )

    with path.open("rb") as handle:
        header_prefix = handle.read(8)
        magic = header_prefix[:4]
        if magic != GGUF_MAGIC:
            raise ModelLoadError(
                f"Invalid GGUF magic bytes in {path.name}: expected {GGUF_MAGIC!r}, got {magic!r}"
            )

        (version,) = struct.unpack("<I", header_prefix[4:8])
        if version not in SUPPORTED_GGUF_VERSIONS:
            raise ModelLoadError(
                f"Unsupported GGUF version {version} in {path.name} "
                f"(supported: {', '.join(map(str, SUPPORTED_GGUF_VERSIONS))})"
            )

        if version == 1:
            counts = handle.read(8)
            if len(counts) < 8:
                raise ModelLoadError(f"Truncated GGUF v1 header in {path.name}")
            tensor_count, metadata_kv_count = struct.unpack("<II", counts)
        else:
            counts = handle.read(16)
            if len(counts) < 16:
                raise ModelLoadError(f"Truncated GGUF v{version} header in {path.name}")
            tensor_count, metadata_kv_count = struct.unpack("<QQ", counts)

    return GgufMetadata(
        path=path,
        size_bytes=size_bytes,
        version=version,
        tensor_count=tensor_count,
        metadata_kv_count=metadata_kv_count,
    )


def compute_file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads (constant memory)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_sidecar_sha256(model_path: Path) -> str | None:
    """Read optional '<model>.gguf.sha256' sidecar file if present."""
    sidecar = Path(f"{model_path}.sha256")
    if not sidecar.is_file():
        return None
    content = sidecar.read_text(encoding="utf-8").strip()
    if not content:
        raise ModelLoadError(f"Empty checksum sidecar file: {sidecar.name}")
    # Support both bare digest and standard 'sha256sum' format ('<hex>  <filename>').
    token = content.split()[0].strip()
    if len(token) != 64 or any(c not in "0123456789abcdefABCDEF" for c in token):
        raise ModelLoadError(f"Malformed SHA-256 digest in sidecar file {sidecar.name}")
    return token.lower()


def verify_model_sha256(path: Path, expected_sha256: str) -> str:
    """Verify file SHA-256 digest in constant time; raise ModelLoadError on mismatch."""
    expected = expected_sha256.strip().lower()
    actual = compute_file_sha256(path)
    if not hmac.compare_digest(actual, expected):
        raise ModelLoadError(f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}")
    return actual


def validate_model(
    models_dir: Path,
    model_spec: str | None = None,
    *,
    expected_sha256: str | None = None,
) -> GgufMetadata:
    """Discover, header-verify, and optionally checksum-verify a GGUF model file."""
    model_path = resolve_model_path(models_dir, model_spec)
    metadata = inspect_gguf_header(model_path)

    target_sha = expected_sha256 or read_sidecar_sha256(model_path)
    verified_sha: str | None = None
    if target_sha is not None:
        verified_sha = verify_model_sha256(model_path, target_sha)

    return GgufMetadata(
        path=metadata.path,
        size_bytes=metadata.size_bytes,
        version=metadata.version,
        tensor_count=metadata.tensor_count,
        metadata_kv_count=metadata.metadata_kv_count,
        sha256=verified_sha,
    )
