# Local GGUF Models Directory

Place one or more quantized `.gguf` model files in this directory. Binary model files (`*.gguf`) are git-ignored so multi-gigabyte weights are never committed to version control.

## Recommended Sizes for Offline CPU Laptops

| RAM Available | Model Size | Quantization | Approx. File Size |
|---------------|------------|--------------|-------------------|
| 8 GB | 1.5B – 3B | `Q4_K_M` | 1.0 – 2.2 GB |
| 16 GB | 7B – 8B | `Q4_K_M` | 4.5 – 5.2 GB |
| 32 GB+ | 14B | `Q4_K_M` | ~9.0 GB |

## Optional Integrity Checksum

To verify model integrity automatically before loading, place a companion `<model-name>.gguf.sha256` file alongside the `.gguf` file (containing the 64-character lowercase hex digest), or pass `--verify-sha256 <digest>` / `LOCAL_LLM_MODEL_SHA256`.
