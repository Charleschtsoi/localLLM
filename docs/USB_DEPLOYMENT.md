# Offline USB Deployment Guide (Windows & Air-Gapped PCs)

This guide walks through staging **LocalLLM** onto a portable USB drive so it runs on restricted Windows machines with **no internet access and no administrator rights**.

---

## 1. Expected USB Folder Layout

```text
LocalLLM/
├── Start_AI.bat
├── requirements.txt
├── src/
│   ├── chat.py
│   └── local_llm/
├── models/
│   ├── qwen2.5-3b-instruct-q4_k_m.gguf
│   └── qwen2.5-3b-instruct-q4_k_m.gguf.sha256   (optional integrity check)
├── wheels/                                       (optional offline pip cache)
└── WinPython/
    └── python-3.10.x.amd64/
        └── python.exe
```

---

## 2. Prepare Portable WinPython

1. Download a **WinPython 64-bit** distribution (Python 3.10, 3.11, or 3.12 recommended).
2. Extract it into `WinPython\` inside the project folder so `WinPython\python-3.10.x.amd64\python.exe` (or `python-3.11.x.amd64\python.exe`, etc.) exists.
   - `Start_AI.bat` checks `WinPython\python-3.*.amd64\python.exe` first and falls back to a recursive search for `python.exe` under `WinPython\`.

---

## 3. Install `llama-cpp-python` (Two Options)

### Option A: Stage once on an online PC, then copy to USB

```bat
WinPython\python-3.10.x.amd64\python.exe -m pip install -r requirements.txt
```

Then copy the entire `LocalLLM\` folder onto the USB drive.

### Option B: Fully offline target installation via local wheels

1. On a staging PC with internet and matching Python version/architecture (e.g., `cp310-win_amd64`):

```bat
python -m pip download -r requirements.txt -d wheels
```

2. Copy `wheels\` into the USB project root.
3. On the restricted Windows machine, install strictly from local wheels:

```bat
WinPython\python-3.10.x.amd64\python.exe -m pip install --no-index --find-links wheels -r requirements.txt
```

> **Note on wheels**: `llama-cpp-python` wheels are compiled per Python ABI (`cp310`, `cp311`, `cp312`). Make sure your wheel ABI matches your WinPython executable version.

---

## 4. Add a Quantized GGUF Model (and Optional SHA-256)

1. Place one or more `.gguf` models inside `models\`.
2. *(Optional, recommended for air-gapped supply-chain verification)* Generate a companion `.sha256` sidecar file on the staging machine:

```powershell
(Get-FileHash .\models\your-model.gguf -Algorithm SHA256).Hash.ToLower() | Out-File -Encoding ascii .\models\your-model.gguf.sha256
```

When present, LocalLLM verifies the SHA-256 digest automatically before loading the model into memory.

---

## 5. Verify & Launch on Windows

Run a preflight check first to confirm WinPython, `llama-cpp-python`, and GGUF header validity:

```bat
Start_AI.bat --check
```

Then launch the interactive assistant by double-clicking **`Start_AI.bat`** (or passing CLI flags such as `Start_AI.bat --model qwen2.5-3b-instruct-q4_k_m.gguf --persona concise`).

What `Start_AI.bat` automatically sets:
- `PYTHONNOUSERSITE=1` — isolates portable WinPython from host user packages
- `PYTHONDONTWRITEBYTECODE=1` — avoids writing `.pyc` files to the USB drive
- `PYTHONUTF8=1` — ensures UTF-8 console & file handling on Windows
- Pauses on non-zero exit so error messages stay visible when double-clicked

---

## 6. Troubleshooting

### "Portable Python executable not found"
- Confirm `python.exe` exists under `WinPython\...`.
- Keep `Start_AI.bat` in the project root folder.

### "No .gguf model found" or "Invalid GGUF magic bytes"
- Place a valid `.gguf` file in `models\`.
- Run `Start_AI.bat --check` to inspect parsed GGUF header metadata and verify the file wasn't truncated during USB copy.

### `ImportError` for `llama_cpp`
- Confirm dependencies were installed into the **exact** portable `python.exe` printed by `Start_AI.bat`.
- Check that your wheel matches the WinPython version (`python.exe --version`).

### Slow inference or high RAM usage
- Use a smaller quantized model (e.g., 3B `Q4_K_M` ≈ 2 GB RAM for 8 GB laptops).
- Close background apps and tune runtime parameters before launching:

```bat
set LOCAL_LLM_CTX=2048
set LOCAL_LLM_MAX_NEW_TOKENS=384
set LOCAL_LLM_THREADS=4
Start_AI.bat
```
