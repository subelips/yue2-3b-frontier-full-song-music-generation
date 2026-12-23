# === Cell 1: Environment Setup & Dependency Installation (FastAPI + Pinggy) ===
import os
import sys
import subprocess
import shutil

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

print("=" * 60)
print("=== Kaggle T4 Environment Setup (FastAPI + Pinggy) ===")
print("=" * 60)

# Check for Dual GPU (GPU T4 x2)
import torch

if not torch.cuda.is_available():
    print("WARNING: No GPU. Go to Settings -> Accelerator -> GPU T4 x2")
else:
    gpu_count = torch.cuda.device_count()
    print(f"CUDA Available: True | Detected GPUs: {gpu_count}")
    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"  [cuda:{i}] {props.name} | Total VRAM: {vram_gb:.2f} GB")
    if gpu_count < 2:
        print("NOTE: Optimal performance is achieved on GPU T4 x2 (Dual T4). Single GPU detected.")
    else:
        print("Hardware verified: Kaggle dual accelerator active (GPU T4 x2).")

# Ensure ssh client is available for Pinggy tunnel
if not shutil.which("ssh"):
    print("Installing openssh-client for Pinggy tunnel...")
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "openssh-client"], check=False)

# Notify Telegram that startup has begun (optional runtime env injected by CI)
_tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
_tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
if _tg_token and _tg_chat:
    try:
        import urllib.request, json
        payload = json.dumps({
            "chat_id": _tg_chat,
            "text": "⏳ *YuE2-3B* đang cài đặt thư viện trên Kaggle (`GPU T4 x2`)...",
            "parse_mode": "Markdown",
        }).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{_tg_token}/sendMessage",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as _e:
        print(f"Telegram notify note: {_e}")

# Set to False to skip the cover transcription models and their dependencies.
ENABLE_COVER = True

# Install core dependencies
print("\nInstalling core dependencies...")
pkgs = [
    "huggingface-hub>=0.28.0",
    # Pinned to match YuE2-3B config.json and SheetSage2 remote modeling code.
    "transformers==4.57.6",
    "safetensors>=0.4.0",
    "tiktoken>=0.7.0",
    "soundfile>=0.12.0",
    "accelerate>=0.30.0",
    "fastapi>=0.110.0",
    "uvicorn[standard]>=0.29.0",
    "python-multipart>=0.0.9",
    "requests>=2.31.0",
]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade"] + pkgs, check=True)

_tv = subprocess.run(
    [sys.executable, "-c", "import transformers; print(transformers.__version__)"],
    capture_output=True, text=True
).stdout.strip()
print(f"Core dependencies installed. transformers=={_tv or 'unknown'}")

# Cover transcription dependencies (SheetSage2 melody + Whisper lyrics)
COVER_MELODY_READY = False
COVER_LYRICS_READY = False

if ENABLE_COVER:
    print("\nInstalling cover transcription dependencies...")
    from importlib.metadata import version as _pkg_version, PackageNotFoundError

    pins = []
    for _name in ("numpy", "scipy", "numba", "llvmlite"):
        try:
            pins.append(f"{_name}=={_pkg_version(_name)}")
        except PackageNotFoundError:
            pass
    constraints_path = "/tmp/yue2_cover_constraints.txt"
    with open(constraints_path, "w") as fh:
        fh.write("\n".join(pins))
    print(f"  Holding the existing stack at: {', '.join(pins) or '(nothing to pin)'}")

    def _pip_group(packages, probe_imports, label):
        if packages:
            run = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-c", constraints_path] + packages,
                capture_output=True, text=True,
            )
            if run.returncode != 0:
                detail = (run.stderr or run.stdout or "").strip().splitlines()
                print(f"  {label}: pip failed.")
                for line in detail[-12:]:
                    print("     ", line)
                return False
        probe = subprocess.run(
            [sys.executable, "-c", f"import {probe_imports}"],
            capture_output=True, text=True,
        )
        if probe.returncode != 0:
            tail = (probe.stderr or "").strip().splitlines()
            print(f"  {label}: installed but will not import. {tail[-1] if tail else '(no detail)'}")
            return False
        print(f"  {label}: ready.")
        return True

    COVER_MELODY_READY = _pip_group(
        ["mir_eval>=0.8", "pretty_midi>=0.2.10", "mido>=1.3"],
        "mir_eval, pretty_midi, mido",
        "Melody transcription (SheetSage2)",
    )
    COVER_LYRICS_READY = _pip_group([], "transformers", "Lyric transcription (Whisper)")

    core_probe = subprocess.run(
        [sys.executable, "-c", "import numpy, scipy, transformers"],
        capture_output=True, text=True,
    )
    if core_probe.returncode != 0:
        print("  Core scientific stack was disturbed; restoring the pinned versions...")
        if pins:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                            "--force-reinstall", "--no-deps"] + pins)
        COVER_MELODY_READY = COVER_LYRICS_READY = False

    if COVER_MELODY_READY and COVER_LYRICS_READY:
        print("Cover support: melody and lyrics.")
    elif COVER_MELODY_READY:
        print("Cover support: melody only. Paste the lyrics yourself in the Lyrics box.")
    else:
        print("Cover support is OFF. Text-to-song is unaffected.")
else:
    print("\nENABLE_COVER is False; skipping the cover transcription models.")

# Download and install yue2_infer package from Hugging Face with --no-deps
print("Downloading yue2_infer package from m-a-p/YuE2-3B...")
try:
    from huggingface_hub import hf_hub_download
    whl_path = hf_hub_download(repo_id="m-a-p/YuE2-3B", filename="yue2_infer-0.1.5-py3-none-any.whl")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", whl_path], check=True)
    print("yue2_infer installed successfully.")
except Exception as e:
    print(f"HuggingFace wheel download fallback: {e}")
    whl_url = "https://huggingface.co/m-a-p/YuE2-3B/resolve/main/yue2_infer-0.1.5-py3-none-any.whl"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", whl_url], check=True)
    print("yue2_infer installed via direct URL.")

print("\nSetup complete! Run Cell 2 to launch the YuE2-3B FastAPI + Pinggy Web UI.")
