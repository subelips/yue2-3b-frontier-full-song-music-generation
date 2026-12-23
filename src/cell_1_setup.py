# === Cell 1: Environment Setup & Dependency Installation ===
import os
import sys
import subprocess

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

print("=" * 60)
print("=== Kaggle T4 Environment Setup ===")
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

# Set to False to skip the cover transcription models and their dependencies.
ENABLE_COVER = True

# Install core dependencies (upgrade huggingface-hub & transformers to avoid is_offline_mode mismatch)
print("\nInstalling core dependencies...")
pkgs = [
    "huggingface-hub>=0.28.0",
    # Pinned, not floated. YuE2-3B's own config.json declares
    # "transformers_version": "4.57.6", and SheetSage2's remote modeling code is
    # written against the same API: newer releases dropped BartDecoder's
    # embed_tokens argument, which its decoder still passes. A floating
    # >=4.40.0 resolves to whatever the image happens to carry and breaks both.
    "transformers==4.57.6",
    "safetensors>=0.4.0",
    "tiktoken>=0.7.0",
    "soundfile>=0.12.0",
    "accelerate>=0.30.0",
    "gradio>=4.30.0",
    "pyngrok",
]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade"] + pkgs, check=True)

_tv = subprocess.run([sys.executable, "-c", "import transformers; print(transformers.__version__)"],
                     capture_output=True, text=True).stdout.strip()
print(f"Core dependencies installed. transformers=={_tv or 'unknown'}")
if "transformers" in sys.modules:
    # Pinning 4.57.6 is usually a downgrade, and a module already imported in
    # this kernel keeps the old version in memory no matter what pip just did.
    print("NOTE: transformers was already imported in this session. Restart the "
          "kernel (Run -> Restart session) before Cell 2 so the pin takes effect.")

# -----------------------------------------------------------------------------
# Cover support (optional): SheetSage2 transcribes a source song's melody into
# ABC and Qwen3-ASR lifts its lyrics, supplying the symbolic inputs that YuE2's
# ABC path already accepts.
#
# These pull librosa/numba, which drag on the scientific stack. Kaggle's numpy,
# scipy and numba are compiled against one another, so numpy must not move:
# a half-replaced numpy leaves its Python files and its compiled extension
# disagreeing, and every later import dies with something like
#   ImportError: cannot import name '_center' from 'numpy._core.umath'
# Hence a constraints file pinning the stack to what the image already ships,
# and no --upgrade. pip can still report success while leaving a broken tree,
# so the install is followed by an import probe in a clean subprocess.
# -----------------------------------------------------------------------------
# Cover needs two transcriptions, and they are installed and verified separately
# so one failure cannot take out the other.
#   Melody : SheetSage2, whose remote modeling code imports three small packages.
#   Lyrics : Whisper through transformers, which YuE2 already requires, so this
#            half installs nothing at all.
# Lyrics deliberately does NOT use qwen-asr: it pulls librosa, whose current
# release demands numpy>=2.1 and numba>=0.61 while this image ships 2.0.2 and
# 0.60.0. That resolution either fails outright or drags numpy out from under
# the compiled scipy/numba stack and breaks the whole environment.
COVER_MELODY_READY = False
COVER_LYRICS_READY = False

if ENABLE_COVER:
    print("\nInstalling cover transcription dependencies...")
    from importlib.metadata import version as _pkg_version, PackageNotFoundError

    pins = []
    for _name in ("numpy", "scipy", "numba", "llvmlite", "gradio"):
        try:
            pins.append(f"{_name}=={_pkg_version(_name)}")
        except PackageNotFoundError:
            pass
    constraints_path = "/tmp/yue2_cover_constraints.txt"
    with open(constraints_path, "w") as fh:
        fh.write("\n".join(pins))
    print(f"  Holding the existing stack at: {', '.join(pins) or '(nothing to pin)'}")

    def _pip_group(packages, probe_imports, label):
        """Install one group under the pins, then prove it actually imports."""
        if packages:
            run = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-c", constraints_path] + packages,
                capture_output=True, text=True,
            )
            if run.returncode != 0:
                # Print the conflict pip found, not just its closing line.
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

    # SheetSage2 imports these inside its remote modeling code.
    COVER_MELODY_READY = _pip_group(
        ["mir_eval>=0.8", "pretty_midi>=0.2.10", "mido>=1.3"],
        "mir_eval, pretty_midi, mido",
        "Melody transcription (SheetSage2)",
    )
    # Lyrics run on Whisper through transformers, which is already a hard
    # requirement of YuE2 itself, so there is nothing to install and nothing
    # that can conflict.
    COVER_LYRICS_READY = _pip_group([], "transformers", "Lyric transcription (Whisper)")

    # Whatever happened above, the core stack must still be intact.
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

# Download and install yue2_infer package from Hugging Face with --no-deps to protect environment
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

print("\nSetup complete! Run Cell 2 to launch the YuE2-3B Music Generator.")
