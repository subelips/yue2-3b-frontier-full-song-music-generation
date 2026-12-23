# === Cell 2: Runtime Engine, Model Load & FastAPI + Pinggy Web UI ===
# -----------------------------------------------------------------------------
# 0. Defensive Compatibility Shim for huggingface_hub & transformers
# -----------------------------------------------------------------------------
import huggingface_hub
if not hasattr(huggingface_hub, "is_offline_mode"):
    try:
        from huggingface_hub.constants import HF_HUB_OFFLINE
        huggingface_hub.is_offline_mode = lambda: bool(HF_HUB_OFFLINE)
    except Exception:
        huggingface_hub.is_offline_mode = lambda: False

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# Lightweight shim replacing gradio.Error / gradio.Progress for FastAPI mode
class _GrShim:
    class Error(RuntimeError):
        pass

    class Progress:
        def __init__(self, track_tqdm=False):
            pass

        def __call__(self, frac, desc=""):
            if _PROGRESS_HOOK is not None:
                try:
                    _PROGRESS_HOOK(float(frac), str(desc))
                except Exception:
                    pass

_PROGRESS_HOOK = None
gr = _GrShim()
import soundfile as sf

print("Initializing YuE2-3B engine: MoT on cuda:0 (CUDA graphs), VAE on cuda:1...")

# Hardware Acceleration Flags for Turing SM 7.5 (GPU T4 x2)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
torch.set_float32_matmul_precision("medium")

# -----------------------------------------------------------------------------
# 1. Programmatic Runtime Patching for Active Dual-GPU Sharding (GPU T4 x2)
# -----------------------------------------------------------------------------
import yue2.pipeline as ypipe
import yue2.nar as ynar
import yue2.cuda_graph as ycgraph
import yue2.sampling as ysampling
import yue2.modeling_yue2 as ymodel
import yue2.protocol as yproto
import yue2.progress as yprogress
# Defensive tqdm & Gradio monkeypatch protection
import tqdm.std
import tqdm.notebook
tqdm.std.tqdm._progress = None
if hasattr(tqdm.notebook, "tqdm_notebook"):
    tqdm.notebook.tqdm_notebook._progress = None
if hasattr(tqdm.notebook, "tqdm"):
    tqdm.notebook.tqdm._progress = None
try:
    from tqdm.auto import tqdm
    tqdm._progress = None
except Exception:
    from tqdm import tqdm
    tqdm._progress = None

# Protect against gradio close_tqdm AttributeError
try:
    import gradio.helpers
    orig_close_tqdm = getattr(gradio.helpers, "close_tqdm", None)
    if orig_close_tqdm is not None:
        def safe_close_tqdm(self, *args, **kwargs):
            if not hasattr(self, "_progress"):
                self._progress = None
            try:
                return orig_close_tqdm(self, *args, **kwargs)
            except Exception:
                pass
        gradio.helpers.close_tqdm = safe_close_tqdm
except Exception:
    pass

# Patch 0: Clean in-place tqdm progress bar replacing 5-second polling text dumps
class TqdmStage:
    def __init__(self, owner, label, total=None, unit=None):
        self._owner = owner
        self.label = str(label)
        self.unit = str(unit) if unit else "it"
        self.total = int(total) if total is not None else None
        self.completed = 0
        self._finished = False
        self._pbar = None

    def __enter__(self):
        self._pbar = tqdm(
            total=self.total,
            desc=self.label,
            unit=self.unit,
            dynamic_ncols=True,
            leave=True,
        )
        self._pbar._progress = None
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.finish(status="failed" if exc_type else "completed")
        return False

    def update(self, completed, total=None):
        if self._finished:
            return
        if total is not None and self._pbar is not None:
            self.total = int(total)
            self._pbar.total = int(total)
        delta = int(completed) - self.completed
        if delta > 0 and self._pbar is not None:
            self._pbar.update(delta)
        self.completed = int(completed)

    def set_total(self, total):
        if self._pbar is not None and total is not None:
            self.total = int(total)
            self._pbar.total = int(total)
            self._pbar.refresh()

    def advance(self, count=1):
        self.update(self.completed + int(count))

    def token(self, phase, token):
        self.advance(1)

    def finish(self, status="completed"):
        if not self._finished:
            self._finished = True
            if self._pbar is not None:
                try:
                    self._pbar._progress = None
                    self._pbar.close()
                except Exception:
                    pass

class TqdmProgress:
    def __init__(self, enabled=True, stream=None, refresh_interval=0.25):
        self.enabled = bool(enabled)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def stage(self, label, total=None, unit=None):
        return TqdmStage(self, label, total=total, unit=unit)

    def close(self, status="completed"):
        pass

    def complete(self, audio_seconds, elapsed, *, truncated=False):
        status = "Finished" if truncated else "Completed"
        print(f"\n[YuE2] {status}: {audio_seconds:.1f}s audio in {elapsed:.1f}s\n")

yprogress.Progress = TqdmProgress
yprogress._Stage = TqdmStage
ypipe.Progress = TqdmProgress

# Patch 0b: Allow both midpoint and euler ODE methods in GenerationConfig
orig_config_post_init = yproto.GenerationConfig.__post_init__

def patched_config_post_init(self):
    if self.context != yproto.CONTEXT or self.ode_method not in {"midpoint", "euler"} or type(self.ode_steps) is not int or self.ode_steps < 1:
        raise ValueError("Require context=24576, positive integer steps, and ode_method in {'midpoint', 'euler'}")

yproto.GenerationConfig.__post_init__ = patched_config_post_init

# -----------------------------------------------------------------------------
# Device plan, from the checkpoint config
# -----------------------------------------------------------------------------
#   MoT weights   : 3.63B params x 2 bytes (FP16)             = 7.26 GB
#   AR KV cache   : 28 layers x 2 x 8 kv-heads x 128 dim x 2  = 112 KB / token
#                   -> 1.15 GB even at the 10k-token maximum
#   NAR prefix KV : same 112 KB / token                       -> ~1.2 GB worst case
#   Peak on cuda:0 stays near 10 GB of the ~14.5 GB usable on one T4.
#
# The whole MoT fits on a single T4, so it is kept intact on cuda:0 and cuda:1
# is handed entirely to the 48 kHz VAE. Keeping the model on one device is what
# allows the CUDA-graph AR decoder to be used at all: a model split across two
# cards cannot be captured, which would force backend="torch-eager", and in
# yue2/pipeline.py that flag is exactly what disables the graph decoder:
#     use_cuda_graph=self.backend != "torch-eager"
# -----------------------------------------------------------------------------

# Patch 1: Pipeline init - bypass the BF16 gatekeeper, load FP16, pick devices
def patched_pipeline_init(self, model_dir, vae_dir, *, device="auto", memory_budget_gib=14,
                          backend="torch", generation_config=None, verify_hashes=False,
                          vae_core_frames=512, quantization="none", offload_ar=False, progress=True):
    self.progress = progress
    self.backend = backend
    self.quantization = quantization
    self.model_dir, self.vae_dir = Path(model_dir), Path(vae_dir)
    self.offload_ar = offload_ar
    self.vae_core_frames = vae_core_frames

    self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    self.vae_device = torch.device("cuda:1") if torch.cuda.device_count() >= 2 else self.device

    self.memory_budget_gib = float(memory_budget_gib)
    self.generation_config = generation_config or yproto.GenerationConfig()
    self.tokenizer = ypipe.YuE2TextTokenizer(self.model_dir / "qwen.tiktoken")

    # Reduced-precision FP16 accumulation is a free win on Turing; upstream only
    # disables it to keep BF16 runs bit-exact on Ampere.
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    # cudnn.benchmark must stay off. The transformer has no convolutions, so it
    # has nothing to tune there, while the VAE decoder is ~40 conv layers fed
    # tiles of three different lengths (the first has no left halo, the last is
    # a remainder). Benchmark mode re-runs its exhaustive algorithm search on
    # every unseen shape, which costs far more than the kernels it picks save.
    torch.backends.cudnn.benchmark = False

    with self._status("Verifying model files"):
        self.weights = {
            "mot": ypipe.model_identity(self.model_dir, verify_hashes),
            "vae": ypipe.model_identity(self.vae_dir, verify_hashes),
        }
    self.runtime_sha256 = "patched_kaggle_t4x2"
    self._model, self._vae = None, None
    self.load_timing = {}

ypipe.YuE2Pipeline.__init__ = patched_pipeline_init

# Patch 2: Load the MoT whole, in FP16, on cuda:0
def patched_load_model(self, for_nar=False):
    loading = self._model is None or next(self._model.parameters()).device != self.device
    with self._status(f"Loading YuE2-3B (FP16) on {self.device}") if loading else ypipe.nullcontext():
        if self._model is None:
            start = time.perf_counter()
            from yue2.modeling_yue2 import YuE2ForCausalLM
            self._model = YuE2ForCausalLM.from_pretrained(
                self.model_dir,
                local_files_only=True,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
            ).eval()
            self.load_timing["mot_load_seconds"] = time.perf_counter() - start
        # decode() parks the MoT on the CPU when a single GPU has to serve both
        # the transformer and the VAE, so always confirm placement here.
        if next(self._model.parameters()).device != self.device:
            self._model.to(self.device)
            if torch.cuda.is_available():
                resident = torch.cuda.memory_allocated(self.device) / 2 ** 30
                print(f"MoT resident on {self.device}: {resident:.2f} GB "
                      f"| VAE device: {self.vae_device}")
    return self._model

ypipe.YuE2Pipeline._load_model = patched_load_model

# Runtime AR switches, read by patched_graphar_init below and set from the UI.
AR_OPTIONS = {"fuse_projections": False}

# Patch 3: Make the CUDA-graph AR decoder safe on Turing.
# GraphAR probes for Ampere variable-length FlashAttention and would select it
# on a T4, where that kernel does not exist. Pin plain SDPA below SM 8.0.
_orig_graphar_init = ycgraph.GraphAR.__init__

def patched_graphar_init(self, model, prefixes, max_tokens, *, capture=True,
                         attention_backend="auto", fuse_projections=False):
    if attention_backend == "auto" and torch.cuda.is_available():
        if torch.cuda.get_device_capability(0)[0] < 8:
            attention_backend = "sdpa"
    # Fusing q/k/v into one GEMM and gate/up into another cuts seven matmuls per
    # layer down to five and gives cuBLAS wider, better-shaped work at batch 1.
    # It duplicates those weights (~1.9 GB) and routes through a less-travelled
    # branch of the library, so it stays opt-in from the UI and additionally
    # requires the card to have room to spare.
    if not fuse_projections and AR_OPTIONS.get("fuse_projections") and torch.cuda.is_available():
        try:
            free_bytes = torch.cuda.mem_get_info(model.model.embed_tokens.weight.device.index or 0)[0]
            fuse_projections = free_bytes > 4 * 2 ** 30
        except Exception:
            fuse_projections = False
    _orig_graphar_init(self, model, prefixes, max_tokens, capture=capture,
                       attention_backend=attention_backend,
                       fuse_projections=fuse_projections)
    print(f"[YuE2] AR decoder: attention={self.attention_backend}, "
          f"fused_projections={bool(self.fused_weights)}, "
          f"capture={'on' if capture else 'off'}, capacity={self.capacity}")

ycgraph.GraphAR.__init__ = patched_graphar_init

# Patch 3b: If graph capture is refused, drop to eager decode on the same GPU
# rather than failing the request. step() already falls back to _decode() when
# self.graph is None, so restoring the starting positions is all that is needed.
_orig_graphar_capture = ycgraph.GraphAR._capture

def patched_graphar_capture(self):
    try:
        _orig_graphar_capture(self)
    except Exception as exc:
        print(f"[YuE2] CUDA graph capture unavailable ({exc}); falling back to eager decode.")
        self.graph = None
        self.output = None
        self.positions.copy_(self.initial_positions)

ycgraph.GraphAR._capture = patched_graphar_capture

# Patch 4: Length-aware attention tiling for the NAR flow-matching pass.
# T4 has no FlashAttention, so SDPA can materialize the full [heads, Q, K] score
# matrix. A fixed 1536-token tile is fine for a 1-minute song but allocates
# almost 1 GB for a 6-minute one. Size the tile from the actual key length so
# the score tile stays near 384 MB whatever the song length.
_SCORE_TILE_BYTES = 384 * 2 ** 20

def patched_cached_nar_attention(self, q, k, v, causal=False):
    chunk = getattr(self, "query_chunk_size", None)
    if not chunk:
        per_query = max(1, len(k) * q.shape[1] * 2)
        chunk = max(256, min(len(q), _SCORE_TILE_BYTES // per_query))
    return ynar.attention(q, k, v, causal=causal, backend=self.backend, query_chunk_size=int(chunk))

ynar.CachedNAR._attention = patched_cached_nar_attention

# Patch 5: Euler / midpoint ODE solver with an FP32 integration accumulator.
# Euler evaluates the velocity field once per step instead of twice, halving
# synthesis time. FP32 state keeps the integration stable while the velocity
# itself is still evaluated in the model's FP16.
@torch.inference_mode()
def patched_solve(self, steps=16, method="euler", cancelled=None, on_progress=None):
    state = self.chunk.noise.to(device=self.device, dtype=torch.float32)
    dt = 1.0 / steps
    for step in range(steps):
        if cancelled is not None and cancelled():
            raise InterruptedError("Cancelled during acoustic flow matching")
        t = 1.0 - step * dt
        raw = torch.logit(torch.tensor(t, dtype=torch.float64, device="cpu")).clamp(-20, 20).item()
        first = self.velocity(state.to(dtype=self.dtype), raw).to(dtype=torch.float32)

        if method == "euler":
            state = state - first * dt
        else:
            mid = state - first * (dt / 2.0)
            if cancelled is not None and cancelled():
                raise InterruptedError("Cancelled during acoustic flow matching")
            raw_mid = torch.logit(torch.tensor(t - dt / 2.0, dtype=torch.float64, device="cpu")).clamp(-20, 20).item()
            second = self.velocity(mid.to(dtype=self.dtype), raw_mid).to(dtype=torch.float32)
            state = state - second * dt

        if on_progress is not None:
            on_progress(step + 1, int(steps))

    result = state.float().cpu()
    if not torch.isfinite(result).all():
        print("Notice: Latents contained numerical edge values; applying finite clamp.")
        result = torch.nan_to_num(result, nan=0.0, posinf=1.0, neginf=-1.0)
    return result

ynar.CachedNAR.solve = patched_solve

# Patch 5b: synthesize dispatcher carrying the chosen ODE method and step count
@torch.inference_mode()
def patched_synthesize(model, prefix, codec, seed, steps=16, method="euler",
                       context=yproto.CONTEXT, attention="sdpa", offload_ar=False,
                       cancelled=None, query_chunk_size=None, on_progress=None):
    chunks = ynar.song_chunks(prefix, codec, seed, context)
    output = []
    for chunk_index, chunk in enumerate(chunks):
        if cancelled is not None and cancelled():
            raise InterruptedError("Cancelled before acoustic prefill")
        engine = ynar.CachedNAR(model, chunk, attention, query_chunk_size)
        try:
            progress = None
            if on_progress is not None:
                def progress(completed, total, _index=chunk_index, _count=len(chunks)):
                    on_progress(_index * total + completed, total * _count)
            output.append(engine.solve(steps, method=method, cancelled=cancelled, on_progress=progress))
        finally:
            engine.close()
        del engine
    return torch.cat(output, dim=0)

ynar.synthesize = patched_synthesize

# Patch 5c: pipeline hook passing the configured ode_steps / ode_method through.
# query_chunk_size stays None so Patch 4 can size the tile from the song length.
@torch.inference_mode()
def patched_pipeline_synthesize(self, semantic, *, cancelled=None):
    model = self._load_model(for_nar=True)
    steps = getattr(self.generation_config, "ode_steps", 16)
    method = getattr(self.generation_config, "ode_method", "euler")
    with self._status("Synthesizing audio", total=steps, unit="steps") as status:
        report = (lambda completed, total: status.update(completed, total=total)) if self.progress else None
        result = ynar.synthesize(model, semantic.plan.prefix, semantic.tokens,
                                 semantic.plan.request.seed, steps=steps,
                                 method=method, context=self.generation_config.context,
                                 offload_ar=False, cancelled=cancelled,
                                 query_chunk_size=None, on_progress=report)
        return result.detach().float().cpu().numpy()

ypipe.YuE2Pipeline.synthesize = patched_pipeline_synthesize

# Patch 6: Tiled 48 kHz VAE decode on the dedicated VAE GPU.
# The latent stays on the CPU on purpose. decode_tiled() slices it and calls
# decode(), which moves each tile to the GPU itself; handing it a latent that is
# already resident on the GPU keeps the whole song plus every intermediate alive
# at once and pushes the transposed convolutions into cuDNN's slow fallback
# (a measured 163s for a single chunk, against ~0.7s per 512-frame tile).
def patched_decode(self, latents, *, full=False, vae=None):
    from yue2.modeling_vae import YuE2VAE
    vae_device = getattr(self, "vae_device", self.device)

    # Only when one GPU has to serve both models does the MoT need to step aside.
    if vae_device == self.device and self._model is not None:
        self._model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with self._status(f"Loading 48 kHz Oobleck VAE decoder on {vae_device}"):
        if self._vae is None:
            self._vae = YuE2VAE.from_pretrained(
                self.vae_dir, decoder_only=True, device="cpu", local_files_only=True
            )
        model = self._vae.to(vae_device)

    z = torch.as_tensor(latents, dtype=torch.float32)
    if z.ndim == 2 and z.shape[1] == 64:
        z = z.T.unsqueeze(0)
    if z.ndim != 3 or z.shape[0] != 1 or z.shape[1] != 64:
        raise ValueError("Expected latents [T,64] or [1,64,T]")
    try:
        core_frames = getattr(self, "vae_core_frames", 512) or 512
        tiles = (z.shape[-1] + core_frames - 1) // core_frames
        with self._status("Decoding 48 kHz stereo audio", total=tiles, unit="chunks") as status:
            report = (lambda completed, total: status.update(completed, total=total)) if self.progress else None
            with torch.inference_mode():
                audio = model.decode_tiled(
                    z,
                    core_frames=core_frames,
                    halo_frames=16,
                    output_device="cpu",
                    on_progress=report
                )
            if not torch.isfinite(audio).all():
                audio = torch.nan_to_num(audio, nan=0.0)
            return audio[0].float().clamp(-1, 1).T.contiguous().numpy()
    finally:
        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

ypipe.YuE2Pipeline.decode = patched_decode

print("All Turing T4 runtime patches applied successfully.")

# -----------------------------------------------------------------------------
# 2. Pipeline Initialization
# -----------------------------------------------------------------------------
# backend="torch" (not "torch-eager") is what enables the CUDA-graph AR decoder
# in yue2/pipeline.py::_generate. Patch 3 keeps that path safe on Turing.
print("\nInitializing YuE2 Pipeline from Hugging Face Hub (m-a-p/YuE2-3B)...")
try:
    pipe = ypipe.YuE2Pipeline.from_pretrained(
        "m-a-p/YuE2-3B",
        vae="m-a-p/YuE2-Vae",
        backend="torch",
        offload_ar=False,
        progress=True
    )
    print("YuE2-3B Pipeline initialized: MoT on cuda:0 (CUDA graphs on), "
          f"VAE on {pipe.vae_device}.")
except Exception as e:
    print(f"Pipeline initialization error: {e}")
    raise e

# -----------------------------------------------------------------------------
# 3. Preset Library & Examples
# -----------------------------------------------------------------------------
PRESETS = {
    "Cyber Metal (High-Energy Heavy Metal)": {
        "style": "Cyber Metal, high-energy heavy metal, aggressive electric guitar distortion, driving double-bass drums, soaring passionate male rock vocal, 140 BPM, high production value",
        "lyrics": """[Verse 1]
Circuits fire in the deep neon light
Mechanical shadows claim the dark night
Steel and thunder tearing through the code
A digital heart on an endless road

[Chorus]
Unchain the voltage, hear the engine roar
Breaking the limits forevermore
In the chrome storm, we reignite the fire
Pushing the frequency higher and higher!

[Guitar Solo]

[Outro]
Fading into the neon glow
Only the echoes remain below"""
    },
    "Tonight Awake (Funk / Nu-Disco)": {
        "style": "Mandarin funk, nu-disco, infectious slap bass, lush Rhodes piano, crisp rhythm guitar, silky smooth vocal, modern dance groove, 118 BPM",
        "lyrics": """[Verse 1]
夜色降临 街灯渐次亮起
微风带走白日的喧嚣气息
随着节奏 迈开随性的步履
今晚的旋律 只属于我和你

[Chorus]
今晚不眠 尽情沉醉在光影之间
跳动的节拍 跨越所有的界线
举起酒杯 庆祝这未完的诗篇
让音乐伴随 直到破晓的黎明前

[Outro]
直到破晓的黎明前"""
    },
    "Passion (Modern English Rock)": {
        "style": "Modern English rock, emotive male lead vocal, melodic overdrive guitars, punchy drums, atmospheric reverb, uplifting anthem, 125 BPM",
        "lyrics": """[Verse 1]
Standing on the edge of tomorrow's dream
Nothing is as quiet as it used to seem
We carried our hopes through the pouring rain
Turning the struggle right into gain

[Chorus]
This is our passion, this is our time
Reaching the summit, starting the climb
Voices echoing out in the clear
Everything we fought for is finally here!

[Outro]
Finally here...
Yeah, we are here."""
    },
    "Auld Lang Syne (Jazz-Funk Cover)": {
        "style": "Jazz-funk, warm lead vocal, Rhodes piano, electric bass, tight brass section, brushed drums, sophisticated harmony",
        "lyrics": """[Verse]
Should old acquaintance be forgot
And never brought to mind?
Should old acquaintance be forgot
And days of auld lang syne?

[Chorus]
For auld lang syne, my dear
For auld lang syne
We will take a cup of kindness yet
For days of auld lang syne!"""
    },
    "Cinematic Epic Orchestral (Symphonic Film Score)": {
        "style": "Cinematic epic orchestral, grand choir, thundering taiko drums, sweeping string section, French horns, heroic brass, Hans Zimmer style, dramatic climax",
        "lyrics": """[Verse]
Across the valleys of forgotten kings
The wind carries what the dawn light brings
Armies gather where the shadows grow
Steel reflecting the morning glow

[Chorus]
Rise for the honor, stand for the land
United together, side by side we stand
From the ashes of the battleground
A new horizon will be found!"""
    }
}

# -----------------------------------------------------------------------------
# 4. Music Generation Engine Function
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Cover support: turning a source song into symbolic inputs
# -----------------------------------------------------------------------------
# YuE2 accepts no audio anywhere in its API, so a "cover" is produced by
# transcribing the source into the two symbolic inputs it does accept:
#   SheetSage2   -> the melody, as an ABC score   (0.21 GB)
#   Whisper      -> the lyrics, as text           (1.6 GB, via transformers)
# Generation is then the ordinary abc= path: pipe.plan(abc=<score>, cot="melody")
# with your own style prompt, which is what makes it a cover rather than a copy.
#
# Each loads lazily and independently onto cuda:1, which holds only the VAE and
# has room to spare, and stays resident so a second analysis is instant. The
# melody half is the one a cover needs; lyrics can always be typed by hand.
COVER_MODELS = {"sheetsage": None, "asr": None}

COVER_LANGUAGES = ["Auto-detect", "en", "zh", "ja", "ko", "es", "fr", "de", "ru", "it", "pt"]

# m-a-p/SheetSage2 main as of this notebook. Set to None to track main instead.
SHEETSAGE2_REVISION = "eab522a8168e8b8b8c4856bf8609cd86198f01fe"


def _analysis_device():
    if not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda:1") if torch.cuda.device_count() >= 2 else torch.device("cuda:0")


def load_melody_transcriber():
    """SheetSage2. Its remote modeling code imports mir_eval and pretty_midi."""
    if COVER_MODELS["sheetsage"] is None:
        from transformers import AutoModel
        device = _analysis_device()
        print(f"[Cover] Loading SheetSage2 melody transcriber on {device}...")
        # Pinned revision: this repo ships executable remote code, so pin what
        # runs rather than tracking main. Update deliberately, not silently.
        COVER_MODELS["sheetsage"] = AutoModel.from_pretrained(
            "m-a-p/SheetSage2",
            trust_remote_code=True,
            revision=SHEETSAGE2_REVISION,
        ).eval().to(device)
    return COVER_MODELS["sheetsage"]


def load_lyric_transcriber():
    """Whisper via transformers, in FP16: Turing has no native bfloat16.

    large-v3-turbo is ~1.6 GB in FP16 and strongly multilingual, which suits
    song lyrics. transformers is already required by YuE2, so this adds no
    dependency that could conflict with the image's numpy/numba stack.
    """
    if COVER_MODELS["asr"] is None:
        from transformers import pipeline
        device = _analysis_device()
        print(f"[Cover] Loading Whisper large-v3-turbo on {device}...")
        COVER_MODELS["asr"] = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-large-v3-turbo",
            torch_dtype=torch.float16,
            device=device,
            chunk_length_s=30,
        )
    return COVER_MODELS["asr"]


def _load_audio_16k(path):
    """Read any soundfile-readable audio as mono 16 kHz float32.

    Doing this here avoids librosa entirely, and avoids handing the pipeline a
    path (which would route it through an ffmpeg subprocess instead).
    """
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    return mono


def analyze_cover_source(audio_path, language, current_lyrics):
    """Transcribe an uploaded song into a melody-only ABC score plus its lyrics.

    The melody is what a cover actually needs, so a lyric failure is reported
    rather than raised: the existing lyrics are kept and you can type your own.
    """
    if not audio_path:
        raise gr.Error("Upload a source song first.")

    # --- Melody: required ---
    try:
        sheetsage = load_melody_transcriber()
        # melody_only keeps the vocal and instrumental lines but drops chords,
        # which is the form YuE2's planner expects as an external score.
        result = sheetsage.transcribe(audio_path, melody_only=True)
        abc_score = (result or {}).get("abc")
    except ImportError as exc:
        raise gr.Error(
            "Melody transcription is not installed. See Cell 1's output: it reports "
            f"each half of cover support separately. ({exc})"
        ) from exc
    except Exception as exc:
        raise gr.Error(f"Melody transcription failed: {exc}") from exc

    if not abc_score:
        raise gr.Error("SheetSage2 produced no melody for this audio. "
                       "Try a cleaner recording or a longer excerpt.")

    # --- Lyrics: optional ---
    transcript = None
    lyric_note = ""
    try:
        asr = load_lyric_transcriber()
        generate_kwargs = {} if language == "Auto-detect" else {"language": language}
        try:
            audio_input = _load_audio_16k(audio_path)
        except Exception:
            # soundfile cannot read every container; let the pipeline try ffmpeg.
            audio_input = str(audio_path)
        asr_result = asr(audio_input, generate_kwargs=generate_kwargs)
        transcript = (asr_result.get("text") or "").strip()
        if not transcript:
            lyric_note = " No lyrics were detected, so the Lyrics box is unchanged."
    except ImportError:
        lyric_note = (" Lyric transcription is not installed, so the Lyrics box is "
                      "unchanged: type or paste the words yourself.")
    except Exception as exc:
        lyric_note = f" Lyric transcription failed ({exc}); the Lyrics box is unchanged."

    lyrics_out = transcript if transcript else (current_lyrics or "")
    status = ("Melody extracted." + lyric_note +
              " Add section tags such as [Verse] and [Chorus] to the lyrics, write the "
              "style you want the cover to take, then Generate.")
    # Planning must be on for an external score to attach to.
    return abc_score, lyrics_out, "melody", status


# Latent frames run at 48000 / 1920 = 25 frames per second, so the token budget
# maps directly onto audio seconds: 1500 tokens is a full minute, not 30-45s.
FRAMES_PER_SECOND = 48000 // 1920

# Short display text: the long "(~1 min, 1500 tokens)" form overflowed the
# dropdown in a narrow column and collided with the caret glyph.
DURATION_CHOICES = [
    ("Quick Preview - 1 min", 1500),
    ("Standard Song - 2 min", 3000),
    ("Full Song - 3 min", 4500),
    ("Maximum - 6 min", 9000),
]
DURATION_MAP = dict(DURATION_CHOICES)
DEFAULT_DURATION = DURATION_CHOICES[0][1]

# Gradio cannot interrupt a running Python callback, so the Stop button sets a
# flag that the pipeline polls between steps via its `cancelled` hook.
CANCEL = {"stop": False}


def request_stop():
    CANCEL["stop"] = True
    return "Stop requested. Generation aborts at the next step boundary."


def _cancelled():
    return CANCEL["stop"]


def generate_music(style, lyrics, cot_mode, duration_target, abc_score, seed, ode_steps, ode_method, cfg_scale, fuse_projections=False, score_only=False, progress=gr.Progress(track_tqdm=False)):
    output_dir = Path("outputs/yue2_kaggle")
    output_dir.mkdir(parents=True, exist_ok=True)
    CANCEL["stop"] = False
    AR_OPTIONS["fuse_projections"] = bool(fuse_projections)

    # SongRequest requires 0 <= seed < 2**63; -1 means "surprise me" and any
    # other negative value would otherwise raise deep inside the pipeline.
    if seed is None or int(seed) == -1:
        current_seed = int(np.random.randint(0, 2 ** 31 - 1))
    else:
        current_seed = abs(int(seed)) % (2 ** 31 - 1)

    cleaned_style = style.strip()
    cleaned_lyrics = lyrics.strip()
    cleaned_abc = abc_score.strip() if abc_score and abc_score.strip() else None

    if not cleaned_style:
        raise gr.Error("Please enter a style or genre prompt.")
    if not cleaned_lyrics:
        raise gr.Error("Please provide song lyrics with section tags (e.g. [Verse], [Chorus]).")

    # An external ABC score is only meaningful when a planning stage exists;
    # upstream rejects the pairing outright, so promote 'off' to 'melody'.
    notes = []
    if cleaned_abc and cot_mode == "off":
        cot_mode = "melody"
        notes.append("Custom ABC score supplied, so planning mode was switched from 'off' to 'melody'.")
    # "Score only" needs a planning stage to stop after; 'off' produces no score.
    if score_only and cot_mode == "off":
        cot_mode = "melody"
        notes.append("Score only requires a planning stage, so the mode was switched from 'off' to 'melody score'.")

    if isinstance(duration_target, str):
        target_max_tokens = DURATION_MAP.get(duration_target, 3000)
    else:
        target_max_tokens = int(duration_target or 3000)
    method_clean = "euler" if "euler" in str(ode_method).lower() else "midpoint"

    start_time = time.perf_counter()
    status_msg = (f"YuE2-3B on {pipe.device} (CUDA graphs) | Seed {current_seed} | "
                  f"CoT {cot_mode} | {method_clean.title()} x {int(ode_steps)}\n")
    for note in notes:
        status_msg += f"Note: {note}\n"

    try:
        with torch.inference_mode():
            import dataclasses
            pipe.generation_config = dataclasses.replace(
                pipe.generation_config,
                ode_steps=int(ode_steps),
                ode_method=method_clean
            )

            # Cap the planner in every mode. Left uncapped, 'melody' inherits the
            # 4096-token upstream default and has been observed running away to
            # ~3800 tokens, which then bloats the prefix the semantic stage must
            # attend over and drags its throughput down with it.
            abc_sampling_kwargs = {"max_tokens": 1200 if cot_mode == "full" else 800}

            print(f"\n[YuE2] Step 1/4: Symbolic score plan (CoT: {cot_mode})...")
            progress(0.05, desc="Step 1/4: Planning symbolic score...")
            t0 = time.perf_counter()
            plan = pipe.plan(
                style=cleaned_style,
                lyrics=cleaned_lyrics,
                cot=cot_mode,
                abc=cleaned_abc,
                seed=current_seed,
                abc_sampling=abc_sampling_kwargs,
                cfg_scale=float(cfg_scale) if cfg_scale is not None else 1.0,
                cancelled=_cancelled
            )
            plan_seconds = time.perf_counter() - t0

            abc_output = plan.abc if plan.abc else "(No symbolic score generated; CoT was set to 'off')"
            status_msg += f"Step 1 - score plan: {len(plan.abc_ids)} tokens in {plan_seconds:.1f}s\n"

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if score_only:
                status_msg += ("\nScore only: stopped after planning, no audio rendered.\n"
                               "Edit the score above if you like, then untick 'Score only' "
                               "and regenerate with the same seed to hear it.")
                progress(1.0, desc="Score generated.")
                return None, abc_output, status_msg

            print(f"\n[YuE2] Step 2/4: Acoustic semantic tokens (limit {target_max_tokens})...")
            progress(0.25, desc=f"Step 2/4: Semantic tokens (max {target_max_tokens})...")
            t0 = time.perf_counter()
            semantic = pipe.generate_semantic(
                plan,
                sampling={"max_tokens": target_max_tokens},
                cancelled=_cancelled
            )
            semantic_seconds = time.perf_counter() - t0
            tps = len(semantic.tokens) / semantic_seconds if semantic_seconds > 0 else 0.0
            status_msg += (f"Step 2 - semantic tokens: {len(semantic.tokens)} in "
                           f"{semantic_seconds:.1f}s ({tps:.1f} tok/s)\n")
            # generate_tokens() records which decode path actually ran. Print it
            # rather than assuming: "cuda_graph" means the graph was captured and
            # replayed, "eager" means it silently fell back.
            t = semantic.timing
            status_msg += (f"         execution={t.get('execution')} "
                           f"attention={t.get('attention')} "
                           f"cfg_branches={t.get('cfg_branches')} "
                           f"prefix={t.get('prefix_tokens')} "
                           f"prefill={t.get('prefill_seconds', 0):.1f}s\n")
            print(f"[YuE2] AR timing: {t}")

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(f"\n[YuE2] Step 3/4: Acoustic flow matching ({ode_steps} {method_clean} steps)...")
            progress(0.6, desc=f"Step 3/4: Flow matching ({ode_steps} {method_clean} steps)...")
            t0 = time.perf_counter()
            latents = pipe.synthesize(semantic, cancelled=_cancelled)
            synth_seconds = time.perf_counter() - t0
            status_msg += f"Step 3 - flow matching: {latents.shape[0]} latent frames in {synth_seconds:.1f}s\n"

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(f"\n[YuE2] Step 4/4: Decoding 48 kHz stereo audio on {pipe.vae_device}...")
            progress(0.9, desc="Step 4/4: Decoding 48 kHz stereo audio...")
            t0 = time.perf_counter()
            audio = pipe.decode(latents)
            decode_seconds = time.perf_counter() - t0
            status_msg += f"Step 4 - VAE decode: {decode_seconds:.1f}s\n"

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            total_time = time.perf_counter() - start_time
            audio_duration = len(audio) / 48000.0

            # Hand the player a plain 16-bit buffer and let Gradio write the
            # file: browsers can misreport the duration of 24-bit audio, showing
            # half the true length while still playing it in full. The 24-bit
            # masters are written to disk below and are unaffected.
            playback = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)

            wav_path = output_dir / f"song_{current_seed}.wav"
            flac_path = output_dir / f"song_{current_seed}.flac"
            sf.write(str(wav_path), audio, 48000, subtype="PCM_24")
            sf.write(str(flac_path), audio, 48000, subtype="PCM_24")

            # Read the duration back out of the written header. If this says
            # 120.0s then the files are correct and any wrong number in the
            # player is purely a browser/Gradio rendering issue, not the audio.
            try:
                info = sf.info(str(wav_path))
                header_note = (f"header: {info.duration:.1f}s, {info.samplerate} Hz, "
                               f"{info.channels} ch, {info.subtype}")
            except Exception as info_err:
                header_note = f"header check unavailable ({info_err})"

            realtime = audio_duration / total_time if total_time > 0 else 0.0
            status_msg += (f"\nDone: {audio_duration:.1f}s of 48 kHz stereo audio in "
                           f"{total_time:.1f}s ({realtime:.2f}x realtime).")
            status_msg += f"\nSaved: {wav_path}"
            status_msg += f"\n       {flac_path}"
            status_msg += f"\n{header_note}"

            progress(1.0, desc="Generation completed successfully!")
            return (48000, playback), abc_output, status_msg

    except InterruptedError:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None, "", status_msg + "\nGeneration stopped by user."
    except Exception as err:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        err_msg = f"Generation error: {str(err)}"
        print(err_msg)
        return None, "", err_msg


# -----------------------------------------------------------------------------
# 5. FastAPI Backend, Modern Studio Web UI & Pinggy Tunnel + Remote Control
# -----------------------------------------------------------------------------
import re
import socket
import threading
import tempfile
import shutil
import requests
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from pydantic import BaseModel

OUTPUT_DIR = Path("outputs/yue2_kaggle")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR = Path("/tmp/yue2_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
CONTROL_SECRET = os.environ.get("CONTROL_SECRET", "").strip()
WORKER_URL = os.environ.get("WORKER_URL", "").strip().rstrip("/")
PINGGY_TOKEN = os.environ.get("PINGGY_TOKEN", "").strip()

SHUTDOWN_EVENT = threading.Event()
JOB_LOCK = threading.Lock()
STATE = {
    "status": "idle",        # idle | running | done | error | stopped
    "progress": 0.0,
    "message": "Sẵn sàng tạo nhạc với YuE2-3B (GPU T4 x2).",
    "score": "",
    "preview_url": None,
    "wav_url": None,
    "flac_url": None,
    "seed": None,
    "started_at": None,
    "finished_at": None,
    "public_url": None,
}
BOOT_TIME = time.time()


def _set_progress(frac, desc=""):
    STATE["progress"] = round(float(frac), 3)
    if desc:
        STATE["message"] = str(desc)


_PROGRESS_HOOK = _set_progress


def _notify_telegram(text, reply_markup=None):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        }
        if reply_markup:
            payload["reply_markup"] = reply_markup
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json=payload,
            timeout=15,
        )
    except Exception as e:
        print(f"[Telegram] notify failed: {e}")


def _register_with_worker(public_url):
    if not WORKER_URL:
        return
    try:
        headers = {"Content-Type": "application/json"}
        if CONTROL_SECRET:
            headers["X-Control-Secret"] = CONTROL_SECRET
        r = requests.post(
            f"{WORKER_URL}/register",
            json={"url": public_url, "status": "online", "ts": int(time.time())},
            headers=headers,
            timeout=15,
        )
        print(f"[Worker] register HTTP {r.status_code}")
    except Exception as e:
        print(f"[Worker] register failed: {e}")


def _check_control_secret(provided):
    if CONTROL_SECRET and provided != CONTROL_SECRET:
        raise HTTPException(status_code=403, detail="Invalid control secret")


def _gpu_info():
    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        out.append({
            "index": i,
            "name": p.name,
            "allocated_gb": round(torch.cuda.memory_allocated(i) / (1024 ** 3), 2),
            "reserved_gb": round(torch.cuda.memory_reserved(i) / (1024 ** 3), 2),
            "total_gb": round(p.total_memory / (1024 ** 3), 2),
        })
    return out


class GenerateRequest(BaseModel):
    style: str
    lyrics: str
    cot_mode: str = "off"
    duration_target: int = DEFAULT_DURATION
    abc_score: str = ""
    seed: int = -1
    ode_steps: int = 16
    ode_method: str = "euler"
    cfg_scale: float = 1.0
    fuse_projections: bool = False
    score_only: bool = False


def _run_generation_job(req: GenerateRequest):
    try:
        audio_tuple, score_out, status_msg = generate_music(
            style=req.style,
            lyrics=req.lyrics,
            cot_mode=req.cot_mode,
            duration_target=req.duration_target,
            abc_score=req.abc_score,
            seed=req.seed,
            ode_steps=req.ode_steps,
            ode_method=req.ode_method,
            cfg_scale=req.cfg_scale,
            fuse_projections=req.fuse_projections,
            score_only=req.score_only,
            progress=gr.Progress(track_tqdm=False),
        )
        STATE["score"] = score_out or ""
        STATE["message"] = status_msg or ""
        STATE["finished_at"] = time.time()

        if "Generation stopped by user." in (status_msg or ""):
            STATE["status"] = "stopped"
            STATE["progress"] = 0.0
            return
        if (status_msg or "").startswith("Generation error:"):
            STATE["status"] = "error"
            return

        m_seed = re.search(r"Seed\s+(\d+)", status_msg or "")
        used_seed = int(m_seed.group(1)) if m_seed else None
        STATE["seed"] = used_seed

        if audio_tuple is not None and used_seed is not None:
            sr, pcm16 = audio_tuple
            preview_path = OUTPUT_DIR / f"song_{used_seed}_preview.wav"
            sf.write(str(preview_path), pcm16, int(sr), subtype="PCM_16")
            STATE["preview_url"] = f"/api/audio/{preview_path.name}"
            wav_path = OUTPUT_DIR / f"song_{used_seed}.wav"
            flac_path = OUTPUT_DIR / f"song_{used_seed}.flac"
            STATE["wav_url"] = f"/api/audio/{wav_path.name}" if wav_path.exists() else None
            STATE["flac_url"] = f"/api/audio/{flac_path.name}" if flac_path.exists() else None
        else:
            STATE["preview_url"] = None
            STATE["wav_url"] = None
            STATE["flac_url"] = None

        STATE["status"] = "done"
        STATE["progress"] = 1.0
    except Exception as exc:
        STATE["status"] = "error"
        STATE["message"] = f"Generation error: {exc}"
        STATE["finished_at"] = time.time()


app = FastAPI(title="YuE2-3B Music Studio (FastAPI + Pinggy)")


@app.get("/api/health")
def api_health():
    return {
        "ok": True,
        "status": STATE["status"],
        "uptime_sec": int(time.time() - BOOT_TIME),
        "public_url": STATE["public_url"],
        "gpus": _gpu_info(),
        "device": str(pipe.device),
        "vae_device": str(pipe.vae_device),
    }


@app.get("/api/presets")
def api_presets():
    return {
        "presets": PRESETS,
        "durations": [{"label": lbl, "tokens": tok} for lbl, tok in DURATION_CHOICES],
        "default_duration": DEFAULT_DURATION,
        "cover_languages": COVER_LANGUAGES,
    }


@app.get("/api/status")
def api_status():
    return {
        **STATE,
        "gpus": _gpu_info(),
    }


@app.post("/api/generate")
def api_generate(req: GenerateRequest):
    if not req.style.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập mô tả phong cách nhạc (Style).")
    if not req.lyrics.strip():
        raise HTTPException(status_code=400, detail="Vui lòng nhập lời bài hát (Lyrics).")
    if not JOB_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Đang có bài hát khác đang tạo. Vui lòng chờ hoặc bấm Dừng.")

    STATE.update({
        "status": "running",
        "progress": 0.02,
        "message": "Đang khởi tạo pipeline...",
        "score": "",
        "preview_url": None,
        "wav_url": None,
        "flac_url": None,
        "seed": None,
        "started_at": time.time(),
        "finished_at": None,
    })

    def _worker():
        try:
            _run_generation_job(req)
        finally:
            JOB_LOCK.release()

    threading.Thread(target=_worker, daemon=True).start()
    return {"ok": True, "status": "running"}


@app.post("/api/stop")
def api_stop():
    msg = request_stop()
    return {"ok": True, "message": msg}


@app.post("/api/analyze-cover")
async def api_analyze_cover(
    audio: UploadFile = File(...),
    language: str = Form("Auto-detect"),
    current_lyrics: str = Form(""),
):
    suffix = Path(audio.filename or "source.wav").suffix or ".wav"
    dst = UPLOAD_DIR / f"cover_{int(time.time() * 1000)}{suffix}"
    try:
        with open(dst, "wb") as f:
            shutil.copyfileobj(audio.file, f)
        abc_score, lyrics_out, cot_mode, status = analyze_cover_source(str(dst), language, current_lyrics)
        return {
            "ok": True,
            "abc_score": abc_score,
            "lyrics": lyrics_out,
            "cot_mode": cot_mode,
            "status": status,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        try:
            dst.unlink(missing_ok=True)
        except Exception:
            pass


@app.get("/api/audio/{filename}")
def api_audio(filename: str):
    safe = Path(filename).name
    target = OUTPUT_DIR / safe
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found")
    media = "audio/flac" if safe.endswith(".flac") else "audio/wav"
    return FileResponse(str(target), media_type=media, filename=safe)


@app.post("/api/shutdown")
def api_shutdown(x_control_secret: str = Header(default="")):
    _check_control_secret(x_control_secret)
    CANCEL["stop"] = True
    threading.Thread(
        target=lambda: (
            time.sleep(0.5),
            _notify_telegram("🛑 *YuE2-3B* đã nhận lệnh tắt từ xa và đang giải phóng GPU T4 x2."),
            SHUTDOWN_EVENT.set(),
        ),
        daemon=True,
    ).start()
    return {"ok": True, "message": "Shutting down Kaggle notebook cleanly..."}


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>🎵 YuE2-3B Music Studio (FastAPI)</title>
<style>
  :root {
    --bg: #0b0d14;
    --card: #131722;
    --border: #252b3b;
    --text: #e8ecf8;
    --muted: #9aa4bf;
    --accent: #7c3aed;
    --accent2: #4f46e5;
    --ok: #10b981;
    --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  .wrap { max-width: 1200px; margin: 0 auto; padding: 20px; }
  .hero {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #9333ea 100%);
    border-radius: 16px; padding: 24px 28px; margin-bottom: 18px;
    box-shadow: 0 12px 36px rgba(79, 70, 229, 0.28);
  }
  .hero h1 { margin: 0 0 6px; font-size: 1.8rem; }
  .hero p { margin: 0; color: #e0e7ff; font-size: 0.95rem; }
  .grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 18px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 14px; padding: 18px; margin-bottom: 16px;
  }
  label { display: block; font-size: 0.85rem; font-weight: 600; margin: 10px 0 4px; color: #cdd6f4; }
  input, select, textarea {
    width: 100%; background: #0d1018; color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    font-size: 0.92rem; font-family: inherit;
  }
  textarea { resize: vertical; }
  .row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  @media (max-width: 640px) { .row, .row2 { grid-template-columns: 1fr; } }
  .btns { display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap; }
  button {
    border: 0; border-radius: 10px; padding: 11px 18px; font-weight: 700;
    cursor: pointer; font-size: 0.92rem; color: #fff; background: #262c3f;
  }
  button.primary { background: linear-gradient(135deg, var(--accent2), var(--accent)); flex: 1; }
  button.danger { background: #7f1d1d; }
  button:disabled { opacity: 0.55; cursor: not-allowed; }
  .bar-bg { background: #0d1018; border-radius: 999px; height: 10px; overflow: hidden; margin: 10px 0; border: 1px solid var(--border); }
  .bar-fg { background: linear-gradient(90deg, #4f46e5, #a855f7); height: 100%; width: 0%; transition: width .35s; }
  pre {
    background: #0d1018; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; font-size: 0.8rem; overflow-x: auto; white-space: pre-wrap; max-height: 240px;
  }
  audio { width: 100%; margin: 10px 0; }
  .dl a {
    display: inline-block; margin-right: 10px; margin-top: 4px;
    color: #c4b5fd; text-decoration: none; font-size: 0.86rem; font-weight: 600;
  }
  .pill {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 700; background: #1e2436; color: #cbd5e1; margin-right: 6px;
  }
  .inline-check { display: flex; align-items: center; gap: 8px; margin-top: 10px; font-size: 0.88rem; }
  .inline-check input { width: auto; }
  details { margin-top: 12px; border: 1px solid var(--border); border-radius: 10px; padding: 8px 12px; }
  summary { cursor: pointer; font-weight: 600; font-size: 0.9rem; color: #c4b5fd; }
  .muted { color: var(--muted); font-size: 0.82rem; }
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>🎵 YuE2-3B — Full-Song Music Studio</h1>
    <p>FastAPI + Pinggy Tunnel · Dual Tesla T4 (GPU T4 x2) · 48 kHz Stereo &amp; ABC Symbolic Planning</p>
  </div>

  <div class="grid">
    <div>
      <div class="card">
        <label>🎼 Preset gợi ý</label>
        <select id="preset"></select>

        <details>
          <summary>🎤 Cover từ bài hát nguồn (SheetSage2 + Whisper)</summary>
          <div class="row2">
            <div>
              <label>Upload audio (WAV/MP3/FLAC)</label>
              <input type="file" id="coverFile" accept="audio/*"/>
            </div>
            <div>
              <label>Ngôn ngữ lời</label>
              <select id="coverLang"></select>
            </div>
          </div>
          <div class="btns">
            <button type="button" onclick="analyzeCover()">🔍 Phân tích bài nguồn</button>
          </div>
          <div id="coverStatus" class="muted" style="margin-top:6px;"></div>
        </details>

        <label>🎸 Mô tả phong cách &amp; nhạc cụ (Style Prompt)</label>
        <textarea id="style" rows="3"></textarea>

        <label>📝 Lời bài hát (Lyrics — dùng [Verse], [Chorus], [Bridge], [Outro])</label>
        <textarea id="lyrics" rows="10"></textarea>

        <div class="row">
          <div>
            <label>🎼 Symbolic Planning</label>
            <select id="cot">
              <option value="off">Direct to audio (off)</option>
              <option value="melody">Melody score → audio</option>
              <option value="full">Melody + chords → audio</option>
            </select>
          </div>
          <div>
            <label>⏱️ Thời lượng mục tiêu</label>
            <select id="duration"></select>
          </div>
          <div>
            <label>🎲 Seed (-1 = random)</label>
            <input type="number" id="seed" value="-1"/>
          </div>
        </div>

        <label class="inline-check">
          <input type="checkbox" id="scoreOnly"/>
          📜 Chỉ tạo ABC score (nhanh, bỏ qua render audio)
        </label>

        <details>
          <summary>⚙️ Cài đặt nâng cao (Flow Matching &amp; ABC Editor)</summary>
          <div class="row">
            <div>
              <label>ODE Steps (8–32)</label>
              <input type="number" id="odeSteps" min="8" max="32" step="2" value="16"/>
            </div>
            <div>
              <label>ODE Solver</label>
              <select id="odeMethod">
                <option value="euler">Euler (Nhanh - khuyến nghị)</option>
                <option value="midpoint">Midpoint (Chất lượng cao)</option>
              </select>
            </div>
            <div>
              <label>CFG Scale (1.0–2.0)</label>
              <input type="number" id="cfgScale" min="1.0" max="2.0" step="0.05" value="1.0"/>
            </div>
          </div>
          <label class="inline-check">
            <input type="checkbox" id="fuseProj"/>
            Fused QKV / gate-up projections (thử nghiệm, +~1.9 GB VRAM)
          </label>
          <label>Custom ABC Score (tùy chọn)</label>
          <textarea id="abcInput" rows="4" placeholder="X: 1&#10;M: 4/4&#10;L: 1/8&#10;..."></textarea>
        </details>

        <div class="btns">
          <button class="primary" id="genBtn" onclick="startGen()">🎵 Tạo bài hát</button>
          <button class="danger" onclick="stopGen()">🛑 Dừng</button>
          <button onclick="clearForm()">🗑️ Xóa</button>
        </div>
      </div>
    </div>

    <div>
      <div class="card">
        <div>
          <span class="pill" id="statePill">IDLE</span>
          <span class="pill" id="gpuPill">GPU: ...</span>
        </div>
        <div class="bar-bg"><div class="bar-fg" id="bar"></div></div>
        <audio id="player" controls style="display:none;"></audio>
        <div class="dl" id="downloads"></div>

        <label>📊 Trạng thái &amp; hiệu năng</label>
        <pre id="statusBox">Đang kết nối...</pre>

        <label>📜 ABC Musical Score</label>
        <pre id="scoreBox">(Chưa có score)</pre>
        <div class="btns">
          <button onclick="sendScoreToEditor()">✏️ Chuyển score sang ABC editor</button>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let PRESETS = {};
let pollTimer = null;

async function init() {
  const res = await fetch('/api/presets');
  const data = await res.json();
  PRESETS = data.presets || {};

  const pSel = document.getElementById('preset');
  const keys = Object.keys(PRESETS);
  keys.forEach(k => {
    const o = document.createElement('option');
    o.value = k; o.textContent = k;
    pSel.appendChild(o);
  });
  pSel.onchange = () => {
    const p = PRESETS[pSel.value];
    if (p) {
      document.getElementById('style').value = p.style;
      document.getElementById('lyrics').value = p.lyrics;
    }
  };
  if (keys.length) {
    pSel.value = keys[0];
    document.getElementById('style').value = PRESETS[keys[0]].style;
    document.getElementById('lyrics').value = PRESETS[keys[0]].lyrics;
  }

  const dSel = document.getElementById('duration');
  (data.durations || []).forEach(d => {
    const o = document.createElement('option');
    o.value = d.tokens; o.textContent = d.label;
    if (d.tokens === data.default_duration) o.selected = true;
    dSel.appendChild(o);
  });

  const cSel = document.getElementById('coverLang');
  (data.cover_languages || ['Auto-detect']).forEach(l => {
    const o = document.createElement('option');
    o.value = l; o.textContent = l;
    cSel.appendChild(o);
  });

  await pollStatus();
  pollTimer = setInterval(pollStatus, 2000);
}

async function pollStatus() {
  try {
    const res = await fetch('/api/status');
    const s = await res.json();
    document.getElementById('statePill').textContent = (s.status || 'idle').toUpperCase();
    document.getElementById('bar').style.width = `${Math.round((s.progress || 0) * 100)}%`;
    document.getElementById('statusBox').textContent = s.message || '';
    if (s.score) document.getElementById('scoreBox').textContent = s.score;
    document.getElementById('genBtn').disabled = s.status === 'running';

    if (s.gpus && s.gpus.length) {
      document.getElementById('gpuPill').textContent = s.gpus.map(g => `cuda:${g.index} ${g.allocated_gb}/${g.total_gb}G`).join(' | ');
    }

    const player = document.getElementById('player');
    const dl = document.getElementById('downloads');
    if (s.preview_url) {
      if (player.getAttribute('data-src') !== s.preview_url) {
        player.src = s.preview_url;
        player.setAttribute('data-src', s.preview_url);
      }
      player.style.display = 'block';
      let links = '';
      if (s.wav_url) links += `<a href="${s.wav_url}" download>⬇️ Tải WAV 24-bit</a>`;
      if (s.flac_url) links += `<a href="${s.flac_url}" download>⬇️ Tải FLAC 24-bit</a>`;
      dl.innerHTML = links;
    } else if (s.status === 'running') {
      player.style.display = 'none';
      dl.innerHTML = '';
    }
  } catch (e) {
    document.getElementById('statePill').textContent = 'DISCONNECTED';
  }
}

async function startGen() {
  const payload = {
    style: document.getElementById('style').value,
    lyrics: document.getElementById('lyrics').value,
    cot_mode: document.getElementById('cot').value,
    duration_target: parseInt(document.getElementById('duration').value, 10),
    abc_score: document.getElementById('abcInput').value,
    seed: parseInt(document.getElementById('seed').value || '-1', 10),
    ode_steps: parseInt(document.getElementById('odeSteps').value || '16', 10),
    ode_method: document.getElementById('odeMethod').value,
    cfg_scale: parseFloat(document.getElementById('cfgScale').value || '1.0'),
    fuse_projections: document.getElementById('fuseProj').checked,
    score_only: document.getElementById('scoreOnly').checked,
  };
  const res = await fetch('/api/generate', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({detail: 'Request failed'}));
    alert(err.detail || 'Lỗi khởi tạo.');
  }
  pollStatus();
}

async function stopGen() {
  await fetch('/api/stop', {method: 'POST'});
  pollStatus();
}

function clearForm() {
  document.getElementById('style').value = '';
  document.getElementById('lyrics').value = '';
  document.getElementById('abcInput').value = '';
  document.getElementById('seed').value = -1;
  document.getElementById('scoreBox').textContent = '(Chưa có score)';
  document.getElementById('player').style.display = 'none';
  document.getElementById('downloads').innerHTML = '';
}

function sendScoreToEditor() {
  const sc = document.getElementById('scoreBox').textContent.trim();
  if (!sc || sc.startsWith('(No symbolic') || sc.startsWith('(Chưa có')) {
    alert('Hãy tạo score với chế độ Melody hoặc Full trước.');
    return;
  }
  document.getElementById('abcInput').value = sc;
  if (document.getElementById('cot').value === 'off') {
    document.getElementById('cot').value = 'melody';
  }
}

async function analyzeCover() {
  const fileEl = document.getElementById('coverFile');
  const st = document.getElementById('coverStatus');
  if (!fileEl.files.length) { alert('Hãy chọn file audio trước.'); return; }
  st.textContent = 'Đang phân tích melody & lời...';
  const fd = new FormData();
  fd.append('audio', fileEl.files[0]);
  fd.append('language', document.getElementById('coverLang').value);
  fd.append('current_lyrics', document.getElementById('lyrics').value);
  const res = await fetch('/api/analyze-cover', {method: 'POST', body: fd});
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    st.textContent = 'Lỗi: ' + (data.detail || 'Không phân tích được.');
    return;
  }
  document.getElementById('abcInput').value = data.abc_score || '';
  if (data.lyrics) document.getElementById('lyrics').value = data.lyrics;
  document.getElementById('cot').value = data.cot_mode || 'melody';
  st.textContent = data.status || 'Đã trích xuất xong.';
}

init();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(INDEX_HTML)


def get_available_port(start_port=7860):
    for p in range(start_port, start_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start_port


def start_pinggy_tunnel(port):
    """Run Pinggy SSH tunnel with auto-reconnect and announce URL to Worker + Telegram."""
    ssh_target = f"{PINGGY_TOKEN}@a.pinggy.io" if PINGGY_TOKEN else "a.pinggy.io"
    url_re = re.compile(r"https://[a-zA-Z0-9.-]+\.(?:pinggy\.link|pinggy\.io|pinggy-free\.link|pinggy\.online)")
    proc_holder = {"proc": None}

    def _run():
        first_announce = True
        while not SHUTDOWN_EVENT.is_set():
            try:
                cmd = [
                    "ssh", "-p", "443",
                    "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ServerAliveInterval=30",
                    "-o", "ServerAliveCountMax=3",
                    "-o", "ExitOnForwardFailure=yes",
                    "-R", f"0:127.0.0.1:{port}",
                    ssh_target,
                ]
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                proc_holder["proc"] = proc
                announced = False
                for line in proc.stdout:
                    if SHUTDOWN_EVENT.is_set():
                        break
                    m = url_re.search(line)
                    if m and not announced:
                        pub_url = m.group(0)
                        announced = True
                        STATE["public_url"] = pub_url
                        print("\n" + "=" * 60)
                        print(f"🔗 Pinggy Live URL: {pub_url}")
                        print("=" * 60 + "\n")
                        _register_with_worker(pub_url)
                        tag = "Sẵn sàng" if first_announce else "Pinggy đã kết nối lại"
                        first_announce = False
                        _notify_telegram(
                            f"✅ *YuE2-3B Music Studio ({tag})*\n"
                            f"🔗 Web UI (Pinggy): {pub_url}\n"
                            f"⚡ GPU: `{pipe.device}` (MoT) / `{pipe.vae_device}` (VAE)",
                            reply_markup={
                                "inline_keyboard": [
                                    [{"text": "🌐 Mở Web UI", "url": pub_url}],
                                    [
                                        {"text": "📊 Trạng thái", "callback_data": "status"},
                                        {"text": "🛑 Tắt Kaggle", "callback_data": "off"},
                                    ],
                                ]
                            },
                        )
                proc.wait(timeout=5)
            except Exception as e:
                print(f"[Pinggy] tunnel error: {e}")
            finally:
                p = proc_holder.get("proc")
                if p and p.poll() is None:
                    try:
                        p.terminate()
                    except Exception:
                        pass
            if not SHUTDOWN_EVENT.is_set():
                print("[Pinggy] reconnecting in 5s...")
                time.sleep(5)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return proc_holder


active_port = get_available_port(7860)
config = uvicorn.Config(app, host="0.0.0.0", port=active_port, log_level="info")
server = uvicorn.Server(config)

server_thread = threading.Thread(target=server.run, daemon=True)
server_thread.start()

# Wait briefly for FastAPI to bind before starting Pinggy
for _ in range(30):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", active_port)) == 0:
            break
    time.sleep(0.2)

print("=" * 60)
print(f"🚀 FastAPI YuE2-3B Web UI listening on http://127.0.0.1:{active_port}")
print("=" * 60)

tunnel_holder = start_pinggy_tunnel(active_port)

# Keep Kaggle notebook alive until /api/shutdown is called or interrupted
try:
    while not SHUTDOWN_EVENT.is_set():
        time.sleep(1)
except KeyboardInterrupt:
    print("Interrupted; shutting down...")
finally:
    server.should_exit = True
    p = tunnel_holder.get("proc")
    if p and p.poll() is None:
        try:
            p.terminate()
        except Exception:
            pass
    print("YuE2-3B FastAPI server stopped cleanly.")
