# 🎵 YuE2-3B - Frontier Full-Song Music Generation

Public mirror containing the full source code cloned from the Kaggle notebook:
[unlockbulk/yue2-3b-frontier-full-song-music-generation](https://www.kaggle.com/code/unlockbulk/yue2-3b-frontier-full-song-music-generation) (version 1).

> High-Fidelity 48 kHz Stereo Audio Synthesis with Unified Symbolic Planning (ABC) on Dual Tesla T4 Accelerators (`GPU T4 x2`).

## Repository Structure

```text
.
├── yue2-3b-frontier-full-song-music-generation.ipynb  # Original Kaggle notebook (all 5 cells)
├── kernel-metadata.json                               # Kaggle kernel metadata
├── src/
│   ├── cell_1_setup.py                                # Cell 1: Environment setup & dependency installation
│   └── cell_2_app.py                                  # Cell 2: Runtime engine, model load & Gradio UI
├── .gitignore
└── README.md
```

## Overview

- **Symbolic planning (AR):** composes an editable lead sheet in ABC notation.
- **Semantic tokens (AR):** predicts the acoustic composition.
- **Flow matching (NAR):** solves an ODE (Euler / Midpoint) into 64-channel acoustic latents.
- **Oobleck VAE:** decodes latents in 512-frame tiles to 48 kHz stereo audio.
- **Dual-T4 placement:** keeps the FP16 YuE2-3B model whole on `cuda:0` and places the VAE (plus lazy cover transcription models SheetSage2 / Qwen3-ASR) on `cuda:1`.
- **Pinned API:** `transformers==4.57.6`.

## Quickstart (Kaggle)

1. Import `yue2-3b-frontier-full-song-music-generation.ipynb` into Kaggle (or open the original link above).
2. Set **Accelerator → GPU T4 x2** and enable **Internet**.
3. Run **Cell 1** (`src/cell_1_setup.py`) to install dependencies and verify both GPUs.
4. Run **Cell 2** (`src/cell_2_app.py`) to patch the runtime engine, load the model, and launch the Gradio UI.

## Source & Credits

- **Original Kaggle Notebook:** [unlockbulk/yue2-3b-frontier-full-song-music-generation](https://www.kaggle.com/code/unlockbulk/yue2-3b-frontier-full-song-music-generation)
- **Notebook Engineering:** AIQUEST Academy (as credited in the notebook)
- **Model:** `m-a-p/YuE2-3B`
