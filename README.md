# 🎵 YuE2-3B - Frontier Full-Song Music Generation

Full source code cloned from the Kaggle notebook [unlockbulk/yue2-3b-frontier-full-song-music-generation](https://www.kaggle.com/code/unlockbulk/yue2-3b-frontier-full-song-music-generation), upgraded with:

- **Native FastAPI Web UI** (replaces Gradio, runs directly in the Kaggle notebook on `GPU T4 x2`)
- **Pinggy SSH Tunnel** with auto-reconnect and automatic Telegram URL notification
- **Remote On/Off Control** via **GitHub Actions + Cloudflare Worker + Telegram Bot**

## Repository Structure

```text
.
├── yue2-3b-frontier-full-song-music-generation.ipynb  # Original Kaggle notebook (Gradio)
├── yue2-3b-fastapi-pinggy.ipynb                       # FastAPI + Pinggy Kaggle notebook
├── kernel-metadata.json                               # Kaggle kernel metadata
├── src/
│   ├── cell_1_setup.py                                # Original setup cell
│   ├── cell_2_app.py                                  # Original Gradio app cell
│   ├── cell_1_setup_fastapi.py                        # FastAPI + Pinggy setup cell
│   └── cell_2_fastapi.py                              # FastAPI Web UI + Pinggy + remote control
├── .github/workflows/
│   ├── start_kaggle.yml                               # Pushes & starts the private Kaggle notebook
│   └── stop_kaggle.yml                                # Calls /api/shutdown & pushes stop stub
├── cloudflare-worker/
│   └── worker.js                                      # Telegram bot webhook & control worker
├── .gitignore
└── README.md
```

## Remote Control Commands (Telegram)

- `/start` or `/help` — Show control buttons
- `/on` — Trigger `start_kaggle.yml` to launch YuE2-3B on Kaggle (`GPU T4 x2`)
- `/off` — Gracefully shut down the FastAPI server and trigger `stop_kaggle.yml`
- `/status` — Check live Pinggy `/api/health`, GPU VRAM, and recent GitHub Actions runs
- `/url` — Display the latest active Pinggy Web UI link

## Required GitHub Actions Secrets

- `KAGGLE_USERNAME`
- `KAGGLE_KEY`
- `KAGGLE_SLUG` (e.g. `username/yue2-3b-frontier-full-song-music-generation`)
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`
- `CONTROL_SECRET` (random shared secret for `/api/shutdown` and Worker `/register`)
- `WORKER_URL` (Cloudflare Worker URL)

## Required Cloudflare Worker Secrets / Bindings

- `TELEGRAM_BOT_TOKEN` (secret)
- `TELEGRAM_CHAT_ID` (plain text / secret)
- `GITHUB_TOKEN` (secret)
- `GITHUB_REPO` (`owner/repo`)
- `CONTROL_SECRET` (secret)
- Optional KV namespace binding: `STATE_KV` (persists the active Pinggy URL across isolates)

## Source & Credits

- **Original Kaggle Notebook:** [unlockbulk/yue2-3b-frontier-full-song-music-generation](https://www.kaggle.com/code/unlockbulk/yue2-3b-frontier-full-song-music-generation)
- **Notebook Engineering:** AIQUEST Academy (as credited in the original notebook)
- **Model:** `m-a-p/YuE2-3B`
