---
title: Bachi AI API
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# Bachi AI API

FastAPI inference service for the original Bachi 100 MB Transformer. It loads the trained checkpoint and matching BPE tokenizer from a Hugging Face model repository.

## Required environment

- `HF_MODEL_REPO`: model repository, e.g. `account/bachi-100m`
- `HF_TOKEN`: read token if the model repository is private
- `MODEL_REVISION`: optional, defaults to `main`

## Endpoints

- `GET /health`
- `POST /v1/chat` with JSON `{"messages":[{"role":"user","content":"Hi"}],"max_tokens":80}`

The service applies a basic per-IP rate limit and does not store chat messages. The API is online inference: the Android app needs an internet connection to use it. Local offline inference remains a separate mode.

## Deploy

Create a Docker Space, upload this directory to its root, then set `HF_MODEL_REPO` and `HF_TOKEN` in Space Settings > Variables and secrets. The first boot downloads the model and can take several minutes.
