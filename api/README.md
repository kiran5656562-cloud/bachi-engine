# Bachi AI API

FastAPI inference service for the original Bachi 100 MB Transformer. It loads the trained checkpoint and matching BPE tokenizer from a Hugging Face model repository.

## Required environment

- `HF_MODEL_REPO`: model repository, e.g. `account/bachi-100m`
- `HF_TOKEN`: read token if the model repository is private
- `MODEL_REVISION`: optional, defaults to `main`

## Endpoints

- `GET /health`
- `POST /v1/chat` with JSON `{"messages":[{"role":"user","content":"Hi"}],"max_tokens":80}`

The service has a basic per-IP rate limit and does not store chat messages. Keep the model repository private if desired. The API is online inference: the Android app needs an internet connection to use it. Local offline inference remains a separate mode.

## Deploy

Deploy this directory as a Docker web service. The included root-level Render blueprint sets the service root to `api`. Set `HF_MODEL_REPO` and, for a private model repository, `HF_TOKEN` in the host dashboard. The first boot downloads model files and can take several minutes.
