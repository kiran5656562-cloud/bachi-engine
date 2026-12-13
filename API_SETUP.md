# Bachi online API setup

The API source and Android client changes are committed. Hosting is not live until the Hugging Face account settings below are configured.

## 1. Create a Hugging Face write token

Create a Hugging Face access token with write permission. Keep it private; never paste it into chat or commit it to GitHub.

## 2. Add GitHub Actions settings in bachi-engine

Open the repository Settings -> Secrets and variables -> Actions.

Create this repository secret:
- HF_TOKEN: your Hugging Face write token

Create these repository variables:
- HF_MODEL_REPO: a model repo name, e.g. your-hf-username/bachi-100m
- HF_SPACE_REPO: a Space name, e.g. your-hf-username/bachi-ai-api

The workflows create these Hugging Face repositories privately when publishing/deploying.

## 3. Publish the existing trained model

Open Actions -> Publish Bachi model to Hugging Face -> Run workflow. Enter successful training run ID 49086356875. The training artifact is retained for 30 days. This uploads the PyTorch checkpoint and tokenizer JSON for the API, plus the .bachi model bundle and .bpe tokenizer for Android offline mode.

## 4. Deploy the API

Open Actions -> Deploy Bachi API to Hugging Face Space -> Run workflow. Wait for the Docker Space build and model download. Check the Space's /health endpoint; it should report ready.

## 5. Configure the Android build

In bachi-android Settings -> Secrets and variables -> Actions, add the same HF_TOKEN secret and HF_MODEL_REPO variable.

Then open Actions -> Build Bachi AI Online + Offline APK -> Run workflow. Download artifact bachi-ai-online-offline-apk.

After installing the new APK, open Bachi AI Settings and enter the Space URL (for example, https://your-hf-username-bachi-ai-api.hf.space). Save it. Bachi will try the online API first and fall back to the bundled local model if the API is unavailable. Leave the URL blank for offline-only mode.

## Notes

- Hugging Face model storage and Space availability are subject to account and service limits.
- The API is still the same experimental 100 MB model. Hosting it remotely does not automatically improve its language quality.
- The Space may sleep when idle; its first response after waking can be slow.
- The API enforces a basic per-IP rate limit and does not persist chat messages.
