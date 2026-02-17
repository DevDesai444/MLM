# Vision Federated Assistant (FastVLM MVP + iOS On-Device App)

This repository now contains:

- a local-first Python MVP service
- an iPhone on-device SwiftUI app scaffold (`ios/VisionAssistantIOS`)

Both target a Siri-like camera assistant that:

- runs inference on-device through a FastVLM adapter layer
- supports per-device personalization
- improves through federated learning (FedAvg), without sharing raw user data

## What You Get

- `FastAPI` service for camera+query inference
- `FastVLM` adapter with three backends:
  - `mock` for local development without model weights
  - `http` for a local FastVLM inference service
  - `fastvlm` for direct Python package integration
- local personalization head (intent routing) trained on-device
- federated endpoints for local update and central aggregation
- CLI demo for single-device usage
- iOS live-camera assistant source with:
  - `AVFoundation` camera stream
  - on-device speech recognition + TTS
  - FastVLM 1.5B on-device runtime (MLX + FastViTHD) + fallback runtime
  - local personalization + federated update client

## Project Layout

```text
ios/VisionAssistantIOS/     # iPhone on-device app source
src/vision_assistant/
  api.py                 # FastAPI app
  assistant.py           # Core orchestration
  camera.py              # Webcam capture utility
  config.py              # Environment-driven settings
  fastvlm_adapter.py     # FastVLM backend abstraction
  federated.py           # FedAvg + optional Flower client wrapper
  models.py              # API data models
  personalization.py     # Local trainable personalization head
  demo_cli.py            # Command line demo
scripts/
  run_api.py             # Starts local API server
tests/
  test_personalization.py
```

## iPhone On-Device Build

See:

- `ios/VisionAssistantIOS/README.md`
- `ios/VisionAssistantIOS/Support/Info.plist.template`

This code is designed to run fully on iPhone (live feed + voice loop). To use
real FastVLM inference, populate `ios/VisionAssistantIOS/FastVLM/model` with
Apple FastVLM 1.5B model files and open the generated Xcode project.

## Quick Start

1. Create environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

2. Run API:

```bash
python3 scripts/run_api.py
```

3. Run CLI demo:

```bash
python3 -m vision_assistant.demo_cli \
  --query "What is in front of me?" \
  --image /absolute/path/to/photo.jpg
```

## FastVLM Integration Modes

Set environment variables before launch:

```bash
export FASTVLM_BACKEND=http
export FASTVLM_ENDPOINT=http://127.0.0.1:9000/generate
```

or:

```bash
export FASTVLM_BACKEND=fastvlm
export FASTVLM_MODEL=your-fastvlm-model-id
```

Default backend is `mock`, which returns deterministic placeholder output.

## Federated Learning Flow

Each device:

1. Receives global personalization weights
2. Trains local head on device-only interaction labels
3. Sends updated weights (not raw data)

Coordinator:

1. Collects client updates
2. Runs weighted FedAvg
3. Broadcasts next round weights

### API endpoints

- `GET /health`
- `POST /vision-query`
  - multipart form with `query` and `image`
- `POST /federated/local-train`
  - local device update
- `POST /federated/aggregate`
  - FedAvg aggregation of multiple device updates
- `POST /ios/federated/intent-update`
  - accepts on-device iOS intent-token updates and returns merged global model

### API examples

```bash
curl -X POST http://127.0.0.1:8080/vision-query \
  -F "query=Read the text on this package" \
  -F "image=@/absolute/path/to/photo.jpg"
```

```bash
curl -X POST http://127.0.0.1:8080/federated/local-train \
  -H "Content-Type: application/json" \
  -d '{
    "epochs": 3,
    "interactions": [
      {"command": "What does this sign say?", "intent": "read_text"},
      {"command": "Describe this room", "intent": "describe_scene"}
    ]
  }'
```

```bash
curl -X POST http://127.0.0.1:8080/ios/federated/intent-update \
  -H "Content-Type: application/json" \
  -d '{
    "device_id": "iphone-16-pro-max",
    "example_count": 14,
    "intent_token_weights": {
      "read_text": {"sign": 1.2, "label": 0.6},
      "describe_scene": {"room": 0.4}
    }
  }'
```

## Notes for Production

- For iOS app, add wake-word/VAD module if you want true hands-free activation.
- Use secure transport and authenticated aggregation.
- Add DP/secure aggregation if privacy requirements demand it.
- Replace Python-side `mock` with your real FastVLM serving path (if using backend mode).
