# VisionAssistantIOS (On-Device iPhone App)

This folder contains a SwiftUI iOS app implementation for an on-device live camera assistant.

## Implemented Capabilities

- Live camera feed using `AVCaptureSession`
- Voice input using on-device speech recognition (`SFSpeechRecognizer`)
- Spoken responses using `AVSpeechSynthesizer`
- Intent personalization stored fully on device
- Federated update payload generation (weights only, no raw camera frames)
- FastVLM 1.5B on-device runtime (MLX + FastViTHD) with fallback analyzer

## Folder Structure

```text
ios/VisionAssistantIOS/
  App/
    VisionAssistantIOSApp.swift
    ContentView.swift
    AssistantViewModel.swift
  Camera/
    CameraFeedService.swift
    CameraPreviewView.swift
  Speech/
    SpeechService.swift
    TTSService.swift
  Inference/
    VLMEngine.swift
    FastVLMCoreMLEngine.swift
    FallbackVisionEngine.swift
    CompositeVisionEngine.swift
    FastVLMRuntime/
      FastVLM.swift
      MediaProcessingExtensions.swift
      FastVLMMLXEngine.swift
  Personalization/
    IntentPersonalizationStore.swift
    FederatedLearningClient.swift
  Models/
    AssistantModels.swift
    FederatedModels.swift
  Support/
    Info.plist.template
```

## Deploy to iPhone (FastVLM 1.5B)

You need full Xcode installed (Command Line Tools alone are not enough for iPhone SDK builds).

1. Ensure `ios/VisionAssistantIOS/FastVLM/model` contains Apple FastVLM 1.5B files:
   - `config.json`
   - `model.safetensors` (or shards + index)
   - tokenizer files
   - `fastvithd.mlpackage`
2. Generate/open the project:
   - `cd ios/VisionAssistantIOS`
   - `xcodegen generate`
   - `open VisionAssistantIOS.xcodeproj`
3. Let Xcode resolve Swift packages (`mlx-swift`, `mlx-swift-examples`, `swift-transformers`).
4. Build once. If prompted, install the Metal toolchain component from Xcode.
5. Select your iPhone as run destination and run.
6. Set `FEDERATED_ENDPOINT` in `Info.plist` if you want FL sync to this repo server.

### Optional: Generate Project with XcodeGen

If you use [XcodeGen](https://github.com/yonaskolb/XcodeGen):

```bash
cd ios/VisionAssistantIOS
xcodegen generate
open VisionAssistantIOS.xcodeproj
```

## Live Assistant Behavior

- `Voice` button starts/stops on-device speech transcription.
- `Ask` sends manual text query using current live frame.
- `Live` enables periodic scene summaries from live feed.
- `Auto-speak` reads responses when flagged as necessary.

## Federated Updates

- Local personalization is stored in app sandbox.
- `FL Sync` sends only intent token weights + counts to server endpoint if configured.
- Configure endpoint with app environment variable `FEDERATED_ENDPOINT`.
- For this repo backend, use:
  - `http://<your-host>:8080/ios/federated/intent-update`

## FastVLM Notes

- Primary runtime is MLX FastVLM (1.5B). If it cannot initialize, app falls back to CoreML adapter, then OCR/light fallback.
- To debug load/inference issues, check Xcode console logs prefixed with `[FastVLM]`.

### Common Build Issue

If build fails with:

`cannot execute tool 'metal' due to missing Metal Toolchain`

run:

```bash
xcodebuild -downloadComponent MetalToolchain
```
