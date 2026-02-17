# VisionAssistantIOS (On-Device iPhone App)

This folder contains a SwiftUI iOS app implementation for an on-device live camera assistant.

## Implemented Capabilities

- Live camera feed using `AVCaptureSession`
- Voice input using on-device speech recognition (`SFSpeechRecognizer`)
- Spoken responses using `AVSpeechSynthesizer`
- Intent personalization stored fully on device
- Federated update payload generation (weights only, no raw camera frames)
- FastVLM CoreML inference adapter with automatic fallback if model is missing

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
  Personalization/
    IntentPersonalizationStore.swift
    FederatedLearningClient.swift
  Models/
    AssistantModels.swift
    FederatedModels.swift
  Support/
    Info.plist.template
```

## Deploy to iPhone 16 Pro Max

You need full Xcode installed (Command Line Tools alone are not enough for iPhone SDK builds).

1. Open Xcode and create a new `App` project (`iOS`, `SwiftUI`, `Swift`).
2. Copy all files from this folder into the Xcode project target.
3. Add `Support/Info.plist.template` keys into your target `Info.plist`.
4. Set deployment target to iOS 17.0+.
5. Add your CoreML FastVLM model artifact to the app bundle:
   - compiled model name expected by default: `FastVLMVisionAssistant.mlmodelc`
   - or set `FASTVLM_MODEL_NAME` in `Info.plist` to your model name (without extension)
   - expected input names: `image` (pixel buffer), `prompt` (string)
   - expected output names: `response` or `text` (string)
   - optional outputs: `confidence` (double), `should_speak` (int)
6. Select your iPhone 16 Pro Max as run destination and run.
7. Set `FEDERATED_ENDPOINT` in `Info.plist` if you want FL sync to this repo server.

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

If `FastVLMVisionAssistant.mlmodelc` is not bundled, app falls back to OCR/light-based analysis to remain functional.

To debug load/inference issues, check Xcode console logs prefixed with `[FastVLM]`.
