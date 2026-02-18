import Foundation
import SwiftUI
import UIKit

@MainActor
final class AssistantViewModel: ObservableObject {
    @Published var transcript: String = ""
    @Published var manualQuery: String = ""
    @Published var lastQuery: String = ""
    @Published var assistantResponse: String = ""
    @Published var statusText: String = "Ready"
    @Published var predictedIntent: AssistantIntent = .generalChat
    @Published var isListening = false
    @Published var continuousModeEnabled = false
    @Published var autoSpeakEnabled = true
    @Published var fastVLMAvailable = false
    @Published var lastReplySource: ReplySource = .fallback
    @Published var usingFrontCamera = false

    let cameraService = CameraFeedService()

    private let speechService = SpeechService()
    private let ttsService = TTSService()
    private let engine: CompositeVisionEngine
    private let personalizationStore = IntentPersonalizationStore()
    private let federatedClient: FederatedLearningClient

    private var continuousTask: Task<Void, Never>?
    private var lastSpokenText = ""
    private let fastVLMRuntimeName: String
    private var shouldAutoListen = true
    private var shouldResumeListeningAfterSpeech = false

    private(set) var deviceID: String = UIDevice.current.identifierForVendor?.uuidString ?? UUID().uuidString

    init() {
        let modelName = (Bundle.main.object(forInfoDictionaryKey: "FASTVLM_MODEL_NAME") as? String)
            ?? "FastVLMVisionAssistant"
        engine = CompositeVisionEngine(modelName: modelName)
        fastVLMRuntimeName = engine.fastVLMRuntimeName

        let endpoint = (Bundle.main.object(forInfoDictionaryKey: "FEDERATED_ENDPOINT") as? String)
            ?? ProcessInfo.processInfo.environment["FEDERATED_ENDPOINT"]
        federatedClient = FederatedLearningClient(endpoint: endpoint)

        fastVLMAvailable = engine.isFastVLMAvailable
        if !fastVLMAvailable {
            print("[FastVLM] \(engine.fastVLMDiagnostic)")
        }

        ttsService.onSpeakingChanged = { [weak self] speaking in
            Task { @MainActor [weak self] in
                guard let self else { return }
                guard !speaking, self.shouldResumeListeningAfterSpeech else { return }
                self.shouldResumeListeningAfterSpeech = false
                self.startListeningIfNeeded(updateStatus: false)
            }
        }
    }

    func onAppear() {
        shouldAutoListen = true
        Task {
            let cameraGranted = await cameraService.requestPermissionIfNeeded()
            let speechGranted = await speechService.requestPermissionsIfNeeded()

            if cameraGranted {
                cameraService.start()
            } else {
                statusText = "Camera permission denied"
            }

            if !speechGranted {
                statusText = "Speech permission denied"
            }

            if cameraGranted && speechGranted {
                startListeningIfNeeded(updateStatus: false)
                statusText = fastVLMAvailable
                    ? "Running on-device with \(fastVLMRuntimeName)"
                    : "Running on-device with fallback analyzer (add FastVLM model)"
            }
        }
    }

    func onDisappear() {
        shouldAutoListen = false
        shouldResumeListeningAfterSpeech = false
        speechService.stopTranscription()
        isListening = false
        cameraService.stop()
        continuousTask?.cancel()
        continuousTask = nil
        ttsService.stop()
    }

    func toggleListening() {
        if shouldAutoListen {
            shouldAutoListen = false
            shouldResumeListeningAfterSpeech = false
            speechService.stopTranscription()
            isListening = false
            statusText = "Voice mode paused"
        } else {
            shouldAutoListen = true
            startListeningIfNeeded(updateStatus: true)
        }
    }

    func toggleCamera() {
        let newPosition = cameraService.toggleCamera()
        usingFrontCamera = newPosition == .front
        statusText = usingFrontCamera ? "Front camera active" : "Back camera active"
    }

    func submitManualQuery() {
        let query = manualQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return }

        Task {
            await processQuery(query, reinforce: false)
        }
    }

    func markLastAnswerHelpful() {
        guard !lastQuery.isEmpty else { return }
        let intent = predictedIntent

        Task {
            await personalizationStore.reinforce(intent: intent, query: lastQuery, delta: 1.0)
            let count = await personalizationStore.localExampleCount()
            await MainActor.run {
                statusText = "Feedback saved locally (\(count) examples)"
            }
        }
    }

    func sendFederatedUpdate() {
        Task {
            do {
                let update = await personalizationStore.exportLocalUpdate(deviceID: deviceID)
                if let response = try await federatedClient.pushLocalUpdate(update) {
                    if let global = response.globalModel {
                        await personalizationStore.applyGlobalModel(global)
                    }
                    statusText = response.message
                } else {
                    statusText = "Local update exported; no endpoint configured"
                }
            } catch {
                statusText = "Federated update failed: \(error.localizedDescription)"
            }
        }
    }

    func toggleContinuousMode() {
        continuousModeEnabled.toggle()

        if continuousModeEnabled {
            statusText = "Continuous scene mode enabled"
            continuousTask = Task { [weak self] in
                guard let self else { return }
                while !Task.isCancelled {
                    await self.processQuery(
                        "Summarize important scene changes and safety-relevant details.",
                        reinforce: false
                    )
                    try? await Task.sleep(nanoseconds: 2_000_000_000)
                }
            }
        } else {
            statusText = "Continuous scene mode disabled"
            continuousTask?.cancel()
            continuousTask = nil
        }
    }

    func speakLastResponse() {
        ttsService.speak(assistantResponse)
    }

    private func processQuery(_ query: String, reinforce: Bool) async {
        guard let frame = cameraService.latestPixelBuffer else {
            statusText = "No live frame available yet"
            return
        }

        lastQuery = query
        statusText = "Analyzing..."

        let intent = await personalizationStore.predictIntent(for: query)
        predictedIntent = intent

        do {
            let reply = try await engine.generateReply(
                from: frame,
                query: query,
                predictedIntent: intent
            )

            assistantResponse = reply.text
            lastReplySource = reply.source
            statusText = "Response ready (\(reply.source.rawValue))"

            if autoSpeakEnabled && reply.shouldSpeak && lastSpokenText != reply.text {
                shouldResumeListeningAfterSpeech = shouldAutoListen
                ttsService.speak(reply.text)
                lastSpokenText = reply.text
            } else if shouldAutoListen {
                startListeningIfNeeded(updateStatus: false)
            }

            if reinforce {
                await personalizationStore.reinforce(intent: intent, query: query, delta: 0.5)
            }
        } catch {
            statusText = "Inference error: \(error.localizedDescription)"
            if shouldAutoListen {
                startListeningIfNeeded(updateStatus: false)
            }
        }
    }

    private func startListeningIfNeeded(updateStatus: Bool) {
        guard shouldAutoListen else { return }
        guard !speechService.isRunning else {
            isListening = true
            if updateStatus {
                statusText = "Listening..."
            }
            return
        }

        do {
            try speechService.startTranscription { [weak self] update in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.transcript = update.text
                    if update.isFinal {
                        self.isListening = false
                        let query = update.text.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !query.isEmpty else {
                            if self.shouldAutoListen {
                                self.startListeningIfNeeded(updateStatus: false)
                            }
                            return
                        }
                        self.manualQuery = query
                        await self.processQuery(query, reinforce: false)
                    }
                }
            }
            isListening = true
            if updateStatus {
                statusText = "Listening..."
            }
        } catch {
            isListening = false
            if updateStatus || statusText != "Speech permission denied" {
                statusText = "Speech error: \(error.localizedDescription)"
            }
        }
    }
}
