import AVFoundation
import Foundation
import Speech

final class SpeechService {
    private let recognizerLocales: [Locale] = [
        Locale.current,
        Locale(identifier: "en-US")
    ]
    private let audioEngine = AVAudioEngine()
    private var recognitionTask: SFSpeechRecognitionTask?
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var activeRecognizer: SFSpeechRecognizer?

    var isRunning: Bool {
        audioEngine.isRunning
    }

    func requestPermissionsIfNeeded() async -> Bool {
        let speechGranted = await requestSpeechPermission()
        let micGranted = await requestMicrophonePermission()
        return speechGranted && micGranted
    }

    func startTranscription(onUpdate: @escaping (SpeechTranscriptUpdate) -> Void) throws {
        guard !audioEngine.isRunning else { return }
        guard let recognizer = resolveRecognizer(), recognizer.isAvailable else {
            throw NSError(domain: "SpeechService", code: 1, userInfo: [NSLocalizedDescriptionKey: "Speech recognizer unavailable"])
        }
        activeRecognizer = recognizer

        recognitionTask?.cancel()
        recognitionTask = nil

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        if recognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = true
        }
        recognitionRequest = request

        let audioSession = AVAudioSession.sharedInstance()
        try audioSession.setCategory(.record, mode: .measurement, options: [.duckOthers, .allowBluetooth])
        try audioSession.setPreferredSampleRate(44_100)
        try audioSession.setPreferredIOBufferDuration(0.005)
        try audioSession.setActive(true, options: .notifyOthersOnDeactivation)

        let inputNode = audioEngine.inputNode
        let format = inputNode.outputFormat(forBus: 0)
        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            self?.recognitionRequest?.append(buffer)
        }

        audioEngine.prepare()
        try audioEngine.start()

        recognitionTask = recognizer.recognitionTask(with: request) { result, error in
            if let result {
                onUpdate(SpeechTranscriptUpdate(text: result.bestTranscription.formattedString, isFinal: result.isFinal))
                if result.isFinal {
                    self.stopTranscription()
                }
            }

            if error != nil {
                self.stopTranscription()
            }
        }
    }

    func stopTranscription() {
        guard audioEngine.isRunning || recognitionTask != nil else { return }

        audioEngine.stop()
        audioEngine.inputNode.removeTap(onBus: 0)
        recognitionRequest?.endAudio()

        recognitionTask?.cancel()
        recognitionTask = nil
        recognitionRequest = nil
        activeRecognizer = nil

        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func requestSpeechPermission() async -> Bool {
        await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { status in
                continuation.resume(returning: status == .authorized)
            }
        }
    }

    private func requestMicrophonePermission() async -> Bool {
        return await withCheckedContinuation { continuation in
            AVAudioApplication.requestRecordPermission { granted in
                continuation.resume(returning: granted)
            }
        }
    }

    private func resolveRecognizer() -> SFSpeechRecognizer? {
        for locale in recognizerLocales {
            if let recognizer = SFSpeechRecognizer(locale: locale) {
                return recognizer
            }
        }
        return SFSpeechRecognizer()
    }
}
