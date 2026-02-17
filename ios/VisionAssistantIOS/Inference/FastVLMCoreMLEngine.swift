import CoreML
import CoreVideo
import Foundation

final class FastVLMCoreMLEngine: VisionLanguageEngine {
    private let model: MLModel
    private let modelURL: URL
    private let queue = DispatchQueue(label: "fastvlm.coreml.inference", qos: .userInitiated)

    var loadedModelPath: String {
        modelURL.lastPathComponent
    }

    init(modelName: String = "FastVLMVisionAssistant") throws {
        let config = MLModelConfiguration()
        config.computeUnits = .all

        guard let url = Self.resolveModelURL(preferredName: modelName) else {
            throw AssistantInferenceError.modelNotFound
        }

        modelURL = url
        model = try MLModel(contentsOf: url, configuration: config)
    }

    func generateReply(
        from frame: CVPixelBuffer,
        query: String,
        predictedIntent: AssistantIntent
    ) async throws -> AssistantReply {
        let prompt = buildPrompt(query: query, intent: predictedIntent)

        return try await withCheckedThrowingContinuation { continuation in
            queue.async {
                do {
                    let provider = try self.buildInputProvider(frame: frame, prompt: prompt)

                    let output = try self.model.prediction(from: provider)
                    let text = self.extractText(from: output)

                    guard let text, !text.isEmpty else {
                        throw AssistantInferenceError.invalidOutput
                    }

                    let shouldSpeak = self.extractShouldSpeak(from: output) ?? true
                    let confidence = output.featureValue(for: "confidence")?.doubleValue ?? 0.9

                    continuation.resume(
                        returning: AssistantReply(
                            intent: predictedIntent,
                            text: text,
                            confidence: confidence,
                            shouldSpeak: shouldSpeak,
                            source: .fastVLM
                        )
                    )
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private func buildPrompt(query: String, intent: AssistantIntent) -> String {
        "Intent=\(intent.rawValue). UserQuery=\(query). Provide concise spoken response."
    }

    private func buildInputProvider(frame: CVPixelBuffer, prompt: String) throws -> MLDictionaryFeatureProvider {
        let inputDescriptions = model.modelDescription.inputDescriptionsByName
        guard !inputDescriptions.isEmpty else {
            throw AssistantInferenceError.inferenceFailed("Model has no input descriptions")
        }

        guard let imageKey = imageInputKey(from: inputDescriptions) else {
            throw AssistantInferenceError.inferenceFailed(
                "No image input found. Inputs: \(inputDescriptions.keys.sorted())"
            )
        }

        guard let promptKey = promptInputKey(from: inputDescriptions) else {
            throw AssistantInferenceError.inferenceFailed(
                "No text input found. Inputs: \(inputDescriptions.keys.sorted())"
            )
        }

        guard inputDescriptions[imageKey]?.type == .image else {
            throw AssistantInferenceError.inferenceFailed(
                "Image input '\(imageKey)' is not MLFeatureType.image"
            )
        }
        guard inputDescriptions[promptKey]?.type == .string else {
            throw AssistantInferenceError.inferenceFailed(
                "Prompt input '\(promptKey)' is not MLFeatureType.string"
            )
        }

        return try MLDictionaryFeatureProvider(dictionary: [
            imageKey: MLFeatureValue(pixelBuffer: frame),
            promptKey: MLFeatureValue(string: prompt)
        ])
    }

    private func imageInputKey(from inputs: [String: MLFeatureDescription]) -> String? {
        let preferred = ["image", "input_image", "pixel_buffer", "input"]
        if let key = preferred.first(where: { inputs[$0]?.type == .image }) {
            return key
        }
        return inputs.first(where: { $0.value.type == .image })?.key
    }

    private func promptInputKey(from inputs: [String: MLFeatureDescription]) -> String? {
        let preferred = ["prompt", "text", "query", "instruction"]
        if let key = preferred.first(where: { inputs[$0]?.type == .string }) {
            return key
        }
        return inputs.first(where: { $0.value.type == .string })?.key
    }

    private func extractText(from output: MLFeatureProvider) -> String? {
        let preferred = ["response", "text", "generated_text", "output", "answer"]
        for key in preferred {
            if let text = output.featureValue(for: key)?.stringValue, !text.isEmpty {
                return text
            }
        }

        for key in output.featureNames {
            if let value = output.featureValue(for: key), value.type == .string {
                let text = value.stringValue ?? ""
                if !text.isEmpty {
                    return text
                }
            }
        }
        return nil
    }

    private func extractShouldSpeak(from output: MLFeatureProvider) -> Bool? {
        let keys = ["should_speak", "shouldSpeak", "speak"]
        for key in keys {
            guard let value = output.featureValue(for: key) else { continue }
            switch value.type {
            case .int64:
                return value.int64Value != 0
            case .double:
                return value.doubleValue > 0.5
            default:
                continue
            }
        }
        return nil
    }

    private static func resolveModelURL(preferredName: String) -> URL? {
        let bundle = Bundle.main

        if let exactCompiled = bundle.url(forResource: preferredName, withExtension: "mlmodelc") {
            return exactCompiled
        }

        if let exactRaw = bundle.url(forResource: preferredName, withExtension: "mlmodel"),
           let compiled = try? MLModel.compileModel(at: exactRaw) {
            return compiled
        }

        if let exactPackage = bundle.url(forResource: preferredName, withExtension: "mlpackage"),
           let compiled = try? MLModel.compileModel(at: exactPackage) {
            return compiled
        }

        if let compiledCandidates = bundle.urls(forResourcesWithExtension: "mlmodelc", subdirectory: nil),
           let candidate = selectCandidate(from: compiledCandidates, preferredName: preferredName) {
            return candidate
        }

        if let rawCandidates = bundle.urls(forResourcesWithExtension: "mlmodel", subdirectory: nil),
           let candidate = selectCandidate(from: rawCandidates, preferredName: preferredName),
           let compiled = try? MLModel.compileModel(at: candidate) {
            return compiled
        }

        if let packageCandidates = bundle.urls(forResourcesWithExtension: "mlpackage", subdirectory: nil),
           let candidate = selectCandidate(from: packageCandidates, preferredName: preferredName),
           let compiled = try? MLModel.compileModel(at: candidate) {
            return compiled
        }

        return nil
    }

    private static func selectCandidate(from urls: [URL], preferredName: String) -> URL? {
        let normalizedPreferred = preferredName.lowercased()

        if let exact = urls.first(where: { url in
            url.deletingPathExtension().lastPathComponent.lowercased() == normalizedPreferred
        }) {
            return exact
        }

        if let fastCandidate = urls.first(where: { url in
            url.lastPathComponent.lowercased().contains("fastvlm")
        }) {
            return fastCandidate
        }

        return urls.first
    }
}
