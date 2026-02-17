import CoreML
import CoreVideo
import Foundation

final class FastVLMCoreMLEngine: VisionLanguageEngine {
    private let model: MLModel
    private let queue = DispatchQueue(label: "fastvlm.coreml.inference", qos: .userInitiated)

    init(modelName: String = "FastVLMVisionAssistant") throws {
        let config = MLModelConfiguration()
        config.computeUnits = .all

        guard let url = Bundle.main.url(forResource: modelName, withExtension: "mlmodelc") else {
            throw AssistantInferenceError.modelNotFound
        }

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
                    let provider = try MLDictionaryFeatureProvider(dictionary: [
                        "image": MLFeatureValue(pixelBuffer: frame),
                        "prompt": MLFeatureValue(string: prompt)
                    ])

                    let output = try self.model.prediction(from: provider)
                    let text = output.featureValue(for: "response")?.stringValue
                        ?? output.featureValue(for: "text")?.stringValue

                    guard let text, !text.isEmpty else {
                        throw AssistantInferenceError.invalidOutput
                    }

                    let shouldSpeak = output.featureValue(for: "should_speak")?.int64Value == 1
                        || output.featureValue(for: "shouldSpeak")?.int64Value == 1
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
}
