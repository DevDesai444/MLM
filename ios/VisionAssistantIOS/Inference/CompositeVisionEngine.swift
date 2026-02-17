import CoreVideo
import Foundation

final class CompositeVisionEngine: VisionLanguageEngine {
    private let fastVLM: FastVLMCoreMLEngine?
    private let fallback = FallbackVisionEngine()

    var isFastVLMAvailable: Bool {
        fastVLM != nil
    }

    init(modelName: String = "FastVLMVisionAssistant") {
        fastVLM = try? FastVLMCoreMLEngine(modelName: modelName)
    }

    func generateReply(
        from frame: CVPixelBuffer,
        query: String,
        predictedIntent: AssistantIntent
    ) async throws -> AssistantReply {
        if let fastVLM {
            do {
                return try await fastVLM.generateReply(
                    from: frame,
                    query: query,
                    predictedIntent: predictedIntent
                )
            } catch {
                return try await fallback.generateReply(
                    from: frame,
                    query: query,
                    predictedIntent: predictedIntent
                )
            }
        }

        return try await fallback.generateReply(
            from: frame,
            query: query,
            predictedIntent: predictedIntent
        )
    }
}
