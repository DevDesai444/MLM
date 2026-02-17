import CoreVideo
import Foundation

final class CompositeVisionEngine: VisionLanguageEngine {
    private let fastVLM: FastVLMCoreMLEngine?
    private let fallback = FallbackVisionEngine()
    private(set) var fastVLMDiagnostic: String = ""

    var isFastVLMAvailable: Bool {
        fastVLM != nil
    }

    init(modelName: String = "FastVLMVisionAssistant") {
        do {
            let engine = try FastVLMCoreMLEngine(modelName: modelName)
            fastVLM = engine
            fastVLMDiagnostic = "Loaded CoreML model: \(engine.loadedModelPath)"
            print("[FastVLM] \(fastVLMDiagnostic)")
        } catch {
            fastVLM = nil
            fastVLMDiagnostic = "Unavailable: \(error.localizedDescription)"
            print("[FastVLM] \(fastVLMDiagnostic)")
        }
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
                print("[FastVLM] Inference failed, using fallback: \(error.localizedDescription)")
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
