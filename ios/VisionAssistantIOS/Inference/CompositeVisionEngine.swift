import CoreVideo
import Foundation

final class CompositeVisionEngine: VisionLanguageEngine {
    private let fastVLMMLX: FastVLMMLXEngine?
    private let fastVLMCoreML: FastVLMCoreMLEngine?
    private let fallback = FallbackVisionEngine()
    private(set) var fastVLMDiagnostic: String = ""
    private(set) var fastVLMRuntimeName: String = "Fallback"

    var isFastVLMAvailable: Bool {
        fastVLMMLX != nil || fastVLMCoreML != nil
    }

    init(modelName: String = "FastVLMVisionAssistant") {
        var diagnostics: [String] = []

        do {
            let engine = try FastVLMMLXEngine()
            fastVLMMLX = engine
            fastVLMCoreML = nil
            fastVLMRuntimeName = "FastVLM 1.5B (MLX)"
            fastVLMDiagnostic = "Loaded MLX FastVLM model directory: \(engine.loadedModelDirectory)"
            print("[FastVLM] \(fastVLMDiagnostic)")
            return
        } catch {
            fastVLMMLX = nil
            diagnostics.append("MLX runtime unavailable: \(error.localizedDescription)")
        }

        do {
            let engine = try FastVLMCoreMLEngine(modelName: modelName)
            fastVLMCoreML = engine
            fastVLMRuntimeName = "FastVLM CoreML adapter"
            fastVLMDiagnostic = "Loaded CoreML model: \(engine.loadedModelPath)"
            print("[FastVLM] \(fastVLMDiagnostic)")
            if !diagnostics.isEmpty {
                print("[FastVLM] \(diagnostics.joined(separator: " | "))")
            }
        } catch {
            fastVLMCoreML = nil
            diagnostics.append("CoreML adapter unavailable: \(error.localizedDescription)")
            fastVLMDiagnostic = diagnostics.joined(separator: " | ")
            print("[FastVLM] \(fastVLMDiagnostic)")
        }
    }

    func generateReply(
        from frame: CVPixelBuffer,
        query: String,
        predictedIntent: AssistantIntent
    ) async throws -> AssistantReply {
        if let fastVLMMLX {
            do {
                return try await fastVLMMLX.generateReply(
                    from: frame,
                    query: query,
                    predictedIntent: predictedIntent
                )
            } catch {
                print("[FastVLM] MLX inference failed, checking secondary engine: \(error.localizedDescription)")
            }
        }

        if let fastVLMCoreML {
            do {
                return try await fastVLMCoreML.generateReply(
                    from: frame,
                    query: query,
                    predictedIntent: predictedIntent
                )
            } catch {
                print("[FastVLM] Inference failed, using fallback: \(error.localizedDescription)")
            }
        }

        return try await fallback.generateReply(
            from: frame,
            query: query,
            predictedIntent: predictedIntent
        )
    }
}
