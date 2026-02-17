import CoreML
import CoreVideo
import Foundation

enum AssistantInferenceError: Error {
    case modelNotFound
    case invalidOutput
    case inferenceFailed(String)
}

extension AssistantInferenceError: LocalizedError {
    var errorDescription: String? {
        switch self {
        case .modelNotFound:
            return "No compatible CoreML model found in app bundle."
        case .invalidOutput:
            return "Model inference returned empty or unsupported output."
        case let .inferenceFailed(message):
            return "Inference failed: \(message)"
        }
    }
}

protocol VisionLanguageEngine {
    func generateReply(
        from frame: CVPixelBuffer,
        query: String,
        predictedIntent: AssistantIntent
    ) async throws -> AssistantReply
}
