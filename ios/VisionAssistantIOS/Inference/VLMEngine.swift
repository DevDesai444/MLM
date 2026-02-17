import CoreML
import CoreVideo
import Foundation

enum AssistantInferenceError: Error {
    case modelNotFound
    case invalidOutput
    case inferenceFailed(String)
}

protocol VisionLanguageEngine {
    func generateReply(
        from frame: CVPixelBuffer,
        query: String,
        predictedIntent: AssistantIntent
    ) async throws -> AssistantReply
}
