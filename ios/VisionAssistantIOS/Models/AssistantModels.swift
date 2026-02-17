import Foundation

enum AssistantIntent: String, CaseIterable, Codable {
    case describeScene = "describe_scene"
    case readText = "read_text"
    case findObject = "find_object"
    case answerQuestion = "answer_question"
    case safetyAlert = "safety_alert"
    case generalChat = "general_chat"
}

enum ReplySource: String, Codable {
    case fastVLM = "fastvlm"
    case fallback = "fallback"
}

struct AssistantReply: Codable {
    let intent: AssistantIntent
    let text: String
    let confidence: Double
    let shouldSpeak: Bool
    let source: ReplySource
}

struct SpeechTranscriptUpdate {
    let text: String
    let isFinal: Bool
}
