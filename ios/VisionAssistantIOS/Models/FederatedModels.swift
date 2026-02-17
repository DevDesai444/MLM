import Foundation

struct FederatedIntentUpdate: Codable {
    let deviceID: String
    let exampleCount: Int
    let intentTokenWeights: [String: [String: Double]]
    let sentAt: Date

    enum CodingKeys: String, CodingKey {
        case deviceID = "device_id"
        case exampleCount = "example_count"
        case intentTokenWeights = "intent_token_weights"
        case sentAt = "sent_at"
    }
}

struct FederatedGlobalIntentModel: Codable {
    let intentTokenWeights: [String: [String: Double]]
    let totalExamples: Int
    let generatedAt: Date

    enum CodingKeys: String, CodingKey {
        case intentTokenWeights = "intent_token_weights"
        case totalExamples = "total_examples"
        case generatedAt = "generated_at"
    }
}

struct FederatedPushResponse: Codable {
    let accepted: Bool
    let message: String
    let globalModel: FederatedGlobalIntentModel?

    enum CodingKeys: String, CodingKey {
        case accepted
        case message
        case globalModel = "global_model"
    }
}
