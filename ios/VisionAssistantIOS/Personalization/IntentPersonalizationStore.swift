import Foundation

actor IntentPersonalizationStore {
    private struct StoreState: Codable {
        var exampleCount: Int
        var intentTokenWeights: [String: [String: Double]]
    }

    private let fileURL: URL
    private var exampleCount = 0
    private var intentTokenWeights: [String: [String: Double]]

    init(filename: String = "intent_personalization.json") {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        let directory = appSupport.appendingPathComponent("VisionAssistant", isDirectory: true)
        try? FileManager.default.createDirectory(
            at: directory,
            withIntermediateDirectories: true,
            attributes: nil
        )

        fileURL = directory.appendingPathComponent(filename)
        intentTokenWeights = Dictionary(uniqueKeysWithValues: AssistantIntent.allCases.map { ($0.rawValue, [:]) })

        if let state = Self.loadState(from: fileURL) {
            exampleCount = state.exampleCount
            intentTokenWeights = state.intentTokenWeights
        }
    }

    func predictIntent(for query: String) -> AssistantIntent {
        let tokens = tokenize(query)
        if tokens.isEmpty {
            return .generalChat
        }

        var bestIntent = AssistantIntent.generalChat
        var bestScore = -Double.greatestFiniteMagnitude

        for intent in AssistantIntent.allCases {
            let score = score(tokens: tokens, intent: intent)
            if score > bestScore {
                bestScore = score
                bestIntent = intent
            }
        }

        return bestIntent
    }

    func reinforce(intent: AssistantIntent, query: String, delta: Double = 1.0) {
        let tokens = tokenize(query)
        guard !tokens.isEmpty else { return }

        for token in tokens {
            intentTokenWeights[intent.rawValue, default: [:]][token, default: 0.0] += delta
        }

        exampleCount += 1
        persistToDisk()
    }

    func exportLocalUpdate(deviceID: String) -> FederatedIntentUpdate {
        FederatedIntentUpdate(
            deviceID: deviceID,
            exampleCount: exampleCount,
            intentTokenWeights: intentTokenWeights,
            sentAt: Date()
        )
    }

    func applyGlobalModel(_ model: FederatedGlobalIntentModel) {
        intentTokenWeights = model.intentTokenWeights
        exampleCount = max(exampleCount, model.totalExamples)
        persistToDisk()
    }

    func localExampleCount() -> Int {
        exampleCount
    }

    private func score(tokens: [String], intent: AssistantIntent) -> Double {
        var score = prior(intent: intent, tokens: tokens)
        let weights = intentTokenWeights[intent.rawValue, default: [:]]
        for token in tokens {
            score += weights[token, default: 0.0]
        }
        return score
    }

    private func prior(intent: AssistantIntent, tokens: [String]) -> Double {
        let joined = tokens.joined(separator: " ")

        switch intent {
        case .readText:
            return containsAny(joined, keywords: ["read", "text", "label", "sign", "document"]) ? 1.0 : 0.0
        case .describeScene:
            return containsAny(joined, keywords: ["describe", "scene", "around", "look"]) ? 0.8 : 0.0
        case .findObject:
            return containsAny(joined, keywords: ["find", "where", "locate", "object"]) ? 0.9 : 0.0
        case .answerQuestion:
            return containsAny(joined, keywords: ["what", "why", "how", "is this", "are there"]) ? 0.7 : 0.0
        case .safetyAlert:
            return containsAny(joined, keywords: ["danger", "safe", "hazard", "alert", "emergency"]) ? 1.2 : 0.0
        case .generalChat:
            return 0.1
        }
    }

    private func tokenize(_ text: String) -> [String] {
        text.lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty && $0.count > 1 }
    }

    private func containsAny(_ text: String, keywords: [String]) -> Bool {
        keywords.contains { text.contains($0) }
    }

    private static func loadState(from fileURL: URL) -> StoreState? {
        guard let data = try? Data(contentsOf: fileURL) else {
            return nil
        }

        guard let state = try? JSONDecoder().decode(StoreState.self, from: data) else {
            return nil
        }

        return state
    }

    private func persistToDisk() {
        let state = StoreState(exampleCount: exampleCount, intentTokenWeights: intentTokenWeights)
        guard let data = try? JSONEncoder().encode(state) else {
            return
        }
        try? data.write(to: fileURL, options: [.atomic])
    }
}
