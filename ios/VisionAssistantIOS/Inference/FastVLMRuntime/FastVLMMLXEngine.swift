import CoreImage
import CoreVideo
import Foundation
import MLX
import MLXLMCommon
import MLXRandom
import MLXVLM

private func resolveBundledFastVLMDirectory() -> URL? {
    let bundle = Bundle.main

    if let config = bundle.url(forResource: "config", withExtension: "json") {
        return config.deletingLastPathComponent()
    }

    let candidateSubdirectories = ["FastVLM/model", "model", "FastVLM"]
    for subdirectory in candidateSubdirectories {
        if let config = bundle.url(forResource: "config", withExtension: "json", subdirectory: subdirectory) {
            return config.deletingLastPathComponent()
        }
    }

    return nil
}

private enum FastVLMRegistry {
    private static let lock = NSLock()
    private static var isRegistered = false

    static func registerIfNeeded() {
        lock.lock()
        defer { lock.unlock() }
        guard !isRegistered else { return }
        FastVLM.register(modelFactory: VLMModelFactory.shared)
        isRegistered = true
    }
}

private actor FastVLMRuntime {
    enum LoadState {
        case idle
        case loaded(ModelContainer)
    }

    private let modelDirectory: URL
    private var loadState: LoadState = .idle
    private let generateParameters = GenerateParameters(temperature: 0.0)
    private let maxTokens = 160

    init(modelDirectory: URL) {
        self.modelDirectory = modelDirectory
    }

    private func load() async throws -> ModelContainer {
        switch loadState {
        case .loaded(let container):
            return container
        case .idle:
            MLX.GPU.set(cacheLimit: 20 * 1024 * 1024)
            let configuration = ModelConfiguration(directory: modelDirectory)
            let container = try await VLMModelFactory.shared.loadContainer(configuration: configuration)
            loadState = .loaded(container)
            return container
        }
    }

    func generate(prompt: String, frame: CVPixelBuffer) async throws -> String {
        let container = try await load()
        MLXRandom.seed(UInt64(Date.timeIntervalSinceReferenceDate * 1000))

        let userInput = UserInput(
            prompt: .text(prompt),
            images: [.ciImage(CIImage(cvPixelBuffer: frame))]
        )

        let result = try await container.perform { context in
            let input = try await context.processor.prepare(input: userInput)
            let generated = try MLXLMCommon.generate(
                input: input,
                parameters: self.generateParameters,
                context: context
            ) { tokens in
                tokens.count >= self.maxTokens ? .stop : .more
            }
            return generated.output
        }

        return result
    }
}

final class FastVLMMLXEngine: VisionLanguageEngine {
    let loadedModelDirectory: String
    private let runtime: FastVLMRuntime

    init() throws {
        FastVLMRegistry.registerIfNeeded()

        guard let modelDirectory = resolveBundledFastVLMDirectory() else {
            throw AssistantInferenceError.modelNotFound
        }

        loadedModelDirectory = modelDirectory.lastPathComponent
        runtime = FastVLMRuntime(modelDirectory: modelDirectory)
    }

    func generateReply(
        from frame: CVPixelBuffer,
        query: String,
        predictedIntent: AssistantIntent
    ) async throws -> AssistantReply {
        let prompt = buildPrompt(query: query, intent: predictedIntent)
        let response = try await runtime.generate(prompt: prompt, frame: frame)
        let text = response.trimmingCharacters(in: .whitespacesAndNewlines)

        guard !text.isEmpty else {
            throw AssistantInferenceError.invalidOutput
        }

        return AssistantReply(
            intent: predictedIntent,
            text: text,
            confidence: 0.92,
            shouldSpeak: true,
            source: .fastVLM
        )
    }

    private func buildPrompt(query: String, intent: AssistantIntent) -> String {
        """
        You are an on-device vision assistant.
        Intent: \(intent.rawValue)
        User query: \(query)
        Respond conversationally in under 2 short sentences.
        """
    }
}
