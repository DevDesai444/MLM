import Foundation

final class FederatedLearningClient {
    private let endpointURL: URL?
    private let session: URLSession
    private let encoder: JSONEncoder
    private let decoder: JSONDecoder

    init(endpoint: String? = nil, session: URLSession = .shared) {
        if let endpoint, let url = URL(string: endpoint) {
            endpointURL = url
        } else {
            endpointURL = nil
        }
        self.session = session
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        self.encoder = encoder

        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        self.decoder = decoder
    }

    func pushLocalUpdate(_ update: FederatedIntentUpdate) async throws -> FederatedPushResponse? {
        guard let endpointURL else {
            return nil
        }

        var request = URLRequest(url: endpointURL)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 15
        request.httpBody = try encoder.encode(update)

        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            throw NSError(domain: "FederatedLearningClient", code: 1, userInfo: [NSLocalizedDescriptionKey: "Federated update rejected"])
        }

        return try? decoder.decode(FederatedPushResponse.self, from: data)
    }
}
