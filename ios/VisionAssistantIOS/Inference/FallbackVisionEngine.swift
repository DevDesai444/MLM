import CoreImage
import CoreVideo
import Foundation
import Vision

final class FallbackVisionEngine: VisionLanguageEngine {
    private let ciContext = CIContext(options: nil)

    func generateReply(
        from frame: CVPixelBuffer,
        query: String,
        predictedIntent: AssistantIntent
    ) async throws -> AssistantReply {
        let textLines = try await detectText(in: frame)
        let brightness = estimateBrightness(in: frame)

        let lowerQuery = query.lowercased()
        var fragments: [String] = []

        if !textLines.isEmpty {
            let sample = textLines.prefix(2).joined(separator: " | ")
            fragments.append("Visible text: \(sample).")
        }

        if brightness > 0.7 {
            fragments.append("Scene lighting is bright.")
        } else if brightness < 0.25 {
            fragments.append("Scene lighting is dim.")
        } else {
            fragments.append("Scene lighting is moderate.")
        }

        if lowerQuery.contains("read") && !textLines.isEmpty {
            fragments.append("I prioritized text reading for this response.")
        } else if lowerQuery.contains("danger") || lowerQuery.contains("safe") {
            fragments.append("I cannot guarantee safety; verify critical conditions directly.")
        } else if lowerQuery.contains("what") || lowerQuery.contains("describe") {
            fragments.append("I am using fallback visual analysis because FastVLM model artifact is not loaded.")
        }

        if fragments.isEmpty {
            fragments.append("No strong visual signal detected. Move camera closer and retry.")
        }

        let shouldSpeak = shouldSpeakReply(query: lowerQuery, textLines: textLines)

        return AssistantReply(
            intent: predictedIntent,
            text: fragments.joined(separator: " "),
            confidence: textLines.isEmpty ? 0.45 : 0.65,
            shouldSpeak: shouldSpeak,
            source: .fallback
        )
    }

    private func shouldSpeakReply(query: String, textLines: [String]) -> Bool {
        if query.contains("read") || query.contains("what") || query.contains("help") {
            return true
        }
        return !textLines.isEmpty
    }

    private func detectText(in frame: CVPixelBuffer) async throws -> [String] {
        try await withCheckedThrowingContinuation { continuation in
            let request = VNRecognizeTextRequest { request, error in
                if let error {
                    continuation.resume(throwing: error)
                    return
                }

                let observations = (request.results as? [VNRecognizedTextObservation]) ?? []
                let lines = observations.compactMap { observation in
                    observation.topCandidates(1).first?.string
                }
                continuation.resume(returning: Array(lines.prefix(4)))
            }

            request.recognitionLevel = .fast
            request.usesLanguageCorrection = true

            let handler = VNImageRequestHandler(cvPixelBuffer: frame, options: [:])
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    try handler.perform([request])
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private func estimateBrightness(in frame: CVPixelBuffer) -> Double {
        let inputImage = CIImage(cvPixelBuffer: frame)
        let extent = inputImage.extent

        guard
            let filter = CIFilter(
                name: "CIAreaAverage",
                parameters: [
                    kCIInputImageKey: inputImage,
                    kCIInputExtentKey: CIVector(cgRect: extent)
                ]
            ),
            let outputImage = filter.outputImage
        else {
            return 0.5
        }

        var pixel = [UInt8](repeating: 0, count: 4)
        ciContext.render(
            outputImage,
            toBitmap: &pixel,
            rowBytes: 4,
            bounds: CGRect(x: 0, y: 0, width: 1, height: 1),
            format: .RGBA8,
            colorSpace: CGColorSpaceCreateDeviceRGB()
        )

        let r = Double(pixel[0]) / 255.0
        let g = Double(pixel[1]) / 255.0
        let b = Double(pixel[2]) / 255.0
        return (0.299 * r) + (0.587 * g) + (0.114 * b)
    }
}
