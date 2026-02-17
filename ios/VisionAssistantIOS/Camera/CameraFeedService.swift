import AVFoundation
import Foundation

final class CameraFeedService: NSObject, ObservableObject {
    @Published private(set) var latestPixelBuffer: CVPixelBuffer?
    private(set) var currentPosition: AVCaptureDevice.Position = .back

    let session = AVCaptureSession()

    private let outputQueue = DispatchQueue(label: "camera.frame.output", qos: .userInitiated)
    private var isConfigured = false
    private var videoInput: AVCaptureDeviceInput?
    private var videoOutput: AVCaptureVideoDataOutput?

    func requestPermissionIfNeeded() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            return true
        case .notDetermined:
            return await withCheckedContinuation { continuation in
                AVCaptureDevice.requestAccess(for: .video) { granted in
                    continuation.resume(returning: granted)
                }
            }
        default:
            return false
        }
    }

    func start() {
        configureSessionIfNeeded()
        guard !session.isRunning else { return }
        outputQueue.async { [weak self] in
            self?.session.startRunning()
        }
    }

    func stop() {
        guard session.isRunning else { return }
        outputQueue.async { [weak self] in
            self?.session.stopRunning()
        }
    }

    func toggleCamera() -> AVCaptureDevice.Position {
        outputQueue.sync { [weak self] in
            guard let self else { return .back }
            return self.switchCameraConfiguration()
        }
    }

    private func configureSessionIfNeeded() {
        guard !isConfigured else { return }

        session.beginConfiguration()
        session.sessionPreset = .high

        guard let input = buildInput(for: currentPosition), session.canAddInput(input) else {
            session.commitConfiguration()
            return
        }
        session.addInput(input)
        videoInput = input

        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        output.setSampleBufferDelegate(self, queue: outputQueue)

        guard session.canAddOutput(output) else {
            session.commitConfiguration()
            return
        }
        session.addOutput(output)
        videoOutput = output
        configureConnection(output.connection(with: .video))

        session.commitConfiguration()
        isConfigured = true
    }

    private func switchCameraConfiguration() -> AVCaptureDevice.Position {
        guard isConfigured else {
            return currentPosition
        }

        let targetPosition: AVCaptureDevice.Position = currentPosition == .back ? .front : .back
        guard let newInput = buildInput(for: targetPosition) else {
            return currentPosition
        }

        session.beginConfiguration()

        if let currentInput = videoInput {
            session.removeInput(currentInput)
        }

        if session.canAddInput(newInput) {
            session.addInput(newInput)
            videoInput = newInput
            currentPosition = targetPosition
        } else if let previousInput = videoInput, session.canAddInput(previousInput) {
            session.addInput(previousInput)
        }

        configureConnection(videoOutput?.connection(with: .video))
        session.commitConfiguration()

        return currentPosition
    }

    private func buildInput(for position: AVCaptureDevice.Position) -> AVCaptureDeviceInput? {
        guard
            let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position),
            let input = try? AVCaptureDeviceInput(device: camera)
        else {
            return nil
        }
        return input
    }

    private func configureConnection(_ connection: AVCaptureConnection?) {
        guard let connection else { return }
        if connection.isVideoRotationAngleSupported(90) {
            connection.videoRotationAngle = 90
        }
        if connection.isVideoMirroringSupported {
            connection.isVideoMirrored = currentPosition == .front
        }
    }
}

extension CameraFeedService: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }

        DispatchQueue.main.async { [weak self] in
            self?.latestPixelBuffer = pixelBuffer
        }
    }
}
