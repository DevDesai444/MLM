import SwiftUI
import UIKit

struct ContentView: View {
    @ObservedObject var viewModel: AssistantViewModel
    @FocusState private var queryFocused: Bool
    @StateObject private var keyboardObserver = KeyboardObserver()
    private let composerPeach = Color(red: 0.91, green: 0.66, blue: 0.62)
    private let composerPeachDeep = Color(red: 0.88, green: 0.62, blue: 0.58)

    var body: some View {
        GeometryReader { proxy in
            let metrics = ComposerMetrics(for: proxy.size, bottomInset: proxy.safeAreaInsets.bottom)
            let keyboardHeight = keyboardObserver.visibleHeight(bottomInset: proxy.safeAreaInsets.bottom)
            let composerBottomPadding = max(metrics.restBottomPadding, keyboardHeight + metrics.keyboardGap)

            ZStack(alignment: .bottom) {
                CameraPreviewView(session: viewModel.cameraService.session)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .ignoresSafeArea()

                LinearGradient(
                    colors: [
                        Color.black.opacity(0.12),
                        Color.black.opacity(0.0),
                        Color.black.opacity(0.20)
                    ],
                    startPoint: .top,
                    endPoint: .bottom
                )
                .ignoresSafeArea()

                messageComposerBar(metrics: metrics)
                    .padding(.horizontal, metrics.outerHorizontalPadding)
                    .padding(.bottom, composerBottomPadding)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .ignoresSafeArea(.keyboard, edges: .bottom)
            .contentShape(Rectangle())
            .onTapGesture { queryFocused = false }
            .animation(.spring(response: 0.30, dampingFraction: 0.90), value: keyboardHeight)
            .animation(.spring(response: 0.26, dampingFraction: 0.88), value: queryFocused)
        }
    }

    private func messageComposerBar(metrics: ComposerMetrics) -> some View {
        HStack(spacing: metrics.innerRowSpacing) {
            Button {
                queryFocused = false
                viewModel.toggleCamera()
            } label: {
                ZStack {
                    Circle()
                        .fill(Color.black.opacity(0.92))
                        .overlay(
                            Circle()
                                .stroke(
                                    viewModel.usingFrontCamera ? Color.white.opacity(0.72) : Color.clear,
                                    lineWidth: 1.2
                                )
                        )
                    Image(systemName: viewModel.usingFrontCamera ? "camera.rotate.fill" : "camera.fill")
                        .font(.system(size: metrics.cameraIconSize, weight: .semibold))
                        .foregroundColor(.white)
                }
                .frame(width: metrics.cameraButtonSize, height: metrics.cameraButtonSize)
            }

            Rectangle()
                .fill(Color.white.opacity(0.55))
                .frame(width: 2, height: metrics.dividerHeight)
                .clipShape(Capsule())

            TextField(
                "",
                text: $viewModel.manualQuery,
                prompt: Text("Message...")
                    .foregroundColor(Color.white.opacity(0.50))
            )
                .focused($queryFocused)
                .textInputAutocapitalization(.sentences)
                .disableAutocorrection(false)
                .font(.system(size: metrics.inputFontSize, weight: .medium, design: .rounded))
                .foregroundColor(Color.white.opacity(0.92))
                .submitLabel(.send)
                .onSubmit {
                    queryFocused = false
                    viewModel.submitManualQuery()
                }
                .tint(Color.white.opacity(0.95))
                .layoutPriority(1)

            HStack(spacing: metrics.trailingIconSpacing) {
                composerIconButton(
                    systemName: viewModel.isListening ? "mic.fill" : "mic",
                    active: viewModel.isListening,
                    metrics: metrics
                ) {
                    queryFocused = false
                    viewModel.toggleListening()
                }

                composerIconButton(
                    systemName: viewModel.continuousModeEnabled ? "photo.on.rectangle.angled" : "photo",
                    active: viewModel.continuousModeEnabled,
                    metrics: metrics
                ) {
                    queryFocused = false
                    viewModel.toggleContinuousMode()
                }

                composerIconButton(systemName: "plus", active: false, metrics: metrics) {
                    queryFocused = false
                    viewModel.submitManualQuery()
                }
            }
        }
        .padding(.horizontal, metrics.barHorizontalPadding)
        .padding(.vertical, metrics.barVerticalPadding)
        .background(
            RoundedRectangle(cornerRadius: metrics.cornerRadius, style: .continuous)
                .fill(
                    LinearGradient(
                        colors: [
                            composerPeach.opacity(0.98),
                            composerPeachDeep.opacity(0.96)
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
                .overlay(
                    RoundedRectangle(cornerRadius: metrics.cornerRadius, style: .continuous)
                        .stroke(Color.white.opacity(0.38), lineWidth: 1)
                )
                .shadow(color: Color.black.opacity(0.24), radius: metrics.shadowRadius, x: 0, y: 6)
        )
    }

    private func composerIconButton(
        systemName: String,
        active: Bool,
        metrics: ComposerMetrics,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: metrics.trailingIconFontSize, weight: .regular))
                .foregroundColor(active ? Color.white : Color.black.opacity(0.92))
                .frame(width: metrics.trailingIconFrame, height: metrics.trailingIconFrame)
                .background(
                    Circle()
                        .fill(active ? Color.black.opacity(0.88) : Color.clear)
                )
        }
    }

    private struct ComposerMetrics {
        let outerHorizontalPadding: CGFloat
        let restBottomPadding: CGFloat
        let keyboardGap: CGFloat
        let innerRowSpacing: CGFloat
        let cameraButtonSize: CGFloat
        let cameraIconSize: CGFloat
        let dividerHeight: CGFloat
        let inputFontSize: CGFloat
        let trailingIconFontSize: CGFloat
        let trailingIconFrame: CGFloat
        let trailingIconSpacing: CGFloat
        let barHorizontalPadding: CGFloat
        let barVerticalPadding: CGFloat
        let cornerRadius: CGFloat
        let shadowRadius: CGFloat

        init(for size: CGSize, bottomInset: CGFloat) {
            let widthScale = min(max(size.width / 430.0, 0.80), 1.20)
            let heightScale = min(max(size.height / 932.0, 0.80), 1.14)
            let scale = min(widthScale, heightScale)

            outerHorizontalPadding = max(12, size.width * 0.035)
            restBottomPadding = bottomInset + (10 * scale)
            keyboardGap = 8 * scale

            innerRowSpacing = 12 * scale
            cameraButtonSize = 48 * scale
            cameraIconSize = 19 * scale
            dividerHeight = 34 * scale

            inputFontSize = 16.5 * scale
            trailingIconFontSize = 29 * scale
            trailingIconFrame = 34 * scale
            trailingIconSpacing = 12 * scale

            barHorizontalPadding = 12 * scale
            barVerticalPadding = 9 * scale
            cornerRadius = 34 * scale
            shadowRadius = 16 * scale
        }
    }
}

private final class KeyboardObserver: ObservableObject {
    @Published private(set) var keyboardHeight: CGFloat = 0
    private var notificationTokens: [NSObjectProtocol] = []

    init() {
        let center = NotificationCenter.default
        notificationTokens.append(
            center.addObserver(
                forName: UIResponder.keyboardWillChangeFrameNotification,
                object: nil,
                queue: .main
            ) { [weak self] notification in
                self?.handle(notification: notification)
            }
        )
        notificationTokens.append(
            center.addObserver(
                forName: UIResponder.keyboardWillHideNotification,
                object: nil,
                queue: .main
            ) { [weak self] _ in
                self?.keyboardHeight = 0
            }
        )
    }

    deinit {
        let center = NotificationCenter.default
        for token in notificationTokens {
            center.removeObserver(token)
        }
    }

    func visibleHeight(bottomInset: CGFloat) -> CGFloat {
        max(0, keyboardHeight - bottomInset)
    }

    private func handle(notification: Notification) {
        guard
            let frame = notification.userInfo?[UIResponder.keyboardFrameEndUserInfoKey] as? CGRect,
            let windowScene = UIApplication.shared.connectedScenes.first as? UIWindowScene,
            let window = windowScene.windows.first
        else {
            keyboardHeight = 0
            return
        }

        let keyboardTop = frame.minY
        let visible = max(0, window.bounds.height - keyboardTop)
        keyboardHeight = visible
    }
}
