import SwiftUI

struct ContentView: View {
    @ObservedObject var viewModel: AssistantViewModel
    @FocusState private var queryFocused: Bool
    private let composerPeach = Color(red: 0.91, green: 0.66, blue: 0.62)
    private let composerPeachDeep = Color(red: 0.86, green: 0.62, blue: 0.58)

    var body: some View {
        GeometryReader { proxy in
            let metrics = ComposerMetrics(for: proxy.size.width, bottomInset: proxy.safeAreaInsets.bottom)

            ZStack {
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
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .overlay(alignment: .bottom) {
                composerContainer(metrics: metrics)
            }
            .contentShape(Rectangle())
            .onTapGesture {
                queryFocused = false
            }
        }
    }

    private func composerContainer(metrics: ComposerMetrics) -> some View {
        VStack(spacing: metrics.stackSpacing) {
            messageComposerBar(metrics: metrics)
        }
        .padding(.horizontal, metrics.outerHorizontalPadding)
        .padding(.top, metrics.outerTopPadding)
        .padding(.bottom, queryFocused ? metrics.focusedBottomPadding : metrics.restBottomPadding)
        .animation(.spring(response: 0.26, dampingFraction: 0.9), value: queryFocused)
    }

    private func messageComposerBar(metrics: ComposerMetrics) -> some View {
        HStack(spacing: metrics.innerRowSpacing) {
            Button {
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

            TextField("Message...", text: $viewModel.manualQuery)
                .focused($queryFocused)
                .textInputAutocapitalization(.sentences)
                .disableAutocorrection(false)
                .font(.system(size: metrics.inputFontSize, weight: .medium, design: .rounded))
                .foregroundColor(Color.black.opacity(0.72))
                .submitLabel(.send)
                .onSubmit {
                    queryFocused = false
                    viewModel.submitManualQuery()
                }
                .tint(Color.black.opacity(0.75))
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

                composerIconButton(systemName: "plus.circle", active: false, metrics: metrics) {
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
        let stackSpacing: CGFloat
        let outerHorizontalPadding: CGFloat
        let outerTopPadding: CGFloat
        let focusedBottomPadding: CGFloat
        let restBottomPadding: CGFloat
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

        init(for screenWidth: CGFloat, bottomInset: CGFloat) {
            let scale = min(max(screenWidth / 430.0, 0.82), 1.20)

            stackSpacing = 10 * scale
            outerHorizontalPadding = max(10, screenWidth * 0.028)
            outerTopPadding = 6 * scale
            focusedBottomPadding = bottomInset + (6 * scale)
            restBottomPadding = bottomInset + (10 * scale)

            innerRowSpacing = 12 * scale
            cameraButtonSize = 50 * scale
            cameraIconSize = 19 * scale
            dividerHeight = 34 * scale

            inputFontSize = 17 * scale
            trailingIconFontSize = 30 * scale
            trailingIconFrame = 34 * scale
            trailingIconSpacing = 14 * scale

            barHorizontalPadding = 10 * scale
            barVerticalPadding = 9 * scale
            cornerRadius = 34 * scale
            shadowRadius = 16 * scale
        }
    }
}
