import SwiftUI

struct ContentView: View {
    @ObservedObject var viewModel: AssistantViewModel
    @FocusState private var queryFocused: Bool
    private let composerPeach = Color(red: 0.91, green: 0.66, blue: 0.62)

    var body: some View {
        ZStack {
            CameraPreviewView(session: viewModel.cameraService.session)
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
        .safeAreaInset(edge: .bottom, spacing: 0) {
            composerContainer
        }
        .onTapGesture {
            queryFocused = false
        }
    }

    private var composerContainer: some View {
        VStack(spacing: 10) {
            messageComposerBar
        }
        .padding(.horizontal, 12)
        .padding(.top, 6)
        .padding(.bottom, queryFocused ? 4 : 10)
        .animation(.spring(response: 0.26, dampingFraction: 0.9), value: queryFocused)
    }

    private var messageComposerBar: some View {
        HStack(spacing: 12) {
            Button {
                viewModel.toggleCamera()
            } label: {
                ZStack {
                    Circle()
                        .fill(Color.black.opacity(0.92))
                    Image(systemName: viewModel.usingFrontCamera ? "camera.rotate.fill" : "camera.fill")
                        .font(.system(size: 19, weight: .semibold))
                        .foregroundColor(.white)
                }
                .frame(width: 50, height: 50)
            }

            Rectangle()
                .fill(Color.white.opacity(0.55))
                .frame(width: 2, height: 34)
                .clipShape(Capsule())

            TextField("Message...", text: $viewModel.manualQuery)
                .focused($queryFocused)
                .textInputAutocapitalization(.sentences)
                .disableAutocorrection(false)
                .font(.system(size: 17, weight: .medium, design: .rounded))
                .foregroundColor(Color.black.opacity(0.72))
                .submitLabel(.send)
                .onSubmit {
                    queryFocused = false
                    viewModel.submitManualQuery()
                }
                .tint(Color.black.opacity(0.75))

            HStack(spacing: 14) {
                composerIconButton(
                    systemName: viewModel.isListening ? "mic.fill" : "mic",
                    active: viewModel.isListening
                ) {
                    queryFocused = false
                    viewModel.toggleListening()
                }

                composerIconButton(
                    systemName: viewModel.continuousModeEnabled ? "photo.on.rectangle.angled" : "photo",
                    active: viewModel.continuousModeEnabled
                ) {
                    queryFocused = false
                    viewModel.toggleContinuousMode()
                }

                composerIconButton(systemName: "plus.circle", active: false) {
                    queryFocused = false
                    viewModel.submitManualQuery()
                }
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 9)
        .background(
            RoundedRectangle(cornerRadius: 34, style: .continuous)
                .fill(
                    LinearGradient(
                        colors: [
                            composerPeach.opacity(0.98),
                            Color(red: 0.86, green: 0.62, blue: 0.58).opacity(0.96)
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 34, style: .continuous)
                        .stroke(Color.white.opacity(0.38), lineWidth: 1)
                )
                .shadow(color: Color.black.opacity(0.24), radius: 16, x: 0, y: 6)
        )
    }

    private func composerIconButton(
        systemName: String,
        active: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 30, weight: .regular))
                .foregroundColor(active ? Color.white : Color.black.opacity(0.92))
                .frame(width: 34, height: 34)
                .background(
                    Circle()
                        .fill(active ? Color.black.opacity(0.88) : Color.clear)
                )
        }
    }
}
