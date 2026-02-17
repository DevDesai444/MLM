import SwiftUI

struct ContentView: View {
    @ObservedObject var viewModel: AssistantViewModel
    @FocusState private var queryFocused: Bool

    var body: some View {
        ZStack {
            CameraPreviewView(session: viewModel.cameraService.session)
                .ignoresSafeArea()

            LinearGradient(
                colors: [
                    Color.black.opacity(0.12),
                    Color.black.opacity(0.0),
                    Color.black.opacity(0.22)
                ],
                startPoint: .top,
                endPoint: .bottom
            )
            .ignoresSafeArea()
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            bottomSpeechBar
        }
        .onTapGesture {
            queryFocused = false
        }
    }

    private var bottomSpeechBar: some View {
        HStack(spacing: 10) {
            Button {
                viewModel.toggleCamera()
            } label: {
                Image(systemName: "arrow.triangle.2.circlepath.camera.fill")
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundColor(viewModel.usingFrontCamera ? Color(red: 0.27, green: 0.31, blue: 0.88) : Color.black.opacity(0.65))
                    .frame(width: 40, height: 40)
            }

            Button {
                viewModel.toggleContinuousMode()
            } label: {
                Image(systemName: viewModel.continuousModeEnabled ? "waveform.circle.fill" : "waveform.circle")
                    .font(.system(size: 22, weight: .semibold))
                    .foregroundColor(viewModel.continuousModeEnabled ? Color.orange : Color.black.opacity(0.65))
                    .frame(width: 40, height: 40)
            }

            TextField("Optional text query", text: $viewModel.manualQuery)
                .focused($queryFocused)
                .textInputAutocapitalization(.sentences)
                .disableAutocorrection(false)
                .font(.system(size: 16, weight: .medium, design: .rounded))
                .foregroundColor(Color.black.opacity(0.86))
                .submitLabel(.send)
                .onSubmit {
                    queryFocused = false
                    viewModel.submitManualQuery()
                }

            Button {
                queryFocused = false
                viewModel.submitManualQuery()
            } label: {
                Image(systemName: "arrow.up.circle.fill")
                    .font(.system(size: 26, weight: .semibold))
                    .foregroundColor(Color(red: 0.08, green: 0.44, blue: 0.96))
            }

            Button {
                queryFocused = false
                viewModel.toggleListening()
            } label: {
                ZStack {
                    Circle()
                        .fill(
                            viewModel.isListening
                                ? Color(red: 0.78, green: 0.18, blue: 0.18)
                                : Color(red: 0.01, green: 0.57, blue: 0.47)
                        )
                    Image(systemName: viewModel.isListening ? "stop.fill" : "mic.fill")
                        .font(.system(size: 16, weight: .bold))
                        .foregroundColor(.white)
                }
                .frame(width: 40, height: 40)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .fill(Color.white.opacity(0.26))
                .background(
                    .ultraThinMaterial,
                    in: RoundedRectangle(cornerRadius: 24, style: .continuous)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 24, style: .continuous)
                        .stroke(Color.white.opacity(0.55), lineWidth: 1)
                )
        )
        .padding(.horizontal, 14)
        .padding(.bottom, queryFocused ? 6 : 12)
        .animation(.spring(response: 0.22, dampingFraction: 0.92), value: queryFocused)
    }
}
