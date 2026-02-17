import SwiftUI

struct ContentView: View {
    @ObservedObject var viewModel: AssistantViewModel

    var body: some View {
        ZStack {
            LinearGradient(
                colors: [Color.black, Color(red: 0.06, green: 0.08, blue: 0.14)],
                startPoint: .top,
                endPoint: .bottom
            )
            .ignoresSafeArea()

            VStack(spacing: 14) {
                cameraPanel
                queryPanel
                controlsPanel
                responsePanel
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
        }
    }

    private var cameraPanel: some View {
        ZStack(alignment: .topLeading) {
            CameraPreviewView(session: viewModel.cameraService.session)
                .frame(height: 280)
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(Color.white.opacity(0.2), lineWidth: 1)
                )

            VStack(alignment: .leading, spacing: 6) {
                statusBadge(text: viewModel.statusText)
                statusBadge(text: "Intent: \(viewModel.predictedIntent.rawValue)")
                statusBadge(text: "Engine: \(viewModel.lastReplySource.rawValue)")
            }
            .padding(10)
        }
    }

    private var queryPanel: some View {
        VStack(spacing: 8) {
            TextField("Ask about what the camera sees", text: $viewModel.manualQuery)
                .textInputAutocapitalization(.sentences)
                .disableAutocorrection(false)
                .padding(12)
                .background(Color.white.opacity(0.92))
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .submitLabel(.go)
                .onSubmit { viewModel.submitManualQuery() }

            if !viewModel.transcript.isEmpty {
                Text("Transcript: \(viewModel.transcript)")
                    .font(.footnote)
                    .foregroundColor(.white.opacity(0.88))
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private var controlsPanel: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                actionButton(
                    title: "Ask",
                    color: Color(red: 0.08, green: 0.44, blue: 0.96)
                ) {
                    viewModel.submitManualQuery()
                }

                actionButton(
                    title: viewModel.isListening ? "Stop Mic" : "Voice",
                    color: viewModel.isListening
                        ? Color(red: 0.72, green: 0.18, blue: 0.18)
                        : Color(red: 0.01, green: 0.57, blue: 0.47)
                ) {
                    viewModel.toggleListening()
                }

                actionButton(
                    title: viewModel.continuousModeEnabled ? "Stop Live" : "Live",
                    color: viewModel.continuousModeEnabled
                        ? Color(red: 0.66, green: 0.27, blue: 0.12)
                        : Color(red: 0.84, green: 0.48, blue: 0.13)
                ) {
                    viewModel.toggleContinuousMode()
                }
            }

            HStack(spacing: 10) {
                actionButton(title: "Speak", color: Color(red: 0.28, green: 0.26, blue: 0.74)) {
                    viewModel.speakLastResponse()
                }
                actionButton(title: "Helpful", color: Color(red: 0.18, green: 0.56, blue: 0.28)) {
                    viewModel.markLastAnswerHelpful()
                }
                actionButton(title: "FL Sync", color: Color(red: 0.48, green: 0.34, blue: 0.06)) {
                    viewModel.sendFederatedUpdate()
                }
            }

            Toggle("Auto-speak when needed", isOn: $viewModel.autoSpeakEnabled)
                .toggleStyle(SwitchToggleStyle(tint: Color(red: 0.08, green: 0.44, blue: 0.96)))
                .foregroundColor(.white)
        }
    }

    private var responsePanel: some View {
        ScrollView {
            Text(viewModel.assistantResponse.isEmpty ? "Assistant response will appear here." : viewModel.assistantResponse)
                .font(.body)
                .foregroundColor(.white)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(12)
        }
        .frame(maxWidth: .infinity, minHeight: 150, maxHeight: 230)
        .background(Color.white.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(Color.white.opacity(0.16), lineWidth: 1)
        )
    }

    private func actionButton(title: String, color: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 15, weight: .semibold, design: .rounded))
                .frame(maxWidth: .infinity)
                .padding(.vertical, 10)
                .foregroundColor(.white)
                .background(color)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
    }

    private func statusBadge(text: String) -> some View {
        Text(text)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
            .background(Color.black.opacity(0.55))
            .foregroundColor(.white)
            .clipShape(Capsule())
    }
}
