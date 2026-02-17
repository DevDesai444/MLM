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
                    Color.black.opacity(0.55),
                    Color.black.opacity(0.10),
                    Color.black.opacity(0.68)
                ],
                startPoint: .top,
                endPoint: .bottom
            )
            .ignoresSafeArea()

            VStack(spacing: 12) {
                topStatusBar
                    .padding(.top, 6)
                Spacer(minLength: 0)
                bottomControlDock
            }
            .padding(.horizontal, 14)
            .padding(.bottom, 10)
        }
        .onTapGesture {
            queryFocused = false
        }
    }

    private var topStatusBar: some View {
        HStack(spacing: 8) {
            statusBadge(text: viewModel.statusText)
            statusBadge(text: "Intent: \(viewModel.predictedIntent.rawValue)")
            statusBadge(text: "Engine: \(viewModel.lastReplySource.rawValue)")
            Spacer(minLength: 0)
            Circle()
                .fill(viewModel.fastVLMAvailable ? Color.green : Color.orange)
                .frame(width: 10, height: 10)
        }
    }

    private var bottomControlDock: some View {
        VStack(spacing: 12) {
            responsePanel
            queryPanel
            controlsPanel
        }
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .fill(.ultraThinMaterial)
                .overlay(
                    RoundedRectangle(cornerRadius: 22, style: .continuous)
                        .stroke(Color.white.opacity(0.22), lineWidth: 1)
                )
        )
        .shadow(color: Color.black.opacity(0.35), radius: 18, x: 0, y: 6)
    }

    private var queryPanel: some View {
        VStack(spacing: 8) {
            HStack(spacing: 10) {
                TextField("Ask about what the camera sees", text: $viewModel.manualQuery)
                    .focused($queryFocused)
                    .textInputAutocapitalization(.sentences)
                    .disableAutocorrection(false)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 12)
                    .background(Color.white.opacity(0.92))
                    .clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
                    .submitLabel(.send)
                    .onSubmit { viewModel.submitManualQuery() }

                Button {
                    queryFocused = false
                    viewModel.submitManualQuery()
                } label: {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.system(size: 30, weight: .semibold))
                        .foregroundColor(Color(red: 0.08, green: 0.44, blue: 0.96))
                }
            }

            if !viewModel.transcript.isEmpty {
                Text("Transcript: \(viewModel.transcript)")
                    .font(.caption)
                    .foregroundColor(.white.opacity(0.9))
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
                    queryFocused = false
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
                .font(.footnote.weight(.semibold))
        }
    }

    private var responsePanel: some View {
        ScrollView {
            Text(viewModel.assistantResponse.isEmpty ? "Assistant response will appear here." : viewModel.assistantResponse)
                .font(.body)
                .foregroundColor(.white)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(11)
        }
        .frame(maxWidth: .infinity, minHeight: 90, maxHeight: queryFocused ? 120 : 160)
        .background(Color.black.opacity(0.28))
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(Color.white.opacity(0.18), lineWidth: 1)
        )
    }

    private func actionButton(title: String, color: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 15, weight: .semibold, design: .rounded))
                .frame(maxWidth: .infinity)
                .padding(.vertical, 11)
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
