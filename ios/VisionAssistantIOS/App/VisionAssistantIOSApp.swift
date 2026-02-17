import SwiftUI

@main
struct VisionAssistantIOSApp: App {
    @StateObject private var viewModel = AssistantViewModel()

    var body: some Scene {
        WindowGroup {
            ContentView(viewModel: viewModel)
                .onAppear { viewModel.onAppear() }
                .onDisappear { viewModel.onDisappear() }
        }
    }
}
