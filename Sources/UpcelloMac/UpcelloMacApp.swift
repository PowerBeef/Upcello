import SwiftUI
import UpcelloCore
import UpcelloUI

@main
struct UpcelloMacApp: App {
    @State private var engineStore = EngineStore()

    var body: some Scene {
        WindowGroup {
            MacRootView(engineStore: engineStore)
                .preferredColorScheme(.dark)
        }
        .defaultSize(width: 1200, height: 760)
    }
}
