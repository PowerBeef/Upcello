import SwiftUI
import UpcelloCore
import UpcelloPolicies
import UpcelloUI

@main
struct UpcelloiOSApp: App {
    @State private var engineStore = EngineStore()

    var body: some Scene {
        WindowGroup {
            Group {
                switch engineStore.eligibility {
                case .supported:
                    IOSRootView(engineStore: engineStore)
                case .unsupported(let reason):
                    UnsupportedDeviceView(reason: reason)
                }
            }
            .preferredColorScheme(.dark)
        }
    }
}
