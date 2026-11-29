import SwiftUI
import UpcelloCore
import UpcelloEngine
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
            .task {
                // Enforce App Store Guideline 2.23 backup exclusion on every launch
                _ = try? await ModelStore.shared.ensureProtectedDirectory()
                if let psoDir = UpcelloInferenceEngine.defaultPSOArchiveDirectory() {
                    _ = StorageProtectionPolicy.enforceRecursiveBackupExclusion(at: psoDir)
                }
            }
        }
    }
}
