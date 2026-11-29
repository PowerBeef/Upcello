import SwiftUI
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI

@main
struct UpcelloiOSApp: App {
    @State private var engineStore = EngineStore()
    @State private var studioStore: IOSStudioStore

    init() {
        let engine = EngineStore()
        _engineStore = State(initialValue: engine)
        _studioStore = State(initialValue: IOSStudioStore(engineStore: engine))
    }

    var body: some Scene {
        WindowGroup {
            Group {
                switch engineStore.eligibility {
                case .supported:
                    IOSRootView(store: studioStore)
                case .unsupported(let reason):
                    UnsupportedDeviceView(reason: reason)
                }
            }
            .preferredColorScheme(.dark)
            .onOpenURL { url in
                studioStore.handleIncomingURL(url)
            }
            .task {
                // Enforce App Store Guideline 2.23 backup exclusion on every launch
                UpcelloAppGroup.enforceAllStorageExclusions()
                _ = try? await ModelStore.shared.ensureProtectedDirectory()
                _ = try? UpcelloTileCheckpointStore.shared.ensureProtectedDirectory()
                if let psoDir = UpcelloInferenceEngine.defaultPSOArchiveDirectory() {
                    try? FileManager.default.createDirectory(at: psoDir, withIntermediateDirectories: true)
                    _ = StorageProtectionPolicy.enforceRecursiveBackupExclusion(at: psoDir)
                }
            }
        }
    }
}
