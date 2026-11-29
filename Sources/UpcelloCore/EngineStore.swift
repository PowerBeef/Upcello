import Foundation
import Observation
import UpcelloEngine
import UpcelloPolicies

@MainActor
@Observable
public final class EngineStore {
    public private(set) var hardwareProfile: HardwareProfile
    public private(set) var eligibility: DeviceEligibility
    public private(set) var smokeResult: Metal4SmokeResult?
    public private(set) var lastKernelProfile: EngineKernelProfile?
    public private(set) var isRunningSmokeCheck = false
    public private(set) var lastErrorMessage: String?

    private let engine: UpcelloInferenceEngine

    public func refreshLastKernelProfile() async {
        lastKernelProfile = await engine.lastKernelProfile()
    }

    public init(engine: UpcelloInferenceEngine = .shared) {
        self.engine = engine
        let hw = HardwareProfile.current()
        self.hardwareProfile = hw
        #if os(macOS)
        let platform = DevicePlatform.macOS
        #else
        let platform = DevicePlatform.iOS
        #endif
        self.eligibility = DeviceProfilePolicy.evaluate(
            DeviceCapabilitiesSnapshot(
                platform: platform,
                deviceName: hw.deviceName,
                supportsApple10: hw.supportsApple10,
                supportsMetal4: hw.supportsMetal4,
                physicalMemoryBytes: hw.physicalMemoryBytes
            )
        )
    }

    public func runMetal4SmokeCheck(runBenchmarks: Bool = false) async {
        guard !isRunningSmokeCheck else { return }
        isRunningSmokeCheck = true
        lastErrorMessage = nil
        defer { isRunningSmokeCheck = false }

        do {
            let result = try await engine.runMetal4SmokeCheck(runBenchmarks: runBenchmarks)
            smokeResult = result
            if !result.succeeded {
                lastErrorMessage = result.errorMessage
            }
        } catch {
            lastErrorMessage = error.localizedDescription
        }
    }
}
