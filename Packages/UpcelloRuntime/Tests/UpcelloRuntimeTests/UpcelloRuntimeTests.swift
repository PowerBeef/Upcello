import Testing
import UpcelloEngine

@Suite("UpcelloRuntime M0 Live Metal 4.1 Verification")
struct UpcelloRuntimeTests {
    @Test("Hardware floor detection reports valid Apple10+ policy")
    func hardwareFloorPolicy() {
        let a19Pro = HardwareProfile(
            hasDefaultDevice: true,
            deviceName: "Apple A19 Pro",
            supportsApple10: true,
            supportsApple11: false,
            supportsMetal4: true,
            physicalMemoryBytes: 12 * 1_073_741_824,
            recommendedMaxWorkingSetBytes: 8 * 1_073_741_824,
            availableProcMemoryBytes: 8 * 1_073_741_824
        )
        #expect(a19Pro.meetsFloor(isMacOS: false))
        #expect(!a19Pro.meetsFloor(isMacOS: true))
        #expect(a19Pro.defaultTier(isMacOS: false) == .compact)

        let m4Apple9 = HardwareProfile(
            hasDefaultDevice: true,
            deviceName: "Apple M4",
            supportsApple10: false,
            supportsApple11: false,
            supportsMetal4: true,
            physicalMemoryBytes: 16 * 1_073_741_824,
            recommendedMaxWorkingSetBytes: 11 * 1_073_741_824,
            availableProcMemoryBytes: 11 * 1_073_741_824
        )
        #expect(!m4Apple9.meetsFloor(isMacOS: false))
        #expect(!m4Apple9.meetsFloor(isMacOS: true))

        let m5Base = HardwareProfile(
            hasDefaultDevice: true,
            deviceName: "Apple M5",
            supportsApple10: true,
            supportsApple11: false,
            supportsMetal4: true,
            physicalMemoryBytes: 16 * 1_073_741_824,
            recommendedMaxWorkingSetBytes: 11 * 1_073_741_824,
            availableProcMemoryBytes: 11 * 1_073_741_824
        )
        #expect(m5Base.meetsFloor(isMacOS: true))
        #expect(m5Base.defaultTier(isMacOS: true) == .studio)
    }

    @Test("Kandinsky-ImageSR-2.0 exact 26 baked timesteps and creativity map")
    func bakedTimestepsParity() {
        #expect(CreativityLevel.bakedTimesteps.count == 26)
        #expect(CreativityLevel.minimum.timestep(for: .x1) == 0.0050)
        #expect(CreativityLevel.balanced.timestep(for: .x1) == 0.0500)
        #expect(CreativityLevel.maximum.timestep(for: .x1) == 0.1180)
        #expect(CreativityLevel.minimum.timestep(for: .x2) == 0.0700)
        #expect(CreativityLevel.balanced.timestep(for: .x2) == 0.1500)
        #expect(CreativityLevel.maximum.timestep(for: .x2) == 0.3000)
        #expect(CreativityLevel.minimum.timestep(for: .x4) == 0.1700)
        #expect(CreativityLevel.balanced.timestep(for: .x4) == 0.2440)
        #expect(CreativityLevel.maximum.timestep(for: .x4) == 0.3800)
        #expect(CreativityLevel.balanced.bakedIndex(for: .x1) == 6)
        #expect(CreativityLevel.balanced.bakedIndex(for: .x2) == 12)
        #expect(CreativityLevel.balanced.bakedIndex(for: .x4) == 19)
        #expect(CreativityLevel(rawValue: -1) == nil)
        #expect(CreativityLevel(rawValue: 9) == nil)
    }

    @Test("Live Metal 4.1 W8A8, Dual-Scale W4A16-BF16(UE8M0), and exact erf GELU smoke test")
    func liveMetal4SmokeTest() async throws {
        let engine = UpcelloInferenceEngine()
        let hw = await engine.probeHardware()
        #expect(hw.isSupportedOnCurrentPlatform, "Host must satisfy Apple10 + Metal 4 floor: \(hw.deviceName)")

        let report = try await engine.runMetal4SmokeCheck(runBenchmarks: true)
        #expect(report.succeeded, "Metal 4.1 smoke check failed: \(report.errorMessage ?? "unknown")")
        #expect(report.w8a8BitExact)
        #expect(report.w4a16UE8M0BitExact)
        #expect(report.erfGeluExact)
        #expect(report.w8a8BenchTOPS > 10.0, "Expected >10 TOPS W8A8 on Apple10+, got \(report.w8a8BenchTOPS)")
        #expect(report.w4a16BenchTFLOPS > 4.0, "Expected >4 TFLOPS W4A16 on Apple10+, got \(report.w4a16BenchTFLOPS)")
    }
}
