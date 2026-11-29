import Testing
import UpcelloCLICore
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies

@Suite("Upcello Policies, Tiling, Catalog & CLI M0 Tests")
struct UpcelloCoreTests {
    @Test("DeviceProfilePolicy enforces strict Apple10 + RAM floor")
    func deviceFloorEnforcement() {
        let m4iPad = DeviceCapabilitiesSnapshot(
            platform: .iOS,
            deviceName: "Apple M4",
            supportsApple10: false,
            supportsMetal4: true,
            physicalMemoryBytes: 16 * 1_073_741_824
        )
        #expect(!DeviceProfilePolicy.evaluate(m4iPad).isSupported)

        let iphone17Pro = DeviceCapabilitiesSnapshot(
            platform: .iOS,
            deviceName: "Apple A19 Pro",
            supportsApple10: true,
            supportsMetal4: true,
            physicalMemoryBytes: 12 * 1_073_741_824
        )
        #expect(DeviceProfilePolicy.evaluate(iphone17Pro) == .supported(defaultTierID: "kandinsky-sr2-compact"))

        let m5iPadPro16 = DeviceCapabilitiesSnapshot(
            platform: .iOS,
            deviceName: "Apple M5",
            supportsApple10: true,
            supportsMetal4: true,
            physicalMemoryBytes: 16 * 1_073_741_824
        )
        #expect(DeviceProfilePolicy.evaluate(m5iPadPro16) == .supported(defaultTierID: "kandinsky-sr2-studio"))

        let m5Mac16 = DeviceCapabilitiesSnapshot(
            platform: .macOS,
            deviceName: "Apple M5",
            supportsApple10: true,
            supportsMetal4: true,
            physicalMemoryBytes: 16 * 1_073_741_824
        )
        #expect(DeviceProfilePolicy.evaluate(m5Mac16) == .supported(defaultTierID: "kandinsky-sr2-studio"))
    }

    @Test("TileGridPlanner matches Kandinsky-ImageSR-2.0 exact tile counts and 8192 cap")
    func tileGridParity() {
        let p1x = TileGridPlanner.plan(inputSize: PixelSize(width: 2048, height: 2048), scale: 1)
        #expect(p1x.rows == 3 && p1x.columns == 3 && p1x.totalTiles == 9)
        #expect(p1x.outputSize == PixelSize(width: 2048, height: 2048))
        #expect(!p1x.wasDownscaledForOutputCap)

        let p2k = TileGridPlanner.plan(inputSize: PixelSize(width: 1024, height: 1024), scale: 2)
        #expect(p2k.rows == 3 && p2k.columns == 3 && p2k.totalTiles == 9)
        #expect(p2k.outputSize == PixelSize(width: 2048, height: 2048))
        #expect(!p2k.wasDownscaledForOutputCap)

        let p4k = TileGridPlanner.plan(inputSize: PixelSize(width: 1024, height: 1024), scale: 4)
        #expect(p4k.rows == 5 && p4k.columns == 5 && p4k.totalTiles == 25)
        #expect(p4k.outputSize == PixelSize(width: 4096, height: 4096))

        let p8k = TileGridPlanner.plan(inputSize: PixelSize(width: 2048, height: 2048), scale: 4)
        #expect(p8k.rows == 11 && p8k.columns == 11 && p8k.totalTiles == 121)
        #expect(p8k.outputSize == PixelSize(width: 8192, height: 8192))

        // Small image replicate-padded to 1 tile
        let small = TileGridPlanner.plan(inputSize: PixelSize(width: 120, height: 80), scale: 4)
        #expect(small.totalTiles == 1)
        #expect(small.paddedInputSize == PixelSize(width: 256, height: 256))
        #expect(small.outputSize == PixelSize(width: 480, height: 320))

        // Oversized input capped at MAX_OUTPUT_SIDE = 8192
        let capped = TileGridPlanner.plan(inputSize: PixelSize(width: 4000, height: 3000), scale: 4)
        #expect(capped.wasDownscaledForOutputCap)
        #expect(capped.outputSize.width == 8192)
        #expect(capped.outputSize.height == 6144)
    }

    @Test("ThermalPolicy pauses cleanly at critical and paces at serious")
    func thermalPolicyRules() {
        let nominal = ThermalPolicy.guidance(level: .nominal, isLowPowerModeEnabled: false)
        #expect(!nominal.shouldPauseAtTileBoundary && nominal.interCommandBufferCooldownMs == 0)

        let serious = ThermalPolicy.guidance(level: .serious, isLowPowerModeEnabled: false)
        #expect(!serious.shouldPauseAtTileBoundary && serious.interCommandBufferCooldownMs > 0 && !serious.allowCommandBufferOverlap)

        let critical = ThermalPolicy.guidance(level: .critical, isLowPowerModeEnabled: false)
        #expect(critical.shouldPauseAtTileBoundary)
    }

    @Test("ModelCatalog exposes 3 canonical pre-baked tiers on PowerBeef02/Upcello-Models")
    func modelCatalogEntries() {
        #expect(ModelCatalog.hostingRepo == "PowerBeef02/Upcello-Models")
        #expect(ModelCatalog.entries.count == 3)
        #expect(ModelCatalog.entry(for: .compact).activationHeapMiB == 512)
        #expect(ModelCatalog.entry(for: .studio).activationHeapMiB == 768)
        #expect(ModelCatalog.entry(for: .reference).activationHeapMiB == 768)
    }

    @Test("CLI doctor payload reflects injected hardware floor accurately")
    func cliDoctorPayload() {
        let m5 = HardwareProfile(
            hasDefaultDevice: true,
            deviceName: "Apple M5",
            supportsApple10: true,
            supportsApple11: false,
            supportsMetal4: true,
            physicalMemoryBytes: 16 * 1_073_741_824,
            recommendedMaxWorkingSetBytes: 11 * 1_073_741_824,
            availableProcMemoryBytes: 11 * 1_073_741_824
        )
        let payload = UpcelloCLIRunner.doctorPayload(hardware: m5)
        #expect(payload.eligible)
        #expect(payload.defaultTierID == "kandinsky-sr2-studio")
    }
}
