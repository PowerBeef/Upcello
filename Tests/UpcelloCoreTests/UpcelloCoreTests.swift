import CoreGraphics
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers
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
        #expect(DeviceProfilePolicy.evaluate(iphone17Pro) == .supported(defaultTierID: "kandinsky-sr2-studio"))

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

    @Test("ModelCatalog exposes only Studio on PowerBeef02/Upcello-Models")
    func modelCatalogEntries() {
        #expect(ModelCatalog.hostingRepo == "PowerBeef02/Upcello-Models")
        #expect(ModelCatalog.entries.count == 1)
        #expect(ModelCatalog.entry(for: .studio).activationHeapMiB == 768)
        #expect(ComputeTier.allCases == [.studio])
        #expect(ModelCatalog.entry(id: "reference") == nil)
        #expect(ModelCatalog.entry(id: "kandinsky-sr2-reference") == nil)
        #expect(ModelCatalog.entry(id: "Studio")?.tier == .studio)
    }

    @Test("Swift catalog and CLI version match tracked product data")
    func catalogMatchesFiles() throws {
        struct Catalog: Decodable {
            struct Entry: Decodable {
                let id: String
                let filename: String
                let bytes: UInt64
                let sha256: String
                let downloadURL: URL
                let activationHeapMiB: Int
                let mobileStripActivationHeapMiB: Int
            }
            let hostingRepo: String
            let models: [Entry]
        }
        struct Facts: Decodable { let version: String }
        let config = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("config")
        let decoder = JSONDecoder()
        let facts = try decoder.decode(Facts.self, from: Data(contentsOf: config.appendingPathComponent("public-product-facts.json")))
        #expect(UpcelloCLIRunner.productVersion == facts.version)
        let catalog = try decoder.decode(Catalog.self, from: Data(contentsOf: config.appendingPathComponent("model-catalog.json")))
        #expect(catalog.hostingRepo == ModelCatalog.hostingRepo)
        #expect(catalog.models.count == ModelCatalog.entries.count)
        for model in catalog.models {
            let entry = try #require(ModelCatalog.entry(id: model.id))
            #expect(entry.filename == model.filename)
            #expect(entry.approximateBytes == model.bytes)
            #expect(entry.sha256 == model.sha256)
            #expect(entry.downloadURL == model.downloadURL)
            #expect(entry.activationHeapMiB == model.activationHeapMiB)
            #expect(entry.mobileStripActivationHeapMiB == model.mobileStripActivationHeapMiB)
        }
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

    @Test("UpcelloImageIO preserves Display P3 ICC profile, 16-bit depth, and alpha channel")
    func imageIORoundTripColorAndBitDepth() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("upcello-imageio-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let p3 = try #require(CGColorSpace(name: CGColorSpace.displayP3))
        let w = 16
        let h = 12
        var rgb = [Float](repeating: 0, count: w * h * 3)
        var alpha = [Float](repeating: 1, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x
                rgb[i * 3 + 0] = Float(x) / Float(w - 1)
                rgb[i * 3 + 1] = Float(y) / Float(h - 1)
                rgb[i * 3 + 2] = 0.25
                alpha[i] = (x < w / 2) ? 0.5 : 1.0
            }
        }
        let syntheticSource = UpcelloDecodedImage(
            width: w,
            height: h,
            originalBitDepth: 16,
            hasAlpha: true,
            rgbHWC: rgb,
            alphaPlane: alpha,
            colorSpaceICCData: p3.copyICCData() as Data?,
            colorSpaceName: p3.name as String?,
            properties: nil,
            gainMap: nil
        )

        let out16 = tmpDir.appendingPathComponent("p3_16bit_alpha.png")
        try UpcelloImageIO.encode(
            rgbHWC: rgb,
            width: w,
            height: h,
            alphaPlane: alpha,
            source: syntheticSource,
            to: out16,
            format: .png,
            bitDepth: 16
        )

        let decoded = try UpcelloImageIO.decode(url: out16)
        #expect(decoded.width == w)
        #expect(decoded.height == h)
        #expect(decoded.originalBitDepth == 16)
        #expect(decoded.hasAlpha)
        #expect(decoded.colorSpaceICCData != nil)
        #expect(decoded.resolvedColorSpace().name == CGColorSpace.displayP3 || decoded.colorSpaceICCData != nil)

        // Verify RGB & alpha accuracy after 16-bit encode -> decode roundtrip
        let checkIdx = 3 * w + 4
        #expect(abs(decoded.rgbHWC[checkIdx * 3 + 0] - rgb[checkIdx * 3 + 0]) < 0.01)
        #expect(abs(decoded.rgbHWC[checkIdx * 3 + 1] - rgb[checkIdx * 3 + 1]) < 0.01)
        #expect(abs((decoded.alphaPlane?[checkIdx] ?? 0) - 0.5) < 0.01)

        // Verify upgrading an 8-bit source PNG to a 16-bit output PNG overrides stale source Depth=8
        let out8 = tmpDir.appendingPathComponent("src_8bit.png")
        try UpcelloImageIO.encode(rgbHWC: rgb, width: w, height: h, alphaPlane: nil, source: syntheticSource, to: out8, format: .png, bitDepth: 8)
        let decoded8 = try UpcelloImageIO.decode(url: out8)
        #expect(decoded8.originalBitDepth == 8)

        let upgraded16 = tmpDir.appendingPathComponent("upgraded_16bit.png")
        try UpcelloImageIO.encode(rgbHWC: decoded8.rgbHWC, width: w, height: h, alphaPlane: nil, source: decoded8, to: upgraded16, format: .png, bitDepth: 16)
        let decodedUpgraded16 = try UpcelloImageIO.decode(url: upgraded16)
        #expect(decodedUpgraded16.originalBitDepth == 16)
    }

    @Test("UpcelloImageFormat infers canonical formats from file extensions")
    func imageFormatInference() {
        #expect(UpcelloImageFormat.infer(from: URL(fileURLWithPath: "/tmp/a.png")) == .png)
        #expect(UpcelloImageFormat.infer(from: URL(fileURLWithPath: "/tmp/a.JPG")) == .jpeg)
        #expect(UpcelloImageFormat.infer(from: URL(fileURLWithPath: "/tmp/a.heic")) == .heic)
        #expect(UpcelloImageFormat.infer(from: URL(fileURLWithPath: "/tmp/a.tiff")) == .tiff)
    }
}

extension UpcelloCoreTests {
    @Test("Benchmark comparison reads curated Mac receipts and rejects mismatched runs",
          arguments: ["studio", "reference"])
    func benchmarkReceipts(tier: String) throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("benchmarks/baselines/m6-\(tier)-1.1.0.json")
        let data = try Data(contentsOf: url)
        let baseline = try CLIBenchmarkBaseline.decode(data)
        let tierID: UInt32 = tier == "studio" ? 2 : 3
        func matches(_ b: CLIBenchmarkBaseline, device: String = "Apple M6", heap: UInt64 = 768,
                     workload: String = "tile-1024", runs: Int = 3) -> Bool {
            b.matches(device: device, tier: tierID, heap: heap, workload: workload, tiles: 1, runs: runs, warmups: 1)
        }
        #expect(matches(baseline))
        #expect(!matches(baseline, device: "Apple M5"))
        #expect(!matches(baseline, heap: 512))
        #expect(!matches(baseline, workload: "image-256x256-x4"))
        #expect(!matches(baseline, runs: 5))
        let wrapped = CLIEnvelope(ok: true, command: "bench", result: baseline)
        let decoded = try CLIBenchmarkBaseline.decode(JSONEncoder().encode(wrapped))
        #expect(matches(decoded))
        let failed = CLIEnvelope(ok: false, command: "bench", result: baseline)
        #expect(throws: (any Error).self) {
            try CLIBenchmarkBaseline.decode(JSONEncoder().encode(failed))
        }
    }

    @Test("Invalid bench options return usage errors before opening a model", arguments: [
        ["--max-regression-pct", "5"], ["--compare", "none", "--max-regression-pct", "nan"],
        ["--runs", "0"], ["--warmup", "-1"], ["--resolution", "12xno"], ["--compare", "--profile"]
    ])
    func invalidBenchOptions(options: [String]) async {
        let status = await UpcelloCLIRunner.run(arguments: ["upcello", "bench"] + options)
        #expect(status == UpcelloExitCode.usageError.rawValue)
    }
}
