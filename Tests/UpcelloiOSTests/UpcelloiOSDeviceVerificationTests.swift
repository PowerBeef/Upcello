import CoreGraphics
import Foundation
import ImageIO
import os
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies
import XCTest

/// Physical iPhone / iPadOS Apple10+ Metal 4.1 hardware verification, benchmark,
/// `MTL4CounterHeap` telemetry, memory/thermal soak, and bit-exact checkpoint suite.
///
/// Runs hosted inside `UpcelloiOS` so it exercises the real entitlements
/// (`extended-virtual-addressing`, `increased-memory-limit`, `continued-processing.gpu`,
/// `group.com.patricedery.upcello`) on live Apple10 silicon with zero debug hooks
/// compiled into the shipping app binary.
final class UpcelloiOSDeviceVerificationTests: XCTestCase {
    // Deterministic batch UUID shared with `UpcelloiOSUITests` for real Share Inbox handoff.
    static let uiTestShareBatchID = UUID(uuidString: "11111111-2222-3333-4444-555555555555")!

    private static var documentsDirURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
    }

    private static var verificationRootURL: URL {
        documentsDirURL.appendingPathComponent("UpcelloDeviceVerification", isDirectory: true)
    }

    private static var inputsDirURL: URL {
        verificationRootURL.appendingPathComponent("inputs", isDirectory: true)
    }

    private static var outputsDirURL: URL {
        verificationRootURL.appendingPathComponent("outputs", isDirectory: true)
    }

    private static func findStagedInput(named filename: String) -> URL? {
        let candidates = [
            documentsDirURL.appendingPathComponent(filename, isDirectory: false),
            inputsDirURL.appendingPathComponent(filename, isDirectory: false),
        ]
        return candidates.first { FileManager.default.fileExists(atPath: $0.path) }
    }

    override func setUpWithError() throws {
        try super.setUpWithError()
        // Keep true for Swift async XCTest methods so assertion failures report cleanly instead of throwing ObjC exceptions across async frames
        continueAfterFailure = true
        let fm = FileManager.default
        if let vals = try? Self.inputsDirURL.resourceValues(forKeys: [.isDirectoryKey]), vals.isDirectory == false {
            try fm.removeItem(at: Self.inputsDirURL)
        }
        try fm.createDirectory(at: Self.inputsDirURL, withIntermediateDirectories: true)
        try fm.createDirectory(at: Self.outputsDirURL, withIntermediateDirectories: true)
        _ = StorageProtectionPolicy.enforceRecursiveBackupExclusion(at: Self.verificationRootURL)
    }

    // MARK: - 1. Hardware Floor, Memory Headroom, Guideline 2.23 & Metal 4.1 Smoke

    func test01_HardwareEligibilityStorageProtectionAndMetal4Smoke() async throws {
        let hw = HardwareProfile.current()
        #if targetEnvironment(simulator)
        XCTAssertFalse(hw.supportsApple10, "iOS Simulator must not claim Apple10 hardware")
        throw XCTSkip("Physical Apple10+ iPhone/iPad required for hardware smoke and benchmark verification.")
        #else
        XCTAssertTrue(hw.hasDefaultDevice, "Default MTLDevice must exist")
        XCTAssertTrue(hw.supportsApple10, "Physical test device must support MTLGPUFamilyApple10 (device: \(hw.deviceName))")
        XCTAssertTrue(hw.supportsMetal4, "Physical test device must support MTLGPUFamilyMetal4")
        XCTAssertTrue(hw.meetsFloor(isMacOS: false), "Device must meet Upcello's 12 GB + Apple10 iOS floor")

        let eligibility = DeviceProfilePolicy.evaluate(
            DeviceCapabilitiesSnapshot(
                platform: .iOS,
                deviceName: hw.deviceName,
                supportsApple10: hw.supportsApple10,
                supportsMetal4: hw.supportsMetal4,
                physicalMemoryBytes: hw.physicalMemoryBytes
            )
        )
        guard case .supported(let defaultTier) = eligibility else {
            XCTFail("Expected .supported eligibility on physical Apple10 iPhone, got \(eligibility)")
            return
        }
        XCTAssertEqual(defaultTier, ComputeTier.studio.rawValue)

        // Verify increased-memory-limit entitlement grants generous process headroom (>= 3.5 GiB)
        let availGiB = Double(hw.availableProcMemoryBytes) / 1_073_741_824.0
        XCTAssertGreaterThanOrEqual(
            availGiB,
            3.5,
            "Expected >= 3.5 GiB os_proc_available_memory with increased-memory-limit entitlement, observed \(availGiB) GiB"
        )

        // Verify Guideline 2.23 iCloud Backup exclusion across all storage directories
        UpcelloAppGroup.enforceAllStorageExclusions()
        let modelsAudit = try await ModelStore.shared.ensureProtectedDirectory()
        XCTAssertTrue(modelsAudit.failedPaths.isEmpty, "Models dir backup exclusion failures: \(modelsAudit.failedPaths)")
        let cpAudit = try UpcelloTileCheckpointStore.shared.ensureProtectedDirectory()
        XCTAssertTrue(cpAudit.failedPaths.isEmpty, "Checkpoints dir backup exclusion failures: \(cpAudit.failedPaths)")
        if let psoDir = UpcelloInferenceEngine.defaultPSOArchiveDirectory() {
            try FileManager.default.createDirectory(at: psoDir, withIntermediateDirectories: true)
            let psoAudit = StorageProtectionPolicy.enforceRecursiveBackupExclusion(at: psoDir)
            XCTAssertTrue(psoAudit.failedPaths.isEmpty)
            XCTAssertTrue(StorageProtectionPolicy.isExcludedFromBackup(at: psoDir))
        }

        // Verify App Group container is actively provisioned (not falling back to Application Support)
        let groupContainer = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: UpcelloAppGroup.identifier)
        XCTAssertNotNil(groupContainer, "App Group \(UpcelloAppGroup.identifier) must be provisioned on device")

        // Live Metal 4.1 bit-exact matmul + exact erf GELU + TOPS/TFLOPS benchmark on A19 Pro
        let engine = UpcelloInferenceEngine()
        let smoke = try await engine.runMetal4SmokeCheck(runBenchmarks: true)
        XCTAssertTrue(smoke.succeeded, "Metal 4.1 smoke failed: \(smoke.errorMessage ?? "unknown")")
        XCTAssertTrue(smoke.w8a8BitExact, "W8A8 matmul must be bit-exact (maxErr=\(smoke.w8a8MaxAbsError))")
        XCTAssertTrue(smoke.w4a16UE8M0BitExact, "W4A16 UE8M0 matmul must be bit-exact (maxErr=\(smoke.w4a16MaxAbsError))")
        XCTAssertTrue(smoke.erfGeluExact, "Exact erf GELU parity must pass")
        XCTAssertGreaterThan(smoke.w8a8BenchTOPS, 1.0)
        XCTAssertGreaterThan(smoke.w4a16BenchTFLOPS, 1.0)

        struct HardwareSmokeReport: Codable {
            let timestampISO8601: String
            let deviceName: String
            let physicalMemoryGiB: Double
            let availableProcMemoryGiB: Double
            let recommendedMaxWorkingSetGiB: Double
            let supportsApple10: Bool
            let supportsApple11: Bool
            let supportsMetal4: Bool
            let defaultTierID: String
            let thermalState: String
            let appGroupProvisioned: Bool
            let appGroupPath: String?
            let modelsDirectoryPath: String
            let studioModelInstalled: Bool
            let smoke: Metal4SmokeResult
        }

        let studioInstalled = (try? await ModelStore.shared.resolveModelURL(specifier: ComputeTier.studio.rawValue)) != nil
        let report = HardwareSmokeReport(
            timestampISO8601: ISO8601DateFormatter().string(from: Date()),
            deviceName: hw.deviceName,
            physicalMemoryGiB: hw.physicalMemoryGiB,
            availableProcMemoryGiB: availGiB,
            recommendedMaxWorkingSetGiB: Double(hw.recommendedMaxWorkingSetBytes) / 1_073_741_824.0,
            supportsApple10: hw.supportsApple10,
            supportsApple11: hw.supportsApple11,
            supportsMetal4: hw.supportsMetal4,
            defaultTierID: defaultTier,
            thermalState: ThermalLevel(systemState: ProcessInfo.processInfo.thermalState).rawValue,
            appGroupProvisioned: groupContainer != nil,
            appGroupPath: groupContainer?.path,
            modelsDirectoryPath: ModelStore.defaultModelsDirectory().path,
            studioModelInstalled: studioInstalled,
            smoke: smoke
        )
        try writeJSONArtifact(report, filename: "ios_hardware_smoke_report.json")
        #endif
    }

    // MARK: - 2. Studio Oracle 1024^2 Tile Benchmark (512 MiB Strip & 768 MiB Parity) + MTL4CounterHeap Telemetry

    func test02_OracleTileBenchmarkAndMTL4CounterHeapTelemetry() async throws {
        #if targetEnvironment(simulator)
        throw XCTSkip("Requires physical Apple10+ device.")
        #else
        let modelURL = try await resolveStudioModelURL()
        let engine = UpcelloInferenceEngine()
        await engine.unloadModel()

        // Measure first load + second warm MTL4Archive PSO hit using the 512 MiB strip heap on 12 GB iOS
        let firstLoad = try await engine.loadModel(at: modelURL, activationHeapMiB: 512)
        await engine.unloadModel()
        let warmLoad = try await engine.loadModel(at: modelURL, activationHeapMiB: 512)
        XCTAssertEqual(warmLoad.heapSizeBytes, 512 * 1_048_576, "12 GB iOS Studio must use 512 MiB strip-tiled activation heap")
        XCTAssertTrue(warmLoad.psoArchiveHit, "Second load must hit MTL4Archive disk cache")

        await engine.setProfilingEnabled(true)

        // Load exact PyTorch oracle bicubic input if staged, else synthesize deterministic 1024^2 RGB
        let usedGoldenOracleInput: Bool
        let rgbInNCHW: [Float]
        if let oracleInputURL = Self.findStagedInput(named: "golden_bicubic.f32") {
            rgbInNCHW = try UpcelloTensorIO.readFloat32File(at: oracleInputURL)
            XCTAssertEqual(rgbInNCHW.count, 3 * 1024 * 1024)
            usedGoldenOracleInput = true
        } else {
            rgbInNCHW = Self.makeDeterministicNCHW1024()
            usedGoldenOracleInput = false
        }

        // x4, creativity 4 -> exact baked timestep
        let timestep = CreativityLevel.balanced.timestep(for: .x4)
        let bakedIndex = UInt32(CreativityLevel.balanced.bakedIndex(for: .x4))

        struct TileRunSample: Codable {
            let runIndex: Int
            let vaeEncGpuMs: Double
            let ditGpuMs: Double
            let vaeDecGpuMs: Double
            let totalGpuMs: Double
            let wallMs: Double
            let peakFootprintMiB: Double
            let metalAllocatedMiB: Double
            let availableProcMemoryMiB: Double
            let thermalState: String
        }

        var samples: [TileRunSample] = []
        var lastOutput: FullTileOutput?
        var lastProfile: EngineKernelProfile?

        for runIdx in 0..<3 {
            let wallStart = CFAbsoluteTimeGetCurrent()
            let out = try await engine.runFullTile(
                rgbInNCHW: rgbInNCHW,
                timestep: timestep,
                bakedTimestepIndex: bakedIndex,
                forceStrip512MiB: true
            )
            let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1000.0
            let prof = await engine.lastKernelProfile()
            let hwNow = HardwareProfile.current()

            XCTAssertEqual(out.heapSizeBytes, 512 * 1_048_576)
            XCTAssertEqual(out.rgbNCHW.count, 3 * 1024 * 1024)
            XCTAssertFalse(out.rgbNCHW.contains(where: { !$0.isFinite }), "Output tile contains NaN or Inf")

            let peakFootprint = prof?.peakFootprintMiB ?? 0
            XCTAssertLessThanOrEqual(
                peakFootprint,
                3430.4,
                "Peak dirty memory \(peakFootprint) MiB exceeded M5 3.35 GiB (3430.4 MiB) ceiling"
            )

            samples.append(TileRunSample(
                runIndex: runIdx,
                vaeEncGpuMs: out.vaeEncGpuMilliseconds,
                ditGpuMs: out.ditGpuMilliseconds,
                vaeDecGpuMs: out.vaeDecGpuMilliseconds,
                totalGpuMs: out.totalGpuMilliseconds,
                wallMs: wallMs,
                peakFootprintMiB: peakFootprint,
                metalAllocatedMiB: prof?.metalAllocatedMiB ?? 0,
                availableProcMemoryMiB: Double(hwNow.availableProcMemoryBytes) / 1_048_576.0,
                thermalState: ThermalLevel(systemState: ProcessInfo.processInfo.thermalState).rawValue
            ))
            lastOutput = out
            lastProfile = prof
        }

        // Write exact float32 tensor and lossless 8-bit PNG for Mac quality harness comparison
        if let finalOut = lastOutput {
            let f32OutURL = Self.outputsDirURL.appendingPathComponent("ios_studio_oracle_tile.f32")
            try UpcelloTensorIO.writeFloat32File(finalOut.rgbNCHW, to: f32OutURL)

            let hwc = Self.nchwToHWC(finalOut.rgbNCHW, width: 1024, height: 1024)
            let pngOutURL = Self.outputsDirURL.appendingPathComponent("ios_studio_oracle_tile.png")
            let meta = UpcelloSourceMetadata(
                width: 1024,
                height: 1024,
                originalBitDepth: 8,
                hasAlpha: false,
                colorSpaceICCData: nil,
                colorSpaceName: CGColorSpace.sRGB as String,
                properties: nil
            )
            try UpcelloImageIO.encode(
                rgbHWC: hwc,
                width: 1024,
                height: 1024,
                alphaPlane: nil,
                metadata: meta,
                to: pngOutURL,
                format: .png,
                bitDepth: 8,
                metadataPolicy: MetadataExportPolicy(stripGPS: true, includeIPTCDigitalSourceType: false, colorManagement: .sRGBReference)
            )
        }

        // Verify equivalence between 512 MiB strip-tiled heap and 768 MiB full-res heap:
        // - Reference (tierID == 3) stays strictly bit-exact BF16 (`0.0`).
        // - Studio (tierID != 3) uses Phase 1 V1 group-64 INT8 intermediates (`T0_i8`/`H0_1_i8`/`hConv_i8`)
        //   inside 512 MiB to eliminate multi-pass recomputation, verified by PSNR >= 44.0 dB,
        //   MAE < 0.005, and zero strip-seam discontinuity.
        var stripVsFullMaxAbsDiff: Float = 0
        var stripVsFullMAE: Double = 0
        var stripVsFullPSNR: Double = 999.0
        var stripSeamRatio: Double = 1.0
        if let stripRGB = lastOutput?.rgbNCHW {
            await engine.setProfilingEnabled(false)
            await engine.unloadModel()
            _ = try await engine.loadModel(at: modelURL, activationHeapMiB: 768)
            let fullOut = try await engine.runFullTile(
                rgbInNCHW: rgbInNCHW,
                timestep: timestep,
                bakedTimestepIndex: bakedIndex,
                forceStrip512MiB: false
            )
            let count = min(stripRGB.count, fullOut.rgbNCHW.count)
            var sumAbs: Double = 0
            var sumSq: Double = 0
            for i in 0..<count {
                let d = abs(stripRGB[i] - fullOut.rgbNCHW[i])
                if d > stripVsFullMaxAbsDiff { stripVsFullMaxAbsDiff = d }
                let dd = Double(d)
                sumAbs += dd
                sumSq += dd * dd
            }
            if count > 0 {
                stripVsFullMAE = sumAbs / Double(count)
                let mse = sumSq / Double(count)
                stripVsFullPSNR = (mse > 0.0) ? (10.0 * log10(1.0 / mse)) : 999.0
            }

            // Seam check on `(stripRGB - fullOut.rgbNCHW)` across 32-row strip boundaries vs interior rows
            if count == 3 * 1024 * 1024 {
                let plane = 1024 * 1024
                var boundaryJumpSum: Double = 0
                var boundaryJumpCount: Int = 0
                var interiorJumpSum: Double = 0
                var interiorJumpCount: Int = 0
                for c in 0..<3 {
                    let cOff = c * plane
                    for y in stride(from: 32, to: 1024, by: 32) {
                        let rowA = cOff + (y - 1) * 1024
                        let rowB = cOff + y * 1024
                        for x in 0..<1024 {
                            let diffA = Double(stripRGB[rowA + x] - fullOut.rgbNCHW[rowA + x])
                            let diffB = Double(stripRGB[rowB + x] - fullOut.rgbNCHW[rowB + x])
                            boundaryJumpSum += abs(diffB - diffA)
                        }
                        boundaryJumpCount += 1024
                    }
                    for y in stride(from: 16, to: 1024, by: 32) {
                        let rowA = cOff + (y - 1) * 1024
                        let rowB = cOff + y * 1024
                        for x in 0..<1024 {
                            let diffA = Double(stripRGB[rowA + x] - fullOut.rgbNCHW[rowA + x])
                            let diffB = Double(stripRGB[rowB + x] - fullOut.rgbNCHW[rowB + x])
                            interiorJumpSum += abs(diffB - diffA)
                        }
                        interiorJumpCount += 1024
                    }
                }
                let boundaryMean = boundaryJumpSum / Double(max(1, boundaryJumpCount))
                let interiorMean = interiorJumpSum / Double(max(1, interiorJumpCount))
                stripSeamRatio = (interiorMean > 1e-9) ? (boundaryMean / interiorMean) : 1.0
            }

            if fullOut.tierID == 3 {
                XCTAssertEqual(stripVsFullMaxAbsDiff, 0.0, "Reference 512 MiB strip vs 768 MiB full-res must be bit-exact")
            } else {
                XCTAssertGreaterThanOrEqual(
                    stripVsFullPSNR,
                    44.0,
                    "Studio 512 MiB strip vs 768 MiB full-res PSNR (\(stripVsFullPSNR) dB) fell below 44.0 dB"
                )
                XCTAssertLessThan(
                    stripVsFullMAE,
                    0.005,
                    "Studio 512 MiB strip vs 768 MiB full-res MAE (\(stripVsFullMAE)) exceeded 0.005"
                )
                XCTAssertLessThan(
                    stripSeamRatio,
                    2.0,
                    "Studio 512 MiB strip boundary discontinuity detected (seam ratio \(stripSeamRatio)x)"
                )
            }
        }

        let meanGpuMs = samples.map(\.totalGpuMs).reduce(0, +) / Double(samples.count)
        let bestGpuMs = samples.map(\.totalGpuMs).min() ?? 0
        let meanWallMs = samples.map(\.wallMs).reduce(0, +) / Double(samples.count)
        let maxFootprintMiB = samples.map(\.peakFootprintMiB).max() ?? 0

        struct OracleBenchmarkReport: Codable {
            let timestampISO8601: String
            let deviceName: String
            let modelTierID: String
            let usedGoldenOracleInput: Bool
            let forceStrip512MiB: Bool
            let firstLoadStats: EngineLoadStats
            let warmLoadStats: EngineLoadStats
            let meanTotalGpuMs: Double
            let bestTotalGpuMs: Double
            let meanWallMs: Double
            let maxPeakFootprintMiB: Double
            let stripVsFullMaxAbsDiff: Float
            let stripVsFullMAE: Double
            let stripVsFullPSNR: Double
            let stripSeamRatio: Double
            let runs: [TileRunSample]
            let lastKernelProfile: EngineKernelProfile?
        }

        let hw = HardwareProfile.current()
        let report = OracleBenchmarkReport(
            timestampISO8601: ISO8601DateFormatter().string(from: Date()),
            deviceName: hw.deviceName,
            modelTierID: ComputeTier.studio.rawValue,
            usedGoldenOracleInput: usedGoldenOracleInput,
            forceStrip512MiB: true,
            firstLoadStats: firstLoad,
            warmLoadStats: warmLoad,
            meanTotalGpuMs: meanGpuMs,
            bestTotalGpuMs: bestGpuMs,
            meanWallMs: meanWallMs,
            maxPeakFootprintMiB: maxFootprintMiB,
            stripVsFullMaxAbsDiff: stripVsFullMaxAbsDiff,
            stripVsFullMAE: stripVsFullMAE,
            stripVsFullPSNR: stripVsFullPSNR.isFinite ? stripVsFullPSNR : 999.0,
            stripSeamRatio: stripSeamRatio.isFinite ? stripSeamRatio : 1.0,
            runs: samples,
            lastKernelProfile: lastProfile
        )
        try writeJSONArtifact(report, filename: "ios_oracle_benchmark_telemetry.json")
        await engine.setProfilingEnabled(false)
        await engine.unloadModel()
        #endif
    }

    // MARK: - 3. Multi-Tile Real Photo Quality, Metadata Hygiene & Bit-Exact Checkpoint Resume

    func test03_MultiTileRealPhotoQualityMetadataAndBitExactCheckpointResume() async throws {
        #if targetEnvironment(simulator)
        throw XCTSkip("Requires physical Apple10+ device.")
        #else
        let modelURL = try await resolveStudioModelURL()
        let inputURL = try resolveOrCreateMultiTileSamplePhoto()

        let pngOutURL = Self.outputsDirURL.appendingPathComponent("ios_wildlife_x4_studio.png")
        let heicOutURL = Self.outputsDirURL.appendingPathComponent("ios_wildlife_x4_studio.heic")

        let strictPrivacyPolicy = MetadataExportPolicy(
            stripGPS: true,
            includeIPTCDigitalSourceType: true,
            colorManagement: .wideGamutPreserve
        )

        // Run A1: Uninterrupted 2-tile 4x upscale -> Lossless Display P3 PNG
        let pngSummary = try await UpcelloImagePipeline.upscaleFile(
            inputURL: inputURL,
            outputURL: pngOutURL,
            modelURL: modelURL,
            scale: .x4,
            creativity: .balanced,
            requestedBitDepth: 8,
            requestedFormat: .png,
            metadataPolicy: strictPrivacyPolicy,
            forceStrip512MiB: true,
            modelTierID: ComputeTier.studio.rawValue
        )
        XCTAssertEqual(pngSummary.totalTiles, 2, "384x256 at x4 must produce 2 tiles (1536x1024)")
        XCTAssertEqual(pngSummary.outputWidth, 1536)
        XCTAssertEqual(pngSummary.outputHeight, 1024)
        XCTAssertTrue(FileManager.default.fileExists(atPath: pngOutURL.path))

        // Run A2: Encode same upscaled decoded output / upscale to HEIC to validate HEIC GPS stripping + IPTC
        let heicSummary = try await UpcelloImagePipeline.upscaleFile(
            inputURL: inputURL,
            outputURL: heicOutURL,
            modelURL: modelURL,
            scale: .x4,
            creativity: .balanced,
            requestedBitDepth: 8,
            requestedFormat: .heic,
            metadataPolicy: strictPrivacyPolicy,
            forceStrip512MiB: true,
            modelTierID: ComputeTier.studio.rawValue
        )
        XCTAssertEqual(heicSummary.outputWidth, 1536)
        XCTAssertEqual(heicSummary.outputHeight, 1024)

        // Verify metadata hygiene on exported HEIC and PNG (zero GPS, valid dimensions)
        for exported in [pngOutURL, heicOutURL] {
            let src = try XCTUnwrap(CGImageSourceCreateWithURL(exported as CFURL, nil))
            let props = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any])
            XCTAssertEqual(props[kCGImagePropertyPixelWidth] as? Int, 1536)
            XCTAssertEqual(props[kCGImagePropertyPixelHeight] as? Int, 1024)
            XCTAssertNil(props[kCGImagePropertyGPSDictionary], "GPS dictionary must be stripped from \(exported.lastPathComponent)")
        }

        // Run B: Live A19 Pro 512 MiB Bit-Exact Multi-Tile Thermal Pause -> Checkpoint -> Disk Reload -> Resume
        let decoded = try UpcelloImageIO.decode(url: inputURL, colorManagement: .wideGamutPreserve)
        let engine = UpcelloInferenceEngine()
        _ = try await engine.loadModel(at: modelURL, activationHeapMiB: 512)

        let baseline = try await engine.upscaleRGBImage(
            srcRGBHWC: decoded.rgbHWC,
            srcWidth: decoded.width,
            srcHeight: decoded.height,
            scale: .x4,
            creativity: .balanced,
            forceStrip512MiB: true
        )

        let cpDir = Self.verificationRootURL.appendingPathComponent("TestCheckpoints_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: cpDir) }
        let cpStore = UpcelloTileCheckpointStore(rootDirectory: cpDir)

        let initialManifest = TileCheckpointManifest(
            inputPath: inputURL.path,
            inputFilename: inputURL.lastPathComponent,
            modelTierID: ComputeTier.studio.rawValue,
            scale: 4,
            creativity: 4,
            inputWidth: decoded.width,
            inputHeight: decoded.height,
            workingWidth: decoded.width,
            workingHeight: decoded.height,
            outputWidth: baseline.outputWidth,
            outputHeight: baseline.outputHeight,
            tileRows: baseline.tileRows,
            tileColumns: baseline.tileColumns,
            totalTiles: baseline.totalTiles
        )

        let pauseAfterTile1 = UpcelloImagePipeline.makeTileBoundaryHandler(
            checkpointStore: cpStore,
            initialManifest: initialManifest,
            shouldCancel: { false },
            thermalLevelProvider: { .critical },
            lowPowerProvider: { false }
        )

        var pausedCorrectly = false
        do {
            _ = try await engine.upscaleRGBImage(
                srcRGBHWC: decoded.rgbHWC,
                srcWidth: decoded.width,
                srcHeight: decoded.height,
                scale: .x4,
                creativity: .balanced,
                forceStrip512MiB: true,
                onTileBoundary: pauseAfterTile1
            )
        } catch UpcelloEngineError.pausedForThermal(let done, let total) {
            pausedCorrectly = (done == 1 && total == 2)
        }
        XCTAssertTrue(pausedCorrectly, "Expected .critical thermal pause right after tile 1 of 2")

        let savedManifest = try XCTUnwrap(cpStore.listResumableCheckpoints().first)
        XCTAssertEqual(savedManifest.completedTiles, 1)
        XCTAssertTrue(StorageProtectionPolicy.isExcludedFromBackup(at: cpStore.manifestURL(for: savedManifest.jobID)))

        let resumeState = try cpStore.loadResumeState(for: savedManifest)
        let resumedTileCounter = OSAllocatedUnfairLock<Int>(initialState: 0)
        let resumed = try await engine.upscaleRGBImage(
            srcRGBHWC: decoded.rgbHWC,
            srcWidth: decoded.width,
            srcHeight: decoded.height,
            scale: .x4,
            creativity: .balanced,
            forceStrip512MiB: true,
            resumeState: resumeState,
            onTileProgress: { _, _, _ in
                resumedTileCounter.withLock { $0 += 1 }
            }
        )
        XCTAssertEqual(resumedTileCounter.withLock { $0 }, 1, "Resumed run must execute ONLY tile 2")
        XCTAssertEqual(resumed.rgbHWC.count, baseline.rgbHWC.count)

        var maxAbsDiff: Float = 0
        for i in 0..<baseline.rgbHWC.count {
            let d = abs(baseline.rgbHWC[i] - resumed.rgbHWC[i])
            if d > maxAbsDiff { maxAbsDiff = d }
        }
        XCTAssertEqual(maxAbsDiff, 0.0, "iPhone 17 Pro multi-tile checkpoint resume must be 100% bit-exact (maxDiff=\(maxAbsDiff))")

        // Export resumed PNG for Mac-side diff confirmation
        let resumedPngURL = Self.outputsDirURL.appendingPathComponent("ios_wildlife_x4_studio_resumed.png")
        try UpcelloImageIO.encode(
            rgbHWC: resumed.rgbHWC,
            width: resumed.outputWidth,
            height: resumed.outputHeight,
            alphaPlane: nil,
            source: decoded,
            to: resumedPngURL,
            format: .png,
            bitDepth: 8,
            metadataPolicy: strictPrivacyPolicy
        )

        struct MultiTileCheckpointReport: Codable {
            let timestampISO8601: String
            let inputFilename: String
            let outputWidth: Int
            let outputHeight: Int
            let totalTiles: Int
            let pngTotalGpuMs: Double
            let heicTotalGpuMs: Double
            let baselineTotalGpuMs: Double
            let resumedTileCount: Int
            let resumedTileGpuMs: Double
            let checkpointResumeMaxAbsDiff: Float
            let gpsStrippedVerified: Bool
        }

        let report = MultiTileCheckpointReport(
            timestampISO8601: ISO8601DateFormatter().string(from: Date()),
            inputFilename: inputURL.lastPathComponent,
            outputWidth: baseline.outputWidth,
            outputHeight: baseline.outputHeight,
            totalTiles: baseline.totalTiles,
            pngTotalGpuMs: pngSummary.totalGpuMilliseconds,
            heicTotalGpuMs: heicSummary.totalGpuMilliseconds,
            baselineTotalGpuMs: baseline.totalGpuMilliseconds,
            resumedTileCount: resumedTileCounter.withLock { $0 },
            resumedTileGpuMs: resumed.totalGpuMilliseconds,
            checkpointResumeMaxAbsDiff: maxAbsDiff,
            gpsStrippedVerified: true
        )
        try writeJSONArtifact(report, filename: "ios_multitile_checkpoint_report.json")
        await engine.unloadModel()
        #endif
    }

    // MARK: - 4. Sustained 4K (4096x4096, 25 Tiles) Memory, Thermal & Seam Soak

    func test04_4K25TileMemoryThermalAndSeamSoak() async throws {
        #if targetEnvironment(simulator)
        throw XCTSkip("Requires physical Apple10+ device.")
        #else
        let modelURL = try await resolveStudioModelURL()
        let inputURL = try resolveOrCreate4KSoakInput()
        let outURL = Self.outputsDirURL.appendingPathComponent("ios_4k_25tile_studio.png")

        struct TileTelemetryPoint: Codable {
            let tileIndex: Int
            let totalTiles: Int
            let tileGpuMs: Double
            let availableProcMemoryMiB: Double
            let thermalState: String
        }

        let telemetryLock = OSAllocatedUnfairLock<[TileTelemetryPoint]>(initialState: [])
        let startThermal = ThermalLevel(systemState: ProcessInfo.processInfo.thermalState).rawValue
        let wallStart = CFAbsoluteTimeGetCurrent()

        await UpcelloInferenceEngine.shared.setProfilingEnabled(true)

        let summary = try await UpcelloImagePipeline.upscaleFile(
            inputURL: inputURL,
            outputURL: outURL,
            modelURL: modelURL,
            scale: .x4,
            creativity: .balanced,
            requestedBitDepth: 8,
            requestedFormat: .png,
            metadataPolicy: MetadataExportPolicy(stripGPS: true, includeIPTCDigitalSourceType: true, colorManagement: .wideGamutPreserve),
            forceStrip512MiB: true,
            checkpointStore: .shared,
            modelTierID: ComputeTier.studio.rawValue,
            onTileProgress: { done, total, tileMs in
                let hwNow = HardwareProfile.current()
                let pt = TileTelemetryPoint(
                    tileIndex: done,
                    totalTiles: total,
                    tileGpuMs: tileMs,
                    availableProcMemoryMiB: Double(hwNow.availableProcMemoryBytes) / 1_048_576.0,
                    thermalState: ThermalLevel(systemState: ProcessInfo.processInfo.thermalState).rawValue
                )
                telemetryLock.withLock { $0.append(pt) }
            }
        )

        let wallSec = CFAbsoluteTimeGetCurrent() - wallStart
        let profile = await UpcelloInferenceEngine.shared.lastKernelProfile()
        let points = telemetryLock.withLock { $0 }

        XCTAssertEqual(summary.outputWidth, 4096)
        XCTAssertEqual(summary.outputHeight, 4096)
        XCTAssertEqual(summary.totalTiles, 25)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outURL.path))

        let peakFootprintMiB = profile?.peakFootprintMiB ?? 0
        XCTAssertLessThanOrEqual(
            peakFootprintMiB,
            3430.4,
            "4K 25-tile soak exceeded 3.35 GiB dirty memory ceiling (observed \(peakFootprintMiB) MiB)"
        )

        struct FourKSoakReport: Codable {
            let timestampISO8601: String
            let deviceName: String
            let outputWidth: Int
            let outputHeight: Int
            let totalTiles: Int
            let totalGpuSeconds: Double
            let totalWallSeconds: Double
            let meanTileGpuMs: Double
            let peakFootprintMiB: Double
            let metalAllocatedMiB: Double
            let minAvailableProcMemoryMiB: Double
            let startThermalState: String
            let endThermalState: String
            let tileTelemetry: [TileTelemetryPoint]
        }

        let report = FourKSoakReport(
            timestampISO8601: ISO8601DateFormatter().string(from: Date()),
            deviceName: HardwareProfile.current().deviceName,
            outputWidth: summary.outputWidth,
            outputHeight: summary.outputHeight,
            totalTiles: summary.totalTiles,
            totalGpuSeconds: summary.totalGpuMilliseconds / 1000.0,
            totalWallSeconds: wallSec,
            meanTileGpuMs: points.isEmpty ? 0 : points.map(\.tileGpuMs).reduce(0, +) / Double(points.count),
            peakFootprintMiB: peakFootprintMiB,
            metalAllocatedMiB: profile?.metalAllocatedMiB ?? 0,
            minAvailableProcMemoryMiB: points.map(\.availableProcMemoryMiB).min() ?? 0,
            startThermalState: startThermal,
            endThermalState: ThermalLevel(systemState: ProcessInfo.processInfo.thermalState).rawValue,
            tileTelemetry: points
        )
        try writeJSONArtifact(report, filename: "ios_4k_25tile_soak_report.json")
        await UpcelloInferenceEngine.shared.setProfilingEnabled(false)
        await UpcelloInferenceEngine.shared.unloadModel()
        #endif
    }

    // MARK: - 5. Stage Real Share Extension Inbox Batch for UpcelloiOSUITests

    func test05_StageShareInboxBatchForUITests() async throws {
        #if targetEnvironment(simulator)
        throw XCTSkip("Requires physical Apple10+ device.")
        #else
        // Wait for the hosted UpcelloiOS app's startup `bootstrap()` task to complete its initial
        // `consumePendingShareInbox()` + `pruneOldFiles(...)` pass before staging the batch so the
        // host process cannot consume and delete `batch-1111...json` out from under `UpcelloiOSUITests`.
        try await Task.sleep(for: .seconds(2))

        let sampleURL = try resolveOrCreateMultiTileSamplePhoto()
        let inboxDir = UpcelloAppGroup.shareInboxDirectory()
        try FileManager.default.createDirectory(at: inboxDir, withIntermediateDirectories: true)
        _ = StorageProtectionPolicy.enforceRecursiveBackupExclusion(at: inboxDir)

        let stagedFileName = "uitest_wildlife_384x256.png"
        let destURL = inboxDir.appendingPathComponent(stagedFileName)
        let manifestURL = UpcelloShareInboxStore.manifestURL(for: Self.uiTestShareBatchID, root: inboxDir)

        func writeStagedBatch() throws {
            if FileManager.default.fileExists(atPath: destURL.path) {
                try FileManager.default.removeItem(at: destURL)
            }
            try FileManager.default.copyItem(at: sampleURL, to: destURL)
            try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: destURL.path)
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: destURL)

            let attrs = try FileManager.default.attributesOfItem(atPath: destURL.path)
            let bytes = (attrs[.size] as? NSNumber)?.uint64Value ?? 0

            let batch = UpcelloShareInboxBatch(
                id: Self.uiTestShareBatchID,
                items: [
                    UpcelloShareInboxItem(
                        originalFilename: "wildlife_384x256.png",
                        relativeFilePath: stagedFileName,
                        pixelWidth: 384,
                        pixelHeight: 256,
                        byteCount: bytes
                    )
                ]
            )
            try UpcelloShareInboxStore.saveBatch(batch, root: inboxDir)
        }

        try writeStagedBatch()

        // Confirm the manifest survives a brief settle window (and re-stage once if a slow startup pass consumed it)
        try await Task.sleep(for: .milliseconds(500))
        if !FileManager.default.fileExists(atPath: manifestURL.path) || !FileManager.default.fileExists(atPath: destURL.path) {
            try writeStagedBatch()
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: destURL.path), "Staged photo must exist in App Group Share Inbox")
        XCTAssertTrue(FileManager.default.fileExists(atPath: manifestURL.path), "Staged batch manifest must persist in App Group Share Inbox")
        #endif
    }

    // MARK: - Helpers

    private func resolveStudioModelURL() async throws -> URL {
        _ = try await ModelStore.shared.ensureProtectedDirectory()
        if let installed = try? await ModelStore.shared.resolveModelURL(specifier: ComputeTier.studio.rawValue) {
            return installed
        }
        if let staged = Self.findStagedInput(named: "kandinsky-sr2-studio.upcello") {
            let dest = ModelStore.defaultModelsDirectory().appendingPathComponent("kandinsky-sr2-studio.upcello")
            if FileManager.default.fileExists(atPath: dest.path) {
                try FileManager.default.removeItem(at: dest)
            }
            try FileManager.default.moveItem(at: staged, to: dest)
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: dest)
            return dest
        }
        throw XCTSkip("kandinsky-sr2-studio.upcello is not installed in ModelStore or staged in Documents.")
    }

    private func resolveOrCreateMultiTileSamplePhoto() throws -> URL {
        if let staged = Self.findStagedInput(named: "wildlife_384x256.png") {
            return staged
        }
        let fallback = Self.inputsDirURL.appendingPathComponent("synthetic_384x256.png")
        let w = 384
        let h = 256
        var rgb = [Float](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            for x in 0..<w {
                let p = (y * w + x) * 3
                let fx = Float(x) / Float(w - 1)
                let fy = Float(y) / Float(h - 1)
                let wave = 0.5 + 0.5 * sin(fx * 28.0) * cos(fy * 19.0)
                rgb[p + 0] = min(1, max(0, 0.12 + 0.72 * fx + 0.14 * wave))
                rgb[p + 1] = min(1, max(0, 0.18 + 0.62 * fy + 0.16 * (1.0 - wave)))
                rgb[p + 2] = min(1, max(0, 0.24 + 0.55 * (1.0 - fx * 0.5) * wave))
            }
        }
        let meta = UpcelloSourceMetadata(
            width: w,
            height: h,
            originalBitDepth: 8,
            hasAlpha: false,
            colorSpaceICCData: nil,
            colorSpaceName: CGColorSpace.displayP3 as String,
            properties: nil
        )
        try UpcelloImageIO.encode(
            rgbHWC: rgb,
            width: w,
            height: h,
            alphaPlane: nil,
            metadata: meta,
            to: fallback,
            format: .png,
            bitDepth: 8,
            metadataPolicy: .default
        )
        return fallback
    }

    private func resolveOrCreate4KSoakInput() throws -> URL {
        if let staged = Self.findStagedInput(named: "wildlife_1024x1024.png") {
            return staged
        }
        let fallback = Self.inputsDirURL.appendingPathComponent("synthetic_1024x1024.png")
        let w = 1024
        let h = 1024
        var rgb = [Float](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            for x in 0..<w {
                let p = (y * w + x) * 3
                let fx = Float(x) / Float(w - 1)
                let fy = Float(y) / Float(h - 1)
                let grid = ((x / 32 + y / 32) % 2 == 0) ? Float(0.15) : Float(0.0)
                rgb[p + 0] = min(1, 0.15 + 0.65 * fx + grid)
                rgb[p + 1] = min(1, 0.15 + 0.65 * fy + grid * 0.5)
                rgb[p + 2] = min(1, 0.25 + 0.5 * (1.0 - fx) + grid * 0.8)
            }
        }
        let meta = UpcelloSourceMetadata(
            width: w,
            height: h,
            originalBitDepth: 8,
            hasAlpha: false,
            colorSpaceICCData: nil,
            colorSpaceName: CGColorSpace.displayP3 as String,
            properties: nil
        )
        try UpcelloImageIO.encode(
            rgbHWC: rgb,
            width: w,
            height: h,
            alphaPlane: nil,
            metadata: meta,
            to: fallback,
            format: .png,
            bitDepth: 8,
            metadataPolicy: .default
        )
        return fallback
    }

    private static func makeDeterministicNCHW1024() -> [Float] {
        let s = 1024
        let plane = s * s
        var nchw = [Float](repeating: 0, count: 3 * plane)
        for y in 0..<s {
            let fy = Float(y) / Float(s - 1)
            for x in 0..<s {
                let fx = Float(x) / Float(s - 1)
                let idx = y * s + x
                nchw[idx] = fx
                nchw[plane + idx] = fy
                nchw[2 * plane + idx] = 0.5 * (1.0 - fx) + 0.5 * fy
            }
        }
        return nchw
    }

    private static func nchwToHWC(_ nchw: [Float], width: Int, height: Int) -> [Float] {
        let plane = width * height
        var hwc = [Float](repeating: 0, count: plane * 3)
        for i in 0..<plane {
            hwc[i * 3 + 0] = min(1.0, max(0.0, nchw[i]))
            hwc[i * 3 + 1] = min(1.0, max(0.0, nchw[plane + i]))
            hwc[i * 3 + 2] = min(1.0, max(0.0, nchw[2 * plane + i]))
        }
        return hwc
    }

    private func writeJSONArtifact<T: Encodable>(_ value: T, filename: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(value)
        let dest = Self.outputsDirURL.appendingPathComponent(filename)
        try data.write(to: dest, options: .atomic)
        let attachment = XCTAttachment(data: data, uniformTypeIdentifier: "public.json")
        attachment.name = filename
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}
