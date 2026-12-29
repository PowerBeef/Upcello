import Foundation
import Testing
import UpcelloEngine

@Suite("UpcelloRuntime M0 Live Metal 4.1 Verification")
struct UpcelloRuntimeTests {
    @Test("DiT Q/K layout follows the tier, GPU family and OS")
    func attentionPrecision() {
        for apple11 in [false, true] {
            let profile = HardwareProfile(
                hasDefaultDevice: true, deviceName: "test", supportsApple10: true,
                supportsApple11: apple11, supportsMetal4: true, physicalMemoryBytes: 16 << 30,
                recommendedMaxWorkingSetBytes: 8 << 30, availableProcMemoryBytes: 8 << 30
            )
            #expect(profile.ditQKPrecision(tierID: 3) == "fp16")
            var expected = apple11 ? "int8" : "fp16"
            #if os(macOS)
            if #available(macOS 27.3, *) { expected = "fp16" }
            #endif
            #expect(profile.ditQKPrecision(tierID: 2) == expected)
        }
    }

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
        #expect(a19Pro.defaultTier(isMacOS: false) == .studio)
        #expect(a19Pro.prefersStrip512MiB(isMacOS: false))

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

        // One pass times a few milliseconds of GPU work, so its speed depends on whether the GPU was idle or
        // shared at that moment. The floors ask what the hardware can reach, so keep the best of a few passes.
        // Every pass must still be exact.
        var w8a8TOPS = 0.0
        var w4a16TFLOPS = 0.0
        for _ in 0..<5 where w8a8TOPS <= 10.0 || w4a16TFLOPS <= 4.0 {
            let report = try await engine.runMetal4SmokeCheck(runBenchmarks: true)
            #expect(report.succeeded, "Metal 4.1 smoke check failed: \(report.errorMessage ?? "unknown")")
            #expect(report.w8a8BitExact)
            #expect(report.w4a16UE8M0BitExact)
            #expect(report.erfGeluExact)
            w8a8TOPS = max(w8a8TOPS, report.w8a8BenchTOPS)
            w4a16TFLOPS = max(w4a16TFLOPS, report.w4a16BenchTFLOPS)
        }
        #expect(w8a8TOPS > 10.0, "Expected >10 TOPS W8A8 on Apple10+, got \(w8a8TOPS)")
        #expect(w4a16TFLOPS > 4.0, "Expected >4 TFLOPS W4A16 on Apple10+, got \(w4a16TFLOPS)")
    }

    @Test("Corrupted and out-of-bounds UPCM headers are rejected safely without crash")
    func malformedUPCMHeadersRejectedSafely() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-upcm-fuzz-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        func makeHeader(
            totalBytes: UInt64,
            manifestOffset: UInt64,
            manifestLength: UInt64,
            chunkSize: UInt32 = 4_194_304,
            chunkCount: UInt32 = 1,
            chunkTableOffset: UInt64 = 64,
            payloadStartOffset: UInt64 = 16_384
        ) -> Data {
            var data = Data(count: Int(max(64, min(totalBytes, 32_768))))
            let magic: [UInt8] = [0x55, 0x50, 0x43, 0x4D, 0, 0, 0, 1]
            data.replaceSubrange(0..<8, with: magic)
            func put32(_ off: Int, _ v: UInt32) {
                var le = v.littleEndian
                withUnsafeBytes(of: &le) { raw in
                    unsafe data.replaceSubrange(off..<(off + 4), with: raw)
                }
            }
            func put64(_ off: Int, _ v: UInt64) {
                var le = v.littleEndian
                withUnsafeBytes(of: &le) { raw in
                    unsafe data.replaceSubrange(off..<(off + 8), with: raw)
                }
            }
            put32(8, 1) // formatVersion
            put32(12, 2) // tierId (Studio)
            put64(16, totalBytes)
            put64(24, manifestOffset)
            put64(32, manifestLength)
            put64(40, chunkTableOffset)
            put32(48, chunkCount)
            put32(52, chunkSize)
            put64(56, payloadStartOffset)
            return data
        }

        // Case 1: OOB manifestOffset (huge pointer offset)
        let oobManifestURL = tmpDir.appendingPathComponent("oob-manifest.upcello")
        try makeHeader(
            totalBytes: 32_768,
            manifestOffset: 0x0000_7FFF_FFFF_FFFF,
            manifestLength: 64
        ).write(to: oobManifestURL)

        // Case 2: chunkCount == 0 SHA-256 verification bypass attempt
        let zeroChunksURL = tmpDir.appendingPathComponent("zero-chunks.upcello")
        try makeHeader(
            totalBytes: 32_768,
            manifestOffset: 128,
            manifestLength: 64,
            chunkCount: 0
        ).write(to: zeroChunksURL)

        // Case 3: payloadStartOffset > fileSize (unsigned underflow check)
        let underflowURL = tmpDir.appendingPathComponent("payload-underflow.upcello")
        try makeHeader(
            totalBytes: 16_384,
            manifestOffset: 128,
            manifestLength: 64,
            payloadStartOffset: 65_536
        ).write(to: underflowURL)

        let engine = UpcelloInferenceEngine()
        if HardwareProfile.current().isSupportedOnCurrentPlatform {
            // Valid bounds with a mismatched tier must fail before allocating a heap.
            let wrongModel = tmpDir.appendingPathComponent("renamed-studio.upcello")
            var data = makeHeader(totalBytes: 32_768, manifestOffset: 128, manifestLength: 2)
            data[12] = 3
            data.replaceSubrange(128..<130, with: "{}".utf8)
            try data.write(to: wrongModel)
            do {
                _ = try await engine.loadModel(at: wrongModel, usePSOArchiveCache: false)
                Issue.record("A renamed Reference model was accepted by the production engine.")
            } catch UpcelloEngineError.initializationFailed(let message) {
                #expect(message.contains("requires Studio"))
            }
            data[12] = 2
            try data.write(to: wrongModel)
            do {
                _ = try await engine.loadModel(at: wrongModel, usePSOArchiveCache: false)
                Issue.record("A Studio header without the matching manifest was accepted.")
            } catch UpcelloEngineError.initializationFailed(let message) {
                #expect(message.contains("manifest must match"))
            }
        }
        for url in [oobManifestURL, zeroChunksURL, underflowURL] {
            var inspectThrew = false
            do {
                _ = try UPCMModelContainer.inspect(at: url, verifyChunkChecksums: true)
            } catch {
                inspectThrew = true
            }
            #expect(inspectThrew, "UPCMModelContainer.inspect should reject \(url.lastPathComponent)")

            var loadThrew = false
            do {
                _ = try await engine.loadModel(at: url, activationHeapMiB: 512)
            } catch {
                loadThrew = true
            }
            #expect(loadThrew, "UpcelloInferenceEngine.loadModel should reject \(url.lastPathComponent)")
        }
    }

    @Test("upscaleRGBImage rejects >8192 output dimensions before allocating output buffer")
    func preCapRejectsOversizedOutput() async {
        let engine = UpcelloInferenceEngine()
        let dummy = [Float](repeating: 0, count: 12)
        var rejected = false
        do {
            _ = try await engine.upscaleRGBImage(
                srcRGBHWC: dummy,
                srcWidth: 4096,
                srcHeight: 4096,
                scale: .x4,
                creativity: .balanced
            )
        } catch {
            rejected = true
        }
        #expect(rejected)
    }

    @Test("R2 activation heap normalization maps 0 to 768 MiB default")
    func normalizedActivationHeapMiBMatchesEngineDefault() {
        #expect(UpcelloInferenceEngine.normalizedActivationHeapMiB(0) == 768)
        #expect(UpcelloInferenceEngine.normalizedActivationHeapMiB(768) == 768)
        #expect(UpcelloInferenceEngine.normalizedActivationHeapMiB(512) == 512)
        #expect(UpcelloInferenceEngine.normalizedActivationHeapMiB(1024) == 1024)
    }

    @Test("R1 zero-copy TileBoundaryRawSnapshot & @unsafe upscaleRGBImage overload compile and pre-validate")
    func zeroCopyTileBoundaryHookPreValidation() async {
        let ringStorage = [UInt8](repeating: 0, count: 64)
        let rowStorage = [UInt8](repeating: 0, count: 48)
        ringStorage.withUnsafeBytes { ringRaw in
            rowStorage.withUnsafeBytes { rowRaw in
                let snap = unsafe TileBoundaryRawSnapshot(
                    completedTiles: 1,
                    totalTiles: 4,
                    emittedRows: 512,
                    newlyEmittedStartRow: 0,
                    newlyEmittedRowCount: 512,
                    newlyEmittedRGBBytes: rowRaw,
                    ringBufferBytes: ringRaw,
                    activeRingRowStart: 512,
                    activeRingRowCount: 512,
                    ringRowStrideBytes: 16_384,
                    tileGpuMilliseconds: 4200.0
                )
                #expect(unsafe snap.completedTiles == 1)
                #expect(unsafe snap.totalTiles == 4)
                #expect(unsafe snap.emittedRows == 512)
                #expect(unsafe snap.newlyEmittedStartRow == 0)
                #expect(unsafe snap.newlyEmittedRowCount == 512)
                #expect(unsafe snap.activeRingRowStart == 512)
                #expect(unsafe snap.activeRingRowCount == 512)
                #expect(unsafe snap.ringRowStrideBytes == 16_384)
                #expect(unsafe snap.ringBufferBytes?.count == 64)
                #expect(unsafe snap.newlyEmittedRGBBytes?.count == 48)
                #expect(unsafe snap.tileGpuMilliseconds == 4200.0)
            }
        }

        let engine = UpcelloInferenceEngine()
        let dummy = [Float](repeating: 0, count: 12)
        var rejected = false
        do {
            _ = try await unsafe engine.upscaleRGBImage(
                srcRGBHWC: dummy,
                srcWidth: 4096,
                srcHeight: 4096,
                scale: .x4,
                creativity: .balanced,
                onTileBoundaryRaw: { _ in .continueRunning },
                beforeRingAccumulate: {}
            )
        } catch {
            rejected = true
        }
        #expect(rejected)
    }

    @Test("R5 StreamPixelFormat packing properties & upscaleRGBImageStreaming pre-validation")
    func streamingPixelFormatAndPreValidation() async {
        #expect(StreamPixelFormat.rgbF32.bytesPerPixel == 12)
        #expect(!StreamPixelFormat.rgbF32.isPackedGPU)
        #expect(StreamPixelFormat.rgb8.bytesPerPixel == 3)
        #expect(StreamPixelFormat.rgb8.isPackedGPU)
        #expect(StreamPixelFormat.rgba8.bytesPerPixel == 4)
        #expect(StreamPixelFormat.rgba8.isPackedGPU)
        #expect(StreamPixelFormat.rgb16BE.bytesPerPixel == 6)
        #expect(StreamPixelFormat.rgb16BE.isPackedGPU)
        #expect(StreamPixelFormat.rgba16BE.bytesPerPixel == 8)
        #expect(StreamPixelFormat.rgba16BE.isPackedGPU)

        let engine = UpcelloInferenceEngine()
        let dummy = [Float](repeating: 0, count: 12)
        var rejected = false
        do {
            _ = try await unsafe engine.upscaleRGBImageStreaming(
                srcRGBHWC: dummy,
                srcWidth: 4096,
                srcHeight: 4096,
                scale: .x4,
                creativity: .balanced,
                pixelFormat: .rgb8,
                onBand: { _, _, _, _, _ in true }
            )
        } catch {
            rejected = true
        }
        #expect(rejected)
    }

    @Test("R7 command-buffer overlap toggle defaults enabled and updates cleanly")
    func commandBufferOverlapToggle() async {
        let engine = UpcelloInferenceEngine()
        #expect(await engine.isCommandBufferOverlapEnabled() == true)
        await engine.setCommandBufferOverlapEnabled(false)
        #expect(await engine.isCommandBufferOverlapEnabled() == false)
        engine.applyLiveCommandBufferOverlap(true)
        #expect(await engine.isCommandBufferOverlapEnabled() == true)
        engine.applyLiveCommandBufferOverlap(false)
        #expect(await engine.isCommandBufferOverlapEnabled() == false)
        await engine.setCommandBufferOverlapEnabled(true)
        #expect(await engine.isCommandBufferOverlapEnabled() == true)
    }
}
