import Foundation
import os
import Testing
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies

@Suite("Upcello M5 iOS Checkpointing, Thermal Pacing, App Group & Share/Widget Tests")
struct M5iOSCheckpointAndPolicyTests {
    // MARK: - 1. Per-Tile Checkpoint Store Persistence & Guideline 2.23 Exclusion

    @Test("UpcelloTileCheckpointStore persists row slices + Hann ring atomically and enforces Guideline 2.23 backup exclusion")
    func tileCheckpointStoreRoundTripAndBackupExclusion() throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-m5-cp-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        let inputURL = tmpRoot.appendingPathComponent("source_photo.png")
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: inputURL)

        let cpDir = tmpRoot.appendingPathComponent("Checkpoints", isDirectory: true)
        let store = UpcelloTileCheckpointStore(rootDirectory: cpDir)
        let audit = try store.ensureProtectedDirectory()
        #expect(audit.failedPaths.isEmpty)
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: cpDir))

        let jobID = UUID()
        let outW = 16
        let outH = 8
        let ringBytes = Data((0..<128).map { UInt8(($0 * 7) & 0xFF) })

        // Boundary 1: mid-row (tile 1 of 4, 0 emitted rows, non-empty Hann ring)
        var manifest = TileCheckpointManifest(
            jobID: jobID,
            inputPath: inputURL.path,
            inputFilename: "source_photo.png",
            modelTierID: "kandinsky-sr2-studio",
            scale: 4,
            creativity: 4,
            inputWidth: 4,
            inputHeight: 2,
            workingWidth: 4,
            workingHeight: 2,
            outputWidth: outW,
            outputHeight: outH,
            tileRows: 2,
            tileColumns: 2,
            totalTiles: 4,
            completedTiles: 1,
            emittedRows: 0,
            ringBufferBytes: UInt64(ringBytes.count),
            accumulatedTileGpuMilliseconds: 4500
        )
        try store.saveBoundary(
            manifest: manifest,
            newlyEmittedStartRow: 0,
            newlyEmittedRowCount: 0,
            newlyEmittedRGBData: nil,
            ringBufferData: ringBytes
        )
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: store.manifestURL(for: jobID)))
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: store.ringBufferURL(for: jobID)))

        // Boundary 2: end of row 0 (tile 2 of 4, 4 finalized rows written via pwrite)
        let rowFloats: [Float] = (0..<(4 * outW * 3)).map { Float($0) / 1000.0 }
        let rowData = rowFloats.withUnsafeBytes { unsafe Data($0) }
        let ringBytes2 = Data((0..<128).map { UInt8(($0 * 13 + 5) & 0xFF) })
        manifest.completedTiles = 2
        manifest.emittedRows = 4
        manifest.pauseReason = "thermal_critical"
        try store.saveBoundary(
            manifest: manifest,
            newlyEmittedStartRow: 0,
            newlyEmittedRowCount: 4,
            newlyEmittedRGBData: rowData,
            ringBufferData: ringBytes2
        )

        let listed = store.listResumableCheckpoints()
        #expect(listed.count == 1)
        #expect(listed.first?.jobID == jobID)
        #expect(listed.first?.completedTiles == 2)
        #expect(listed.first?.emittedRows == 4)
        #expect(listed.first?.pauseReason == "thermal_critical")

        let resume = try store.loadResumeState(for: try #require(listed.first))
        #expect(resume.completedTiles == 2)
        #expect(resume.emittedRows == 4)
        #expect(resume.emittedRGBData == rowData)
        #expect(resume.ringBufferData == ringBytes2)
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: store.outputRowsURL(for: jobID)))

        store.removeCheckpoint(jobID: jobID)
        #expect(store.listResumableCheckpoints().isEmpty)
    }

    // MARK: - 2. Per-Tile Thermal Pacing (.serious) & Auto-Pause (.critical)

    @Test("Tile boundary handler applies .serious thermal cooldown and pauses cleanly with checkpoint on .critical")
    func thermalBoundaryPacingAndAutoPause() throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-m5-therm-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)

        let srcURL = tmpRoot.appendingPathComponent("photo.heic")
        try Data([0x00, 0x01]).write(to: srcURL)
        let store = UpcelloTileCheckpointStore(rootDirectory: tmpRoot.appendingPathComponent("cp", isDirectory: true))

        let thermalState = OSAllocatedUnfairLock<ThermalLevel>(initialState: .serious)
        let lastBanner = OSAllocatedUnfairLock<String?>(initialState: nil)
        let ringData = Data(repeating: 0x2A, count: 64)

        let initial = TileCheckpointManifest(
            inputPath: srcURL.path,
            inputFilename: "photo.heic",
            modelTierID: "kandinsky-sr2-studio",
            scale: 4,
            creativity: 4,
            inputWidth: 256,
            inputHeight: 256,
            workingWidth: 256,
            workingHeight: 256,
            outputWidth: 1024,
            outputHeight: 1024,
            tileRows: 1,
            tileColumns: 3,
            totalTiles: 3
        )

        let handler = UpcelloImagePipeline.makeTileBoundaryHandler(
            checkpointStore: store,
            initialManifest: initial,
            shouldCancel: { false },
            thermalLevelProvider: { thermalState.withLock { $0 } },
            lowPowerProvider: { false },
            onThermalBanner: { b in lastBanner.withLock { $0 = b } }
        )

        // Tile 1 under .serious -> paces (~140 ms cooldown) and continues
        let t0 = CFAbsoluteTimeGetCurrent()
        let act1 = handler(TileBoundarySnapshot(
            completedTiles: 1,
            totalTiles: 3,
            emittedRows: 0,
            newlyEmittedStartRow: 0,
            newlyEmittedRowCount: 0,
            newlyEmittedRGBData: nil,
            ringBufferData: ringData,
            tileGpuMilliseconds: 4000
        ))
        let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        #expect(act1 == .continueRunning)
        #expect(dtMs >= 110.0, "Expected .serious thermal cooldown (~140 ms), observed \(dtMs) ms")
        #expect(lastBanner.withLock { $0 }?.localizedCaseInsensitiveContains("warm") == true)

        // Tile 2 under .critical -> saves checkpoint with pauseReason == thermal_critical and returns .pauseThermal
        thermalState.withLock { $0 = .critical }
        let act2 = handler(TileBoundarySnapshot(
            completedTiles: 2,
            totalTiles: 3,
            emittedRows: 0,
            newlyEmittedStartRow: 0,
            newlyEmittedRowCount: 0,
            newlyEmittedRGBData: nil,
            ringBufferData: ringData,
            tileGpuMilliseconds: 4100
        ))
        #expect(act2 == .pauseThermal)
        let saved = store.loadManifest(jobID: initial.jobID)
        #expect(saved?.completedTiles == 2)
        #expect(saved?.pauseReason == "thermal_critical")
    }

    // MARK: - 3. Share Extension Inbox Handoff & Widget Status Snapshot

    @Test("UpcelloShareInboxStore and UpcelloWidgetStatusSnapshot round-trip cleanly with backup exclusion")
    func shareInboxAndWidgetSnapshotRoundTrip() throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-m5-group-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        let inboxDir = tmpRoot.appendingPathComponent("Inbox", isDirectory: true)
        try FileManager.default.createDirectory(at: inboxDir, withIntermediateDirectories: true)
        let f1 = inboxDir.appendingPathComponent("share_a.heic")
        let f2 = inboxDir.appendingPathComponent("share_b.png")
        try Data([0xAA, 0xBB]).write(to: f1)
        try Data([0xCC, 0xDD]).write(to: f2)

        let batch = UpcelloShareInboxBatch(items: [
            UpcelloShareInboxItem(originalFilename: "IMG_001.HEIC", relativeFilePath: "share_a.heic", pixelWidth: 4032, pixelHeight: 3024, byteCount: 2),
            UpcelloShareInboxItem(originalFilename: "IMG_002.PNG", relativeFilePath: "share_b.png", pixelWidth: 1024, pixelHeight: 1024, byteCount: 2),
        ])
        try UpcelloShareInboxStore.saveBatch(batch, root: inboxDir)
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: UpcelloShareInboxStore.manifestURL(for: batch.id, root: inboxDir)))

        let consumed = UpcelloShareInboxStore.consumeBatch(id: batch.id, root: inboxDir)
        #expect(consumed.count == 2)
        #expect(consumed.map(\.lastPathComponent) == ["share_a.heic", "share_b.png"])
        // Consuming a second time returns empty (manifest deleted once consumed)
        #expect(UpcelloShareInboxStore.consumeBatch(id: batch.id, root: inboxDir).isEmpty)

        // Widget snapshot round-trip
        let widgetDir = tmpRoot.appendingPathComponent("Widget", isDirectory: true)
        let snap = UpcelloWidgetStatusSnapshot(
            installedTierName: "Studio",
            installedModelCount: 1,
            lastFilename: "sunset.heic",
            lastInputDimensions: "1024×768",
            lastOutputDimensions: "4096×3072",
            lastScale: 4,
            lastDurationSeconds: 21.5,
            activeJobTitle: nil,
            activeCompletedTiles: 0,
            activeTotalTiles: 0,
            resumableCheckpointCount: 1
        )
        UpcelloWidgetStatusSnapshot.save(snap, root: widgetDir)
        let loaded = UpcelloWidgetStatusSnapshot.load(root: widgetDir)
        #expect(loaded.installedTierName == "Studio")
        #expect(loaded.lastFilename == "sunset.heic")
        #expect(loaded.lastOutputDimensions == "4096×3072")
        #expect(loaded.resumableCheckpointCount == 1)
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: UpcelloWidgetStatusSnapshot.statusFileURL(root: widgetDir)))
    }

    // MARK: - 4. Live Apple10+ Metal 4.1 Multi-Tile Bit-Exact Checkpoint Pause & Resume Proof

    @Test("Live Metal 4.1 512 MiB strip-tiled multi-tile checkpoint pause -> disk reload -> resume is bit-exact (0.000000 diff)")
    func liveMetal4MultiTileCheckpointResumeBitExact() async throws {
        guard ProcessInfo.processInfo.environment["UPCELLO_RUN_LIVE_CHECKPOINT_TEST"] == "1" else {
            return
        }
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let studioURL = repoRoot.appendingPathComponent("Models/packed/kandinsky-sr2-studio.upcello")
        guard FileManager.default.fileExists(atPath: studioURL.path) else {
            return
        }

        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-m5-live-cp-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        // Deterministic 384x256 synthetic gradient photo -> at x4 yields 1536x1024 (1x2 = 2 tiles!)
        let w = 384
        let h = 256
        var srcRGB = [Float](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            for x in 0..<w {
                let p = (y * w + x) * 3
                srcRGB[p + 0] = Float(x) / Float(w - 1)
                srcRGB[p + 1] = Float(y) / Float(h - 1)
                srcRGB[p + 2] = 0.25 + 0.5 * Float((x &* 3 + y &* 5) % 97) / 97.0
            }
        }
        let syntheticInputURL = tmpRoot.appendingPathComponent("live_test.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: syntheticInputURL)

        let engine = UpcelloInferenceEngine()
        _ = try await engine.loadModel(at: studioURL, activationHeapMiB: 512)

        // 1. Uninterrupted baseline (2 tiles, 512 MiB strip-tiled iOS heap mode)
        let baseline = try await engine.upscaleRGBImage(
            srcRGBHWC: srcRGB,
            srcWidth: w,
            srcHeight: h,
            scale: .x4,
            creativity: .balanced,
            forceStrip512MiB: true
        )
        #expect(baseline.totalTiles == 2)
        #expect(baseline.outputWidth == 1536 && baseline.outputHeight == 1024)

        // 2. Run with thermal critical pause triggered right after tile 1 -> checkpoint saved to disk
        let cpStore = UpcelloTileCheckpointStore(rootDirectory: tmpRoot.appendingPathComponent("Checkpoints", isDirectory: true))
        let initialManifest = TileCheckpointManifest(
            inputPath: syntheticInputURL.path,
            inputFilename: "live_test.png",
            modelTierID: "kandinsky-sr2-studio",
            scale: 4,
            creativity: 4,
            inputWidth: w,
            inputHeight: h,
            workingWidth: w,
            workingHeight: h,
            outputWidth: 1536,
            outputHeight: 1024,
            tileRows: 1,
            tileColumns: 2,
            totalTiles: 2
        )
        let pauseAfterTile1 = UpcelloImagePipeline.makeTileBoundaryHandler(
            checkpointStore: cpStore,
            initialManifest: initialManifest,
            shouldCancel: { false },
            thermalLevelProvider: { .critical },
            lowPowerProvider: { false }
        )

        var pausedAsExpected = false
        do {
            _ = try await engine.upscaleRGBImage(
                srcRGBHWC: srcRGB,
                srcWidth: w,
                srcHeight: h,
                scale: .x4,
                creativity: .balanced,
                forceStrip512MiB: true,
                onTileBoundary: pauseAfterTile1
            )
        } catch UpcelloEngineError.pausedForThermal(let done, let total) {
            pausedAsExpected = (done == 1 && total == 2)
        }
        #expect(pausedAsExpected, "Expected engine to pause cleanly after tile 1 of 2 under .critical thermal state")

        // 3. Reload checkpoint from disk and resume tile 2 of 2!
        let savedList = cpStore.listResumableCheckpoints()
        let savedManifest = try #require(savedList.first)
        #expect(savedManifest.completedTiles == 1)
        #expect(savedManifest.emittedRows == 0)

        let resumeState = try cpStore.loadResumeState(for: savedManifest)
        let tilesExecutedOnResume = OSAllocatedUnfairLock<Int>(initialState: 0)
        let resumed = try await engine.upscaleRGBImage(
            srcRGBHWC: srcRGB,
            srcWidth: w,
            srcHeight: h,
            scale: .x4,
            creativity: .balanced,
            forceStrip512MiB: true,
            resumeState: resumeState,
            onTileProgress: { _, _, _ in
                tilesExecutedOnResume.withLock { $0 += 1 }
            }
        )
        #expect(tilesExecutedOnResume.withLock { $0 } == 1, "Resumed run must execute ONLY tile 2, skipping tile 1!")
        #expect(resumed.rgbHWC.count == baseline.rgbHWC.count)

        var maxDiff: Float = 0
        for i in 0..<baseline.rgbHWC.count {
            let d = abs(baseline.rgbHWC[i] - resumed.rgbHWC[i])
            if d > maxDiff { maxDiff = d }
        }
        #expect(maxDiff == 0.0, "Bit-exact multi-tile checkpoint resume failed: maxDiff = \(maxDiff)")
        await engine.unloadModel()
    }
}
