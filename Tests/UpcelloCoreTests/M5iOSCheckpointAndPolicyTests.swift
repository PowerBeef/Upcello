import CoreGraphics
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

        let encoded = try JSONEncoder().encode(manifest)
        let legacyJSON = String(decoding: encoded, as: UTF8.self)
            .replacingOccurrences(of: "kandinsky-sr2-studio", with: "kandinsky-sr2-reference")
        let legacy = try JSONDecoder().decode(TileCheckpointManifest.self, from: Data(legacyJSON.utf8))
        do {
            _ = try store.loadResumeState(for: legacy)
            Issue.record("A Reference checkpoint must never resume with Studio.")
        } catch TileCheckpointError.unsupportedModel {
            // The original job must still be intact after a rejected resume.
        }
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

    @Test("UpcelloShareInboxStore.pruneOldFiles preserves >24h payloads referenced by pending manifests and prunes unreferenced orphans")
    func shareInboxPrunePreservesPendingManifestPayloads() throws {
        let fm = FileManager.default
        let tmpRoot = fm.temporaryDirectory
            .appendingPathComponent("upcello-share-prune-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tmpRoot) }

        let inboxDir = tmpRoot.appendingPathComponent("Inbox", isDirectory: true)
        try fm.createDirectory(at: inboxDir, withIntermediateDirectories: true)

        let stagedFile = inboxDir.appendingPathComponent("share_old_photo.png")
        let orphanOldFile = inboxDir.appendingPathComponent("orphan_old_photo.png")
        let orphanRecentFile = inboxDir.appendingPathComponent("orphan_recent_photo.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: stagedFile)
        try Data([0x01, 0x02, 0x03, 0x04]).write(to: orphanOldFile)
        try Data([0x05, 0x06, 0x07, 0x08]).write(to: orphanRecentFile)

        // Backdate both the manifest-referenced photo and the orphan photo to 48 hours ago.
        let fortyEightHoursAgo = Date().addingTimeInterval(-48.0 * 3600.0)
        try fm.setAttributes([.modificationDate: fortyEightHoursAgo], ofItemAtPath: stagedFile.path)
        try fm.setAttributes([.modificationDate: fortyEightHoursAgo], ofItemAtPath: orphanOldFile.path)

        let batch = UpcelloShareInboxBatch(items: [
            UpcelloShareInboxItem(
                originalFilename: "old_vacation.png",
                relativeFilePath: stagedFile.lastPathComponent,
                pixelWidth: 384,
                pixelHeight: 256,
                byteCount: 4
            ),
        ])
        try UpcelloShareInboxStore.saveBatch(batch, root: inboxDir)
        let manifestURL = UpcelloShareInboxStore.manifestURL(for: batch.id, root: inboxDir)

        // Prune before consumption: manifest-referenced 48h-old payload must survive, while
        // unreferenced 48h-old orphan is removed and recent orphan survives.
        UpcelloShareInboxStore.pruneOldFiles(olderThanHours: 24, root: inboxDir)
        #expect(fm.fileExists(atPath: manifestURL.path))
        #expect(fm.fileExists(atPath: stagedFile.path))
        #expect(!fm.fileExists(atPath: orphanOldFile.path))
        #expect(fm.fileExists(atPath: orphanRecentFile.path))

        // Consume pending batch, then prune immediately (matching IOSStudioStore.bootstrap() order):
        // consumed file's mtime is refreshed on consume so async image loading keeps the file alive.
        let consumed = UpcelloShareInboxStore.consumeAllPendingBatches(root: inboxDir)
        #expect(consumed.map(\.lastPathComponent) == [stagedFile.lastPathComponent])
        #expect(!fm.fileExists(atPath: manifestURL.path))

        UpcelloShareInboxStore.pruneOldFiles(olderThanHours: 24, root: inboxDir)
        #expect(fm.fileExists(atPath: stagedFile.path))

        // Once the consumed file ages past 24h with no pending manifest, prune removes it cleanly.
        try fm.setAttributes([.modificationDate: fortyEightHoursAgo], ofItemAtPath: stagedFile.path)
        UpcelloShareInboxStore.pruneOldFiles(olderThanHours: 24, root: inboxDir)
        #expect(!fm.fileExists(atPath: stagedFile.path))
    }

    // MARK: - 4. Live Apple10+ Metal 4.1 Multi-Tile Bit-Exact Checkpoint Pause & Resume Proof

    @Test("Live Metal 4.1 512 MiB strip-tiled multi-tile checkpoint pause -> disk reload -> resume is bit-exact (0.000000 diff)",
          .enabled(if: ProcessInfo.processInfo.environment["UPCELLO_RUN_LIVE_CHECKPOINT_TEST"] == "1",
                   "Run scripts/dev.sh live-test with Studio installed"))
    func liveMetal4MultiTileCheckpointResumeBitExact() async throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let studioURL = repoRoot.appendingPathComponent("Models/packed/kandinsky-sr2-studio.upcello")
        try #require(FileManager.default.fileExists(atPath: studioURL.path), "Missing Studio in Models/packed")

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

    @Test("Live checkpointed export waits for a pending write at raised priority, matches a plain export and resumes bit-exact",
          .enabled(if: ProcessInfo.processInfo.environment["UPCELLO_RUN_LIVE_CHECKPOINT_TEST"] == "1",
                   "Run scripts/dev.sh live-test with Studio installed"))
    func liveCheckpointedExportDrainsPendingWrites() async throws {
        let studioURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Models/packed/kandinsky-sr2-studio.upcello")
        try #require(FileManager.default.fileExists(atPath: studioURL.path), "Missing Studio in Models/packed")

        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-live-drain-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        let inputURL = tmpRoot.appendingPathComponent("live_export.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: inputURL)

        // 384x384 at x4 is 1536x1536 in 2x2 tiles, so tile 2 also emits finished rows into its checkpoint.
        let side = 384
        var rgb = [Float](repeating: 0, count: side * side * 3)
        for y in 0..<side {
            for x in 0..<side {
                let p = (y * side + x) * 3
                rgb[p + 0] = Float(x) / Float(side - 1)
                rgb[p + 1] = Float(y) / Float(side - 1)
                rgb[p + 2] = 0.25 + 0.5 * Float((x &* 3 + y &* 5) % 97) / 97.0
            }
        }
        let decoded = UpcelloDecodedImage(
            width: side, height: side, originalBitDepth: 8, hasAlpha: false, rgbHWC: rgb, alphaPlane: nil,
            colorSpaceICCData: nil, colorSpaceName: nil, properties: nil, gainMap: nil
        )
        let engine = UpcelloInferenceEngine()

        // 1. Plain export
        let plain = try await UpcelloImagePipeline.upscaleInMemory(
            decoded: decoded, inputPath: inputURL.path, modelURL: studioURL, scale: .x4,
            forceStrip512MiB: true, engine: engine
        )
        #expect(plain.summary.totalTiles == 4)

        // 2. Same export with checkpoints, through the call the iOS app makes. A checkpoint write normally ends
        // long before the next tile needs the ring, so hold the queue until something waits on it.
        let store = UpcelloTileCheckpointStore(rootDirectory: tmpRoot.appendingPathComponent("Checkpoints", isDirectory: true))
        let copyURL = tmpRoot.appendingPathComponent("CheckpointsAfterTile3", isDirectory: true)
        let writer = AsyncCheckpointWriter(store: store)
        let heldPriority = OSAllocatedUnfairLock<(start: Int32, end: Int32)>(initialState: (-1, -1))
        let checkpointed = try await UpcelloImagePipeline.upscaleInMemory(
            decoded: decoded, inputPath: inputURL.path, modelURL: studioURL, scale: .x4,
            forceStrip512MiB: true, checkpointStore: store, engine: engine,
            onTileProgress: { completed, _, _ in
                if completed == 2 {
                    // Progress is reported just before the engine queues this tile's checkpoint behind the held write.
                    Self.smallWrite(on: writer) {
                        let start = Self.effectiveThreadPriority()
                        let deadline = ContinuousClock.now + .seconds(20)
                        while Self.effectiveThreadPriority() <= start, ContinuousClock.now < deadline {
                            usleep(1_000)
                        }
                        heldPriority.withLock { $0 = (start, Self.effectiveThreadPriority()) }
                    }
                } else if completed == 3 {
                    // Tile 3 has just changed the ring, so tile 2's checkpoint must already be complete on disk.
                    try? FileManager.default.copyItem(at: store.rootDirectory, to: copyURL)
                }
            },
            checkpointWriter: writer
        )
        let held = heldPriority.withLock { $0 }
        #expect(held.start >= 0 && held.end > held.start, "Held write stayed at \(held.start) while the engine waited")
        #expect(writer.lastErrorDescription == nil)
        #expect(writer.completedWriteCount == 4, "Expected the held write and the checkpoints for tiles 1 to 3")
        let checkpointedMatches = checkpointed.rgbHWC == plain.rgbHWC
        #expect(checkpointedMatches, "Saving checkpoints changed the export")

        // 3. Resume from tile 2's checkpoint. Any tile 3 data in it would be blended twice here.
        let copy = UpcelloTileCheckpointStore(rootDirectory: copyURL)
        let saved = try #require(copy.listResumableCheckpoints().first { $0.inputFilename == inputURL.lastPathComponent })
        #expect(saved.completedTiles == 2)
        #expect(saved.emittedRows > 0)
        #expect(store.loadManifest(jobID: saved.jobID) == nil, "A finished export must remove its checkpoint")
        let resumedTiles = OSAllocatedUnfairLock(initialState: 0)
        let resumed = try await UpcelloImagePipeline.upscaleInMemory(
            decoded: decoded, inputPath: inputURL.path, modelURL: studioURL, scale: .x4,
            forceStrip512MiB: true, checkpointStore: copy, resumeManifest: saved, engine: engine,
            onTileProgress: { _, _, _ in resumedTiles.withLock { $0 += 1 } }
        )
        #expect(resumedTiles.withLock { $0 } == 2, "Resume must run only tiles 3 and 4")
        let resumedMatches = resumed.rgbHWC == plain.rgbHWC
        #expect(resumedMatches, "Resuming from tile 2's checkpoint changed the export")
        await engine.unloadModel()
    }

    // MARK: - 5. Phase 0A (R1): Active-Band Ring Persistence, Alternating Slots & Crash Safety

    @Test("Active-band ring checkpoint persists only active modulo rows (incl. wrap-around), alternates ring.a/ring.b, survives mid-write crash, and loads legacy ring.bin")
    func activeBandRingCheckpointAndAlternatingSlotCrashSafety() throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-p0a-ring-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)

        let inputURL = tmpRoot.appendingPathComponent("photo.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: inputURL)

        let store = UpcelloTileCheckpointStore(rootDirectory: tmpRoot.appendingPathComponent("Checkpoints", isDirectory: true))
        _ = try store.ensureProtectedDirectory()

        // workingHeight=500, scale=4 -> outputHeight=2000, ys=[0, 192, 244], hrY0=[0, 768, 976]
        let outW = 32
        let outH = 2000
        let ringRows = UpcelloTileCheckpointStore.ringCapacityRows
        let rowStrideFloats = outW * 4
        let rowStrideBytes = UpcelloTileCheckpointStore.ringRowByteStride(outputWidth: outW)
        let fullRingBytes = UpcelloTileCheckpointStore.fullRingByteCount(outputWidth: outW)
        let jobID = UUID()

        // --- Boundary 1: End of tile row 0 (completedTiles=2, emittedRows=768) -> active [768..<1024), 256 rows (4x smaller!) ---
        var ring1 = [Float](repeating: 0, count: ringRows * rowStrideFloats)
        // Deliberately write non-zero garbage into inactive rows [0..<768) to prove they are NOT saved and restore to 0.0
        for r in 0..<768 {
            ring1[r * rowStrideFloats] = 999.0
        }
        for r in 768..<1024 {
            for x in 0..<outW {
                let idx = r * rowStrideFloats + x * 4
                ring1[idx + 0] = Float(r) * 0.001 + Float(x) * 0.0001
                ring1[idx + 1] = Float(r - 768) * 0.002
                ring1[idx + 2] = Float(x) * 0.01
                ring1[idx + 3] = 0.75
            }
        }
        let emitted1 = [Float](repeating: 0.42, count: 768 * outW * 3)

        var manifest = TileCheckpointManifest(
            jobID: jobID,
            inputPath: inputURL.path,
            inputFilename: "photo.png",
            modelTierID: "kandinsky-sr2-studio",
            scale: 4,
            creativity: 4,
            inputWidth: 8,
            inputHeight: 500,
            workingWidth: 8,
            workingHeight: 500,
            outputWidth: outW,
            outputHeight: outH,
            tileRows: 3,
            tileColumns: 2,
            totalTiles: 6,
            completedTiles: 2,
            emittedRows: 768
        )

        let saved1: TileCheckpointManifest = try emitted1.withUnsafeBytes { rgbRaw in
            try ring1.withUnsafeBytes { ringRaw in
                try unsafe store.saveBoundaryRaw(
                    manifest: manifest,
                    newlyEmittedStartRow: 0,
                    newlyEmittedRowCount: 768,
                    newlyEmittedRGB: rgbRaw,
                    fullRingBuffer: ringRaw
                )
            }
        }
        #expect(saved1.activeRingFilename == UpcelloTileCheckpointStore.ringSlotAFilename)
        #expect(saved1.activeRingRowStart == 768)
        #expect(saved1.activeRingRowCount == 256)
        #expect(saved1.ringBufferBytes == UInt64(fullRingBytes))

        let ringAURL = store.ringSlotURL(for: jobID, filename: UpcelloTileCheckpointStore.ringSlotAFilename)
        let ringASize = (try FileManager.default.attributesOfItem(atPath: ringAURL.path)[.size] as? UInt64) ?? 0
        #expect(ringASize == UInt64(256 * rowStrideBytes), "Expected 256-row active band (4x smaller than 1024-row full ring)")
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: ringAURL))
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: store.manifestURL(for: jobID)))
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: store.outputRowsURL(for: jobID)))

        let resume1 = try store.loadResumeState(for: saved1)
        #expect(resume1.ringBufferData.count == fullRingBytes)
        let restored1: [Float] = unsafe resume1.ringBufferData.withUnsafeBytes { raw in
            unsafe Array(raw.bindMemory(to: Float.self))
        }
        for r in 0..<768 {
            for j in 0..<rowStrideFloats {
                #expect(restored1[r * rowStrideFloats + j] == 0.0, "Cleared row \(r) must restore bit-exact 0.0")
            }
        }
        for r in 768..<1024 {
            for j in 0..<rowStrideFloats {
                #expect(restored1[r * rowStrideFloats + j] == ring1[r * rowStrideFloats + j], "Active row \(r) must restore bit-exact")
            }
        }

        // --- Boundary 2: End of tile row 1 (completedTiles=4, emittedRows=976) -> wrap-around [976..1024) + [0..768) = 816 rows! ---
        var ring2 = [Float](repeating: 0, count: ringRows * rowStrideFloats)
        // Put sentinel non-zero values in cleared rows [768..<976) to verify they are excluded & zeroed on reload
        for r in 768..<976 {
            ring2[r * rowStrideFloats] = -777.0
        }
        for r in (0..<768) {
            for x in 0..<outW {
                let idx = r * rowStrideFloats + x * 4
                ring2[idx + 0] = 0.25 + Float(r) * 0.0005
                ring2[idx + 1] = Float(x) * 0.02
                ring2[idx + 2] = 0.5
                ring2[idx + 3] = 1.0
            }
        }
        for r in 976..<1024 {
            for x in 0..<outW {
                let idx = r * rowStrideFloats + x * 4
                ring2[idx + 0] = 0.8 + Float(r - 976) * 0.003
                ring2[idx + 1] = Float(x) * 0.01
                ring2[idx + 2] = 0.1
                ring2[idx + 3] = 0.5
            }
        }
        let emitted2 = [Float](repeating: 0.77, count: (976 - 768) * outW * 3)
        manifest = saved1
        manifest.completedTiles = 4
        manifest.emittedRows = 976

        let saved2: TileCheckpointManifest = try emitted2.withUnsafeBytes { rgbRaw in
            try ring2.withUnsafeBytes { ringRaw in
                try unsafe store.saveBoundaryRaw(
                    manifest: manifest,
                    newlyEmittedStartRow: 768,
                    newlyEmittedRowCount: 976 - 768,
                    newlyEmittedRGB: rgbRaw,
                    fullRingBuffer: ringRaw
                )
            }
        }
        #expect(saved2.activeRingFilename == UpcelloTileCheckpointStore.ringSlotBFilename)
        #expect(saved2.activeRingRowStart == 976)
        #expect(saved2.activeRingRowCount == 816)

        let ringBURL = store.ringSlotURL(for: jobID, filename: UpcelloTileCheckpointStore.ringSlotBFilename)
        let ringBSize = (try FileManager.default.attributesOfItem(atPath: ringBURL.path)[.size] as? UInt64) ?? 0
        #expect(ringBSize == UInt64(816 * rowStrideBytes))
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: ringBURL))
        #expect(store.ringBufferURL(for: jobID) == ringBURL)

        // Simulate a mid-write crash while boundary 3 was corrupting inactive slot ring.a (before checkpoint.json swap)
        try Data([0xDE, 0xAD, 0xBE, 0xEF]).write(to: ringAURL)

        // Manifest on disk still references ring.b and reloads wrap-around band bit-exact!
        let loadedManifest = try #require(store.loadManifest(jobID: jobID))
        #expect(loadedManifest.activeRingFilename == UpcelloTileCheckpointStore.ringSlotBFilename)
        let resume2 = try store.loadResumeState(for: loadedManifest)
        let restored2: [Float] = unsafe resume2.ringBufferData.withUnsafeBytes { raw in
            unsafe Array(raw.bindMemory(to: Float.self))
        }
        for r in 0..<768 {
            for j in 0..<rowStrideFloats {
                #expect(restored2[r * rowStrideFloats + j] == ring2[r * rowStrideFloats + j])
            }
        }
        for r in 768..<976 {
            for j in 0..<rowStrideFloats {
                #expect(restored2[r * rowStrideFloats + j] == 0.0, "Cleared wrap gap row \(r) must restore bit-exact 0.0")
            }
        }
        for r in 976..<1024 {
            for j in 0..<rowStrideFloats {
                #expect(restored2[r * rowStrideFloats + j] == ring2[r * rowStrideFloats + j])
            }
        }

        // --- Legacy full-ring ring.bin backward compatibility ---
        let legacyJobID = UUID()
        let legacyDir = store.jobDirectory(for: legacyJobID)
        try FileManager.default.createDirectory(at: legacyDir, withIntermediateDirectories: true)
        let legacyRing = Data((0..<256).map { UInt8(($0 * 11 + 3) & 0xFF) })
        try legacyRing.write(to: store.ringSlotURL(for: legacyJobID, filename: UpcelloTileCheckpointStore.legacyRingFilename))
        let legacyManifest = TileCheckpointManifest(
            jobID: legacyJobID,
            inputPath: inputURL.path,
            inputFilename: "photo.png",
            modelTierID: "kandinsky-sr2-studio",
            scale: 4,
            creativity: 4,
            inputWidth: 8,
            inputHeight: 8,
            workingWidth: 8,
            workingHeight: 8,
            outputWidth: 32,
            outputHeight: 32,
            tileRows: 1,
            tileColumns: 2,
            totalTiles: 2,
            completedTiles: 1,
            emittedRows: 0,
            ringBufferBytes: UInt64(legacyRing.count),
            activeRingFilename: nil,
            activeRingRowStart: nil,
            activeRingRowCount: nil
        )
        let legacyEnc = JSONEncoder()
        legacyEnc.dateEncodingStrategy = .iso8601
        try legacyEnc.encode(legacyManifest).write(to: store.manifestURL(for: legacyJobID))

        let loadedLegacy = try #require(store.loadManifest(jobID: legacyJobID))
        #expect(loadedLegacy.activeRingFilename == nil)
        #expect(loadedLegacy.activeRingRowStart == nil)
        #expect(loadedLegacy.activeRingRowCount == nil)
        let legacyResume = try store.loadResumeState(for: loadedLegacy)
        #expect(legacyResume.ringBufferData == legacyRing)
    }

    @Test("AsyncCheckpointWriter preserves FIFO ordering, alternates ring.a/ring.b, supports raw-pointer writes, and guarantees drain()")
    func asyncCheckpointWriterOrderingAndDrain() async throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-p0a-async-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)

        let inputURL = tmpRoot.appendingPathComponent("async_photo.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: inputURL)

        let store = UpcelloTileCheckpointStore(rootDirectory: tmpRoot.appendingPathComponent("Checkpoints", isDirectory: true))
        let writer = AsyncCheckpointWriter(store: store)
        let jobID = UUID()
        let outW = 16
        let fullBytes = UpcelloTileCheckpointStore.fullRingByteCount(outputWidth: outW)

        let completionOrder = OSAllocatedUnfairLock<[(Int, String)]>(initialState: [])

        func makeManifest(completed: Int, emitted: Int) -> TileCheckpointManifest {
            TileCheckpointManifest(
                jobID: jobID,
                inputPath: inputURL.path,
                inputFilename: "async_photo.png",
                modelTierID: "kandinsky-sr2-studio",
                scale: 4,
                creativity: 4,
                inputWidth: 4,
                inputHeight: 512,
                workingWidth: 4,
                workingHeight: 512,
                outputWidth: outW,
                outputHeight: 2048,
                tileRows: 3,
                tileColumns: 3,
                totalTiles: 9,
                completedTiles: completed,
                emittedRows: emitted
            )
        }

        // Enqueue 4 async Data writes in rapid succession
        for step in 1...4 {
            let ringData = Data(repeating: UInt8(step), count: fullBytes)
            writer.enqueueBoundaryWrite(
                manifest: makeManifest(completed: step, emitted: step >= 3 ? 768 : 0),
                newlyEmittedStartRow: 0,
                newlyEmittedRowCount: 0,
                newlyEmittedRGBData: nil,
                ringBufferData: ringData,
                activeRingRowStart: step >= 3 ? 768 : 0,
                activeRingRowCount: step >= 3 ? 256 : 1024
            ) { result in
                if case .success(let saved) = result {
                    completionOrder.withLock { $0.append((saved.completedTiles, saved.activeRingFilename ?? "")) }
                }
            }
        }

        // Mix in a zero-copy raw-pointer async write (kept alive until drainSync() returns!)
        var rawRing = [Float](repeating: 0, count: UpcelloTileCheckpointStore.ringCapacityRows * outW * 4)
        for i in 0..<(256 * outW * 4) {
            rawRing[768 * outW * 4 + i] = Float(i % 97) * 0.01
        }
        rawRing.withUnsafeBytes { rawBuf in
            unsafe writer.enqueueBoundaryWrite(
                manifest: makeManifest(completed: 5, emitted: 768),
                newlyEmittedStartRow: 0,
                newlyEmittedRowCount: 0,
                newlyEmittedRGB: nil,
                fullRingBuffer: rawBuf,
                activeRingRowStart: 768,
                activeRingRowCount: 256
            ) { result in
                if case .success(let saved) = result {
                    completionOrder.withLock { $0.append((saved.completedTiles, saved.activeRingFilename ?? "")) }
                }
            }
            #expect(writer.drainSync(timeoutSeconds: 2.0), "drainSync must finish before raw buffer exits scope")
        }

        // Final async write + bounded async drain (matching IOSBackgroundWork <= 1.5 s contract)
        let finalRing = Data(repeating: 0x3F, count: fullBytes)
        writer.enqueueBoundaryWrite(
            manifest: makeManifest(completed: 6, emitted: 1536),
            newlyEmittedStartRow: 0,
            newlyEmittedRowCount: 0,
            newlyEmittedRGBData: nil,
            ringBufferData: finalRing,
            activeRingRowStart: 512,
            activeRingRowCount: 256
        ) { result in
            if case .success(let saved) = result {
                completionOrder.withLock { $0.append((saved.completedTiles, saved.activeRingFilename ?? "")) }
            }
        }

        let drained = await writer.drain(timeoutSeconds: 1.5)
        #expect(drained)
        #expect(writer.completedWriteCount == 6)
        #expect(writer.lastErrorDescription == nil)

        let events = completionOrder.withLock { $0 }
        #expect(events.map(\.0) == [1, 2, 3, 4, 5, 6], "AsyncCheckpointWriter must commit in strict FIFO order")
        #expect(events.map(\.1) == ["ring.a", "ring.b", "ring.a", "ring.b", "ring.a", "ring.b"])

        let onDisk = try #require(store.loadManifest(jobID: jobID))
        #expect(onDisk.completedTiles == 6)
        #expect(onDisk.activeRingFilename == "ring.b")
        #expect(onDisk.activeRingRowStart == 512)
        #expect(onDisk.activeRingRowCount == 256)
    }

    /// Priority the scheduler currently applies to the calling thread, including any QoS override.
    private static func effectiveThreadPriority() -> Int32 {
        var info = thread_extended_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<thread_extended_info_data_t>.size / MemoryLayout<natural_t>.size)
        let status = withUnsafeMutablePointer(to: &info) { pointer in
            unsafe pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                unsafe thread_info(pthread_mach_thread_np(pthread_self()), thread_flavor_t(THREAD_EXTENDED_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? info.pth_priority : -1
    }

    private static func smallWrite(on writer: AsyncCheckpointWriter, onComplete: @escaping @Sendable () -> Void) {
        let manifest = TileCheckpointManifest(
            jobID: UUID(), inputPath: "/tmp/priority.png", inputFilename: "priority.png",
            modelTierID: "kandinsky-sr2-studio", scale: 4, creativity: 4,
            inputWidth: 4, inputHeight: 512, workingWidth: 4, workingHeight: 512,
            outputWidth: 16, outputHeight: 2048, tileRows: 3, tileColumns: 3, totalTiles: 9,
            completedTiles: 1, emittedRows: 0
        )
        writer.enqueueBoundaryWrite(
            manifest: manifest, newlyEmittedStartRow: 0, newlyEmittedRowCount: 0,
            newlyEmittedRGBData: nil, ringBufferData: nil
        ) { _ in onComplete() }
    }

    @Test("drainSync raises a pending checkpoint write to the waiting thread's priority", arguments: [nil, 10.0])
    func drainSyncAvoidsPriorityInversion(timeoutSeconds: Double?) async throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-drain-qos-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        let writer = AsyncCheckpointWriter(store: UpcelloTileCheckpointStore(rootDirectory: tmpRoot))

        // The write records its priority, lets the waiter start, then stays open until it is boosted or two
        // seconds pass.
        let sampled = DispatchSemaphore(value: 0)
        let writePriority = OSAllocatedUnfairLock<(start: Int32, end: Int32)>(initialState: (-1, -1))
        let waiterPriority = OSAllocatedUnfairLock<Int32>(initialState: .max)
        Self.smallWrite(on: writer) {
            let start = Self.effectiveThreadPriority()
            sampled.signal()
            let deadline = ContinuousClock.now + .seconds(2)
            while Self.effectiveThreadPriority() < waiterPriority.withLock({ $0 }), ContinuousClock.now < deadline {
                usleep(1_000)
            }
            writePriority.withLock { $0 = (start, Self.effectiveThreadPriority()) }
        }
        let drained = await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                sampled.wait()
                waiterPriority.withLock { $0 = Self.effectiveThreadPriority() }
                continuation.resume(returning: writer.drainSync(timeoutSeconds: timeoutSeconds))
            }
        }

        #expect(drained)
        let write = writePriority.withLock { $0 }
        let waiter = waiterPriority.withLock { $0 }
        #expect(write.start < waiter, "The write must start at utility priority so tiles keep the CPU")
        #expect(write.end >= waiter, "Write ran at \(write.end) while a thread at \(waiter) waited for it")
    }

    @Test("drainSync reports an expired timeout, then succeeds once the write finishes and when nothing is pending")
    func drainSyncTimeoutSemantics() throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-drain-timeout-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        let writer = AsyncCheckpointWriter(store: UpcelloTileCheckpointStore(rootDirectory: tmpRoot))
        #expect(writer.drainSync(timeoutSeconds: 0), "Nothing pending must not count as a timeout")

        let release = DispatchSemaphore(value: 0)
        let finished = OSAllocatedUnfairLock(initialState: false)
        Self.smallWrite(on: writer) {
            release.wait()
            finished.withLock { $0 = true }
        }
        #expect(!writer.drainSync(timeoutSeconds: 0.05))
        #expect(!finished.withLock { $0 })
        release.signal()
        #expect(writer.drainSync())
        #expect(finished.withLock { $0 }, "drainSync must not return before the write completes")
        #expect(writer.drainSync(timeoutSeconds: 0))
    }

    // MARK: - 6. Phase 0A (R2d): Strip-Wise vImageConverter convertRGBColorSpace Parity

    @Test("Strip-wise vImageConverter convertRGBColorSpace matches CoreGraphics reference (< 1e-4) across multi-strip Display P3, sRGB, and Adobe RGB conversions")
    func stripWiseConvertRGBColorSpaceParity() throws {
        // Non-multiple-of-64 height (197 rows = 64 + 64 + 64 + 5) exercises multi-strip boundaries + tail strip!
        let w = 192
        let h = 197
        let pixelCount = w * h
        var srcRGB = [Float](repeating: 0, count: pixelCount * 3)
        for y in 0..<h {
            for x in 0..<w {
                let p = (y * w + x) * 3
                let u = Float(x) / Float(w - 1)
                let v = Float(y) / Float(h - 1)
                // Mix smooth ramps, saturated primaries, skin tones, and dark/bright extremes
                switch y % 5 {
                case 0:
                    srcRGB[p + 0] = u
                    srcRGB[p + 1] = v
                    srcRGB[p + 2] = 1.0 - 0.5 * u
                case 1:
                    srcRGB[p + 0] = 0.95 * u
                    srcRGB[p + 1] = 0.08 * v
                    srcRGB[p + 2] = 0.05
                case 2:
                    srcRGB[p + 0] = 0.05
                    srcRGB[p + 1] = 0.92 * u
                    srcRGB[p + 2] = 0.12 * v
                case 3:
                    srcRGB[p + 0] = 0.10 * v
                    srcRGB[p + 1] = 0.15 * u
                    srcRGB[p + 2] = 0.96 * u
                default:
                    let gray = 0.5 * (u + v)
                    srcRGB[p + 0] = gray
                    srcRGB[p + 1] = gray
                    srcRGB[p + 2] = gray
                }
            }
        }

        func referenceCGConvert(_ rgb: [Float], from srcCS: CGColorSpace, to dstCS: CGColorSpace) throws -> [Float] {
            var srcRGBA = [Float](repeating: 1.0, count: pixelCount * 4)
            for i in 0..<pixelCount {
                srcRGBA[i * 4 + 0] = rgb[i * 3 + 0]
                srcRGBA[i * 4 + 1] = rgb[i * 3 + 1]
                srcRGBA[i * 4 + 2] = rgb[i * 3 + 2]
            }
            let srcData = srcRGBA.withUnsafeBytes { unsafe Data($0) }
            let floatBitmap = CGBitmapInfo(
                rawValue: CGBitmapInfo.floatComponents.rawValue
                    | CGBitmapInfo.byteOrder32Little.rawValue
                    | CGImageAlphaInfo.noneSkipLast.rawValue
            )
            let provider = try #require(CGDataProvider(data: srcData as CFData))
            let srcCG = try #require(unsafe CGImage(
                width: w,
                height: h,
                bitsPerComponent: 32,
                bitsPerPixel: 128,
                bytesPerRow: w * 4 * MemoryLayout<Float>.stride,
                space: srcCS,
                bitmapInfo: floatBitmap,
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .perceptual
            ))
            var dstRGBA = [Float](repeating: 0, count: pixelCount * 4)
            let drew: Bool = dstRGBA.withUnsafeMutableBytes { buf in
                guard let base = buf.baseAddress,
                      let ctx = unsafe CGContext(
                          data: base,
                          width: w,
                          height: h,
                          bitsPerComponent: 32,
                          bytesPerRow: w * 4 * MemoryLayout<Float>.stride,
                          space: dstCS,
                          bitmapInfo: floatBitmap.rawValue
                      ) else {
                    return false
                }
                ctx.interpolationQuality = .none
                ctx.draw(srcCG, in: CGRect(x: 0, y: 0, width: w, height: h))
                return true
            }
            #expect(drew)
            var out = [Float](repeating: 0, count: pixelCount * 3)
            for i in 0..<pixelCount {
                out[i * 3 + 0] = min(max(dstRGBA[i * 4 + 0], 0.0), 1.0)
                out[i * 3 + 1] = min(max(dstRGBA[i * 4 + 1], 0.0), 1.0)
                out[i * 3 + 2] = min(max(dstRGBA[i * 4 + 2], 0.0), 1.0)
            }
            return out
        }

        let displayP3 = try #require(CGColorSpace(name: CGColorSpace.displayP3))
        let sRGB = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let adobeRGB = try #require(CGColorSpace(name: CGColorSpace.adobeRGB1998))

        let pairs: [(String, CGColorSpace, CGColorSpace)] = [
            ("DisplayP3 -> sRGB", displayP3, sRGB),
            ("sRGB -> DisplayP3", sRGB, displayP3),
            ("AdobeRGB -> sRGB", adobeRGB, sRGB),
        ]

        for (label, fromCS, toCS) in pairs {
            let actual = try #require(
                UpcelloImageIO.convertRGBColorSpace(rgbHWC: srcRGB, width: w, height: h, from: fromCS, to: toCS),
                "\(label) returned nil"
            )
            let expected = try referenceCGConvert(srcRGB, from: fromCS, to: toCS)
            #expect(actual.count == expected.count)

            var maxAbsErr: Float = 0
            for i in 0..<actual.count {
                #expect(actual[i].isFinite && actual[i] >= 0.0 && actual[i] <= 1.0)
                let diff = abs(actual[i] - expected[i])
                if diff > maxAbsErr { maxAbsErr = diff }
            }
            #expect(maxAbsErr < 1e-4, "\(label) maxAbsErr = \(maxAbsErr) exceeded 1e-4 tolerance")
        }
    }

    // MARK: - 7. Phase 0 Integration: Zero-Copy Pipeline Raw Boundary -> AsyncCheckpointWriter Round-Trip & Drain Safety

    @Test("UpcelloImagePipeline.makeTileBoundaryRawHandler streams active-band zero-copy snapshots via AsyncCheckpointWriter with drainSync safety and strict alternation across resume")
    func pipelineZeroCopyRawBoundaryActiveBandRoundTripAndDrainSafety() async throws {
        let tmpRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-p0-raw-pipeline-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)

        let inputURL = tmpRoot.appendingPathComponent("raw_pipeline.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: inputURL)

        let store = UpcelloTileCheckpointStore(rootDirectory: tmpRoot.appendingPathComponent("Checkpoints", isDirectory: true))
        _ = try store.ensureProtectedDirectory()

        // workingHeight=500, scale=4 -> outputHeight=2000, ys=[0, 192, 244], hrY0=[0, 768, 976]
        let outW = 32
        let outH = 2000
        let ringRows = UpcelloTileCheckpointStore.ringCapacityRows
        let rowStrideFloats = outW * 4
        let rowStrideBytes = UpcelloTileCheckpointStore.ringRowByteStride(outputWidth: outW)
        let fullRingBytes = UpcelloTileCheckpointStore.fullRingByteCount(outputWidth: outW)
        let jobID = UUID()

        let initialManifest = TileCheckpointManifest(
            jobID: jobID,
            inputPath: inputURL.path,
            inputFilename: "raw_pipeline.png",
            modelTierID: "kandinsky-sr2-studio",
            scale: 4,
            creativity: 4,
            inputWidth: 8,
            inputHeight: 500,
            workingWidth: 8,
            workingHeight: 500,
            outputWidth: outW,
            outputHeight: outH,
            tileRows: 3,
            tileColumns: 2,
            totalTiles: 6
        )

        let thermalState = OSAllocatedUnfairLock<ThermalLevel>(initialState: .nominal)
        let savedEvents = OSAllocatedUnfairLock<[(Int, String, Int?, Int?)]>(initialState: [])
        let writer = AsyncCheckpointWriter(store: store)

        let rawHandler = unsafe UpcelloImagePipeline.makeTileBoundaryRawHandler(
            checkpointStore: store,
            initialManifest: initialManifest,
            shouldCancel: { false },
            thermalLevelProvider: { thermalState.withLock { $0 } },
            lowPowerProvider: { false },
            onCheckpointSaved: { saved in
                savedEvents.withLock {
                    $0.append((saved.completedTiles, saved.activeRingFilename ?? "", saved.activeRingRowStart, saved.activeRingRowCount))
                }
            },
            asyncWriter: writer
        )

        var outRGB = [Float](repeating: 0, count: outH * outW * 3)
        var bufRing = [Float](repeating: 0, count: ringRows * rowStrideFloats)

        // Boundary 1: End of tile row 0 (completedTiles=2, emittedRows=768, active band [768..<1024) = 256 rows)
        for y in 0..<768 {
            for x in 0..<outW {
                let p = (y * outW + x) * 3
                outRGB[p + 0] = Float(y) / 2000.0
                outRGB[p + 1] = Float(x) / Float(outW)
                outRGB[p + 2] = 0.35
            }
        }
        // Populate inactive rows [0..<768) with sentinel garbage to prove active-band slicing excludes them
        for r in 0..<768 {
            bufRing[r * rowStrideFloats] = 888.0
        }
        var expectedRing1Active = [Float](repeating: 0, count: 256 * rowStrideFloats)
        for r in 768..<1024 {
            for x in 0..<outW {
                let idx = r * rowStrideFloats + x * 4
                let a = Float(r - 768) * 0.002 + Float(x) * 0.0005
                let b = Float(x) * 0.01
                let c: Float = 0.6
                let w: Float = 0.85
                bufRing[idx + 0] = a
                bufRing[idx + 1] = b
                bufRing[idx + 2] = c
                bufRing[idx + 3] = w
                let dst = (r - 768) * rowStrideFloats + x * 4
                expectedRing1Active[dst + 0] = a
                expectedRing1Active[dst + 1] = b
                expectedRing1Active[dst + 2] = c
                expectedRing1Active[dst + 3] = w
            }
        }

        let act1: TileBoundaryAction = outRGB.withUnsafeBytes { rgbRaw in
            bufRing.withUnsafeBytes { ringRaw in
                let newRGBSlice = unsafe UnsafeRawBufferPointer(
                    start: rgbRaw.baseAddress,
                    count: 768 * outW * 3 * MemoryLayout<Float>.stride
                )
                let snap = unsafe TileBoundaryRawSnapshot(
                    completedTiles: 2,
                    totalTiles: 6,
                    emittedRows: 768,
                    newlyEmittedStartRow: 0,
                    newlyEmittedRowCount: 768,
                    newlyEmittedRGBBytes: newRGBSlice,
                    ringBufferBytes: ringRaw,
                    activeRingRowStart: 768,
                    activeRingRowCount: 256,
                    ringRowStrideBytes: rowStrideBytes,
                    tileGpuMilliseconds: 4200.0
                )
                let action = unsafe rawHandler(snap)
                // Simulate `beforeRingAccumulate: { writer.drainSync() }` before mutating bufRing for tile 3!
                #expect(writer.drainSync(timeoutSeconds: 2.0))
                return action
            }
        }
        #expect(act1 == .continueRunning)

        // Immediately clobber bufRing in-place after drainSync() to prove zero dangling async reads remain
        for i in 0..<bufRing.count { bufRing[i] = -123.0 }

        let manifest1 = try #require(store.loadManifest(jobID: jobID))
        #expect(manifest1.completedTiles == 2)
        #expect(manifest1.emittedRows == 768)
        #expect(manifest1.activeRingFilename == UpcelloTileCheckpointStore.ringSlotAFilename)
        #expect(manifest1.activeRingRowStart == 768)
        #expect(manifest1.activeRingRowCount == 256)
        #expect(manifest1.ringBufferBytes == UInt64(fullRingBytes))

        let ringAURL = store.ringSlotURL(for: jobID, filename: UpcelloTileCheckpointStore.ringSlotAFilename)
        let ringASize = (try FileManager.default.attributesOfItem(atPath: ringAURL.path)[.size] as? UInt64) ?? 0
        #expect(ringASize == UInt64(256 * rowStrideBytes))

        let resume1 = try store.loadResumeState(for: manifest1)
        #expect(resume1.ringBufferData.count == fullRingBytes)
        let restoredRing1: [Float] = unsafe resume1.ringBufferData.withUnsafeBytes { raw in
            unsafe Array(raw.bindMemory(to: Float.self))
        }
        for r in 0..<768 {
            #expect(restoredRing1[r * rowStrideFloats] == 0.0)
        }
        for i in 0..<expectedRing1Active.count {
            #expect(restoredRing1[768 * rowStrideFloats + i] == expectedRing1Active[i])
        }

        // Boundary 2: End of tile row 1 (completedTiles=4, emittedRows=976, wrap-around [976..1024) + [0..768) = 816 rows)
        // under .critical thermal pause -> must flush synchronously via writeBoundarySync to ring.b before returning .pauseThermal!
        for y in 768..<976 {
            for x in 0..<outW {
                let p = (y * outW + x) * 3
                outRGB[p + 0] = 0.75
                outRGB[p + 1] = Float(y - 768) / 256.0
                outRGB[p + 2] = Float(x) / Float(outW)
            }
        }
        for r in 0..<ringRows {
            for x in 0..<outW {
                let idx = r * rowStrideFloats + x * 4
                if r >= 768 && r < 976 {
                    bufRing[idx + 0] = -999.0 // cleared gap; must not be persisted
                    bufRing[idx + 1] = 0
                    bufRing[idx + 2] = 0
                    bufRing[idx + 3] = 0
                } else {
                    bufRing[idx + 0] = 0.1 + Float(r) * 0.0005
                    bufRing[idx + 1] = Float(x) * 0.015
                    bufRing[idx + 2] = 0.45
                    bufRing[idx + 3] = 1.0
                }
            }
        }
        thermalState.withLock { $0 = .critical }

        let act2: TileBoundaryAction = outRGB.withUnsafeBytes { rgbRaw in
            bufRing.withUnsafeBytes { ringRaw in
                let startBytes = 768 * outW * 3 * MemoryLayout<Float>.stride
                let countBytes = (976 - 768) * outW * 3 * MemoryLayout<Float>.stride
                let newRGBSlice = unsafe UnsafeRawBufferPointer(
                    start: rgbRaw.baseAddress?.advanced(by: startBytes),
                    count: countBytes
                )
                let snap = unsafe TileBoundaryRawSnapshot(
                    completedTiles: 4,
                    totalTiles: 6,
                    emittedRows: 976,
                    newlyEmittedStartRow: 768,
                    newlyEmittedRowCount: 976 - 768,
                    newlyEmittedRGBBytes: newRGBSlice,
                    ringBufferBytes: ringRaw,
                    activeRingRowStart: 976,
                    activeRingRowCount: 816,
                    ringRowStrideBytes: rowStrideBytes,
                    tileGpuMilliseconds: 4300.0
                )
                return unsafe rawHandler(snap)
            }
        }
        #expect(act2 == .pauseThermal)
        // Must already be committed on disk synchronously before returning .pauseThermal (without extra drain)
        let manifest2 = try #require(store.loadManifest(jobID: jobID))
        #expect(manifest2.completedTiles == 4)
        #expect(manifest2.emittedRows == 976)
        #expect(manifest2.pauseReason == "thermal_critical")
        #expect(manifest2.activeRingFilename == UpcelloTileCheckpointStore.ringSlotBFilename)
        #expect(manifest2.activeRingRowStart == 976)
        #expect(manifest2.activeRingRowCount == 816)

        let ringBURL = store.ringSlotURL(for: jobID, filename: UpcelloTileCheckpointStore.ringSlotBFilename)
        let ringBSize = (try FileManager.default.attributesOfItem(atPath: ringBURL.path)[.size] as? UInt64) ?? 0
        #expect(ringBSize == UInt64(816 * rowStrideBytes))

        let resume2 = try store.loadResumeState(for: manifest2)
        let restoredRGB2: [Float] = unsafe resume2.emittedRGBData.withUnsafeBytes { raw in
            unsafe Array(raw.bindMemory(to: Float.self))
        }
        #expect(restoredRGB2.count == 976 * outW * 3)
        for i in 0..<restoredRGB2.count {
            #expect(restoredRGB2[i] == outRGB[i])
        }
        let restoredRing2: [Float] = unsafe resume2.ringBufferData.withUnsafeBytes { raw in
            unsafe Array(raw.bindMemory(to: Float.self))
        }
        for r in 0..<ringRows {
            for j in 0..<rowStrideFloats {
                let idx = r * rowStrideFloats + j
                if r >= 768 && r < 976 {
                    #expect(restoredRing2[idx] == 0.0)
                } else {
                    #expect(restoredRing2[idx] == bufRing[idx])
                }
            }
        }

        // Boundary 3: Resume from manifest2 (activeRingFilename == "ring.b") with a fresh writer & handler
        // and enqueue two consecutive async writes -> must alternate cleanly: ring.a -> ring.b!
        let resumedWriter = AsyncCheckpointWriter(store: store)
        let resumedSlots = OSAllocatedUnfairLock<[String]>(initialState: [])
        let resumedHandler = unsafe UpcelloImagePipeline.makeTileBoundaryRawHandler(
            checkpointStore: store,
            initialManifest: manifest2,
            shouldCancel: { false },
            thermalLevelProvider: { .nominal },
            lowPowerProvider: { false },
            onCheckpointSaved: { saved in
                resumedSlots.withLock { $0.append(saved.activeRingFilename ?? "") }
            },
            asyncWriter: resumedWriter
        )

        bufRing.withUnsafeBytes { ringRaw in
            for step in 0..<2 {
                let snap = unsafe TileBoundaryRawSnapshot(
                    completedTiles: 5,
                    totalTiles: 6,
                    emittedRows: 976,
                    newlyEmittedStartRow: 976,
                    newlyEmittedRowCount: 0,
                    newlyEmittedRGBBytes: nil,
                    ringBufferBytes: ringRaw,
                    activeRingRowStart: 976,
                    activeRingRowCount: 816,
                    ringRowStrideBytes: rowStrideBytes,
                    tileGpuMilliseconds: 4100.0 + Double(step)
                )
                let action = unsafe resumedHandler(snap)
                #expect(action == .continueRunning)
                #expect(resumedWriter.drainSync(timeoutSeconds: 2.0))
            }
        }
        #expect(await resumedWriter.drain(timeoutSeconds: 1.5))
        #expect(resumedWriter.lastErrorDescription == nil)
        #expect(resumedSlots.withLock { $0 } == ["ring.a", "ring.b"])
        #expect(writer.lastErrorDescription == nil)
        #expect(savedEvents.withLock { $0.map(\.1) } == ["ring.a", "ring.b"])
    }
}
