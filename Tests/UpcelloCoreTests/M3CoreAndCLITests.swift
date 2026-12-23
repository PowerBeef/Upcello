import CoreGraphics
import Dispatch
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers
import UpcelloCLICore
import UpcelloCore
import UpcelloDesktopCore
import UpcelloEngine
import UpcelloPolicies

@Suite("Upcello M3 Policies, Storage, Imaging, Lease, Batch, CLI & MCP Tests")
struct M3CoreAndCLITests {
    @Test("DownloadAdmissionPolicy enforces storage headroom, Low Data Mode, and cellular consent")
    func downloadAdmissionPolicy() {
        let modelBytes: UInt64 = 4_204_118_016 // Studio 4.20 GB

        // Sufficient storage on Wi-Fi -> admitted
        let okReq = DownloadAdmissionRequest(
            modelID: "kandinsky-sr2-studio",
            downloadBytes: modelBytes,
            availableVolumeBytes: 10_000_000_000
        )
        #expect(DownloadAdmissionPolicy.evaluate(okReq) == .admitted)

        // Insufficient storage -> exact shortfall reported (model + 64 MiB cache + 500 MB safety)
        let smallAvail: UInt64 = 2_000_000_000
        let lowDiskReq = DownloadAdmissionRequest(
            modelID: "kandinsky-sr2-studio",
            downloadBytes: modelBytes,
            availableVolumeBytes: smallAvail
        )
        let expectedRequired = modelBytes + DownloadAdmissionRequest.defaultCacheHeadroomBytes + DownloadAdmissionRequest.defaultSafetyMarginBytes
        #expect(
            DownloadAdmissionPolicy.evaluate(lowDiskReq)
                == .insufficientStorage(
                    requiredBytes: expectedRequired,
                    availableBytes: smallAvail,
                    shortfallBytes: expectedRequired - smallAvail
                )
        )

        // Constrained (Low Data Mode) -> blocked unless explicitly confirmed
        let lowDataReq = DownloadAdmissionRequest(
            modelID: "kandinsky-sr2-studio",
            downloadBytes: modelBytes,
            availableVolumeBytes: 10_000_000_000,
            isConstrainedNetwork: true
        )
        #expect(DownloadAdmissionPolicy.evaluate(lowDataReq) == .blockedLowDataMode)

        // Expensive (Cellular) > 200 MB -> requires explicit consent
        let cellReq = DownloadAdmissionRequest(
            modelID: "kandinsky-sr2-studio",
            downloadBytes: modelBytes,
            availableVolumeBytes: 10_000_000_000,
            isExpensiveNetwork: true
        )
        #expect(DownloadAdmissionPolicy.evaluate(cellReq) == .requiresExpensiveNetworkConsent(downloadBytes: modelBytes))

        // Explicit user confirmation -> admitted
        let confirmedReq = DownloadAdmissionRequest(
            modelID: "kandinsky-sr2-studio",
            downloadBytes: modelBytes,
            availableVolumeBytes: 10_000_000_000,
            isExpensiveNetwork: true,
            userConfirmedExpensiveNetwork: true
        )
        #expect(DownloadAdmissionPolicy.evaluate(confirmedReq) == .admitted)
    }

    @Test("StorageProtectionPolicy recursively enforces isExcludedFromBackup (Guideline 2.23)")
    func storageBackupExclusion() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-backup-excl-\(UUID().uuidString)", isDirectory: true)
        let nestedDir = root.appendingPathComponent("checkpoints", isDirectory: true)
        let nestedFile = nestedDir.appendingPathComponent("tile_001.bin")
        try FileManager.default.createDirectory(at: nestedDir, withIntermediateDirectories: true)
        try Data([0xDE, 0xAD, 0xBE, 0xEF]).write(to: nestedFile)
        defer { try? FileManager.default.removeItem(at: root) }

        let audit = StorageProtectionPolicy.enforceRecursiveBackupExclusion(at: root)
        #expect(audit.succeeded)
        #expect(audit.inspectedCount >= 3)
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: root))
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: nestedDir))
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: nestedFile))
        #expect(StorageProtectionPolicy.availableStorageBytes(at: root) > 0)
    }

    @Test("ParallelPNGEncoder round-trips 8-bit/16-bit RGB/RGBA with Display P3 ICC and encodes 8K rapidly")
    func parallelPNGEncoderRoundTripAndSpeed() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-ppng-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let p3 = try #require(CGColorSpace(name: CGColorSpace.displayP3))
        let icc = p3.copyICCData() as Data?

        let w = 137
        let h = 99
        var rgb = [Float](repeating: 0, count: w * h * 3)
        var alpha = [Float](repeating: 1, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x
                rgb[i * 3 + 0] = Float(x) / Float(w - 1)
                rgb[i * 3 + 1] = Float(y) / Float(h - 1)
                rgb[i * 3 + 2] = Float((x + y) % 64) / 63.0
                alpha[i] = Float((x * 3 + y) % 100) / 99.0
            }
        }

        for (bits, withAlpha) in [(8, false), (8, true), (16, false), (16, true)] {
            let pngData = try ParallelPNGEncoder.encode(
                rgbHWC: rgb,
                alphaPlane: withAlpha ? alpha : nil,
                width: w,
                height: h,
                bitDepth: bits,
                iccProfileData: icc,
                digitalSourceTypeURI: MetadataExportPolicy.iptcCompositeTrainedAlgorithmicMediaURI
            )
            let outURL = tmpDir.appendingPathComponent("test_\(bits)b_\(withAlpha ? "rgba" : "rgb").png")
            try pngData.write(to: outURL)

            let decoded = try UpcelloImageIO.decode(url: outURL)
            #expect(decoded.width == w)
            #expect(decoded.height == h)
            #expect(decoded.originalBitDepth == bits)
            #expect(decoded.hasAlpha == withAlpha)
            #expect(decoded.colorSpaceICCData != nil)

            let sampleIdx = 42 * w + 73
            let tol: Float = (bits == 16) ? 0.002 : 0.01
            #expect(abs(decoded.rgbHWC[sampleIdx * 3 + 0] - rgb[sampleIdx * 3 + 0]) < tol)
            #expect(abs(decoded.rgbHWC[sampleIdx * 3 + 1] - rgb[sampleIdx * 3 + 1]) < tol)
            #expect(abs(decoded.rgbHWC[sampleIdx * 3 + 2] - rgb[sampleIdx * 3 + 2]) < tol)
            if withAlpha {
                #expect(abs((decoded.alphaPlane?[sampleIdx] ?? -1) - alpha[sampleIdx]) < tol)
            }
        }

        // Verify 8K (8192 x 8192) parallel PNG encoding completes cleanly and rapidly
        let w8k = 8192
        let h8k = 8192
        var rgb8k = [Float](repeating: 0.25, count: w8k * h8k * 3)
        // Add subtle spatial gradient so deflate does real work without degenerate all-zero input
        for y in stride(from: 0, to: h8k, by: 64) {
            let rowBase = y * w8k * 3
            rgb8k[rowBase] = Float(y) / Float(h8k)
            rgb8k[rowBase + 1] = 0.5
            rgb8k[rowBase + 2] = 0.75
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        let png8k = try ParallelPNGEncoder.encode(
            rgbHWC: rgb8k,
            alphaPlane: nil,
            width: w8k,
            height: h8k,
            bitDepth: 8,
            iccProfileData: icc
        )
        let elapsedSec = CFAbsoluteTimeGetCurrent() - t0
        #expect(png8k.count > 64)
        #expect(png8k.prefix(8) == Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]))
        #expect(elapsedSec < 12.0) // Typical < 0.8s under -O Release; < 6s under -Onone fast dev test runs
    }

    @Test("UpcelloImageIO enforces Strip GPS, IPTC DigitalSourceType, sRGB reference mode, and atomic overwrite")
    func imageIOMetadataPrivacyAndAtomicWrite() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-privacy-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let p3 = try #require(CGColorSpace(name: CGColorSpace.displayP3))
        let w = 16
        let h = 16
        let rgb = [Float](repeating: 0.4, count: w * h * 3)
        let fakeProps: [CFString: Any] = [
            kCGImagePropertyGPSDictionary: [
                kCGImagePropertyGPSLatitude: 45.5017,
                kCGImagePropertyGPSLatitudeRef: "N",
                kCGImagePropertyGPSLongitude: 73.5673,
                kCGImagePropertyGPSLongitudeRef: "W",
            ] as [CFString: Any],
        ]
        let source = UpcelloDecodedImage(
            width: w,
            height: h,
            originalBitDepth: 8,
            hasAlpha: false,
            rgbHWC: rgb,
            alphaPlane: nil,
            colorSpaceICCData: p3.copyICCData() as Data?,
            colorSpaceName: p3.name as String?,
            properties: UpcelloSendableProperties(fakeProps),
            gainMap: nil
        )

        // 1. Keep GPS + include IPTC DigitalSourceType (JPEG)
        let keepGPSURL = tmpDir.appendingPathComponent("keep_gps.jpg")
        try Data("stale-bytes".utf8).write(to: keepGPSURL) // Pre-seed to test atomic replaceItemAt
        try UpcelloImageIO.encode(
            rgbHWC: rgb,
            width: w,
            height: h,
            alphaPlane: nil,
            source: source,
            to: keepGPSURL,
            format: .jpeg,
            bitDepth: 8,
            metadataPolicy: MetadataExportPolicy(stripGPS: false, includeIPTCDigitalSourceType: true, colorManagement: .wideGamutPreserve)
        )
        let srcKeep = try #require(CGImageSourceCreateWithURL(keepGPSURL as CFURL, nil))
        let propsKeep = try #require(CGImageSourceCopyPropertiesAtIndex(srcKeep, 0, nil) as? [CFString: Any])
        #expect(propsKeep[kCGImagePropertyGPSDictionary] != nil)
        let iptcKeep = propsKeep[kCGImagePropertyIPTCDictionary] as? [CFString: Any]
        #expect(iptcKeep?[kCGImagePropertyIPTCExtDigitalSourceType] as? String == MetadataExportPolicy.iptcCompositeTrainedAlgorithmicMediaURI)

        // 2. Strip GPS + force strict sRGB reference mode (TIFF)
        let stripGPSURL = tmpDir.appendingPathComponent("strip_gps.tiff")
        try UpcelloImageIO.encode(
            rgbHWC: rgb,
            width: w,
            height: h,
            alphaPlane: nil,
            source: source,
            to: stripGPSURL,
            format: .tiff,
            bitDepth: 8,
            metadataPolicy: MetadataExportPolicy(stripGPS: true, includeIPTCDigitalSourceType: true, colorManagement: .sRGBReference)
        )
        let srcStrip = try #require(CGImageSourceCreateWithURL(stripGPSURL as CFURL, nil))
        let propsStrip = try #require(CGImageSourceCopyPropertiesAtIndex(srcStrip, 0, nil) as? [CFString: Any])
        #expect(propsStrip[kCGImagePropertyGPSDictionary] == nil)

        // Ensure zero leftover temp files from atomic writes
        let dirItems = try FileManager.default.contentsOfDirectory(atPath: tmpDir.path)
        #expect(!dirItems.contains { $0.contains(".upcello-tmp-") })
    }

    @Test("ModelStore manages backup exclusion, streaming SHA-256, statuses, resolution, and removal")
    func modelStoreLifecycle() async throws {
        let tmpModels = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-modelstore-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpModels) }

        let store = ModelStore(modelsDirectory: tmpModels)
        let audit = try await store.ensureProtectedDirectory()
        #expect(audit.succeeded)
        #expect(StorageProtectionPolicy.isExcludedFromBackup(at: tmpModels))

        // Verify streaming SHA-256 against exact SHA-256 vector ("hello upcello")
        let probeFile = tmpModels.appendingPathComponent("probe.bin")
        try Data("hello upcello".utf8).write(to: probeFile)
        let digest = try ModelStore.streamingSHA256(of: probeFile)
        #expect(digest == "587e6eae7f614d3550d85bc687d026dcfb961625cfeba0b4033d95256d14f80e")
        try FileManager.default.removeItem(at: probeFile)

        // A legacy file is neither an install candidate nor a fallback.
        let studioEntry = ModelCatalog.entry(for: .studio)
        let studioURL = await store.fileURL(for: studioEntry)
        let legacyURL = studioURL.deletingLastPathComponent().appendingPathComponent("kandinsky-sr2-reference.upcello")
        try Data([0xBB]).write(to: legacyURL)
        let initial = await store.listStatuses()
        #expect(initial.count == 1)
        #expect(initial.first?.state == .notInstalled)
        await #expect(throws: ModelStoreError.self) {
            _ = try await store.resolveModelURL(specifier: "reference")
        }

        try Data(repeating: 0xAA, count: 128).write(to: await store.partialURL(for: studioEntry))
        let partial = await store.listStatuses()
        #expect(partial.first?.state == .partial(downloadedBytes: 128, totalBytes: studioEntry.approximateBytes))
        #expect(await store.storageSummary().partialBytes == 128)
        try await store.discardPartialDownload(id: "studio")
        #expect(await store.storageSummary().partialBytes == 0)
        try Data(repeating: 0xBB, count: 256).write(to: studioURL)
        let mid = await store.listStatuses()
        #expect(mid.first?.state == .installed(bytes: 256, verifiedSHA256: false))

        // resolveModelURL locates installed studio by short name "studio"
        let resolved = try await store.resolveModelURL(specifier: "studio")
        #expect(resolved.standardizedFileURL == studioURL.standardizedFileURL)

        // storageSummary reports exact installed/partial byte accounting and backup exclusion
        let summary = await store.storageSummary()
        #expect(summary.installedCount == 1)
        #expect(summary.totalCatalogCount == 1)
        #expect(summary.installedBytes == 256)
        #expect(summary.partialBytes == 0)
        #expect(summary.backupExcluded)
        #expect(summary.availableVolumeBytes > 0)

        // Removal cleans remaining installed model
        try await store.removeModel(id: "studio")
        let after = await store.listStatuses()
        #expect(after.allSatisfy { $0.state == .notInstalled })
        #expect(FileManager.default.fileExists(atPath: legacyURL.path))
    }

    @Test("UpcelloHistoryStore persists, sorts, and deletes UpscaleHistoryRecord entries via SwiftData")
    func swiftDataHistoryStore() async throws {
        let store = try UpcelloHistoryStore(inMemory: true)
        let s1 = UpcelloFileUpscaleSummary(
            inputPath: "/tmp/a.png",
            outputPath: "/tmp/a_4x.png",
            format: "png",
            bitDepth: 16,
            inputWidth: 512,
            inputHeight: 512,
            workingWidth: 512,
            workingHeight: 512,
            outputWidth: 2048,
            outputHeight: 2048,
            scale: 4,
            creativity: 4,
            creativityLabel: "Balanced",
            wasDownscaledForOutputCap: false,
            preservedICCProfile: true,
            preservedAlpha: false,
            preservedGainMap: true,
            tierID: 1,
            heapMiB: 768,
            ringBufferMiB: 48.0,
            psoArchiveHit: true,
            psoCompileMilliseconds: 2.5,
            tileRows: 3,
            tileColumns: 3,
            totalTiles: 9,
            vaeEncGpuMilliseconds: 900,
            ditGpuMilliseconds: 2900,
            vaeDecGpuMilliseconds: 1600,
            tilingGpuMilliseconds: 12,
            totalGpuMilliseconds: 4200,
            totalWallMilliseconds: 4900
        )
        let s2 = UpcelloFileUpscaleSummary(
            inputPath: "/tmp/b.heic",
            outputPath: "/tmp/b_2x.heic",
            format: "heic",
            bitDepth: 8,
            inputWidth: 1024,
            inputHeight: 768,
            workingWidth: 1024,
            workingHeight: 768,
            outputWidth: 2048,
            outputHeight: 1536,
            scale: 2,
            creativity: 6,
            creativityLabel: "Enhanced",
            wasDownscaledForOutputCap: false,
            preservedICCProfile: true,
            preservedAlpha: false,
            preservedGainMap: false,
            tierID: 0,
            heapMiB: 512,
            ringBufferMiB: 32.0,
            psoArchiveHit: true,
            psoCompileMilliseconds: 2.4,
            tileRows: 2,
            tileColumns: 3,
            totalTiles: 6,
            vaeEncGpuMilliseconds: 700,
            ditGpuMilliseconds: 2200,
            vaeDecGpuMilliseconds: 1200,
            tilingGpuMilliseconds: 8,
            totalGpuMilliseconds: 3100,
            totalWallMilliseconds: 3600
        )

        let id1 = try await store.record(from: s1, modelTierID: "kandinsky-sr2-studio", strippedGPS: true)
        try await Task.sleep(for: .milliseconds(10))
        let id2 = try await store.record(from: s2, modelTierID: "kandinsky-sr2-reference", strippedGPS: false)

        let fetched = try await store.fetchRecent()
        #expect(fetched.count == 2)
        #expect(fetched[0].id == id2)
        #expect(fetched[0].inputFilename == "b.heic")
        #expect(fetched[1].id == id1)
        #expect(fetched[1].preservedGainMap)
        #expect(fetched[1].strippedGPS)

        try await store.updateOutputPath(id: id1, outputPath: "/tmp/a_4x_updated.heic", format: "heic", bitDepth: 8)
        let afterUpdate = try await store.fetchRecent()
        let updated1 = try #require(afterUpdate.first(where: { $0.id == id1 }))
        #expect(updated1.outputPath == "/tmp/a_4x_updated.heic")
        #expect(updated1.format == "heic")
        #expect(updated1.bitDepth == 8)
        let untouched2 = try #require(afterUpdate.first(where: { $0.id == id2 }))
        #expect(untouched2.outputPath == "/tmp/b_2x.heic")

        try await store.delete(id: id1)
        let remaining = try await store.fetchRecent()
        #expect(remaining.count == 1)
        #expect(remaining[0].id == id2)
    }

    @Test("Non-isolated detached change block runs safely on background serial queue under Swift 6")
    func nonisolatedBackgroundChangeBlockSafety() async {
        let sample = URL(fileURLWithPath: "/tmp/upcello_test_4x.heic")
        let result = await MockMainActorBackgroundDispatchHelper.invokeFromMainActor(url: sample)
        #expect(result == "upcello_test_4x.heic|/tmp/upcello_test_4x.heic")
    }

    @Test("EngineHostLease enforces exclusive cross-process flock lease and clean release")
    func exclusiveGPUHostLease() throws {
        let leaseDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-lease-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: leaseDir) }

        #expect(EngineHostLease.currentOwner(leaseDirectory: leaseDir) == nil)

        let first = try EngineHostLease.acquire(hostKind: "test-host-a", leaseDirectory: leaseDir, waitTimeoutSeconds: 0.1)
        #expect(EngineHostLease.currentOwner(leaseDirectory: leaseDir)?.processID == ProcessInfo.processInfo.processIdentifier)

        var busyCaught = false
        do {
            _ = try EngineHostLease.acquire(hostKind: "test-host-b", leaseDirectory: leaseDir, waitTimeoutSeconds: 0.05)
        } catch let EngineHostLeaseError.leaseBusy(owner) {
            busyCaught = true
            #expect(owner?.hostKind == "test-host-a")
        }
        #expect(busyCaught)

        first.release()
        #expect(EngineHostLease.currentOwner(leaseDirectory: leaseDir) == nil)

        let second = try EngineHostLease.acquire(hostKind: "test-host-b", leaseDirectory: leaseDir, waitTimeoutSeconds: 0.1)
        #expect(second.descriptor.hostKind == "test-host-b")
        second.release()
    }

    @Test("BatchQueueCoordinator discovers supported images and maps RAW outputs to PNG")
    func batchDiscoveryAndOutputMapping() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-batch-\(UUID().uuidString)", isDirectory: true)
        let sub = root.appendingPathComponent("nested", isDirectory: true)
        try FileManager.default.createDirectory(at: sub, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let aPng = root.appendingPathComponent("a.png")
        let bDng = root.appendingPathComponent("b.DNG")
        let hidden = root.appendingPathComponent(".hidden.png")
        let notes = root.appendingPathComponent("notes.txt")
        let cJpg = sub.appendingPathComponent("c.jpg")
        for url in [aPng, bDng, hidden, notes, cJpg] {
            try Data([0x01]).write(to: url)
        }

        let flat = BatchQueueCoordinator.discoverImages(from: [root, aPng], recursive: false)
        #expect(flat.map(\.lastPathComponent) == ["a.png", "b.DNG"])

        let deep = BatchQueueCoordinator.discoverImages(from: [root], recursive: true)
        #expect(deep.map(\.lastPathComponent) == ["a.png", "b.DNG", "c.jpg"])

        let cfg = BatchUpscaleConfiguration(
            modelURL: root.appendingPathComponent("model.upcello"),
            outputDirectory: root.appendingPathComponent("out"),
            scale: .x4
        )
        #expect(BatchQueueCoordinator.outputURL(for: bDng, config: cfg).lastPathComponent == "b_4x.png")
        #expect(BatchQueueCoordinator.outputURL(for: cJpg, config: cfg).lastPathComponent == "c_4x.jpg")
    }

    @Test("FolderWatcher emits newly written settled image files")
    func folderWatcherDetectsNewFile() async throws {
        let watchDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-watch-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: watchDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: watchDir) }

        let watcher = FolderWatcher(directoryURL: watchDir, settleDelaySeconds: 0.1)
        let stream = try watcher.start(seedExistingAsProcessed: true)
        defer { watcher.stop() }

        let droppedURL = watchDir.appendingPathComponent("drop_sample.png")
        let writerTask = Task {
            try await Task.sleep(for: .milliseconds(80))
            try Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]).write(to: droppedURL)
        }

        let readerTask = Task<URL?, Never> {
            for await url in stream {
                return url
            }
            return nil
        }

        try await writerTask.value
        let timeoutTask = Task {
            try await Task.sleep(for: .seconds(3))
            watcher.stop()
        }
        let detected = await readerTask.value
        timeoutTask.cancel()

        #expect(detected?.lastPathComponent == "drop_sample.png")
    }

    @Test("UpcelloCommandTree generates capabilities and zsh/bash/fish completions")
    func cliCapabilitiesAndCompletions() {
        let caps = UpcelloCommandTree.capabilities(version: "0.1.0")
        #expect(caps.schemaVersion == 1)
        #expect(caps.maxOutputSidePx == 8192)
        #expect(caps.scales == [1, 2, 4])
        #expect(caps.commands.contains { $0.name == "upscale" })
        #expect(caps.commands.contains { $0.name == "preview" })
        #expect(caps.commands.contains { $0.name == "batch" })
        #expect(caps.commands.contains { $0.name == "mcp" })

        #expect(UpcelloCommandTree.completionScript(for: "zsh")?.contains("#compdef upcello") == true)
        #expect(UpcelloCommandTree.completionScript(for: "bash")?.contains("complete -F") == true)
        #expect(UpcelloCommandTree.completionScript(for: "fish")?.contains("complete -c upcello") == true)
        #expect(UpcelloCommandTree.completionScript(for: "powershell") == nil)
    }

    @Test("MCPDirectoryAllowlist and UpcelloMCPServer enforce fail-closed allowlist and JSON-RPC 2.0")
    func mcpServerAndFailClosedAllowlist() async throws {
        let sandbox = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-mcp-\(UUID().uuidString)", isDirectory: true)
        let allowedDir = sandbox.appendingPathComponent("allowed", isDirectory: true)
        let secretDir = sandbox.appendingPathComponent("secret", isDirectory: true)
        try FileManager.default.createDirectory(at: allowedDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: secretDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: sandbox) }

        let okFile = allowedDir.appendingPathComponent("photo.png")
        let secretFile = secretDir.appendingPathComponent("private.png")
        try Data([1, 2, 3]).write(to: okFile)
        try Data([4, 5, 6]).write(to: secretFile)

        // Create a symlink inside allowedDir pointing outside to secretDir
        let escapeLink = allowedDir.appendingPathComponent("escape_link")
        try FileManager.default.createSymbolicLink(at: escapeLink, withDestinationURL: secretDir)

        let allowlist = MCPDirectoryAllowlist(directories: [allowedDir])
        #expect(allowlist.validatePath(okFile.path) != nil)
        #expect(allowlist.validatePath(allowedDir.appendingPathComponent("sub/new_out.png").path) != nil)
        #expect(allowlist.validatePath(secretFile.path) == nil)
        #expect(allowlist.validatePath(allowedDir.path + "/../secret/private.png") == nil)
        #expect(allowlist.validatePath(escapeLink.appendingPathComponent("private.png").path) == nil)
        #expect(allowlist.validatePath(escapeLink.appendingPathComponent("deep/nonexistent/out.png").path) == nil)

        // JSON-RPC 2.0 initialize
        let initReq = Data(#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#.utf8)
        let initRespData = try #require(await UpcelloMCPServer.handleJSONRPCMessage(initReq, allowlist: allowlist))
        let initJSON = try #require(try JSONSerialization.jsonObject(with: initRespData) as? [String: Any])
        let initResult = try #require(initJSON["result"] as? [String: Any])
        #expect(initResult["protocolVersion"] as? String == UpcelloMCPServer.protocolVersion)

        // JSON-RPC 2.0 tools/list
        let listReq = Data(#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#.utf8)
        let listRespData = try #require(await UpcelloMCPServer.handleJSONRPCMessage(listReq, allowlist: allowlist))
        let listJSON = try #require(try JSONSerialization.jsonObject(with: listRespData) as? [String: Any])
        let listResult = try #require(listJSON["result"] as? [String: Any])
        let tools = try #require(listResult["tools"] as? [[String: Any]])
        #expect(tools.count == 5)
        let modelOptions = tools.compactMap { tool -> [String]? in
            let schema = tool["inputSchema"] as? [String: Any]
            let properties = schema?["properties"] as? [String: Any]
            let model = properties?["model"] as? [String: Any]
            return model?["enum"] as? [String]
        }
        #expect(modelOptions.count == 3)
        #expect(modelOptions.allSatisfy { $0 == ["studio", "kandinsky-sr2-studio"] })

        // JSON-RPC 2.0 tools/call upcello_list_models
        let modelsReq = Data(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"upcello_list_models","arguments":{}}}"#.utf8)
        let modelsRespData = try #require(await UpcelloMCPServer.handleJSONRPCMessage(modelsReq, allowlist: allowlist))
        let modelsJSON = try #require(try JSONSerialization.jsonObject(with: modelsRespData) as? [String: Any])
        let modelsResult = try #require(modelsJSON["result"] as? [String: Any])
        #expect(modelsResult["isError"] as? Bool == false)
        let listedModels = String(decoding: modelsRespData, as: UTF8.self)
        #expect(listedModels.contains("kandinsky-sr2-studio"))
        #expect(!listedModels.contains("kandinsky-sr2-reference"))

        // JSON-RPC 2.0 tools/call upcello_upscale_image with denied outside path -> isError == true
        let deniedPayload: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": [
                "name": "upcello_upscale_image",
                "arguments": [
                    "inputPath": secretFile.path,
                    "outputPath": allowedDir.appendingPathComponent("out.png").path,
                ],
            ],
        ]
        let deniedReq = try JSONSerialization.data(withJSONObject: deniedPayload)
        let deniedRespData = try #require(await UpcelloMCPServer.handleJSONRPCMessage(deniedReq, allowlist: allowlist))
        let deniedJSON = try #require(try JSONSerialization.jsonObject(with: deniedRespData) as? [String: Any])
        let deniedResult = try #require(deniedJSON["result"] as? [String: Any])
        #expect(deniedResult["isError"] as? Bool == true)
    }
}

@MainActor
private enum MockMainActorBackgroundDispatchHelper {
    static func invokeFromMainActor(url: URL) async -> String {
        await runNonisolatedChangeBlock(fileURL: url)
    }

    nonisolated static func runNonisolatedChangeBlock(fileURL: URL) async -> String {
        let capturedURL = fileURL
        let capturedName = fileURL.lastPathComponent
        return await Task.detached(priority: .userInitiated) {
            await withCheckedContinuation { continuation in
                let block: @Sendable () -> Void = {
                    continuation.resume(returning: "\(capturedName)|\(capturedURL.path)")
                }
                DispatchQueue(label: "com.patricedery.upcello.test.bg-serial").async(execute: block)
            }
        }.value
    }
}
