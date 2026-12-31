import AppKit
import CoreGraphics
import Foundation
import IOKit.pwr_mgt
import ImageIO
import os
import Testing
import UniformTypeIdentifiers
import UpcelloCore
import UpcelloDesktopCore
import UpcelloEngine
import UpcelloPolicies

/// Opens once. Waiting ignores cancellation, like a GPU command buffer that has already been submitted.
private actor Gate {
    private var isOpen = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func open() {
        isOpen = true
        waiters.forEach { $0.resume() }
        waiters.removeAll()
    }

    func wait() async {
        guard !isOpen else { return }
        await withCheckedContinuation { waiters.append($0) }
    }
}

private final class Counter: Sendable {
    private let value = OSAllocatedUnfairLock(initialState: 0)
    var count: Int { value.withLock { $0 } }
    @discardableResult
    func next() -> Int { value.withLock { $0 += 1; return $0 } }
}

/// The Mac app's job handling, driven by a stand-in engine. No model is loaded.
@Suite("Mac job lifecycle")
@MainActor
final class MacJobLifecycleTests {
    private let root: URL

    init() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-mac-jobs-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    deinit {
        try? FileManager.default.removeItem(at: root)
    }

    // MARK: - Cancelling

    @Test("Opening or closing a photo leaves a running batch alone")
    func documentChangesDoNotStopABatch() async throws {
        let finish = Gate()
        let wasCancelled = Counter()
        let store = try makeStore(runBatch: { inputs, _, _, onEvent in
            await Self.runPipeline(inputs, onEvent: onEvent, gpu: { _ in
                await finish.wait()
                if Task.isCancelled { wasCancelled.next() }
            })
        })
        store.batchInputs = [try writeImage("a.png"), try writeImage("b.png")]
        store.runBatchQueue()

        try await open(writeImage("photo.png"), in: store)
        #expect(store.sourceFilename == "photo.png")
        #expect(store.isRunningBatch)
        #expect(!store.isCancelling)

        store.clearDocument()
        #expect(store.isRunningBatch)
        #expect(!store.isCancelling)

        await finish.open()
        await eventually("the batch finishes") { store.activeJob == nil }
        #expect(wasCancelled.count == 0)
        #expect(store.historyEntries.count == 2)
        #expect(store.batchNotice == BatchNotice(message: "Batch finished: 2/2 succeeded.", isError: false))
    }

    @Test("Stopping a batch keeps its finished images in History and reports how many")
    func stoppedBatchKeepsFinishedImages() async throws {
        let firstSaved = Gate()
        let secondStarted = Gate()
        let store = try makeStore(runBatch: { inputs, _, _, onEvent in
            // The first image finishes and the second runs until it is stopped.
            await Self.runPipeline(inputs, onEvent: onEvent, onSave: { await firstSaved.open() }) { index in
                guard index > 0 else { return }
                await firstSaved.wait()
                await secondStarted.open()
                try await Task.sleep(for: .seconds(60))
            }
        })
        store.batchInputs = [try writeImage("1.png"), try writeImage("2.png"), try writeImage("3.png")]
        store.runBatchQueue()
        await secondStarted.wait()

        store.cancelInference()
        #expect(store.isRunningBatch, "The batch must stay active until the engine has let go")
        #expect(!store.canCancelActiveJob)

        await eventually("the batch stops") { store.activeJob == nil }
        #expect(store.batchOutcomes.map(\.index) == [0])
        #expect(store.historyEntries.map(\.inputFilename) == ["1.png"])
        #expect(store.batchNotice == BatchNotice(message: "Batch stopped (1/3 completed).", isError: false))
        #expect(store.statusBanner == "Batch stopped (1/3 completed).")
    }

    @Test("The batch counter goes up when an image is saved, not when the next one finishes")
    func batchCountsEachSavedImage() async throws {
        let finishSecond = Gate()
        let store = try makeStore(runBatch: { inputs, _, _, onEvent in
            await Self.runPipeline(inputs, onEvent: onEvent, gpu: { index in
                if index == 1 { await finishSecond.wait() }
            })
        })
        store.batchInputs = [try writeImage("1.png"), try writeImage("2.png"), try writeImage("3.png")]
        store.runBatchQueue()

        await eventually("the first image is counted while the second is still upscaling") {
            store.batchCompletedCount == 1 && store.batchActiveItemName == "2.png"
        }
        #expect(store.batchOutcomes.map(\.index) == [0])
        #expect(store.isRunningBatch)

        await finishSecond.open()
        await eventually("the batch finishes") { store.activeJob == nil }
        #expect(store.batchCompletedCount == 3)
        #expect(store.batchOutcomes.map(\.index) == [0, 1, 2])
    }

    @Test("Upscaling again after a cancel waits for the engine instead of reporting it busy")
    func restartAfterCancel() async throws {
        let started = Gate()
        let engineLetsGo = Gate()
        let renders = Counter()
        let store = try makeStore(render: { request, _ in
            if renders.next() == 1 {
                await started.open()
                await engineLetsGo.wait()
                try Task.checkCancellation()
            }
            return Self.renderResult(for: request)
        })
        try await open(writeImage("photo.png"), in: store)

        store.runFullUpscale()
        await started.wait()
        store.cancelInference()
        #expect(store.isProcessing)
        #expect(store.isCancelling)

        store.runFullUpscale()
        #expect(renders.count == 1, "A second job must not start while the first still has the engine")

        await engineLetsGo.open()
        await eventually("the upscale stops") { store.activeJob == nil }
        #expect(store.statusBanner == "Upscale cancelled.")
        #expect(store.resultCGImage == nil)

        store.runFullUpscale()
        await eventually("the second upscale finishes") { store.activeJob == nil }
        #expect(store.errorMessage == nil)
        #expect(store.resultCGImage != nil)
        #expect(renders.count == 2)
    }

    @Test("Opening another photo drops the old upscale and its message")
    func newDocumentIgnoresTheOldUpscale() async throws {
        let started = Gate()
        let engineLetsGo = Gate()
        let store = try makeStore(render: { request, _ in
            await started.open()
            await engineLetsGo.wait()
            return Self.renderResult(for: request)
        })
        try await open(writeImage("old.png"), in: store)
        store.runFullUpscale()
        await started.wait()

        try await open(writeImage("new.png"), in: store)
        #expect(store.isCancelling)
        await engineLetsGo.open()
        await eventually("the old upscale stops") { store.activeJob == nil }
        #expect(store.sourceFilename == "new.png")
        #expect(store.resultCGImage == nil)
        #expect(store.statusBanner == nil)
    }

    // MARK: - Watch folder

    @Test("A watch folder image waits for another Upcello process, then runs")
    func watchedImageWaitsForTheEngine() async throws {
        let finish = Gate()
        let leases = root.appendingPathComponent("leases", isDirectory: true)
        let store = try makeStore(runBatch: { inputs, _, hostKind, onEvent in
            let lease = try await EngineHostLease.acquireAsync(hostKind: hostKind, leaseDirectory: leases)
            defer { lease.release() }
            return await Self.runPipeline(inputs, onEvent: onEvent, gpu: { _ in await finish.wait() })
        })
        let otherProcess = try EngineHostLease.acquire(hostKind: "upcello-cli", leaseDirectory: leases)
        let folder = try startWatching(in: store)
        defer { store.stopWatchFolder() }

        try writeImage("Watched/new.png")
        await eventually("the image is waiting") { store.watchLog.first?.status == .waiting }
        #expect(store.watchLog.first?.message == "Waiting for upcello-cli to finish…")
        try await Task.sleep(for: .milliseconds(150))
        #expect(store.watchLog.count == 1, "Retries must not repeat the log entry")

        otherProcess.release()
        await eventually("the image has the engine") { store.watchLog.first?.status == .upscaling }
        #expect(store.watchLog.map(\.message) == ["Upscaling…"])

        await finish.open()
        await eventually("the image is upscaled") { store.watchLog.first?.status == .succeeded }
        await eventually("the waiting entry is gone") { store.watchLog.count == 1 }
        #expect(store.historyEntries.map(\.inputFilename) == ["new.png"])
        #expect(store.watchFolderURL == folder)
    }

    @Test("Cancelling a watch folder image stops it and keeps watching")
    func cancelledWatchImageKeepsWatching() async throws {
        let attempts = Counter()
        let store = try makeStore(runBatch: { inputs, _, _, onEvent in
            await Self.runPipeline(inputs, onEvent: onEvent, gpu: { _ in
                if attempts.next() == 1 { try await Task.sleep(for: .seconds(60)) }
            })
        })
        try startWatching(in: store)
        defer { store.stopWatchFolder() }

        try writeImage("Watched/first.png")
        await eventually("the image starts") { store.isRunningWatchItem }
        #expect(store.canCancelActiveJob)
        store.cancelInference()
        await eventually("the image is cancelled") { store.watchLog.first?.status == .cancelled }
        #expect(store.isWatchingFolder)

        try writeImage("Watched/second.png")
        await eventually("the next image is upscaled") { store.watchLog.first?.status == .succeeded }
        #expect(store.watchLog.first?.filename == "second.png")
    }

    // MARK: - Sleep

    @Test("The Mac stays awake only while the engine lease is held")
    func leasePreventsIdleSleep() throws {
        let hostKind = "test-awake-\(UUID().uuidString)"
        #expect(Self.sleepAssertions(mentioning: hostKind).isEmpty)
        let lease = try EngineHostLease.acquire(hostKind: hostKind, leaseDirectory: root)
        #expect(Self.sleepAssertions(mentioning: hostKind) == [kIOPMAssertPreventUserIdleSystemSleep])
        lease.release()
        #expect(Self.sleepAssertions(mentioning: hostKind).isEmpty)
        lease.release()
    }

    // MARK: - Quitting

    @Test("Quitting asks first during a batch, then stops it and keeps its History")
    func quitDuringBatch() async throws {
        let firstSaved = Gate()
        let secondStarted = Gate()
        let engineLetsGo = Gate()
        let store = try makeStore(runBatch: { inputs, _, _, onEvent in
            await Self.runPipeline(inputs, onEvent: onEvent, onSave: { await firstSaved.open() }) { index in
                guard index > 0 else { return }
                await firstSaved.wait()
                await secondStarted.open()
                await engineLetsGo.wait()
                try Task.checkCancellation()
            }
        })
        let delegate = UpcelloMacAppDelegate()
        delegate.store = store
        var warnings: [QuitWarning] = []
        var replies: [Bool] = []
        delegate.confirmQuit = { warnings.append($0); return false }
        delegate.replyToQuitRequest = { replies.append($0) }

        #expect(delegate.applicationShouldTerminate(.shared) == .terminateNow)
        #expect(warnings.isEmpty)

        store.batchInputs = [try writeImage("1.png"), try writeImage("2.png")]
        store.runBatchQueue()
        await secondStarted.wait()

        #expect(delegate.applicationShouldTerminate(.shared) == .terminateCancel)
        #expect(warnings.map(\.title) == ["Quit while a batch is running?"])
        #expect(warnings.first?.message == "Finished images are already saved. The rest won't be upscaled.")
        #expect(!store.isCancelling, "Choosing Cancel must leave the batch running")

        delegate.confirmQuit = { _ in true }
        #expect(delegate.applicationShouldTerminate(.shared) == .terminateLater)
        await eventually("the batch is asked to stop") { store.isCancelling }
        #expect(replies.isEmpty, "The app must not quit while the engine is still in use")
        await engineLetsGo.open()
        await eventually("the app may quit") { replies == [true] }
        #expect(store.historyEntries.map(\.inputFilename) == ["1.png"])
    }

    @Test("Quitting right after turning off a watch folder waits for its image to stop")
    func quitAfterStoppingWatchFolder() async throws {
        let started = Gate()
        let engineLetsGo = Gate()
        let store = try makeStore(runBatch: { inputs, _, _, onEvent in
            await Self.runPipeline(inputs, onEvent: onEvent, gpu: { _ in
                await started.open()
                await engineLetsGo.wait()
            })
        })
        try startWatching(in: store)
        try writeImage("Watched/new.png")
        await started.wait()

        store.stopWatchFolder()
        #expect(store.isRunningWatchItem)
        #expect(store.quitWarning == nil, "The image is already being stopped")
        #expect(store.hasWorkToFinishBeforeQuitting)
        Task {
            try? await Task.sleep(for: .milliseconds(100))
            await engineLetsGo.open()
        }
        #expect(await store.finishWorkBeforeQuitting())
        #expect(store.activeJob == nil, "The app must not quit while the engine is still in use")
    }

    @Test("Quitting asks about a result that was never exported, but not about a preview")
    func quitWithUnexportedResult() async throws {
        let store = try makeStore()
        try await open(writeImage("photo.png"), in: store)

        store.runPreviewCrop()
        await eventually("the preview finishes") { store.activeJob == nil }
        #expect(store.resultCGImage != nil)
        #expect(store.quitWarning == nil)

        store.runFullUpscale()
        await eventually("the upscale finishes") { store.activeJob == nil }
        #expect(store.quitWarning?.title == "Quit without exporting?")

        // A failed export must not be treated as saved, even when quitting is waiting on it.
        // A file where the folder should be makes the write fail; missing folders are created.
        store.exportResult(to: try writeImage("not-a-folder.png").appendingPathComponent("out.png"))
        #expect(store.hasWorkToFinishBeforeQuitting)
        #expect(store.quitWarning == nil)
        #expect(await store.finishWorkBeforeQuitting() == false)
        #expect(store.quitWarning != nil)

        let output = root.appendingPathComponent("out.png")
        store.exportResult(to: output)
        #expect(await store.finishWorkBeforeQuitting())
        #expect(FileManager.default.fileExists(atPath: output.path))
        #expect(store.quitWarning == nil)

        // The exported file belongs to the previous result, so a new one needs its own export.
        store.runFullUpscale()
        await eventually("the new upscale finishes") { store.activeJob == nil }
        #expect(store.quitWarning?.title == "Quit without exporting?")
    }

    // MARK: - Helpers

    private func makeStore(
        render: @escaping @Sendable (StudioRenderRequest, @escaping StudioEngineClient.TileProgress) async throws
            -> UpcelloImagePipeline.InMemoryResult = { request, _ in MacJobLifecycleTests.renderResult(for: request) },
        runBatch: @escaping @Sendable ([URL], BatchUpscaleConfiguration, String, @escaping StudioEngineClient.BatchProgress) async throws
            -> BatchRunSummary = { inputs, _, _, onEvent in await MacJobLifecycleTests.runPipeline(inputs, onEvent: onEvent) }
    ) throws -> StudioStore {
        let leases = root.appendingPathComponent("studio-leases", isDirectory: true)
        return StudioStore(
            engine: StudioEngineClient(
                studioModelURL: { URL(fileURLWithPath: "/nonexistent/test.upcello") },
                acquireLease: { try await EngineHostLease.acquireAsync(hostKind: $0, leaseDirectory: leases) },
                render: render,
                runBatch: runBatch
            ),
            historyStore: try UpcelloHistoryStore(inMemory: true),
            watchRetryInterval: .milliseconds(20)
        )
    }

    private func open(_ url: URL, in store: StudioStore) async throws {
        store.loadImage(from: url)
        await eventually("\(url.lastPathComponent) opens") { !store.isLoadingImage }
        try #require(store.errorMessage == nil)
    }

    @discardableResult
    private func startWatching(in store: StudioStore) throws -> URL {
        let folder = root.appendingPathComponent("Watched", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        store.startWatchFolder(at: folder)
        try #require(store.isWatchingFolder)
        return folder
    }

    @discardableResult
    private func writeImage(_ name: String) throws -> URL {
        let url = root.appendingPathComponent(name)
        let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let context = try #require(unsafe CGContext(
            data: nil, width: 16, height: 16, bitsPerComponent: 8, bytesPerRow: 0, space: space,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ))
        context.setFillColor(red: 0.2, green: 0.5, blue: 0.8, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 16, height: 16))
        let image = try #require(context.makeImage())
        let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        try #require(CGImageDestinationFinalize(destination))
        return url
    }

    private func eventually(
        _ what: String,
        sourceLocation: SourceLocation = #_sourceLocation,
        _ condition: () -> Bool
    ) async {
        let deadline = ContinuousClock.now + .seconds(10)
        while !condition() {
            guard ContinuousClock.now < deadline else {
                Issue.record("Timed out waiting until \(what)", sourceLocation: sourceLocation)
                return
            }
            try? await Task.sleep(for: .milliseconds(5))
        }
    }

    nonisolated private static func sleepAssertions(mentioning text: String) -> [String] {
        var copied: Unmanaged<CFDictionary>?
        guard unsafe IOPMCopyAssertionsByProcess(&copied) == kIOReturnSuccess,
              let byProcess = unsafe copied?.takeRetainedValue() as? [NSNumber: [[String: Any]]] else { return [] }
        let mine = byProcess[NSNumber(value: ProcessInfo.processInfo.processIdentifier)] ?? []
        return mine
            .filter { ($0[kIOPMAssertionNameKey] as? String)?.contains(text) == true }
            .compactMap { $0[kIOPMAssertionTypeKey] as? String }
    }

    /// The app's real batch pipeline with stand-in decode, GPU and save stages.
    nonisolated private static func runPipeline(
        _ inputs: [URL],
        onEvent: @escaping StudioEngineClient.BatchProgress,
        onSave: @escaping @Sendable () async -> Void = {},
        gpu: @escaping @Sendable (_ index: Int) async throws -> Void = { _ in }
    ) async -> BatchRunSummary {
        await BatchQueueCoordinator.runPipelined(
            inputs: inputs,
            outputURLs: inputs.map { $0.appendingPathExtension("out.png") },
            decodeStage: { $0 },
            gpuStage: { index, _, _, _, _ in
                try await gpu(index)
                return index
            },
            encodeStage: { _, input, output, _ in
                await onSave()
                return fileSummary(input: input, output: output)
            },
            onEvent: onEvent
        )
    }

    nonisolated private static func renderResult(for request: StudioRenderRequest) -> UpcelloImagePipeline.InMemoryResult {
        let input = URL(fileURLWithPath: request.inputPath)
        return UpcelloImagePipeline.InMemoryResult(
            rgbHWC: [Float](repeating: 0.5, count: 32 * 32 * 3),
            alphaPlane: nil,
            gainMap: nil,
            width: 32,
            height: 32,
            isPreviewCrop: request.previewOrigin != nil,
            previewCropNormalizedRect: CGRect(x: 0, y: 0, width: 1, height: 1),
            summary: fileSummary(input: input, output: input)
        )
    }

    nonisolated private static func fileSummary(input: URL, output: URL) -> UpcelloFileUpscaleSummary {
        Phase2DRuntimeIOAndPipelineTests.makeSyntheticSummary(inputURL: input, outputURL: output)
    }
}
