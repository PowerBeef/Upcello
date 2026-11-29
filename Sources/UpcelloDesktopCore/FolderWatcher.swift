import Darwin
import Foundation
import os
import UpcelloCore

/// Monitors a macOS directory for newly dropped image files and emits stable URLs
/// only after file size & modification time settle across consecutive intervals
/// (handling multi-MB Finder/CLI copies cleanly without dropping or double-closing FDs).
public final class FolderWatcher: @unchecked Sendable {
    public let directoryURL: URL
    public let settleDelaySeconds: TimeInterval
    public let maxSettleWaitSeconds: TimeInterval

    private struct FileSignature: Equatable {
        let size: UInt64
        let modificationTime: TimeInterval
    }

    private struct ControlState {
        var source: DispatchSourceFileSystemObject?
        var generation: UInt64 = 0
    }

    private let queue = DispatchQueue(label: "com.patricedery.upcello.folder-watcher", qos: .utility)
    private let controlLock = OSAllocatedUnfairLock<ControlState>(initialState: ControlState())

    // Accessed exclusively on `self.queue`
    private var knownSignatures: [String: FileSignature] = [:]
    private var pendingPaths: Set<String> = []

    public init(
        directoryURL: URL,
        settleDelaySeconds: TimeInterval = 0.4,
        maxSettleWaitSeconds: TimeInterval = 60.0
    ) {
        self.directoryURL = directoryURL.standardizedFileURL
        self.settleDelaySeconds = max(0.05, settleDelaySeconds)
        self.maxSettleWaitSeconds = max(1.0, maxSettleWaitSeconds)
    }

    deinit {
        stop()
    }

    public func start(seedExistingAsProcessed: Bool = true) throws -> AsyncStream<URL> {
        stop()
        try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)

        let fd = unsafe open(directoryURL.path, O_EVTONLY)
        guard fd >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }

        let initialExisting: [String: FileSignature]
        if seedExistingAsProcessed {
            var seeded: [String: FileSignature] = [:]
            for url in BatchQueueCoordinator.discoverImages(from: [directoryURL], recursive: false) {
                if let sig = Self.fileSignature(of: url), sig.size > 0 {
                    seeded[url.path] = sig
                }
            }
            initialExisting = seeded
        } else {
            initialExisting = [:]
        }

        let generation: UInt64 = controlLock.withLock { state in
            state.generation &+= 1
            return state.generation
        }

        queue.async { [weak self] in
            guard let self, self.currentGeneration() == generation else { return }
            self.knownSignatures = initialExisting
            self.pendingPaths.removeAll()
        }

        return AsyncStream { continuation in
            let fsSource = DispatchSource.makeFileSystemObjectSource(
                fileDescriptor: fd,
                eventMask: [.write, .rename, .extend, .attrib],
                queue: self.queue
            )
            fsSource.setEventHandler { [weak self] in
                guard let self, self.currentGeneration() == generation else { return }
                self.scanForNewFiles(generation: generation, emittingTo: continuation)
            }
            // Capture `fd` locally so ONLY the cancel handler owns and closes it (zero double-close / wrong-FD race)
            fsSource.setCancelHandler {
                close(fd)
                continuation.finish()
            }
            continuation.onTermination = { [weak self] _ in
                self?.stop(ifGenerationMatches: generation)
            }

            let installed: Bool = controlLock.withLock { state in
                guard state.generation == generation else { return false }
                state.source = fsSource
                return true
            }
            if installed {
                fsSource.resume()
                if !seedExistingAsProcessed {
                    self.queue.async { [weak self] in
                        guard let self, self.currentGeneration() == generation else { return }
                        self.scanForNewFiles(generation: generation, emittingTo: continuation)
                    }
                }
            } else {
                fsSource.cancel()
            }
        }
    }

    public func stop() {
        stop(ifGenerationMatches: nil)
    }

    private func stop(ifGenerationMatches expectedGeneration: UInt64?) {
        let toCancel: DispatchSourceFileSystemObject? = controlLock.withLock { state in
            if let expectedGeneration, state.generation != expectedGeneration {
                return nil
            }
            state.generation &+= 1
            let src = state.source
            state.source = nil
            return src
        }
        toCancel?.cancel()
    }

    private func currentGeneration() -> UInt64 {
        controlLock.withLock { $0.generation }
    }

    private func scanForNewFiles(generation: UInt64, emittingTo continuation: AsyncStream<URL>.Continuation) {
        guard currentGeneration() == generation else { return }
        let candidates = BatchQueueCoordinator.discoverImages(from: [directoryURL], recursive: false)
        for url in candidates {
            let path = url.path
            if pendingPaths.contains(path) { continue }
            guard let initialSig = Self.fileSignature(of: url) else { continue }
            if initialSig.size > 0 && knownSignatures[path] == initialSig {
                continue
            }
            pendingPaths.insert(path)
            let deadline = CFAbsoluteTimeGetCurrent() + maxSettleWaitSeconds
            scheduleSettlePoll(
                url: url,
                generation: generation,
                previousSig: initialSig,
                stableIntervals: 0,
                deadline: deadline,
                emittingTo: continuation
            )
        }
    }

    private func scheduleSettlePoll(
        url: URL,
        generation: UInt64,
        previousSig: FileSignature,
        stableIntervals: Int,
        deadline: CFAbsoluteTime,
        emittingTo continuation: AsyncStream<URL>.Continuation
    ) {
        queue.asyncAfter(deadline: .now() + settleDelaySeconds) { [weak self] in
            guard let self else { return }
            guard self.currentGeneration() == generation else {
                self.pendingPaths.remove(url.path)
                return
            }
            guard let currentSig = Self.fileSignature(of: url) else {
                self.pendingPaths.remove(url.path)
                return
            }

            if currentSig.size > 0 && currentSig == previousSig {
                let nextStable = stableIntervals + 1
                if nextStable >= 1 {
                    self.pendingPaths.remove(url.path)
                    if self.knownSignatures[url.path] != currentSig {
                        self.knownSignatures[url.path] = currentSig
                        continuation.yield(url)
                    }
                    return
                }
                self.scheduleSettlePoll(
                    url: url,
                    generation: generation,
                    previousSig: currentSig,
                    stableIntervals: nextStable,
                    deadline: deadline,
                    emittingTo: continuation
                )
            } else if CFAbsoluteTimeGetCurrent() < deadline {
                // File is still being copied (size == 0 or still growing); keep re-polling until settled
                self.scheduleSettlePoll(
                    url: url,
                    generation: generation,
                    previousSig: currentSig,
                    stableIntervals: 0,
                    deadline: deadline,
                    emittingTo: continuation
                )
            } else {
                // Timed out waiting for settle; clean pending state so future events can retry
                self.pendingPaths.remove(url.path)
            }
        }
    }

    private static func fileSignature(of url: URL) -> FileSignature? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? UInt64 else {
            return nil
        }
        let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSinceReferenceDate ?? 0
        return FileSignature(size: size, modificationTime: mtime)
    }
}
