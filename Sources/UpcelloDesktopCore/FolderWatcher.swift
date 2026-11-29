import Darwin
import Foundation
import UpcelloCore

/// Monitors a macOS directory for newly dropped image files and emits stable URLs
/// only after file size settles (preventing reads of partially copied files).
public final class FolderWatcher: @unchecked Sendable {
    public let directoryURL: URL
    public let settleDelaySeconds: TimeInterval

    private let queue = DispatchQueue(label: "com.patricedery.upcello.folder-watcher", qos: .utility)
    private var source: DispatchSourceFileSystemObject?
    private var dirFD: Int32 = -1
    private var knownSignatures: [String: UInt64] = [:]

    public init(directoryURL: URL, settleDelaySeconds: TimeInterval = 0.4) {
        self.directoryURL = directoryURL.standardizedFileURL
        self.settleDelaySeconds = settleDelaySeconds
    }

    deinit {
        stop()
    }

    public func start(seedExistingAsProcessed: Bool = true) throws -> AsyncStream<URL> {
        stop()
        try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)

        if seedExistingAsProcessed {
            for url in BatchQueueCoordinator.discoverImages(from: [directoryURL], recursive: false) {
                if let size = Self.fileSize(of: url) {
                    knownSignatures[url.path] = size
                }
            }
        }

        let fd = unsafe open(directoryURL.path, O_EVTONLY)
        guard fd >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        self.dirFD = fd

        return AsyncStream { continuation in
            let fsSource = DispatchSource.makeFileSystemObjectSource(
                fileDescriptor: fd,
                eventMask: [.write, .rename, .extend],
                queue: self.queue
            )
            fsSource.setEventHandler { [weak self] in
                guard let self else { return }
                self.scanForStableNewFiles(emittingTo: continuation)
            }
            fsSource.setCancelHandler { [weak self] in
                guard let self else { return }
                if self.dirFD >= 0 {
                    close(self.dirFD)
                    self.dirFD = -1
                }
                continuation.finish()
            }
            continuation.onTermination = { [weak self] _ in
                self?.stop()
            }
            self.source = fsSource
            fsSource.resume()
        }
    }

    public func stop() {
        if let src = source {
            source = nil
            src.cancel()
        } else if dirFD >= 0 {
            close(dirFD)
            dirFD = -1
        }
    }

    private func scanForStableNewFiles(emittingTo continuation: AsyncStream<URL>.Continuation) {
        let candidates = BatchQueueCoordinator.discoverImages(from: [directoryURL], recursive: false)
        for url in candidates {
            guard let initialSize = Self.fileSize(of: url), initialSize > 0 else { continue }
            if knownSignatures[url.path] == initialSize { continue }

            // Schedule a settle check so partially written copies finish before inference reads them
            queue.asyncAfter(deadline: .now() + settleDelaySeconds) { [weak self] in
                guard let self else { return }
                guard let settledSize = Self.fileSize(of: url), settledSize == initialSize else { return }
                if self.knownSignatures[url.path] == settledSize { return }
                self.knownSignatures[url.path] = settledSize
                continuation.yield(url)
            }
        }
    }

    private static func fileSize(of url: URL) -> UInt64? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path) else { return nil }
        return attrs[.size] as? UInt64
    }
}
