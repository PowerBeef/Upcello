import Darwin
import Foundation

public struct EngineHostLeaseDescriptor: Codable, Equatable, Sendable {
    public let hostKind: String
    public let processID: Int32
    public let acquiredAt: Date

    public init(
        hostKind: String,
        processID: Int32 = ProcessInfo.processInfo.processIdentifier,
        acquiredAt: Date = Date()
    ) {
        self.hostKind = hostKind
        self.processID = processID
        self.acquiredAt = acquiredAt
    }

    public static func defaultLeaseDirectory() -> URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        return caches
            .appendingPathComponent("com.patricedery.upcello", isDirectory: true)
            .appendingPathComponent("engine-hosts", isDirectory: true)
    }
}

public enum EngineHostLeaseError: Error, LocalizedError, Sendable {
    case leaseBusy(owner: EngineHostLeaseDescriptor?)
    case lockFileOpenFailed(String, Int32)

    public var errorDescription: String? {
        switch self {
        case .leaseBusy(let owner):
            if let owner {
                return "Upcello GPU engine is currently held by \(owner.hostKind) (PID \(owner.processID)). Wait for it to finish before launching another upscale."
            }
            return "Upcello GPU engine is currently held by another Upcello process."
        case .lockFileOpenFailed(let path, let err):
            return "Failed opening engine host lease lock at \(path) (errno \(err))."
        }
    }
}

/// Cross-process exclusive GPU inference lease preventing UpcelloMac and upcello CLI
/// from loading two multi-GB `.upcello` containers concurrently on 16 GiB unified memory.
public final class EngineHostLease: @unchecked Sendable {
    public let descriptor: EngineHostLeaseDescriptor
    public let lockFileURL: URL
    private var fd: Int32

    private init(descriptor: EngineHostLeaseDescriptor, lockFileURL: URL, fd: Int32) {
        self.descriptor = descriptor
        self.lockFileURL = lockFileURL
        self.fd = fd
    }

    deinit {
        release()
    }

    public func release() {
        if fd >= 0 {
            _ = flock(fd, LOCK_UN)
            close(fd)
            fd = -1
        }
    }

    /// Acquires an exclusive cross-process lease (`LOCK_EX | LOCK_NB`), retrying briefly up to `waitTimeoutSeconds`.
    public static func acquire(
        hostKind: String,
        leaseDirectory: URL = EngineHostLeaseDescriptor.defaultLeaseDirectory(),
        waitTimeoutSeconds: TimeInterval = 0
    ) throws -> EngineHostLease {
        let fm = FileManager.default
        try fm.createDirectory(at: leaseDirectory, withIntermediateDirectories: true)
        let lockURL = leaseDirectory.appendingPathComponent("active-gpu-engine.lock", isDirectory: false)
        let metaURL = leaseDirectory.appendingPathComponent("active-gpu-engine.json", isDirectory: false)

        let rawFD = unsafe open(lockURL.path, O_CREAT | O_RDWR, S_IRUSR | S_IWUSR)
        guard rawFD >= 0 else {
            throw EngineHostLeaseError.lockFileOpenFailed(lockURL.path, errno)
        }

        let deadline = CFAbsoluteTimeGetCurrent() + max(0, waitTimeoutSeconds)
        while true {
            if flock(rawFD, LOCK_EX | LOCK_NB) == 0 {
                break
            }
            if CFAbsoluteTimeGetCurrent() >= deadline {
                close(rawFD)
                let owner = readOwnerDescriptor(at: metaURL)
                throw EngineHostLeaseError.leaseBusy(owner: owner)
            }
            Thread.sleep(forTimeInterval: 0.05)
        }

        let descriptor = EngineHostLeaseDescriptor(hostKind: hostKind)
        if let data = try? JSONEncoder().encode(descriptor) {
            try? data.write(to: metaURL, options: .atomic)
        }
        return EngineHostLease(descriptor: descriptor, lockFileURL: lockURL, fd: rawFD)
    }

    public static func currentOwner(
        leaseDirectory: URL = EngineHostLeaseDescriptor.defaultLeaseDirectory()
    ) -> EngineHostLeaseDescriptor? {
        let lockURL = leaseDirectory.appendingPathComponent("active-gpu-engine.lock", isDirectory: false)
        let metaURL = leaseDirectory.appendingPathComponent("active-gpu-engine.json", isDirectory: false)
        guard FileManager.default.fileExists(atPath: lockURL.path) else { return nil }
        let probeFD = unsafe open(lockURL.path, O_RDWR)
        guard probeFD >= 0 else { return readOwnerDescriptor(at: metaURL) }
        defer { close(probeFD) }
        if flock(probeFD, LOCK_EX | LOCK_NB) == 0 {
            _ = flock(probeFD, LOCK_UN)
            return nil // Lock is free (previous owner exited cleanly or crashed)
        }
        return readOwnerDescriptor(at: metaURL)
    }

    private static func readOwnerDescriptor(at metaURL: URL) -> EngineHostLeaseDescriptor? {
        guard let data = try? Data(contentsOf: metaURL) else { return nil }
        return try? JSONDecoder().decode(EngineHostLeaseDescriptor.self, from: data)
    }
}
