import Darwin
import Foundation
import os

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

/// Keeps the Mac from idle sleeping and the process from App Nap while the engine is in use.
/// The display can still sleep. `ProcessInfo` activities are thread-safe, but their token isn't `Sendable`.
private final class EngineActivity: @unchecked Sendable {
    private let token: any NSObjectProtocol

    init(hostKind: String) {
        token = ProcessInfo.processInfo.beginActivity(
            options: .userInitiated,
            reason: "Upcello is upscaling images (\(hostKind))"
        )
    }

    func end() {
        ProcessInfo.processInfo.endActivity(token)
    }
}

/// Cross-process exclusive GPU inference lease preventing UpcelloMac and upcello CLI
/// from loading two multi-GB `.upcello` containers concurrently on 16 GiB unified memory.
/// The Mac stays awake for as long as a lease is held.
public final class EngineHostLease: @unchecked Sendable {
    public let descriptor: EngineHostLeaseDescriptor
    public let lockFileURL: URL
    private struct Held {
        var fd: Int32
        var activity: EngineActivity?
    }

    private let held: OSAllocatedUnfairLock<Held>

    private init(descriptor: EngineHostLeaseDescriptor, lockFileURL: URL, fd: Int32) {
        self.descriptor = descriptor
        self.lockFileURL = lockFileURL
        self.held = OSAllocatedUnfairLock(
            initialState: Held(fd: fd, activity: EngineActivity(hostKind: descriptor.hostKind))
        )
    }

    deinit {
        release()
    }

    public func release() {
        let released = held.withLock { state in
            defer { state = Held(fd: -1, activity: nil) }
            return state
        }
        if released.fd >= 0 {
            _ = flock(released.fd, LOCK_UN)
            close(released.fd)
        }
        released.activity?.end()
    }

    /// Non-blocking async acquisition (`LOCK_EX | LOCK_NB`) using `Task.sleep` so Swift's
    /// cooperative thread pool is never blocked while waiting for another Upcello process.
    public static func acquireAsync(
        hostKind: String,
        leaseDirectory: URL = EngineHostLeaseDescriptor.defaultLeaseDirectory(),
        waitTimeoutSeconds: TimeInterval = 0
    ) async throws -> EngineHostLease {
        let fm = FileManager.default
        try fm.createDirectory(at: leaseDirectory, withIntermediateDirectories: true)
        let lockURL = leaseDirectory.appendingPathComponent("active-gpu-engine.lock", isDirectory: false)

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
                let owner = readOwnerDescriptor(at: lockURL)
                throw EngineHostLeaseError.leaseBusy(owner: owner)
            }
            do {
                try await Task.sleep(for: .milliseconds(50))
            } catch {
                close(rawFD)
                throw error
            }
        }

        let descriptor = EngineHostLeaseDescriptor(hostKind: hostKind)
        writeOwnerDescriptor(descriptor, toLockedFD: rawFD)
        return EngineHostLease(descriptor: descriptor, lockFileURL: lockURL, fd: rawFD)
    }

    /// Synchronous exclusive lease acquisition (`LOCK_EX | LOCK_NB`), retrying briefly up to `waitTimeoutSeconds`.
    public static func acquire(
        hostKind: String,
        leaseDirectory: URL = EngineHostLeaseDescriptor.defaultLeaseDirectory(),
        waitTimeoutSeconds: TimeInterval = 0
    ) throws -> EngineHostLease {
        let fm = FileManager.default
        try fm.createDirectory(at: leaseDirectory, withIntermediateDirectories: true)
        let lockURL = leaseDirectory.appendingPathComponent("active-gpu-engine.lock", isDirectory: false)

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
                let owner = readOwnerDescriptor(at: lockURL)
                throw EngineHostLeaseError.leaseBusy(owner: owner)
            }
            Thread.sleep(forTimeInterval: 0.05)
        }

        let descriptor = EngineHostLeaseDescriptor(hostKind: hostKind)
        writeOwnerDescriptor(descriptor, toLockedFD: rawFD)
        return EngineHostLease(descriptor: descriptor, lockFileURL: lockURL, fd: rawFD)
    }

    public static func currentOwner(
        leaseDirectory: URL = EngineHostLeaseDescriptor.defaultLeaseDirectory()
    ) -> EngineHostLeaseDescriptor? {
        let lockURL = leaseDirectory.appendingPathComponent("active-gpu-engine.lock", isDirectory: false)
        guard FileManager.default.fileExists(atPath: lockURL.path) else { return nil }
        let probeFD = unsafe open(lockURL.path, O_RDWR)
        guard probeFD >= 0 else { return readOwnerDescriptor(at: lockURL) }
        defer { close(probeFD) }
        if flock(probeFD, LOCK_EX | LOCK_NB) == 0 {
            _ = flock(probeFD, LOCK_UN)
            return nil // Lock is free (previous owner exited cleanly or crashed)
        }
        return readOwnerDescriptor(at: lockURL)
    }

    private static func writeOwnerDescriptor(_ descriptor: EngineHostLeaseDescriptor, toLockedFD fd: Int32) {
        guard let data = try? JSONEncoder().encode(descriptor) else { return }
        _ = ftruncate(fd, 0)
        unsafe data.withUnsafeBytes { buf in
            guard let base = buf.baseAddress else { return }
            _ = unsafe pwrite(fd, base, buf.count, 0)
        }
    }

    private static func readOwnerDescriptor(at lockURL: URL) -> EngineHostLeaseDescriptor? {
        guard let data = try? Data(contentsOf: lockURL), !data.isEmpty else { return nil }
        return try? JSONDecoder().decode(EngineHostLeaseDescriptor.self, from: data)
    }
}
