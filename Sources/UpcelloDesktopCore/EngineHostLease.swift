import Foundation

public struct EngineHostLeaseDescriptor: Codable, Equatable, Sendable {
    public let hostKind: String
    public let processID: Int32
    public let acquiredAt: Date

    public init(hostKind: String, processID: Int32 = ProcessInfo.processInfo.processIdentifier, acquiredAt: Date = Date()) {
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
