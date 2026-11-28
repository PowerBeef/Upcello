import Foundation

public enum DevicePlatform: String, Codable, Sendable {
    case macOS
    case iOS
}

public enum DeviceEligibility: Equatable, Sendable {
    case supported(defaultTierID: String)
    case unsupported(reason: String)

    public var isSupported: Bool {
        if case .supported = self { return true }
        return false
    }
}

public struct DeviceCapabilitiesSnapshot: Codable, Equatable, Sendable {
    public let platform: DevicePlatform
    public let deviceName: String
    public let supportsApple10: Bool
    public let supportsMetal4: Bool
    public let physicalMemoryBytes: UInt64

    public init(
        platform: DevicePlatform,
        deviceName: String,
        supportsApple10: Bool,
        supportsMetal4: Bool,
        physicalMemoryBytes: UInt64
    ) {
        self.platform = platform
        self.deviceName = deviceName
        self.supportsApple10 = supportsApple10
        self.supportsMetal4 = supportsMetal4
        self.physicalMemoryBytes = physicalMemoryBytes
    }
}

public enum DeviceProfilePolicy {
    public static let macOSMinimumMemoryBytes: UInt64 = 16 * 1_073_741_824
    public static let iOSMinimumMemoryBytes: UInt64 = 12 * 1_073_741_824

    public static func evaluate(_ snapshot: DeviceCapabilitiesSnapshot) -> DeviceEligibility {
        let minBytes = snapshot.platform == .macOS ? macOSMinimumMemoryBytes : iOSMinimumMemoryBytes
        let threshold = (minBytes * 95) / 100

        guard snapshot.supportsApple10 && snapshot.supportsMetal4 else {
            return .unsupported(
                reason: "Upcello requires Apple Silicon with per-core GPU Neural Accelerators (M5 or A19 Pro and newer) and Metal 4.1."
            )
        }
        guard snapshot.physicalMemoryBytes >= threshold else {
            let requiredGB = snapshot.platform == .macOS ? 16 : 12
            return .unsupported(
                reason: "Upcello requires at least \(requiredGB) GB of unified memory to run the Kandinsky-ImageSR-2.0 super-resolution transformer locally."
            )
        }

        let sixteenGiBThreshold = (macOSMinimumMemoryBytes * 95) / 100
        let tierID = (snapshot.platform == .macOS || snapshot.physicalMemoryBytes >= sixteenGiBThreshold)
            ? "kandinsky-sr2-studio"
            : "kandinsky-sr2-compact"
        return .supported(defaultTierID: tierID)
    }
}
