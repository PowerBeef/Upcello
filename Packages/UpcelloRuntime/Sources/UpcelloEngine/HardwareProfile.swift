import CUpcelloMetal4
import Foundation

public struct HardwareProfile: Codable, Equatable, Sendable {
    public let hasDefaultDevice: Bool
    public let deviceName: String
    public let supportsApple10: Bool
    public let supportsApple11: Bool
    public let supportsMetal4: Bool
    public let physicalMemoryBytes: UInt64
    public let recommendedMaxWorkingSetBytes: UInt64
    public let availableProcMemoryBytes: UInt64

    public static let macOSMinimumMemoryBytes: UInt64 = 16 * 1_073_741_824
    public static let iOSMinimumMemoryBytes: UInt64 = 12 * 1_073_741_824

    public init(
        hasDefaultDevice: Bool,
        deviceName: String,
        supportsApple10: Bool,
        supportsApple11: Bool,
        supportsMetal4: Bool,
        physicalMemoryBytes: UInt64,
        recommendedMaxWorkingSetBytes: UInt64,
        availableProcMemoryBytes: UInt64
    ) {
        self.hasDefaultDevice = hasDefaultDevice
        self.deviceName = deviceName
        self.supportsApple10 = supportsApple10
        self.supportsApple11 = supportsApple11
        self.supportsMetal4 = supportsMetal4
        self.physicalMemoryBytes = physicalMemoryBytes
        self.recommendedMaxWorkingSetBytes = recommendedMaxWorkingSetBytes
        self.availableProcMemoryBytes = availableProcMemoryBytes
    }

    public static func current() -> HardwareProfile {
        let raw = upcello_probe_hardware()
        let name = withUnsafePointer(to: raw.deviceName) { ptr in
            unsafe ptr.withMemoryRebound(to: CChar.self, capacity: 128) { cstr in
                unsafe String(cString: cstr)
            }
        }
        return HardwareProfile(
            hasDefaultDevice: raw.hasDefaultDevice,
            deviceName: name,
            supportsApple10: raw.supportsApple10,
            supportsApple11: raw.supportsApple11,
            supportsMetal4: raw.supportsMetal4,
            physicalMemoryBytes: raw.physicalMemoryBytes,
            recommendedMaxWorkingSetBytes: raw.recommendedMaxWorkingSetBytes,
            availableProcMemoryBytes: raw.availableProcMemoryBytes
        )
    }

    public var physicalMemoryGiB: Double {
        Double(physicalMemoryBytes) / 1_073_741_824.0
    }

    public func meetsFloor(isMacOS: Bool) -> Bool {
        let minMemory = isMacOS ? Self.macOSMinimumMemoryBytes : Self.iOSMinimumMemoryBytes
        // Allow ~5% OS memory carveout tolerance on reported physicalMemory.
        let floorThreshold = (minMemory * 95) / 100
        return hasDefaultDevice && supportsApple10 && supportsMetal4 && physicalMemoryBytes >= floorThreshold
    }

    public var isSupportedOnCurrentPlatform: Bool {
        #if os(macOS)
        meetsFloor(isMacOS: true)
        #else
        meetsFloor(isMacOS: false)
        #endif
    }

    public func defaultTier(isMacOS: Bool) -> ComputeTier {
        _ = isMacOS
        return .studio
    }

    /// Storage for DiT queries and keys. Values remain BF16 on both paths.
    public func ditQKPrecision(tierID: UInt32) -> String {
        upcello_dit_uses_int8_qk(tierID, supportsApple11) ? "int8" : "fp16"
    }

    /// Prefer the smaller placement heap on memory-constrained mobile devices.
    public func prefersStrip512MiB(isMacOS: Bool) -> Bool {
        if isMacOS { return false }
        let sixteenGiBThreshold = (Self.macOSMinimumMemoryBytes * 95) / 100
        return physicalMemoryBytes < sixteenGiBThreshold
    }
}
