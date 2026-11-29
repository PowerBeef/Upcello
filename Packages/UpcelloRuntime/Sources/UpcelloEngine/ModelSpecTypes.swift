import Foundation

public enum UpscaleFactor: Int, Codable, Sendable, CaseIterable {
    case x1 = 1
    case x2 = 2
    case x4 = 4

    public var lqTileSize: Int {
        switch self {
        case .x1: 1024
        case .x2: 512
        case .x4: 256
        }
    }

    public var lqTileStride: Int {
        switch self {
        case .x1: 768
        case .x2: 384
        case .x4: 192
        }
    }
}

public enum ComputeTier: String, Codable, Sendable, CaseIterable {
    case compact = "kandinsky-sr2-compact"
    case studio = "kandinsky-sr2-studio"
    case reference = "kandinsky-sr2-reference"

    public var displayName: String {
        switch self {
        case .compact: "Compact"
        case .studio: "Studio"
        case .reference: "Reference"
        }
    }

    public var downloadSizeGB: Double {
        switch self {
        case .compact: 3.05
        case .studio: 4.20
        case .reference: 8.13
        }
    }

    public var activationHeapMiB: Int {
        switch self {
        case .compact: 512
        case .studio, .reference: 768
        }
    }
}

public struct CreativityLevel: RawRepresentable, Hashable, Codable, Sendable {
    public let rawValue: Int

    public static let minimum = CreativityLevel(clamping: 0)
    public static let balanced = CreativityLevel(clamping: 4)
    public static let maximum = CreativityLevel(clamping: 8)

    /// All 26 fixed timesteps baked into `kandinskylab/Kandinsky-ImageSR-2.0` (`×1`, `×2`, `×4`).
    public static let bakedTimesteps: [Float] = [
        0.0050, 0.0100, 0.0150, 0.0200, 0.0250, 0.0350, 0.0500,
        0.0700, 0.0860, 0.1000, 0.1180, 0.1340, 0.1500, 0.1700,
        0.1800, 0.1885, 0.2070, 0.2100, 0.2255, 0.2440, 0.2700,
        0.2780, 0.3000, 0.3120, 0.3460, 0.3800,
    ]

    private static let x1Timesteps: [Float] = [
        0.0050, 0.0150, 0.0250, 0.0350, 0.0500, 0.0700, 0.0860, 0.1000, 0.1180,
    ]
    private static let x2Timesteps: [Float] = [
        0.0700, 0.0860, 0.1180, 0.1340, 0.1500, 0.1800, 0.2100, 0.2700, 0.3000,
    ]
    private static let x4Timesteps: [Float] = [
        0.1700, 0.1885, 0.2070, 0.2255, 0.2440, 0.2780, 0.3120, 0.3460, 0.3800,
    ]

    public init?(rawValue: Int) {
        guard (0...8).contains(rawValue) else { return nil }
        self.rawValue = rawValue
    }

    public init(clamping value: Int) {
        self.rawValue = min(max(value, 0), 8)
    }

    public var semanticLabel: String {
        switch rawValue {
        case 0: "Faithful"
        case 1: "Crisp"
        case 2: "Clean"
        case 3: "Natural"
        case 4: "Balanced"
        case 5: "Detailed"
        case 6: "Rich"
        case 7: "Textured"
        default: "Reimagined"
        }
    }

    public func timestep(for scale: UpscaleFactor) -> Float {
        switch scale {
        case .x1: Self.x1Timesteps[rawValue]
        case .x2: Self.x2Timesteps[rawValue]
        case .x4: Self.x4Timesteps[rawValue]
        }
    }

    public func bakedIndex(for scale: UpscaleFactor, in table: [Float] = Self.bakedTimesteps) -> Int {
        let target = timestep(for: scale)
        var bestIdx = 0
        var bestDist = Float.greatestFiniteMagnitude
        for (idx, val) in table.enumerated() {
            let d = abs(val - target)
            if d < bestDist {
                bestDist = d
                bestIdx = idx
            }
        }
        return bestIdx
    }
}
