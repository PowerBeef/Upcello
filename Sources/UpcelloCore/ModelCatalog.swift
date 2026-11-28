import Foundation
import UpcelloEngine

public struct ModelCatalogEntry: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let tier: ComputeTier
    public let displayName: String
    public let summary: String
    public let hostingRepo: String
    public let filename: String
    public let approximateBytes: UInt64
    public let activationHeapMiB: Int

    public var approximateGigabytes: Double {
        Double(approximateBytes) / 1_000_000_000.0
    }
}

public enum ModelCatalog {
    public static let hostingRepo = "PowerBeef02/Upcello-Models"

    public static let entries: [ModelCatalogEntry] = [
        ModelCatalogEntry(
            id: ComputeTier.compact.rawValue,
            tier: .compact,
            displayName: "Compact",
            summary: "Dual-Scale W4A16-BF16 bulk + W8A8 boundary blocks. Auto-selected for 12 GB iPhone and iPad.",
            hostingRepo: hostingRepo,
            filename: "kandinsky-sr2-compact.upcello",
            approximateBytes: 2_560_000_000,
            activationHeapMiB: 512
        ),
        ModelCatalogEntry(
            id: ComputeTier.studio.rawValue,
            tier: .studio,
            displayName: "Studio",
            summary: "All 50 blocks in W8A8 (2.1x faster than BF16 on Apple10+). Default for M5+ Macs and 16 GB+ iPads.",
            hostingRepo: hostingRepo,
            filename: "kandinsky-sr2-studio.upcello",
            approximateBytes: 4_180_000_000,
            activationHeapMiB: 768
        ),
        ModelCatalogEntry(
            id: ComputeTier.reference.rawValue,
            tier: .reference,
            displayName: "Reference",
            summary: "Pre-baked bit-exact BF16 weights with zero quantization loss. Optional download for 24 GB+ Macs.",
            hostingRepo: hostingRepo,
            filename: "kandinsky-sr2-reference.upcello",
            approximateBytes: 8_102_000_000,
            activationHeapMiB: 768
        ),
    ]

    public static func entry(for tier: ComputeTier) -> ModelCatalogEntry {
        entries.first { $0.tier == tier } ?? entries[1]
    }
}
