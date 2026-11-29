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
    public let sha256: String
    public let downloadURL: URL
    public let activationHeapMiB: Int

    public init(
        id: String,
        tier: ComputeTier,
        displayName: String,
        summary: String,
        hostingRepo: String,
        filename: String,
        approximateBytes: UInt64,
        sha256: String,
        downloadURL: URL,
        activationHeapMiB: Int
    ) {
        self.id = id
        self.tier = tier
        self.displayName = displayName
        self.summary = summary
        self.hostingRepo = hostingRepo
        self.filename = filename
        self.approximateBytes = approximateBytes
        self.sha256 = sha256
        self.downloadURL = downloadURL
        self.activationHeapMiB = activationHeapMiB
    }

    public var approximateGigabytes: Double {
        Double(approximateBytes) / 1_000_000_000.0
    }
}

public enum ModelCatalog {
    public static let hostingRepo = "PowerBeef02/Upcello-Models"
    public static let upstreamRevision = "7b97cf49816622f60b1b5282dab0e1d24b553171"

    public static let entries: [ModelCatalogEntry] = [
        ModelCatalogEntry(
            id: ComputeTier.compact.rawValue,
            tier: .compact,
            displayName: "Compact",
            summary: "Hybrid Attention W8A8 + Bulk FFN FWHT-128 W4A8 (36.13 dB / 0.974 SSIM E2E, 512 MiB unified iOS heap). Auto-selected for 12 GB iPhone and iPad.",
            hostingRepo: hostingRepo,
            filename: "kandinsky-sr2-compact.upcello",
            approximateBytes: 3_049_209_856,
            sha256: "10298e4043a524e013d28ba7b10b3238ccb1e685e7be52e884df0db9a20ad158",
            downloadURL: URL(string: "https://huggingface.co/PowerBeef02/Upcello-Models/resolve/main/kandinsky-sr2-compact.upcello")!,
            activationHeapMiB: 512
        ),
        ModelCatalogEntry(
            id: ComputeTier.studio.rawValue,
            tier: .studio,
            displayName: "Studio",
            summary: "All 50 blocks in SmoothQuant W8A8 (44.08 dB / 0.994 SSIM E2E, 5.60 s/tile on Apple M6). Default for M5+ Macs and 16 GB+ iPads.",
            hostingRepo: hostingRepo,
            filename: "kandinsky-sr2-studio.upcello",
            approximateBytes: 4_204_118_016,
            sha256: "3540ab6a5a4cec18378ab08ed8103f7269172633f9063967d51d670dcec4edee",
            downloadURL: URL(string: "https://huggingface.co/PowerBeef02/Upcello-Models/resolve/main/kandinsky-sr2-studio.upcello")!,
            activationHeapMiB: 768
        ),
        ModelCatalogEntry(
            id: ComputeTier.reference.rawValue,
            tier: .reference,
            displayName: "Reference",
            summary: "Pre-baked lossless BF16 weights (48.42 dB / 0.997 SSIM E2E, 26 baked timesteps: x1, x2, x4). Optional download for 24 GB+ Macs.",
            hostingRepo: hostingRepo,
            filename: "kandinsky-sr2-reference.upcello",
            approximateBytes: 8_128_036_864,
            sha256: "fd9c87a57433bde5f2b1a76348f3ac6f80732a2b7c9409e98f87be655eb5f67e",
            downloadURL: URL(string: "https://huggingface.co/PowerBeef02/Upcello-Models/resolve/main/kandinsky-sr2-reference.upcello")!,
            activationHeapMiB: 768
        ),
    ]

    public static func entry(for tier: ComputeTier) -> ModelCatalogEntry {
        entries.first { $0.tier == tier } ?? entries[1]
    }

    public static func entry(id: String) -> ModelCatalogEntry? {
        let lower = id.lowercased()
        return entries.first {
            $0.id.lowercased() == lower || $0.tier.rawValue.lowercased() == lower || $0.displayName.lowercased() == lower
        }
    }
}
