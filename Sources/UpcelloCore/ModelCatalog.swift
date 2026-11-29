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
    public let mobileStripActivationHeapMiB: Int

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
        activationHeapMiB: Int,
        mobileStripActivationHeapMiB: Int? = nil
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
        self.mobileStripActivationHeapMiB = mobileStripActivationHeapMiB ?? activationHeapMiB
    }

    public func effectiveActivationHeapMiB(prefersStrip512MiB: Bool) -> Int {
        prefersStrip512MiB ? mobileStripActivationHeapMiB : activationHeapMiB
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
            id: ComputeTier.studio.rawValue,
            tier: .studio,
            displayName: "Studio",
            summary: "All 50 blocks in SmoothQuant W8A8 (43.98 dB / 0.997 MS-SSIM vs. BF16; 512 MiB strip heap on 12 GB iOS, 768 MiB on 16 GB+ Macs and iPads). Default across all supported Apple10+ devices.",
            hostingRepo: hostingRepo,
            filename: "kandinsky-sr2-studio.upcello",
            approximateBytes: 4_204_118_016,
            sha256: "3540ab6a5a4cec18378ab08ed8103f7269172633f9063967d51d670dcec4edee",
            downloadURL: URL(string: "https://huggingface.co/PowerBeef02/Upcello-Models/resolve/main/kandinsky-sr2-studio.upcello")!,
            activationHeapMiB: 768,
            mobileStripActivationHeapMiB: 512
        ),
        ModelCatalogEntry(
            id: ComputeTier.reference.rawValue,
            tier: .reference,
            displayName: "Reference",
            summary: "Pre-baked lossless BF16 weights (48.15 dB / 0.999 MS-SSIM vs. BF16, 26 baked timesteps: x1, x2, x4). Optional archival download for 16 GB+ Macs and iPads.",
            hostingRepo: hostingRepo,
            filename: "kandinsky-sr2-reference.upcello",
            approximateBytes: 8_128_036_864,
            sha256: "fd9c87a57433bde5f2b1a76348f3ac6f80732a2b7c9409e98f87be655eb5f67e",
            downloadURL: URL(string: "https://huggingface.co/PowerBeef02/Upcello-Models/resolve/main/kandinsky-sr2-reference.upcello")!,
            activationHeapMiB: 768
        ),
    ]

    public static func entry(for tier: ComputeTier) -> ModelCatalogEntry {
        entries.first { $0.tier == tier } ?? entries[0]
    }

    public static func entry(id: String) -> ModelCatalogEntry? {
        let lower = id.lowercased()
        return entries.first {
            $0.id.lowercased() == lower || $0.tier.rawValue.lowercased() == lower || $0.displayName.lowercased() == lower
        }
    }
}
