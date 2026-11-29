import Foundation

public enum ColorManagementMode: String, Codable, Equatable, Sendable, CaseIterable {
    /// Preserves source RGB ICC profile (Display P3, Adobe RGB, sRGB) end-to-end.
    case wideGamutPreserve
    /// Normalizes input and output strictly to sRGB IEC61966-2.1 (upstream reference parity).
    case sRGBReference
}

public struct MetadataExportPolicy: Codable, Equatable, Sendable {
    public static let iptcCompositeTrainedAlgorithmicMediaURI =
        "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia"

    public let stripGPS: Bool
    public let includeIPTCDigitalSourceType: Bool
    public let colorManagement: ColorManagementMode

    public static let `default` = MetadataExportPolicy(
        stripGPS: false,
        includeIPTCDigitalSourceType: true,
        colorManagement: .wideGamutPreserve
    )

    public init(
        stripGPS: Bool = false,
        includeIPTCDigitalSourceType: Bool = true,
        colorManagement: ColorManagementMode = .wideGamutPreserve
    ) {
        self.stripGPS = stripGPS
        self.includeIPTCDigitalSourceType = includeIPTCDigitalSourceType
        self.colorManagement = colorManagement
    }
}
