import Foundation

public struct DownloadAdmissionRequest: Codable, Equatable, Sendable {
    public let modelID: String
    public let downloadBytes: UInt64
    public let cacheHeadroomBytes: UInt64
    public let safetyMarginBytes: UInt64
    public let availableVolumeBytes: UInt64
    public let isExpensiveNetwork: Bool
    public let isConstrainedNetwork: Bool
    public let userConfirmedExpensiveNetwork: Bool

    public static let defaultCacheHeadroomBytes: UInt64 = 64 * 1_048_576   // 64 MiB for MTL4Archive + temp
    public static let defaultSafetyMarginBytes: UInt64 = 500 * 1_000_000  // 500 MB per Guideline 4.2.3(ii)
    public static let cellularConsentThresholdBytes: UInt64 = 200 * 1_000_000 // 200 MB

    public var totalRequiredBytes: UInt64 {
        let (sum1, overflow1) = downloadBytes.addingReportingOverflow(cacheHeadroomBytes)
        if overflow1 { return .max }
        let (sum2, overflow2) = sum1.addingReportingOverflow(safetyMarginBytes)
        return overflow2 ? .max : sum2
    }

    public init(
        modelID: String,
        downloadBytes: UInt64,
        cacheHeadroomBytes: UInt64 = defaultCacheHeadroomBytes,
        safetyMarginBytes: UInt64 = defaultSafetyMarginBytes,
        availableVolumeBytes: UInt64,
        isExpensiveNetwork: Bool = false,
        isConstrainedNetwork: Bool = false,
        userConfirmedExpensiveNetwork: Bool = false
    ) {
        self.modelID = modelID
        self.downloadBytes = downloadBytes
        self.cacheHeadroomBytes = cacheHeadroomBytes
        self.safetyMarginBytes = safetyMarginBytes
        self.availableVolumeBytes = availableVolumeBytes
        self.isExpensiveNetwork = isExpensiveNetwork
        self.isConstrainedNetwork = isConstrainedNetwork
        self.userConfirmedExpensiveNetwork = userConfirmedExpensiveNetwork
    }
}

public enum DownloadAdmissionDecision: Codable, Equatable, Sendable {
    case admitted
    case insufficientStorage(requiredBytes: UInt64, availableBytes: UInt64, shortfallBytes: UInt64)
    case blockedLowDataMode
    case requiresExpensiveNetworkConsent(downloadBytes: UInt64)

    public var isAdmitted: Bool {
        if case .admitted = self { return true }
        return false
    }
}

public enum DownloadAdmissionPolicy {
    public static func evaluate(_ request: DownloadAdmissionRequest) -> DownloadAdmissionDecision {
        let required = request.totalRequiredBytes
        if request.availableVolumeBytes < required {
            return .insufficientStorage(
                requiredBytes: required,
                availableBytes: request.availableVolumeBytes,
                shortfallBytes: required - request.availableVolumeBytes
            )
        }
        if request.isConstrainedNetwork && !request.userConfirmedExpensiveNetwork {
            return .blockedLowDataMode
        }
        if request.isExpensiveNetwork
            && request.downloadBytes >= DownloadAdmissionRequest.cellularConsentThresholdBytes
            && !request.userConfirmedExpensiveNetwork {
            return .requiresExpensiveNetworkConsent(downloadBytes: request.downloadBytes)
        }
        return .admitted
    }
}
