import Foundation

public enum ThermalLevel: String, Codable, Sendable {
    case nominal
    case fair
    case serious
    case critical

    public init(systemState: ProcessInfo.ThermalState) {
        switch systemState {
        case .nominal: self = .nominal
        case .fair: self = .fair
        case .serious: self = .serious
        case .critical: self = .critical
        @unknown default: self = .fair
        }
    }
}

public struct ThermalGuidance: Equatable, Sendable {
    public let uiFlushIntervalMs: Int
    public let interCommandBufferCooldownMs: Int
    public let allowCommandBufferOverlap: Bool
    public let shouldPauseAtTileBoundary: Bool
    public let userBannerText: String?
}

public enum ThermalPolicy {
    public static func guidance(
        level: ThermalLevel,
        isLowPowerModeEnabled: Bool
    ) -> ThermalGuidance {
        switch level {
        case .nominal:
            return ThermalGuidance(
                uiFlushIntervalMs: isLowPowerModeEnabled ? 150 : 100,
                interCommandBufferCooldownMs: 0,
                allowCommandBufferOverlap: !isLowPowerModeEnabled,
                shouldPauseAtTileBoundary: false,
                userBannerText: isLowPowerModeEnabled
                    ? "Low Power Mode is on — upscaling may take longer."
                    : nil
            )
        case .fair:
            return ThermalGuidance(
                uiFlushIntervalMs: 200,
                interCommandBufferCooldownMs: 0,
                allowCommandBufferOverlap: true,
                shouldPauseAtTileBoundary: false,
                userBannerText: nil
            )
        case .serious:
            return ThermalGuidance(
                uiFlushIntervalMs: 250,
                interCommandBufferCooldownMs: 140,
                allowCommandBufferOverlap: false,
                shouldPauseAtTileBoundary: false,
                userBannerText: "Device is warm — pacing tiles to stay cool."
            )
        case .critical:
            return ThermalGuidance(
                uiFlushIntervalMs: 300,
                interCommandBufferCooldownMs: 500,
                allowCommandBufferOverlap: false,
                shouldPauseAtTileBoundary: true,
                userBannerText: "Paused to cool down. Completed tiles are saved and ready to resume."
            )
        }
    }
}
