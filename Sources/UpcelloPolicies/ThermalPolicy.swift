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

    public init(
        uiFlushIntervalMs: Int,
        interCommandBufferCooldownMs: Int,
        allowCommandBufferOverlap: Bool,
        shouldPauseAtTileBoundary: Bool,
        userBannerText: String?
    ) {
        self.uiFlushIntervalMs = uiFlushIntervalMs
        self.interCommandBufferCooldownMs = interCommandBufferCooldownMs
        self.allowCommandBufferOverlap = allowCommandBufferOverlap
        self.shouldPauseAtTileBoundary = shouldPauseAtTileBoundary
        self.userBannerText = userBannerText
    }
}

/// Persistent per-job state tracked by `AdaptiveThermalGovernor` across tile boundaries.
public struct ThermalGovernorState: Equatable, Sendable {
    public var emaBaselineTileMs: Double?
    public var hasHealthyBaseline: Bool
    public var consecutiveSeriousTiles: Int
    public var lastLatencyDriftRatio: Double
    public var observedTileCount: Int

    public init(
        emaBaselineTileMs: Double? = nil,
        hasHealthyBaseline: Bool = false,
        consecutiveSeriousTiles: Int = 0,
        lastLatencyDriftRatio: Double = 0.0,
        observedTileCount: Int = 0
    ) {
        self.emaBaselineTileMs = emaBaselineTileMs
        self.hasHealthyBaseline = hasHealthyBaseline
        self.consecutiveSeriousTiles = consecutiveSeriousTiles
        self.lastLatencyDriftRatio = lastLatencyDriftRatio
        self.observedTileCount = observedTileCount
    }
}

/// Adaptive EMA tile-latency-drift thermal governor (`R9`).
///
/// Avoids wasting wall-clock time on transient `.serious` spikes with steady GPU clocks (`0–250 ms`),
/// while escalating to meaningful thermal recovery windows (`500–1,500 ms`) when `.serious` persists
/// past `transientSeriousTileThreshold` (`3`) consecutive tiles or GPU tile latency degrades by more
/// than `driftEscalationThreshold` (`25%`) relative to the healthy EMA baseline.
/// Always preserves `.critical` immediate tile-boundary checkpoint pause and `allowCommandBufferOverlap`.
public struct AdaptiveThermalGovernor: Equatable, Sendable {
    public let emaAlpha: Double
    public let transientSeriousTileThreshold: Int
    public let driftEscalationThreshold: Double
    public private(set) var state: ThermalGovernorState

    public init(
        emaAlpha: Double = 0.25,
        transientSeriousTileThreshold: Int = 3,
        driftEscalationThreshold: Double = 0.25,
        initialState: ThermalGovernorState = ThermalGovernorState()
    ) {
        self.emaAlpha = min(max(emaAlpha, 0.05), 0.95)
        self.transientSeriousTileThreshold = max(1, transientSeriousTileThreshold)
        self.driftEscalationThreshold = max(0.05, driftEscalationThreshold)
        self.state = initialState
    }

    public mutating func reset() {
        state = ThermalGovernorState()
    }

    public mutating func evaluate(
        level: ThermalLevel,
        isLowPowerModeEnabled: Bool,
        tileDurationMs: Double? = nil
    ) -> ThermalGuidance {
        var driftRatio = state.lastLatencyDriftRatio
        if let ms = tileDurationMs, ms > 0, ms.isFinite {
            state.observedTileCount += 1
            if let base = state.emaBaselineTileMs, base > 0 {
                driftRatio = max(0.0, (ms - base) / base)
                // Update EMA baseline only while thermally healthy so DVFS throttling cannot mask drift.
                if level == .nominal || level == .fair {
                    state.emaBaselineTileMs = base * (1.0 - emaAlpha) + ms * emaAlpha
                    state.hasHealthyBaseline = true
                }
            } else {
                state.emaBaselineTileMs = ms
                if level == .nominal || level == .fair {
                    state.hasHealthyBaseline = true
                }
                driftRatio = 0.0
            }
            state.lastLatencyDriftRatio = driftRatio
        }

        switch level {
        case .nominal:
            state.consecutiveSeriousTiles = 0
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
            state.consecutiveSeriousTiles = 0
            return ThermalGuidance(
                uiFlushIntervalMs: 200,
                interCommandBufferCooldownMs: 0,
                allowCommandBufferOverlap: true,
                shouldPauseAtTileBoundary: false,
                userBannerText: nil
            )

        case .serious:
            state.consecutiveSeriousTiles += 1
            let isPersistent = state.consecutiveSeriousTiles > transientSeriousTileThreshold
            let hasSignificantDrift = driftRatio > driftEscalationThreshold
            let cooldownMs: Int
            let banner: String

            if isPersistent || hasSignificantDrift {
                let excessTiles = max(0, state.consecutiveSeriousTiles - transientSeriousTileThreshold)
                let streakPenalty = (excessTiles > 0) ? (excessTiles - 1) * 250 : 0
                let excessDrift = max(0.0, driftRatio - driftEscalationThreshold)
                let driftPenalty = Int((excessDrift * 2000.0).rounded())
                cooldownMs = min(1500, max(500, 500 + streakPenalty + driftPenalty))
                banner = "Device is warm — extending tile cooldown to keep thermals stable."
            } else {
                let baseStreakMs: Int
                if !state.hasHealthyBaseline {
                    // Job entered already warm with no prior nominal/fair baseline: mild 140 -> 190 -> 240 ms pacing.
                    baseStreakMs = min(250, 140 + max(0, state.consecutiveSeriousTiles - 1) * 50)
                } else {
                    // Transitioned from healthy nominal/fair baseline: 0 ms on first steady tile, then 80 -> 160 ms.
                    switch state.consecutiveSeriousTiles {
                    case 1: baseStreakMs = 0
                    case 2: baseStreakMs = 80
                    default: baseStreakMs = 160
                    }
                }
                let mildDriftMs: Int
                if driftRatio > 0.05 {
                    let denom = max(0.01, driftEscalationThreshold - 0.05)
                    let frac = min(1.0, (driftRatio - 0.05) / denom)
                    mildDriftMs = Int((frac * 90.0).rounded())
                } else {
                    mildDriftMs = 0
                }
                cooldownMs = min(250, max(0, baseStreakMs + mildDriftMs))
                banner = "Device is warm — pacing tiles to stay cool."
            }

            return ThermalGuidance(
                uiFlushIntervalMs: 250,
                interCommandBufferCooldownMs: cooldownMs,
                allowCommandBufferOverlap: false,
                shouldPauseAtTileBoundary: false,
                userBannerText: banner
            )

        case .critical:
            state.consecutiveSeriousTiles += 1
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

public enum ThermalPolicy {
    public static func guidance(
        level: ThermalLevel,
        isLowPowerModeEnabled: Bool
    ) -> ThermalGuidance {
        var governor = AdaptiveThermalGovernor()
        return governor.evaluate(
            level: level,
            isLowPowerModeEnabled: isLowPowerModeEnabled,
            tileDurationMs: nil
        )
    }

    public static func adaptiveGuidance(
        level: ThermalLevel,
        isLowPowerModeEnabled: Bool,
        tileDurationMs: Double?,
        state: inout ThermalGovernorState
    ) -> ThermalGuidance {
        var governor = AdaptiveThermalGovernor(initialState: state)
        let guidance = governor.evaluate(
            level: level,
            isLowPowerModeEnabled: isLowPowerModeEnabled,
            tileDurationMs: tileDurationMs
        )
        state = governor.state
        return guidance
    }
}
