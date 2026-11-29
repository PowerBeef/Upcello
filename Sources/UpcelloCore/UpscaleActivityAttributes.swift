#if os(iOS) && canImport(ActivityKit)
import ActivityKit
import Foundation

/// Live Activity attributes shared between `UpcelloiOS` and `UpcelloWidgets` for Lock Screen
/// and Dynamic Island progress during multi-tile Metal 4.1 upscaling.
public struct UpcelloUpscaleActivityAttributes: ActivityAttributes, Sendable {
    public struct ContentState: Codable, Hashable, Sendable {
        public let completedTiles: Int
        public let totalTiles: Int
        public let phase: String // "upscaling" | "paused_thermal" | "saving" | "completed"
        public let estimatedSecondsRemaining: Int?
        public let thermalStatus: String?

        public var fractionCompleted: Double {
            guard totalTiles > 0 else { return 0 }
            return min(1.0, max(0.0, Double(completedTiles) / Double(totalTiles)))
        }

        public init(
            completedTiles: Int,
            totalTiles: Int,
            phase: String,
            estimatedSecondsRemaining: Int? = nil,
            thermalStatus: String? = nil
        ) {
            self.completedTiles = completedTiles
            self.totalTiles = totalTiles
            self.phase = phase
            self.estimatedSecondsRemaining = estimatedSecondsRemaining
            self.thermalStatus = thermalStatus
        }
    }

    public let jobID: String
    public let filename: String
    public let outputDimensions: String
    public let scaleLabel: String
    public let creativityStop: Int

    public init(
        jobID: String,
        filename: String,
        outputDimensions: String,
        scaleLabel: String,
        creativityStop: Int
    ) {
        self.jobID = jobID
        self.filename = filename
        self.outputDimensions = outputDimensions
        self.scaleLabel = scaleLabel
        self.creativityStop = creativityStop
    }
}
#endif
