import Foundation

public struct Metal4SmokeResult: Codable, Equatable, Sendable {
    public let succeeded: Bool
    public let w8a8BitExact: Bool
    public let w4a16UE8M0BitExact: Bool
    public let erfGeluExact: Bool
    public let w8a8MaxAbsError: Double
    public let w4a16MaxAbsError: Double
    public let w8a8BenchTOPS: Double
    public let w4a16BenchTFLOPS: Double
    public let w8a8GpuMilliseconds: Double
    public let w4a16GpuMilliseconds: Double
    public let errorMessage: String?

    public init(
        succeeded: Bool,
        w8a8BitExact: Bool,
        w4a16UE8M0BitExact: Bool,
        erfGeluExact: Bool,
        w8a8MaxAbsError: Double,
        w4a16MaxAbsError: Double,
        w8a8BenchTOPS: Double,
        w4a16BenchTFLOPS: Double,
        w8a8GpuMilliseconds: Double,
        w4a16GpuMilliseconds: Double,
        errorMessage: String?
    ) {
        self.succeeded = succeeded
        self.w8a8BitExact = w8a8BitExact
        self.w4a16UE8M0BitExact = w4a16UE8M0BitExact
        self.erfGeluExact = erfGeluExact
        self.w8a8MaxAbsError = w8a8MaxAbsError
        self.w4a16MaxAbsError = w4a16MaxAbsError
        self.w8a8BenchTOPS = w8a8BenchTOPS
        self.w4a16BenchTFLOPS = w4a16BenchTFLOPS
        self.w8a8GpuMilliseconds = w8a8GpuMilliseconds
        self.w4a16GpuMilliseconds = w4a16GpuMilliseconds
        self.errorMessage = errorMessage
    }
}
