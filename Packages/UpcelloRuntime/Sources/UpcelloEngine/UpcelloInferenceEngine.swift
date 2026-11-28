import CUpcelloMetal4
import Foundation
import UpcelloKernels

public actor UpcelloInferenceEngine {
    public static let shared = UpcelloInferenceEngine()

    public init() {}

    public func probeHardware() -> HardwareProfile {
        HardwareProfile.current()
    }

    public func runMetal4SmokeCheck(runBenchmarks: Bool = false) throws -> Metal4SmokeResult {
        let source = try UpcelloKernelLibrary.loadSmokeShaderSource()
        let raw = source.withCString { cstr in
            upcello_run_metal4_smoke(cstr, runBenchmarks)
        }
        let err: String? = withUnsafePointer(to: raw.errorMessage) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: 512) { cstr in
                let text = String(cString: cstr)
                return text.isEmpty ? nil : text
            }
        }
        return Metal4SmokeResult(
            succeeded: raw.succeeded,
            w8a8BitExact: raw.w8a8BitExact,
            w4a16UE8M0BitExact: raw.w4a16UE8M0BitExact,
            erfGeluExact: raw.erfGeluExact,
            w8a8MaxAbsError: raw.w8a8MaxAbsError,
            w4a16MaxAbsError: raw.w4a16MaxAbsError,
            w8a8BenchTOPS: raw.w8a8BenchTOPS,
            w4a16BenchTFLOPS: raw.w4a16BenchTFLOPS,
            w8a8GpuMilliseconds: raw.w8a8GpuMilliseconds,
            w4a16GpuMilliseconds: raw.w4a16GpuMilliseconds,
            errorMessage: err
        )
    }
}
