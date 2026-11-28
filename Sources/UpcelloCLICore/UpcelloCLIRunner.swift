import Foundation
import UpcelloCore
import UpcelloDesktopCore
import UpcelloEngine
import UpcelloPolicies

public struct CLIDoctorPayload: Codable, Sendable {
    public let version: String
    public let deviceName: String
    public let supportsApple10: Bool
    public let supportsApple11: Bool
    public let supportsMetal4: Bool
    public let physicalMemoryGiB: Double
    public let eligible: Bool
    public let defaultTierID: String?
    public let unsupportedReason: String?
    public let leaseDirectory: String
}

public struct CLIEnvelope<T: Codable & Sendable>: Codable, Sendable {
    public let schemaVersion: Int
    public let ok: Bool
    public let command: String
    public let result: T?
    public let error: String?

    public init(schemaVersion: Int = 1, ok: Bool, command: String, result: T?, error: String? = nil) {
        self.schemaVersion = schemaVersion
        self.ok = ok
        self.command = command
        self.result = result
        self.error = error
    }
}

public enum UpcelloCLIRunner {
    public static let productVersion = "0.1.0-m0"

    public static func doctorPayload(hardware: HardwareProfile = HardwareProfile.current()) -> CLIDoctorPayload {
        let eligibility = DeviceProfilePolicy.evaluate(
            DeviceCapabilitiesSnapshot(
                platform: .macOS,
                deviceName: hardware.deviceName,
                supportsApple10: hardware.supportsApple10,
                supportsMetal4: hardware.supportsMetal4,
                physicalMemoryBytes: hardware.physicalMemoryBytes
            )
        )
        let defaultTier: String?
        let reason: String?
        switch eligibility {
        case .supported(let tierID):
            defaultTier = tierID
            reason = nil
        case .unsupported(let message):
            defaultTier = nil
            reason = message
        }
        return CLIDoctorPayload(
            version: productVersion,
            deviceName: hardware.deviceName,
            supportsApple10: hardware.supportsApple10,
            supportsApple11: hardware.supportsApple11,
            supportsMetal4: hardware.supportsMetal4,
            physicalMemoryGiB: (hardware.physicalMemoryGiB * 100).rounded() / 100,
            eligible: eligibility.isSupported,
            defaultTierID: defaultTier,
            unsupportedReason: reason,
            leaseDirectory: EngineHostLeaseDescriptor.defaultLeaseDirectory().path
        )
    }

    public static func run(arguments: [String]) async -> Int32 {
        let args = Array(arguments.dropFirst())
        guard let command = args.first else {
            printUsage()
            return 0
        }

        let wantJSON = args.contains("--json")
        switch command {
        case "--version", "-v", "version":
            if wantJSON {
                emitJSON(CLIEnvelope(ok: true, command: "version", result: ["version": productVersion]))
            } else {
                print("upcello \(productVersion)")
            }
            return 0

        case "doctor":
            let payload = doctorPayload()
            if wantJSON {
                emitJSON(CLIEnvelope(ok: payload.eligible, command: "doctor", result: payload, error: payload.unsupportedReason))
            } else {
                print("Upcello \(payload.version) · \(payload.deviceName)")
                let ramText = payload.physicalMemoryGiB.formatted(.number.precision(.fractionLength(1)))
                print("Apple10: \(payload.supportsApple10) · Apple11: \(payload.supportsApple11) · Metal 4: \(payload.supportsMetal4) · RAM: \(ramText) GiB")
                if let tier = payload.defaultTierID {
                    print("Status: Ready (default tier: \(tier))")
                } else if let err = payload.unsupportedReason {
                    print("Status: Unsupported (\(err))")
                }
            }
            return payload.eligible ? 0 : 69

        case "smoke":
            let runBench = args.contains("--bench")
            do {
                let report = try await UpcelloInferenceEngine.shared.runMetal4SmokeCheck(runBenchmarks: runBench)
                if wantJSON {
                    emitJSON(CLIEnvelope(ok: report.succeeded, command: "smoke", result: report, error: report.errorMessage))
                } else {
                    print("Metal 4.1 Smoke: \(report.succeeded ? "PASS" : "FAIL")")
                    print("  W8A8 bit-exact: \(report.w8a8BitExact) (maxErr=\(report.w8a8MaxAbsError))")
                    print("  W4A16-BF16(UE8M0 blk-32) bit-exact: \(report.w4a16UE8M0BitExact) (maxErr=\(report.w4a16MaxAbsError))")
                    print("  Exact erf GELU: \(report.erfGeluExact)")
                    if runBench {
                        let w8Ms = report.w8a8GpuMilliseconds.formatted(.number.precision(.fractionLength(2)))
                        let w8Tops = report.w8a8BenchTOPS.formatted(.number.precision(.fractionLength(2)))
                        let w4Ms = report.w4a16GpuMilliseconds.formatted(.number.precision(.fractionLength(2)))
                        let w4Tflops = report.w4a16BenchTFLOPS.formatted(.number.precision(.fractionLength(2)))
                        print("  Bench [4096x2560x2560] W8A8:  \(w8Ms) ms (\(w8Tops) TOPS)")
                        print("  Bench [4096x2560x2560] W4A16: \(w4Ms) ms (\(w4Tflops) TFLOPS)")
                    }
                    if let err = report.errorMessage {
                        print("  Error: \(err)")
                    }
                }
                return report.succeeded ? 0 : 1
            } catch {
                if wantJSON {
                    emitJSON(CLIEnvelope<Metal4SmokeResult>(ok: false, command: "smoke", result: nil, error: error.localizedDescription))
                } else {
                    writeStderr("upcello smoke error: \(error.localizedDescription)\n")
                }
                return 1
            }

        case "verify-upcm":
            guard args.count >= 2 else {
                writeStderr("Usage: upcello verify-upcm <file.upcello> [--w8 <tensor>] [--w4 <tensor>] [--json]\n")
                return 2
            }
            let fileURL = URL(fileURLWithPath: args[1])
            func flagValue(_ name: String) -> String? {
                guard let idx = args.firstIndex(of: name), idx + 1 < args.count else { return nil }
                return args[idx + 1]
            }
            do {
                let container = try UPCMModelContainer.inspect(at: fileURL)
                let w8 = flagValue("--w8")
                let w4 = flagValue("--w4")
                if w8 != nil || w4 != nil {
                    let report = try UPCMModelContainer.verifyGPURoundtrip(
                        fileURL: fileURL,
                        w8a8TensorName: w8,
                        w4a16TensorName: w4
                    )
                    if wantJSON {
                        emitJSON(CLIEnvelope(ok: report.succeeded, command: "verify-upcm", result: report, error: report.errorMessage))
                    } else {
                        print("UPCM v1 GPU Roundtrip: \(report.succeeded ? "PASS" : "FAIL")")
                        print("  Catalog: \(container.manifest.catalogID) · \(container.manifest.tensors.count) tensors · \(container.manifest.slabs.count) slabs")
                        print("  W8A8 zero-copy mmap: \(report.w8a8Passed) (maxErr=\(report.w8a8MaxAbsError))")
                        print("  W4A16(UE8M0) zero-copy mmap: \(report.w4a16Passed) (maxErr=\(report.w4a16MaxAbsError))")
                        if let err = report.errorMessage { print("  Error: \(err)") }
                    }
                    return report.succeeded ? 0 : 1
                } else {
                    if wantJSON {
                        emitJSON(CLIEnvelope(ok: true, command: "verify-upcm", result: container.manifest))
                    } else {
                        print("UPCM v1 Header & Alignment: PASS")
                        print("  Catalog: \(container.manifest.catalogID) · \(container.totalFileBytes) bytes · \(container.manifest.tensors.count) tensors · \(container.manifest.slabs.count) slabs")
                    }
                    return 0
                }
            } catch {
                if wantJSON {
                    emitJSON(CLIEnvelope<UPCMRoundtripReport>(ok: false, command: "verify-upcm", result: nil, error: error.localizedDescription))
                } else {
                    writeStderr("upcello verify-upcm error: \(error.localizedDescription)\n")
                }
                return 1
            }

        case "--help", "-h", "help":
            printUsage()
            return 0

        default:
            writeStderr("Unknown command '\(command)'. Run 'upcello --help' for usage.\n")
            return 2
        }
    }

    private static func writeStderr(_ message: String) {
        if let data = message.data(using: .utf8) {
            try? FileHandle.standardError.write(contentsOf: data)
        }
    }

    private static func printUsage() {
        print("""
        upcello \(productVersion) — local AI image super-resolution for Apple Silicon (Metal 4.1)

        Commands:
          doctor [--json]                              Verify Apple10 + Metal 4.1 hardware floor and memory tier
          smoke [--bench] [--json]                     Compile and run live MSL 4.1 W8A8 & W4A16(UE8M0) GPU checks
          verify-upcm <file> [--w8 T] [--w4 T] [--json] Verify UPCM v1 container & zero-copy GPU matmul parity
          version [--json]                             Print CLI version
        """)
    }

    private static func emitJSON<T: Encodable>(_ value: T) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(value), let text = String(data: data, encoding: .utf8) {
            print(text)
        }
    }
}
