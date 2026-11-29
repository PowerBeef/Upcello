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
    public static let productVersion = "0.1.0"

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
                        print("  W4 zero-copy mmap: \(report.w4a16Passed) (maxErr=\(report.w4a16MaxAbsError))")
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

        case "bench-dit":
            guard args.count >= 2 else {
                writeStderr("Usage: upcello bench-dit <model.upcello> [--z-lq <f32>] [--out-dir <dir>] [--t <float>] [--tidx <int>] [--diag] [--json]\n")
                return 2
            }
            let modelURL = URL(fileURLWithPath: args[1])
            func flagVal(_ name: String) -> String? {
                guard let idx = args.firstIndex(of: name), idx + 1 < args.count else { return nil }
                return args[idx + 1]
            }
            let zLqPath = flagVal("--z-lq")
            let outDirPath = flagVal("--out-dir")
            let timestep = flagVal("--t").flatMap(Float.init) ?? 0.244
            let tIdx = flagVal("--tidx").flatMap(UInt32.init) ?? 19
            let captureDiag = args.contains("--diag")

            struct DiTBenchPayload: Codable, Sendable {
                let tierID: UInt32
                let numBlocks: UInt32
                let heapMiB: UInt64
                let ditGpuMilliseconds: Double
                let predAbsMean: Float
                let zHrAbsMean: Float
            }

            do {
                let zLq: [Float]
                if let zLqPath {
                    zLq = try UpcelloTensorIO.readFloat32File(at: URL(fileURLWithPath: zLqPath))
                } else {
                    zLq = [Float](repeating: 0.05, count: 16 * 128 * 128)
                }
                let engine = UpcelloInferenceEngine()
                try await engine.loadModel(at: modelURL)
                let out = try await engine.runDiTTile(
                    zLqNCHW: zLq,
                    timestep: timestep,
                    bakedTimestepIndex: tIdx,
                    captureDiagnostics: captureDiag
                )
                if let outDirPath {
                    let dirURL = URL(fileURLWithPath: outDirPath, isDirectory: true)
                    try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
                    try UpcelloTensorIO.writeFloat32File(out.predNCHW, to: dirURL.appendingPathComponent("metal_pred.f32"))
                    try UpcelloTensorIO.writeFloat32File(out.zHrNCHW, to: dirURL.appendingPathComponent("metal_z_hr.f32"))
                    if let d0 = out.diagPatchOut {
                        try UpcelloTensorIO.writeFloat32File(d0, to: dirURL.appendingPathComponent("metal_patch_out.f32"))
                    }
                    if let d1 = out.diagBlk0Out {
                        try UpcelloTensorIO.writeFloat32File(d1, to: dirURL.appendingPathComponent("metal_blk_0_out.f32"))
                    }
                    if let d2 = out.diagBlk25Out {
                        try UpcelloTensorIO.writeFloat32File(d2, to: dirURL.appendingPathComponent("metal_blk_25_out.f32"))
                    }
                    if let d3 = out.diagBlk49Out {
                        try UpcelloTensorIO.writeFloat32File(d3, to: dirURL.appendingPathComponent("metal_blk_49_out.f32"))
                    }
                }
                let predMean = out.predNCHW.reduce(Float(0)) { $0 + abs($1) } / Float(out.predNCHW.count)
                let zHrMean = out.zHrNCHW.reduce(Float(0)) { $0 + abs($1) } / Float(out.zHrNCHW.count)
                let payload = DiTBenchPayload(
                    tierID: out.tierID,
                    numBlocks: out.numBlocks,
                    heapMiB: out.heapSizeBytes / (1024 * 1024),
                    ditGpuMilliseconds: out.ditGpuMilliseconds,
                    predAbsMean: predMean,
                    zHrAbsMean: zHrMean
                )
                if wantJSON {
                    emitJSON(CLIEnvelope(ok: true, command: "bench-dit", result: payload))
                } else {
                    let ms = out.ditGpuMilliseconds.formatted(.number.precision(.fractionLength(2)))
                    print("Metal 4.1 50-Block DiT: PASS")
                    print("  Tier: \(out.tierID) · Blocks: \(out.numBlocks) · Heap: \(payload.heapMiB) MiB")
                    print("  GPU Time: \(ms) ms · |pred| mean=\(predMean) · |z_hr| mean=\(zHrMean)")
                }
                return 0
            } catch {
                if wantJSON {
                    emitJSON(CLIEnvelope<DiTBenchPayload>(ok: false, command: "bench-dit", result: nil, error: error.localizedDescription))
                } else {
                    writeStderr("upcello bench-dit error: \(error.localizedDescription)\n")
                }
                return 1
            }

        case "bench-vae":
            guard args.count >= 2 else {
                writeStderr("Usage: upcello bench-vae <model.upcello> [--rgb-in <f32>] [--z-hr <f32>] [--out-dir <dir>] [--strip-512] [--diag] [--json]\n")
                return 2
            }
            let modelURL = URL(fileURLWithPath: args[1])
            func vFlag(_ name: String) -> String? {
                guard let idx = args.firstIndex(of: name), idx + 1 < args.count else { return nil }
                return args[idx + 1]
            }
            let rgbInPath = vFlag("--rgb-in")
            let zHrPath = vFlag("--z-hr")
            let outDirPath = vFlag("--out-dir")
            let forceStrip = args.contains("--strip-512")
            let captureDiag = args.contains("--diag")

            struct VAEBenchPayload: Codable, Sendable {
                let heapMiB: UInt64
                let strip512Mode: Bool
                let encodeGpuMilliseconds: Double?
                let decodeGpuMilliseconds: Double?
            }

            do {
                let engine = UpcelloInferenceEngine()
                try await engine.loadModel(at: modelURL)
                var encMs: Double?
                var decMs: Double?
                var heapBytes: UInt64 = 0

                let dirURL = outDirPath.map { URL(fileURLWithPath: $0, isDirectory: true) }
                if let dirURL {
                    try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
                }

                if let rgbInPath {
                    let rgbIn = try UpcelloTensorIO.readFloat32File(at: URL(fileURLWithPath: rgbInPath))
                    let encOut = try await engine.runVAEEncodeTile(rgbInNCHW: rgbIn, forceStrip512MiB: forceStrip, captureMidAttn: captureDiag)
                    encMs = encOut.vaeEncGpuMilliseconds
                    heapBytes = encOut.heapSizeBytes
                    if let dirURL {
                        try UpcelloTensorIO.writeFloat32File(encOut.zLqNCHW, to: dirURL.appendingPathComponent("metal_z_lq.f32"))
                        if let mid = encOut.diagMidAttnNCHW {
                            try UpcelloTensorIO.writeFloat32File(mid, to: dirURL.appendingPathComponent("metal_vae_enc_mid_attn.f32"))
                        }
                    }
                }
                if let zHrPath {
                    let zHr = try UpcelloTensorIO.readFloat32File(at: URL(fileURLWithPath: zHrPath))
                    let decOut = try await engine.runVAEDecodeTile(zHrInNCHW: zHr, forceStrip512MiB: forceStrip, captureMidAttn: captureDiag)
                    decMs = decOut.vaeDecGpuMilliseconds
                    heapBytes = decOut.heapSizeBytes
                    if let dirURL {
                        try UpcelloTensorIO.writeFloat32File(decOut.rgbNCHW, to: dirURL.appendingPathComponent("metal_tile_rgb.f32"))
                        if let mid = decOut.diagMidAttnNCHW {
                            try UpcelloTensorIO.writeFloat32File(mid, to: dirURL.appendingPathComponent("metal_vae_dec_mid_attn.f32"))
                        }
                    }
                }
                let payload = VAEBenchPayload(
                    heapMiB: heapBytes / (1024 * 1024),
                    strip512Mode: forceStrip || heapBytes <= 512 * 1024 * 1024,
                    encodeGpuMilliseconds: encMs,
                    decodeGpuMilliseconds: decMs
                )
                if wantJSON {
                    emitJSON(CLIEnvelope(ok: true, command: "bench-vae", result: payload))
                } else {
                    print("Metal 4.1 FLUX.1 VAE: PASS (Heap: \(payload.heapMiB) MiB · Strip512: \(payload.strip512Mode))")
                    if let encMs { print("  Encoder GPU: \(encMs.formatted(.number.precision(.fractionLength(2)))) ms") }
                    if let decMs { print("  Decoder GPU: \(decMs.formatted(.number.precision(.fractionLength(2)))) ms") }
                }
                return 0
            } catch {
                if wantJSON {
                    emitJSON(CLIEnvelope<VAEBenchPayload>(ok: false, command: "bench-vae", result: nil, error: error.localizedDescription))
                } else {
                    writeStderr("upcello bench-vae error: \(error.localizedDescription)\n")
                }
                return 1
            }

        case "bench-tile":
            guard args.count >= 2 else {
                writeStderr("Usage: upcello bench-tile <model.upcello> --rgb-in <f32> [--out-rgb <f32>] [--t <float>] [--tidx <int>] [--strip-512] [--json]\n")
                return 2
            }
            let modelURL = URL(fileURLWithPath: args[1])
            func tFlag(_ name: String) -> String? {
                guard let idx = args.firstIndex(of: name), idx + 1 < args.count else { return nil }
                return args[idx + 1]
            }
            guard let rgbInPath = tFlag("--rgb-in") else {
                writeStderr("Missing --rgb-in <f32>\n")
                return 2
            }
            let outRgbPath = tFlag("--out-rgb")
            let timestep = tFlag("--t").flatMap(Float.init) ?? 0.244
            let tIdx = tFlag("--tidx").flatMap(UInt32.init) ?? 19
            let forceStrip = args.contains("--strip-512")

            struct TileBenchPayload: Codable, Sendable {
                let tierID: UInt32
                let heapMiB: UInt64
                let vaeEncMs: Double
                let ditMs: Double
                let vaeDecMs: Double
                let totalMs: Double
            }

            do {
                let rgbIn = try UpcelloTensorIO.readFloat32File(at: URL(fileURLWithPath: rgbInPath))
                let engine = UpcelloInferenceEngine()
                try await engine.loadModel(at: modelURL)
                let out = try await engine.runFullTile(
                    rgbInNCHW: rgbIn,
                    timestep: timestep,
                    bakedTimestepIndex: tIdx,
                    forceStrip512MiB: forceStrip
                )
                if let outRgbPath {
                    let outURL = URL(fileURLWithPath: outRgbPath)
                    try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try UpcelloTensorIO.writeFloat32File(out.rgbNCHW, to: outURL)
                }
                let payload = TileBenchPayload(
                    tierID: out.tierID,
                    heapMiB: out.heapSizeBytes / (1024 * 1024),
                    vaeEncMs: out.vaeEncGpuMilliseconds,
                    ditMs: out.ditGpuMilliseconds,
                    vaeDecMs: out.vaeDecGpuMilliseconds,
                    totalMs: out.totalGpuMilliseconds
                )
                if wantJSON {
                    emitJSON(CLIEnvelope(ok: true, command: "bench-tile", result: payload))
                } else {
                    print("Metal 4.1 End-to-End 1024x1024 Tile: PASS")
                    print("  Tier: \(out.tierID) · Heap: \(payload.heapMiB) MiB")
                    print("  VAE Enc: \(out.vaeEncGpuMilliseconds.formatted(.number.precision(.fractionLength(2)))) ms · DiT (50 blks): \(out.ditGpuMilliseconds.formatted(.number.precision(.fractionLength(2)))) ms · VAE Dec: \(out.vaeDecGpuMilliseconds.formatted(.number.precision(.fractionLength(2)))) ms · Total: \(out.totalGpuMilliseconds.formatted(.number.precision(.fractionLength(2)))) ms")
                }
                return 0
            } catch {
                if wantJSON {
                    emitJSON(CLIEnvelope<TileBenchPayload>(ok: false, command: "bench-tile", result: nil, error: error.localizedDescription))
                } else {
                    writeStderr("upcello bench-tile error: \(error.localizedDescription)\n")
                }
                return 1
            }

        case "upscale":
            guard args.count >= 2 else {
                writeStderr("Usage: upcello upscale <input-image> -o <output-image> --model <path.upcello> [--scale 1|2|4] [--creativity 0..8] [--bit-depth 8|16] [--format png|jpeg|heic|tiff] [--strip-512] [--json]\n")
                return 2
            }
            let inputURL = URL(fileURLWithPath: args[1])
            func uFlag(_ names: String...) -> String? {
                for name in names {
                    if let idx = args.firstIndex(of: name), idx + 1 < args.count {
                        return args[idx + 1]
                    }
                }
                return nil
            }
            guard let outputPath = uFlag("-o", "--output") else {
                writeStderr("Missing required output path: -o <output-image>\n")
                return 2
            }
            guard let modelPath = uFlag("--model", "-m") else {
                writeStderr("Missing required model path: --model <path.upcello>\n")
                return 2
            }
            let scaleInt = uFlag("--scale", "-s").flatMap(Int.init) ?? 4
            guard let scale = UpscaleFactor(rawValue: scaleInt) else {
                writeStderr("Invalid --scale '\(scaleInt)'. Supported values: 1, 2, 4.\n")
                return 2
            }
            let creativityInt = uFlag("--creativity", "-c").flatMap(Int.init) ?? 4
            let creativity = CreativityLevel(clamping: creativityInt)
            let bitDepth = uFlag("--bit-depth").flatMap(Int.init)
            let format = uFlag("--format").flatMap { UpcelloImageFormat(rawValue: $0.lowercased()) }
            let forceStrip = args.contains("--strip-512")

            do {
                let engine = UpcelloInferenceEngine()
                let quietJSON = wantJSON
                let summary = try await UpcelloImagePipeline.upscaleFile(
                    inputURL: inputURL,
                    outputURL: URL(fileURLWithPath: outputPath),
                    modelURL: URL(fileURLWithPath: modelPath),
                    scale: scale,
                    creativity: creativity,
                    requestedBitDepth: bitDepth,
                    requestedFormat: format,
                    forceStrip512MiB: forceStrip,
                    engine: engine,
                    onTileProgress: { completed, total, tileMs in
                        if !quietJSON {
                            let pct = Int((Double(completed) / Double(max(1, total)) * 100.0).rounded())
                            let line = "  [Tile \(completed)/\(total) · \(pct)%] \(tileMs.formatted(.number.precision(.fractionLength(1)))) ms GPU\n"
                            if let data = line.data(using: .utf8) {
                                try? FileHandle.standardError.write(contentsOf: data)
                            }
                        }
                    }
                )
                if wantJSON {
                    emitJSON(CLIEnvelope(ok: true, command: "upscale", result: summary))
                } else {
                    print("Upcello Upscale: PASS")
                    print("  \(summary.inputWidth)x\(summary.inputHeight) -> \(summary.outputWidth)x\(summary.outputHeight) (x\(summary.scale), creativity \(summary.creativity) \(summary.creativityLabel), \(summary.format.uppercased()) \(summary.bitDepth)-bit)")
                    print("  Tiles: \(summary.totalTiles) (\(summary.tileColumns)x\(summary.tileRows)) · Heap: \(summary.heapMiB) MiB · Ring: \(summary.ringBufferMiB.formatted(.number.precision(.fractionLength(1)))) MiB · PSO Cache: \(summary.psoArchiveHit ? "HIT" : "MISS") (\(summary.psoCompileMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms)")
                    print("  GPU: \(summary.totalGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms (Enc \(summary.vaeEncGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) + DiT \(summary.ditGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) + Dec \(summary.vaeDecGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) + Tile \(summary.tilingGpuMilliseconds.formatted(.number.precision(.fractionLength(1))))) · Wall: \(summary.totalWallMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms")
                    print("  Saved: \(summary.outputPath)")
                }
                return 0
            } catch {
                if wantJSON {
                    emitJSON(CLIEnvelope<UpcelloFileUpscaleSummary>(ok: false, command: "upscale", result: nil, error: error.localizedDescription))
                } else {
                    writeStderr("upcello upscale error: \(error.localizedDescription)\n")
                }
                return 1
            }

        case "bench":
            guard args.count >= 2 else {
                writeStderr("Usage: upcello bench <model.upcello> [--runs N] [--strip-512] [--no-pso-cache] [--json]\n")
                return 2
            }
            let modelURL = URL(fileURLWithPath: args[1])
            func bFlag(_ name: String) -> String? {
                guard let idx = args.firstIndex(of: name), idx + 1 < args.count else { return nil }
                return args[idx + 1]
            }
            let runs = max(1, bFlag("--runs").flatMap(Int.init) ?? 2)
            let forceStrip = args.contains("--strip-512")
            let useCache = !args.contains("--no-pso-cache")

            struct BenchPayload: Codable, Sendable {
                let modelPath: String
                let deviceName: String
                let tierID: UInt32
                let heapMiB: UInt64
                let strip512Mode: Bool
                let psoArchiveHit: Bool
                let psoCompileMilliseconds: Double
                let totalInitMilliseconds: Double
                let runs: Int
                let meanVaeEncMs: Double
                let meanDitMs: Double
                let meanVaeDecMs: Double
                let meanTotalMs: Double
                let bestTotalMs: Double
                let effectiveTFLOPS: Double
            }

            do {
                let engine = UpcelloInferenceEngine()
                let hw = await engine.probeHardware()
                let stats = try await engine.loadModel(at: modelURL, usePSOArchiveCache: useCache)
                // Deterministic synthetic 1024x1024 test tile in [0, 1]
                var synthRGB = [Float](repeating: 0.5, count: 3 * 1024 * 1024)
                for y in 0..<1024 {
                    let yf = Float(y) / 1024.0
                    for x in 0..<1024 {
                        let pix = y * 1024 + x
                        synthRGB[pix] = Float(x) / 1024.0
                        synthRGB[1024 * 1024 + pix] = yf
                        synthRGB[2 * 1024 * 1024 + pix] = 0.5
                    }
                }

                var sumEnc = 0.0
                var sumDit = 0.0
                var sumDec = 0.0
                var sumTot = 0.0
                var bestTot = Double.greatestFiniteMagnitude
                for _ in 0..<runs {
                    let out = try await engine.runFullTile(
                        rgbInNCHW: synthRGB,
                        timestep: 0.244,
                        bakedTimestepIndex: 19,
                        forceStrip512MiB: forceStrip
                    )
                    sumEnc += out.vaeEncGpuMilliseconds
                    sumDit += out.ditGpuMilliseconds
                    sumDec += out.vaeDecGpuMilliseconds
                    sumTot += out.totalGpuMilliseconds
                    bestTot = min(bestTot, out.totalGpuMilliseconds)
                }
                let meanTot = sumTot / Double(runs)
                let tflops = 56.279 / (meanTot / 1000.0)
                let payload = BenchPayload(
                    modelPath: modelURL.path,
                    deviceName: hw.deviceName,
                    tierID: stats.tierID,
                    heapMiB: stats.heapSizeBytes / (1024 * 1024),
                    strip512Mode: forceStrip || stats.heapSizeBytes <= 512 * 1024 * 1024,
                    psoArchiveHit: stats.psoArchiveHit,
                    psoCompileMilliseconds: stats.psoCompileMilliseconds,
                    totalInitMilliseconds: stats.totalInitMilliseconds,
                    runs: runs,
                    meanVaeEncMs: sumEnc / Double(runs),
                    meanDitMs: sumDit / Double(runs),
                    meanVaeDecMs: sumDec / Double(runs),
                    meanTotalMs: meanTot,
                    bestTotalMs: bestTot,
                    effectiveTFLOPS: tflops
                )
                if wantJSON {
                    emitJSON(CLIEnvelope(ok: true, command: "bench", result: payload))
                } else {
                    print("Upcello Metal 4.1 Benchmark (\(payload.deviceName)): PASS")
                    print("  Tier: \(payload.tierID) · Heap: \(payload.heapMiB) MiB · Strip512: \(payload.strip512Mode)")
                    print("  Init: \(payload.totalInitMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms · PSOs: \(payload.psoCompileMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms (MTL4Archive: \(payload.psoArchiveHit ? "HIT" : "MISS"))")
                    print("  Mean 1024x1024 Tile (\(runs) runs): \(payload.meanTotalMs.formatted(.number.precision(.fractionLength(2)))) ms (Enc \(payload.meanVaeEncMs.formatted(.number.precision(.fractionLength(2)))) + DiT \(payload.meanDitMs.formatted(.number.precision(.fractionLength(2)))) + Dec \(payload.meanVaeDecMs.formatted(.number.precision(.fractionLength(2))))) · Best: \(payload.bestTotalMs.formatted(.number.precision(.fractionLength(2)))) ms · \(payload.effectiveTFLOPS.formatted(.number.precision(.fractionLength(2)))) eff. TFLOPS")
                }
                return 0
            } catch {
                if wantJSON {
                    emitJSON(CLIEnvelope<BenchPayload>(ok: false, command: "bench", result: nil, error: error.localizedDescription))
                } else {
                    writeStderr("upcello bench error: \(error.localizedDescription)\n")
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
          upscale <in> -o <out> --model <upcm> [opts]  Upscale image (--scale 1|2|4, --creativity 0..8, --bit-depth 8|16, --strip-512, --json)
          bench <model.upcello> [--runs N] [--json]    Measure cold/warm MTL4Archive PSO init & 1024x1024 end-to-end tile latency
          doctor [--json]                              Verify Apple10 + Metal 4.1 hardware floor and memory tier
          smoke [--bench] [--json]                     Compile and run live MSL 4.1 W8A8 & W4A16(UE8M0) GPU checks
          verify-upcm <file> [--w8 T] [--w4 T] [--json] Verify UPCM v1 container & zero-copy GPU matmul parity
          bench-dit <model.upcello> [opts]             Run standalone 50-block DiT parity benchmark
          bench-vae <model.upcello> [opts]             Run standalone FLUX.1 VAE encoder/decoder parity benchmark
          bench-tile <model.upcello> [opts]            Run raw FP32 1024x1024 end-to-end tile benchmark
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
