import Darwin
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
    public let activeLeaseOwner: EngineHostLeaseDescriptor?
    public let modelsDirectory: String
}

public enum UpcelloCLIRunner {
    public static let productVersion = "1.1.0"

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
            leaseDirectory: EngineHostLeaseDescriptor.defaultLeaseDirectory().path,
            activeLeaseOwner: EngineHostLease.currentOwner(),
            modelsDirectory: ModelStore.defaultModelsDirectory().path
        )
    }

    public static func run(arguments: [String]) async -> Int32 {
        let rawArgs = Array(arguments.dropFirst())
        let args = normalizeArguments(rawArgs)
        guard let command = args.first else {
            #if UPCELLO_OFFLINE_QC
            print("Upcello Reference offline QC. Supply a local Reference file for bench, bench-tile, bench-dit, bench-vae or upscale.")
            #else
            printUsage()
            #endif
            return 0
        }

        let wantJSON = args.contains("--json")
        let wantNDJSON = args.contains("--ndjson")
        let requestID = UUID().uuidString

        func emitEarlyError(command cmd: String, code: UpcelloExitCode, message: String) -> Int32 {
            if wantNDJSON {
                emitNDJSON(CLINDJSONEvent(event: "error", requestID: requestID, command: cmd, message: message))
            } else if wantJSON {
                emitJSON(CLIEnvelope<String>(ok: false, command: cmd, requestID: requestID, result: nil, error: message))
            } else {
                writeStderr("\(message)\n")
            }
            return code.rawValue
        }

        #if UPCELLO_OFFLINE_QC
        if command == "version" {
            print("Upcello Reference offline QC")
            return 0
        }
        guard ["doctor", "bench", "bench-tile", "bench-dit", "bench-vae", "upscale"].contains(command) else {
            return emitEarlyError(command: command, code: .usageError, message: "This tool is restricted to offline QC.")
        }
        #endif
        switch command {
        case "--version", "-v", "version":
            if wantJSON {
                emitJSON(CLIEnvelope(ok: true, command: "version", requestID: requestID, result: ["version": productVersion]))
            } else {
                print("upcello \(productVersion)")
            }
            return 0

        case "capabilities":
            let payload = UpcelloCommandTree.capabilities(version: productVersion)
            if wantJSON {
                emitJSON(CLIEnvelope(ok: true, command: "capabilities", requestID: requestID, result: payload))
            } else {
                emitJSON(payload)
            }
            return 0

        case "completions":
            guard args.count >= 2, let script = UpcelloCommandTree.completionScript(for: args[1]) else {
                writeStderr("Usage: upcello completions <zsh|bash|fish>\n")
                return UpcelloExitCode.usageError.rawValue
            }
            print(script)
            return 0

        case "doctor":
            let payload = doctorPayload()
            if wantJSON {
                emitJSON(CLIEnvelope(ok: payload.eligible, command: "doctor", requestID: requestID, result: payload, error: payload.unsupportedReason))
            } else {
                print("Upcello \(payload.version) · \(payload.deviceName)")
                let ramText = payload.physicalMemoryGiB.formatted(.number.precision(.fractionLength(1)))
                print("Apple10: \(payload.supportsApple10) · Apple11: \(payload.supportsApple11) · Metal 4: \(payload.supportsMetal4) · RAM: \(ramText) GiB")
                if let owner = payload.activeLeaseOwner {
                    print("GPU Lease: Busy (\(owner.hostKind), PID \(owner.processID))")
                } else {
                    print("GPU Lease: Idle")
                }
                print("Models Dir: \(payload.modelsDirectory)")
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
                let lease = try await EngineHostLease.acquireAsync(hostKind: "upcello-cli")
                defer { lease.release() }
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
                let lease = try await EngineHostLease.acquireAsync(hostKind: "upcello-cli")
                defer { lease.release() }
                let engine = UpcelloInferenceEngine()
                try await engine.loadModel(at: modelURL, activationHeapMiB: forceStrip ? 512 : 0)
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
                let lease = try await EngineHostLease.acquireAsync(hostKind: "upcello-cli")
                defer { lease.release() }
                let engine = UpcelloInferenceEngine()
                try await engine.loadModel(at: modelURL, activationHeapMiB: forceStrip ? 512 : 0)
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
            let upscaleValueFlags: Set<String> = ["-o", "--out", "--output", "--model", "-m", "--scale", "-s", "--creativity", "-c", "--format", "--bit-depth"]
            let positionals = extractPositionals(from: args, startingAt: 1, valueFlags: upscaleValueFlags)
            guard let rawInputPath = positionals.first else {
                return emitEarlyError(
                    command: "upscale",
                    code: .usageError,
                    message: "Usage: upcello upscale <input> -o <output> [--model <path|studio>] [--scale 1|2|4] [--creativity 0..8] [--format png|jpeg|heic|tiff|tiff16] [--bit-depth 8|16] [--strip-gps] [--srgb-reference] [--strip-512] [--json|--ndjson]"
                )
            }
            let inputURL = URL(fileURLWithPath: (rawInputPath as NSString).expandingTildeInPath)
            guard FileManager.default.fileExists(atPath: inputURL.path) else {
                return emitEarlyError(command: "upscale", code: .noInput, message: "Input file not found: \(inputURL.path)")
            }
            func uFlag(_ names: String...) -> String? {
                for name in names {
                    if let idx = args.firstIndex(of: name), idx + 1 < args.count {
                        return args[idx + 1]
                    }
                }
                return nil
            }
            guard let outputPath = uFlag("-o", "--out", "--output") else {
                return emitEarlyError(command: "upscale", code: .usageError, message: "Missing required output path: -o <output-image>")
            }
            let modelSpec = uFlag("--model", "-m")
            let scaleInt = uFlag("--scale", "-s").flatMap(Int.init) ?? 4
            guard let scale = UpscaleFactor(rawValue: scaleInt) else {
                return emitEarlyError(command: "upscale", code: .usageError, message: "Invalid --scale '\(scaleInt)'. Supported values: 1, 2, 4.")
            }
            let creativityInt = uFlag("--creativity", "-c").flatMap(Int.init) ?? 4
            let creativity = CreativityLevel(clamping: creativityInt)
            let (format, formatImpliedBits) = parseFormatFlag(uFlag("--format"))
            let bitDepth = uFlag("--bit-depth").flatMap(Int.init) ?? formatImpliedBits
            let forceStrip = args.contains("--strip-512")
            let metadataPolicy = MetadataExportPolicy(
                stripGPS: args.contains("--strip-gps"),
                includeIPTCDigitalSourceType: !args.contains("--no-iptc-ai-tag"),
                colorManagement: args.contains("--srgb-reference") ? .sRGBReference : .wideGamutPreserve
            )
            let outputURL = URL(fileURLWithPath: (outputPath as NSString).expandingTildeInPath)

            do {
                let modelURL = try await ModelStore.shared.resolveModelURL(specifier: modelSpec)
                let lease = try await EngineHostLease.acquireAsync(hostKind: "upcello-cli")
                defer { lease.release() }

                if wantNDJSON {
                    emitNDJSON(CLINDJSONEvent(event: "started", requestID: requestID, command: "upscale", inputPath: inputURL.path, outputPath: outputURL.path))
                    emitNDJSON(CLINDJSONEvent(event: "model_loading", requestID: requestID, command: "upscale", message: modelURL.lastPathComponent))
                }
                let engine = UpcelloInferenceEngine()
                let quiet = wantJSON || wantNDJSON
                let streamNDJSON = wantNDJSON
                let reqID = requestID
                let inPath = inputURL.path
                let summary = try await UpcelloImagePipeline.upscaleFile(
                    inputURL: inputURL,
                    outputURL: outputURL,
                    modelURL: modelURL,
                    scale: scale,
                    creativity: creativity,
                    requestedBitDepth: bitDepth,
                    requestedFormat: format,
                    metadataPolicy: metadataPolicy,
                    forceStrip512MiB: forceStrip,
                    engine: engine,
                    onTileProgress: { completed, total, tileMs in
                        if streamNDJSON {
                            Self.emitNDJSON(CLINDJSONEvent(
                                event: "tile_completed",
                                requestID: reqID,
                                command: "upscale",
                                inputPath: inPath,
                                completedTiles: completed,
                                totalTiles: total,
                                tileGpuMilliseconds: tileMs
                            ))
                        } else if !quiet {
                            let pct = Int((Double(completed) / Double(max(1, total)) * 100.0).rounded())
                            let line = "  [Tile \(completed)/\(total) · \(pct)%] \(tileMs.formatted(.number.precision(.fractionLength(1)))) ms GPU\n"
                            if let data = line.data(using: .utf8) {
                                try? FileHandle.standardError.write(contentsOf: data)
                            }
                        }
                    }
                )
                if wantNDJSON {
                    emitNDJSON(CLINDJSONEvent(event: "output_published", requestID: requestID, command: "upscale", inputPath: summary.inputPath, outputPath: summary.outputPath))
                    emitJSONCompactLine(CLINDJSONResultEnvelope(ok: true, command: "upscale", requestID: requestID, result: summary))
                } else if wantJSON {
                    emitJSON(CLIEnvelope(ok: true, command: "upscale", requestID: requestID, result: summary))
                } else {
                    print("Upcello Upscale: PASS")
                    print("  \(summary.inputWidth)x\(summary.inputHeight) -> \(summary.outputWidth)x\(summary.outputHeight) (x\(summary.scale), creativity \(summary.creativity) \(summary.creativityLabel), \(summary.format.uppercased()) \(summary.bitDepth)-bit)")
                    print("  Tiles: \(summary.totalTiles) (\(summary.tileColumns)x\(summary.tileRows)) · Heap: \(summary.heapMiB) MiB · Ring: \(summary.ringBufferMiB.formatted(.number.precision(.fractionLength(1)))) MiB · PSO Cache: \(summary.psoArchiveHit ? "HIT" : "MISS") (\(summary.psoCompileMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms)")
                    print("  GPU: \(summary.totalGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms (Enc \(summary.vaeEncGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) + DiT \(summary.ditGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) + Dec \(summary.vaeDecGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) + Tile \(summary.tilingGpuMilliseconds.formatted(.number.precision(.fractionLength(1))))) · Wall: \(summary.totalWallMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms")
                    print("  Saved: \(summary.outputPath)")
                }
                return UpcelloExitCode.ok.rawValue
            } catch {
                let code = mapExitCode(for: error)
                if wantNDJSON {
                    emitNDJSON(CLINDJSONEvent(event: "error", requestID: requestID, command: "upscale", message: error.localizedDescription))
                } else if wantJSON {
                    emitJSON(CLIEnvelope<UpcelloFileUpscaleSummary>(ok: false, command: "upscale", requestID: requestID, result: nil, error: error.localizedDescription))
                } else {
                    writeStderr("upcello upscale error: \(error.localizedDescription)\n")
                }
                return code.rawValue
            }

        case "preview":
            let previewValueFlags: Set<String> = ["-o", "--out", "--output", "--crop", "--model", "-m", "--scale", "-s", "--creativity", "-c", "--format", "--bit-depth"]
            let previewPositionals = extractPositionals(from: args, startingAt: 1, valueFlags: previewValueFlags)
            guard let rawPreviewInput = previewPositionals.first else {
                return emitEarlyError(
                    command: "preview",
                    code: .usageError,
                    message: "Usage: upcello preview <input> -o <output> [--crop <x,y>] [--model <path|studio>] [--scale 1|2|4] [--creativity 0..8] [--strip-gps] [--srgb-reference] [--json]"
                )
            }
            let inputURL = URL(fileURLWithPath: (rawPreviewInput as NSString).expandingTildeInPath)
            guard FileManager.default.fileExists(atPath: inputURL.path) else {
                return emitEarlyError(command: "preview", code: .noInput, message: "Input file not found: \(inputURL.path)")
            }
            func pFlag(_ names: String...) -> String? {
                for name in names {
                    if let idx = args.firstIndex(of: name), idx + 1 < args.count { return args[idx + 1] }
                }
                return nil
            }
            guard let outPath = pFlag("-o", "--out", "--output") else {
                return emitEarlyError(command: "preview", code: .usageError, message: "Missing required output path: -o <output-preview>")
            }
            let scaleInt = pFlag("--scale", "-s").flatMap(Int.init) ?? 4
            guard let scale = UpscaleFactor(rawValue: scaleInt) else {
                return emitEarlyError(command: "preview", code: .usageError, message: "Invalid --scale '\(scaleInt)'. Supported values: 1, 2, 4.")
            }
            let creativity = CreativityLevel(clamping: pFlag("--creativity", "-c").flatMap(Int.init) ?? 4)
            var cropX: Int?
            var cropY: Int?
            if let cropStr = pFlag("--crop") {
                let parts = cropStr.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
                guard parts.count == 2 else {
                    return emitEarlyError(command: "preview", code: .usageError, message: "Invalid --crop '\(cropStr)'. Expected <x,y> integer pixel coordinates.")
                }
                cropX = parts[0]
                cropY = parts[1]
            }
            let (format, formatImpliedBits) = parseFormatFlag(pFlag("--format"))
            let bitDepth = pFlag("--bit-depth").flatMap(Int.init) ?? formatImpliedBits
            let metadataPolicy = MetadataExportPolicy(
                stripGPS: args.contains("--strip-gps"),
                includeIPTCDigitalSourceType: !args.contains("--no-iptc-ai-tag"),
                colorManagement: args.contains("--srgb-reference") ? .sRGBReference : .wideGamutPreserve
            )
            let outputURL = URL(fileURLWithPath: (outPath as NSString).expandingTildeInPath)

            do {
                let modelURL = try await ModelStore.shared.resolveModelURL(specifier: pFlag("--model", "-m"))
                let lease = try await EngineHostLease.acquireAsync(hostKind: "upcello-cli")
                defer { lease.release() }
                let summary = try await UpcelloImagePipeline.previewCrop(
                    inputURL: inputURL,
                    outputURL: outputURL,
                    modelURL: modelURL,
                    scale: scale,
                    creativity: creativity,
                    cropOriginX: cropX,
                    cropOriginY: cropY,
                    requestedBitDepth: bitDepth,
                    requestedFormat: format,
                    metadataPolicy: metadataPolicy,
                    forceStrip512MiB: args.contains("--strip-512")
                )
                if wantJSON {
                    emitJSON(CLIEnvelope(ok: true, command: "preview", requestID: requestID, result: summary))
                } else {
                    print("Upcello Preview Crop: PASS")
                    print("  Crop \(summary.inputWidth)x\(summary.inputHeight) -> \(summary.outputWidth)x\(summary.outputHeight) (x\(summary.scale), c=\(summary.creativity) \(summary.creativityLabel))")
                    print("  GPU: \(summary.totalGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms · Saved: \(summary.outputPath)")
                }
                return UpcelloExitCode.ok.rawValue
            } catch {
                let code = mapExitCode(for: error)
                if wantJSON {
                    emitJSON(CLIEnvelope<UpcelloFileUpscaleSummary>(ok: false, command: "preview", requestID: requestID, result: nil, error: error.localizedDescription))
                } else {
                    writeStderr("upcello preview error: \(error.localizedDescription)\n")
                }
                return code.rawValue
            }

        case "batch":
            func batchFlag(_ names: String...) -> String? {
                for name in names {
                    if let idx = args.firstIndex(of: name), idx + 1 < args.count { return args[idx + 1] }
                }
                return nil
            }
            guard let outDirPath = batchFlag("--out-dir", "-o") else {
                return emitEarlyError(
                    command: "batch",
                    code: .usageError,
                    message: "Usage: upcello batch <input-dir-or-files...> --out-dir <dir> [--recursive] [--model <path|studio>] [--scale 1|2|4] [--creativity 0..8] [--format ...] [--json|--ndjson]"
                )
            }
            let valueFlags: Set<String> = ["--out-dir", "-o", "--model", "-m", "--scale", "-s", "--creativity", "-c", "--format", "--bit-depth"]
            let rawInputs = extractPositionals(from: args, startingAt: 1, valueFlags: valueFlags).map {
                URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath)
            }
            let outDirURL = URL(fileURLWithPath: (outDirPath as NSString).expandingTildeInPath, isDirectory: true)
            let recursive = args.contains("--recursive") || args.contains("-r")
            let images = BatchQueueCoordinator.discoverImages(
                from: rawInputs,
                recursive: recursive,
                excludingDirectory: outDirURL
            )
            guard !images.isEmpty else {
                return emitEarlyError(command: "batch", code: .noInput, message: "No supported image files found in inputs.")
            }
            let scaleInt = batchFlag("--scale", "-s").flatMap(Int.init) ?? 4
            guard let scale = UpscaleFactor(rawValue: scaleInt) else {
                return emitEarlyError(command: "batch", code: .usageError, message: "Invalid --scale '\(scaleInt)'. Supported values: 1, 2, 4.")
            }
            let creativity = CreativityLevel(clamping: batchFlag("--creativity", "-c").flatMap(Int.init) ?? 4)
            let (format, formatImpliedBits) = parseFormatFlag(batchFlag("--format"))
            let bitDepth = batchFlag("--bit-depth").flatMap(Int.init) ?? formatImpliedBits
            let metadataPolicy = MetadataExportPolicy(
                stripGPS: args.contains("--strip-gps"),
                includeIPTCDigitalSourceType: !args.contains("--no-iptc-ai-tag"),
                colorManagement: args.contains("--srgb-reference") ? .sRGBReference : .wideGamutPreserve
            )
            let singleInputRoot: URL? = (rawInputs.count == 1 && ((try? rawInputs[0].resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false))
                ? rawInputs[0]
                : nil

            do {
                let modelURL = try await ModelStore.shared.resolveModelURL(specifier: batchFlag("--model", "-m"))
                let cfg = BatchUpscaleConfiguration(
                    modelURL: modelURL,
                    outputDirectory: outDirURL,
                    inputRootDirectory: singleInputRoot,
                    scale: scale,
                    creativity: creativity,
                    format: format,
                    bitDepth: bitDepth,
                    metadataPolicy: metadataPolicy,
                    forceStrip512MiB: args.contains("--strip-512")
                )
                let streamNDJSON = wantNDJSON
                let quiet = wantJSON || wantNDJSON
                let reqID = requestID
                let modelName = modelURL.lastPathComponent
                let summary = try await BatchQueueCoordinator.run(
                    inputs: images,
                    config: cfg,
                    hostKind: "upcello-cli",
                    onEvent: { ev in
                        switch ev {
                        case .started(let total):
                            if streamNDJSON {
                                Self.emitNDJSON(CLINDJSONEvent(event: "started", requestID: reqID, command: "batch", totalItems: total))
                                Self.emitNDJSON(CLINDJSONEvent(event: "model_loading", requestID: reqID, command: "batch", message: modelName))
                            }
                        case .itemStarted(let idx, let total, let url):
                            if !quiet {
                                Self.writeStderr("[\(idx + 1)/\(total)] \(url.lastPathComponent)...\n")
                            }
                        case .tileCompleted(let itemIdx, let totalItems, let doneTiles, let totalTiles, let tileMs):
                            if streamNDJSON {
                                Self.emitNDJSON(CLINDJSONEvent(
                                    event: "tile_completed",
                                    requestID: reqID,
                                    command: "batch",
                                    itemIndex: itemIdx,
                                    totalItems: totalItems,
                                    completedTiles: doneTiles,
                                    totalTiles: totalTiles,
                                    tileGpuMilliseconds: tileMs
                                ))
                            }
                        case .itemCompleted(let outcome):
                            if streamNDJSON {
                                Self.emitNDJSON(CLINDJSONEvent(
                                    event: outcome.succeeded ? "output_published" : "error",
                                    requestID: reqID,
                                    command: "batch",
                                    inputPath: outcome.inputPath,
                                    outputPath: outcome.outputPath,
                                    itemIndex: outcome.index,
                                    totalItems: outcome.totalItems,
                                    message: outcome.error
                                ))
                            } else if !quiet {
                                if outcome.succeeded, let out = outcome.outputPath {
                                    Self.writeStderr("  -> Saved \(URL(fileURLWithPath: out).lastPathComponent)\n")
                                } else {
                                    Self.writeStderr("  -> FAILED: \(outcome.error ?? "unknown error")\n")
                                }
                            }
                        }
                    }
                )
                if wantNDJSON {
                    emitJSONCompactLine(CLINDJSONResultEnvelope(ok: summary.failedCount == 0 && !summary.cancelled, command: "batch", requestID: requestID, result: summary))
                } else if wantJSON {
                    emitJSON(CLIEnvelope(ok: summary.failedCount == 0 && !summary.cancelled, command: "batch", requestID: requestID, result: summary))
                } else {
                    print("Upcello Batch: \(summary.succeededCount)/\(summary.totalItems) succeeded (\(summary.failedCount) failed)")
                    print("  GPU: \(summary.totalGpuMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms · Wall: \(summary.totalWallMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms")
                }
                if summary.cancelled {
                    return UpcelloExitCode.cancelled.rawValue
                }
                return (summary.failedCount == 0) ? UpcelloExitCode.ok.rawValue : UpcelloExitCode.generalError.rawValue
            } catch {
                let code = mapExitCode(for: error)
                if wantNDJSON {
                    emitNDJSON(CLINDJSONEvent(event: "error", requestID: requestID, command: "batch", message: error.localizedDescription))
                } else if wantJSON {
                    emitJSON(CLIEnvelope<BatchRunSummary>(ok: false, command: "batch", requestID: requestID, result: nil, error: error.localizedDescription))
                } else {
                    writeStderr("upcello batch error: \(error.localizedDescription)\n")
                }
                return code.rawValue
            }

        case "models":
            let sub = (args.count >= 2) ? args[1] : "list"
            switch sub {
            case "list":
                let verify = args.contains("--verify-sha")
                let statuses = await ModelStore.shared.listStatuses(verifyChecksums: verify)
                if wantJSON {
                    emitJSON(CLIEnvelope(ok: true, command: "models.list", requestID: requestID, result: statuses))
                } else {
                    print("Upcello UPCM v1 Models (\(ModelStore.defaultModelsDirectory().path)):")
                    for st in statuses {
                        let sizeStr = ByteCountFormatter.string(fromByteCount: Int64(st.entry.approximateBytes), countStyle: .file)
                        let statusText: String
                        switch st.state {
                        case .notInstalled: statusText = "not installed"
                        case .partial(let done, let tot):
                            let pct = Int((Double(done) / Double(max(1, tot)) * 100.0).rounded())
                            statusText = "partial (\(pct)%)"
                        case .installed(_, let shaOK):
                            statusText = shaOK ? "installed (SHA-256 verified)" : "installed"
                        }
                        print("  - \(st.entry.id) [\(st.entry.displayName)] · \(sizeStr) · \(st.entry.activationHeapMiB) MiB heap · \(statusText)")
                    }
                }
                return 0

            case "install", "download":
                guard args.count >= 3 else {
                    writeStderr("Usage: upcello models install <studio> [--allow-cellular] [--json]\n")
                    return UpcelloExitCode.usageError.rawValue
                }
                let tierSpec = args[2]
                let allowCell = args.contains("--allow-cellular")
                struct InstallPayload: Codable, Sendable {
                    let id: String
                    let localPath: String
                    let bytes: UInt64
                    let sha256: String
                }
                do {
                    guard let entry = ModelCatalog.entry(id: tierSpec) else {
                        throw ModelStoreError.unknownModelID(tierSpec)
                    }
                    let quiet = wantJSON
                    let installedURL = try await ModelStore.shared.installModel(
                        id: entry.id,
                        allowExpensiveNetwork: allowCell,
                        onProgress: { prog in
                            if !quiet {
                                let pct = Int((prog.fractionCompleted * 100.0).rounded())
                                let mbps = prog.bytesPerSecond / 1_000_000.0
                                let etaText: String = {
                                    guard let eta = prog.estimatedSecondsRemaining, eta > 0 else { return "" }
                                    let s = max(1, Int(eta.rounded()))
                                    return s < 60 ? " · ~\(s)s left" : " · ~\(s / 60)m \(s % 60)s left"
                                }()
                                let phaseLabel = prog.phase == "downloading" && prog.activeStreams > 1
                                    ? "downloading · \(prog.activeStreams) streams"
                                    : prog.phase
                                let line = "\r  [\(phaseLabel)] \(entry.id): \(pct)% (\(mbps.formatted(.number.precision(.fractionLength(1)))) MB/s\(etaText))   "
                                if let d = line.data(using: .utf8) {
                                    try? FileHandle.standardError.write(contentsOf: d)
                                }
                            }
                        }
                    )
                    if !quiet { writeStderr("\n") }
                    let payload = InstallPayload(id: entry.id, localPath: installedURL.path, bytes: entry.approximateBytes, sha256: entry.sha256)
                    if wantJSON {
                        emitJSON(CLIEnvelope(ok: true, command: "models.install", requestID: requestID, result: payload))
                    } else {
                        print("Installed & SHA-256 verified: \(entry.id)")
                        print("  Path: \(installedURL.path)")
                    }
                    return 0
                } catch {
                    if wantJSON {
                        emitJSON(CLIEnvelope<InstallPayload>(ok: false, command: "models.install", requestID: requestID, result: nil, error: error.localizedDescription))
                    } else {
                        writeStderr("\nupcello models install error: \(error.localizedDescription)\n")
                    }
                    return mapExitCode(for: error).rawValue
                }

            case "verify":
                guard args.count >= 3 else {
                    writeStderr("Usage: upcello models verify <studio> [--json]\n")
                    return UpcelloExitCode.usageError.rawValue
                }
                struct VerifyPayload: Codable, Sendable {
                    let id: String
                    let path: String
                    let bytes: UInt64
                    let sha256: String
                    let verified: Bool
                }
                do {
                    let res = try await ModelStore.shared.verifyInstalledModel(id: args[2])
                    let payload = VerifyPayload(id: args[2], path: res.url.path, bytes: res.bytes, sha256: res.sha256, verified: true)
                    if wantJSON {
                        emitJSON(CLIEnvelope(ok: true, command: "models.verify", requestID: requestID, result: payload))
                    } else {
                        print("Model SHA-256 Verify: PASS (\(res.url.lastPathComponent), \(res.bytes) bytes)")
                    }
                    return 0
                } catch {
                    if wantJSON {
                        emitJSON(CLIEnvelope<VerifyPayload>(ok: false, command: "models.verify", requestID: requestID, result: nil, error: error.localizedDescription))
                    } else {
                        writeStderr("upcello models verify error: \(error.localizedDescription)\n")
                    }
                    return mapExitCode(for: error).rawValue
                }

            case "remove":
                guard args.count >= 3 else {
                    writeStderr("Usage: upcello models remove <studio> [--json]\n")
                    return UpcelloExitCode.usageError.rawValue
                }
                do {
                    try await ModelStore.shared.removeModel(id: args[2])
                    if wantJSON {
                        emitJSON(CLIEnvelope(ok: true, command: "models.remove", requestID: requestID, result: ["removed": args[2]]))
                    } else {
                        print("Removed model: \(args[2])")
                    }
                    return 0
                } catch {
                    if wantJSON {
                        emitJSON(CLIEnvelope<[String: String]>(ok: false, command: "models.remove", requestID: requestID, result: nil, error: error.localizedDescription))
                    } else {
                        writeStderr("upcello models remove error: \(error.localizedDescription)\n")
                    }
                    return mapExitCode(for: error).rawValue
                }

            default:
                writeStderr("Unknown models subcommand '\(sub)'. Expected: list, install, verify, remove.\n")
                return UpcelloExitCode.usageError.rawValue
            }

        case "mcp":
            var allowDirs: [URL] = []
            var idx = 1
            while idx < args.count {
                if args[idx] == "--allow-dir", idx + 1 < args.count {
                    let expanded = (args[idx + 1] as NSString).expandingTildeInPath
                    allowDirs.append(URL(fileURLWithPath: expanded, isDirectory: true))
                    idx += 2
                } else {
                    idx += 1
                }
            }
            let allowlist = MCPDirectoryAllowlist(directories: allowDirs)
            return await UpcelloMCPServer.runStdio(allowlist: allowlist)

        case "bench":
            func bFlag(_ names: String...) -> String? {
                for name in names {
                    if let idx = args.firstIndex(of: name), idx + 1 < args.count { return args[idx + 1] }
                }
                return nil
            }
            let benchValueFlags: Set<String> = [
                "--model", "-m", "--runs", "--iterations", "--warmup",
                "--resolution", "--scale", "-s",
                "--save-baseline", "--compare", "--max-regression-pct",
            ]
            for (index, flag) in args.enumerated() where benchValueFlags.contains(flag) {
                guard index + 1 < args.count, !args[index + 1].hasPrefix("-") else {
                    return emitEarlyError(command: "bench", code: .usageError, message: "Missing or invalid value for \(flag).")
                }
            }
            let benchPositionals = extractPositionals(from: args, startingAt: 1, valueFlags: benchValueFlags)
            let positionalModel: String? = benchPositionals.first ?? bFlag("--model", "-m")
            guard let runs = Int(bFlag("--runs", "--iterations") ?? "3"), runs > 0,
                  let warmupRuns = Int(bFlag("--warmup") ?? "1"), warmupRuns >= 0 else {
                return emitEarlyError(command: "bench", code: .usageError, message: "Supply all option values, with --runs > 0 and --warmup >= 0.")
            }
            let wantProfile = args.contains("--profile")
            let saveBaselinePath = bFlag("--save-baseline")
            let compareBaselinePath = bFlag("--compare")
            let maxRegressionPct = bFlag("--max-regression-pct").flatMap(Double.init)
            let forceStrip = args.contains("--strip-512")
            let useCache = !args.contains("--no-pso-cache")
            if args.contains("--max-regression-pct") {
                guard let pct = maxRegressionPct, pct.isFinite, pct >= 0, compareBaselinePath != nil else {
                    return emitEarlyError(command: "bench", code: .usageError, message: "--max-regression-pct requires a finite nonnegative percentage and --compare.")
                }
            }
            let scaleInt = Int(bFlag("--scale", "-s") ?? "4") ?? 0
            guard let benchScale = UpscaleFactor(rawValue: scaleInt) else {
                return emitEarlyError(command: "bench", code: .usageError, message: "Invalid --scale '\(scaleInt)'. Supported values: 1, 2, 4.")
            }

            var customRes: (w: Int, h: Int)?
            if let resStr = bFlag("--resolution") {
                let rawParts = resStr.lowercased().split(separator: "x", omittingEmptySubsequences: false).map { Int($0) ?? 0 }
                let parts = (rawParts.count == 1) ? [rawParts[0], rawParts[0]] : rawParts
                guard parts.count == 2, parts[0] > 0, parts[1] > 0, parts[0] <= 8192, parts[1] <= 8192 else {
                    return emitEarlyError(command: "bench", code: .usageError, message: "Invalid --resolution '\(resStr)'. Expected WxH (e.g. 512x512 or 1024x1024).")
                }
                customRes = (parts[0], parts[1])
            }

            let workload = customRes.map { "image-\($0.w)x\($0.h)-x\(benchScale.rawValue)" } ?? "tile-1024"
            struct BenchDeltaEntry: Codable, Sendable {
                let metric: String
                let baselineMs: Double
                let currentMs: Double
                let deltaMs: Double
                let deltaPercent: Double
            }

            struct BenchComparisonSummary: Codable, Sendable {
                let baselinePath: String
                let totalDeltaMs: Double
                let totalDeltaPercent: Double
                let regressed: Bool
                let stageDeltas: [BenchDeltaEntry]
                let topKernelDeltas: [BenchDeltaEntry]
            }

            struct BenchPayload: Codable, Sendable {
                let ditQKPrecision: String
                let modelPath: String
                let deviceName: String
                let tierID: UInt32
                let heapMiB: UInt64
                let strip512Mode: Bool
                let psoArchiveHit: Bool
                let psoCompileMilliseconds: Double
                let totalInitMilliseconds: Double
                let warmupRuns: Int
                let runs: Int
                let tilesPerRun: Int
                let workload: String
                let meanVaeEncMs: Double
                let meanDitMs: Double
                let meanVaeDecMs: Double
                let meanTotalMs: Double
                let medianTotalMs: Double
                let p95TotalMs: Double
                let bestTotalMs: Double
                let worstTotalMs: Double
                let stddevTotalMs: Double
                let cvPercent: Double
                let effectiveTFLOPS: Double
                let perRunTotalMs: [Double]
                let kernelProfile: EngineKernelProfile?
                let comparison: BenchComparisonSummary?
            }

            func percentile(_ sorted: [Double], p: Double) -> Double {
                guard !sorted.isEmpty else { return 0 }
                if sorted.count == 1 { return sorted[0] }
                let idx = max(0.0, min(Double(sorted.count - 1), p * Double(sorted.count - 1)))
                let lo = Int(floor(idx))
                let hi = Int(ceil(idx))
                let frac = idx - Double(lo)
                return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
            }

            do {
                let modelURL = try await ModelStore.shared.resolveModelURL(specifier: positionalModel)
                let lease = try await EngineHostLease.acquireAsync(hostKind: "upcello-cli")
                defer { lease.release() }
                let engine = UpcelloInferenceEngine()
                let hw = await engine.probeHardware()
                let stats = try await engine.loadModel(
                    at: modelURL, activationHeapMiB: forceStrip ? 512 : 0, usePSOArchiveCache: useCache
                )

                var sumEnc = 0.0
                var sumDit = 0.0
                var sumDec = 0.0
                var runTotals: [Double] = []
                runTotals.reserveCapacity(runs)
                var tilesPerRun = 1

                if let res = customRes {
                    let plan = TileGridPlanner.plan(inputSize: PixelSize(width: res.w, height: res.h), scale: benchScale.rawValue)
                    let workW = plan.workingInputSize.width
                    let workH = plan.workingInputSize.height
                    var synthHWC = [Float](repeating: 0.5, count: workW * workH * 3)
                    for y in 0..<workH {
                        let yf = Float(y) / Float(max(1, workH))
                        for x in 0..<workW {
                            let d = (y * workW + x) * 3
                            synthHWC[d + 0] = Float(x) / Float(max(1, workW))
                            synthHWC[d + 1] = yf
                            synthHWC[d + 2] = 0.5
                        }
                    }
                    // Warmup runs (profiling off so timed runs stay unbiased)
                    await engine.setProfilingEnabled(false)
                    for _ in 0..<warmupRuns {
                        try Task.checkCancellation()
                        _ = try await engine.upscaleRGBImage(
                            srcRGBHWC: synthHWC,
                            srcWidth: workW,
                            srcHeight: workH,
                            scale: benchScale,
                            creativity: .balanced,
                            forceStrip512MiB: forceStrip,
                            shouldCancel: { Task.isCancelled }
                        )
                    }
                    for _ in 0..<runs {
                        try Task.checkCancellation()
                        let out = try await engine.upscaleRGBImage(
                            srcRGBHWC: synthHWC,
                            srcWidth: workW,
                            srcHeight: workH,
                            scale: benchScale,
                            creativity: .balanced,
                            forceStrip512MiB: forceStrip,
                            shouldCancel: { Task.isCancelled }
                        )
                        tilesPerRun = out.totalTiles
                        sumEnc += out.vaeEncGpuMilliseconds
                        sumDit += out.ditGpuMilliseconds
                        sumDec += out.vaeDecGpuMilliseconds
                        runTotals.append(out.totalGpuMilliseconds)
                    }
                } else {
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
                    await engine.setProfilingEnabled(false)
                    for _ in 0..<warmupRuns {
                        try Task.checkCancellation()
                        _ = try await engine.runFullTile(
                            rgbInNCHW: synthRGB,
                            timestep: 0.244,
                            bakedTimestepIndex: 19,
                            forceStrip512MiB: forceStrip
                        )
                    }
                    for _ in 0..<runs {
                        try Task.checkCancellation()
                        let out = try await engine.runFullTile(
                            rgbInNCHW: synthRGB,
                            timestep: 0.244,
                            bakedTimestepIndex: 19,
                            forceStrip512MiB: forceStrip
                        )
                        sumEnc += out.vaeEncGpuMilliseconds
                        sumDit += out.ditGpuMilliseconds
                        sumDec += out.vaeDecGpuMilliseconds
                        runTotals.append(out.totalGpuMilliseconds)
                    }
                }

                // Separate hardware-timestamped profile pass when --profile is requested
                // so precise GPU timestamps never distort uninstrumented latency numbers!
                var capturedProfile: EngineKernelProfile? = await engine.lastKernelProfile()
                if wantProfile {
                    await engine.setProfilingEnabled(true)
                    defer { Task { await engine.setProfilingEnabled(false) } }
                    if let res = customRes {
                        let plan = TileGridPlanner.plan(inputSize: PixelSize(width: res.w, height: res.h), scale: benchScale.rawValue)
                        let workW = plan.workingInputSize.width
                        let workH = plan.workingInputSize.height
                        let synthHWC = [Float](repeating: 0.5, count: workW * workH * 3)
                        _ = try await engine.upscaleRGBImage(
                            srcRGBHWC: synthHWC,
                            srcWidth: workW,
                            srcHeight: workH,
                            scale: benchScale,
                            creativity: .balanced,
                            forceStrip512MiB: forceStrip,
                            shouldCancel: { Task.isCancelled }
                        )
                    } else {
                        let synthRGB = [Float](repeating: 0.5, count: 3 * 1024 * 1024)
                        _ = try await engine.runFullTile(
                            rgbInNCHW: synthRGB,
                            timestep: 0.244,
                            bakedTimestepIndex: 19,
                            forceStrip512MiB: forceStrip
                        )
                    }
                    capturedProfile = await engine.lastKernelProfile()
                    await engine.setProfilingEnabled(false)
                }

                let sortedTotals = runTotals.sorted()
                let meanTot = runTotals.reduce(0.0, +) / Double(runs)
                let medianTot = percentile(sortedTotals, p: 0.50)
                let p95Tot = percentile(sortedTotals, p: 0.95)
                let bestTot = sortedTotals.first ?? 0.0
                let worstTot = sortedTotals.last ?? 0.0
                let variance = runTotals.reduce(0.0) { acc, v in
                    let d = v - meanTot
                    return acc + d * d
                } / Double(max(1, runs - 1))
                let stddevTot = runs > 1 ? sqrt(variance) : 0.0
                let cvPct = meanTot > 1e-6 ? (stddevTot / meanTot) * 100.0 : 0.0
                let tflops = (56.279 * Double(tilesPerRun)) / (max(1e-6, meanTot) / 1000.0)
                let meanEnc = sumEnc / Double(runs)
                let meanDit = sumDit / Double(runs)
                let meanDec = sumDec / Double(runs)

                var comparisonSummary: BenchComparisonSummary?
                var regressionFailed = false
                if let comparePath = compareBaselinePath {
                    let baseURL = URL(fileURLWithPath: (comparePath as NSString).expandingTildeInPath)
                    let baseData = try Data(contentsOf: baseURL)
                    let basePayload = try CLIBenchmarkBaseline.decode(baseData)
                    guard basePayload.matches(
                        device: hw.deviceName, tier: stats.tierID, heap: stats.heapSizeBytes / (1024 * 1024),
                        workload: workload, tiles: tilesPerRun, runs: runs, warmups: warmupRuns
                    ) else {
                        return emitEarlyError(command: "bench", code: .usageError, message: "Baseline device, tier, heap, workload or sampling differs, or timing data is invalid.")
                    }
                    func makeDelta(_ name: String, _ baseVal: Double, _ curVal: Double) -> BenchDeltaEntry {
                        let dMs = curVal - baseVal
                        let dPct = baseVal > 1e-6 ? (dMs / baseVal) * 100.0 : 0.0
                        return BenchDeltaEntry(metric: name, baselineMs: baseVal, currentMs: curVal, deltaMs: dMs, deltaPercent: dPct)
                    }
                    let stages = [
                        makeDelta("vae_enc", basePayload.meanVaeEncMs, meanEnc),
                        makeDelta("dit_50blk", basePayload.meanDitMs, meanDit),
                        makeDelta("vae_dec", basePayload.meanVaeDecMs, meanDec),
                        makeDelta("total", basePayload.meanTotalMs, meanTot),
                    ]
                    var kernelDeltas: [BenchDeltaEntry] = []
                    if let curProf = capturedProfile, let baseProf = basePayload.kernelProfile {
                        let baseMap = Dictionary(baseProf.buckets.map { ($0.id, $0.gpuMilliseconds) }, uniquingKeysWith: { first, _ in first })
                        for b in curProf.buckets {
                            if let baseMs = baseMap[b.id] {
                                kernelDeltas.append(makeDelta(b.id, baseMs, b.gpuMilliseconds))
                            }
                        }
                        kernelDeltas.sort { abs($0.deltaMs) > abs($1.deltaMs) }
                    }
                    let totDeltaMs = meanTot - basePayload.meanTotalMs
                    let totDeltaPct = basePayload.meanTotalMs > 1e-6 ? (totDeltaMs / basePayload.meanTotalMs) * 100.0 : 0.0
                    let regressed = maxRegressionPct.map { totDeltaPct > $0 } ?? false
                    regressionFailed = regressed
                    comparisonSummary = BenchComparisonSummary(
                        baselinePath: baseURL.path,
                        totalDeltaMs: totDeltaMs,
                        totalDeltaPercent: totDeltaPct,
                        regressed: regressed,
                        stageDeltas: stages,
                        topKernelDeltas: Array(kernelDeltas.prefix(10))
                    )
                }

                let payload = BenchPayload(
                    ditQKPrecision: hw.ditQKPrecision(tierID: stats.tierID),
                    modelPath: modelURL.path,
                    deviceName: hw.deviceName,
                    tierID: stats.tierID,
                    heapMiB: stats.heapSizeBytes / (1024 * 1024),
                    strip512Mode: forceStrip || stats.heapSizeBytes <= 512 * 1024 * 1024,
                    psoArchiveHit: stats.psoArchiveHit,
                    psoCompileMilliseconds: stats.psoCompileMilliseconds,
                    totalInitMilliseconds: stats.totalInitMilliseconds,
                    warmupRuns: warmupRuns,
                    runs: runs,
                    tilesPerRun: tilesPerRun,
                    workload: workload,
                    meanVaeEncMs: meanEnc,
                    meanDitMs: meanDit,
                    meanVaeDecMs: meanDec,
                    meanTotalMs: meanTot,
                    medianTotalMs: medianTot,
                    p95TotalMs: p95Tot,
                    bestTotalMs: bestTot,
                    worstTotalMs: worstTot,
                    stddevTotalMs: stddevTot,
                    cvPercent: cvPct,
                    effectiveTFLOPS: tflops,
                    perRunTotalMs: runTotals,
                    kernelProfile: capturedProfile,
                    comparison: comparisonSummary
                )

                if let savePath = saveBaselinePath {
                    let saveURL = URL(fileURLWithPath: (savePath as NSString).expandingTildeInPath)
                    try FileManager.default.createDirectory(at: saveURL.deletingLastPathComponent(), withIntermediateDirectories: true)
                    let enc = JSONEncoder()
                    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                    try enc.encode(payload).write(to: saveURL, options: .atomic)
                }

                if wantJSON {
                    emitJSON(CLIEnvelope(
                        ok: !regressionFailed,
                        command: "bench",
                        requestID: requestID,
                        result: payload,
                        error: regressionFailed ? "Benchmark regressed beyond --max-regression-pct threshold." : nil
                    ))
                } else {
                    print("Upcello Metal 4.1 Benchmark (\(payload.deviceName)): \(regressionFailed ? "REGRESSION" : "PASS")")
                    print("  Tier: \(payload.tierID) · Heap: \(payload.heapMiB) MiB · Strip512: \(payload.strip512Mode) · Tiles/Run: \(payload.tilesPerRun) · Warmup: \(warmupRuns)")
                    print("  Init: \(payload.totalInitMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms · PSOs: \(payload.psoCompileMilliseconds.formatted(.number.precision(.fractionLength(1)))) ms (MTL4Archive: \(payload.psoArchiveHit ? "HIT" : "MISS"))")
                    print("  Mean (\(runs) runs): \(payload.meanTotalMs.formatted(.number.precision(.fractionLength(2)))) ms (Enc \(payload.meanVaeEncMs.formatted(.number.precision(.fractionLength(2)))) + DiT \(payload.meanDitMs.formatted(.number.precision(.fractionLength(2)))) + Dec \(payload.meanVaeDecMs.formatted(.number.precision(.fractionLength(2)))))")
                    print("  Distribution: p50 \(payload.medianTotalMs.formatted(.number.precision(.fractionLength(2)))) ms · p95 \(payload.p95TotalMs.formatted(.number.precision(.fractionLength(2)))) ms · Best \(payload.bestTotalMs.formatted(.number.precision(.fractionLength(2)))) ms · σ \(payload.stddevTotalMs.formatted(.number.precision(.fractionLength(2)))) ms (CV \(payload.cvPercent.formatted(.number.precision(.fractionLength(2))))%) · \(payload.effectiveTFLOPS.formatted(.number.precision(.fractionLength(2)))) eff. TFLOPS")
                    if let prof = capturedProfile {
                        print("  Telemetry: CBs \(prof.commandBufferCount) · RSS \(prof.peakFootprintMiB.formatted(.number.precision(.fractionLength(1)))) MiB · Metal Alloc \(prof.metalAllocatedMiB.formatted(.number.precision(.fractionLength(1)))) MiB · Thermal \(prof.thermalState) · CounterHeap \(prof.counterHeapUsed ? "MTL4Timestamp" : "off")")
                        if !prof.buckets.isEmpty {
                            print("  Hotspot Kernel Breakdown (MTL4CounterHeap):")
                            for b in prof.buckets.prefix(12) {
                                let namePad = b.id.padding(toLength: 24, withPad: " ", startingAt: 0)
                                let msStr = b.gpuMilliseconds.formatted(.number.precision(.fractionLength(2))).padding(toLength: 8, withPad: " ", startingAt: 0)
                                let pctStr = b.sharePercent.formatted(.number.precision(.fractionLength(1)))
                                let tfStr = b.effectiveTFLOPS.map { " · \($0.formatted(.number.precision(.fractionLength(2)))) TFLOPS" } ?? ""
                                print("    \(namePad) \(msStr) ms  (\(pctStr)%, \(b.dispatchCount)x)\(tfStr)")
                            }
                        }
                    }
                    if let cmp = comparisonSummary {
                        let sign = cmp.totalDeltaMs >= 0 ? "+" : ""
                        print("  Baseline Comparison (\(URL(fileURLWithPath: cmp.baselinePath).lastPathComponent)): \(sign)\(cmp.totalDeltaMs.formatted(.number.precision(.fractionLength(2)))) ms (\(sign)\(cmp.totalDeltaPercent.formatted(.number.precision(.fractionLength(2))))%)")
                        for s in cmp.stageDeltas {
                            let sgn = s.deltaMs >= 0 ? "+" : ""
                            print("    \(s.metric.padding(toLength: 14, withPad: " ", startingAt: 0)) \(s.baselineMs.formatted(.number.precision(.fractionLength(2)))) -> \(s.currentMs.formatted(.number.precision(.fractionLength(2)))) ms (\(sgn)\(s.deltaPercent.formatted(.number.precision(.fractionLength(2))))%)")
                        }
                    }
                    if let savePath = saveBaselinePath {
                        print("  Saved baseline: \(savePath)")
                    }
                }
                return regressionFailed ? UpcelloExitCode.generalError.rawValue : 0
            } catch {
                if wantJSON {
                    emitJSON(CLIEnvelope<BenchPayload>(ok: false, command: "bench", requestID: requestID, result: nil, error: error.localizedDescription))
                } else {
                    writeStderr("upcello bench error: \(error.localizedDescription)\n")
                }
                return mapExitCode(for: error).rawValue
            }

        case "--help", "-h", "help":
            printUsage()
            return 0

        default:
            writeStderr("Unknown command '\(command)'. Run 'upcello --help' for usage.\n")
            return UpcelloExitCode.usageError.rawValue
        }
    }

    private static func normalizeArguments(_ rawArgs: [String]) -> [String] {
        var out: [String] = []
        out.reserveCapacity(rawArgs.count)
        var afterTerminator = false
        for tok in rawArgs {
            if afterTerminator {
                out.append(tok)
                continue
            }
            if tok == "--" {
                afterTerminator = true
                out.append(tok)
                continue
            }
            if tok.hasPrefix("--"), let eqIdx = tok.firstIndex(of: "=") {
                let key = String(tok[..<eqIdx])
                let val = String(tok[tok.index(after: eqIdx)...])
                out.append(key)
                out.append(val)
            } else {
                out.append(tok)
            }
        }
        return out
    }

    private static func extractPositionals(
        from args: [String],
        startingAt start: Int,
        valueFlags: Set<String>
    ) -> [String] {
        var out: [String] = []
        var i = start
        var afterTerminator = false
        while i < args.count {
            let tok = args[i]
            if afterTerminator {
                out.append(tok)
                i += 1
                continue
            }
            if tok == "--" {
                afterTerminator = true
                i += 1
                continue
            }
            if valueFlags.contains(tok) {
                i += 2
                continue
            }
            if tok.hasPrefix("-") {
                i += 1
                continue
            }
            out.append(tok)
            i += 1
        }
        return out
    }

    private static func parseFormatFlag(_ raw: String?) -> (UpcelloImageFormat?, Int?) {
        guard let raw else { return (nil, nil) }
        switch raw.lowercased() {
        case "png": return (.png, nil)
        case "png16": return (.png, 16)
        case "jpg", "jpeg": return (.jpeg, 8)
        case "heic", "heif": return (.heic, 8)
        case "tif", "tiff": return (.tiff, nil)
        case "tiff16": return (.tiff, 16)
        default: return (UpcelloImageFormat(rawValue: raw.lowercased()), nil)
        }
    }

    private static func mapExitCode(for error: Error) -> UpcelloExitCode {
        if error is CancellationError {
            return .cancelled
        }
        if case UpcelloEngineError.cancelled = error {
            return .cancelled
        }
        if case EngineHostLeaseError.leaseBusy = error {
            return .tempFail
        }
        if let imgErr = error as? UpcelloImageIOError {
            switch imgErr {
            case .cannotOpenSource, .missingPrimaryImage: return .noInput
            case .encodeDestinationFailed, .encodeFinalizeFailed: return .cantCreate
            case .thermalPauseRequired: return .tempFail
            default: return .ioError
            }
        }
        if let msErr = error as? ModelStoreError {
            switch msErr {
            case .unknownModelID: return .usageError
            case .modelNotInstalled: return .unavailable
            case .admissionDenied: return .cantCreate
            default: return .ioError
            }
        }
        let nsErr = error as NSError
        if (nsErr.domain == NSPOSIXErrorDomain && (nsErr.code == Int(EACCES) || nsErr.code == Int(EPERM)))
            || (nsErr.domain == NSCocoaErrorDomain && (nsErr.code == NSFileReadNoPermissionError || nsErr.code == NSFileWriteNoPermissionError)) {
            return .noPerm
        }
        if nsErr.domain == NSCocoaErrorDomain && nsErr.code == NSFileReadNoSuchFileError {
            return .noInput
        }
        return .generalError
    }

    private static func writeStderr(_ message: String) {
        if let data = message.data(using: .utf8) {
            try? FileHandle.standardError.write(contentsOf: data)
        }
    }

    private static func printUsage() {
        print("upcello \(productVersion) — local AI image super-resolution for Apple Silicon (Metal 4.1)\n")
        print("Commands:")
        for spec in UpcelloCommandTree.commands {
            let padded = spec.name.padding(toLength: 14, withPad: " ", startingAt: 0)
            print("  \(padded) \(spec.summary)")
        }
        print("\nRun 'upcello capabilities --json' for the complete machine-readable v1 schema.")
    }

    private static func emitJSON<T: Encodable>(_ value: T) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        if let data = try? encoder.encode(value), let text = String(data: data, encoding: .utf8) {
            print(text)
        }
    }

    private static func emitJSONCompactLine<T: Encodable>(_ value: T) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        if var data = try? encoder.encode(value) {
            // Pipe consumers need each progress event at its tile boundary, even
            // when stdout uses block buffering. Write the whole line together.
            data.append(0x0A)
            try? FileHandle.standardOutput.write(contentsOf: data)
        }
    }

    private static func emitNDJSON(_ event: CLINDJSONEvent) {
        emitJSONCompactLine(event)
    }
}
