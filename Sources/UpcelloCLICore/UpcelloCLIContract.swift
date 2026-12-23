import Foundation

/// Standard BSD / sysexits.h exit codes per Upcello CLI v1 machine contract (`docs/DESIGN_SYSTEM.md`).
public enum UpcelloExitCode: Int32, Sendable {
    case ok = 0
    case generalError = 1
    case usageError = 2
    case noInput = 66
    case unavailable = 69
    case cantCreate = 73
    case ioError = 74
    case tempFail = 75      // e.g. GPU EngineHostLease held by another Upcello process
    case noPerm = 77
    case cancelled = 130
    case terminated = 143
}

public struct CLIResponseMeta: Codable, Equatable, Sendable {
    public let version: String
    public let timestampISO8601: String

    public init(version: String, timestamp: Date = Date()) {
        self.version = version
        self.timestampISO8601 = ISO8601DateFormatter().string(from: timestamp)
    }
}

public struct CLIEnvelope<T: Codable & Sendable>: Codable, Sendable {
    public let schemaVersion: Int
    public let ok: Bool
    public let command: String
    public let requestID: String
    public let result: T?
    public let error: String?
    public let warnings: [String]
    public let meta: CLIResponseMeta

    public init(
        schemaVersion: Int = 1,
        ok: Bool,
        command: String,
        requestID: String = UUID().uuidString,
        result: T?,
        error: String? = nil,
        warnings: [String] = [],
        version: String = UpcelloCLIRunner.productVersion
    ) {
        self.schemaVersion = schemaVersion
        self.ok = ok
        self.command = command
        self.requestID = requestID
        self.result = result
        self.error = error
        self.warnings = warnings
        self.meta = CLIResponseMeta(version: version)
    }
}

public struct CLINDJSONResultEnvelope<T: Codable & Sendable>: Codable, Sendable {
    public let event: String
    public let schemaVersion: Int
    public let ok: Bool
    public let command: String
    public let requestID: String
    public let result: T?
    public let error: String?
    public let warnings: [String]
    public let meta: CLIResponseMeta

    public init(
        ok: Bool,
        command: String,
        requestID: String,
        result: T?,
        error: String? = nil,
        warnings: [String] = [],
        version: String = UpcelloCLIRunner.productVersion
    ) {
        self.event = "result"
        self.schemaVersion = 1
        self.ok = ok
        self.command = command
        self.requestID = requestID
        self.result = result
        self.error = error
        self.warnings = warnings
        self.meta = CLIResponseMeta(version: version)
    }
}

public struct CLINDJSONEvent: Codable, Sendable {
    public let schemaVersion: Int
    public let event: String // "started" | "model_loading" | "tile_completed" | "output_published" | "result" | "error"
    public let requestID: String
    public let command: String
    public let timestampISO8601: String
    public let inputPath: String?
    public let outputPath: String?
    public let itemIndex: Int?
    public let totalItems: Int?
    public let completedTiles: Int?
    public let totalTiles: Int?
    public let tileGpuMilliseconds: Double?
    public let message: String?

    public init(
        event: String,
        requestID: String,
        command: String,
        inputPath: String? = nil,
        outputPath: String? = nil,
        itemIndex: Int? = nil,
        totalItems: Int? = nil,
        completedTiles: Int? = nil,
        totalTiles: Int? = nil,
        tileGpuMilliseconds: Double? = nil,
        message: String? = nil
    ) {
        self.schemaVersion = 1
        self.event = event
        self.requestID = requestID
        self.command = command
        self.timestampISO8601 = ISO8601DateFormatter().string(from: Date())
        self.inputPath = inputPath
        self.outputPath = outputPath
        self.itemIndex = itemIndex
        self.totalItems = totalItems
        self.completedTiles = completedTiles
        self.totalTiles = totalTiles
        self.tileGpuMilliseconds = tileGpuMilliseconds
        self.message = message
    }
}

public struct CLIOptionSpec: Codable, Equatable, Sendable {
    public let flags: [String]
    public let valueHint: String?
    public let summary: String
}

public struct CLICommandSpec: Codable, Equatable, Sendable {
    public let name: String
    public let usage: String
    public let summary: String
    public let options: [CLIOptionSpec]
}

public struct CLICapabilitiesPayload: Codable, Equatable, Sendable {
    public let product: String
    public let version: String
    public let schemaVersion: Int
    public let formats: [String]
    public let scales: [Int]
    public let creativityRange: [Int]
    public let maxOutputSidePx: Int
    public let commands: [CLICommandSpec]
}

public enum UpcelloCommandTree {
    public static let commands: [CLICommandSpec] = [
        CLICommandSpec(
            name: "upscale",
            usage: "upcello upscale <input> -o <output> [--model <path|studio>] [--scale 1|2|4] [--creativity 0..8] [--format png|png16|jpeg|heic|tiff|tiff16] [--bit-depth 8|16] [--strip-gps] [--no-iptc-ai-tag] [--srgb-reference] [--strip-512] [--json|--ndjson]",
            summary: "Super-resolve a single image locally on Apple Silicon (Metal 4.1)",
            options: [
                CLIOptionSpec(flags: ["-o", "--out", "--output"], valueHint: "<path>", summary: "Output image file path"),
                CLIOptionSpec(flags: ["-m", "--model"], valueHint: "<path|studio>", summary: "Studio UPCM v1 file or installed Studio ID"),
                CLIOptionSpec(flags: ["-s", "--scale"], valueHint: "1|2|4", summary: "Upscale factor (default: 4)"),
                CLIOptionSpec(flags: ["-c", "--creativity"], valueHint: "0..8", summary: "Creativity level (0 Faithful .. 4 Balanced .. 8 Reimagined)"),
                CLIOptionSpec(flags: ["--format"], valueHint: "png|png16|jpeg|heic|tiff|tiff16", summary: "Explicit output format"),
                CLIOptionSpec(flags: ["--bit-depth"], valueHint: "8|16", summary: "Output bit depth for PNG/TIFF"),
                CLIOptionSpec(flags: ["--strip-gps"], valueHint: nil, summary: "Strip GPS location metadata on export"),
                CLIOptionSpec(flags: ["--no-iptc-ai-tag"], valueHint: nil, summary: "Omit IPTC DigitalSourceType compositeWithTrainedAlgorithmicMedia tag"),
                CLIOptionSpec(flags: ["--srgb-reference"], valueHint: nil, summary: "Force strict sRGB color space instead of preserving wide-gamut ICC"),
                CLIOptionSpec(flags: ["--strip-512"], valueHint: nil, summary: "Force 512 MiB iOS strip-tiled VAE mode"),
                CLIOptionSpec(flags: ["--json", "--ndjson"], valueHint: nil, summary: "Emit v1 JSON envelope or NDJSON streaming events"),
            ]
        ),
        CLICommandSpec(
            name: "preview",
            usage: "upcello preview <input> -o <output> [--crop <x,y>] [--model <path|studio>] [--scale 1|2|4] [--creativity 0..8] [--format png|png16|jpeg|heic|tiff|tiff16] [--bit-depth 8|16] [--strip-gps] [--no-iptc-ai-tag] [--srgb-reference] [--strip-512] [--json]",
            summary: "Render a single 1024x1024 preview crop tile before committing to a full render",
            options: [
                CLIOptionSpec(flags: ["-o", "--out", "--output"], valueHint: "<path>", summary: "Output preview image path"),
                CLIOptionSpec(flags: ["--crop"], valueHint: "<x,y>", summary: "Top-left crop origin in input pixel coordinates (defaults to center)"),
                CLIOptionSpec(flags: ["-m", "--model"], valueHint: "<path|studio>", summary: "Studio UPCM v1 file or installed Studio ID"),
                CLIOptionSpec(flags: ["-s", "--scale"], valueHint: "1|2|4", summary: "Upscale factor (default: 4)"),
                CLIOptionSpec(flags: ["-c", "--creativity"], valueHint: "0..8", summary: "Creativity level (default: 4)"),
                CLIOptionSpec(flags: ["--format"], valueHint: "png|png16|jpeg|heic|tiff|tiff16", summary: "Explicit output format"),
                CLIOptionSpec(flags: ["--bit-depth"], valueHint: "8|16", summary: "Output bit depth for PNG/TIFF"),
                CLIOptionSpec(flags: ["--strip-gps"], valueHint: nil, summary: "Strip GPS location metadata on export"),
                CLIOptionSpec(flags: ["--no-iptc-ai-tag"], valueHint: nil, summary: "Omit IPTC DigitalSourceType tag"),
                CLIOptionSpec(flags: ["--srgb-reference"], valueHint: nil, summary: "Force strict sRGB color space"),
                CLIOptionSpec(flags: ["--strip-512"], valueHint: nil, summary: "Force 512 MiB iOS strip-tiled VAE mode"),
                CLIOptionSpec(flags: ["--json"], valueHint: nil, summary: "Emit v1 JSON envelope"),
            ]
        ),
        CLICommandSpec(
            name: "batch",
            usage: "upcello batch <input-dir-or-files...> --out-dir <dir> [--recursive] [--model <path|studio>] [--scale 1|2|4] [--creativity 0..8] [--format ...] [--bit-depth 8|16] [--strip-gps] [--no-iptc-ai-tag] [--srgb-reference] [--strip-512] [--json|--ndjson]",
            summary: "Batch-upscale a folder or list of images under one loaded model and exclusive GPU lease",
            options: [
                CLIOptionSpec(flags: ["-o", "--out-dir"], valueHint: "<dir>", summary: "Destination directory for upscaled outputs"),
                CLIOptionSpec(flags: ["--recursive", "-r"], valueHint: nil, summary: "Recurse into subdirectories"),
                CLIOptionSpec(flags: ["-m", "--model"], valueHint: "<path|studio>", summary: "Studio UPCM v1 file or installed Studio ID"),
                CLIOptionSpec(flags: ["-s", "--scale"], valueHint: "1|2|4", summary: "Upscale factor (default: 4)"),
                CLIOptionSpec(flags: ["-c", "--creativity"], valueHint: "0..8", summary: "Creativity level (default: 4)"),
                CLIOptionSpec(flags: ["--format"], valueHint: "png|png16|jpeg|heic|tiff|tiff16", summary: "Override output format for all items"),
                CLIOptionSpec(flags: ["--bit-depth"], valueHint: "8|16", summary: "Output bit depth for PNG/TIFF"),
                CLIOptionSpec(flags: ["--strip-gps"], valueHint: nil, summary: "Strip GPS location metadata"),
                CLIOptionSpec(flags: ["--no-iptc-ai-tag"], valueHint: nil, summary: "Omit IPTC DigitalSourceType tag"),
                CLIOptionSpec(flags: ["--srgb-reference"], valueHint: nil, summary: "Force strict sRGB color space"),
                CLIOptionSpec(flags: ["--strip-512"], valueHint: nil, summary: "Force 512 MiB iOS strip-tiled VAE mode"),
                CLIOptionSpec(flags: ["--json", "--ndjson"], valueHint: nil, summary: "Emit v1 JSON summary or NDJSON streaming events"),
            ]
        ),
        CLICommandSpec(
            name: "models",
            usage: "upcello models <list|install|verify|remove|default> [studio] [--verify-sha] [--allow-cellular] [--json]",
            summary: "List, download (resumable with SHA-256 verification), verify, or remove the Studio model",
            options: [
                CLIOptionSpec(flags: ["--verify-sha"], valueHint: nil, summary: "Compute full streaming SHA-256 while listing"),
                CLIOptionSpec(flags: ["--allow-cellular"], valueHint: nil, summary: "Permit multi-GB model downloads over cellular / Low Data networks"),
                CLIOptionSpec(flags: ["--json"], valueHint: nil, summary: "Emit v1 JSON envelope"),
            ]
        ),
        CLICommandSpec(
            name: "doctor",
            usage: "upcello doctor [--json]",
            summary: "Inspect Apple10+ Metal 4.1 hardware floor, memory tier, and active GPU lease",
            options: [
                CLIOptionSpec(flags: ["--json"], valueHint: nil, summary: "Emit v1 JSON envelope"),
            ]
        ),
        CLICommandSpec(
            name: "bench",
            usage: "upcello bench [<model-or-tier>] [--model <path|studio>] [--runs N] [--warmup N] [--profile] [--save-baseline path] [--compare path [--max-regression-pct pct]] [--resolution WxH] [--scale 1|2|4] [--strip-512] [--no-pso-cache] [--json]",
            summary: "Measure MTL4Archive PSO startup and Metal 4.1 GPU inference latency",
            options: [
                CLIOptionSpec(flags: ["-m", "--model"], valueHint: "<path|studio>", summary: "Studio UPCM v1 file or installed Studio ID"),
                CLIOptionSpec(flags: ["--runs", "--iterations"], valueHint: "<N>", summary: "Number of timed runs (default: 3)"),
                CLIOptionSpec(flags: ["--warmup"], valueHint: "<N>", summary: "Number of unmeasured warmup runs before timing (default: 1)"),
                CLIOptionSpec(flags: ["--profile"], valueHint: nil, summary: "Capture per-kernel Metal 4 MTL4CounterHeap GPU timestamps and hotspot table"),
                CLIOptionSpec(flags: ["--save-baseline"], valueHint: "<path.json>", summary: "Save benchmark + kernel profile JSON baseline for regression comparison"),
                CLIOptionSpec(flags: ["--compare"], valueHint: "<baseline.json>", summary: "Compare against a saved JSON baseline and print stage/kernel deltas"),
                CLIOptionSpec(flags: ["--max-regression-pct"], valueHint: "<pct>", summary: "Fail with non-zero exit if mean total GPU time regresses past percentage"),
                CLIOptionSpec(flags: ["--resolution"], valueHint: "<WxH>", summary: "Optional input resolution (e.g. 512x512 or 1024) for tiled upscale benchmark"),
                CLIOptionSpec(flags: ["--scale", "-s"], valueHint: "1|2|4", summary: "Upscale factor when --resolution is set (default: 4)"),
                CLIOptionSpec(flags: ["--strip-512"], valueHint: nil, summary: "Force 512 MiB strip-tiled VAE mode"),
                CLIOptionSpec(flags: ["--no-pso-cache"], valueHint: nil, summary: "Bypass MTL4Archive disk cache for cold compile measurement"),
                CLIOptionSpec(flags: ["--json"], valueHint: nil, summary: "Emit v1 JSON envelope"),
            ]
        ),
        CLICommandSpec(
            name: "mcp",
            usage: "upcello mcp --allow-dir <path> [--allow-dir <path>...]",
            summary: "Run stdio JSON-RPC 2.0 MCP server for AI agents with strict allowlisted directory sandboxing",
            options: [
                CLIOptionSpec(flags: ["--allow-dir"], valueHint: "<dir>", summary: "Repeatable allowlisted directory for image reads and writes"),
            ]
        ),
        CLICommandSpec(
            name: "capabilities",
            usage: "upcello capabilities [--json]",
            summary: "Print machine-readable CLI schema, supported formats, scales, and options",
            options: [
                CLIOptionSpec(flags: ["--json"], valueHint: nil, summary: "Emit v1 JSON envelope"),
            ]
        ),
        CLICommandSpec(
            name: "completions",
            usage: "upcello completions <zsh|bash|fish>",
            summary: "Generate shell completion script from declarative UpcelloCommandTree",
            options: []
        ),
        CLICommandSpec(
            name: "smoke",
            usage: "upcello smoke [--bench] [--json]",
            summary: "Run live Metal 4.1 W8A8, W4A16(UE8M0), and exact erf GELU GPU self-check",
            options: [
                CLIOptionSpec(flags: ["--bench"], valueHint: nil, summary: "Include matmul throughput benchmark"),
                CLIOptionSpec(flags: ["--json"], valueHint: nil, summary: "Emit v1 JSON envelope"),
            ]
        ),
        CLICommandSpec(
            name: "verify-upcm",
            usage: "upcello verify-upcm <file> [--w8 T] [--w4 T] [--json]",
            summary: "Verify UPCM v1 header, alignment, and optional zero-copy GPU matmul parity",
            options: [
                CLIOptionSpec(flags: ["--w8"], valueHint: "<tensor>", summary: "Verify zero-copy W8A8 matmul parity on named tensor"),
                CLIOptionSpec(flags: ["--w4"], valueHint: "<tensor>", summary: "Verify zero-copy W4 matmul parity on named tensor"),
                CLIOptionSpec(flags: ["--json"], valueHint: nil, summary: "Emit v1 JSON envelope"),
            ]
        ),
        CLICommandSpec(
            name: "bench-dit",
            usage: "upcello bench-dit <model.upcello> [--runs N] [--t T] [--tidx IDX] [--json]",
            summary: "Benchmark standalone 50-block DiT forward pass on a 128x128x16 latent",
            options: [
                CLIOptionSpec(flags: ["--runs"], valueHint: "<N>", summary: "Number of timed runs"),
                CLIOptionSpec(flags: ["--t"], valueHint: "<float>", summary: "Flow timestep"),
                CLIOptionSpec(flags: ["--tidx"], valueHint: "<0..25>", summary: "Baked timestep index"),
                CLIOptionSpec(flags: ["--json"], valueHint: nil, summary: "Emit v1 JSON envelope"),
            ]
        ),
        CLICommandSpec(
            name: "bench-vae",
            usage: "upcello bench-vae <model.upcello> [--runs N] [--strip-512] [--json]",
            summary: "Benchmark standalone FLUX.1 VAE Encoder and Decoder on a 1024x1024 tile",
            options: [
                CLIOptionSpec(flags: ["--runs"], valueHint: "<N>", summary: "Number of timed runs"),
                CLIOptionSpec(flags: ["--strip-512"], valueHint: nil, summary: "Force 512 MiB strip-tiled VAE heap"),
                CLIOptionSpec(flags: ["--json"], valueHint: nil, summary: "Emit v1 JSON envelope"),
            ]
        ),
        CLICommandSpec(
            name: "bench-tile",
            usage: "upcello bench-tile <model.upcello> [--rgb-in <f32>] [--out-rgb <f32>] [--t T] [--tidx IDX] [--strip-512] [--json]",
            summary: "Run a single 1024x1024 NCHW FP32 tile for oracle parity and latency evaluation",
            options: [
                CLIOptionSpec(flags: ["--rgb-in"], valueHint: "<file.f32>", summary: "Raw 3x1024x1024 FP32 input tensor"),
                CLIOptionSpec(flags: ["--out-rgb"], valueHint: "<file.f32>", summary: "Raw 3x1024x1024 FP32 output tensor path"),
                CLIOptionSpec(flags: ["--t"], valueHint: "<float>", summary: "Flow timestep"),
                CLIOptionSpec(flags: ["--tidx"], valueHint: "<0..25>", summary: "Baked timestep index"),
                CLIOptionSpec(flags: ["--strip-512"], valueHint: nil, summary: "Force 512 MiB strip-tiled VAE heap"),
                CLIOptionSpec(flags: ["--json"], valueHint: nil, summary: "Emit v1 JSON envelope"),
            ]
        ),
        CLICommandSpec(
            name: "version",
            usage: "upcello version [--json]",
            summary: "Print CLI version",
            options: [
                CLIOptionSpec(flags: ["--json"], valueHint: nil, summary: "Emit v1 JSON envelope"),
            ]
        ),
    ]

    public static func capabilities(version: String) -> CLICapabilitiesPayload {
        CLICapabilitiesPayload(
            product: "Upcello",
            version: version,
            schemaVersion: 1,
            formats: ["png", "png16", "jpeg", "heic", "tiff", "tiff16"],
            scales: [1, 2, 4],
            creativityRange: [0, 8],
            maxOutputSidePx: 8192,
            commands: commands
        )
    }

    public static func completionScript(for shell: String) -> String? {
        let names = commands.map(\.name).joined(separator: " ")
        switch shell.lowercased() {
        case "zsh":
            let entries = commands.map { "'\($0.name):\($0.summary.replacingOccurrences(of: "'", with: ""))'" }.joined(separator: "\n    ")
            return """
            #compdef upcello
            _upcello() {
              local -a commands
              commands=(
                \(entries)
              )
              _describe 'command' commands
            }
            compdef _upcello upcello
            """
        case "bash":
            return """
            _upcello_completions() {
              local cur="${COMP_WORDS[COMP_CWORD]}"
              if [[ $COMP_CWORD -eq 1 ]]; then
                COMPREPLY=( $(compgen -W "\(names)" -- "$cur") )
              fi
            }
            complete -F _upcello_completions upcello
            """
        case "fish":
            return commands.map {
                "complete -c upcello -n '__fish_use_subcommand' -a '\($0.name)' -d '\($0.summary.replacingOccurrences(of: "'", with: ""))'"
            }.joined(separator: "\n")
        default:
            return nil
        }
    }
}

/// Shared fields of saved CLI runs and the curated single-tile Mac receipts.
/// Historical profiles omit some counters, so only decode the values used in deltas.
public struct CLIBenchmarkBaseline: Codable, Sendable {
    struct Profile: Codable, Sendable {
        struct Bucket: Codable, Sendable {
            let id: String
            let gpuMilliseconds: Double
        }
        let buckets: [Bucket]
    }
    let deviceName: String
    let tierID: UInt32
    let heapMiB: UInt64
    let strip512Mode: Bool
    let workload: String?
    let tilesPerRun: Int?
    let runs: Int
    let warmupRuns: Int
    let meanVaeEncMs: Double
    let meanDitMs: Double
    let meanVaeDecMs: Double
    let meanTotalMs: Double
    let kernelProfile: Profile?

    public static func decode(_ data: Data) throws -> Self {
        let decoder = JSONDecoder()
        if let envelope = try? decoder.decode(CLIEnvelope<Self>.self, from: data) {
            guard envelope.ok, envelope.command == "bench", let result = envelope.result else {
                throw CocoaError(.fileReadCorruptFile)
            }
            return result
        }
        return try decoder.decode(Self.self, from: data)
    }

    public func matches(
        device: String, tier: UInt32, heap: UInt64, workload: String, tiles: Int, runs: Int, warmups: Int
    ) -> Bool {
        deviceName == device && tierID == tier && heapMiB == heap && strip512Mode == (heap == 512)
            && (self.workload ?? "tile-1024") == workload && (tilesPerRun ?? 1) == tiles
            && self.runs == runs && warmupRuns == warmups
            && [meanVaeEncMs, meanDitMs, meanVaeDecMs, meanTotalMs].allSatisfy { $0.isFinite && $0 > 0 }
    }
}
