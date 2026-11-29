import Foundation
import UpcelloCore
import UpcelloDesktopCore
import UpcelloEngine
import UpcelloPolicies

/// Strict fail-closed filesystem path allowlist for the `upcello mcp` stdio server.
public struct MCPDirectoryAllowlist: Sendable {
    public let canonicalRoots: [URL]

    public init(directories: [URL]) {
        self.canonicalRoots = directories.map { $0.resolvingSymlinksInPath().standardizedFileURL }
    }

    /// Returns canonicalized URL iff the target path (and its real symlink-resolved parent/file)
    /// resides inside at least one explicitly allowlisted root directory.
    public func validatePath(_ rawPath: String) -> URL? {
        guard !canonicalRoots.isEmpty else { return nil }
        let expanded = (rawPath as NSString).expandingTildeInPath
        let rawURL = URL(fileURLWithPath: expanded).standardizedFileURL
        // Walk up to the nearest existing ancestor so symlinks anywhere in the prefix are resolved even for deep non-existent outputs.
        var cursor = rawURL
        var trailingComponents: [String] = []
        let fm = FileManager.default
        while !fm.fileExists(atPath: cursor.path) {
            let parent = cursor.deletingLastPathComponent()
            if parent.path == cursor.path { break }
            trailingComponents.append(cursor.lastPathComponent)
            cursor = parent
        }
        var resolved = cursor.resolvingSymlinksInPath().standardizedFileURL
        for component in trailingComponents.reversed() {
            resolved.appendPathComponent(component)
        }
        resolved = resolved.standardizedFileURL
        let targetPath = resolved.path
        for root in canonicalRoots {
            let rootPath = root.path.hasSuffix("/") ? root.path : root.path + "/"
            if targetPath == root.path || targetPath.hasPrefix(rootPath) {
                return resolved
            }
        }
        return nil
    }
}

/// Coordinates automatic unloading of `UpcelloInferenceEngine` after an idle grace window
/// (`120 s` default) following `EngineHostLease` release so idle `upcello mcp` daemons do not
/// permanently pin the `768 MiB` GPU activation heap and `4.2–8.1 GB` weight residency on `16 GiB` Macs.
public actor MCPIdleUnloadController {
    private let idleTimeout: Duration
    private let unloadAction: (@Sendable () async -> Void)?
    private var activeInferenceCount: Int = 0
    private var generation: UInt64 = 0
    private var idleTask: Task<Void, Never>?

    public init(
        idleTimeout: Duration = UpcelloMCPServer.defaultIdleUnloadTimeout,
        unloadAction: (@Sendable () async -> Void)? = nil
    ) {
        self.idleTimeout = idleTimeout
        self.unloadAction = unloadAction
    }

    public func beginInferenceActivity() {
        activeInferenceCount += 1
        generation &+= 1
        idleTask?.cancel()
        idleTask = nil
    }

    public func endInferenceActivity() {
        activeInferenceCount = max(0, activeInferenceCount - 1)
        guard activeInferenceCount == 0 else { return }
        scheduleIdleUnload()
    }

    public func cancelAndUnloadNow() async {
        generation &+= 1
        idleTask?.cancel()
        idleTask = nil
        activeInferenceCount = 0
        await executeUnload()
    }

    public func hasPendingIdleUnload() -> Bool {
        if let task = idleTask {
            return !task.isCancelled
        }
        return false
    }

    private func scheduleIdleUnload() {
        idleTask?.cancel()
        generation &+= 1
        let expectedGen = generation
        let timeout = idleTimeout
        idleTask = Task { [weak self] in
            do {
                try await Task.sleep(for: timeout)
            } catch {
                return
            }
            guard let self else { return }
            await self.performUnloadIfStillIdle(expectedGeneration: expectedGen)
        }
    }

    private func performUnloadIfStillIdle(expectedGeneration: UInt64) async {
        guard !Task.isCancelled, activeInferenceCount == 0, generation == expectedGeneration else {
            return
        }
        idleTask = nil
        await executeUnload()
    }

    private func executeUnload() async {
        if let unloadAction {
            await unloadAction()
        } else {
            await UpcelloInferenceEngine.shared.unloadModel()
        }
    }
}

/// Minimal, zero-dependency JSON-RPC 2.0 MCP stdio server (`protocolVersion: 2025-03-26`).
public enum UpcelloMCPServer {
    public static let protocolVersion = "2025-03-26"
    public static let maxIncomingMessageBytes = 16 * 1_048_576 // 16 MiB stdin line ceiling
    public static let defaultIdleUnloadTimeout: Duration = .seconds(120)
    private static let sharedIdleUnloadController = MCPIdleUnloadController(idleTimeout: defaultIdleUnloadTimeout)

    public static func runStdio(
        allowlist: MCPDirectoryAllowlist,
        idleUnloadController: MCPIdleUnloadController? = nil
    ) async -> Int32 {
        let idleController = idleUnloadController ?? sharedIdleUnloadController
        let stdin = FileHandle.standardInput
        var buffer = Data()
        var discardingOversizedLine = false

        while !Task.isCancelled {
            let chunk: Data
            do {
                chunk = try stdin.read(upToCount: 65536) ?? Data()
            } catch {
                break
            }
            if chunk.isEmpty { break }

            if discardingOversizedLine {
                if let nl = chunk.firstIndex(of: 0x0A) {
                    discardingOversizedLine = false
                    buffer = Data(chunk[chunk.index(after: nl)...])
                } else {
                    continue
                }
            } else {
                buffer.append(chunk)
            }

            while let newlineIdx = buffer.firstIndex(of: 0x0A) {
                let lineData = buffer[..<newlineIdx]
                buffer.removeSubrange(...newlineIdx)
                if lineData.count > maxIncomingMessageBytes {
                    if let err = encodeJSONRPCError(id: nil, code: -32600, message: "Invalid Request: message exceeds 16 MiB limit.") {
                        var framed = err
                        framed.append(0x0A)
                        try? FileHandle.standardOutput.write(contentsOf: framed)
                    }
                    continue
                }
                let trimmed = lineData.filter { $0 != 0x0D }
                guard !trimmed.isEmpty else { continue }
                if let responseData = await handleJSONRPCMessage(
                    Data(trimmed),
                    allowlist: allowlist,
                    idleUnloadController: idleController
                ) {
                    var framed = responseData
                    framed.append(0x0A)
                    try? FileHandle.standardOutput.write(contentsOf: framed)
                }
            }

            if buffer.count > maxIncomingMessageBytes {
                buffer.removeAll(keepingCapacity: false)
                discardingOversizedLine = true
                if let err = encodeJSONRPCError(id: nil, code: -32600, message: "Invalid Request: message exceeds 16 MiB limit.") {
                    var framed = err
                    framed.append(0x0A)
                    try? FileHandle.standardOutput.write(contentsOf: framed)
                }
            }
        }
        await idleController.cancelAndUnloadNow()
        return 0
    }

    /// Pure request handler (unit-testable directly without spawning pipes).
    /// Supports both single JSON-RPC 2.0 objects and JSON-RPC 2.0 batch arrays `[...]`.
    public static func handleJSONRPCMessage(
        _ data: Data,
        allowlist: MCPDirectoryAllowlist,
        idleUnloadController: MCPIdleUnloadController? = nil
    ) async -> Data? {
        let idleController = idleUnloadController ?? sharedIdleUnloadController
        let parsed: Any
        do {
            parsed = try JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed])
        } catch {
            return encodeJSONRPCError(id: nil, code: -32700, message: "Parse error: malformed JSON.")
        }

        if let batch = parsed as? [Any] {
            guard !batch.isEmpty else {
                return encodeJSONRPCError(id: nil, code: -32600, message: "Invalid Request: empty JSON-RPC batch.")
            }
            var responses: [Any] = []
            for item in batch {
                if let obj = item as? [String: Any] {
                    if let respObj = await handleSingleRequestObject(obj, allowlist: allowlist, idleController: idleController) {
                        responses.append(respObj)
                    }
                } else {
                    responses.append(makeErrorObject(id: nil, code: -32600, message: "Invalid Request: batch element is not an object."))
                }
            }
            guard !responses.isEmpty else { return nil }
            return try? JSONSerialization.data(withJSONObject: responses, options: [.sortedKeys])
        }

        guard let obj = parsed as? [String: Any] else {
            return encodeJSONRPCError(id: nil, code: -32600, message: "Invalid Request: top-level JSON value must be an object or batch array.")
        }
        guard let respObj = await handleSingleRequestObject(obj, allowlist: allowlist, idleController: idleController) else {
            return nil
        }
        return try? JSONSerialization.data(withJSONObject: respObj, options: [.sortedKeys])
    }

    private static func handleSingleRequestObject(
        _ obj: [String: Any],
        allowlist: MCPDirectoryAllowlist,
        idleController: MCPIdleUnloadController
    ) async -> [String: Any]? {
        let idVal = obj["id"]
        guard let method = obj["method"] as? String, !method.isEmpty else {
            return makeErrorObject(id: idVal, code: -32600, message: "Invalid Request: missing string 'method'.")
        }
        if let ver = obj["jsonrpc"] as? String, ver != "2.0" {
            return makeErrorObject(id: idVal, code: -32600, message: "Invalid Request: jsonrpc must be '2.0'.")
        }
        let isNotification = (idVal == nil)
        let params = (obj["params"] as? [String: Any]) ?? [:]

        switch method {
        case "initialize":
            let result: [String: Any] = [
                "protocolVersion": protocolVersion,
                "capabilities": [
                    "tools": ["listChanged": false],
                ],
                "serverInfo": [
                    "name": "upcello",
                    "version": UpcelloCLIRunner.productVersion,
                ],
            ]
            return isNotification ? nil : makeResultObject(id: idVal, result: result)

        case "notifications/initialized":
            return nil

        case "ping":
            return isNotification ? nil : makeResultObject(id: idVal, result: [String: Any]())

        case "tools/list":
            let result: [String: Any] = ["tools": toolSchemas()]
            return isNotification ? nil : makeResultObject(id: idVal, result: result)

        case "tools/call":
            guard let toolName = params["name"] as? String else {
                return makeErrorObject(id: idVal, code: -32602, message: "Missing tool name.")
            }
            let args = (params["arguments"] as? [String: Any]) ?? [:]
            let toolResult = await executeTool(
                name: toolName,
                arguments: args,
                allowlist: allowlist,
                idleController: idleController
            )
            return isNotification ? nil : makeResultObject(id: idVal, result: toolResult)

        default:
            return isNotification ? nil : makeErrorObject(id: idVal, code: -32601, message: "Method not found: \(method)")
        }
    }

    /// Strict catalog-only model resolver for MCP tools: blocks arbitrary filesystem paths
    /// so untrusted MCP callers can never mmap files outside `--allow-dir` or `ModelStore`.
    private static func resolveMCPModelURL(specifier: String?) async throws -> URL {
        guard let spec = specifier, !spec.isEmpty else {
            return try await ModelStore.shared.resolveModelURL(specifier: nil)
        }
        guard let entry = ModelCatalog.entry(id: spec) else {
            throw NSError(
                domain: "UpcelloMCP",
                code: 403,
                userInfo: [
                    NSLocalizedDescriptionKey: "Access denied: MCP 'model' parameter only accepts registered catalog tier IDs (studio, reference).",
                ]
            )
        }
        return try await ModelStore.shared.resolveModelURL(specifier: entry.id)
    }

    private static func toolSchemas() -> [[String: Any]] {
        let modelSchema: [String: Any] = [
            "type": "string",
            "enum": ["studio", "reference", "kandinsky-sr2-studio", "kandinsky-sr2-reference"],
            "description": "Optional catalog tier ID (studio|reference)",
        ]
        return [
            [
                "name": "upcello_doctor",
                "description": "Check Apple Silicon Metal 4.1 hardware eligibility, memory tier, and active GPU host lease.",
                "inputSchema": ["type": "object", "properties": [String: Any](), "additionalProperties": false],
            ],
            [
                "name": "upcello_list_models",
                "description": "List Upcello UPCM v1 model tiers (studio, reference) and local install status.",
                "inputSchema": ["type": "object", "properties": [String: Any](), "additionalProperties": false],
            ],
            [
                "name": "upcello_upscale_image",
                "description": "Super-resolve an image 1x, 2x, or 4x locally on Metal 4.1. Both inputPath and outputPath must reside inside an --allow-dir root.",
                "inputSchema": [
                    "type": "object",
                    "properties": [
                        "inputPath": ["type": "string", "description": "Input image file path inside allowlisted directory"],
                        "outputPath": ["type": "string", "description": "Output image file path inside allowlisted directory"],
                        "scale": ["type": "integer", "enum": [1, 2, 4], "description": "Upscale factor (default: 4)"],
                        "creativity": ["type": "integer", "minimum": 0, "maximum": 8, "description": "Creativity level 0..8 (default: 4)"],
                        "model": modelSchema,
                        "stripGPS": ["type": "boolean", "description": "Strip GPS metadata on export"],
                    ],
                    "required": ["inputPath", "outputPath"],
                    "additionalProperties": false,
                ],
            ],
            [
                "name": "upcello_preview_crop",
                "description": "Render a single 1024x1024 preview crop tile at optional (cropX, cropY) inside allowlisted directories.",
                "inputSchema": [
                    "type": "object",
                    "properties": [
                        "inputPath": ["type": "string"],
                        "outputPath": ["type": "string"],
                        "scale": ["type": "integer", "enum": [1, 2, 4]],
                        "creativity": ["type": "integer", "minimum": 0, "maximum": 8],
                        "cropX": ["type": "integer"],
                        "cropY": ["type": "integer"],
                        "model": modelSchema,
                        "stripGPS": ["type": "boolean"],
                    ],
                    "required": ["inputPath", "outputPath"],
                    "additionalProperties": false,
                ],
            ],
            [
                "name": "upcello_batch_upscale",
                "description": "Batch-upscale all supported images in inputDirectory into outputDirectory (both must reside inside allowlisted directories).",
                "inputSchema": [
                    "type": "object",
                    "properties": [
                        "inputDirectory": ["type": "string"],
                        "outputDirectory": ["type": "string"],
                        "scale": ["type": "integer", "enum": [1, 2, 4]],
                        "creativity": ["type": "integer", "minimum": 0, "maximum": 8],
                        "recursive": ["type": "boolean"],
                        "model": modelSchema,
                        "stripGPS": ["type": "boolean"],
                    ],
                    "required": ["inputDirectory", "outputDirectory"],
                    "additionalProperties": false,
                ],
            ],
        ]
    }

    private static func executeTool(
        name: String,
        arguments: [String: Any],
        allowlist: MCPDirectoryAllowlist,
        idleController: MCPIdleUnloadController
    ) async -> [String: Any] {
        switch name {
        case "upcello_doctor":
            let payload = UpcelloCLIRunner.doctorPayload()
            return wrapToolPayload(payload, isError: false)

        case "upcello_list_models":
            let statuses = await ModelStore.shared.listStatuses(verifyChecksums: false)
            return wrapToolPayload(statuses, isError: false)

        case "upcello_upscale_image":
            guard let inRaw = arguments["inputPath"] as? String,
                  let outRaw = arguments["outputPath"] as? String else {
                return wrapToolText("Missing required inputPath or outputPath.", isError: true)
            }
            guard let inURL = allowlist.validatePath(inRaw),
                  let outURL = allowlist.validatePath(outRaw) else {
                return wrapToolText("Access denied: inputPath and outputPath must both be inside an --allow-dir directory.", isError: true)
            }
            let scale = UpscaleFactor(rawValue: (arguments["scale"] as? Int) ?? 4) ?? .x4
            let creativity = CreativityLevel(clamping: (arguments["creativity"] as? Int) ?? 4)
            let stripGPS = (arguments["stripGPS"] as? Bool) ?? false
            let modelSpec = arguments["model"] as? String
            await idleController.beginInferenceActivity()
            var lease: EngineHostLease?
            do {
                let modelURL = try await resolveMCPModelURL(specifier: modelSpec)
                let acquired = try await EngineHostLease.acquireAsync(hostKind: "upcello-mcp")
                lease = acquired
                let summary = try await UpcelloImagePipeline.upscaleFile(
                    inputURL: inURL,
                    outputURL: outURL,
                    modelURL: modelURL,
                    scale: scale,
                    creativity: creativity,
                    metadataPolicy: MetadataExportPolicy(stripGPS: stripGPS)
                )
                acquired.release()
                lease = nil
                await idleController.endInferenceActivity()
                return wrapToolPayload(summary, isError: false)
            } catch {
                lease?.release()
                await idleController.endInferenceActivity()
                return wrapToolText("upcello_upscale_image failed: \(error.localizedDescription)", isError: true)
            }

        case "upcello_preview_crop":
            guard let inRaw = arguments["inputPath"] as? String,
                  let outRaw = arguments["outputPath"] as? String else {
                return wrapToolText("Missing required inputPath or outputPath.", isError: true)
            }
            guard let inURL = allowlist.validatePath(inRaw),
                  let outURL = allowlist.validatePath(outRaw) else {
                return wrapToolText("Access denied: paths must be inside an --allow-dir directory.", isError: true)
            }
            let scale = UpscaleFactor(rawValue: (arguments["scale"] as? Int) ?? 4) ?? .x4
            let creativity = CreativityLevel(clamping: (arguments["creativity"] as? Int) ?? 4)
            let cropX = arguments["cropX"] as? Int
            let cropY = arguments["cropY"] as? Int
            let stripGPS = (arguments["stripGPS"] as? Bool) ?? false
            let modelSpec = arguments["model"] as? String
            await idleController.beginInferenceActivity()
            var lease: EngineHostLease?
            do {
                let modelURL = try await resolveMCPModelURL(specifier: modelSpec)
                let acquired = try await EngineHostLease.acquireAsync(hostKind: "upcello-mcp")
                lease = acquired
                let summary = try await UpcelloImagePipeline.previewCrop(
                    inputURL: inURL,
                    outputURL: outURL,
                    modelURL: modelURL,
                    scale: scale,
                    creativity: creativity,
                    cropOriginX: cropX,
                    cropOriginY: cropY,
                    metadataPolicy: MetadataExportPolicy(stripGPS: stripGPS)
                )
                acquired.release()
                lease = nil
                await idleController.endInferenceActivity()
                return wrapToolPayload(summary, isError: false)
            } catch {
                lease?.release()
                await idleController.endInferenceActivity()
                return wrapToolText("upcello_preview_crop failed: \(error.localizedDescription)", isError: true)
            }

        case "upcello_batch_upscale":
            guard let inDirRaw = arguments["inputDirectory"] as? String,
                  let outDirRaw = arguments["outputDirectory"] as? String else {
                return wrapToolText("Missing required inputDirectory or outputDirectory.", isError: true)
            }
            guard let inDirURL = allowlist.validatePath(inDirRaw),
                  let outDirURL = allowlist.validatePath(outDirRaw) else {
                return wrapToolText("Access denied: inputDirectory and outputDirectory must be inside an --allow-dir directory.", isError: true)
            }
            let scale = UpscaleFactor(rawValue: (arguments["scale"] as? Int) ?? 4) ?? .x4
            let creativity = CreativityLevel(clamping: (arguments["creativity"] as? Int) ?? 4)
            let recursive = (arguments["recursive"] as? Bool) ?? false
            let stripGPS = (arguments["stripGPS"] as? Bool) ?? false
            let modelSpec = arguments["model"] as? String
            await idleController.beginInferenceActivity()
            do {
                let modelURL = try await resolveMCPModelURL(specifier: modelSpec)
                let discovered = BatchQueueCoordinator.discoverImages(
                    from: [inDirURL],
                    recursive: recursive,
                    resolvingSymlinks: true,
                    excludingDirectory: outDirURL
                )
                // Enforce per-file allowlist check after symlink resolution so symlinks inside
                // an allowed directory can never escape to read external files!
                var safeImages: [URL] = []
                safeImages.reserveCapacity(discovered.count)
                for candidate in discovered {
                    guard let validated = allowlist.validatePath(candidate.path) else {
                        await idleController.endInferenceActivity()
                        return wrapToolText(
                            "Access denied: symlink or file '\(candidate.lastPathComponent)' resolves outside --allow-dir.",
                            isError: true
                        )
                    }
                    safeImages.append(validated)
                }
                let cfg = BatchUpscaleConfiguration(
                    modelURL: modelURL,
                    outputDirectory: outDirURL,
                    inputRootDirectory: inDirURL,
                    scale: scale,
                    creativity: creativity,
                    metadataPolicy: MetadataExportPolicy(stripGPS: stripGPS)
                )
                let summary = try await BatchQueueCoordinator.run(inputs: safeImages, config: cfg, hostKind: "upcello-mcp")
                await idleController.endInferenceActivity()
                return wrapToolPayload(summary, isError: false)
            } catch {
                await idleController.endInferenceActivity()
                return wrapToolText("upcello_batch_upscale failed: \(error.localizedDescription)", isError: true)
            }

        default:
            return wrapToolText("Unknown MCP tool '\(name)'.", isError: true)
        }
    }

    private static func wrapToolPayload<T: Encodable>(_ value: T, isError: Bool) -> [String: Any] {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        enc.dateEncodingStrategy = .iso8601
        let text = (try? enc.encode(value)).flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
        return wrapToolText(text, isError: isError)
    }

    private static func wrapToolText(_ text: String, isError: Bool) -> [String: Any] {
        [
            "content": [
                ["type": "text", "text": text],
            ],
            "isError": isError,
        ]
    }

    private static func makeResultObject(id: Any?, result: [String: Any]) -> [String: Any] {
        var msg: [String: Any] = ["jsonrpc": "2.0", "result": result]
        if let id { msg["id"] = id }
        return msg
    }

    private static func makeErrorObject(id: Any?, code: Int, message: String) -> [String: Any] {
        [
            "jsonrpc": "2.0",
            "id": id ?? NSNull(),
            "error": ["code": code, "message": message],
        ]
    }

    private static func encodeJSONRPCError(id: Any?, code: Int, message: String) -> Data? {
        try? JSONSerialization.data(withJSONObject: makeErrorObject(id: id, code: code, message: message), options: [.sortedKeys])
    }
}
