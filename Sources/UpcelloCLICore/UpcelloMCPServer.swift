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

/// Minimal, zero-dependency JSON-RPC 2.0 MCP stdio server (`protocolVersion: 2025-03-26`).
public enum UpcelloMCPServer {
    public static let protocolVersion = "2025-03-26"

    public static func runStdio(allowlist: MCPDirectoryAllowlist) async -> Int32 {
        let stdin = FileHandle.standardInput
        var buffer = Data()

        while true {
            let chunk: Data
            do {
                chunk = try stdin.read(upToCount: 65536) ?? Data()
            } catch {
                break
            }
            if chunk.isEmpty { break }
            buffer.append(chunk)

            while let newlineIdx = buffer.firstIndex(of: 0x0A) {
                let lineData = buffer[..<newlineIdx]
                buffer.removeSubrange(...newlineIdx)
                let trimmed = lineData.filter { $0 != 0x0D }
                guard !trimmed.isEmpty else { continue }
                if let responseData = await handleJSONRPCMessage(Data(trimmed), allowlist: allowlist) {
                    var framed = responseData
                    framed.append(0x0A)
                    try? FileHandle.standardOutput.write(contentsOf: framed)
                }
            }
        }
        return 0
    }

    /// Pure request handler (unit-testable directly without spawning pipes).
    public static func handleJSONRPCMessage(_ data: Data, allowlist: MCPDirectoryAllowlist) async -> Data? {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let method = obj["method"] as? String else {
            return encodeJSONRPCError(id: nil, code: -32700, message: "Parse error: invalid JSON-RPC 2.0 request.")
        }
        let idVal = obj["id"]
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
            return isNotification ? nil : encodeJSONRPCResult(id: idVal, result: result)

        case "notifications/initialized":
            return nil

        case "ping":
            return isNotification ? nil : encodeJSONRPCResult(id: idVal, result: [String: Any]())

        case "tools/list":
            let result: [String: Any] = ["tools": toolSchemas()]
            return isNotification ? nil : encodeJSONRPCResult(id: idVal, result: result)

        case "tools/call":
            guard let toolName = params["name"] as? String else {
                return encodeJSONRPCError(id: idVal, code: -32602, message: "Missing tool name.")
            }
            let args = (params["arguments"] as? [String: Any]) ?? [:]
            let toolResult = await executeTool(name: toolName, arguments: args, allowlist: allowlist)
            return isNotification ? nil : encodeJSONRPCResult(id: idVal, result: toolResult)

        default:
            return isNotification ? nil : encodeJSONRPCError(id: idVal, code: -32601, message: "Method not found: \(method)")
        }
    }

    private static func toolSchemas() -> [[String: Any]] {
        [
            [
                "name": "upcello_doctor",
                "description": "Check Apple Silicon Metal 4.1 hardware eligibility, memory tier, and active GPU host lease.",
                "inputSchema": ["type": "object", "properties": [String: Any](), "additionalProperties": false],
            ],
            [
                "name": "upcello_list_models",
                "description": "List Upcello UPCM v1 model tiers (compact, studio, reference) and local install status.",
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
                        "model": ["type": "string", "description": "Optional tier ID (compact|studio|reference) or path"],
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
                        "model": ["type": "string"],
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
                        "model": ["type": "string"],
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
        allowlist: MCPDirectoryAllowlist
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
            do {
                let modelURL = try await ModelStore.shared.resolveModelURL(specifier: modelSpec)
                let lease = try EngineHostLease.acquire(hostKind: "upcello-mcp")
                defer { lease.release() }
                let summary = try await UpcelloImagePipeline.upscaleFile(
                    inputURL: inURL,
                    outputURL: outURL,
                    modelURL: modelURL,
                    scale: scale,
                    creativity: creativity,
                    metadataPolicy: MetadataExportPolicy(stripGPS: stripGPS)
                )
                return wrapToolPayload(summary, isError: false)
            } catch {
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
            let modelSpec = arguments["model"] as? String
            do {
                let modelURL = try await ModelStore.shared.resolveModelURL(specifier: modelSpec)
                let lease = try EngineHostLease.acquire(hostKind: "upcello-mcp")
                defer { lease.release() }
                let summary = try await UpcelloImagePipeline.previewCrop(
                    inputURL: inURL,
                    outputURL: outURL,
                    modelURL: modelURL,
                    scale: scale,
                    creativity: creativity,
                    cropOriginX: cropX,
                    cropOriginY: cropY
                )
                return wrapToolPayload(summary, isError: false)
            } catch {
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
            do {
                let modelURL = try await ModelStore.shared.resolveModelURL(specifier: modelSpec)
                let images = BatchQueueCoordinator.discoverImages(from: [inDirURL], recursive: recursive)
                let cfg = BatchUpscaleConfiguration(
                    modelURL: modelURL,
                    outputDirectory: outDirURL,
                    scale: scale,
                    creativity: creativity,
                    metadataPolicy: MetadataExportPolicy(stripGPS: stripGPS)
                )
                let summary = try await BatchQueueCoordinator.run(inputs: images, config: cfg, hostKind: "upcello-mcp")
                return wrapToolPayload(summary, isError: false)
            } catch {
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

    private static func encodeJSONRPCResult(id: Any?, result: [String: Any]) -> Data? {
        var msg: [String: Any] = ["jsonrpc": "2.0", "result": result]
        if let id { msg["id"] = id }
        return try? JSONSerialization.data(withJSONObject: msg, options: [.sortedKeys])
    }

    private static func encodeJSONRPCError(id: Any?, code: Int, message: String) -> Data? {
        var msg: [String: Any] = [
            "jsonrpc": "2.0",
            "error": ["code": code, "message": message],
        ]
        msg["id"] = id ?? NSNull()
        return try? JSONSerialization.data(withJSONObject: msg, options: [.sortedKeys])
    }
}
