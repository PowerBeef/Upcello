import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import os
import Testing
import UniformTypeIdentifiers
import UpcelloCLICore
import UpcelloCore
import UpcelloDesktopCore
import UpcelloEngine
import UpcelloPolicies

// MARK: - Deterministic Mock URLProtocol for ModelStore Chunked Download & Coalescing Tests

private final class MockModelURLProtocol: URLProtocol, @unchecked Sendable {
    struct MockState: Sendable {
        var payload: Data = Data()
        var requestCount: Int = 0
        var failFirstRangeWith416: Bool = false
        var ignoreRangeWith200: Bool = false
    }

    static let state = OSAllocatedUnfairLock<MockState>(initialState: MockState())

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let req = request
        guard let url = req.url else { return }

        let (payload, reqNum, force416, ignoreRange) = Self.state.withLock { st -> (Data, Int, Bool, Bool) in
            st.requestCount += 1
            let n = st.requestCount
            let f416 = st.failFirstRangeWith416
            if f416 && req.value(forHTTPHeaderField: "Range") != nil {
                st.failFirstRangeWith416 = false
            }
            return (st.payload, n, f416, st.ignoreRangeWith200)
        }
        _ = reqNum

        let rangeHeader = req.value(forHTTPHeaderField: "Range")
        var startOffset = 0
        if let rangeHeader, rangeHeader.hasPrefix("bytes="), let dash = rangeHeader.firstIndex(of: "-") {
            let numStr = rangeHeader[rangeHeader.index(rangeHeader.startIndex, offsetBy: 6)..<dash]
            startOffset = Int(numStr) ?? 0
        }

        if force416 && rangeHeader != nil {
            let resp = HTTPURLResponse(url: url, statusCode: 416, httpVersion: "HTTP/1.1", headerFields: [:])!
            client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        }

        let statusCode: Int
        let headers: [String: String]
        let slice: Data
        if rangeHeader != nil && !ignoreRange && startOffset < payload.count {
            statusCode = 206
            headers = ["Content-Range": "bytes \(startOffset)-\(payload.count - 1)/\(payload.count)"]
            slice = payload.subdata(in: startOffset..<payload.count)
        } else {
            statusCode = 200
            headers = ["Content-Length": "\(payload.count)"]
            slice = payload
        }

        let resp = HTTPURLResponse(url: url, statusCode: statusCode, httpVersion: "HTTP/1.1", headerFields: headers)!
        client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)

        // Deliver in multiple chunks so chunked streaming delegate is exercised
        let chunkStep = max(1, slice.count / 4)
        var cursor = 0
        while cursor < slice.count {
            let end = min(slice.count, cursor + chunkStep)
            client?.urlProtocol(self, didLoad: slice.subdata(in: cursor..<end))
            cursor = end
        }
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

@Suite("Upcello M4.5 Hardening Regression Suite")
struct M45HardeningTests {
    // MARK: - 1. EXIF Orientations 1..8 (including 5 & 7 non-black exact corner verification)

    @Test("UpcelloImageIO decodes all 8 EXIF orientations (1..8) accurately with zero black canvas on 5 & 7")
    func exifAllEightOrientationsExactCorners() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-exif8-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        // Build a 16x8 raw image with 4 distinct vivid color quadrants:
        // Top-Left (x<8, y<4): Red (1,0,0), Top-Right: Green (0,1,0)
        // Bottom-Left (x<8, y>=4): Blue (0,0,1), Bottom-Right: Yellow (1,1,0)
        let rawW = 16
        let rawH = 8
        let srgb = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        var rawRGB = [Float](repeating: 0, count: rawW * rawH * 3)
        for y in 0..<rawH {
            for x in 0..<rawW {
                let d = (y * rawW + x) * 3
                if y < 4 && x < 8 {
                    rawRGB[d] = 1; rawRGB[d + 1] = 0; rawRGB[d + 2] = 0 // Red = raw TL
                } else if y < 4 && x >= 8 {
                    rawRGB[d] = 0; rawRGB[d + 1] = 1; rawRGB[d + 2] = 0 // Green = raw TR
                } else if y >= 4 && x < 8 {
                    rawRGB[d] = 0; rawRGB[d + 1] = 0; rawRGB[d + 2] = 1 // Blue = raw BL
                } else {
                    rawRGB[d] = 1; rawRGB[d + 1] = 1; rawRGB[d + 2] = 0 // Yellow = raw BR
                }
            }
        }
        let rawCG = try UpcelloImageIO.makeDisplayCGImage(rgbHWC: rawRGB, alphaPlane: nil, width: rawW, height: rawH, colorSpace: srgb)

        // Expected upright Top-Left pixel RGB (dominant channel) for each EXIF orientation 1..8:
        // 1: Normal -> raw TL (Red)
        // 2: FlipH  -> raw TR (Green)
        // 3: Rot180 -> raw BR (Yellow)
        // 4: FlipV  -> raw BL (Blue)
        // 5: Transpose -> raw TL (Red)
        // 6: Rot90CW -> raw BL (Blue)
        // 7: Transverse -> raw BR (Yellow)
        // 8: Rot90CCW -> raw TR (Green)
        let expectedTL: [UInt32: (Float, Float, Float)] = [
            1: (1, 0, 0),
            2: (0, 1, 0),
            3: (1, 1, 0),
            4: (0, 0, 1),
            5: (1, 0, 0),
            6: (0, 0, 1),
            7: (1, 1, 0),
            8: (0, 1, 0),
        ]

        for orient in UInt32(1)...UInt32(8) {
            let fileURL = tmpDir.appendingPathComponent("orient_\(orient).tiff")
            let dest = try #require(CGImageDestinationCreateWithURL(fileURL as CFURL, UTType.tiff.identifier as CFString, 1, nil))
            let props: [CFString: Any] = [kCGImagePropertyOrientation: orient]
            CGImageDestinationAddImage(dest, rawCG, props as CFDictionary)
            #expect(CGImageDestinationFinalize(dest))

            let decoded = try UpcelloImageIO.decode(url: fileURL, colorManagement: .sRGBReference)
            let swaps = (5...8).contains(orient)
            #expect(decoded.width == (swaps ? rawH : rawW), "Orientation \(orient) width mismatch")
            #expect(decoded.height == (swaps ? rawW : rawH), "Orientation \(orient) height mismatch")

            let maxVal = decoded.rgbHWC.max() ?? 0
            #expect(maxVal > 0.85, "Orientation \(orient) rendered black!")

            // Sample inside upright top-left quadrant (1, 1)
            let idx = (1 * decoded.width + 1) * 3
            let exp = try #require(expectedTL[orient])
            #expect(abs(decoded.rgbHWC[idx + 0] - exp.0) < 0.08, "Orient \(orient) R mismatch")
            #expect(abs(decoded.rgbHWC[idx + 1] - exp.1) < 0.08, "Orient \(orient) G mismatch")
            #expect(abs(decoded.rgbHWC[idx + 2] - exp.2) < 0.08, "Orient \(orient) B mismatch")
        }
    }

    // MARK: - 2. Parallel PNG EXIF/GPS Preservation & 16-bit Alpha / Edge Dilation

    @Test("ParallelPNGEncoder via UpcelloImageIO preserves EXIF + GPS and honors Strip GPS")
    func parallelPNGPreservesEXIFAndGPS() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-png-exif-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let p3 = try #require(CGColorSpace(name: CGColorSpace.displayP3))
        let w = 64
        let h = 64
        let rgb = [Float](repeating: 0.5, count: w * h * 3)
        let cameraProps: [CFString: Any] = [
            kCGImagePropertyExifDictionary: [
                kCGImagePropertyExifLensModel: "Upcello Test Lens 50mm",
                kCGImagePropertyExifFNumber: 1.8,
            ] as [CFString: Any],
            kCGImagePropertyGPSDictionary: [
                kCGImagePropertyGPSLatitude: 45.5017,
                kCGImagePropertyGPSLatitudeRef: "N",
                kCGImagePropertyGPSLongitude: 73.5673,
                kCGImagePropertyGPSLongitudeRef: "W",
            ] as [CFString: Any],
        ]
        let meta = UpcelloSourceMetadata(
            width: w,
            height: h,
            originalBitDepth: 8,
            hasAlpha: false,
            colorSpaceICCData: p3.copyICCData() as Data?,
            colorSpaceName: p3.name as String?,
            properties: UpcelloSendableProperties(cameraProps)
        )

        // Keep GPS -> both EXIF and GPS present in parallel-encoded PNG
        let keepURL = tmpDir.appendingPathComponent("keep.png")
        try UpcelloImageIO.encode(
            rgbHWC: rgb,
            width: w,
            height: h,
            alphaPlane: nil,
            metadata: meta,
            to: keepURL,
            format: .png,
            bitDepth: 8,
            metadataPolicy: MetadataExportPolicy(stripGPS: false, includeIPTCDigitalSourceType: true, colorManagement: .wideGamutPreserve),
            useParallelPNG: true
        )
        let keepSrc = try #require(CGImageSourceCreateWithURL(keepURL as CFURL, nil))
        let keepProps = try #require(CGImageSourceCopyPropertiesAtIndex(keepSrc, 0, nil) as? [CFString: Any])
        let keepExif = keepProps[kCGImagePropertyExifDictionary] as? [CFString: Any]
        #expect(keepExif?[kCGImagePropertyExifLensModel] as? String == "Upcello Test Lens 50mm")
        #expect(keepProps[kCGImagePropertyGPSDictionary] != nil)

        // Strip GPS -> EXIF preserved, GPS removed
        let stripURL = tmpDir.appendingPathComponent("strip.png")
        try UpcelloImageIO.encode(
            rgbHWC: rgb,
            width: w,
            height: h,
            alphaPlane: nil,
            metadata: meta,
            to: stripURL,
            format: .png,
            bitDepth: 8,
            metadataPolicy: MetadataExportPolicy(stripGPS: true, includeIPTCDigitalSourceType: true, colorManagement: .wideGamutPreserve),
            useParallelPNG: true
        )
        let stripSrc = try #require(CGImageSourceCreateWithURL(stripURL as CFURL, nil))
        let stripProps = try #require(CGImageSourceCopyPropertiesAtIndex(stripSrc, 0, nil) as? [CFString: Any])
        #expect(stripProps[kCGImagePropertyExifDictionary] != nil)
        #expect(stripProps[kCGImagePropertyGPSDictionary] == nil)
    }

    @Test("UpcelloImageIO preserves 16-bit alpha near 1.0 and dilates RGB into transparent cutout borders")
    func sixteenBitAlphaAndEdgeDilation() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-alpha16-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let srgb = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let w = 16
        let h = 16
        var rgb = [Float](repeating: 0, count: w * h * 3)
        var alpha = [Float](repeating: 0, count: w * h)

        // Left half opaque vivid red, right half transparent black; one pixel at (0,0) has 16-bit alpha 0.9995
        for y in 0..<h {
            for x in 0..<w {
                let p = y * w + x
                if x < 8 {
                    rgb[p * 3 + 0] = 0.95
                    rgb[p * 3 + 1] = 0.1
                    rgb[p * 3 + 2] = 0.1
                    alpha[p] = (x == 0 && y == 0) ? 0.9995 : 1.0
                } else {
                    rgb[p * 3 + 0] = 0.0
                    rgb[p * 3 + 1] = 0.0
                    rgb[p * 3 + 2] = 0.0
                    alpha[p] = 0.0
                }
            }
        }
        let pngURL = tmpDir.appendingPathComponent("cutout16.png")
        try ParallelPNGEncoder.encodeToFile(
            rgbHWC: rgb,
            alphaPlane: alpha,
            width: w,
            height: h,
            bitDepth: 16,
            iccProfileData: srgb.copyICCData() as Data?,
            to: pngURL
        )

        let decoded = try UpcelloImageIO.decode(url: pngURL, colorManagement: .sRGBReference)
        #expect(decoded.hasAlpha)
        #expect(decoded.originalBitDepth == 16)
        // Pixel (8, 8) is transparent (a == 0) directly right of red (7, 8) -> dilated RGB should be red, NOT black!
        let borderIdx = (8 * w + 8) * 3
        #expect(decoded.rgbHWC[borderIdx + 0] > 0.85, "Transparent edge RGB should be dilated from adjacent red pixel")
        #expect((decoded.alphaPlane?[8 * w + 8] ?? 1.0) < 0.01)

        // Separate 16-bit test with ONLY a single 0.9995 alpha pixel (previously dropped by `< 0.999`)
        var subtleAlpha = [Float](repeating: 1.0, count: w * h)
        subtleAlpha[5] = 0.9995
        let subtleURL = tmpDir.appendingPathComponent("subtle16.png")
        try ParallelPNGEncoder.encodeToFile(
            rgbHWC: rgb,
            alphaPlane: subtleAlpha,
            width: w,
            height: h,
            bitDepth: 16,
            iccProfileData: srgb.copyICCData() as Data?,
            to: subtleURL
        )
        let decodedSubtle = try UpcelloImageIO.decode(url: subtleURL, colorManagement: .sRGBReference)
        #expect(decodedSubtle.hasAlpha, "16-bit translucent pixel 0.9995 must not be discarded as opaque")
    }

    @Test("HDR Gain Map round-trips in HEIC and does not fail parallel PNG export")
    func gainMapHEICAndPNGSemantics() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-gm-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let p3 = try #require(CGColorSpace(name: CGColorSpace.displayP3))
        let w = 32
        let h = 32
        let rgb = [Float](repeating: 0.6, count: w * h * 3)
        let gmPlane = [Float](repeating: 0.75, count: 16 * 16)
        let gm = UpcelloGainMapData(
            auxiliaryType: kCGImageAuxiliaryDataTypeHDRGainMap,
            width: 16,
            height: 16,
            channels: 1,
            plane: gmPlane,
            metadata: nil
        )
        let meta = UpcelloSourceMetadata(
            width: w,
            height: h,
            originalBitDepth: 8,
            hasAlpha: false,
            colorSpaceICCData: p3.copyICCData() as Data?,
            colorSpaceName: p3.name as String?,
            properties: nil
        )

        let heicURL = tmpDir.appendingPathComponent("hdr.heic")
        try UpcelloImageIO.encode(
            rgbHWC: rgb,
            width: w,
            height: h,
            alphaPlane: nil,
            metadata: meta,
            to: heicURL,
            format: .heic,
            bitDepth: 8,
            upscaledGainMap: gm
        )
        let decodedHEIC = try UpcelloImageIO.decode(url: heicURL)
        #expect(decodedHEIC.gainMap != nil)
        #expect(decodedHEIC.gainMap?.width == 16)
        #expect(decodedHEIC.gainMap?.height == 16)

        // PNG ignores unsupported Gain Map cleanly and succeeds through ParallelPNGEncoder
        let pngURL = tmpDir.appendingPathComponent("hdr.png")
        try UpcelloImageIO.encode(
            rgbHWC: rgb,
            width: w,
            height: h,
            alphaPlane: nil,
            metadata: meta,
            to: pngURL,
            format: .png,
            bitDepth: 8,
            upscaledGainMap: gm,
            useParallelPNG: true
        )
        let decodedPNG = try UpcelloImageIO.decode(url: pngURL)
        #expect(decodedPNG.width == w && decodedPNG.height == h)
        #expect(decodedPNG.gainMap == nil)
    }

    // MARK: - 3. FolderWatcher Multi-Chunk Copy & Rapid Stop/Start Safety

    @Test("FolderWatcher settles multi-chunk growing copies without dropping them and handles rapid restarts")
    func folderWatcherGrowingCopyAndRestarts() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-watch-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let watcher = FolderWatcher(directoryURL: tmpDir, settleDelaySeconds: 0.08, maxSettleWaitSeconds: 5.0)
        // Rapid start/stop cycles must never double-close file descriptors
        for _ in 0..<4 {
            _ = try watcher.start(seedExistingAsProcessed: true)
            watcher.stop()
        }

        let stream = try watcher.start(seedExistingAsProcessed: true)
        let targetFile = tmpDir.appendingPathComponent("growing_photo.png")

        // Simulate Finder/CLI copy: create 0-byte link, then stream 3 writes across 180 ms
        let writerTask = Task {
            try await Task.sleep(for: .milliseconds(40))
            FileManager.default.createFile(atPath: targetFile.path, contents: Data())
            let handle = try FileHandle(forWritingTo: targetFile)
            defer { try? handle.close() }
            for chunkIdx in 0..<3 {
                try await Task.sleep(for: .milliseconds(60))
                try handle.write(contentsOf: Data(repeating: UInt8(chunkIdx + 1), count: 4096))
            }
        }

        let receivedTask = Task<URL?, Never> {
            for await url in stream {
                return url
            }
            return nil
        }

        let timeoutTask = Task {
            try? await Task.sleep(for: .seconds(3))
            watcher.stop()
        }

        try await writerTask.value
        let emitted = await receivedTask.value
        timeoutTask.cancel()
        watcher.stop()

        #expect(emitted?.lastPathComponent == "growing_photo.png")
    }

    // MARK: - 4. MCP Security (Model Path Escape, Batch Symlink Escape) & JSON-RPC 2.0

    @Test("MCP server blocks arbitrary model paths, blocks batch symlink escapes, and follows JSON-RPC 2.0 codes")
    func mcpSecurityAndJSONRPCConformance() async throws {
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-mcp-sec-\(UUID().uuidString)", isDirectory: true)
        let allowedDir = rootDir.appendingPathComponent("allowed", isDirectory: true)
        let outDir = allowedDir.appendingPathComponent("out", isDirectory: true)
        let outsideDir = rootDir.appendingPathComponent("secret_outside", isDirectory: true)
        try FileManager.default.createDirectory(at: allowedDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outsideDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: rootDir) }

        let allowlist = MCPDirectoryAllowlist(directories: [allowedDir])

        // 1. Malformed JSON -> -32700
        let badJSON = try #require(await UpcelloMCPServer.handleJSONRPCMessage(Data("{broken".utf8), allowlist: allowlist))
        let badObj = try #require(try JSONSerialization.jsonObject(with: badJSON) as? [String: Any])
        #expect((badObj["error"] as? [String: Any])?["code"] as? Int == -32700)

        // 2. Valid JSON missing method -> -32600 preserving id
        let noMethod = try #require(await UpcelloMCPServer.handleJSONRPCMessage(Data(#"{"jsonrpc":"2.0","id":42}"#.utf8), allowlist: allowlist))
        let noMethodObj = try #require(try JSONSerialization.jsonObject(with: noMethod) as? [String: Any])
        #expect((noMethodObj["error"] as? [String: Any])?["code"] as? Int == -32600)
        #expect(noMethodObj["id"] as? Int == 42)

        // 3. Batch array `[ping, tools/list]` returns JSON array of 2 responses
        let batchReq = Data(#"[{"jsonrpc":"2.0","id":1,"method":"ping"},{"jsonrpc":"2.0","id":2,"method":"tools/list"}]"#.utf8)
        let batchResp = try #require(await UpcelloMCPServer.handleJSONRPCMessage(batchReq, allowlist: allowlist))
        let batchArr = try #require(try JSONSerialization.jsonObject(with: batchResp) as? [[String: Any]])
        #expect(batchArr.count == 2)

        // 4. Model path escape blocked (`model: "/etc/passwd"` rejected before ModelStore/mmap)
        let validIn = allowedDir.appendingPathComponent("img.png")
        let validOut = outDir.appendingPathComponent("img_4x.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: validIn)
        let modelEscapeReq: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": [
                "name": "upcello_upscale_image",
                "arguments": [
                    "inputPath": validIn.path,
                    "outputPath": validOut.path,
                    "model": "/etc/passwd",
                ],
            ],
        ]
        let modelEscapeData = try JSONSerialization.data(withJSONObject: modelEscapeReq)
        let modelEscapeResp = try #require(await UpcelloMCPServer.handleJSONRPCMessage(modelEscapeData, allowlist: allowlist))
        let modelEscapeObj = try #require(try JSONSerialization.jsonObject(with: modelEscapeResp) as? [String: Any])
        let modelEscapeResult = try #require(modelEscapeObj["result"] as? [String: Any])
        #expect(modelEscapeResult["isError"] as? Bool == true)

        // 5. Batch symlink escape blocked (symlink inside allowedDir pointing to secret_outside/secret.png)
        let secretFile = outsideDir.appendingPathComponent("secret.png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: secretFile)
        let escapeLink = allowedDir.appendingPathComponent("link_to_secret.png")
        try FileManager.default.createSymbolicLink(at: escapeLink, withDestinationURL: secretFile)

        let discovered = BatchQueueCoordinator.discoverImages(
            from: [allowedDir],
            recursive: true,
            resolvingSymlinks: true,
            excludingDirectory: outDir
        )
        #expect(discovered.contains { $0.lastPathComponent == "secret.png" })
        #expect(allowlist.validatePath(secretFile.path) == nil)
    }

    // MARK: - 5. BatchQueueCoordinator Subdir Preservation & Extension Normalization

    @Test("BatchQueueCoordinator preserves relative subdirectories, normalizes WebP/BMP extensions, and excludes output dir")
    func batchSubdirAndExtensions() throws {
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-batch-dir-\(UUID().uuidString)", isDirectory: true)
        let subA = rootDir.appendingPathComponent("shoot_a", isDirectory: true)
        let subB = rootDir.appendingPathComponent("shoot_b", isDirectory: true)
        let outDir = rootDir.appendingPathComponent("out", isDirectory: true)
        try FileManager.default.createDirectory(at: subA, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: subB, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: rootDir) }

        let imgA = subA.appendingPathComponent("frame.png")
        let imgB = subB.appendingPathComponent("frame.png")
        let imgWebp = subA.appendingPathComponent("anim.webp")
        let imgOutExisting = outDir.appendingPathComponent("already_done.png")
        for u in [imgA, imgB, imgWebp, imgOutExisting] {
            try Data([0x00]).write(to: u)
        }

        let discovered = BatchQueueCoordinator.discoverImages(
            from: [rootDir],
            recursive: true,
            excludingDirectory: outDir
        )
        #expect(discovered.count == 3)
        #expect(!discovered.contains { $0.lastPathComponent == "already_done.png" })

        let cfg = BatchUpscaleConfiguration(
            modelURL: URL(fileURLWithPath: "/tmp/dummy.upcello"),
            outputDirectory: outDir,
            inputRootDirectory: rootDir,
            scale: .x4
        )
        let outA = BatchQueueCoordinator.outputURL(for: imgA, config: cfg)
        let outB = BatchQueueCoordinator.outputURL(for: imgB, config: cfg)
        let outWebp = BatchQueueCoordinator.outputURL(for: imgWebp, config: cfg)

        #expect(outA.path != outB.path)
        #expect(outA.path.contains("/shoot_a/frame_4x.png"))
        #expect(outB.path.contains("/shoot_b/frame_4x.png"))
        #expect(outWebp.pathExtension == "png", "Non-writable .webp must normalize to .png output extension")
    }

    // MARK: - 6. ModelStore Chunked Streaming, Coalescing & HTTP 416 / 200 Handling

    @Test("ModelStore coalesces concurrent installs and handles HTTP 416 reset cleanly")
    func modelStoreCoalescingAndHTTP416() async throws {
        let tmpModels = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-ms-chunk-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpModels) }

        // Test 1: HTTP 416 recovery + chunked streaming error surfaces size mismatch cleanly (not wedge on 416!)
        let mockConfig = URLSessionConfiguration.ephemeral
        mockConfig.protocolClasses = [MockModelURLProtocol.self]

        let entry = ModelCatalog.entry(for: .compact)
        let partialURL = tmpModels.appendingPathComponent("\(entry.filename).partial")
        try FileManager.default.createDirectory(at: tmpModels, withIntermediateDirectories: true)
        try Data(repeating: 0x11, count: 1024).write(to: partialURL)

        MockModelURLProtocol.state.withLock { st in
            st.payload = Data(repeating: 0x42, count: 4096)
            st.requestCount = 0
            st.failFirstRangeWith416 = true
            st.ignoreRangeWith200 = false
        }

        let store = ModelStore(modelsDirectory: tmpModels, sessionConfiguration: mockConfig)

        // Launch 2 concurrent install calls for the same tier — they must coalesce onto 1 download task!
        async let r1: Result<URL, Error> = {
            do {
                return .success(try await store.installModel(
                    id: "compact",
                    allowExpensiveNetwork: true,
                    isExpensiveNetwork: false,
                    isConstrainedNetwork: false
                ))
            } catch {
                return .failure(error)
            }
        }()
        async let r2: Result<URL, Error> = {
            do {
                return .success(try await store.installModel(
                    id: "compact",
                    allowExpensiveNetwork: true,
                    isExpensiveNetwork: false,
                    isConstrainedNetwork: false
                ))
            } catch {
                return .failure(error)
            }
        }()

        let (res1, res2) = await (r1, r2)
        // Both fail with sizeMismatch (4096 vs 3.05 GB catalog size) AFTER recovering from HTTP 416 via 1 retry!
        var sawSizeMismatch1 = false
        var sawSizeMismatch2 = false
        if case .failure(ModelStoreError.sizeMismatch(_, let actual)) = res1 {
            sawSizeMismatch1 = (actual == 4096)
        }
        if case .failure(ModelStoreError.sizeMismatch(_, let actual)) = res2 {
            sawSizeMismatch2 = (actual == 4096)
        }
        #expect(sawSizeMismatch1)
        #expect(sawSizeMismatch2)

        // Total HTTP requests should be exactly 2 (initial 416 + 1 full retry), NOT 4 (proving coalescing worked!)
        let reqCount = MockModelURLProtocol.state.withLock { $0.requestCount }
        #expect(reqCount == 2)
    }

    // MARK: - 7. Policy Saturation, Ancestor Storage Walk & CLI Argument Normalization

    @Test("DownloadAdmissionPolicy saturates on UInt64 overflow and StorageProtectionPolicy walks non-existent ancestors")
    func policiesAndCLIEarlyValidation() async {
        let overflowReq = DownloadAdmissionRequest(
            modelID: "test",
            downloadBytes: UInt64.max - 10,
            availableVolumeBytes: 1_000_000
        )
        #expect(overflowReq.totalRequiredBytes == UInt64.max)
        #expect(!DownloadAdmissionPolicy.evaluate(overflowReq).isAdmitted)

        let deepNonExistent = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-missing-a-\(UUID().uuidString)")
            .appendingPathComponent("nested-b")
            .appendingPathComponent("nested-c")
        #expect(StorageProtectionPolicy.availableStorageBytes(at: deepNonExistent) > 0)

        // TileGridPlanner must never exceed maxOutputSide even on tricky rounding ratios
        for scale in [1, 2, 4] {
            let plan = TileGridPlanner.plan(inputSize: PixelSize(width: 9999, height: 9997), scale: scale)
            #expect(plan.outputSize.width <= TileGridPlanner.defaultMaxOutputSide)
            #expect(plan.outputSize.height <= TileGridPlanner.defaultMaxOutputSide)
        }

        // CLI flag-before-positional and --flag=value parsing returns EX_NOINPUT (66) cleanly
        let code = await UpcelloCLIRunner.run(arguments: [
            "upcello", "upscale", "--scale=2", "--json", "/nonexistent/upcello-missing-image.png", "-o", "/tmp/out.png",
        ])
        #expect(code == UpcelloExitCode.noInput.rawValue)
    }
}
