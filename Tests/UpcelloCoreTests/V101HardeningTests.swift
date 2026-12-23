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

// MARK: - Deterministic Mock URLProtocol for Parallel Range, Probe Failure & Policy Tests

private final class V101MockRangeURLProtocol: URLProtocol, @unchecked Sendable {
    enum ProbeMode: Sendable {
        case supportRange
        case unsupported200
        case failHTTP(Int)
        case failTransportTimedOut
    }

    struct State: Sendable {
        var payload: Data = Data()
        var etag: String = "\"upcello-v101-etag\""
        var probeMode: ProbeMode = .supportRange
        var failRangesStartingAtOrAbove: Int? = nil
        var requestedRanges: [String] = []
        var seenExpensiveFlags: [Bool] = []
        var seenConstrainedFlags: [Bool] = []
        var jitterDelayMicros: Bool = false
    }

    static let state = OSAllocatedUnfairLock<State>(initialState: State())

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let req = request
        guard let url = req.url else { return }
        let rangeHeader = req.value(forHTTPHeaderField: "Range")

        let snap = Self.state.withLock { st -> (Data, String, ProbeMode, Int?, Bool) in
            st.requestedRanges.append(rangeHeader ?? "<none>")
            st.seenExpensiveFlags.append(req.allowsExpensiveNetworkAccess)
            st.seenConstrainedFlags.append(req.allowsConstrainedNetworkAccess)
            return (st.payload, st.etag, st.probeMode, st.failRangesStartingAtOrAbove, st.jitterDelayMicros)
        }
        let (payload, etag, probeMode, failAtOrAbove, jitter) = snap

        // Probe request: Range: bytes=0-0
        if rangeHeader == "bytes=0-0" {
            switch probeMode {
            case .failTransportTimedOut:
                client?.urlProtocol(self, didFailWithError: URLError(.timedOut))
                return
            case .failHTTP(let code):
                let resp = HTTPURLResponse(url: url, statusCode: code, httpVersion: "HTTP/1.1", headerFields: [:])!
                client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
                client?.urlProtocolDidFinishLoading(self)
                return
            case .unsupported200:
                let resp = HTTPURLResponse(
                    url: url,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Content-Length": "\(payload.count)"]
                )!
                client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: payload)
                client?.urlProtocolDidFinishLoading(self)
                return
            case .supportRange:
                let resp = HTTPURLResponse(
                    url: url,
                    statusCode: 206,
                    httpVersion: "HTTP/1.1",
                    headerFields: [
                        "Content-Range": "bytes 0-0/\(payload.count)",
                        "ETag": etag,
                    ]
                )!
                client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: payload.subdata(in: 0..<1))
                client?.urlProtocolDidFinishLoading(self)
                return
            }
        }

        // Non-probe requests
        if case .unsupported200 = probeMode {
            let resp = HTTPURLResponse(
                url: url,
                statusCode: 200,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Length": "\(payload.count)"]
            )!
            client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: payload)
            client?.urlProtocolDidFinishLoading(self)
            return
        }

        guard let rangeHeader,
              rangeHeader.hasPrefix("bytes="),
              let dash = rangeHeader.firstIndex(of: "-") else {
            let resp = HTTPURLResponse(
                url: url,
                statusCode: 200,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Length": "\(payload.count)"]
            )!
            client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: payload)
            client?.urlProtocolDidFinishLoading(self)
            return
        }

        let startStr = String(rangeHeader[rangeHeader.index(rangeHeader.startIndex, offsetBy: 6)..<dash])
        let endStr = String(rangeHeader[rangeHeader.index(after: dash)...])
        let startOffset = Int(startStr) ?? 0
        let endOffset = endStr.isEmpty ? (payload.count - 1) : (Int(endStr) ?? (payload.count - 1))

        if let cutoff = failAtOrAbove, startOffset >= cutoff {
            let resp = HTTPURLResponse(url: url, statusCode: 503, httpVersion: "HTTP/1.1", headerFields: [:])!
            client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        }

        if jitter {
            // Stagger chunk completion across concurrent workers to stress serialized meta writes
            let delayMs = Double(((startOffset / 1024) * 7919) % 4000) / 1_000_000.0
            Thread.sleep(forTimeInterval: delayMs)
        }

        let clampedEnd = min(endOffset, payload.count - 1)
        let slice = payload.subdata(in: startOffset..<(clampedEnd + 1))
        let resp = HTTPURLResponse(
            url: url,
            statusCode: 206,
            httpVersion: "HTTP/1.1",
            headerFields: [
                "Content-Range": "bytes \(startOffset)-\(clampedEnd)/\(payload.count)",
                "ETag": etag,
            ]
        )!
        client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: slice)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

@Suite("Upcello v1.0.1 Hardening Regression Suite", .serialized)
struct V101HardeningTests {
    private static func deterministicPayload(size: Int) -> (data: Data, sha256: String) {
        var bytes = [UInt8](repeating: 0, count: size)
        for i in 0..<size {
            bytes[i] = UInt8((i &* 31 &+ (i >> 8) &* 17 &+ 0x5A) & 0xFF)
        }
        let data = Data(bytes)
        let hexTable: [Character] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c", "d", "e", "f"]
        var digest = String()
        digest.reserveCapacity(64)
        for byte in SHA256.hash(data: data) {
            digest.append(hexTable[Int(byte >> 4)])
            digest.append(hexTable[Int(byte & 0x0F)])
        }
        return (data, digest)
    }

    private static func makeEntry(id: String, bytes: Int, sha256: String) -> ModelCatalogEntry {
        ModelCatalogEntry(
            id: id,
            tier: .studio,
            displayName: "Test-\(id)",
            summary: "Deterministic test entry",
            hostingRepo: "PowerBeef02/Upcello-Models",
            filename: "\(id).upcello",
            approximateBytes: UInt64(bytes),
            sha256: sha256,
            downloadURL: URL(string: "https://example.test/models/\(id).upcello")!,
            activationHeapMiB: 512
        )
    }

    // MARK: - H1: Sparse ftruncate Preservation on Transient Probe Failures + Clean 200 Fallback

    @Test("H1a: Transient probe failures (HTTP 503 and timeout) preserve paused sparse .partial and .partial.meta")
    func transientProbeFailurePreservesPausedSparseDownload() async throws {
        let tmpModels = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-v101-h1a-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpModels) }

        let (payload, sha) = Self.deterministicPayload(size: 8 * 1024)
        let entry = Self.makeEntry(id: "h1a-studio", bytes: payload.count, sha256: sha)

        let mockConfig = URLSessionConfiguration.ephemeral
        mockConfig.protocolClasses = [V101MockRangeURLProtocol.self]

        let store = ModelStore(
            modelsDirectory: tmpModels,
            sessionConfiguration: mockConfig,
            enableParallelRangeDownloads: true,
            parallelChunkSizeBytes: 1024,
            parallelStreamCount: 1
        )

        // Step 1: Complete chunks 0..3 (4 KiB), then fail chunk 4+ with HTTP 503 so download pauses halfway
        V101MockRangeURLProtocol.state.withLock { st in
            st.payload = payload
            st.probeMode = .supportRange
            st.failRangesStartingAtOrAbove = 4096
            st.requestedRanges = []
            st.seenExpensiveFlags = []
            st.seenConstrainedFlags = []
            st.jitterDelayMicros = false
        }

        do {
            _ = try await store.installEntry(entry, allowExpensiveNetwork: false, isExpensiveNetwork: false, isConstrainedNetwork: false)
            Issue.record("Expected HTTP 503 failure on second half of chunks")
        } catch ModelStoreError.httpError(let code, _) {
            #expect(code == 503)
        }

        let partialURL = await store.partialURL(for: entry)
        let metaURL = tmpModels.appendingPathComponent("\(entry.filename).partial.meta")
        #expect(FileManager.default.fileExists(atPath: partialURL.path))
        #expect(FileManager.default.fileExists(atPath: metaURL.path))
        let partialAttrs = try FileManager.default.attributesOfItem(atPath: partialURL.path)
        #expect((partialAttrs[.size] as? UInt64) == UInt64(payload.count))
        let metaBeforeProbe = try Data(contentsOf: metaURL)

        // Step 2: Resume when probe transiently fails with HTTP 503 -> must throw and preserve BOTH files
        V101MockRangeURLProtocol.state.withLock { st in
            st.probeMode = .failHTTP(503)
            st.failRangesStartingAtOrAbove = nil
            st.requestedRanges = []
        }
        do {
            _ = try await store.installEntry(entry, allowExpensiveNetwork: false, isExpensiveNetwork: false, isConstrainedNetwork: false)
            Issue.record("Expected HTTP 503 from probe")
        } catch ModelStoreError.httpError(let code, _) {
            #expect(code == 503)
        }
        #expect(FileManager.default.fileExists(atPath: partialURL.path))
        #expect(FileManager.default.fileExists(atPath: metaURL.path))
        #expect(try Data(contentsOf: metaURL) == metaBeforeProbe)

        // Step 3: Resume when probe transiently fails with URLError.timedOut -> must throw and preserve BOTH files
        V101MockRangeURLProtocol.state.withLock { st in
            st.probeMode = .failTransportTimedOut
            st.requestedRanges = []
        }
        do {
            _ = try await store.installEntry(entry, allowExpensiveNetwork: false, isExpensiveNetwork: false, isConstrainedNetwork: false)
            Issue.record("Expected URLError.timedOut from probe")
        } catch let err as URLError {
            #expect(err.code == .timedOut)
        }
        #expect(FileManager.default.fileExists(atPath: partialURL.path))
        #expect(FileManager.default.fileExists(atPath: metaURL.path))
        #expect(try Data(contentsOf: metaURL) == metaBeforeProbe)

        // Step 4: Network recovers -> resume fetches ONLY remaining chunks 4..7 and passes SHA-256!
        V101MockRangeURLProtocol.state.withLock { st in
            st.probeMode = .supportRange
            st.failRangesStartingAtOrAbove = nil
            st.requestedRanges = []
        }
        let installedURL = try await store.installEntry(entry, allowExpensiveNetwork: false, isExpensiveNetwork: false, isConstrainedNetwork: false)
        #expect(try Data(contentsOf: installedURL) == payload)

        let resumedRanges = V101MockRangeURLProtocol.state.withLock { $0.requestedRanges }
        // Probe + 4 remaining chunks (bytes=4096-5119 .. bytes=7168-8191), NOT chunks 0..3!
        #expect(resumedRanges.contains("bytes=0-0"))
        #expect(!resumedRanges.contains("bytes=0-1023"))
        #expect(!resumedRanges.contains("bytes=1024-2047"))
        #expect(!resumedRanges.contains("bytes=2048-3071"))
        #expect(!resumedRanges.contains("bytes=3072-4095"))
        #expect(resumedRanges.contains("bytes=4096-5119"))
        #expect(resumedRanges.contains("bytes=7168-8191"))
    }

    @Test("H1b: Genuine 200 OK Range fallback removes sparse .partial before sequential download")
    func genuineUnsupportedRangeDiscardsSparsePartialAndCompletes() async throws {
        let tmpModels = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-v101-h1b-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpModels) }

        let (payload, sha) = Self.deterministicPayload(size: 8 * 1024)
        let entry = Self.makeEntry(id: "h1b-studio", bytes: payload.count, sha256: sha)

        let mockConfig = URLSessionConfiguration.ephemeral
        mockConfig.protocolClasses = [V101MockRangeURLProtocol.self]

        let store = ModelStore(
            modelsDirectory: tmpModels,
            sessionConfiguration: mockConfig,
            enableParallelRangeDownloads: true,
            parallelChunkSizeBytes: 1024,
            parallelStreamCount: 1
        )

        // Create a half-completed sparse `.partial` + `.partial.meta`
        V101MockRangeURLProtocol.state.withLock { st in
            st.payload = payload
            st.probeMode = .supportRange
            st.failRangesStartingAtOrAbove = 4096
            st.requestedRanges = []
            st.jitterDelayMicros = false
        }
        _ = try? await store.installEntry(entry, allowExpensiveNetwork: false, isExpensiveNetwork: false, isConstrainedNetwork: false)

        // Now server drops Range support and answers 200 OK: ModelStore must remove sparse `.partial`
        // and fetch full payload sequentially without hashing sparse zero holes.
        V101MockRangeURLProtocol.state.withLock { st in
            st.probeMode = .unsupported200
            st.failRangesStartingAtOrAbove = nil
            st.requestedRanges = []
        }

        let installedURL = try await store.installEntry(entry, allowExpensiveNetwork: false, isExpensiveNetwork: false, isConstrainedNetwork: false)
        #expect(try Data(contentsOf: installedURL) == payload)
    }

    // MARK: - H2: Concurrent 4-Worker Parallel Download & Serialized Monotonic `.partial.meta`

    @Test("H2: 4 concurrent Range workers complete staggered chunks with zero lost metadata and valid SHA-256")
    func concurrentFourWorkerParallelDownloadMonotonicMeta() async throws {
        let tmpModels = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-v101-h2-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpModels) }

        let (payload, sha) = Self.deterministicPayload(size: 32 * 1024)
        let entry = Self.makeEntry(id: "h2-stress", bytes: payload.count, sha256: sha)

        let mockConfig = URLSessionConfiguration.ephemeral
        mockConfig.protocolClasses = [V101MockRangeURLProtocol.self]

        let store = ModelStore(
            modelsDirectory: tmpModels,
            sessionConfiguration: mockConfig,
            enableParallelRangeDownloads: true,
            parallelChunkSizeBytes: 1024,
            parallelStreamCount: 4
        )

        V101MockRangeURLProtocol.state.withLock { st in
            st.payload = payload
            st.probeMode = .supportRange
            st.failRangesStartingAtOrAbove = nil
            st.requestedRanges = []
            st.seenExpensiveFlags = []
            st.seenConstrainedFlags = []
            st.jitterDelayMicros = true
        }

        let installedURL = try await store.installEntry(entry, allowExpensiveNetwork: false, isExpensiveNetwork: false, isConstrainedNetwork: false)
        #expect(try Data(contentsOf: installedURL) == payload)
        let metaURL = tmpModels.appendingPathComponent("\(entry.filename).partial.meta")
        #expect(!FileManager.default.fileExists(atPath: metaURL.path))
    }

    // MARK: - H3: Metered / Low Data Mode Enforcement Across All Session & Request Paths

    @Test("H3: URLSessionConfiguration and URLRequests enforce allowsExpensiveNetworkAccess and allowsConstrainedNetworkAccess")
    func meteredAndLowDataModeEnforcedEverywhere() async throws {
        // Direct configuration factory checks
        let restricted = ModelStore.makeDownloadSessionConfiguration(
            base: nil,
            ephemeralFallback: false,
            allowExpensiveNetwork: false,
            waitsForConnectivity: true
        )
        #expect(restricted.allowsExpensiveNetworkAccess == false)
        #expect(restricted.allowsConstrainedNetworkAccess == false)

        let permitted = ModelStore.makeDownloadSessionConfiguration(
            base: nil,
            ephemeralFallback: true,
            allowExpensiveNetwork: true,
            waitsForConnectivity: false
        )
        #expect(permitted.allowsExpensiveNetworkAccess == true)
        #expect(permitted.allowsConstrainedNetworkAccess == true)

        // End-to-end request checks on BOTH parallel Range path (probe + 4 workers) and sequential path
        let tmpModels = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-v101-h3-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpModels) }

        let (payload, sha) = Self.deterministicPayload(size: 4 * 1024)
        let mockConfig = URLSessionConfiguration.ephemeral
        mockConfig.protocolClasses = [V101MockRangeURLProtocol.self]

        // 1. Parallel path with allowExpensiveNetwork = false
        let parallelStore = ModelStore(
            modelsDirectory: tmpModels,
            sessionConfiguration: mockConfig,
            enableParallelRangeDownloads: true,
            parallelChunkSizeBytes: 1024,
            parallelStreamCount: 2
        )
        let entryPar = Self.makeEntry(id: "h3-parallel", bytes: payload.count, sha256: sha)
        V101MockRangeURLProtocol.state.withLock { st in
            st.payload = payload
            st.probeMode = .supportRange
            st.failRangesStartingAtOrAbove = nil
            st.requestedRanges = []
            st.seenExpensiveFlags = []
            st.seenConstrainedFlags = []
            st.jitterDelayMicros = false
        }
        _ = try await parallelStore.installEntry(entryPar, allowExpensiveNetwork: false, isExpensiveNetwork: false, isConstrainedNetwork: false)
        let (parExp, parCon) = V101MockRangeURLProtocol.state.withLock { ($0.seenExpensiveFlags, $0.seenConstrainedFlags) }
        #expect(parExp.count >= 5) // 1 probe + 4 chunks
        #expect(parExp.allSatisfy { $0 == false })
        #expect(parCon.allSatisfy { $0 == false })

        // 2. Sequential path with allowExpensiveNetwork = false, then = true
        let seqStore = ModelStore(
            modelsDirectory: tmpModels,
            sessionConfiguration: mockConfig,
            enableParallelRangeDownloads: false
        )
        let entrySeqFalse = Self.makeEntry(id: "h3-seq-false", bytes: payload.count, sha256: sha)
        V101MockRangeURLProtocol.state.withLock { st in
            st.probeMode = .unsupported200
            st.seenExpensiveFlags = []
            st.seenConstrainedFlags = []
        }
        _ = try await seqStore.installEntry(entrySeqFalse, allowExpensiveNetwork: false, isExpensiveNetwork: false, isConstrainedNetwork: false)
        let (seqExpF, seqConF) = V101MockRangeURLProtocol.state.withLock { ($0.seenExpensiveFlags, $0.seenConstrainedFlags) }
        #expect(!seqExpF.isEmpty && seqExpF.allSatisfy { $0 == false })
        #expect(!seqConF.isEmpty && seqConF.allSatisfy { $0 == false })

        let entrySeqTrue = Self.makeEntry(id: "h3-seq-true", bytes: payload.count, sha256: sha)
        V101MockRangeURLProtocol.state.withLock { st in
            st.seenExpensiveFlags = []
            st.seenConstrainedFlags = []
        }
        _ = try await seqStore.installEntry(entrySeqTrue, allowExpensiveNetwork: true, isExpensiveNetwork: true, isConstrainedNetwork: true)
        let (seqExpT, seqConT) = V101MockRangeURLProtocol.state.withLock { ($0.seenExpensiveFlags, $0.seenConstrainedFlags) }
        #expect(!seqExpT.isEmpty && seqExpT.allSatisfy { $0 == true })
        #expect(!seqConT.isEmpty && seqConT.allSatisfy { $0 == true })
    }

    // MARK: - P2: MCP Client Config JSON Escaping

    @Test("P2: UpcelloMCPClientConfig escapes quotes, backslashes, spaces, and Unicode via JSONSerialization")
    func mcpClientConfigJSONEscaping() throws {
        let cmd = #"/Users/Pat "The" Dev/Tools\bin/upcello"#
        let dir = #"/Users/Pat/My "Photos" \ 2026/Été"#
        let json = UpcelloMCPClientConfig.serverConfigJSON(commandPath: cmd, allowDirectory: dir)

        let data = try #require(json.data(using: .utf8))
        let root = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let servers = try #require(root["mcpServers"] as? [String: Any])
        let upcello = try #require(servers["upcello"] as? [String: Any])

        #expect(upcello["command"] as? String == cmd)
        #expect(upcello["args"] as? [String] == ["mcp", "--allow-dir", dir])
    }
}

// MARK: - Phase 2D: StreamingPNGEncoder, Adaptive Thermal Governor, 3-Stage Batch Pipeline & MCP Idle Unload

@Suite("Phase 2D: Streaming PNG, Adaptive Thermal, 3-Stage Batch & MCP Idle Unload Tests")
struct Phase2DRuntimeIOAndPipelineTests {
    /// Decodes a PNG buffer via `CGImageSource` and returns raw decoded pixel bytes (`CGDataProvider.data`)
    /// along with dimensions, bit depth, alpha info, color space, and ImageIO properties dictionary.
    private static func decodePNGViaCGImageSource(_ pngData: Data) throws -> (
        width: Int,
        height: Int,
        bitsPerComponent: Int,
        hasAlpha: Bool,
        iccData: Data?,
        properties: [CFString: Any],
        pixelBytes: Data
    ) {
        let src = try #require(CGImageSourceCreateWithData(pngData as CFData, nil))
        let props = (CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any]) ?? [:]
        let opts: [CFString: Any] = [
            kCGImageSourceShouldCache: false,
            kCGImageSourceShouldAllowFloat: false,
        ]
        let cg = try #require(CGImageSourceCreateImageAtIndex(src, 0, opts as CFDictionary))
        let rawData = try #require(cg.dataProvider?.data as Data?)
        let hasAlpha: Bool
        switch cg.alphaInfo {
        case .first, .last, .premultipliedFirst, .premultipliedLast, .alphaOnly:
            hasAlpha = true
        default:
            hasAlpha = false
        }
        return (
            width: cg.width,
            height: cg.height,
            bitsPerComponent: cg.bitsPerComponent,
            hasAlpha: hasAlpha,
            iccData: cg.colorSpace?.copyICCData() as Data?,
            properties: props,
            pixelBytes: rawData
        )
    }

    private static func makeSyntheticSummary(
        inputURL: URL,
        outputURL: URL,
        gpuMs: Double = 42.0
    ) -> UpcelloFileUpscaleSummary {
        UpcelloFileUpscaleSummary(
            inputPath: inputURL.path,
            outputPath: outputURL.path,
            format: "png",
            bitDepth: 8,
            inputWidth: 64,
            inputHeight: 64,
            workingWidth: 64,
            workingHeight: 64,
            outputWidth: 256,
            outputHeight: 256,
            scale: 4,
            creativity: 4,
            creativityLabel: "Balanced",
            wasDownscaledForOutputCap: false,
            preservedICCProfile: true,
            preservedAlpha: false,
            preservedGainMap: false,
            tierID: 1,
            heapMiB: 768,
            ringBufferMiB: 0,
            psoArchiveHit: true,
            psoCompileMilliseconds: 1.0,
            tileRows: 1,
            tileColumns: 1,
            totalTiles: 1,
            vaeEncGpuMilliseconds: 10,
            ditGpuMilliseconds: 20,
            vaeDecGpuMilliseconds: 10,
            tilingGpuMilliseconds: 2,
            totalGpuMilliseconds: gpuMs,
            totalWallMilliseconds: gpuMs + 5
        )
    }

    @Test("R5: StreamingPNGEncoder matches ParallelPNGEncoder pixel-for-pixel across 8/16-bit RGB/RGBA with Display P3 ICC, EXIF & IPTC XMP")
    func streamingPNGMatchesParallelPNGPixelForPixel() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-spng-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let p3 = try #require(CGColorSpace(name: CGColorSpace.displayP3))
        let icc = try #require(p3.copyICCData() as Data?)

        // Non-trivial height spanning multiple arbitrary bands (including a 768-row tile band + uneven tail!)
        let w = 139
        let h = 911
        var rgb = [Float](repeating: 0, count: w * h * 3)
        var alpha = [Float](repeating: 1, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let p = y * w + x
                rgb[p * 3 + 0] = Float((x * 7 + y * 3) % 257) / 256.0
                rgb[p * 3 + 1] = Float((y * 11 + x * 5) % 509) / 508.0
                rgb[p * 3 + 2] = Float(((x ^ y) * 13) % 1021) / 1020.0
                alpha[p] = Float((x * 3 + y * 2 + 17) % 101) / 100.0
            }
        }

        // Synthesize realistic EXIF + IPTC XMP metadata chunks via UpcelloImageIO metadata path
        let exifProps: [CFString: Any] = [
            kCGImagePropertyTIFFDictionary: [
                kCGImagePropertyTIFFMake: "UpcelloCam",
                kCGImagePropertyTIFFModel: "M6-Darkroom",
            ] as [CFString: Any],
            kCGImagePropertyExifDictionary: [
                kCGImagePropertyExifLensModel: "50mm f/1.4",
                kCGImagePropertyExifDateTimeOriginal: "2026:11:29 12:00:00",
            ] as [CFString: Any],
            kCGImagePropertyGPSDictionary: [
                kCGImagePropertyGPSLatitude: 45.5017,
                kCGImagePropertyGPSLatitudeRef: "N",
            ] as [CFString: Any],
        ]
        let meta = UpcelloSourceMetadata(
            width: w,
            height: h,
            originalBitDepth: 16,
            hasAlpha: true,
            colorSpaceICCData: icc,
            colorSpaceName: p3.name as String?,
            properties: UpcelloSendableProperties(exifProps)
        )
        let exportPolicy = MetadataExportPolicy(
            stripGPS: true,
            includeIPTCDigitalSourceType: true,
            colorManagement: .wideGamutPreserve
        )
        let bandSchedule = [768, 127, 1, 15] // sums to 911; exercises tall multi-slab band + 1-row band + odd tail!
        #expect(bandSchedule.reduce(0, +) == h)

        for (bits, withAlpha) in [(8, false), (8, true), (16, false), (16, true)] {
            // 1. Reference ParallelPNGEncoder via UpcelloImageIO.encode
            let refURL = tmpDir.appendingPathComponent("ref_\(bits)_\(withAlpha ? "rgba" : "rgb").png")
            try UpcelloImageIO.encode(
                rgbHWC: rgb,
                width: w,
                height: h,
                alphaPlane: withAlpha ? alpha : nil,
                metadata: meta,
                to: refURL,
                format: .png,
                bitDepth: bits,
                metadataPolicy: exportPolicy,
                useParallelPNG: true
            )
            let refPNG = try Data(contentsOf: refURL)
            let refDecoded = try Self.decodePNGViaCGImageSource(refPNG)

            // 2. Band-by-band FP32 StreamingPNGEncoder via UpcelloImageIO.makeStreamingPNGEncoder
            let streamURL = tmpDir.appendingPathComponent("stream_fp32_\(bits)_\(withAlpha ? "rgba" : "rgb").png")
            let encoder = try UpcelloImageIO.makeStreamingPNGEncoder(
                width: w,
                height: h,
                hasAlpha: withAlpha,
                bitDepth: bits,
                metadata: meta,
                metadataPolicy: exportPolicy,
                to: streamURL
            )
            var yCursor = 0
            for bandRows in bandSchedule {
                let startPix = yCursor * w
                let endPix = (yCursor + bandRows) * w
                let rgbBand = Array(rgb[(startPix * 3)..<(endPix * 3)])
                let alphaBand: [Float]? = withAlpha ? Array(alpha[startPix..<endPix]) : nil
                try encoder.submitFP32Band(rgbHWC: rgbBand, alphaPlane: alphaBand, rowCount: bandRows)
                yCursor += bandRows
            }
            #expect(encoder.submittedRowCount == h)
            try encoder.finish()

            let streamPNG = try Data(contentsOf: streamURL)
            let streamDecoded = try Self.decodePNGViaCGImageSource(streamPNG)

            #expect(streamDecoded.width == w)
            #expect(streamDecoded.height == h)
            #expect(streamDecoded.bitsPerComponent == bits)
            #expect(streamDecoded.hasAlpha == withAlpha)
            #expect(streamDecoded.iccData == refDecoded.iccData)
            #expect(streamDecoded.pixelBytes == refDecoded.pixelBytes)

            // Verify EXIF preserved, GPS stripped, and IPTC DigitalSourceType present
            let exifOut = streamDecoded.properties[kCGImagePropertyExifDictionary] as? [CFString: Any]
            #expect(exifOut?[kCGImagePropertyExifLensModel] as? String == "50mm f/1.4")
            #expect(streamDecoded.properties[kCGImagePropertyGPSDictionary] == nil)
            let iptcOut = streamDecoded.properties[kCGImagePropertyIPTCDictionary] as? [CFString: Any]
            #expect(iptcOut != nil)

            // 3. Pre-quantized GPU-format band submission (`RGB8`/`RGBA8`/`RGB16BE`/`RGBA16BE`) -> in-memory Data
            let memEncoder = try StreamingPNGEncoder(
                width: w,
                height: h,
                hasAlpha: withAlpha,
                bitDepth: bits,
                iccProfileData: icc,
                digitalSourceTypeURI: MetadataExportPolicy.iptcCompositeTrainedAlgorithmicMediaURI
            )
            let channels = withAlpha ? 4 : 3
            let bpp = channels * (bits / 8)
            var yQ = 0
            for bandRows in bandSchedule {
                var packed = Data(count: bandRows * w * bpp)
                unsafe packed.withUnsafeMutableBytes { raw in
                    let dst = unsafe raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
                    for ly in 0..<bandRows {
                        let y = yQ + ly
                        for x in 0..<w {
                            let p = y * w + x
                            let d = (ly * w + x) * bpp
                            if bits == 8 {
                                unsafe dst[d + 0] = UInt8(min(max((rgb[p * 3 + 0] * 255.0).rounded(), 0.0), 255.0))
                                unsafe dst[d + 1] = UInt8(min(max((rgb[p * 3 + 1] * 255.0).rounded(), 0.0), 255.0))
                                unsafe dst[d + 2] = UInt8(min(max((rgb[p * 3 + 2] * 255.0).rounded(), 0.0), 255.0))
                                if withAlpha {
                                    unsafe dst[d + 3] = UInt8(min(max((alpha[p] * 255.0).rounded(), 0.0), 255.0))
                                }
                            } else {
                                let r16 = UInt16(min(max((rgb[p * 3 + 0] * 65535.0).rounded(), 0.0), 65535.0))
                                let g16 = UInt16(min(max((rgb[p * 3 + 1] * 65535.0).rounded(), 0.0), 65535.0))
                                let b16 = UInt16(min(max((rgb[p * 3 + 2] * 65535.0).rounded(), 0.0), 65535.0))
                                unsafe dst[d + 0] = UInt8(r16 >> 8)
                                unsafe dst[d + 1] = UInt8(r16 & 0xFF)
                                unsafe dst[d + 2] = UInt8(g16 >> 8)
                                unsafe dst[d + 3] = UInt8(g16 & 0xFF)
                                unsafe dst[d + 4] = UInt8(b16 >> 8)
                                unsafe dst[d + 5] = UInt8(b16 & 0xFF)
                                if withAlpha {
                                    let a16 = UInt16(min(max((alpha[p] * 65535.0).rounded(), 0.0), 65535.0))
                                    unsafe dst[d + 6] = UInt8(a16 >> 8)
                                    unsafe dst[d + 7] = UInt8(a16 & 0xFF)
                                }
                            }
                        }
                    }
                }
                try memEncoder.submitPreQuantizedBand(packed, rowCount: bandRows)
                yQ += bandRows
            }
            let preQuantPNG = try memEncoder.finishData()
            let preQuantDecoded = try Self.decodePNGViaCGImageSource(preQuantPNG)
            #expect(preQuantDecoded.pixelBytes == refDecoded.pixelBytes)
            #expect(preQuantDecoded.bitsPerComponent == bits)
            #expect(preQuantDecoded.hasAlpha == withAlpha)
        }

        // 4. Verify incomplete finish throws & cancel cleans up temporary file without touching destination URL
        let abortedURL = tmpDir.appendingPathComponent("aborted.png")
        let incompleteEnc = try StreamingPNGEncoder(width: 16, height: 16, hasAlpha: false, bitDepth: 8, to: abortedURL)
        try incompleteEnc.submitFP32Band(rgbHWC: [Float](repeating: 0.5, count: 16 * 8 * 3), rowCount: 8)
        #expect(throws: ParallelPNGError.self) {
            try incompleteEnc.finish()
        }
        #expect(!FileManager.default.fileExists(atPath: abortedURL.path))
        let leftovers = try FileManager.default.contentsOfDirectory(atPath: tmpDir.path)
            .filter { $0.hasPrefix(".upcello-spng-") }
        #expect(leftovers.isEmpty)
    }

    @Test("R9: AdaptiveThermalGovernor stays low-overhead on transient .serious and escalates on persistent .serious or >25% DVFS drift")
    func adaptiveThermalGovernorEscalationAndRecovery() {
        // Scenario A: Healthy nominal baseline -> transient .serious (<=3 tiles, steady DVFS) -> persistent .serious (>3 tiles) -> recovery
        var gov = AdaptiveThermalGovernor()
        let gNom1 = gov.evaluate(level: .nominal, isLowPowerModeEnabled: false, tileDurationMs: 4000)
        #expect(gNom1.interCommandBufferCooldownMs == 0)
        #expect(gNom1.allowCommandBufferOverlap == true)
        #expect(!gNom1.shouldPauseAtTileBoundary)

        let gNom2 = gov.evaluate(level: .fair, isLowPowerModeEnabled: false, tileDurationMs: 4000)
        #expect(gNom2.interCommandBufferCooldownMs == 0)
        #expect(gNom2.allowCommandBufferOverlap == true)
        #expect(gov.state.hasHealthyBaseline)
        #expect(gov.state.emaBaselineTileMs == 4000.0)

        // Tiles 1..3 of .serious with steady DVFS (<= 25% drift): strictly in 0..250 ms
        let gSer1 = gov.evaluate(level: .serious, isLowPowerModeEnabled: false, tileDurationMs: 4050)
        #expect(gSer1.interCommandBufferCooldownMs == 0)
        #expect(!gSer1.allowCommandBufferOverlap)
        #expect(!gSer1.shouldPauseAtTileBoundary)

        let gSer2 = gov.evaluate(level: .serious, isLowPowerModeEnabled: false, tileDurationMs: 4160)
        #expect((0...250).contains(gSer2.interCommandBufferCooldownMs))
        #expect(gSer2.interCommandBufferCooldownMs > 0)

        let gSer3 = gov.evaluate(level: .serious, isLowPowerModeEnabled: false, tileDurationMs: 4400) // +10% drift
        #expect((0...250).contains(gSer3.interCommandBufferCooldownMs))
        #expect(gSer3.interCommandBufferCooldownMs >= gSer2.interCommandBufferCooldownMs)

        // Tile 4 of consecutive .serious (> 3 tiles): escalates into 500..1500 ms
        let gSer4 = gov.evaluate(level: .serious, isLowPowerModeEnabled: false, tileDurationMs: 4400)
        #expect((500...1500).contains(gSer4.interCommandBufferCooldownMs))
        #expect(gSer4.interCommandBufferCooldownMs == 500)

        // Continued persistence ramps up and caps at 1500 ms
        let gSer5 = gov.evaluate(level: .serious, isLowPowerModeEnabled: false, tileDurationMs: 4400)
        #expect(gSer5.interCommandBufferCooldownMs > gSer4.interCommandBufferCooldownMs)
        var lastCooldown = gSer5.interCommandBufferCooldownMs
        for _ in 0..<8 {
            lastCooldown = gov.evaluate(level: .serious, isLowPowerModeEnabled: false, tileDurationMs: 4400).interCommandBufferCooldownMs
        }
        #expect(lastCooldown == 1500)

        // Healthy EMA baseline must NOT have drifted upward during .serious!
        #expect(gov.state.emaBaselineTileMs == 4000.0)

        // Recovery back to .nominal resets consecutive streak
        let gRec = gov.evaluate(level: .nominal, isLowPowerModeEnabled: false, tileDurationMs: 4000)
        #expect(gRec.interCommandBufferCooldownMs == 0)
        #expect(gRec.allowCommandBufferOverlap == true)
        #expect(gov.state.consecutiveSeriousTiles == 0)

        // Scenario B: Sudden >25% DVFS latency drift on Tile 1 of .serious immediately escalates to 500..1500 ms
        let gDrift = gov.evaluate(level: .serious, isLowPowerModeEnabled: false, tileDurationMs: 5400) // +35% drift
        #expect((500...1500).contains(gDrift.interCommandBufferCooldownMs))
        #expect(gDrift.interCommandBufferCooldownMs >= 700)
        #expect(!gDrift.shouldPauseAtTileBoundary)

        // Scenario C: .critical pauses immediately at tile boundary
        let gCrit = gov.evaluate(level: .critical, isLowPowerModeEnabled: false, tileDurationMs: 6000)
        #expect(gCrit.shouldPauseAtTileBoundary)
        #expect(!gCrit.allowCommandBufferOverlap)
    }

    @Test("R9: BatchQueueCoordinator 3-stage pipeline overlaps Decode(k+1) + GPU(k) + Encode(k-1) with bounded concurrency, strict order, error isolation & cancellation")
    func batchQueue3StagePipelineOrderOverlapAndCancellation() async {
        struct Telemetry: Sendable {
            var activeDecode = 0
            var maxDecode = 0
            var activeGPU = 0
            var maxGPU = 0
            var activeEncode = 0
            var maxEncode = 0
            var observedDecodeDuringGPU = false
            var observedEncodeDuringGPU = false
            var startedIndices: [Int] = []
            var completedIndices: [Int] = []
            var cancelledOutputs: [Int] = []
        }

        let metrics = OSAllocatedUnfairLock<Telemetry>(initialState: Telemetry())
        let inputs = (0..<5).map { URL(fileURLWithPath: "/tmp/batch_in_\($0).png") }
        let outputs = (0..<5).map { URL(fileURLWithPath: "/tmp/batch_out_\($0).png") }

        // 1. Happy path + per-item error isolation (item 2 fails decode; items 0,1,3,4 succeed in exact order 0..4)
        let summary = await BatchQueueCoordinator.runPipelined(
            inputs: inputs,
            outputURLs: outputs,
            decodeStage: { url in
                metrics.withLock { st in
                    st.activeDecode += 1
                    st.maxDecode = max(st.maxDecode, st.activeDecode)
                    if st.activeGPU > 0 { st.observedDecodeDuringGPU = true }
                }
                defer { metrics.withLock { $0.activeDecode -= 1 } }
                try await Task.sleep(for: .milliseconds(35))
                if url.lastPathComponent == "batch_in_2.png" {
                    throw UpcelloImageIOError.cannotOpenSource(url)
                }
                return url.lastPathComponent
            },
            gpuStage: { idx, _, _, decodedName, onTile in
                metrics.withLock { st in
                    st.activeGPU += 1
                    st.maxGPU = max(st.maxGPU, st.activeGPU)
                    if st.activeDecode > 0 { st.observedDecodeDuringGPU = true }
                    if st.activeEncode > 0 { st.observedEncodeDuringGPU = true }
                }
                defer { metrics.withLock { $0.activeGPU -= 1 } }
                try await Task.sleep(for: .milliseconds(25))
                metrics.withLock { st in
                    if st.activeDecode > 0 { st.observedDecodeDuringGPU = true }
                    if st.activeEncode > 0 { st.observedEncodeDuringGPU = true }
                }
                try await Task.sleep(for: .milliseconds(35))
                onTile(1, 1, 25.0)
                return (idx, decodedName)
            },
            encodeStage: { idx, inURL, outURL, gpuOut in
                metrics.withLock { st in
                    st.activeEncode += 1
                    st.maxEncode = max(st.maxEncode, st.activeEncode)
                    if st.activeGPU > 0 { st.observedEncodeDuringGPU = true }
                }
                defer { metrics.withLock { $0.activeEncode -= 1 } }
                try await Task.sleep(for: .milliseconds(25))
                metrics.withLock { st in
                    if st.activeGPU > 0 { st.observedEncodeDuringGPU = true }
                }
                try await Task.sleep(for: .milliseconds(20))
                #expect(gpuOut.0 == idx)
                return Self.makeSyntheticSummary(inputURL: inURL, outputURL: outURL, gpuMs: 25.0)
            },
            cancelPendingGPUOutput: { gpuOut in
                metrics.withLock { $0.cancelledOutputs.append(gpuOut.0) }
            },
            onEvent: { ev in
                metrics.withLock { st in
                    switch ev {
                    case .itemStarted(let i, _, _): st.startedIndices.append(i)
                    case .itemCompleted(let out): st.completedIndices.append(out.index)
                    default: break
                    }
                }
            }
        )

        let snap = metrics.withLock { $0 }
        #expect(!summary.cancelled)
        #expect(summary.totalItems == 5)
        #expect(summary.succeededCount == 4)
        #expect(summary.failedCount == 1)
        #expect(summary.items.map(\.index) == [0, 1, 2, 3, 4])
        #expect(summary.items[2].succeeded == false)
        #expect(snap.startedIndices == [0, 1, 2, 3, 4])
        #expect(snap.completedIndices == [0, 1, 2, 3, 4])
        #expect(snap.maxDecode == 1)
        #expect(snap.maxGPU == 1)
        #expect(snap.maxEncode == 1)
        #expect(snap.observedDecodeDuringGPU)
        #expect(snap.observedEncodeDuringGPU)

        // 2. Cancellation mid-batch cleanly aborts remaining work and triggers cleanup on in-flight encode
        let cancelMetrics = OSAllocatedUnfairLock<Telemetry>(initialState: Telemetry())
        let cancelTask = Task {
            await BatchQueueCoordinator.runPipelined(
                inputs: inputs,
                outputURLs: outputs,
                decodeStage: { url in
                    try await Task.sleep(for: .milliseconds(20))
                    return url.lastPathComponent
                },
                gpuStage: { idx, _, _, _, _ in
                    try await Task.sleep(for: .milliseconds(80))
                    return idx
                },
                encodeStage: { _, inURL, outURL, _ in
                    try await Task.sleep(for: .milliseconds(120))
                    return Self.makeSyntheticSummary(inputURL: inURL, outputURL: outURL)
                },
                cancelPendingGPUOutput: { idx in
                    cancelMetrics.withLock { $0.cancelledOutputs.append(idx) }
                }
            )
        }
        try? await Task.sleep(for: .milliseconds(130))
        cancelTask.cancel()
        let cancelledSummary = await cancelTask.value
        #expect(cancelledSummary.cancelled)
        #expect(cancelledSummary.items.count < inputs.count)
    }

    @Test("R9: MCPIdleUnloadController defaults to 120s, resets on consecutive inference calls, and auto-unloads when idle")
    func mcpIdleAutoUnloadTimer() async {
        #expect(UpcelloMCPServer.defaultIdleUnloadTimeout == .seconds(120))

        let unloadCount = OSAllocatedUnfairLock<Int>(initialState: 0)
        let controller = MCPIdleUnloadController(
            idleTimeout: .milliseconds(120),
            unloadAction: {
                unloadCount.withLock { $0 += 1 }
            }
        )

        // Call 1 finishes -> arms idle unload timer
        await controller.beginInferenceActivity()
        await controller.endInferenceActivity()
        #expect(await controller.hasPendingIdleUnload())

        // Call 2 begins BEFORE timeout -> must cancel pending unload timer so model stays hot
        try? await Task.sleep(for: .milliseconds(60))
        await controller.beginInferenceActivity()
        #expect(!(await controller.hasPendingIdleUnload()))
        try? await Task.sleep(for: .milliseconds(90))
        #expect(unloadCount.withLock { $0 } == 0)

        // Call 2 finishes -> re-arms timer; leaving idle past 120 ms fires unload exactly once
        await controller.endInferenceActivity()
        #expect(await controller.hasPendingIdleUnload())
        try? await Task.sleep(for: .milliseconds(220))
        #expect(unloadCount.withLock { $0 } == 1)
        #expect(!(await controller.hasPendingIdleUnload()))

        // Shutdown unloads immediately
        await controller.cancelAndUnloadNow()
        #expect(unloadCount.withLock { $0 } == 2)
    }

    @Test("R5: Direct GPU streaming PNG routing, pre-validation, and unloaded-engine error")
    func directGPUStreamingPNGRoutingAndParity() async throws {
        // 1. Verify exact routing across formats, bit depths, alpha, color conversion, and checkpoints
        #expect(UpcelloImagePipeline.directStreamingPNGPixelFormat(
            format: .png, bitDepth: 8, hasAlpha: false, needsColorConversion: false, usesTileCheckpoint: false
        ) == .rgb8)
        #expect(UpcelloImagePipeline.directStreamingPNGPixelFormat(
            format: .png, bitDepth: 8, hasAlpha: true, needsColorConversion: false, usesTileCheckpoint: false
        ) == .rgba8)
        #expect(UpcelloImagePipeline.directStreamingPNGPixelFormat(
            format: .png, bitDepth: 16, hasAlpha: false, needsColorConversion: false, usesTileCheckpoint: false
        ) == .rgb16BE)
        #expect(UpcelloImagePipeline.directStreamingPNGPixelFormat(
            format: .png, bitDepth: 16, hasAlpha: true, needsColorConversion: false, usesTileCheckpoint: false
        ) == .rgba16BE)
        // Opaque PNG with sRGB color-space conversion still streams zero-alloc via FP32 bands
        #expect(UpcelloImagePipeline.directStreamingPNGPixelFormat(
            format: .png, bitDepth: 8, hasAlpha: false, needsColorConversion: true, usesTileCheckpoint: false
        ) == .rgbF32)
        // Alpha PNG with sRGB conversion, multi-tile checkpoints, and non-PNG formats keep full-frame path
        #expect(UpcelloImagePipeline.directStreamingPNGPixelFormat(
            format: .png, bitDepth: 8, hasAlpha: true, needsColorConversion: true, usesTileCheckpoint: false
        ) == nil)
        #expect(UpcelloImagePipeline.directStreamingPNGPixelFormat(
            format: .png, bitDepth: 8, hasAlpha: false, needsColorConversion: false, usesTileCheckpoint: true
        ) == nil)
        #expect(UpcelloImagePipeline.directStreamingPNGPixelFormat(
            format: .heic, bitDepth: 8, hasAlpha: false, needsColorConversion: false, usesTileCheckpoint: false
        ) == nil)

        #expect(StreamPixelFormat.rgbF32.bytesPerPixel == 12 && !StreamPixelFormat.rgbF32.isPackedGPU)
        #expect(StreamPixelFormat.rgb8.bytesPerPixel == 3 && StreamPixelFormat.rgb8.isPackedGPU)
        #expect(StreamPixelFormat.rgba8.bytesPerPixel == 4 && StreamPixelFormat.rgba8.isPackedGPU)
        #expect(StreamPixelFormat.rgb16BE.bytesPerPixel == 6 && StreamPixelFormat.rgb16BE.isPackedGPU)
        #expect(StreamPixelFormat.rgba16BE.bytesPerPixel == 8 && StreamPixelFormat.rgba16BE.isPackedGPU)

        // 2. Pre-validation rejects unloaded engine cleanly without allocating full-frame buffers
        let unloaded = UpcelloInferenceEngine()
        var threwNotLoaded = false
        do {
            _ = try await unsafe unloaded.upscaleRGBImageStreaming(
                srcRGBHWC: [Float](repeating: 0.5, count: 16 * 16 * 3),
                srcWidth: 16,
                srcHeight: 16,
                scale: .x4,
                pixelFormat: .rgb8,
                onBand: { _, _, _, _, _ in true }
            )
        } catch UpcelloEngineError.modelNotLoaded {
            threwNotLoaded = true
        }
        #expect(threwNotLoaded)
    }

    @Test("R5: Live Studio streaming PNG parity vs non-streaming export",
          .enabled(if: ProcessInfo.processInfo.environment["UPCELLO_RUN_LIVE_STREAM_TEST"] == "1",
                   "Run scripts/dev.sh live-test with Studio installed"))
    func liveStudioStreamingPNGParity() async throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let repoStudioURL = repoRoot.appendingPathComponent("Models/packed/kandinsky-sr2-studio.upcello")
        let resolvedStudioURL: URL?
        if FileManager.default.fileExists(atPath: repoStudioURL.path) {
            resolvedStudioURL = repoStudioURL
        } else {
            resolvedStudioURL = try? await ModelStore.shared.resolveModelURL(specifier: "studio")
        }
        let modelURL = try #require(resolvedStudioURL, "Live parity requires Studio")
        try #require(FileManager.default.fileExists(atPath: modelURL.path))

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-r5-stream-parity-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        // Deterministic 128x128 RGB+Alpha test image (x4 -> 512x512 single-tile GPU packed finalize)
        let w = 128
        let h = 128
        var srcRGB = [Float](repeating: 0, count: w * h * 3)
        var srcAlpha = [Float](repeating: 1, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let p = y * w + x
                srcRGB[p * 3 + 0] = Float(x) / Float(w - 1)
                srcRGB[p * 3 + 1] = Float(y) / Float(h - 1)
                srcRGB[p * 3 + 2] = 0.25 + 0.5 * Float((x &* 5 + y &* 7) % 64) / 63.0
                srcAlpha[p] = 0.2 + 0.8 * Float((x + y) % 128) / 127.0
            }
        }
        let srgb = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        let decoded = UpcelloDecodedImage(
            width: w,
            height: h,
            originalBitDepth: 8,
            hasAlpha: true,
            rgbHWC: srcRGB,
            alphaPlane: srcAlpha,
            colorSpaceICCData: srgb.copyICCData() as Data?,
            colorSpaceName: srgb.name as String?,
            properties: nil,
            gainMap: nil
        )
        let meta = decoded.metadata
        let inDummy = tmpDir.appendingPathComponent("input.png")
        let streamOut = tmpDir.appendingPathComponent("stream_rgba8.png")
        let refOut = tmpDir.appendingPathComponent("ref_rgba8.png")

        let engine = UpcelloInferenceEngine()
        let gpuRes = try await UpcelloImagePipeline.upscaleDecodedForBatch(
            decoded: decoded,
            inputURL: inDummy,
            outputURL: streamOut,
            modelURL: modelURL,
            scale: .x4,
            creativity: .balanced,
            requestedBitDepth: 8,
            requestedFormat: .png,
            engine: engine
        )
        let summary = try UpcelloImagePipeline.finishBatchExport(gpuRes)
        #expect(summary.preservedAlpha)
        #expect(summary.outputWidth == w * 4 && summary.outputHeight == h * 4)

        let inMem = try await UpcelloImagePipeline.upscaleInMemory(
            decoded: decoded,
            inputPath: inDummy.path,
            modelURL: modelURL,
            scale: .x4,
            creativity: .balanced,
            engine: engine
        )
        try UpcelloImageIO.encode(
            rgbHWC: inMem.rgbHWC,
            width: inMem.width,
            height: inMem.height,
            alphaPlane: inMem.alphaPlane,
            metadata: meta,
            to: refOut,
            format: .png,
            bitDepth: 8
        )

        let streamDecoded = try Self.decodePNGViaCGImageSource(try Data(contentsOf: streamOut))
        let refDecoded = try Self.decodePNGViaCGImageSource(try Data(contentsOf: refOut))
        #expect(streamDecoded.width == refDecoded.width)
        #expect(streamDecoded.height == refDecoded.height)
        #expect(streamDecoded.bitsPerComponent == 8)
        #expect(streamDecoded.hasAlpha)
        #expect(streamDecoded.pixelBytes.count == refDecoded.pixelBytes.count)

        var maxByteDiff = 0
        for (a, b) in zip(streamDecoded.pixelBytes, refDecoded.pixelBytes) {
            let d = abs(Int(a) - Int(b))
            if d > maxByteDiff { maxByteDiff = d }
        }
        #expect(maxByteDiff <= 1, "Streaming GPU RGBA8 PNG drifted by \(maxByteDiff)/255 vs non-streaming encode")
    }

    @Test("R7: Tile boundary thermal callback propagates allowCommandBufferOverlap transitions cleanly")
    func thermalBoundaryPropagatesCommandBufferOverlap() {
        let levelBox = OSAllocatedUnfairLock<ThermalLevel>(initialState: .nominal)
        let lpmBox = OSAllocatedUnfairLock<Bool>(initialState: false)
        let observed = OSAllocatedUnfairLock<[Bool]>(initialState: [])

        let handler = unsafe UpcelloImagePipeline.makeTileBoundaryRawHandler(
            checkpointStore: nil,
            initialManifest: nil,
            shouldCancel: { false },
            thermalLevelProvider: { levelBox.withLock { $0 } },
            lowPowerProvider: { lpmBox.withLock { $0 } },
            onCommandBufferOverlapChanged: { allow in
                observed.withLock { $0.append(allow) }
            }
        )

        func invokeTile(_ completed: Int) -> TileBoundaryAction {
            let snap = unsafe TileBoundaryRawSnapshot(
                completedTiles: completed,
                totalTiles: 4,
                emittedRows: 0,
                newlyEmittedStartRow: 0,
                newlyEmittedRowCount: 0,
                newlyEmittedRGBBytes: nil,
                ringBufferBytes: nil,
                activeRingRowStart: 0,
                activeRingRowCount: 0,
                ringRowStrideBytes: 0,
                tileGpuMilliseconds: 2900.0
            )
            return unsafe handler(snap)
        }

        // Tile 1: nominal, normal power -> overlap true
        #expect(invokeTile(1) == .continueRunning)
        // Tile 2: nominal + Low Power Mode -> overlap false
        lpmBox.withLock { $0 = true }
        #expect(invokeTile(2) == .continueRunning)
        // Tile 3: serious (after healthy baseline, 0 ms cooldown on first serious tile) -> overlap false
        lpmBox.withLock { $0 = false }
        levelBox.withLock { $0 = .serious }
        #expect(invokeTile(3) == .continueRunning)
        // Tile 4: recovered to fair -> overlap true
        levelBox.withLock { $0 = .fair }
        #expect(invokeTile(4) == .continueRunning)

        #expect(observed.withLock { $0 } == [true, false, false, true])
    }
}
