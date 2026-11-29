import CryptoKit
import Foundation
import os
import Testing
import UpcelloCore
import UpcelloDesktopCore
import UpcelloEngine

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
            tier: .compact,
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
        let entry = Self.makeEntry(id: "h1a-compact", bytes: payload.count, sha256: sha)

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
        let entry = Self.makeEntry(id: "h1b-compact", bytes: payload.count, sha256: sha)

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
