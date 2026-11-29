import CoreGraphics
import Dispatch
import Foundation
import os
import zlib

public enum ParallelPNGError: Error, LocalizedError, Sendable {
    case invalidDimensions
    case invalidBufferSize(expected: Int, actual: Int)
    case zlibInitFailed(Int32)
    case zlibDeflateFailed(Int32)
    case writeFailed(URL)
    case incompleteImage(expectedRows: Int, receivedRows: Int)
    case alreadyFinished
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .invalidDimensions:
            "PNG width and height must be between 1 and 32768 pixels."
        case .invalidBufferSize(let expected, let actual):
            "PNG pixel buffer length mismatch (expected \(expected) elements, got \(actual))."
        case .zlibInitFailed(let code):
            "zlib deflate initialization failed (code \(code))."
        case .zlibDeflateFailed(let code):
            "zlib deflate failed (code \(code))."
        case .writeFailed(let url):
            "Failed writing PNG file to \(url.path)."
        case .incompleteImage(let expected, let received):
            "Streaming PNG finalized with \(received) of \(expected) expected rows."
        case .alreadyFinished:
            "Streaming PNG encoder has already finished."
        case .cancelled:
            "Streaming PNG encoding was cancelled."
        }
    }
}

public struct PNGExtraChunk: Sendable {
    public let type: String
    public let payload: Data

    public init(type: String, payload: Data) {
        self.type = type
        self.payload = payload
    }
}

/// Native parallel multi-slab lossless PNG encoder using hardware-accelerated `zlib`
/// + exact algebraic `adler32_combine`, supporting streaming file writes (`< 260 MiB` peak RAM
/// even for 8K 16-bit RGBA) and full EXIF/XMP/ICC/IPTC chunk embedding.
public enum ParallelPNGEncoder {
    /// Encodes interleaved FP32 RGB `[H, W, 3]` (+ optional alpha `[H, W]`) to in-memory lossless PNG `Data`.
    public static func encode(
        rgbHWC: [Float],
        alphaPlane: [Float]? = nil,
        width: Int,
        height: Int,
        bitDepth: Int = 8,
        iccProfileData: Data? = nil,
        softwareTag: String = "Upcello",
        digitalSourceTypeURI: String? = nil,
        extraChunks: [PNGExtraChunk] = [],
        compressionLevel: Int32 = 3
    ) throws -> Data {
        var output = Data()
        try encodeStream(
            rgbHWC: rgbHWC,
            alphaPlane: alphaPlane,
            width: width,
            height: height,
            bitDepth: bitDepth,
            iccProfileData: iccProfileData,
            softwareTag: softwareTag,
            digitalSourceTypeURI: digitalSourceTypeURI,
            extraChunks: extraChunks,
            compressionLevel: compressionLevel
        ) { chunk in
            output.append(chunk)
        }
        return output
    }

    /// Streams parallel multi-slab PNG output directly to disk via an atomic temporary file
    /// without materializing a duplicate full-file `Data` buffer in RAM.
    public static func encodeToFile(
        rgbHWC: [Float],
        alphaPlane: [Float]? = nil,
        width: Int,
        height: Int,
        bitDepth: Int = 8,
        iccProfileData: Data? = nil,
        softwareTag: String = "Upcello",
        digitalSourceTypeURI: String? = nil,
        extraChunks: [PNGExtraChunk] = [],
        compressionLevel: Int32 = 3,
        to url: URL
    ) throws {
        let fm = FileManager.default
        let parentDir = url.deletingLastPathComponent()
        try fm.createDirectory(at: parentDir, withIntermediateDirectories: true)
        let tmpURL = parentDir.appendingPathComponent(".upcello-png-\(UUID().uuidString).png")
        defer {
            if fm.fileExists(atPath: tmpURL.path) {
                try? fm.removeItem(at: tmpURL)
            }
        }
        guard fm.createFile(atPath: tmpURL.path, contents: nil) else {
            throw ParallelPNGError.writeFailed(url)
        }
        let handle = try FileHandle(forWritingTo: tmpURL)
        do {
            try encodeStream(
                rgbHWC: rgbHWC,
                alphaPlane: alphaPlane,
                width: width,
                height: height,
                bitDepth: bitDepth,
                iccProfileData: iccProfileData,
                softwareTag: softwareTag,
                digitalSourceTypeURI: digitalSourceTypeURI,
                extraChunks: extraChunks,
                compressionLevel: compressionLevel
            ) { chunk in
                try handle.write(contentsOf: chunk)
            }
            try handle.close()
        } catch {
            try? handle.close()
            throw error
        }
        _ = try fm.replaceItemAt(url, withItemAt: tmpURL, backupItemName: nil, options: [])
    }

    private static func encodeStream(
        rgbHWC: [Float],
        alphaPlane: [Float]?,
        width: Int,
        height: Int,
        bitDepth: Int,
        iccProfileData: Data?,
        softwareTag: String,
        digitalSourceTypeURI: String?,
        extraChunks: [PNGExtraChunk],
        compressionLevel: Int32,
        writeBytes: (Data) throws -> Void
    ) throws {
        guard width > 0, height > 0, width <= 32_768, height <= 32_768 else {
            throw ParallelPNGError.invalidDimensions
        }
        let (pixelCount, ovPixels) = width.multipliedReportingOverflow(by: height)
        let (expectedRGB, ovRGB) = pixelCount.multipliedReportingOverflow(by: 3)
        guard !ovPixels, !ovRGB else {
            throw ParallelPNGError.invalidDimensions
        }
        guard rgbHWC.count == expectedRGB else {
            throw ParallelPNGError.invalidBufferSize(expected: expectedRGB, actual: rgbHWC.count)
        }
        if let alpha = alphaPlane, alpha.count != pixelCount {
            throw ParallelPNGError.invalidBufferSize(expected: pixelCount, actual: alpha.count)
        }

        let hasAlpha = (alphaPlane != nil)
        let channels = hasAlpha ? 4 : 3
        let effectiveBits = (bitDepth >= 16) ? 16 : 8
        let bytesPerSample = effectiveBits / 8
        let bytesPerPixel = channels * bytesPerSample
        let rawRowBytes = 1 + width * bytesPerPixel // filter byte (1 = Sub) + pixel bytes

        // Write PNG signature + IHDR + iCCP + ancillary metadata chunks first
        var headerBlock = buildHeaderBlock(
            width: width,
            height: height,
            effectiveBits: effectiveBits,
            hasAlpha: hasAlpha,
            iccProfileData: iccProfileData,
            softwareTag: softwareTag,
            digitalSourceTypeURI: digitalSourceTypeURI,
            extraChunks: extraChunks
        )

        try writeBytes(headerBlock)
        headerBlock.removeAll(keepingCapacity: false)

        // Partition rows into parallel slabs bounded in RAM (8 slabs on large images, batched so peak RAM stays <= 260 MiB)
        let maxSlabs = max(1, min(ProcessInfo.processInfo.activeProcessorCount, height / 64))
        let slabCount = min(maxSlabs, 8)
        let rowsPerSlab = (height + slabCount - 1) / slabCount
        let estimatedSlabRawBytes = rowsPerSlab * rawRowBytes
        // Each concurrent slab briefly holds rawSlab + deflate outBuf (~2x raw). Cap batch concurrency by memory footprint.
        let batchSize: Int
        if estimatedSlabRawBytes > 32 * 1_048_576 {
            batchSize = min(2, slabCount)
        } else if estimatedSlabRawBytes > 16 * 1_048_576 {
            batchSize = min(4, slabCount)
        } else {
            batchSize = slabCount
        }

        struct SlabResult: @unchecked Sendable {
            var compressed: Data = Data()
            var adler: UInt = 1
            var uncompressedLen: Int = 0
            var error: ParallelPNGError?
        }

        final class SlabStorage: @unchecked Sendable {
            var results: [SlabResult]
            init(count: Int) { self.results = Array(repeating: SlabResult(), count: count) }
        }

        // Streaming 2 MiB IDAT accumulator so zlib header + all compressed slabs + Adler-32 trailer stream cleanly
        let idatChunkMax = 2 * 1_048_576
        var idatBuffer = Data()
        idatBuffer.reserveCapacity(idatChunkMax + 65_536)
        // Standard 2-byte RFC 1950 zlib header: CMF=0x78 (32K deflate), FLG=0x01 (FCHECK: 0x7801 % 31 == 0)
        idatBuffer.append(contentsOf: [0x78, 0x01])

        func flushIDATIfNeeded(force: Bool) throws {
            while idatBuffer.count >= idatChunkMax || (force && !idatBuffer.isEmpty) {
                let take = min(idatChunkMax, idatBuffer.count)
                var chunkOut = Data()
                chunkOut.reserveCapacity(take + 12)
                appendChunk(type: "IDAT", payload: idatBuffer.prefix(take), to: &chunkOut)
                try writeBytes(chunkOut)
                idatBuffer.removeFirst(take)
            }
        }

        var combinedAdler: UInt = 1
        var firstSlab = true
        var batchStart = 0

        while batchStart < slabCount {
            let currentBatchStart = batchStart
            let batchCount = min(batchSize, slabCount - currentBatchStart)
            let storage = SlabStorage(count: batchCount)

            DispatchQueue.concurrentPerform(iterations: batchCount) { localIdx in
                let slabIdx = currentBatchStart + localIdx
                let yStart = slabIdx * rowsPerSlab
                let yEnd = min(height, yStart + rowsPerSlab)
                guard yStart < yEnd else { return }
                let slabRows = yEnd - yStart
                let isLastSlab = (yEnd == height)

                var rawSlab = [UInt8](repeating: 0, count: slabRows * rawRowBytes)
                var currentRow = [UInt8](repeating: 0, count: width * bytesPerPixel)

                for localY in 0..<slabRows {
                    let y = yStart + localY
                    let rowBasePixel = y * width
                    if effectiveBits == 8 {
                        for x in 0..<width {
                            let p = rowBasePixel + x
                            let s = p * 3
                            let d = x * bytesPerPixel
                            currentRow[d + 0] = UInt8(min(max((rgbHWC[s + 0] * 255.0).rounded(), 0.0), 255.0))
                            currentRow[d + 1] = UInt8(min(max((rgbHWC[s + 1] * 255.0).rounded(), 0.0), 255.0))
                            currentRow[d + 2] = UInt8(min(max((rgbHWC[s + 2] * 255.0).rounded(), 0.0), 255.0))
                            if hasAlpha, let a = alphaPlane?[p] {
                                currentRow[d + 3] = UInt8(min(max((a * 255.0).rounded(), 0.0), 255.0))
                            }
                        }
                    } else {
                        for x in 0..<width {
                            let p = rowBasePixel + x
                            let s = p * 3
                            let d = x * bytesPerPixel
                            let r16 = UInt16(min(max((rgbHWC[s + 0] * 65535.0).rounded(), 0.0), 65535.0))
                            let g16 = UInt16(min(max((rgbHWC[s + 1] * 65535.0).rounded(), 0.0), 65535.0))
                            let b16 = UInt16(min(max((rgbHWC[s + 2] * 65535.0).rounded(), 0.0), 65535.0))
                            currentRow[d + 0] = UInt8(r16 >> 8)
                            currentRow[d + 1] = UInt8(r16 & 0xFF)
                            currentRow[d + 2] = UInt8(g16 >> 8)
                            currentRow[d + 3] = UInt8(g16 & 0xFF)
                            currentRow[d + 4] = UInt8(b16 >> 8)
                            currentRow[d + 5] = UInt8(b16 & 0xFF)
                            if hasAlpha, let a = alphaPlane?[p] {
                                let a16 = UInt16(min(max((a * 65535.0).rounded(), 0.0), 65535.0))
                                currentRow[d + 6] = UInt8(a16 >> 8)
                                currentRow[d + 7] = UInt8(a16 & 0xFF)
                            }
                        }
                    }

                    let outOff = localY * rawRowBytes
                    rawSlab[outOff] = 1 // PNG Sub filter
                    let pixelByteCount = width * bytesPerPixel
                    for b in 0..<bytesPerPixel {
                        rawSlab[outOff + 1 + b] = currentRow[b]
                    }
                    for b in bytesPerPixel..<pixelByteCount {
                        rawSlab[outOff + 1 + b] = currentRow[b] &- currentRow[b - bytesPerPixel]
                    }
                }

                let slabAdler: UInt = rawSlab.withUnsafeBytes { buf in
                    guard let base = buf.baseAddress else { return 1 }
                    let ptr = unsafe base.assumingMemoryBound(to: Bytef.self)
                    return unsafe UInt(adler32(1, ptr, uInt(buf.count)))
                }

                var stream = unsafe z_stream()
                let initRC = unsafe deflateInit2_(
                    &stream,
                    compressionLevel,
                    Z_DEFLATED,
                    -15,
                    8,
                    Z_DEFAULT_STRATEGY,
                    ZLIB_VERSION,
                    Int32(MemoryLayout<z_stream>.size)
                )
                guard initRC == Z_OK else {
                    storage.results[localIdx].error = .zlibInitFailed(initRC)
                    return
                }
                defer { _ = unsafe deflateEnd(&stream) }

                let bound = Int(unsafe deflateBound(&stream, uLong(rawSlab.count))) + 64
                var outBuf = [UInt8](repeating: 0, count: bound)
                let flushMode: Int32 = isLastSlab ? Z_FINISH : Z_SYNC_FLUSH

                let deflateRC: Int32 = rawSlab.withUnsafeBytes { inRaw in
                    outBuf.withUnsafeMutableBytes { outRaw in
                        guard let inBase = inRaw.baseAddress, let outBase = outRaw.baseAddress else {
                            return Z_BUF_ERROR
                        }
                        unsafe stream.next_in = UnsafeMutablePointer(mutating: inBase.assumingMemoryBound(to: Bytef.self))
                        unsafe stream.avail_in = uInt(inRaw.count)
                        unsafe stream.next_out = outBase.assumingMemoryBound(to: Bytef.self)
                        unsafe stream.avail_out = uInt(outRaw.count)
                        return unsafe deflate(&stream, flushMode)
                    }
                }

                let expectedOK = isLastSlab ? (deflateRC == Z_STREAM_END) : (deflateRC == Z_OK)
                guard expectedOK else {
                    storage.results[localIdx].error = .zlibDeflateFailed(deflateRC)
                    return
                }
                let produced = unsafe Int(stream.total_out)
                storage.results[localIdx] = SlabResult(
                    compressed: Data(outBuf.prefix(produced)),
                    adler: slabAdler,
                    uncompressedLen: rawSlab.count,
                    error: nil
                )
            }

            // Stream this batch's slabs immediately into IDAT chunks and free slab buffers before next batch
            for localIdx in 0..<batchCount {
                let slab = storage.results[localIdx]
                guard slab.uncompressedLen > 0 || slab.error != nil else { continue }
                if let err = slab.error { throw err }

                var offset = 0
                let total = slab.compressed.count
                while offset < total {
                    let space = max(1, idatChunkMax - idatBuffer.count)
                    let take = min(space, total - offset)
                    idatBuffer.append(slab.compressed[offset..<(offset + take)])
                    offset += take
                    try flushIDATIfNeeded(force: false)
                }

                if firstSlab {
                    combinedAdler = slab.adler
                    firstSlab = false
                } else {
                    combinedAdler = UInt(adler32_combine(uLong(combinedAdler), uLong(slab.adler), slab.uncompressedLen))
                }
                storage.results[localIdx].compressed = Data()
            }

            batchStart += batchCount
        }

        appendUInt32BE(UInt32(combinedAdler & 0xFFFF_FFFF), to: &idatBuffer)
        try flushIDATIfNeeded(force: true)

        var iend = Data(capacity: 12)
        appendChunk(type: "IEND", payload: Data(), to: &iend)
        try writeBytes(iend)
    }

    internal static func buildHeaderBlock(
        width: Int,
        height: Int,
        effectiveBits: Int,
        hasAlpha: Bool,
        iccProfileData: Data?,
        softwareTag: String,
        digitalSourceTypeURI: String?,
        extraChunks: [PNGExtraChunk]
    ) -> Data {
        var headerBlock = Data()
        headerBlock.reserveCapacity((iccProfileData?.count ?? 0) + 2048)
        headerBlock.append(contentsOf: [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])

        var ihdr = Data(capacity: 13)
        appendUInt32BE(UInt32(width), to: &ihdr)
        appendUInt32BE(UInt32(height), to: &ihdr)
        ihdr.append(UInt8(effectiveBits))
        ihdr.append(hasAlpha ? 6 : 2) // 2 = Truecolor RGB, 6 = Truecolor RGBA
        ihdr.append(0) // Deflate
        ihdr.append(0) // Adaptive filter
        ihdr.append(0) // Non-interlaced
        appendChunk(type: "IHDR", payload: ihdr, to: &headerBlock)

        if let icc = iccProfileData, !icc.isEmpty, let deflatedICC = try? zlibCompressFull(icc) {
            var iccp = Data()
            iccp.append(Data("ICC Profile".utf8))
            iccp.append(0)
            iccp.append(0)
            iccp.append(deflatedICC)
            appendChunk(type: "iCCP", payload: iccp, to: &headerBlock)
        }

        // Ancillary chunks allowed before IDAT (eXIf, pHYs, cHRM, gAMA, iTXt, zTXt, tEXt)
        let forbiddenTypes: Set<String> = ["IHDR", "PLTE", "IDAT", "IEND", "iCCP", "sRGB"]
        for extra in extraChunks {
            guard extra.type.utf8.count == 4, !forbiddenTypes.contains(extra.type) else { continue }
            appendChunk(type: extra.type, payload: extra.payload, to: &headerBlock)
        }

        if !softwareTag.isEmpty {
            var txt = Data("Software".utf8)
            txt.append(0)
            txt.append(Data(softwareTag.utf8))
            appendChunk(type: "tEXt", payload: txt, to: &headerBlock)
        }

        if let uri = digitalSourceTypeURI, !uri.isEmpty {
            var txt = Data("DigitalSourceType".utf8)
            txt.append(0)
            txt.append(Data(uri.utf8))
            appendChunk(type: "tEXt", payload: txt, to: &headerBlock)
        }
        return headerBlock
    }

    internal struct DeflatedSlab: Sendable {
        let compressed: Data
        let adler: UInt
        let uncompressedLen: Int
    }

    internal static func deflateSubFilteredSlab(
        _ rawSlab: [UInt8],
        compressionLevel: Int32,
        isLastSlab: Bool
    ) -> Result<DeflatedSlab, ParallelPNGError> {
        let slabAdler: UInt = rawSlab.withUnsafeBytes { buf in
            guard let base = buf.baseAddress else { return 1 }
            let ptr = unsafe base.assumingMemoryBound(to: Bytef.self)
            return unsafe UInt(adler32(1, ptr, uInt(buf.count)))
        }

        var stream = unsafe z_stream()
        let initRC = unsafe deflateInit2_(
            &stream,
            compressionLevel,
            Z_DEFLATED,
            -15,
            8,
            Z_DEFAULT_STRATEGY,
            ZLIB_VERSION,
            Int32(MemoryLayout<z_stream>.size)
        )
        guard initRC == Z_OK else {
            return .failure(.zlibInitFailed(initRC))
        }
        defer { _ = unsafe deflateEnd(&stream) }

        let bound = Int(unsafe deflateBound(&stream, uLong(rawSlab.count))) + 64
        var outBuf = [UInt8](repeating: 0, count: bound)
        let flushMode: Int32 = isLastSlab ? Z_FINISH : Z_SYNC_FLUSH

        let deflateRC: Int32 = rawSlab.withUnsafeBytes { inRaw in
            outBuf.withUnsafeMutableBytes { outRaw in
                guard let inBase = inRaw.baseAddress, let outBase = outRaw.baseAddress else {
                    return Z_BUF_ERROR
                }
                unsafe stream.next_in = UnsafeMutablePointer(mutating: inBase.assumingMemoryBound(to: Bytef.self))
                unsafe stream.avail_in = uInt(inRaw.count)
                unsafe stream.next_out = outBase.assumingMemoryBound(to: Bytef.self)
                unsafe stream.avail_out = uInt(outRaw.count)
                return unsafe deflate(&stream, flushMode)
            }
        }

        let expectedOK = isLastSlab ? (deflateRC == Z_STREAM_END) : (deflateRC == Z_OK)
        guard expectedOK else {
            return .failure(.zlibDeflateFailed(deflateRC))
        }
        let produced = unsafe Int(stream.total_out)
        return .success(DeflatedSlab(
            compressed: Data(outBuf.prefix(produced)),
            adler: slabAdler,
            uncompressedLen: rawSlab.count
        ))
    }

    internal static func zlibCompressFull(_ data: Data) throws -> Data {
        var stream = unsafe z_stream()
        let rc = unsafe deflateInit_(&stream, 6, ZLIB_VERSION, Int32(MemoryLayout<z_stream>.size))
        guard rc == Z_OK else { throw ParallelPNGError.zlibInitFailed(rc) }
        defer { _ = unsafe deflateEnd(&stream) }

        let bound = Int(unsafe deflateBound(&stream, uLong(data.count))) + 32
        var out = [UInt8](repeating: 0, count: bound)
        let res: Int32 = unsafe data.withUnsafeBytes { inRaw in
            out.withUnsafeMutableBytes { outRaw in
                guard let inBase = inRaw.baseAddress, let outBase = outRaw.baseAddress else { return Z_BUF_ERROR }
                unsafe stream.next_in = UnsafeMutablePointer(mutating: inBase.assumingMemoryBound(to: Bytef.self))
                unsafe stream.avail_in = uInt(inRaw.count)
                unsafe stream.next_out = outBase.assumingMemoryBound(to: Bytef.self)
                unsafe stream.avail_out = uInt(outRaw.count)
                return unsafe deflate(&stream, Z_FINISH)
            }
        }
        guard res == Z_STREAM_END else { throw ParallelPNGError.zlibDeflateFailed(res) }
        let produced = unsafe Int(stream.total_out)
        return Data(out.prefix(produced))
    }

    internal static func appendUInt32BE(_ value: UInt32, to data: inout Data) {
        var be = value.bigEndian
        withUnsafeBytes(of: &be) { raw in
            unsafe data.append(contentsOf: raw)
        }
    }

    internal static func appendChunk(type: String, payload: Data, to data: inout Data) {
        let typeBytes = Data(type.utf8)
        appendUInt32BE(UInt32(payload.count), to: &data)
        data.append(typeBytes)
        data.append(payload)

        var crcVal: uLong = crc32(0, nil, 0)
        crcVal = unsafe typeBytes.withUnsafeBytes { buf in
            guard let base = buf.baseAddress else { return crcVal }
            return unsafe crc32(crcVal, base.assumingMemoryBound(to: Bytef.self), uInt(buf.count))
        }
        if !payload.isEmpty {
            crcVal = unsafe payload.withUnsafeBytes { buf in
                guard let base = buf.baseAddress else { return crcVal }
                return unsafe crc32(crcVal, base.assumingMemoryBound(to: Bytef.self), uInt(buf.count))
            }
        }
        appendUInt32BE(UInt32(crcVal & 0xFFFF_FFFF), to: &data)
    }
}

/// Row-streaming overlapped PNG encoder built on `ParallelPNGEncoder`'s RFC 1950 `zlib` +
/// `adler32_combine` slab architecture. Accepts arbitrary contiguous horizontal row bands
/// (e.g., `768`-row tile bands or `256`-row GPU chunks) as either FP32 RGB(+alpha) or GPU-quantized
/// `RGB8`/`RGBA8`/`RGB16BE`/`RGBA16BE` bytes, deflates slabs asynchronously on a bounded concurrent
/// queue while the GPU computes subsequent tile rows, and streams `IDAT` chunks in strict row order
/// directly to an atomic temporary file (or in-memory `Data`).
public final class StreamingPNGEncoder: @unchecked Sendable {
    public let width: Int
    public let height: Int
    public let hasAlpha: Bool
    public let effectiveBits: Int
    public let bytesPerPixel: Int

    private let rawRowBytes: Int
    private let maxSubSlabRows: Int
    private let compressionLevel: Int32
    private let idatChunkMax = 2 * 1_048_576
    private let deflateQueue = DispatchQueue(
        label: "com.patricedery.upcello.streaming-png-deflate",
        qos: .userInitiated,
        attributes: .concurrent
    )
    private let dispatchGroup = DispatchGroup()
    private let inFlightSemaphore: DispatchSemaphore

    private enum Destination {
        case memory
        case file(finalURL: URL, tempURL: URL)
    }

    private struct CompletedBand {
        let result: Result<ParallelPNGEncoder.DeflatedSlab, ParallelPNGError>
    }

    private struct WriterState {
        let destination: Destination
        var fileHandle: FileHandle?
        var memoryOutput: Data
        var idatBuffer: Data
        var submittedRows: Int = 0
        var nextBandIndex: Int = 0
        var nextWriteBandIndex: Int = 0
        var completedBands: [Int: CompletedBand] = [:]
        var combinedAdler: UInt = 1
        var firstSlabWritten: Bool = false
        var finished: Bool = false
        var cancelled: Bool = false
        var firstError: Error? = nil
    }

    private let stateLock: OSAllocatedUnfairLock<WriterState>

    /// Creates a streaming PNG encoder that writes chunks directly to an atomic temporary file
    /// and commits to `url` on `finish()`.
    public convenience init(
        width: Int,
        height: Int,
        hasAlpha: Bool = false,
        bitDepth: Int = 8,
        iccProfileData: Data? = nil,
        softwareTag: String = "Upcello",
        digitalSourceTypeURI: String? = nil,
        extraChunks: [PNGExtraChunk] = [],
        compressionLevel: Int32 = 3,
        to url: URL
    ) throws {
        let fm = FileManager.default
        let parentDir = url.deletingLastPathComponent()
        try fm.createDirectory(at: parentDir, withIntermediateDirectories: true)
        let tmpURL = parentDir.appendingPathComponent(".upcello-spng-\(UUID().uuidString).png")
        guard fm.createFile(atPath: tmpURL.path, contents: nil) else {
            throw ParallelPNGError.writeFailed(url)
        }
        let handle: FileHandle
        do {
            handle = try FileHandle(forWritingTo: tmpURL)
        } catch {
            try? fm.removeItem(at: tmpURL)
            throw error
        }
        do {
            try self.init(
                width: width,
                height: height,
                hasAlpha: hasAlpha,
                bitDepth: bitDepth,
                iccProfileData: iccProfileData,
                softwareTag: softwareTag,
                digitalSourceTypeURI: digitalSourceTypeURI,
                extraChunks: extraChunks,
                compressionLevel: compressionLevel,
                destination: .file(finalURL: url, tempURL: tmpURL),
                fileHandle: handle
            )
        } catch {
            try? handle.close()
            try? fm.removeItem(at: tmpURL)
            throw error
        }
    }

    /// Creates a streaming PNG encoder targeting in-memory `Data` (retrieved via `finishData()`).
    public convenience init(
        width: Int,
        height: Int,
        hasAlpha: Bool = false,
        bitDepth: Int = 8,
        iccProfileData: Data? = nil,
        softwareTag: String = "Upcello",
        digitalSourceTypeURI: String? = nil,
        extraChunks: [PNGExtraChunk] = [],
        compressionLevel: Int32 = 3
    ) throws {
        try self.init(
            width: width,
            height: height,
            hasAlpha: hasAlpha,
            bitDepth: bitDepth,
            iccProfileData: iccProfileData,
            softwareTag: softwareTag,
            digitalSourceTypeURI: digitalSourceTypeURI,
            extraChunks: extraChunks,
            compressionLevel: compressionLevel,
            destination: .memory,
            fileHandle: nil
        )
    }

    private init(
        width: Int,
        height: Int,
        hasAlpha: Bool,
        bitDepth: Int,
        iccProfileData: Data?,
        softwareTag: String,
        digitalSourceTypeURI: String?,
        extraChunks: [PNGExtraChunk],
        compressionLevel: Int32,
        destination: Destination,
        fileHandle: FileHandle?
    ) throws {
        guard width > 0, height > 0, width <= 32_768, height <= 32_768 else {
            throw ParallelPNGError.invalidDimensions
        }
        let (_, ovPixels) = width.multipliedReportingOverflow(by: height)
        guard !ovPixels else {
            throw ParallelPNGError.invalidDimensions
        }

        self.width = width
        self.height = height
        self.hasAlpha = hasAlpha
        self.effectiveBits = (bitDepth >= 16) ? 16 : 8
        let channels = hasAlpha ? 4 : 3
        let bytesPerSample = self.effectiveBits / 8
        self.bytesPerPixel = channels * bytesPerSample
        self.rawRowBytes = 1 + width * self.bytesPerPixel
        self.compressionLevel = compressionLevel

        // Keep per-slab working set tightly bounded (`<= 16 MiB` raw, `<= 64 MiB` total in-flight even at 8K 16-bit RGBA).
        let targetSubSlabRows = max(64, min(256, (16 * 1_048_576) / max(1, self.rawRowBytes)))
        self.maxSubSlabRows = targetSubSlabRows
        let estimatedSlabRawBytes = targetSubSlabRows * self.rawRowBytes
        let maxInFlight: Int
        if estimatedSlabRawBytes >= 16 * 1_048_576 {
            maxInFlight = 2
        } else {
            maxInFlight = min(4, max(2, ProcessInfo.processInfo.activeProcessorCount))
        }
        self.inFlightSemaphore = DispatchSemaphore(value: maxInFlight)

        let headerBlock = ParallelPNGEncoder.buildHeaderBlock(
            width: width,
            height: height,
            effectiveBits: self.effectiveBits,
            hasAlpha: hasAlpha,
            iccProfileData: iccProfileData,
            softwareTag: softwareTag,
            digitalSourceTypeURI: digitalSourceTypeURI,
            extraChunks: extraChunks
        )

        var memoryOutput = Data()
        if let fh = fileHandle {
            try fh.write(contentsOf: headerBlock)
        } else {
            memoryOutput.append(headerBlock)
        }

        var idatBuf = Data()
        idatBuf.reserveCapacity(self.idatChunkMax + 65_536)
        // Standard 2-byte RFC 1950 zlib header: CMF=0x78 (32K deflate), FLG=0x01
        idatBuf.append(contentsOf: [0x78, 0x01])

        self.stateLock = OSAllocatedUnfairLock(initialState: WriterState(
            destination: destination,
            fileHandle: fileHandle,
            memoryOutput: memoryOutput,
            idatBuffer: idatBuf
        ))
    }

    deinit {
        cancel()
    }

    /// Number of rows submitted so far.
    public var submittedRowCount: Int {
        stateLock.withLock { $0.submittedRows }
    }

    /// Submits a contiguous horizontal band of interleaved FP32 RGB `[rowCount, width, 3]`
    /// (+ optional `[rowCount, width]` FP32 alpha plane when `hasAlpha == true`) for async deflate.
    public func submitFP32Band(
        rgbHWC: [Float],
        alphaPlane: [Float]? = nil,
        rowCount: Int
    ) throws {
        guard rowCount >= 0 else {
            throw ParallelPNGError.invalidDimensions
        }
        if rowCount == 0 {
            try checkNotClosedOrFailed()
            return
        }
        let expectedPixels = rowCount * width
        let expectedRGB = expectedPixels * 3
        guard rgbHWC.count == expectedRGB else {
            throw ParallelPNGError.invalidBufferSize(expected: expectedRGB, actual: rgbHWC.count)
        }
        if hasAlpha {
            guard let alpha = alphaPlane, alpha.count == expectedPixels else {
                throw ParallelPNGError.invalidBufferSize(expected: expectedPixels, actual: alphaPlane?.count ?? 0)
            }
            try rgbHWC.withUnsafeBytes { rgbRaw in
                try alpha.withUnsafeBytes { alphaRaw in
                    try unsafe submitFP32Band(rgbBytes: rgbRaw, alphaBytes: alphaRaw, rowCount: rowCount)
                }
            }
        } else {
            try rgbHWC.withUnsafeBytes { rgbRaw in
                try unsafe submitFP32Band(rgbBytes: rgbRaw, alphaBytes: nil, rowCount: rowCount)
            }
        }
    }

    /// Zero-copy submission directly from raw FP32 RGB(+alpha) bytes (e.g. `TileBoundaryRawSnapshot.newlyEmittedRGBBytes`).
    /// The input buffers are consumed completely before this method returns; async deflate operates only on the filtered copy.
    @unsafe
    public func submitFP32Band(
        rgbBytes: UnsafeRawBufferPointer,
        alphaBytes: UnsafeRawBufferPointer? = nil,
        rowCount: Int
    ) throws {
        guard rowCount >= 0 else {
            throw ParallelPNGError.invalidDimensions
        }
        if rowCount == 0 {
            try checkNotClosedOrFailed()
            return
        }
        let expectedPixels = rowCount * width
        let expectedRGBBytes = expectedPixels * 3 * MemoryLayout<Float>.stride
        let rgbCount = rgbBytes.count
        guard rgbCount == expectedRGBBytes, let rgbBase = rgbBytes.baseAddress else {
            throw ParallelPNGError.invalidBufferSize(expected: expectedRGBBytes, actual: rgbCount)
        }
        let alphaFloatBase: UnsafePointer<Float>?
        if hasAlpha {
            let expectedAlphaBytes = expectedPixels * MemoryLayout<Float>.stride
            let alphaCount = unsafe (alphaBytes?.count ?? 0)
            guard let aBuf = unsafe alphaBytes,
                  alphaCount == expectedAlphaBytes,
                  let aBase = aBuf.baseAddress else {
                throw ParallelPNGError.invalidBufferSize(expected: expectedAlphaBytes, actual: alphaCount)
            }
            unsafe alphaFloatBase = unsafe aBase.assumingMemoryBound(to: Float.self)
        } else {
            unsafe alphaFloatBase = nil
        }

        let rgbFloatBase = unsafe rgbBase.assumingMemoryBound(to: Float.self)
        let bpp = bytesPerPixel
        let rowPixelBytes = width * bpp
        let bits = effectiveBits
        let alphaEnabled = hasAlpha

        var rowOffset = 0
        while rowOffset < rowCount {
            let subRows = min(maxSubSlabRows, rowCount - rowOffset)
            var rawSlab = [UInt8](repeating: 0, count: subRows * rawRowBytes)
            var currentRow = [UInt8](repeating: 0, count: rowPixelBytes)

            for localY in 0..<subRows {
                let bandRow = rowOffset + localY
                let rowBasePixel = bandRow * width
                if bits == 8 {
                    for x in 0..<width {
                        let p = rowBasePixel + x
                        let s = p * 3
                        let d = x * bpp
                        let r = unsafe rgbFloatBase[s + 0]
                        let g = unsafe rgbFloatBase[s + 1]
                        let b = unsafe rgbFloatBase[s + 2]
                        currentRow[d + 0] = UInt8(min(max(((r.isFinite ? r : 0.0) * 255.0).rounded(), 0.0), 255.0))
                        currentRow[d + 1] = UInt8(min(max(((g.isFinite ? g : 0.0) * 255.0).rounded(), 0.0), 255.0))
                        currentRow[d + 2] = UInt8(min(max(((b.isFinite ? b : 0.0) * 255.0).rounded(), 0.0), 255.0))
                        if alphaEnabled, let aPtr = unsafe alphaFloatBase {
                            let a = unsafe aPtr[p]
                            currentRow[d + 3] = UInt8(min(max(((a.isFinite ? a : 0.0) * 255.0).rounded(), 0.0), 255.0))
                        }
                    }
                } else {
                    for x in 0..<width {
                        let p = rowBasePixel + x
                        let s = p * 3
                        let d = x * bpp
                        let r = unsafe rgbFloatBase[s + 0]
                        let g = unsafe rgbFloatBase[s + 1]
                        let b = unsafe rgbFloatBase[s + 2]
                        let r16 = UInt16(min(max(((r.isFinite ? r : 0.0) * 65535.0).rounded(), 0.0), 65535.0))
                        let g16 = UInt16(min(max(((g.isFinite ? g : 0.0) * 65535.0).rounded(), 0.0), 65535.0))
                        let b16 = UInt16(min(max(((b.isFinite ? b : 0.0) * 65535.0).rounded(), 0.0), 65535.0))
                        currentRow[d + 0] = UInt8(r16 >> 8)
                        currentRow[d + 1] = UInt8(r16 & 0xFF)
                        currentRow[d + 2] = UInt8(g16 >> 8)
                        currentRow[d + 3] = UInt8(g16 & 0xFF)
                        currentRow[d + 4] = UInt8(b16 >> 8)
                        currentRow[d + 5] = UInt8(b16 & 0xFF)
                        if alphaEnabled, let aPtr = unsafe alphaFloatBase {
                            let a = unsafe aPtr[p]
                            let a16 = UInt16(min(max(((a.isFinite ? a : 0.0) * 65535.0).rounded(), 0.0), 65535.0))
                            currentRow[d + 6] = UInt8(a16 >> 8)
                            currentRow[d + 7] = UInt8(a16 & 0xFF)
                        }
                    }
                }

                let outOff = localY * rawRowBytes
                rawSlab[outOff] = 1 // PNG Sub filter
                for b in 0..<bpp {
                    rawSlab[outOff + 1 + b] = currentRow[b]
                }
                for b in bpp..<rowPixelBytes {
                    rawSlab[outOff + 1 + b] = currentRow[b] &- currentRow[b - bpp]
                }
            }

            try enqueueSubFilteredSlab(rawSlab, subRows: subRows)
            rowOffset += subRows
        }
    }

    /// Submits a contiguous horizontal band of pre-quantized PNG-byte-order pixels
    /// (`RGB8`, `RGBA8`, `RGB16BE`, or `RGBA16BE` directly from GPU `tiling_finalize_rows_to_rgba8/16`).
    public func submitPreQuantizedBand(_ pixelBytes: Data, rowCount: Int) throws {
        try unsafe pixelBytes.withUnsafeBytes { raw in
            try unsafe submitPreQuantizedBand(raw, rowCount: rowCount)
        }
    }

    /// Zero-copy submission of pre-quantized PNG-byte-order pixels (`RGB8`/`RGBA8`/`RGB16BE`/`RGBA16BE`).
    /// Consumes `pixelBytes` completely before returning so shared GPU strip buffers can be reused immediately.
    @unsafe
    public func submitPreQuantizedBand(
        _ pixelBytes: UnsafeRawBufferPointer,
        rowCount: Int
    ) throws {
        guard rowCount >= 0 else {
            throw ParallelPNGError.invalidDimensions
        }
        if rowCount == 0 {
            try checkNotClosedOrFailed()
            return
        }
        let rowPixelBytes = width * bytesPerPixel
        let expectedBytes = rowCount * rowPixelBytes
        let actualBytes = pixelBytes.count
        guard actualBytes == expectedBytes, let base = pixelBytes.baseAddress else {
            throw ParallelPNGError.invalidBufferSize(expected: expectedBytes, actual: actualBytes)
        }

        let src = unsafe base.assumingMemoryBound(to: UInt8.self)
        let bpp = bytesPerPixel

        var rowOffset = 0
        while rowOffset < rowCount {
            let subRows = min(maxSubSlabRows, rowCount - rowOffset)
            var rawSlab = [UInt8](repeating: 0, count: subRows * rawRowBytes)

            for localY in 0..<subRows {
                let srcRowOff = (rowOffset + localY) * rowPixelBytes
                let outOff = localY * rawRowBytes
                rawSlab[outOff] = 1 // PNG Sub filter
                for b in 0..<bpp {
                    rawSlab[outOff + 1 + b] = unsafe src[srcRowOff + b]
                }
                for b in bpp..<rowPixelBytes {
                    rawSlab[outOff + 1 + b] = unsafe src[srcRowOff + b] &- src[srcRowOff + b - bpp]
                }
            }

            try enqueueSubFilteredSlab(rawSlab, subRows: subRows)
            rowOffset += subRows
        }
    }

    /// Waits for all overlapped deflate workers, appends the combined Adler-32 trailer and `IEND`,
    /// and atomically commits the file destination.
    public func finish() throws {
        _ = try finishInternal(expectFile: true)
    }

    /// Waits for all overlapped deflate workers, appends the combined Adler-32 trailer and `IEND`,
    /// and returns the complete in-memory PNG `Data`.
    public func finishData() throws -> Data {
        try finishInternal(expectFile: false)
    }

    /// Aborts any pending writes, waits cleanly for in-flight deflate workers to exit, closes any
    /// open file handle, and deletes uncommitted temporary files.
    public func cancel() {
        let permitsToRelease: Int = stateLock.withLock { st in
            if st.finished { return 0 }
            st.cancelled = true
            let drained = st.completedBands.count
            st.completedBands.removeAll(keepingCapacity: false)
            return drained
        }
        for _ in 0..<permitsToRelease {
            inFlightSemaphore.signal()
        }

        dispatchGroup.wait()

        let cleanup: (FileHandle?, URL?) = stateLock.withLock { st in
            let fh = st.fileHandle
            st.fileHandle = nil
            st.idatBuffer.removeAll(keepingCapacity: false)
            st.memoryOutput.removeAll(keepingCapacity: false)
            if !st.finished, case .file(_, let tmpURL) = st.destination {
                return (fh, tmpURL)
            }
            return (fh, nil)
        }
        try? cleanup.0?.close()
        if let tmpURL = cleanup.1 {
            try? FileManager.default.removeItem(at: tmpURL)
        }
    }

    private func checkNotClosedOrFailed() throws {
        let err: Error? = stateLock.withLock { st in
            if let existing = st.firstError { return existing }
            if st.cancelled { return ParallelPNGError.cancelled }
            if st.finished { return ParallelPNGError.alreadyFinished }
            return nil
        }
        if let err { throw err }
    }

    private func enqueueSubFilteredSlab(_ rawSlab: [UInt8], subRows: Int) throws {
        inFlightSemaphore.wait()
        var transferredPermit = false
        defer {
            if !transferredPermit {
                inFlightSemaphore.signal()
            }
        }

        let reservation: Result<(bandIndex: Int, isLastSlab: Bool), Error> = stateLock.withLock { st in
            if let existing = st.firstError { return .failure(existing) }
            if st.cancelled { return .failure(ParallelPNGError.cancelled) }
            if st.finished { return .failure(ParallelPNGError.alreadyFinished) }
            if st.submittedRows + subRows > height {
                return .failure(ParallelPNGError.invalidBufferSize(expected: height, actual: st.submittedRows + subRows))
            }
            let idx = st.nextBandIndex
            st.nextBandIndex += 1
            st.submittedRows += subRows
            let isLast = (st.submittedRows == height)
            return .success((idx, isLast))
        }

        let (bandIndex, isLastSlab) = try reservation.get()
        let level = compressionLevel
        dispatchGroup.enter()
        transferredPermit = true

        deflateQueue.async { [self] in
            defer { dispatchGroup.leave() }

            let skipWork = stateLock.withLock { $0.cancelled || $0.firstError != nil }
            let result: Result<ParallelPNGEncoder.DeflatedSlab, ParallelPNGError>
            if skipWork {
                result = .failure(.cancelled)
            } else {
                result = ParallelPNGEncoder.deflateSubFilteredSlab(
                    rawSlab,
                    compressionLevel: level,
                    isLastSlab: isLastSlab
                )
            }

            let permitsToSignal: Int = stateLock.withLock { st in
                if st.cancelled {
                    let extra = st.completedBands.count
                    st.completedBands.removeAll(keepingCapacity: false)
                    return 1 + extra
                }
                st.completedBands[bandIndex] = CompletedBand(result: result)
                return drainCompletedBandsLocked(&st)
            }

            for _ in 0..<permitsToSignal {
                inFlightSemaphore.signal()
            }
        }
    }

    private func drainCompletedBandsLocked(_ st: inout WriterState) -> Int {
        var drainedCount = 0
        while let band = st.completedBands.removeValue(forKey: st.nextWriteBandIndex) {
            st.nextWriteBandIndex += 1
            drainedCount += 1

            guard !st.cancelled, st.firstError == nil else {
                continue
            }

            switch band.result {
            case .failure(let err):
                st.firstError = err
            case .success(let slab):
                do {
                    var offset = 0
                    let total = slab.compressed.count
                    while offset < total {
                        let space = max(1, idatChunkMax - st.idatBuffer.count)
                        let take = min(space, total - offset)
                        st.idatBuffer.append(slab.compressed[offset..<(offset + take)])
                        offset += take
                        try flushIDATLocked(&st, force: false)
                    }
                    if !st.firstSlabWritten {
                        st.combinedAdler = slab.adler
                        st.firstSlabWritten = true
                    } else {
                        st.combinedAdler = UInt(adler32_combine(
                            uLong(st.combinedAdler),
                            uLong(slab.adler),
                            slab.uncompressedLen
                        ))
                    }
                } catch {
                    st.firstError = error
                }
            }
        }
        return drainedCount
    }

    private func flushIDATLocked(_ st: inout WriterState, force: Bool) throws {
        while st.idatBuffer.count >= idatChunkMax || (force && !st.idatBuffer.isEmpty) {
            let take = min(idatChunkMax, st.idatBuffer.count)
            var chunkOut = Data()
            chunkOut.reserveCapacity(take + 12)
            ParallelPNGEncoder.appendChunk(type: "IDAT", payload: st.idatBuffer.prefix(take), to: &chunkOut)
            try writeLocked(chunkOut, state: &st)
            st.idatBuffer.removeFirst(take)
        }
    }

    private func writeLocked(_ bytes: Data, state st: inout WriterState) throws {
        if let fh = st.fileHandle {
            do {
                try fh.write(contentsOf: bytes)
            } catch {
                if case .file(let finalURL, _) = st.destination {
                    throw ParallelPNGError.writeFailed(finalURL)
                }
                throw error
            }
        } else {
            st.memoryOutput.append(bytes)
        }
    }

    private func finishInternal(expectFile: Bool) throws -> Data {
        let precheck: Error? = stateLock.withLock { st in
            if st.cancelled { return ParallelPNGError.cancelled }
            if st.finished { return ParallelPNGError.alreadyFinished }
            if st.submittedRows != height {
                return ParallelPNGError.incompleteImage(expectedRows: height, receivedRows: st.submittedRows)
            }
            return nil
        }
        if let precheck {
            cancel()
            throw precheck
        }

        // Wait for all overlapped deflate workers to drain in exact band order
        dispatchGroup.wait()

        let finalResult: Result<(data: Data, commit: (FileHandle, URL, URL)?), Error> = stateLock.withLock { st in
            if st.cancelled {
                return .failure(ParallelPNGError.cancelled)
            }
            if let err = st.firstError {
                return .failure(err)
            }
            do {
                ParallelPNGEncoder.appendUInt32BE(UInt32(st.combinedAdler & 0xFFFF_FFFF), to: &st.idatBuffer)
                try flushIDATLocked(&st, force: true)

                var iend = Data(capacity: 12)
                ParallelPNGEncoder.appendChunk(type: "IEND", payload: Data(), to: &iend)
                try writeLocked(iend, state: &st)

                st.finished = true
                let fh = st.fileHandle
                st.fileHandle = nil
                st.idatBuffer.removeAll(keepingCapacity: false)

                if case .file(let finalURL, let tmpURL) = st.destination {
                    guard let fh else {
                        return .failure(ParallelPNGError.writeFailed(finalURL))
                    }
                    return .success((Data(), (fh, finalURL, tmpURL)))
                } else {
                    let out = st.memoryOutput
                    st.memoryOutput.removeAll(keepingCapacity: false)
                    return .success((out, nil))
                }
            } catch {
                return .failure(error)
            }
        }

        switch finalResult {
        case .failure(let err):
            cancel()
            throw err
        case .success(let payload):
            if let (fh, finalURL, tmpURL) = payload.commit {
                do {
                    try fh.close()
                    _ = try FileManager.default.replaceItemAt(finalURL, withItemAt: tmpURL, backupItemName: nil, options: [])
                } catch {
                    try? fh.close()
                    try? FileManager.default.removeItem(at: tmpURL)
                    throw error
                }
                return Data()
            } else {
                if expectFile {
                    return Data()
                }
                return payload.data
            }
        }
    }
}
