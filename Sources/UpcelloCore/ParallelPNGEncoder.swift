import CoreGraphics
import Foundation
import zlib

public enum ParallelPNGError: Error, LocalizedError, Sendable {
    case invalidDimensions
    case invalidBufferSize(expected: Int, actual: Int)
    case zlibInitFailed(Int32)
    case zlibDeflateFailed(Int32)
    case writeFailed(URL)

    public var errorDescription: String? {
        switch self {
        case .invalidDimensions:
            "PNG width and height must be between 1 and 32768 pixels."
        case .invalidBufferSize(let expected, let actual):
            "PNG pixel buffer length mismatch (expected \(expected) floats, got \(actual))."
        case .zlibInitFailed(let code):
            "zlib deflate initialization failed (code \(code))."
        case .zlibDeflateFailed(let code):
            "zlib deflate failed (code \(code))."
        case .writeFailed(let url):
            "Failed writing PNG file to \(url.path)."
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

    private static func zlibCompressFull(_ data: Data) throws -> Data {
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

    private static func appendUInt32BE(_ value: UInt32, to data: inout Data) {
        var be = value.bigEndian
        withUnsafeBytes(of: &be) { raw in
            unsafe data.append(contentsOf: raw)
        }
    }

    private static func appendChunk(type: String, payload: Data, to data: inout Data) {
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
