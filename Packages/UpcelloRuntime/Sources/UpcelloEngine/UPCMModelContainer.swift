import CryptoKit
import CUpcelloMetal4
import Foundation
import UpcelloKernels

public struct UPCMSlabDescriptor: Codable, Equatable, Sendable {
    public let groupID: Int
    public let offset: UInt64
    public let length: UInt64

    enum CodingKeys: String, CodingKey {
        case groupID = "group_id"
        case offset
        case length
    }
}

public struct UPCMTensorDescriptor: Codable, Equatable, Sendable {
    public let name: String
    public let dtype: Int
    public let shape: [Int]
    public let strides: [Int]
    public let groupID: Int
    public let dataOffset: UInt64
    public let dataBytes: UInt64
    public let scaleOffset: UInt64
    public let scaleBytes: UInt64
    public let scaleBlockK: Int
    public let fineScaleOffset: UInt64
    public let fineScaleBytes: UInt64

    enum CodingKeys: String, CodingKey {
        case name
        case dtype
        case shape
        case strides
        case groupID = "group_id"
        case dataOffset = "data_offset"
        case dataBytes = "data_bytes"
        case scaleOffset = "scale_offset"
        case scaleBytes = "scale_bytes"
        case scaleBlockK = "scale_block_k"
        case fineScaleOffset = "fine_scale_offset"
        case fineScaleBytes = "fine_scale_bytes"
    }
}

public struct UPCMManifest: Codable, Equatable, Sendable {
    public let formatVersion: Int
    public let tierID: Int
    public let catalogID: String
    public let upstreamRepo: String
    public let upstreamRevision: String
    public let hostedRepo: String
    public let numBlocks: Int
    public let bakedTimesteps: [Float]
    public let slabs: [UPCMSlabDescriptor]
    public let tensors: [UPCMTensorDescriptor]

    enum CodingKeys: String, CodingKey {
        case formatVersion = "format_version"
        case tierID = "tier_id"
        case catalogID = "catalog_id"
        case upstreamRepo = "upstream_repo"
        case upstreamRevision = "upstream_revision"
        case hostedRepo = "hosted_repo"
        case numBlocks = "num_blocks"
        case bakedTimesteps = "baked_timesteps"
        case slabs
        case tensors
    }
}

public struct UPCMRoundtripReport: Codable, Equatable, Sendable {
    public let succeeded: Bool
    public let w8a8Passed: Bool
    public let w4a16Passed: Bool
    public let w8a8MaxAbsError: Double
    public let w4a16MaxAbsError: Double
    public let errorMessage: String?
}

public enum UPCMContainerError: Error, Sendable {
    case invalidHeader(String)
    case alignmentViolation(String)
}

public struct UPCMModelContainer: Sendable {
    public static let magicBytes: [UInt8] = [0x55, 0x50, 0x43, 0x4D, 0x00, 0x00, 0x00, 0x01]
    public static let pageAlignment: UInt64 = 16_384
    public static let tensorAlignment: UInt64 = 128

    public let fileURL: URL
    public let totalFileBytes: UInt64
    public let payloadStartOffset: UInt64
    public let chunkCount: UInt32
    public let manifest: UPCMManifest

    public static let maxManifestBytes: UInt64 = 64 * 1_048_576
    public static let maxChunkSizeBytes: UInt32 = 64 * 1_048_576

    public static func inspect(at url: URL, verifyChunkChecksums: Bool = true) throws -> UPCMModelContainer {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }

        let actualFileBytes = try handle.seekToEnd()
        guard actualFileBytes >= 64 else {
            throw UPCMContainerError.invalidHeader("File shorter than 64-byte UPCM header.")
        }
        try handle.seek(toOffset: 0)

        guard let headerData = try handle.read(upToCount: 64), headerData.count == 64 else {
            throw UPCMContainerError.invalidHeader("File shorter than 64-byte UPCM header.")
        }
        guard Array(headerData[0..<8]) == magicBytes else {
            throw UPCMContainerError.invalidHeader("Invalid UPCM v1 magic bytes.")
        }

        let formatVersion = readUInt32LE(headerData, at: 8)
        guard formatVersion == 1 else {
            throw UPCMContainerError.invalidHeader("Unsupported UPCM version \(formatVersion).")
        }
        let totalFileBytes = readUInt64LE(headerData, at: 16)
        guard totalFileBytes == actualFileBytes else {
            throw UPCMContainerError.invalidHeader("UPCM header totalFileBytes (\(totalFileBytes)) != actual file size (\(actualFileBytes)).")
        }
        let manifestOffset = readUInt64LE(headerData, at: 24)
        let manifestLength = readUInt64LE(headerData, at: 32)
        let chunkTableOffset = readUInt64LE(headerData, at: 40)
        let chunkCount = readUInt32LE(headerData, at: 48)
        let chunkSize = readUInt32LE(headerData, at: 52)
        let payloadStart = readUInt64LE(headerData, at: 56)

        guard payloadStart >= 64, payloadStart <= totalFileBytes, payloadStart % pageAlignment == 0 else {
            throw UPCMContainerError.alignmentViolation("payloadStartOffset \(payloadStart) invalid or not 16 KiB aligned.")
        }
        guard chunkSize > 0, chunkSize <= maxChunkSizeBytes, chunkCount > 0 else {
            throw UPCMContainerError.invalidHeader("Invalid UPCM chunkSize (\(chunkSize)) or chunkCount (\(chunkCount)).")
        }
        let chunkTableBytes = UInt64(chunkCount) * 32
        guard Self.checkSpan(offset: chunkTableOffset, length: chunkTableBytes, limit: payloadStart) else {
            throw UPCMContainerError.invalidHeader("UPCM chunk table exceeds header/manifest region.")
        }
        guard manifestLength > 0, manifestLength <= maxManifestBytes,
              Self.checkSpan(offset: manifestOffset, length: manifestLength, limit: payloadStart)
        else {
            throw UPCMContainerError.invalidHeader("UPCM JSON manifest offset/length (\(manifestOffset), \(manifestLength)) invalid or out of bounds.")
        }

        try handle.seek(toOffset: manifestOffset)
        guard let manifestData = try handle.read(upToCount: Int(manifestLength)),
              manifestData.count == Int(manifestLength)
        else {
            throw UPCMContainerError.invalidHeader("Truncated UPCM JSON manifest.")
        }

        let manifest = try JSONDecoder().decode(UPCMManifest.self, from: manifestData)
        for slab in manifest.slabs {
            guard slab.offset % pageAlignment == 0, slab.length % pageAlignment == 0 else {
                throw UPCMContainerError.alignmentViolation("Slab \(slab.groupID) not 16 KiB aligned.")
            }
            guard slab.offset >= payloadStart, Self.checkSpan(offset: slab.offset, length: slab.length, limit: totalFileBytes) else {
                throw UPCMContainerError.invalidHeader("Slab \(slab.groupID) exceeds UPCM file bounds.")
            }
        }
        for tensor in manifest.tensors {
            guard tensor.dataOffset % tensorAlignment == 0 else {
                throw UPCMContainerError.alignmentViolation("Tensor \(tensor.name) dataOffset not 128 B aligned.")
            }
            guard tensor.dataOffset >= payloadStart,
                  Self.checkSpan(offset: tensor.dataOffset, length: tensor.dataBytes, limit: totalFileBytes)
            else {
                throw UPCMContainerError.invalidHeader("Tensor \(tensor.name) data span exceeds UPCM file bounds.")
            }
            if tensor.dtype == 143 || tensor.scaleBytes > 0 {
                guard tensor.dataOffset % pageAlignment == 0 else {
                    throw UPCMContainerError.alignmentViolation("INT4 tensor \(tensor.name) dataOffset not 16 KiB aligned.")
                }
            }
            if tensor.scaleBytes > 0 {
                guard tensor.scaleOffset % tensorAlignment == 0,
                      Self.checkSpan(offset: tensor.scaleOffset, length: tensor.scaleBytes, limit: totalFileBytes)
                else {
                    throw UPCMContainerError.alignmentViolation("Tensor \(tensor.name) scale span invalid or unaligned.")
                }
            }
            if tensor.fineScaleBytes > 0 {
                guard tensor.fineScaleOffset % tensorAlignment == 0,
                      Self.checkSpan(offset: tensor.fineScaleOffset, length: tensor.fineScaleBytes, limit: totalFileBytes)
                else {
                    throw UPCMContainerError.alignmentViolation("Tensor \(tensor.name) fineScale span invalid or unaligned.")
                }
            }
        }

        let payloadBytes = totalFileBytes - payloadStart
        let expectedChunks: UInt64 = (payloadBytes == 0)
            ? 1
            : ((payloadBytes + UInt64(chunkSize) - 1) / UInt64(chunkSize))
        guard UInt64(chunkCount) == expectedChunks else {
            throw UPCMContainerError.invalidHeader("UPCM chunkCount (\(chunkCount)) != expected (\(expectedChunks)).")
        }

        if verifyChunkChecksums {
            try handle.seek(toOffset: chunkTableOffset)
            guard let hashTable = try handle.read(upToCount: Int(chunkTableBytes)),
                  hashTable.count == Int(chunkTableBytes)
            else {
                throw UPCMContainerError.invalidHeader("Truncated UPCM chunk SHA-256 table.")
            }
            try handle.seek(toOffset: payloadStart)
            var remaining = payloadBytes
            let readBufSize = 4 * 1_048_576
            for idx in 0..<Int(chunkCount) {
                var chunkRem = min(UInt64(chunkSize), remaining)
                var hasher = SHA256()
                while chunkRem > 0 {
                    let step = Int(min(UInt64(readBufSize), chunkRem))
                    guard let piece = try handle.read(upToCount: step), piece.count == step else {
                        throw UPCMContainerError.invalidHeader("Unexpected EOF verifying UPCM chunk \(idx).")
                    }
                    hasher.update(data: piece)
                    chunkRem -= UInt64(step)
                    remaining -= UInt64(step)
                }
                let digest = Data(hasher.finalize())
                let expected = hashTable[(idx * 32)..<((idx + 1) * 32)]
                guard digest == expected else {
                    throw UPCMContainerError.invalidHeader("UPCM chunk \(idx) SHA-256 mismatch.")
                }
            }
            guard remaining == 0 else {
                throw UPCMContainerError.invalidHeader("Trailing unverified payload bytes in UPCM container.")
            }
        }

        return UPCMModelContainer(
            fileURL: url,
            totalFileBytes: totalFileBytes,
            payloadStartOffset: payloadStart,
            chunkCount: chunkCount,
            manifest: manifest
        )
    }

    private static func checkSpan(offset: UInt64, length: UInt64, limit: UInt64) -> Bool {
        offset <= limit && length <= (limit - offset)
    }

    public static func verifyGPURoundtrip(
        fileURL: URL,
        w8a8TensorName: String?,
        w4a16TensorName: String?
    ) throws -> UPCMRoundtripReport {
        let msl = try UpcelloKernelLibrary.loadSmokeShaderSource()
        let raw = fileURL.path.withCString { pathC in
            msl.withCString { mslC in
                (w8a8TensorName ?? "").withCString { w8C in
                    (w4a16TensorName ?? "").withCString { w4C in
                        unsafe upcello_verify_upcm_gpu_roundtrip(pathC, mslC, w8C, w4C)
                    }
                }
            }
        }
        let err: String? = withUnsafePointer(to: raw.errorMessage) { ptr in
            unsafe ptr.withMemoryRebound(to: CChar.self, capacity: 512) { cstr in
                let text = unsafe String(cString: cstr)
                return text.isEmpty ? nil : text
            }
        }
        return UPCMRoundtripReport(
            succeeded: raw.succeeded,
            w8a8Passed: raw.w8a8Passed,
            w4a16Passed: raw.w4a16Passed,
            w8a8MaxAbsError: raw.w8a8MaxAbsError,
            w4a16MaxAbsError: raw.w4a16MaxAbsError,
            errorMessage: err
        )
    }

    private static func readUInt32LE(_ data: Data, at offset: Int) -> UInt32 {
        UInt32(data[offset])
            | (UInt32(data[offset + 1]) << 8)
            | (UInt32(data[offset + 2]) << 16)
            | (UInt32(data[offset + 3]) << 24)
    }

    private static func readUInt64LE(_ data: Data, at offset: Int) -> UInt64 {
        var value: UInt64 = 0
        for i in 0..<8 {
            value |= UInt64(data[offset + i]) << (UInt64(i) * 8)
        }
        return value
    }
}
