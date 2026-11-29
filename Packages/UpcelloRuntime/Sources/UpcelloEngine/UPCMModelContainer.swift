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

    public static func inspect(at url: URL) throws -> UPCMModelContainer {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }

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
        let manifestOffset = readUInt64LE(headerData, at: 24)
        let manifestLength = readUInt64LE(headerData, at: 32)
        let chunkCount = readUInt32LE(headerData, at: 48)
        let payloadStart = readUInt64LE(headerData, at: 56)

        guard payloadStart % pageAlignment == 0 else {
            throw UPCMContainerError.alignmentViolation("payloadStartOffset \(payloadStart) not 16 KiB aligned.")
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
        }
        for tensor in manifest.tensors {
            guard tensor.dataOffset % tensorAlignment == 0 else {
                throw UPCMContainerError.alignmentViolation("Tensor \(tensor.name) dataOffset not 128 B aligned.")
            }
            if tensor.dtype == 143 || tensor.scaleBytes > 0 {
                guard tensor.dataOffset % pageAlignment == 0 else {
                    throw UPCMContainerError.alignmentViolation("INT4 tensor \(tensor.name) dataOffset not 16 KiB aligned.")
                }
            }
            if tensor.scaleBytes > 0 {
                guard tensor.scaleOffset % tensorAlignment == 0 else {
                    throw UPCMContainerError.alignmentViolation("Tensor \(tensor.name) scaleOffset not 128 B aligned.")
                }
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
                        upcello_verify_upcm_gpu_roundtrip(pathC, mslC, w8C, w4C)
                    }
                }
            }
        }
        let err: String? = withUnsafePointer(to: raw.errorMessage) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: 512) { cstr in
                let text = String(cString: cstr)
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
