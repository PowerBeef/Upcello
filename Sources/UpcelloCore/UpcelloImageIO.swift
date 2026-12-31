import Accelerate
import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import os
import UniformTypeIdentifiers
import UpcelloEngine
import UpcelloPolicies

public enum UpcelloImageFormat: String, Codable, Sendable, CaseIterable {
    case png
    case jpeg
    case heic
    case tiff

    public var utType: UTType {
        switch self {
        case .png: .png
        case .jpeg: .jpeg
        case .heic: .heic
        case .tiff: .tiff
        }
    }

    public static func infer(from url: URL) -> UpcelloImageFormat {
        switch url.pathExtension.lowercased() {
        case "jpg", "jpeg": return .jpeg
        case "heic", "heif": return .heic
        case "tif", "tiff": return .tiff
        default: return .png
        }
    }
}

public enum UpcelloImageIOError: Error, LocalizedError, Sendable {
    case cannotOpenSource(URL)
    case missingPrimaryImage(URL)
    case rawDecodeFailed(URL)
    case imageDimensionsUnsupported(width: Int, height: Int)
    case decodeContextFailed
    case encodeImageCreationFailed
    case encodeDestinationFailed(URL)
    case encodeFinalizeFailed(URL)
    case thermalPauseRequired
    case thermalPaused(checkpointID: UUID?, completedTiles: Int, totalTiles: Int)

    public var errorDescription: String? {
        switch self {
        case .cannotOpenSource(let u):
            "Could not open image source at \(u.path)."
        case .missingPrimaryImage(let u):
            "Image source at \(u.path) contains no readable image."
        case .rawDecodeFailed(let u):
            "Failed decoding Camera RAW / DNG image at \(u.path) with CIRAWFilter."
        case .imageDimensionsUnsupported(let w, let h):
            "Image dimensions \(w)×\(h) exceed supported limits (max 32768 px per side, 256 MP)."
        case .decodeContextFailed:
            "Failed creating floating-point CoreGraphics context for image decoding."
        case .encodeImageCreationFailed:
            "Failed creating output CGImage from upscaled RGB buffer."
        case .encodeDestinationFailed(let u):
            "Failed creating ImageIO destination at \(u.path)."
        case .encodeFinalizeFailed(let u):
            "Failed finalizing ImageIO output file at \(u.path)."
        case .thermalPauseRequired:
            "Paused due to critical device temperature. Wait briefly for the device to cool down before resuming."
        case .thermalPaused(_, let done, let total):
            "Paused to cool down (\(done) of \(total) tiles saved). Resume once the device cools down."
        }
    }
}

public struct UpcelloSendableProperties: @unchecked Sendable {
    public let raw: [CFString: Any]
    public init(_ raw: [CFString: Any]) {
        self.raw = raw
    }
}

public struct UpcelloGainMapData: @unchecked Sendable {
    public let auxiliaryType: CFString
    public let width: Int
    public let height: Int
    public let channels: Int // 1 (grayscale luminance) or 3 (ISO 21496-1 RGB gain map)
    public let plane: [Float] // [height * width * channels] float32 in [0, 1]
    public let metadata: CGImageMetadata?
    public let colorSpace: CGColorSpace?

    public init(
        auxiliaryType: CFString,
        width: Int,
        height: Int,
        channels: Int = 1,
        plane: [Float],
        metadata: CGImageMetadata?,
        colorSpace: CGColorSpace? = nil
    ) {
        self.auxiliaryType = auxiliaryType
        self.width = width
        self.height = height
        self.channels = max(1, min(3, channels))
        self.plane = plane
        self.metadata = metadata
        self.colorSpace = colorSpace
    }
}

/// Lightweight metadata carrier separated from heavy pixel arrays so decoded source buffers
/// can be released before 8K export encoding runs.
public struct UpcelloSourceMetadata: Sendable {
    public let width: Int
    public let height: Int
    public let originalBitDepth: Int
    public let hasAlpha: Bool
    public let colorSpaceICCData: Data?
    public let colorSpaceName: String?
    public let properties: UpcelloSendableProperties?

    public init(
        width: Int,
        height: Int,
        originalBitDepth: Int,
        hasAlpha: Bool,
        colorSpaceICCData: Data?,
        colorSpaceName: String?,
        properties: UpcelloSendableProperties?
    ) {
        self.width = width
        self.height = height
        self.originalBitDepth = originalBitDepth
        self.hasAlpha = hasAlpha
        self.colorSpaceICCData = colorSpaceICCData
        self.colorSpaceName = colorSpaceName
        self.properties = properties
    }

    public func resolvedColorSpace() -> CGColorSpace {
        // Prefer canonical named CGColorSpaces first so Metal viewport hits zero-copy fast path.
        if let name = colorSpaceName,
           let cs = CGColorSpace(name: name as CFString),
           cs.model == .rgb {
            return cs
        }
        if let icc = colorSpaceICCData,
           let cs = CGColorSpace(iccData: icc as CFData),
           cs.model == .rgb {
            return cs
        }
        return CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    }
}

public struct UpcelloDecodedImage: Sendable {
    public let width: Int
    public let height: Int
    public let originalBitDepth: Int
    public let hasAlpha: Bool
    public let rgbHWC: [Float]
    public let alphaPlane: [Float]?
    public let colorSpaceICCData: Data?
    public let colorSpaceName: String?
    public let properties: UpcelloSendableProperties?
    public let gainMap: UpcelloGainMapData?

    public init(
        width: Int,
        height: Int,
        originalBitDepth: Int,
        hasAlpha: Bool,
        rgbHWC: [Float],
        alphaPlane: [Float]?,
        colorSpaceICCData: Data?,
        colorSpaceName: String?,
        properties: UpcelloSendableProperties?,
        gainMap: UpcelloGainMapData?
    ) {
        self.width = width
        self.height = height
        self.originalBitDepth = originalBitDepth
        self.hasAlpha = hasAlpha
        self.rgbHWC = rgbHWC
        self.alphaPlane = alphaPlane
        self.colorSpaceICCData = colorSpaceICCData
        self.colorSpaceName = colorSpaceName
        self.properties = properties
        self.gainMap = gainMap
    }

    public var metadata: UpcelloSourceMetadata {
        UpcelloSourceMetadata(
            width: width,
            height: height,
            originalBitDepth: originalBitDepth,
            hasAlpha: hasAlpha,
            colorSpaceICCData: colorSpaceICCData,
            colorSpaceName: colorSpaceName,
            properties: properties
        )
    }

    public func resolvedColorSpace() -> CGColorSpace {
        metadata.resolvedColorSpace()
    }
}

public struct UpcelloFileUpscaleSummary: Codable, Sendable {
    public let inputPath: String
    public let outputPath: String
    public let format: String
    public let bitDepth: Int
    public let inputWidth: Int
    public let inputHeight: Int
    public let workingWidth: Int
    public let workingHeight: Int
    public let outputWidth: Int
    public let outputHeight: Int
    public let scale: Int
    public let creativity: Int
    public let creativityLabel: String
    public let wasDownscaledForOutputCap: Bool
    public let preservedICCProfile: Bool
    public let preservedAlpha: Bool
    public let preservedGainMap: Bool
    public let tierID: UInt32
    public let heapMiB: UInt64
    public let ringBufferMiB: Double
    public let psoArchiveHit: Bool
    public let psoCompileMilliseconds: Double
    public let tileRows: Int
    public let tileColumns: Int
    public let totalTiles: Int
    public let vaeEncGpuMilliseconds: Double
    public let ditGpuMilliseconds: Double
    public let vaeDecGpuMilliseconds: Double
    public let tilingGpuMilliseconds: Double
    public let totalGpuMilliseconds: Double
    public let totalWallMilliseconds: Double

    public init(
        inputPath: String,
        outputPath: String,
        format: String,
        bitDepth: Int,
        inputWidth: Int,
        inputHeight: Int,
        workingWidth: Int,
        workingHeight: Int,
        outputWidth: Int,
        outputHeight: Int,
        scale: Int,
        creativity: Int,
        creativityLabel: String,
        wasDownscaledForOutputCap: Bool,
        preservedICCProfile: Bool,
        preservedAlpha: Bool,
        preservedGainMap: Bool,
        tierID: UInt32,
        heapMiB: UInt64,
        ringBufferMiB: Double,
        psoArchiveHit: Bool,
        psoCompileMilliseconds: Double,
        tileRows: Int,
        tileColumns: Int,
        totalTiles: Int,
        vaeEncGpuMilliseconds: Double,
        ditGpuMilliseconds: Double,
        vaeDecGpuMilliseconds: Double,
        tilingGpuMilliseconds: Double,
        totalGpuMilliseconds: Double,
        totalWallMilliseconds: Double
    ) {
        self.inputPath = inputPath
        self.outputPath = outputPath
        self.format = format
        self.bitDepth = bitDepth
        self.inputWidth = inputWidth
        self.inputHeight = inputHeight
        self.workingWidth = workingWidth
        self.workingHeight = workingHeight
        self.outputWidth = outputWidth
        self.outputHeight = outputHeight
        self.scale = scale
        self.creativity = creativity
        self.creativityLabel = creativityLabel
        self.wasDownscaledForOutputCap = wasDownscaledForOutputCap
        self.preservedICCProfile = preservedICCProfile
        self.preservedAlpha = preservedAlpha
        self.preservedGainMap = preservedGainMap
        self.tierID = tierID
        self.heapMiB = heapMiB
        self.ringBufferMiB = ringBufferMiB
        self.psoArchiveHit = psoArchiveHit
        self.psoCompileMilliseconds = psoCompileMilliseconds
        self.tileRows = tileRows
        self.tileColumns = tileColumns
        self.totalTiles = totalTiles
        self.vaeEncGpuMilliseconds = vaeEncGpuMilliseconds
        self.ditGpuMilliseconds = ditGpuMilliseconds
        self.vaeDecGpuMilliseconds = vaeDecGpuMilliseconds
        self.tilingGpuMilliseconds = tilingGpuMilliseconds
        self.totalGpuMilliseconds = totalGpuMilliseconds
        self.totalWallMilliseconds = totalWallMilliseconds
    }
}

public enum UpcelloImageIO {
    public static let maxDecodeSide = 32_768
    public static let maxDecodePixels = 268_435_456 // 256 MP sanity ceiling

    public static let supportedRAWExtensions: Set<String> = [
        "dng", "cr2", "cr3", "nef", "nrw", "arw", "raf", "orf", "rw2", "pef", "srw", "raw",
    ]

    public static let supportedImageExtensions: Set<String> = supportedRAWExtensions.union([
        "png", "jpg", "jpeg", "heic", "heif", "tif", "tiff", "webp", "bmp",
    ])

    /// Fast header-only dimension probe via ImageIO (zero pixel allocation).
    public static func probeDimensions(url: URL) -> PixelSize? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let w = props[kCGImagePropertyPixelWidth] as? Int,
              let h = props[kCGImagePropertyPixelHeight] as? Int,
              w > 0, h > 0 else {
            return nil
        }
        let orientationRaw = (props[kCGImagePropertyOrientation] as? UInt32) ?? 1
        let swapsAxes = (5...8).contains(orientationRaw)
        return PixelSize(width: swapsAxes ? h : w, height: swapsAxes ? w : h)
    }

    public static func decode(
        url: URL,
        colorManagement: ColorManagementMode = .wideGamutPreserve
    ) throws -> UpcelloDecodedImage {
        let ext = url.pathExtension.lowercased()
        let source = CGImageSourceCreateWithURL(url as CFURL, nil)
        let rawProps: [CFString: Any]
        if let source {
            rawProps = (CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]) ?? [:]
        } else {
            rawProps = [:]
        }

        // Reject oversized inputs before allocating pixel memory
        if let rawW = rawProps[kCGImagePropertyPixelWidth] as? Int,
           let rawH = rawProps[kCGImagePropertyPixelHeight] as? Int,
           rawW > 0, rawH > 0 {
            let (pix, ov) = rawW.multipliedReportingOverflow(by: rawH)
            if ov || rawW > maxDecodeSide || rawH > maxDecodeSide || pix > maxDecodePixels {
                throw UpcelloImageIOError.imageDimensionsUnsupported(width: rawW, height: rawH)
            }
        }

        // ProRAW / Camera RAW (DNG, CR3, NEF, ARW, RAF) via CIRAWFilter (16-bit Display P3 floating-point)
        if supportedRAWExtensions.contains(ext) {
            guard let rawDecoded = tryDecodeRAW(url: url, source: source, rawProps: rawProps, colorManagement: colorManagement) else {
                throw UpcelloImageIOError.rawDecodeFailed(url)
            }
            return rawDecoded
        }

        guard let source else {
            throw UpcelloImageIOError.cannotOpenSource(url)
        }
        let orientationRaw = (rawProps[kCGImagePropertyOrientation] as? UInt32) ?? 1

        // Avoid `kCGImageSourceShouldCacheImmediately: true` (triggers rdar://143602439 on 48-bpp 16-bit PNGs
        // and duplicates 256–512 MiB of ImageIO cache RAM on large images).
        let decodeOptions: [CFString: Any] = [
            kCGImageSourceShouldCache: false,
            kCGImageSourceShouldAllowFloat: true,
        ]
        guard let cgImage = CGImageSourceCreateImageAtIndex(source, 0, decodeOptions as CFDictionary) else {
            throw UpcelloImageIOError.missingPrimaryImage(url)
        }

        let swapsAxes = (5...8).contains(orientationRaw)
        let uprightW = swapsAxes ? cgImage.height : cgImage.width
        let uprightH = swapsAxes ? cgImage.width : cgImage.height
        let (pixelCount, ovPixels) = uprightW.multipliedReportingOverflow(by: uprightH)
        guard !ovPixels, uprightW > 0, uprightH > 0,
              uprightW <= maxDecodeSide, uprightH <= maxDecodeSide,
              pixelCount <= maxDecodePixels else {
            throw UpcelloImageIOError.imageDimensionsUnsupported(width: uprightW, height: uprightH)
        }

        let originalBitDepth = max(8, cgImage.bitsPerComponent)

        // Wide-gamut preserve default vs strict sRGB reference mode.
        // Normalize non-sRGB-TRC profiles (Linear RGB, Adobe RGB gamma 2.2, ProPhoto gamma 1.8) into
        // Display P3 (which uses the exact sRGB transfer curve expected by the FLUX VAE) while preserving
        // wide gamut without clipping.
        let sourceCS: CGColorSpace
        if colorManagement == .sRGBReference {
            sourceCS = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        } else if let cs = cgImage.colorSpace, cs.model == .rgb {
            if cs.name == CGColorSpace.sRGB || cs.name == CGColorSpace.displayP3 {
                sourceCS = cs
            } else {
                sourceCS = CGColorSpace(name: CGColorSpace.displayP3)
                    ?? CGColorSpace(name: CGColorSpace.sRGB)
                    ?? CGColorSpaceCreateDeviceRGB()
            }
        } else {
            sourceCS = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        }
        let iccData = sourceCS.copyICCData() as Data?
        let csName = sourceCS.name as String?

        let hasAlphaChannel: Bool
        switch cgImage.alphaInfo {
        case .first, .last, .premultipliedFirst, .premultipliedLast, .alphaOnly:
            hasAlphaChannel = true
        default:
            hasAlphaChannel = false
        }

        // Render upright into FP32 RGBA inside the sRGB-TRC working CGColorSpace
        var rgba = [Float](repeating: 0, count: pixelCount * 4)
        let bitmapInfo = CGBitmapInfo(
            rawValue: CGBitmapInfo.floatComponents.rawValue
                | CGBitmapInfo.byteOrder32Little.rawValue
                | CGImageAlphaInfo.premultipliedLast.rawValue
        )

        let drew: Bool = rgba.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress,
                  let ctx = unsafe CGContext(
                      data: base,
                      width: uprightW,
                      height: uprightH,
                      bitsPerComponent: 32,
                      bytesPerRow: uprightW * 4 * MemoryLayout<Float>.stride,
                      space: sourceCS,
                      bitmapInfo: bitmapInfo.rawValue
                  ) else {
                return false
            }
            ctx.interpolationQuality = .none
            applyEXIFOrientationTransform(
                orientation: orientationRaw,
                uprightWidth: CGFloat(uprightW),
                uprightHeight: CGFloat(uprightH),
                to: ctx
            )
            let drawRect = CGRect(x: 0, y: 0, width: cgImage.width, height: cgImage.height)
            ctx.draw(cgImage, in: drawRect)
            return true
        }
        guard drew else { throw UpcelloImageIOError.decodeContextFailed }

        // Unpremultiply alpha, lazily allocate alphaPlane only when any pixel is < 16-bit opaque (1 - 0.5/65535)
        var rgbHWC = [Float](repeating: 0, count: pixelCount * 3)
        var alphaPlane: [Float]? = nil
        let opaqueThreshold16: Float = 1.0 - (0.5 / 65535.0)

        for i in 0..<pixelCount {
            let s = i * 4
            let a = min(max(rgba[s + 3], 0.0), 1.0)
            let invA: Float = (hasAlphaChannel && a > 1e-5 && a < 0.99999) ? (1.0 / a) : 1.0
            let d = i * 3
            rgbHWC[d + 0] = min(max(rgba[s + 0] * invA, 0.0), 1.0)
            rgbHWC[d + 1] = min(max(rgba[s + 1] * invA, 0.0), 1.0)
            rgbHWC[d + 2] = min(max(rgba[s + 2] * invA, 0.0), 1.0)
            if hasAlphaChannel {
                if alphaPlane != nil {
                    alphaPlane![i] = a
                } else if a < opaqueThreshold16 {
                    var plane = [Float](repeating: 1.0, count: pixelCount)
                    plane[i] = a
                    alphaPlane = plane
                }
            }
        }
        // Release RGBA staging immediately before alpha dilation / gain map extraction
        rgba.removeAll(keepingCapacity: false)

        // Dilate RGB colors outward into fully transparent pixels (`a <= 1e-5`) so bicubic resizing
        // and VAE 3x3 convolutions never bleed dark halos across transparent cutout edges.
        if let alpha = alphaPlane {
            dilateTransparentRGBEdges(rgbHWC: &rgbHWC, alpha: alpha, width: uprightW, height: uprightH, passes: 6)
        }

        // Preserve ISO 21496-1 / HDR Gain Map auxiliary image if present
        let gainMap = extractGainMap(from: source, orientation: orientationRaw)

        return UpcelloDecodedImage(
            width: uprightW,
            height: uprightH,
            originalBitDepth: originalBitDepth,
            hasAlpha: alphaPlane != nil,
            rgbHWC: rgbHWC,
            alphaPlane: alphaPlane,
            colorSpaceICCData: iccData,
            colorSpaceName: csName,
            properties: rawProps.isEmpty ? nil : UpcelloSendableProperties(rawProps),
            gainMap: gainMap
        )
    }

    private static func dilateTransparentRGBEdges(
        rgbHWC: inout [Float],
        alpha: [Float],
        width: Int,
        height: Int,
        passes: Int
    ) {
        let pixelCount = width * height
        guard pixelCount > 0, passes > 0 else { return }

        var valid = [UInt8](repeating: 0, count: pixelCount)
        var anyInvalid = false
        for i in 0..<pixelCount {
            if alpha[i] > 1e-5 {
                valid[i] = 1
            } else {
                anyInvalid = true
            }
        }
        guard anyInvalid else { return }

        // Seed initial frontier of transparent pixels directly adjacent to a valid pixel
        var frontier: [Int] = []
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let p = row + x
                guard valid[p] == 0 else { continue }
                if (x > 0 && valid[p - 1] == 1) ||
                   (x + 1 < width && valid[p + 1] == 1) ||
                   (y > 0 && valid[p - width] == 1) ||
                   (y + 1 < height && valid[p + width] == 1) {
                    frontier.append(p)
                }
            }
        }

        var nextFrontier: [Int] = []
        var seen = valid // tracks pixels already queued or filled
        for p in frontier { seen[p] = 1 }

        for _ in 0..<passes {
            if frontier.isEmpty { break }
            nextFrontier.removeAll(keepingCapacity: true)
            var filledValues: [(Int, Float, Float, Float)] = []
            filledValues.reserveCapacity(frontier.count)

            for p in frontier {
                let x = p % width
                let y = p / width
                var r: Float = 0
                var g: Float = 0
                var b: Float = 0
                var count: Float = 0

                if x > 0 && valid[p - 1] == 1 {
                    let s = (p - 1) * 3
                    r += rgbHWC[s]; g += rgbHWC[s + 1]; b += rgbHWC[s + 2]; count += 1
                }
                if x + 1 < width && valid[p + 1] == 1 {
                    let s = (p + 1) * 3
                    r += rgbHWC[s]; g += rgbHWC[s + 1]; b += rgbHWC[s + 2]; count += 1
                }
                if y > 0 && valid[p - width] == 1 {
                    let s = (p - width) * 3
                    r += rgbHWC[s]; g += rgbHWC[s + 1]; b += rgbHWC[s + 2]; count += 1
                }
                if y + 1 < height && valid[p + width] == 1 {
                    let s = (p + width) * 3
                    r += rgbHWC[s]; g += rgbHWC[s + 1]; b += rgbHWC[s + 2]; count += 1
                }
                if count > 0 {
                    let inv = 1.0 / count
                    filledValues.append((p, r * inv, g * inv, b * inv))
                }
            }

            for (p, r, g, b) in filledValues {
                let d = p * 3
                rgbHWC[d + 0] = r
                rgbHWC[d + 1] = g
                rgbHWC[d + 2] = b
                valid[p] = 1

                let x = p % width
                let y = p / width
                if x > 0 && seen[p - 1] == 0 { seen[p - 1] = 1; nextFrontier.append(p - 1) }
                if x + 1 < width && seen[p + 1] == 0 { seen[p + 1] = 1; nextFrontier.append(p + 1) }
                if y > 0 && seen[p - width] == 0 { seen[p - width] = 1; nextFrontier.append(p - width) }
                if y + 1 < height && seen[p + width] == 0 { seen[p + width] = 1; nextFrontier.append(p + width) }
            }
            swap(&frontier, &nextFrontier)
        }
    }

    private static func tryDecodeRAW(
        url: URL,
        source: CGImageSource?,
        rawProps: [CFString: Any],
        colorManagement: ColorManagementMode
    ) -> UpcelloDecodedImage? {
        guard let filter = CIRAWFilter(imageURL: url) else { return nil }
        filter.isDraftModeEnabled = false
        guard let ciImage = filter.outputImage else { return nil }

        let targetCS: CGColorSpace
        if colorManagement == .sRGBReference {
            targetCS = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        } else {
            targetCS = CGColorSpace(name: CGColorSpace.displayP3)
                ?? CGColorSpace(name: CGColorSpace.sRGB)
                ?? CGColorSpaceCreateDeviceRGB()
        }
        let workingCS = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) ?? targetCS

        let extent = ciImage.extent.integral
        let w = Int(extent.width)
        let h = Int(extent.height)
        let (pixelCount, ov) = w.multipliedReportingOverflow(by: h)
        guard !ov, w > 0, h > 0, w <= maxDecodeSide, h <= maxDecodeSide, pixelCount <= maxDecodePixels else {
            return nil
        }

        let ctx = CIContext(options: [.workingColorSpace: workingCS, .cacheIntermediates: false])
        var rgba = [Float](repeating: 0, count: pixelCount * 4)
        rgba.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            unsafe ctx.render(
                ciImage,
                toBitmap: base,
                rowBytes: w * 4 * MemoryLayout<Float>.stride,
                bounds: extent,
                format: .RGBAf,
                colorSpace: targetCS
            )
        }

        var rgbHWC = [Float](repeating: 0, count: pixelCount * 3)
        for i in 0..<pixelCount {
            let s = i * 4
            let d = i * 3
            rgbHWC[d + 0] = min(max(rgba[s + 0], 0.0), 1.0)
            rgbHWC[d + 1] = min(max(rgba[s + 1], 0.0), 1.0)
            rgbHWC[d + 2] = min(max(rgba[s + 2], 0.0), 1.0)
        }
        rgba.removeAll(keepingCapacity: false)

        let orientationRaw = (rawProps[kCGImagePropertyOrientation] as? UInt32) ?? 1
        let gainMap = source.flatMap { extractGainMap(from: $0, orientation: orientationRaw) }

        return UpcelloDecodedImage(
            width: w,
            height: h,
            originalBitDepth: 16,
            hasAlpha: false,
            rgbHWC: rgbHWC,
            alphaPlane: nil,
            colorSpaceICCData: targetCS.copyICCData() as Data?,
            colorSpaceName: targetCS.name as String?,
            properties: rawProps.isEmpty ? nil : UpcelloSendableProperties(rawProps),
            gainMap: gainMap
        )
    }

    public static func encode(
        rgbHWC: [Float],
        width: Int,
        height: Int,
        alphaPlane: [Float]?,
        source: UpcelloDecodedImage,
        to url: URL,
        format: UpcelloImageFormat,
        bitDepth: Int,
        jpegQuality: Double = 0.95,
        upscaledGainMap: UpcelloGainMapData? = nil,
        metadataPolicy: MetadataExportPolicy = .default,
        useParallelPNG: Bool = true
    ) throws {
        try encode(
            rgbHWC: rgbHWC,
            width: width,
            height: height,
            alphaPlane: alphaPlane,
            metadata: source.metadata,
            to: url,
            format: format,
            bitDepth: bitDepth,
            jpegQuality: jpegQuality,
            upscaledGainMap: upscaledGainMap,
            metadataPolicy: metadataPolicy,
            useParallelPNG: useParallelPNG
        )
    }

    public static func encode(
        rgbHWC: [Float],
        width: Int,
        height: Int,
        alphaPlane: [Float]?,
        metadata: UpcelloSourceMetadata,
        to url: URL,
        format: UpcelloImageFormat,
        bitDepth: Int,
        jpegQuality: Double = 0.95,
        upscaledGainMap: UpcelloGainMapData? = nil,
        metadataPolicy: MetadataExportPolicy = .default,
        useParallelPNG: Bool = true
    ) throws {
        let sourceCS = metadata.resolvedColorSpace()
        let targetCS: CGColorSpace = (metadataPolicy.colorManagement == .sRGBReference)
            ? (CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB())
            : sourceCS
        let needsColorConversion = needsColorSpaceConversion(metadata: metadata, metadataPolicy: metadataPolicy)

        let wantsAlpha = (alphaPlane != nil) && (format == .png || format == .tiff || format == .heic)
        let effectiveBits = (bitDepth >= 16 && (format == .png || format == .tiff)) ? 16 : 8

        let props = sanitizedExportProperties(
            metadata: metadata,
            width: width,
            height: height,
            effectiveBits: effectiveBits,
            format: format,
            jpegQuality: jpegQuality,
            metadataPolicy: metadataPolicy
        )

        // Fast native streaming parallel multi-slab PNG path (preserves ICC + EXIF + GPS + XMP + IPTC!).
        // Note: Apple ImageIO does not support auxiliary Gain Maps on `public.png`, so PNG always takes this path.
        if format == .png && useParallelPNG {
            let exportRGB: [Float]
            if needsColorConversion {
                exportRGB = convertRGBColorSpace(
                    rgbHWC: rgbHWC,
                    width: width,
                    height: height,
                    from: sourceCS,
                    to: targetCS
                ) ?? rgbHWC
            } else {
                exportRGB = rgbHWC
            }
            let iccData = targetCS.copyICCData() as Data?
            let dstURI = metadataPolicy.includeIPTCDigitalSourceType
                ? MetadataExportPolicy.iptcCompositeTrainedAlgorithmicMediaURI
                : nil
            let extraChunks = synthesizePNGMetadataChunks(from: props)
            try ParallelPNGEncoder.encodeToFile(
                rgbHWC: exportRGB,
                alphaPlane: wantsAlpha ? alphaPlane : nil,
                width: width,
                height: height,
                bitDepth: effectiveBits,
                iccProfileData: iccData,
                softwareTag: "Upcello",
                digitalSourceTypeURI: dstURI,
                extraChunks: extraChunks,
                to: url
            )
            return
        }

        let fm = FileManager.default
        let parentDir = url.deletingLastPathComponent()
        try fm.createDirectory(at: parentDir, withIntermediateDirectories: true)
        let tmpURL = parentDir.appendingPathComponent(".upcello-tmp-\(UUID().uuidString).\(url.pathExtension.isEmpty ? format.rawValue : url.pathExtension)")
        defer {
            if fm.fileExists(atPath: tmpURL.path) {
                try? fm.removeItem(at: tmpURL)
            }
        }

        let sourceCG: CGImage
        if effectiveBits == 16 {
            sourceCG = try make16BitCGImage(
                rgbHWC: rgbHWC,
                alphaPlane: wantsAlpha ? alphaPlane : nil,
                width: width,
                height: height,
                colorSpace: sourceCS
            )
        } else {
            sourceCG = try make8BitCGImage(
                rgbHWC: rgbHWC,
                alphaPlane: wantsAlpha ? alphaPlane : nil,
                width: width,
                height: height,
                colorSpace: sourceCS
            )
        }

        let cgImage: CGImage
        if needsColorConversion,
           let converted = convertCGImageColorSpace(sourceCG, to: targetCS, effectiveBits: effectiveBits, hasAlpha: wantsAlpha) {
            cgImage = converted
        } else {
            cgImage = sourceCG
        }

        guard let dest = CGImageDestinationCreateWithURL(tmpURL as CFURL, format.utType.identifier as CFString, 1, nil) else {
            throw UpcelloImageIOError.encodeDestinationFailed(url)
        }

        CGImageDestinationAddImage(dest, cgImage, props as CFDictionary)

        // Only HEIC and JPEG support ISO 21496-1 / Apple HDR Gain Maps in ImageIO
        if let gm = upscaledGainMap, (format == .heic || format == .jpeg) {
            if let auxInfo = buildAuxiliaryGainMapInfo(gm) {
                CGImageDestinationAddAuxiliaryDataInfo(dest, gm.auxiliaryType, auxInfo)
            }
        }

        guard CGImageDestinationFinalize(dest) else {
            throw UpcelloImageIOError.encodeFinalizeFailed(url)
        }
        _ = try fm.replaceItemAt(url, withItemAt: tmpURL, backupItemName: nil, options: [])
    }

    public static func needsColorSpaceConversion(
        metadata: UpcelloSourceMetadata,
        metadataPolicy: MetadataExportPolicy
    ) -> Bool {
        let sourceCS = metadata.resolvedColorSpace()
        return (metadataPolicy.colorManagement == .sRGBReference) && (sourceCS.name != CGColorSpace.sRGB)
    }

    private static func sanitizedExportProperties(
        metadata: UpcelloSourceMetadata,
        width: Int,
        height: Int,
        effectiveBits: Int,
        format: UpcelloImageFormat,
        jpegQuality: Double,
        metadataPolicy: MetadataExportPolicy
    ) -> [CFString: Any] {
        var props = metadata.properties?.raw ?? [:]
        props[kCGImagePropertyOrientation] = 1
        props[kCGImagePropertyPixelWidth] = width
        props[kCGImagePropertyPixelHeight] = height
        props[kCGImagePropertyDepth] = effectiveBits
        props.removeValue(forKey: kCGImagePropertyPNGDictionary)
        if metadataPolicy.stripGPS {
            props.removeValue(forKey: kCGImagePropertyGPSDictionary)
        }
        if var tiff = props[kCGImagePropertyTIFFDictionary] as? [CFString: Any] {
            tiff[kCGImagePropertyTIFFOrientation] = 1
            tiff[kCGImagePropertyTIFFSoftware] = "Upcello"
            props[kCGImagePropertyTIFFDictionary] = tiff
        }
        if var exif = props[kCGImagePropertyExifDictionary] as? [CFString: Any] {
            exif[kCGImagePropertyExifPixelXDimension] = width
            exif[kCGImagePropertyExifPixelYDimension] = height
            props[kCGImagePropertyExifDictionary] = exif
        }
        if metadataPolicy.includeIPTCDigitalSourceType {
            var iptc = (props[kCGImagePropertyIPTCDictionary] as? [CFString: Any]) ?? [:]
            iptc[kCGImagePropertyIPTCExtDigitalSourceType] = MetadataExportPolicy.iptcCompositeTrainedAlgorithmicMediaURI
            props[kCGImagePropertyIPTCDictionary] = iptc
        }
        if format == .jpeg || format == .heic {
            props[kCGImageDestinationLossyCompressionQuality] = jpegQuality
        }
        return props
    }

    /// Creates a row-streaming `StreamingPNGEncoder` configured with exact ICC, EXIF, GPS-strip,
    /// and IPTC `DigitalSourceType` parity against `UpcelloImageIO.encode(..., format: .png)`.
    public static func makeStreamingPNGEncoder(
        width: Int,
        height: Int,
        hasAlpha: Bool,
        bitDepth: Int,
        metadata: UpcelloSourceMetadata,
        metadataPolicy: MetadataExportPolicy = .default,
        compressionLevel: Int32 = 3,
        to url: URL
    ) throws -> StreamingPNGEncoder {
        let sourceCS = metadata.resolvedColorSpace()
        let targetCS: CGColorSpace = (metadataPolicy.colorManagement == .sRGBReference)
            ? (CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB())
            : sourceCS
        let effectiveBits = (bitDepth >= 16) ? 16 : 8
        let props = sanitizedExportProperties(
            metadata: metadata,
            width: width,
            height: height,
            effectiveBits: effectiveBits,
            format: .png,
            jpegQuality: 1.0,
            metadataPolicy: metadataPolicy
        )
        let iccData = targetCS.copyICCData() as Data?
        let dstURI = metadataPolicy.includeIPTCDigitalSourceType
            ? MetadataExportPolicy.iptcCompositeTrainedAlgorithmicMediaURI
            : nil
        let extraChunks = synthesizePNGMetadataChunks(from: props)
        return try StreamingPNGEncoder(
            width: width,
            height: height,
            hasAlpha: hasAlpha,
            bitDepth: effectiveBits,
            iccProfileData: iccData,
            softwareTag: "Upcello",
            digitalSourceTypeURI: dstURI,
            extraChunks: extraChunks,
            compressionLevel: compressionLevel,
            to: url
        )
    }

    /// Creates an 8-bit display-ready `CGImage` from floating-point `[0, 1]` HWC RGB (+ optional alpha)
    /// in the requested color space (used for 120 Hz Metal viewport display without temporary disk writes).
    public static func makeDisplayCGImage(
        rgbHWC: [Float],
        alphaPlane: [Float]?,
        width: Int,
        height: Int,
        colorSpace: CGColorSpace
    ) throws -> CGImage {
        try make8BitCGImage(
            rgbHWC: rgbHWC,
            alphaPlane: alphaPlane,
            width: width,
            height: height,
            colorSpace: colorSpace
        )
    }

    private static func make8BitCGImage(
        rgbHWC: [Float],
        alphaPlane: [Float]?,
        width: Int,
        height: Int,
        colorSpace: CGColorSpace
    ) throws -> CGImage {
        let pixelCount = width * height
        var data = Data(count: pixelCount * 4)
        unsafe data.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            let dst = unsafe base.assumingMemoryBound(to: UInt8.self)
            let hasAlpha = (alphaPlane != nil)
            for i in 0..<pixelCount {
                let s = i * 3
                let d = i * 4
                let a = alphaPlane?[i] ?? 1.0
                let scaleA: Float = hasAlpha ? a : 1.0
                unsafe dst[d + 0] = UInt8(min(max((rgbHWC[s + 0] * scaleA * 255.0).rounded(), 0.0), 255.0))
                unsafe dst[d + 1] = UInt8(min(max((rgbHWC[s + 1] * scaleA * 255.0).rounded(), 0.0), 255.0))
                unsafe dst[d + 2] = UInt8(min(max((rgbHWC[s + 2] * scaleA * 255.0).rounded(), 0.0), 255.0))
                unsafe dst[d + 3] = UInt8(min(max((a * 255.0).rounded(), 0.0), 255.0))
            }
        }
        guard let provider = CGDataProvider(data: data as CFData) else {
            throw UpcelloImageIOError.encodeImageCreationFailed
        }
        let alphaInfo: CGImageAlphaInfo = (alphaPlane != nil) ? .premultipliedLast : .noneSkipLast
        let bitmapInfo = CGBitmapInfo(rawValue: alphaInfo.rawValue | CGBitmapInfo.byteOrderDefault.rawValue)
        guard let img = unsafe CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ) else {
            throw UpcelloImageIOError.encodeImageCreationFailed
        }
        return img
    }

    private static func make16BitCGImage(
        rgbHWC: [Float],
        alphaPlane: [Float]?,
        width: Int,
        height: Int,
        colorSpace: CGColorSpace
    ) throws -> CGImage {
        let pixelCount = width * height
        var data = Data(count: pixelCount * 4 * MemoryLayout<UInt16>.stride)
        unsafe data.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            let dst = unsafe base.assumingMemoryBound(to: UInt16.self)
            let hasAlpha = (alphaPlane != nil)
            for i in 0..<pixelCount {
                let s = i * 3
                let d = i * 4
                let a = alphaPlane?[i] ?? 1.0
                let scaleA: Float = hasAlpha ? a : 1.0
                unsafe dst[d + 0] = UInt16(min(max((rgbHWC[s + 0] * scaleA * 65535.0).rounded(), 0.0), 65535.0))
                unsafe dst[d + 1] = UInt16(min(max((rgbHWC[s + 1] * scaleA * 65535.0).rounded(), 0.0), 65535.0))
                unsafe dst[d + 2] = UInt16(min(max((rgbHWC[s + 2] * scaleA * 65535.0).rounded(), 0.0), 65535.0))
                unsafe dst[d + 3] = UInt16(min(max((a * 65535.0).rounded(), 0.0), 65535.0))
            }
        }
        guard let provider = CGDataProvider(data: data as CFData) else {
            throw UpcelloImageIOError.encodeImageCreationFailed
        }
        let alphaInfo: CGImageAlphaInfo = (alphaPlane != nil) ? .premultipliedLast : .noneSkipLast
        let bitmapInfo = CGBitmapInfo(rawValue: alphaInfo.rawValue | CGBitmapInfo.byteOrder16Little.rawValue)
        guard let img = unsafe CGImage(
            width: width,
            height: height,
            bitsPerComponent: 16,
            bitsPerPixel: 64,
            bytesPerRow: width * 4 * MemoryLayout<UInt16>.stride,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ) else {
            throw UpcelloImageIOError.encodeImageCreationFailed
        }
        return img
    }

    private static func convertCGImageColorSpace(
        _ image: CGImage,
        to targetCS: CGColorSpace,
        effectiveBits: Int,
        hasAlpha: Bool
    ) -> CGImage? {
        let alphaInfo: CGImageAlphaInfo = hasAlpha ? .premultipliedLast : .noneSkipLast
        let byteOrder: CGBitmapInfo = (effectiveBits == 16) ? .byteOrder16Little : .byteOrderDefault
        let bitmapInfo = CGBitmapInfo(rawValue: alphaInfo.rawValue | byteOrder.rawValue)
        guard let ctx = unsafe CGContext(
            data: nil,
            width: image.width,
            height: image.height,
            bitsPerComponent: effectiveBits,
            bytesPerRow: 0,
            space: targetCS,
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            return nil
        }
        ctx.interpolationQuality = .none
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        return ctx.makeImage()
    }

    /// Converts floating-point interleaved `[0, 1]` HWC RGB between two `CGColorSpace`s using
    /// strip-wise `vImageConverter` (keeping temporary scratch strictly `<= 4 MiB` even at 8K
    /// instead of allocating multi-GB full-frame RGBA CoreGraphics staging buffers).
    public static func convertRGBColorSpace(
        rgbHWC: [Float],
        width: Int,
        height: Int,
        from sourceCS: CGColorSpace,
        to targetCS: CGColorSpace
    ) -> [Float]? {
        let pixelCount = width * height
        guard width > 0, height > 0, pixelCount > 0, rgbHWC.count == pixelCount * 3 else { return nil }

        // Primary path: direct 96-bpp 3-channel RGBFFF vImageConverter (zero RGBA expansion!)
        if let direct = convertRGBColorSpaceStripRGBFFF(
            rgbHWC: rgbHWC,
            width: width,
            height: height,
            from: sourceCS,
            to: targetCS
        ) {
            return direct
        }

        // Fallback path for profiles that require 4-channel RGBAFFFF: strip-wise <= 4 MiB scratch
        return convertRGBColorSpaceStripRGBAFFFF(
            rgbHWC: rgbHWC,
            width: width,
            height: height,
            from: sourceCS,
            to: targetCS
        )
    }

    private static func convertRGBColorSpaceStripRGBFFF(
        rgbHWC: [Float],
        width: Int,
        height: Int,
        from sourceCS: CGColorSpace,
        to targetCS: CGColorSpace
    ) -> [Float]? {
        let rgbBitmap = CGBitmapInfo(
            rawValue: CGBitmapInfo.floatComponents.rawValue
                | CGBitmapInfo.byteOrder32Little.rawValue
                | CGImageAlphaInfo.none.rawValue
        )
        guard var srcFormat = unsafe vImage_CGImageFormat(
                  bitsPerComponent: 32,
                  bitsPerPixel: 96,
                  colorSpace: sourceCS,
                  bitmapInfo: rgbBitmap,
                  renderingIntent: .perceptual
              ),
              var dstFormat = unsafe vImage_CGImageFormat(
                  bitsPerComponent: 32,
                  bitsPerPixel: 96,
                  colorSpace: targetCS,
                  bitmapInfo: rgbBitmap,
                  renderingIntent: .perceptual
              ) else {
            return nil
        }

        var createErr = kvImageNoError
        guard let converterUnmanaged = unsafe vImageConverter_CreateWithCGImageFormat(
            &srcFormat,
            &dstFormat,
            nil,
            vImage_Flags(kvImageNoFlags),
            &createErr
        ), createErr == kvImageNoError else {
            return nil
        }
        let converter = unsafe converterUnmanaged.takeRetainedValue()

        let rowStrideFloats = width * 3
        let rowBytes = rowStrideFloats * MemoryLayout<Float>.stride
        // Keep per-strip working set <= 2 MiB (total scratch incl. vImage tempBuffer <= 4 MiB even at 8K)
        let maxStripBytes = 2 * 1024 * 1024
        let stripRows = max(1, min(64, maxStripBytes / max(1, rowBytes)))

        var out = [Float](repeating: 0, count: width * height * 3)
        let succeeded: Bool = rgbHWC.withUnsafeBytes { srcRaw in
            out.withUnsafeMutableBytes { dstRaw in
                guard let srcBase = srcRaw.baseAddress,
                      let dstBase = dstRaw.baseAddress else {
                    return false
                }

                // Query temp buffer size for the maximum strip height and reuse across all strips
                let probeRows = min(stripRows, height)
                var probeSrc = unsafe vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: srcBase),
                    height: vImagePixelCount(probeRows),
                    width: vImagePixelCount(width),
                    rowBytes: rowBytes
                )
                var probeDst = unsafe vImage_Buffer(
                    data: dstBase,
                    height: vImagePixelCount(probeRows),
                    width: vImagePixelCount(width),
                    rowBytes: rowBytes
                )
                let tempSize = unsafe vImageConvert_AnyToAny(
                    converter,
                    &probeSrc,
                    &probeDst,
                    nil,
                    vImage_Flags(kvImageGetTempBufferSize)
                )
                if tempSize < 0 {
                    return false
                }

                var tempStorage = [UInt8](repeating: 0, count: Int(tempSize))
                return tempStorage.withUnsafeMutableBytes { tempBuf in
                    let tempPtr = (tempSize > 0) ? tempBuf.baseAddress : nil
                    let dstFloatBase = unsafe dstBase.assumingMemoryBound(to: Float.self)
                    var y = 0
                    while y < height {
                        let rowsThisStrip = min(stripRows, height - y)
                        let byteOffset = y * rowBytes
                        var srcBuf = unsafe vImage_Buffer(
                            data: UnsafeMutableRawPointer(mutating: srcBase.advanced(by: byteOffset)),
                            height: vImagePixelCount(rowsThisStrip),
                            width: vImagePixelCount(width),
                            rowBytes: rowBytes
                        )
                        var dstBuf = unsafe vImage_Buffer(
                            data: dstBase.advanced(by: byteOffset),
                            height: vImagePixelCount(rowsThisStrip),
                            width: vImagePixelCount(width),
                            rowBytes: rowBytes
                        )
                        let err = unsafe vImageConvert_AnyToAny(
                            converter,
                            &srcBuf,
                            &dstBuf,
                            tempPtr,
                            vImage_Flags(kvImageNoFlags)
                        )
                        guard err == kvImageNoError else { return false }

                        // Clamp out-of-gamut converted samples to [0, 1] in-place per strip
                        let floatStart = y * rowStrideFloats
                        let floatCount = rowsThisStrip * rowStrideFloats
                        for idx in floatStart..<(floatStart + floatCount) {
                            let v = unsafe dstFloatBase[idx]
                            unsafe dstFloatBase[idx] = v.isFinite ? min(max(v, 0.0), 1.0) : 0.0
                        }
                        y += rowsThisStrip
                    }
                    return true
                }
            }
        }
        return succeeded ? out : nil
    }

    private static func convertRGBColorSpaceStripRGBAFFFF(
        rgbHWC: [Float],
        width: Int,
        height: Int,
        from sourceCS: CGColorSpace,
        to targetCS: CGColorSpace
    ) -> [Float]? {
        let rgbaBitmap = CGBitmapInfo(
            rawValue: CGBitmapInfo.floatComponents.rawValue
                | CGBitmapInfo.byteOrder32Little.rawValue
                | CGImageAlphaInfo.noneSkipLast.rawValue
        )
        guard var srcFormat = unsafe vImage_CGImageFormat(
                  bitsPerComponent: 32,
                  bitsPerPixel: 128,
                  colorSpace: sourceCS,
                  bitmapInfo: rgbaBitmap,
                  renderingIntent: .perceptual
              ),
              var dstFormat = unsafe vImage_CGImageFormat(
                  bitsPerComponent: 32,
                  bitsPerPixel: 128,
                  colorSpace: targetCS,
                  bitmapInfo: rgbaBitmap,
                  renderingIntent: .perceptual
              ) else {
            return nil
        }

        var createErr = kvImageNoError
        guard let converterUnmanaged = unsafe vImageConverter_CreateWithCGImageFormat(
            &srcFormat,
            &dstFormat,
            nil,
            vImage_Flags(kvImageNoFlags),
            &createErr
        ), createErr == kvImageNoError else {
            return nil
        }
        let converter = unsafe converterUnmanaged.takeRetainedValue()

        let rgbaRowBytes = width * 4 * MemoryLayout<Float>.stride
        // Keep srcStripRGBA + dstStripRGBA <= 3 MiB total so peak scratch stays <= 4 MiB even at 8K
        let maxPairBytes = 3 * 1024 * 1024
        let stripRows = max(1, min(64, maxPairBytes / max(1, 2 * rgbaRowBytes)))

        var srcStripRGBA = [Float](repeating: 1.0, count: stripRows * width * 4)
        var dstStripRGBA = [Float](repeating: 0.0, count: stripRows * width * 4)
        var out = [Float](repeating: 0.0, count: width * height * 3)

        let probeRows = min(stripRows, height)
        let tempSize: Int = srcStripRGBA.withUnsafeMutableBytes { sRaw in
            dstStripRGBA.withUnsafeMutableBytes { dRaw in
                guard let sBase = sRaw.baseAddress, let dBase = dRaw.baseAddress else { return -1 }
                var sBuf = unsafe vImage_Buffer(
                    data: sBase,
                    height: vImagePixelCount(probeRows),
                    width: vImagePixelCount(width),
                    rowBytes: rgbaRowBytes
                )
                var dBuf = unsafe vImage_Buffer(
                    data: dBase,
                    height: vImagePixelCount(probeRows),
                    width: vImagePixelCount(width),
                    rowBytes: rgbaRowBytes
                )
                return Int(unsafe vImageConvert_AnyToAny(
                    converter,
                    &sBuf,
                    &dBuf,
                    nil,
                    vImage_Flags(kvImageGetTempBufferSize)
                ))
            }
        }
        guard tempSize >= 0 else { return nil }
        var tempStorage = [UInt8](repeating: 0, count: tempSize)

        var y = 0
        while y < height {
            let rowsThisStrip = min(stripRows, height - y)
            let stripPixels = rowsThisStrip * width
            let srcPixelOffset = y * width

            for p in 0..<stripPixels {
                let s = (srcPixelOffset + p) * 3
                let d = p * 4
                srcStripRGBA[d + 0] = rgbHWC[s + 0]
                srcStripRGBA[d + 1] = rgbHWC[s + 1]
                srcStripRGBA[d + 2] = rgbHWC[s + 2]
                srcStripRGBA[d + 3] = 1.0
            }

            let err: vImage_Error = srcStripRGBA.withUnsafeMutableBytes { sRaw in
                dstStripRGBA.withUnsafeMutableBytes { dRaw in
                    tempStorage.withUnsafeMutableBytes { tRaw in
                        guard let sBase = sRaw.baseAddress, let dBase = dRaw.baseAddress else {
                            return kvImageNullPointerArgument
                        }
                        var sBuf = unsafe vImage_Buffer(
                            data: sBase,
                            height: vImagePixelCount(rowsThisStrip),
                            width: vImagePixelCount(width),
                            rowBytes: rgbaRowBytes
                        )
                        var dBuf = unsafe vImage_Buffer(
                            data: dBase,
                            height: vImagePixelCount(rowsThisStrip),
                            width: vImagePixelCount(width),
                            rowBytes: rgbaRowBytes
                        )
                        let tPtr = (tempSize > 0) ? tRaw.baseAddress : nil
                        return unsafe vImageConvert_AnyToAny(
                            converter,
                            &sBuf,
                            &dBuf,
                            tPtr,
                            vImage_Flags(kvImageNoFlags)
                        )
                    }
                }
            }
            guard err == kvImageNoError else { return nil }

            for p in 0..<stripPixels {
                let s = p * 4
                let d = (srcPixelOffset + p) * 3
                let r = dstStripRGBA[s + 0]
                let g = dstStripRGBA[s + 1]
                let b = dstStripRGBA[s + 2]
                out[d + 0] = r.isFinite ? min(max(r, 0.0), 1.0) : 0.0
                out[d + 1] = g.isFinite ? min(max(g, 0.0), 1.0) : 0.0
                out[d + 2] = b.isFinite ? min(max(b, 0.0), 1.0) : 0.0
            }
            y += rowsThisStrip
        }
        return out
    }

    /// Synthesizes standards-compliant PNG ancillary chunks (`eXIf`, `iTXt`, `zTXt`, `pHYs`)
    /// from an ImageIO properties dictionary in `< 0.2 ms` via a 1x1 in-memory PNG probe.
    private static func synthesizePNGMetadataChunks(from props: [CFString: Any]) -> [PNGExtraChunk] {
        let hasInterestingMetadata = props[kCGImagePropertyExifDictionary] != nil
            || props[kCGImagePropertyGPSDictionary] != nil
            || props[kCGImagePropertyTIFFDictionary] != nil
            || props[kCGImagePropertyIPTCDictionary] != nil
            || props[kCGImagePropertyDPIWidth] != nil
        guard hasInterestingMetadata else { return [] }

        let pixel = Data([0, 0, 0, 255])
        guard let provider = CGDataProvider(data: pixel as CFData),
              let cs = CGColorSpace(name: CGColorSpace.sRGB),
              let tinyCG = unsafe CGImage(
                  width: 1,
                  height: 1,
                  bitsPerComponent: 8,
                  bitsPerPixel: 32,
                  bytesPerRow: 4,
                  space: cs,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: false,
                  intent: .defaultIntent
              ) else {
            return []
        }

        let mutableData = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(mutableData, UTType.png.identifier as CFString, 1, nil) else {
            return []
        }
        CGImageDestinationAddImage(dest, tinyCG, props as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return [] }

        let pngBytes = mutableData as Data
        guard pngBytes.count >= 8 else { return [] }

        let allowedTypes: Set<String> = ["eXIf", "iTXt", "zTXt", "pHYs"]
        var chunks: [PNGExtraChunk] = []
        var cursor = 8
        while cursor + 12 <= pngBytes.count {
            let len = (Int(pngBytes[cursor]) << 24)
                | (Int(pngBytes[cursor + 1]) << 16)
                | (Int(pngBytes[cursor + 2]) << 8)
                | Int(pngBytes[cursor + 3])
            guard len >= 0, cursor + 12 + len <= pngBytes.count else { break }
            let typeData = pngBytes[(cursor + 4)..<(cursor + 8)]
            if let typeStr = String(data: typeData, encoding: .ascii), allowedTypes.contains(typeStr) {
                let payload = Data(pngBytes[(cursor + 8)..<(cursor + 8 + len)])
                chunks.append(PNGExtraChunk(type: typeStr, payload: payload))
            }
            cursor += 12 + len
        }
        return chunks
    }

    private static func applyEXIFOrientationTransform(
        orientation: UInt32,
        uprightWidth: CGFloat,
        uprightHeight: CGFloat,
        to ctx: CGContext
    ) {
        switch orientation {
        case 2: // Flip horizontal
            ctx.translateBy(x: uprightWidth, y: 0)
            ctx.scaleBy(x: -1, y: 1)
        case 3: // Rotate 180
            ctx.translateBy(x: uprightWidth, y: uprightHeight)
            ctx.rotate(by: .pi)
        case 4: // Flip vertical
            ctx.translateBy(x: 0, y: uprightHeight)
            ctx.scaleBy(x: 1, y: -1)
        case 5: // Transpose (mirror across main diagonal)
            ctx.translateBy(x: uprightWidth, y: uprightHeight)
            ctx.rotate(by: -.pi / 2)
            ctx.scaleBy(x: 1, y: -1)
        case 6: // Rotate 90 CW
            ctx.translateBy(x: 0, y: uprightHeight)
            ctx.rotate(by: -.pi / 2)
        case 7: // Transverse (mirror across anti-diagonal)
            ctx.rotate(by: .pi / 2)
            ctx.scaleBy(x: 1, y: -1)
        case 8: // Rotate 90 CCW
            ctx.translateBy(x: uprightWidth, y: 0)
            ctx.rotate(by: .pi / 2)
        default:
            break
        }
    }

    private static func extractGainMap(from source: CGImageSource, orientation: UInt32) -> UpcelloGainMapData? {
        let candidateTypes: [CFString] = [
            kCGImageAuxiliaryDataTypeISOGainMap,
            kCGImageAuxiliaryDataTypeHDRGainMap,
        ]
        for auxType in candidateTypes {
            guard let auxDict = CGImageSourceCopyAuxiliaryDataInfoAtIndex(source, 0, auxType) as? [CFString: Any],
                  let rawData = auxDict[kCGImageAuxiliaryDataInfoData] as? Data,
                  let desc = auxDict[kCGImageAuxiliaryDataInfoDataDescription] as? [CFString: Any],
                  let rawW = desc[kCGImagePropertyWidth] as? Int,
                  let rawH = desc[kCGImagePropertyHeight] as? Int,
                  let bytesPerRow = desc[kCGImagePropertyBytesPerRow] as? Int,
                  rawW > 0, rawH > 0, rawW <= maxDecodeSide, rawH <= maxDecodeSide,
                  bytesPerRow >= rawW else {
                continue
            }

            var metadata: CGImageMetadata? = nil
            if let rawMeta = auxDict[kCGImageAuxiliaryDataInfoMetadata] {
                let cfMeta = rawMeta as AnyObject
                if CFGetTypeID(cfMeta) == CGImageMetadataGetTypeID() {
                    metadata = (cfMeta as! CGImageMetadata)
                }
            }

            var auxColorSpace: CGColorSpace? = nil
            if let rawCS = auxDict[kCGImageAuxiliaryDataInfoColorSpace] {
                let cfCS = rawCS as AnyObject
                if CFGetTypeID(cfCS) == CGColorSpace.typeID {
                    auxColorSpace = (cfCS as! CGColorSpace)
                }
            }

            let pixelFormat = (desc[kCGImagePropertyPixelFormat] as? UInt32) ?? 0x4C303038 // 'L008'
            let swapsAxes = (5...8).contains(orientation)
            let outW = swapsAxes ? rawH : rawW
            let outH = swapsAxes ? rawW : rawH
            guard let provider = CGDataProvider(data: rawData as CFData) else { continue }

            // 1-channel gain maps: 'L008' (8-bit), 'L016' (16-bit), 'L00h' (16-bit float)
            let isGray16 = (pixelFormat == 0x4C303136) // 'L016'
            let isGrayHalf = (pixelFormat == 0x4C303068) // 'L00h'
            let isBGRA = (pixelFormat == 0x42475241) // 'BGRA'
            let isRGBA = (pixelFormat == 0x52474241) // 'RGBA'
            let isRGB24 = (pixelFormat == 0x32345247) // '24RG'

            if isBGRA || isRGBA || isRGB24 {
                let rgbCS = auxColorSpace ?? CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
                let bitsPerPixel = isRGB24 ? 24 : 32
                let minRow = rawW * (bitsPerPixel / 8)
                guard bytesPerRow >= minRow, rawData.count >= bytesPerRow * rawH else { continue }
                let srcBitmap: CGBitmapInfo
                if isBGRA {
                    srcBitmap = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
                } else if isRGBA {
                    srcBitmap = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrderDefault.rawValue)
                } else {
                    srcBitmap = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
                }
                guard let gmCG = unsafe CGImage(
                    width: rawW,
                    height: rawH,
                    bitsPerComponent: 8,
                    bitsPerPixel: bitsPerPixel,
                    bytesPerRow: bytesPerRow,
                    space: rgbCS,
                    bitmapInfo: srcBitmap,
                    provider: provider,
                    decode: nil,
                    shouldInterpolate: false,
                    intent: .defaultIntent
                ) else {
                    continue
                }
                var rgba = [Float](repeating: 0, count: outW * outH * 4)
                let dstBitmap = CGBitmapInfo(
                    rawValue: CGBitmapInfo.floatComponents.rawValue
                        | CGBitmapInfo.byteOrder32Little.rawValue
                        | CGImageAlphaInfo.noneSkipLast.rawValue
                )
                let ok: Bool = rgba.withUnsafeMutableBytes { buf in
                    guard let base = buf.baseAddress,
                          let ctx = unsafe CGContext(
                              data: base,
                              width: outW,
                              height: outH,
                              bitsPerComponent: 32,
                              bytesPerRow: outW * 4 * MemoryLayout<Float>.stride,
                              space: rgbCS,
                              bitmapInfo: dstBitmap.rawValue
                          ) else {
                        return false
                    }
                    ctx.interpolationQuality = .none
                    applyEXIFOrientationTransform(
                        orientation: orientation,
                        uprightWidth: CGFloat(outW),
                        uprightHeight: CGFloat(outH),
                        to: ctx
                    )
                    ctx.draw(gmCG, in: CGRect(x: 0, y: 0, width: rawW, height: rawH))
                    return true
                }
                if ok {
                    var plane3 = [Float](repeating: 0, count: outW * outH * 3)
                    for i in 0..<(outW * outH) {
                        plane3[i * 3 + 0] = min(max(rgba[i * 4 + 0], 0.0), 1.0)
                        plane3[i * 3 + 1] = min(max(rgba[i * 4 + 1], 0.0), 1.0)
                        plane3[i * 3 + 2] = min(max(rgba[i * 4 + 2], 0.0), 1.0)
                    }
                    return UpcelloGainMapData(
                        auxiliaryType: auxType,
                        width: outW,
                        height: outH,
                        channels: 3,
                        plane: plane3,
                        metadata: metadata,
                        colorSpace: auxColorSpace
                    )
                }
                continue
            }

            // Default grayscale path ('L008', 'L016', 'L00h')
            let grayCS = auxColorSpace ?? CGColorSpaceCreateDeviceGray()
            let bpc = (isGray16 || isGrayHalf) ? 16 : 8
            let minRow = rawW * (bpc / 8)
            guard bytesPerRow >= minRow, rawData.count >= bytesPerRow * rawH else { continue }
            var srcBitmapRaw = CGImageAlphaInfo.none.rawValue
            if isGrayHalf {
                srcBitmapRaw |= CGBitmapInfo.floatComponents.rawValue | CGBitmapInfo.byteOrder16Little.rawValue
            } else if isGray16 {
                srcBitmapRaw |= CGBitmapInfo.byteOrder16Little.rawValue
            }
            guard let gmCG = unsafe CGImage(
                width: rawW,
                height: rawH,
                bitsPerComponent: bpc,
                bitsPerPixel: bpc,
                bytesPerRow: bytesPerRow,
                space: grayCS,
                bitmapInfo: CGBitmapInfo(rawValue: srcBitmapRaw),
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
            ) else {
                continue
            }
            var plane = [Float](repeating: 0, count: outW * outH)
            let ok: Bool = plane.withUnsafeMutableBytes { buf in
                guard let base = buf.baseAddress,
                      let ctx = unsafe CGContext(
                          data: base,
                          width: outW,
                          height: outH,
                          bitsPerComponent: 32,
                          bytesPerRow: outW * MemoryLayout<Float>.stride,
                          space: grayCS,
                          bitmapInfo: CGBitmapInfo.floatComponents.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
                      ) else {
                    return false
                }
                ctx.interpolationQuality = .none
                applyEXIFOrientationTransform(
                    orientation: orientation,
                    uprightWidth: CGFloat(outW),
                    uprightHeight: CGFloat(outH),
                    to: ctx
                )
                ctx.draw(gmCG, in: CGRect(x: 0, y: 0, width: rawW, height: rawH))
                return true
            }
            if ok {
                return UpcelloGainMapData(
                    auxiliaryType: auxType,
                    width: outW,
                    height: outH,
                    channels: 1,
                    plane: plane,
                    metadata: metadata,
                    colorSpace: auxColorSpace
                )
            }
        }
        return nil
    }

    private static func buildAuxiliaryGainMapInfo(_ gm: UpcelloGainMapData) -> CFDictionary? {
        let pixelCount = gm.width * gm.height
        guard gm.width > 0, gm.height > 0, gm.plane.count == pixelCount * gm.channels else { return nil }

        let data: Data
        let bytesPerRow: Int
        let pixelFormat: UInt32

        if gm.channels == 3 {
            // 64-byte aligned BGRA buffer for ISO 21496-1 3-channel RGB gain maps
            bytesPerRow = (gm.width * 4 + 63) & ~63
            pixelFormat = 0x42475241 // 'BGRA'
            var raw = Data(count: bytesPerRow * gm.height)
            unsafe raw.withUnsafeMutableBytes { buf in
                guard let base = buf.baseAddress else { return }
                let dst = unsafe base.assumingMemoryBound(to: UInt8.self)
                for y in 0..<gm.height {
                    let rowDst = y * bytesPerRow
                    let rowSrc = y * gm.width
                    for x in 0..<gm.width {
                        let s = (rowSrc + x) * 3
                        let d = rowDst + x * 4
                        unsafe dst[d + 0] = UInt8(min(max((gm.plane[s + 2] * 255.0).rounded(), 0.0), 255.0)) // B
                        unsafe dst[d + 1] = UInt8(min(max((gm.plane[s + 1] * 255.0).rounded(), 0.0), 255.0)) // G
                        unsafe dst[d + 2] = UInt8(min(max((gm.plane[s + 0] * 255.0).rounded(), 0.0), 255.0)) // R
                        unsafe dst[d + 3] = 255
                    }
                }
            }
            data = raw
        } else {
            // 64-byte aligned 'L008' luminance gain map
            bytesPerRow = (gm.width + 63) & ~63
            pixelFormat = 0x4C303038 // 'L008'
            var raw = Data(count: bytesPerRow * gm.height)
            unsafe raw.withUnsafeMutableBytes { buf in
                guard let base = buf.baseAddress else { return }
                let dst = unsafe base.assumingMemoryBound(to: UInt8.self)
                for y in 0..<gm.height {
                    let rowDst = y * bytesPerRow
                    let rowSrc = y * gm.width
                    for x in 0..<gm.width {
                        unsafe dst[rowDst + x] = UInt8(min(max((gm.plane[rowSrc + x] * 255.0).rounded(), 0.0), 255.0))
                    }
                }
            }
            data = raw
        }

        let desc: [CFString: Any] = [
            kCGImagePropertyWidth: gm.width,
            kCGImagePropertyHeight: gm.height,
            kCGImagePropertyBytesPerRow: bytesPerRow,
            kCGImagePropertyPixelFormat: pixelFormat,
        ]
        var info: [CFString: Any] = [
            kCGImageAuxiliaryDataInfoData: data,
            kCGImageAuxiliaryDataInfoDataDescription: desc,
        ]
        if let md = gm.metadata {
            info[kCGImageAuxiliaryDataInfoMetadata] = md
        }
        if let cs = gm.colorSpace {
            info[kCGImageAuxiliaryDataInfoColorSpace] = cs
        }
        return info as CFDictionary
    }
}

public enum UpcelloImagePipeline {
    @discardableResult
    private static func checkThermalSafetyBeforeDispatch() async throws -> ThermalGuidance {
        let state = ProcessInfo.processInfo.thermalState
        let guidance = ThermalPolicy.guidance(
            level: ThermalLevel(systemState: state),
            isLowPowerModeEnabled: ProcessInfo.processInfo.isLowPowerModeEnabled
        )
        if guidance.shouldPauseAtTileBoundary {
            throw UpcelloImageIOError.thermalPauseRequired
        }
        if guidance.interCommandBufferCooldownMs > 0 {
            try await Task.sleep(for: .milliseconds(guidance.interCommandBufferCooldownMs))
        }
        return guidance
    }

    /// Builds a per-tile boundary callback handling atomic disk checkpointing (synchronously or via
    /// an optional `AsyncCheckpointWriter`), adaptive EMA `.serious` thermal pacing, and `.critical`
    /// thermal auto-pause at tile boundaries.
    public static func makeTileBoundaryHandler(
        checkpointStore: UpcelloTileCheckpointStore?,
        initialManifest: TileCheckpointManifest?,
        shouldCancel: @escaping @Sendable () -> Bool,
        thermalLevelProvider: @escaping @Sendable () -> ThermalLevel = { ThermalLevel(systemState: ProcessInfo.processInfo.thermalState) },
        lowPowerProvider: @escaping @Sendable () -> Bool = { ProcessInfo.processInfo.isLowPowerModeEnabled },
        onThermalBanner: (@Sendable (String?) -> Void)? = nil,
        onCommandBufferOverlapChanged: (@Sendable (Bool) -> Void)? = nil,
        onCheckpointSaved: (@Sendable (TileCheckpointManifest) -> Void)? = nil,
        asyncWriter: AsyncCheckpointWriter? = nil
    ) -> @Sendable (TileBoundarySnapshot) -> TileBoundaryAction {
        let manifestLock = OSAllocatedUnfairLock<TileCheckpointManifest?>(initialState: initialManifest)
        let governorLock = OSAllocatedUnfairLock<AdaptiveThermalGovernor>(initialState: AdaptiveThermalGovernor())
        return { snap in
            let guidance = governorLock.withLock { gov in
                gov.evaluate(
                    level: thermalLevelProvider(),
                    isLowPowerModeEnabled: lowPowerProvider(),
                    tileDurationMs: snap.tileGpuMilliseconds
                )
            }
            onThermalBanner?(guidance.userBannerText)
            onCommandBufferOverlapChanged?(guidance.allowCommandBufferOverlap)

            let cancelled = shouldCancel()
            let shouldPauseThermal = guidance.shouldPauseAtTileBoundary && (snap.completedTiles < snap.totalTiles)

            if let store = checkpointStore, snap.totalTiles > 1 {
                let updated: TileCheckpointManifest? = manifestLock.withLock { m in
                    guard var cur = m else { return nil }
                    cur.completedTiles = snap.completedTiles
                    cur.emittedRows = snap.emittedRows
                    cur.ringBufferBytes = UInt64(snap.ringBufferData?.count ?? 0)
                    cur.accumulatedTileGpuMilliseconds += snap.tileGpuMilliseconds
                    cur.pauseReason = shouldPauseThermal ? "thermal_critical" : (cancelled ? "interrupted" : nil)
                    cur.updatedAt = Date()
                    m = cur
                    return cur
                }
                if let updated, snap.completedTiles < snap.totalTiles {
                    if let writer = asyncWriter {
                        if cancelled || shouldPauseThermal {
                            if let saved = try? writer.writeBoundarySync(
                                manifest: updated,
                                newlyEmittedStartRow: snap.newlyEmittedStartRow,
                                newlyEmittedRowCount: snap.newlyEmittedRowCount,
                                newlyEmittedRGBData: snap.newlyEmittedRGBData,
                                ringBufferData: snap.ringBufferData
                            ) {
                                manifestLock.withLock { $0?.activeRingFilename = saved.activeRingFilename }
                                onCheckpointSaved?(saved)
                            }
                        } else {
                            writer.enqueueBoundaryWrite(
                                manifest: updated,
                                newlyEmittedStartRow: snap.newlyEmittedStartRow,
                                newlyEmittedRowCount: snap.newlyEmittedRowCount,
                                newlyEmittedRGBData: snap.newlyEmittedRGBData,
                                ringBufferData: snap.ringBufferData
                            ) { result in
                                if case .success(let saved) = result {
                                    manifestLock.withLock { $0?.activeRingFilename = saved.activeRingFilename }
                                    onCheckpointSaved?(saved)
                                }
                            }
                        }
                    } else if let saved = try? store.saveBoundaryReturningManifest(
                        manifest: updated,
                        newlyEmittedStartRow: snap.newlyEmittedStartRow,
                        newlyEmittedRowCount: snap.newlyEmittedRowCount,
                        newlyEmittedRGBData: snap.newlyEmittedRGBData,
                        ringBufferData: snap.ringBufferData
                    ) {
                        manifestLock.withLock { $0?.activeRingFilename = saved.activeRingFilename }
                        onCheckpointSaved?(saved)
                    }
                }
            }

            if cancelled {
                return .cancel
            }
            if shouldPauseThermal {
                return .pauseThermal
            }
            if guidance.interCommandBufferCooldownMs > 0 && snap.completedTiles < snap.totalTiles {
                // Sleep in 20 ms slices so cancellation stays responsive during thermal pacing
                var remainingMs = guidance.interCommandBufferCooldownMs
                while remainingMs > 0 {
                    if shouldCancel() { return .cancel }
                    let slice = min(20, remainingMs)
                    Thread.sleep(forTimeInterval: Double(slice) / 1000.0)
                    remainingMs -= slice
                }
            }
            return .continueRunning
        }
    }

    /// Builds a zero-copy per-tile boundary callback handling active-band atomic disk checkpointing
    /// directly from unified-memory `bufRing` and finalized `outRGB` rows (avoiding intermediate
    /// `+64..128 MiB` `Data(bytes:)` heap copies), optional overlapped row-streaming export sink
    /// (`onNewlyEmittedRows`), adaptive EMA `.serious` thermal pacing, and `.critical` thermal auto-pause.
    ///
    /// Callers supplying an `asyncWriter` MUST pair this callback with
    /// `beforeRingAccumulate: { asyncWriter.drainSync() }` on `UpcelloInferenceEngine` so all in-flight
    /// reads from `bufRing` and `outRGB` drain before tile `N+1` mutates the ring or the buffers exit scope.
    @unsafe
    public static func makeTileBoundaryRawHandler(
        checkpointStore: UpcelloTileCheckpointStore?,
        initialManifest: TileCheckpointManifest?,
        shouldCancel: @escaping @Sendable () -> Bool,
        thermalLevelProvider: @escaping @Sendable () -> ThermalLevel = { ThermalLevel(systemState: ProcessInfo.processInfo.thermalState) },
        lowPowerProvider: @escaping @Sendable () -> Bool = { ProcessInfo.processInfo.isLowPowerModeEnabled },
        onThermalBanner: (@Sendable (String?) -> Void)? = nil,
        onCommandBufferOverlapChanged: (@Sendable (Bool) -> Void)? = nil,
        onCheckpointSaved: (@Sendable (TileCheckpointManifest) -> Void)? = nil,
        asyncWriter: AsyncCheckpointWriter? = nil,
        onNewlyEmittedRows: (@Sendable (Int, Int, UnsafeRawBufferPointer) -> Bool)? = nil
    ) -> @Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction {
        let manifestLock = OSAllocatedUnfairLock<TileCheckpointManifest?>(initialState: initialManifest)
        let governorLock = OSAllocatedUnfairLock<AdaptiveThermalGovernor>(initialState: AdaptiveThermalGovernor())
        return { snap in
            let completedTiles = unsafe snap.completedTiles
            let totalTiles = unsafe snap.totalTiles
            let emittedRows = unsafe snap.emittedRows
            let newlyEmittedStartRow = unsafe snap.newlyEmittedStartRow
            let newlyEmittedRowCount = unsafe snap.newlyEmittedRowCount
            let activeRingRowStart = unsafe snap.activeRingRowStart
            let activeRingRowCount = unsafe snap.activeRingRowCount
            let tileGpuMilliseconds = unsafe snap.tileGpuMilliseconds
            let ringBytesCount = UInt64((unsafe snap.ringBufferBytes)?.count ?? 0)

            let guidance = governorLock.withLock { gov in
                gov.evaluate(
                    level: thermalLevelProvider(),
                    isLowPowerModeEnabled: lowPowerProvider(),
                    tileDurationMs: tileGpuMilliseconds
                )
            }
            onThermalBanner?(guidance.userBannerText)
            onCommandBufferOverlapChanged?(guidance.allowCommandBufferOverlap)

            let cancelled = shouldCancel()
            let shouldPauseThermal = guidance.shouldPauseAtTileBoundary && (completedTiles < totalTiles)

            if let store = checkpointStore, totalTiles > 1 {
                let updated: TileCheckpointManifest? = manifestLock.withLock { m in
                    guard var cur = m else { return nil }
                    cur.completedTiles = completedTiles
                    cur.emittedRows = emittedRows
                    cur.ringBufferBytes = ringBytesCount
                    cur.accumulatedTileGpuMilliseconds += tileGpuMilliseconds
                    cur.pauseReason = shouldPauseThermal ? "thermal_critical" : (cancelled ? "interrupted" : nil)
                    cur.updatedAt = Date()
                    m = cur
                    return cur
                }
                if let updated, completedTiles < totalTiles {
                    if let writer = asyncWriter {
                        if cancelled || shouldPauseThermal {
                            if let saved = try? unsafe writer.writeBoundarySync(
                                manifest: updated,
                                newlyEmittedStartRow: newlyEmittedStartRow,
                                newlyEmittedRowCount: newlyEmittedRowCount,
                                newlyEmittedRGB: snap.newlyEmittedRGBBytes,
                                fullRingBuffer: snap.ringBufferBytes,
                                activeRingRowStart: activeRingRowStart,
                                activeRingRowCount: activeRingRowCount
                            ) {
                                manifestLock.withLock { $0?.activeRingFilename = saved.activeRingFilename }
                                onCheckpointSaved?(saved)
                            }
                        } else {
                            unsafe writer.enqueueBoundaryWrite(
                                manifest: updated,
                                newlyEmittedStartRow: newlyEmittedStartRow,
                                newlyEmittedRowCount: newlyEmittedRowCount,
                                newlyEmittedRGB: snap.newlyEmittedRGBBytes,
                                fullRingBuffer: snap.ringBufferBytes,
                                activeRingRowStart: activeRingRowStart,
                                activeRingRowCount: activeRingRowCount
                            ) { result in
                                if case .success(let saved) = result {
                                    manifestLock.withLock { $0?.activeRingFilename = saved.activeRingFilename }
                                    onCheckpointSaved?(saved)
                                }
                            }
                        }
                    } else if let saved = try? unsafe store.saveBoundaryRaw(
                        manifest: updated,
                        newlyEmittedStartRow: newlyEmittedStartRow,
                        newlyEmittedRowCount: newlyEmittedRowCount,
                        newlyEmittedRGB: snap.newlyEmittedRGBBytes,
                        fullRingBuffer: snap.ringBufferBytes,
                        activeRingRowStart: activeRingRowStart,
                        activeRingRowCount: activeRingRowCount
                    ) {
                        manifestLock.withLock { $0?.activeRingFilename = saved.activeRingFilename }
                        onCheckpointSaved?(saved)
                    }
                }
            }

            if !cancelled && !shouldPauseThermal,
               let rowSink = unsafe onNewlyEmittedRows,
               newlyEmittedRowCount > 0,
               let rgbBytes = unsafe snap.newlyEmittedRGBBytes {
                let keepGoing = unsafe rowSink(newlyEmittedStartRow, newlyEmittedRowCount, rgbBytes)
                if !keepGoing {
                    return .cancel
                }
            }

            if cancelled {
                return .cancel
            }
            if shouldPauseThermal {
                return .pauseThermal
            }
            if guidance.interCommandBufferCooldownMs > 0 && completedTiles < totalTiles {
                // Sleep in 20 ms slices so cancellation stays responsive during thermal pacing
                var remainingMs = guidance.interCommandBufferCooldownMs
                while remainingMs > 0 {
                    if shouldCancel() { return .cancel }
                    let slice = min(20, remainingMs)
                    Thread.sleep(forTimeInterval: Double(slice) / 1000.0)
                    remainingMs -= slice
                }
            }
            return .continueRunning
        }
    }

    /// Output of Stage 2 (GPU inference + optional overlapped row-streaming PNG) handed off to
    /// Stage 3 (background file export) in `BatchQueueCoordinator`'s 3-stage pipeline.
    public struct BatchGPUResult: Sendable {
        public let inputURL: URL
        public let outputURL: URL
        public let format: UpcelloImageFormat
        public let bitDepth: Int
        public let sourceMeta: UpcelloSourceMetadata
        public let plan: TileGridPlan
        public let scale: UpscaleFactor
        public let creativity: CreativityLevel
        public let metadataPolicy: MetadataExportPolicy
        public let loadStats: EngineLoadStats
        public let outputWidth: Int
        public let outputHeight: Int
        public let tileRows: Int
        public let tileColumns: Int
        public let totalTiles: Int
        public let vaeEncGpuMilliseconds: Double
        public let ditGpuMilliseconds: Double
        public let vaeDecGpuMilliseconds: Double
        public let tilingGpuMilliseconds: Double
        public let totalGpuMilliseconds: Double
        public let heapSizeBytes: UInt64
        public let ringBufferBytes: UInt64
        public let itemWallStart: Double
        internal let rgbHWC: [Float]?
        internal let outputAlpha: [Float]?
        internal let outputGainMap: UpcelloGainMapData?
        internal let streamingPNG: StreamingPNGEncoder?
        internal let streamingHadAlpha: Bool

        /// Cancels any uncommitted streaming PNG temporary file if the batch is aborted before Stage 3 runs.
        public func cancelPendingExport() {
            streamingPNG?.cancel()
        }
    }

    /// Selects the zero-allocation GPU row-streaming format for direct PNG exports (`R5`),
    /// eliminating the full-frame `outRGB: [Float]` allocation (`-192 MiB` at 4K / `-768 MiB` at 8K)
    /// and offloading quantization to GPU `tiling_finalize_rows_to_rgba8/16` when no color-space rewrite
    /// or multi-tile FP32 disk checkpointing is needed.
    public static func directStreamingPNGPixelFormat(
        format: UpcelloImageFormat,
        bitDepth: Int,
        hasAlpha: Bool,
        needsColorConversion: Bool,
        usesTileCheckpoint: Bool
    ) -> StreamPixelFormat? {
        guard format == .png, !usesTileCheckpoint else { return nil }
        if needsColorConversion {
            return hasAlpha ? nil : .rgbF32
        }
        let is16Bit = (bitDepth >= 16)
        switch (is16Bit, hasAlpha) {
        case (false, false): return .rgb8
        case (false, true):  return .rgba8
        case (true, false):  return .rgb16BE
        case (true, true):   return .rgba16BE
        }
    }

    @unsafe
    private static func submitStreamingFP32Band(
        _ rgbBytes: UnsafeRawBufferPointer,
        rowCount: Int,
        outputWidth: Int,
        encoder: StreamingPNGEncoder,
        needsColorConversion: Bool,
        sourceMeta: UpcelloSourceMetadata
    ) throws {
        guard rowCount > 0 else { return }
        if needsColorConversion {
            let expectedFloats = rowCount * outputWidth * 3
            let expectedBytes = expectedFloats * MemoryLayout<Float>.stride
            let actualBytes = rgbBytes.count
            guard actualBytes >= expectedBytes, let srcBase = rgbBytes.baseAddress else {
                throw ParallelPNGError.invalidBufferSize(expected: expectedBytes, actual: actualBytes)
            }
            var bandFloats = [Float](repeating: 0, count: expectedFloats)
            bandFloats.withUnsafeMutableBytes { dst in
                if let dstBase = dst.baseAddress {
                    unsafe memcpy(dstBase, srcBase, expectedBytes)
                }
            }
            let srcCS = sourceMeta.resolvedColorSpace()
            let srgbCS = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
            let converted = UpcelloImageIO.convertRGBColorSpace(
                rgbHWC: bandFloats,
                width: outputWidth,
                height: rowCount,
                from: srcCS,
                to: srgbCS
            ) ?? bandFloats
            try encoder.submitFP32Band(rgbHWC: converted, alphaPlane: nil, rowCount: rowCount)
        } else {
            try unsafe encoder.submitFP32Band(rgbBytes: rgbBytes, alphaBytes: nil, rowCount: rowCount)
        }
    }

    /// Executes GPU super-resolution on a pre-decoded image, overlapping row-streaming PNG deflate
    /// across tile rows for opaque PNG outputs and returning a lightweight `BatchGPUResult` ready
    /// for Stage 3 background export (`finishBatchExport`).
    public static func upscaleDecodedForBatch(
        decoded: UpcelloDecodedImage,
        inputURL: URL,
        outputURL: URL,
        modelURL: URL,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        requestedBitDepth: Int? = nil,
        requestedFormat: UpcelloImageFormat? = nil,
        metadataPolicy: MetadataExportPolicy = .default,
        forceStrip512MiB: Bool = false,
        checkpointStore: UpcelloTileCheckpointStore? = nil,
        resumeManifest: TileCheckpointManifest? = nil,
        modelTierID: String = "kandinsky-sr2-studio",
        engine: UpcelloInferenceEngine = .shared,
        itemWallStart: Double = CFAbsoluteTimeGetCurrent(),
        onThermalBanner: (@Sendable (String?) -> Void)? = nil,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil,
        checkpointWriter: AsyncCheckpointWriter? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) async throws -> BatchGPUResult {
        let initialThermal = try await checkThermalSafetyBeforeDispatch()
        await engine.setCommandBufferOverlapEnabled(initialThermal.allowCommandBufferOverlap)

        let sourceMeta = decoded.metadata
        let plan = TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: scale.rawValue
        )
        let jobID = resumeManifest?.jobID ?? UUID()
        let format = requestedFormat ?? UpcelloImageFormat.infer(from: outputURL)
        let bitDepth = requestedBitDepth ?? ((format == .png || format == .tiff) ? sourceMeta.originalBitDepth : 8)
        let effectiveCancel: @Sendable () -> Bool = {
            Task.isCancelled || (shouldCancel?() ?? false)
        }

        let resumeState: TileResumeState?
        if let resumeManifest, let store = checkpointStore {
            resumeState = try store.loadResumeState(for: resumeManifest)
        } else {
            resumeState = nil
        }

        let manifest: TileCheckpointManifest? = (checkpointStore != nil && plan.totalTiles > 1)
            ? (resumeManifest ?? TileCheckpointManifest(
                jobID: jobID,
                inputPath: inputURL.path,
                inputFilename: inputURL.lastPathComponent,
                outputPath: outputURL.path,
                modelTierID: modelTierID,
                scale: scale.rawValue,
                creativity: creativity.rawValue,
                inputWidth: decoded.width,
                inputHeight: decoded.height,
                workingWidth: plan.workingInputSize.width,
                workingHeight: plan.workingInputSize.height,
                outputWidth: plan.outputSize.width,
                outputHeight: plan.outputSize.height,
                tileRows: plan.rows,
                tileColumns: plan.columns,
                totalTiles: plan.totalTiles,
                exportFormat: format.rawValue,
                exportBitDepth: bitDepth,
                stripGPS: metadataPolicy.stripGPS,
                useSRGBReference: metadataPolicy.colorManagement == .sRGBReference,
                includeIPTCDigitalSourceType: metadataPolicy.includeIPTCDigitalSourceType
            ))
            : nil

        let hasAlpha = (decoded.alphaPlane != nil)
        let needsColorConversion = UpcelloImageIO.needsColorSpaceConversion(metadata: sourceMeta, metadataPolicy: metadataPolicy)
        let usesTileCheckpoint = (manifest != nil || resumeState != nil)
        let directStreamFormat = directStreamingPNGPixelFormat(
            format: format,
            bitDepth: bitDepth,
            hasAlpha: hasAlpha,
            needsColorConversion: needsColorConversion,
            usesTileCheckpoint: usesTileCheckpoint
        )
        // Overlap row-streaming PNG deflate directly with tile-row GPU execution:
        // - Direct PNG path (`directStreamFormat != nil`): zero full-frame `outRGB: [Float]` allocation
        //   (`-192 MiB` at 4K / `-768 MiB` at 8K) via GPU packed `RGB8`/`RGBA8`/`RGB16BE`/`RGBA16BE`
        //   or strip-wise FP32 sRGB conversion.
        // - Resumable multi-tile checkpoint PNG path (`format == .png && !hasAlpha`): streams FP32
        //   bands while preserving FP32 `output.f32` disk checkpointing for exact thermal resume.
        let useStreamingPNG = (directStreamFormat != nil) || (format == .png && !hasAlpha)
        let streamingEncoder: StreamingPNGEncoder?
        if useStreamingPNG {
            streamingEncoder = try UpcelloImageIO.makeStreamingPNGEncoder(
                width: plan.outputSize.width,
                height: plan.outputSize.height,
                hasAlpha: (directStreamFormat != nil) ? hasAlpha : false,
                bitDepth: bitDepth,
                metadata: sourceMeta,
                metadataPolicy: metadataPolicy,
                to: outputURL
            )
        } else {
            streamingEncoder = nil
        }

        let streamErrorLock = OSAllocatedUnfairLock<Error?>(initialState: nil)
        do {
            let outWidth = plan.outputSize.width

            if let directFmt = directStreamFormat, let encoder = streamingEncoder {
                let boundaryHandler = unsafe makeTileBoundaryRawHandler(
                    checkpointStore: nil,
                    initialManifest: nil,
                    shouldCancel: effectiveCancel,
                    onThermalBanner: onThermalBanner,
                    onCommandBufferOverlapChanged: { engine.applyLiveCommandBufferOverlap($0) }
                )
                let streamTurn: (loadStats: EngineLoadStats, upscaled: StreamingImageUpscaleOutput, hadAlpha: Bool)
                do {
                    streamTurn = try await unsafe engine.runCompleteStreamingUpscaleTurn(
                        modelURL: modelURL,
                        srcRGBHWC: decoded.rgbHWC,
                        srcWidth: decoded.width,
                        srcHeight: decoded.height,
                        workingWidth: plan.workingInputSize.width,
                        workingHeight: plan.workingInputSize.height,
                        wasDownscaledForOutputCap: plan.wasDownscaledForOutputCap,
                        alphaPlane: decoded.alphaPlane,
                        scale: scale,
                        creativity: creativity,
                        forceStrip512MiB: forceStrip512MiB,
                        pixelFormat: directFmt,
                        premultiplyAlpha: false,
                        onTileProgress: onTileProgress,
                        onTileBoundaryRaw: boundaryHandler,
                        shouldCancel: effectiveCancel,
                        onBand: { _, rowCount, _, _, bandBytes in
                            do {
                                if directFmt.isPackedGPU {
                                    try unsafe encoder.submitPreQuantizedBand(bandBytes, rowCount: rowCount)
                                } else {
                                    try unsafe submitStreamingFP32Band(
                                        bandBytes,
                                        rowCount: rowCount,
                                        outputWidth: outWidth,
                                        encoder: encoder,
                                        needsColorConversion: needsColorConversion,
                                        sourceMeta: sourceMeta
                                    )
                                }
                                return true
                            } catch {
                                streamErrorLock.withLock { if $0 == nil { $0 = error } }
                                return false
                            }
                        }
                    )
                } catch UpcelloEngineError.pausedForThermal(let done, let total) {
                    throw UpcelloImageIOError.thermalPaused(checkpointID: nil, completedTiles: done, totalTiles: total)
                } catch {
                    if let streamErr = streamErrorLock.withLock({ $0 }) {
                        throw streamErr
                    }
                    throw error
                }
                if let streamErr = streamErrorLock.withLock({ $0 }) {
                    throw streamErr
                }

                return BatchGPUResult(
                    inputURL: inputURL,
                    outputURL: outputURL,
                    format: format,
                    bitDepth: bitDepth,
                    sourceMeta: sourceMeta,
                    plan: plan,
                    scale: scale,
                    creativity: creativity,
                    metadataPolicy: metadataPolicy,
                    loadStats: streamTurn.loadStats,
                    outputWidth: streamTurn.upscaled.outputWidth,
                    outputHeight: streamTurn.upscaled.outputHeight,
                    tileRows: streamTurn.upscaled.tileRows,
                    tileColumns: streamTurn.upscaled.tileColumns,
                    totalTiles: streamTurn.upscaled.totalTiles,
                    vaeEncGpuMilliseconds: streamTurn.upscaled.vaeEncGpuMilliseconds,
                    ditGpuMilliseconds: streamTurn.upscaled.ditGpuMilliseconds,
                    vaeDecGpuMilliseconds: streamTurn.upscaled.vaeDecGpuMilliseconds,
                    tilingGpuMilliseconds: streamTurn.upscaled.tilingGpuMilliseconds,
                    totalGpuMilliseconds: streamTurn.upscaled.totalGpuMilliseconds,
                    heapSizeBytes: streamTurn.upscaled.heapSizeBytes,
                    ringBufferBytes: streamTurn.upscaled.ringBufferBytes,
                    itemWallStart: itemWallStart,
                    rgbHWC: nil,
                    outputAlpha: nil,
                    outputGainMap: nil,
                    streamingPNG: encoder,
                    streamingHadAlpha: streamTurn.hadAlpha
                )
            }

            // If resuming a checkpointed multi-tile PNG, seed already-emitted rows into the streaming encoder first.
            if let encoder = streamingEncoder, let rs = resumeState, rs.emittedRows > 0 {
                let clampedRows = min(rs.emittedRows, plan.outputSize.height)
                let expectedBytes = clampedRows * plan.outputSize.width * 3 * MemoryLayout<Float>.stride
                guard rs.emittedRGBData.count >= expectedBytes else {
                    throw UpcelloEngineError.invalidInputShape("Checkpoint output row data truncated for streaming PNG resume.")
                }
                try unsafe rs.emittedRGBData.withUnsafeBytes { raw in
                    let slice = unsafe UnsafeRawBufferPointer(rebasing: raw.prefix(expectedBytes))
                    try unsafe submitStreamingFP32Band(
                        slice,
                        rowCount: clampedRows,
                        outputWidth: plan.outputSize.width,
                        encoder: encoder,
                        needsColorConversion: needsColorConversion,
                        sourceMeta: sourceMeta
                    )
                }
            }

            let effectiveWriter: AsyncCheckpointWriter? = checkpointWriter
                ?? checkpointStore.flatMap { store in
                    manifest != nil ? AsyncCheckpointWriter(store: store) : nil
                }
            let drainBeforeRing: (@Sendable () -> Void)? = if let writer = effectiveWriter {
                { _ = writer.drainSync() }
            } else {
                nil
            }

            let boundaryHandler: @Sendable (TileBoundaryRawSnapshot) -> TileBoundaryAction = if let encoder = streamingEncoder {
                unsafe makeTileBoundaryRawHandler(
                    checkpointStore: checkpointStore,
                    initialManifest: manifest,
                    shouldCancel: effectiveCancel,
                    onThermalBanner: onThermalBanner,
                    onCommandBufferOverlapChanged: { engine.applyLiveCommandBufferOverlap($0) },
                    asyncWriter: effectiveWriter,
                    onNewlyEmittedRows: { _, rowCount, rgbBytes in
                        do {
                            try unsafe submitStreamingFP32Band(
                                rgbBytes,
                                rowCount: rowCount,
                                outputWidth: outWidth,
                                encoder: encoder,
                                needsColorConversion: needsColorConversion,
                                sourceMeta: sourceMeta
                            )
                            return true
                        } catch {
                            streamErrorLock.withLock { if $0 == nil { $0 = error } }
                            return false
                        }
                    }
                )
            } else {
                unsafe makeTileBoundaryRawHandler(
                    checkpointStore: checkpointStore,
                    initialManifest: manifest,
                    shouldCancel: effectiveCancel,
                    onThermalBanner: onThermalBanner,
                    onCommandBufferOverlapChanged: { engine.applyLiveCommandBufferOverlap($0) },
                    asyncWriter: effectiveWriter
                )
            }

            let gm = decoded.gainMap
            let rawTurn: (loadStats: EngineLoadStats, upscaled: ImageUpscaleOutput, outputAlpha: [Float]?, outputGainMap: (plane: [Float], width: Int, height: Int)?)
            do {
                rawTurn = try await unsafe engine.runCompleteUpscaleTurn(
                    modelURL: modelURL,
                    srcRGBHWC: decoded.rgbHWC,
                    srcWidth: decoded.width,
                    srcHeight: decoded.height,
                    workingWidth: plan.workingInputSize.width,
                    workingHeight: plan.workingInputSize.height,
                    wasDownscaledForOutputCap: plan.wasDownscaledForOutputCap,
                    alphaPlane: decoded.alphaPlane,
                    gainMapPlane: gm?.plane,
                    gainMapWidth: gm?.width ?? 0,
                    gainMapHeight: gm?.height ?? 0,
                    gainMapChannels: gm?.channels ?? 0,
                    scale: scale,
                    creativity: creativity,
                    forceStrip512MiB: forceStrip512MiB,
                    resumeState: resumeState,
                    onTileProgress: onTileProgress,
                    onTileBoundaryRaw: boundaryHandler,
                    beforeRingAccumulate: drainBeforeRing,
                    shouldCancel: effectiveCancel
                )
            } catch UpcelloEngineError.pausedForThermal(let done, let total) {
                if let effectiveWriter { _ = await effectiveWriter.drain() }
                throw UpcelloImageIOError.thermalPaused(checkpointID: manifest?.jobID, completedTiles: done, totalTiles: total)
            } catch {
                if let effectiveWriter { _ = await effectiveWriter.drain() }
                if let streamErr = streamErrorLock.withLock({ $0 }) {
                    throw streamErr
                }
                throw error
            }
            if let effectiveWriter { _ = await effectiveWriter.drain() }
            if let streamErr = streamErrorLock.withLock({ $0 }) {
                throw streamErr
            }

            let outGM: UpcelloGainMapData?
            if let gm, let resized = rawTurn.outputGainMap {
                outGM = UpcelloGainMapData(
                    auxiliaryType: gm.auxiliaryType,
                    width: resized.width,
                    height: resized.height,
                    channels: gm.channels,
                    plane: resized.plane,
                    metadata: gm.metadata,
                    colorSpace: gm.colorSpace
                )
            } else {
                outGM = nil
            }

            // When rows were already streamed into `streamingEncoder`, drop the FP32 output array immediately!
            let retainedRGB: [Float]? = (streamingEncoder != nil) ? nil : rawTurn.upscaled.rgbHWC
            return BatchGPUResult(
                inputURL: inputURL,
                outputURL: outputURL,
                format: format,
                bitDepth: bitDepth,
                sourceMeta: sourceMeta,
                plan: plan,
                scale: scale,
                creativity: creativity,
                metadataPolicy: metadataPolicy,
                loadStats: rawTurn.loadStats,
                outputWidth: rawTurn.upscaled.outputWidth,
                outputHeight: rawTurn.upscaled.outputHeight,
                tileRows: rawTurn.upscaled.tileRows,
                tileColumns: rawTurn.upscaled.tileColumns,
                totalTiles: rawTurn.upscaled.totalTiles,
                vaeEncGpuMilliseconds: rawTurn.upscaled.vaeEncGpuMilliseconds,
                ditGpuMilliseconds: rawTurn.upscaled.ditGpuMilliseconds,
                vaeDecGpuMilliseconds: rawTurn.upscaled.vaeDecGpuMilliseconds,
                tilingGpuMilliseconds: rawTurn.upscaled.tilingGpuMilliseconds,
                totalGpuMilliseconds: rawTurn.upscaled.totalGpuMilliseconds,
                heapSizeBytes: rawTurn.upscaled.heapSizeBytes,
                ringBufferBytes: rawTurn.upscaled.ringBufferBytes,
                itemWallStart: itemWallStart,
                rgbHWC: retainedRGB,
                outputAlpha: rawTurn.outputAlpha,
                outputGainMap: outGM,
                streamingPNG: streamingEncoder,
                streamingHadAlpha: false
            )
        } catch {
            streamingEncoder?.cancel()
            throw error
        }
    }

    /// Completes Stage 3 file export for a `BatchGPUResult` (finishing overlapped `StreamingPNGEncoder`
    /// or encoding HEIC/JPEG/TIFF/alpha-PNG on a background CPU thread).
    public static func finishBatchExport(_ result: BatchGPUResult) throws -> UpcelloFileUpscaleSummary {
        if let encoder = result.streamingPNG {
            try encoder.finish()
        } else {
            guard let rgb = result.rgbHWC else {
                throw UpcelloImageIOError.encodeImageCreationFailed
            }
            try UpcelloImageIO.encode(
                rgbHWC: rgb,
                width: result.outputWidth,
                height: result.outputHeight,
                alphaPlane: result.outputAlpha,
                metadata: result.sourceMeta,
                to: result.outputURL,
                format: result.format,
                bitDepth: result.bitDepth,
                upscaledGainMap: result.outputGainMap,
                metadataPolicy: result.metadataPolicy
            )
        }

        let wallMs = (CFAbsoluteTimeGetCurrent() - result.itemWallStart) * 1000.0
        let preservedGM = (result.outputGainMap != nil) && (result.format == .heic || result.format == .jpeg)
        return UpcelloFileUpscaleSummary(
            inputPath: result.inputURL.path,
            outputPath: result.outputURL.path,
            format: result.format.rawValue,
            bitDepth: result.bitDepth,
            inputWidth: result.sourceMeta.width,
            inputHeight: result.sourceMeta.height,
            workingWidth: result.plan.workingInputSize.width,
            workingHeight: result.plan.workingInputSize.height,
            outputWidth: result.outputWidth,
            outputHeight: result.outputHeight,
            scale: result.scale.rawValue,
            creativity: result.creativity.rawValue,
            creativityLabel: result.creativity.semanticLabel,
            wasDownscaledForOutputCap: result.plan.wasDownscaledForOutputCap,
            preservedICCProfile: result.sourceMeta.colorSpaceICCData != nil,
            preservedAlpha: (result.outputAlpha != nil || result.streamingHadAlpha) && (result.format == .png || result.format == .tiff || result.format == .heic),
            preservedGainMap: preservedGM,
            tierID: result.loadStats.tierID,
            heapMiB: result.heapSizeBytes / (1024 * 1024),
            ringBufferMiB: Double(result.ringBufferBytes) / (1024.0 * 1024.0),
            psoArchiveHit: result.loadStats.psoArchiveHit,
            psoCompileMilliseconds: result.loadStats.psoCompileMilliseconds,
            tileRows: result.tileRows,
            tileColumns: result.tileColumns,
            totalTiles: result.totalTiles,
            vaeEncGpuMilliseconds: result.vaeEncGpuMilliseconds,
            ditGpuMilliseconds: result.ditGpuMilliseconds,
            vaeDecGpuMilliseconds: result.vaeDecGpuMilliseconds,
            tilingGpuMilliseconds: result.tilingGpuMilliseconds,
            totalGpuMilliseconds: result.totalGpuMilliseconds,
            totalWallMilliseconds: wallMs
        )
    }

    public static func upscaleFile(
        inputURL: URL,
        outputURL: URL,
        modelURL: URL,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        requestedBitDepth: Int? = nil,
        requestedFormat: UpcelloImageFormat? = nil,
        metadataPolicy: MetadataExportPolicy = .default,
        forceStrip512MiB: Bool = false,
        checkpointStore: UpcelloTileCheckpointStore? = nil,
        resumeManifest: TileCheckpointManifest? = nil,
        modelTierID: String = "kandinsky-sr2-studio",
        engine: UpcelloInferenceEngine = .shared,
        onThermalBanner: (@Sendable (String?) -> Void)? = nil,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil,
        checkpointWriter: AsyncCheckpointWriter? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) async throws -> UpcelloFileUpscaleSummary {
        let wallStart = CFAbsoluteTimeGetCurrent()
        let jobID = resumeManifest?.jobID ?? UUID()

        // Decode inside an inner scope so `decoded.rgbHWC` is freed BEFORE finalizing 8K export!
        let gpuResult: BatchGPUResult
        do {
            let decoded = try UpcelloImageIO.decode(url: inputURL, colorManagement: metadataPolicy.colorManagement)
            gpuResult = try await upscaleDecodedForBatch(
                decoded: decoded,
                inputURL: inputURL,
                outputURL: outputURL,
                modelURL: modelURL,
                scale: scale,
                creativity: creativity,
                requestedBitDepth: requestedBitDepth,
                requestedFormat: requestedFormat,
                metadataPolicy: metadataPolicy,
                forceStrip512MiB: forceStrip512MiB,
                checkpointStore: checkpointStore,
                resumeManifest: resumeManifest,
                modelTierID: modelTierID,
                engine: engine,
                itemWallStart: wallStart,
                onThermalBanner: onThermalBanner,
                onTileProgress: onTileProgress,
                checkpointWriter: checkpointWriter,
                shouldCancel: shouldCancel
            )
        }

        do {
            try Task.checkCancellation()
            let summary = try finishBatchExport(gpuResult)
            checkpointStore?.removeCheckpoint(jobID: jobID)
            return summary
        } catch {
            gpuResult.cancelPendingExport()
            throw error
        }
    }

    /// Runs a single-tile (`1024 × 1024` output) instant preview crop centered at `(cropOriginX, cropOriginY)` in input space.
    public static func previewCrop(
        inputURL: URL,
        outputURL: URL,
        modelURL: URL,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        cropOriginX: Int? = nil,
        cropOriginY: Int? = nil,
        requestedBitDepth: Int? = nil,
        requestedFormat: UpcelloImageFormat? = nil,
        metadataPolicy: MetadataExportPolicy = .default,
        forceStrip512MiB: Bool = false,
        engine: UpcelloInferenceEngine = .shared
    ) async throws -> UpcelloFileUpscaleSummary {
        let wallStart = CFAbsoluteTimeGetCurrent()
        let initialThermal = try await checkThermalSafetyBeforeDispatch()
        await engine.setCommandBufferOverlapEnabled(initialThermal.allowCommandBufferOverlap)

        let sourceMeta: UpcelloSourceMetadata
        let cropW: Int
        let cropH: Int
        let turn: (loadStats: EngineLoadStats, upscaled: ImageUpscaleOutput, outputAlpha: [Float]?)

        do {
            let decoded = try UpcelloImageIO.decode(url: inputURL, colorManagement: metadataPolicy.colorManagement)
            sourceMeta = decoded.metadata
            let lqSize = scale.lqTileSize
            cropW = min(decoded.width, lqSize)
            cropH = min(decoded.height, lqSize)
            let maxX = max(0, decoded.width - cropW)
            let maxY = max(0, decoded.height - cropH)
            let ox = min(max(cropOriginX ?? (maxX / 2), 0), maxX)
            let oy = min(max(cropOriginY ?? (maxY / 2), 0), maxY)

            var cropRGB = [Float](repeating: 0, count: cropW * cropH * 3)
            var cropAlpha: [Float]? = decoded.alphaPlane != nil ? [Float](repeating: 1, count: cropW * cropH) : nil
            for y in 0..<cropH {
                for x in 0..<cropW {
                    let srcP = (oy + y) * decoded.width + (ox + x)
                    let dstP = y * cropW + x
                    cropRGB[dstP * 3 + 0] = decoded.rgbHWC[srcP * 3 + 0]
                    cropRGB[dstP * 3 + 1] = decoded.rgbHWC[srcP * 3 + 1]
                    cropRGB[dstP * 3 + 2] = decoded.rgbHWC[srcP * 3 + 2]
                    if let a = decoded.alphaPlane {
                        cropAlpha?[dstP] = a[srcP]
                    }
                }
            }

            let rawTurn = try await engine.runCompleteUpscaleTurn(
                modelURL: modelURL,
                srcRGBHWC: cropRGB,
                srcWidth: cropW,
                srcHeight: cropH,
                workingWidth: cropW,
                workingHeight: cropH,
                wasDownscaledForOutputCap: false,
                alphaPlane: cropAlpha,
                gainMapPlane: nil,
                gainMapWidth: 0,
                gainMapHeight: 0,
                gainMapChannels: 0,
                scale: scale,
                creativity: creativity,
                forceStrip512MiB: forceStrip512MiB,
                onTileProgress: nil,
                shouldCancel: { Task.isCancelled }
            )
            turn = (rawTurn.loadStats, rawTurn.upscaled, rawTurn.outputAlpha)
        }

        try Task.checkCancellation()

        let format = requestedFormat ?? UpcelloImageFormat.infer(from: outputURL)
        let bitDepth = requestedBitDepth ?? ((format == .png || format == .tiff) ? sourceMeta.originalBitDepth : 8)
        try UpcelloImageIO.encode(
            rgbHWC: turn.upscaled.rgbHWC,
            width: turn.upscaled.outputWidth,
            height: turn.upscaled.outputHeight,
            alphaPlane: turn.outputAlpha,
            metadata: sourceMeta,
            to: outputURL,
            format: format,
            bitDepth: bitDepth,
            upscaledGainMap: nil,
            metadataPolicy: metadataPolicy
        )

        let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1000.0
        return UpcelloFileUpscaleSummary(
            inputPath: inputURL.path,
            outputPath: outputURL.path,
            format: format.rawValue,
            bitDepth: bitDepth,
            inputWidth: cropW,
            inputHeight: cropH,
            workingWidth: cropW,
            workingHeight: cropH,
            outputWidth: turn.upscaled.outputWidth,
            outputHeight: turn.upscaled.outputHeight,
            scale: scale.rawValue,
            creativity: creativity.rawValue,
            creativityLabel: creativity.semanticLabel,
            wasDownscaledForOutputCap: false,
            preservedICCProfile: sourceMeta.colorSpaceICCData != nil,
            preservedAlpha: turn.outputAlpha != nil && (format == .png || format == .tiff || format == .heic),
            preservedGainMap: false,
            tierID: turn.loadStats.tierID,
            heapMiB: turn.upscaled.heapSizeBytes / (1024 * 1024),
            ringBufferMiB: 0,
            psoArchiveHit: turn.loadStats.psoArchiveHit,
            psoCompileMilliseconds: turn.loadStats.psoCompileMilliseconds,
            tileRows: 1,
            tileColumns: 1,
            totalTiles: 1,
            vaeEncGpuMilliseconds: turn.upscaled.vaeEncGpuMilliseconds,
            ditGpuMilliseconds: turn.upscaled.ditGpuMilliseconds,
            vaeDecGpuMilliseconds: turn.upscaled.vaeDecGpuMilliseconds,
            tilingGpuMilliseconds: turn.upscaled.tilingGpuMilliseconds,
            totalGpuMilliseconds: turn.upscaled.totalGpuMilliseconds,
            totalWallMilliseconds: wallMs
        )
    }

    public struct InMemoryResult: Sendable {
        public let rgbHWC: [Float]
        public let alphaPlane: [Float]?
        public let gainMap: UpcelloGainMapData?
        public let width: Int
        public let height: Int
        public let isPreviewCrop: Bool
        public let previewCropNormalizedRect: CGRect
        public let summary: UpcelloFileUpscaleSummary

        public init(
            rgbHWC: [Float],
            alphaPlane: [Float]?,
            gainMap: UpcelloGainMapData?,
            width: Int,
            height: Int,
            isPreviewCrop: Bool,
            previewCropNormalizedRect: CGRect,
            summary: UpcelloFileUpscaleSummary
        ) {
            self.rgbHWC = rgbHWC
            self.alphaPlane = alphaPlane
            self.gainMap = gainMap
            self.width = width
            self.height = height
            self.isPreviewCrop = isPreviewCrop
            self.previewCropNormalizedRect = previewCropNormalizedRect
            self.summary = summary
        }
    }

    /// Runs full super-resolution in memory for interactive darkroom inspection prior to explicit export,
    /// with optional per-tile disk checkpointing and live thermal pacing/auto-pause.
    public static func upscaleInMemory(
        decoded: UpcelloDecodedImage,
        inputPath: String,
        inputFilename: String? = nil,
        modelURL: URL,
        modelTierID: String = "kandinsky-sr2-studio",
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        forceStrip512MiB: Bool = false,
        checkpointStore: UpcelloTileCheckpointStore? = nil,
        resumeManifest: TileCheckpointManifest? = nil,
        exportFormat: UpcelloImageFormat = .heic,
        exportBitDepth: Int = 8,
        metadataPolicy: MetadataExportPolicy = .default,
        engine: UpcelloInferenceEngine = .shared,
        onThermalBanner: (@Sendable (String?) -> Void)? = nil,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil,
        checkpointWriter: AsyncCheckpointWriter? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) async throws -> InMemoryResult {
        let wallStart = CFAbsoluteTimeGetCurrent()
        let initialThermal = try await checkThermalSafetyBeforeDispatch()
        await engine.setCommandBufferOverlapEnabled(initialThermal.allowCommandBufferOverlap)

        let effectiveCancel: @Sendable () -> Bool = {
            Task.isCancelled || (shouldCancel?() ?? false)
        }
        let plan = TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: scale.rawValue
        )
        let jobID = resumeManifest?.jobID ?? UUID()
        let resumeState: TileResumeState?
        if let resumeManifest, let store = checkpointStore {
            resumeState = try store.loadResumeState(for: resumeManifest)
        } else {
            resumeState = nil
        }
        let manifest: TileCheckpointManifest? = (checkpointStore != nil && plan.totalTiles > 1)
            ? (resumeManifest ?? TileCheckpointManifest(
                jobID: jobID,
                inputPath: inputPath,
                inputFilename: inputFilename ?? URL(fileURLWithPath: inputPath).lastPathComponent,
                outputPath: nil,
                modelTierID: modelTierID,
                scale: scale.rawValue,
                creativity: creativity.rawValue,
                inputWidth: decoded.width,
                inputHeight: decoded.height,
                workingWidth: plan.workingInputSize.width,
                workingHeight: plan.workingInputSize.height,
                outputWidth: plan.outputSize.width,
                outputHeight: plan.outputSize.height,
                tileRows: plan.rows,
                tileColumns: plan.columns,
                totalTiles: plan.totalTiles,
                exportFormat: exportFormat.rawValue,
                exportBitDepth: exportBitDepth,
                stripGPS: metadataPolicy.stripGPS,
                useSRGBReference: metadataPolicy.colorManagement == .sRGBReference,
                includeIPTCDigitalSourceType: metadataPolicy.includeIPTCDigitalSourceType
            ))
            : nil

        let effectiveWriter: AsyncCheckpointWriter? = checkpointWriter
            ?? checkpointStore.flatMap { store in
                manifest != nil ? AsyncCheckpointWriter(store: store) : nil
            }
        let drainBeforeRing: (@Sendable () -> Void)? = if let writer = effectiveWriter {
            { _ = writer.drainSync() }
        } else {
            nil
        }
        let boundaryHandler = unsafe makeTileBoundaryRawHandler(
            checkpointStore: checkpointStore,
            initialManifest: manifest,
            shouldCancel: effectiveCancel,
            onThermalBanner: onThermalBanner,
            onCommandBufferOverlapChanged: { engine.applyLiveCommandBufferOverlap($0) },
            asyncWriter: effectiveWriter
        )

        let gm = decoded.gainMap
        let rawTurn: (loadStats: EngineLoadStats, upscaled: ImageUpscaleOutput, outputAlpha: [Float]?, outputGainMap: (plane: [Float], width: Int, height: Int)?)
        do {
            rawTurn = try await unsafe engine.runCompleteUpscaleTurn(
                modelURL: modelURL,
                srcRGBHWC: decoded.rgbHWC,
                srcWidth: decoded.width,
                srcHeight: decoded.height,
                workingWidth: plan.workingInputSize.width,
                workingHeight: plan.workingInputSize.height,
                wasDownscaledForOutputCap: plan.wasDownscaledForOutputCap,
                alphaPlane: decoded.alphaPlane,
                gainMapPlane: gm?.plane,
                gainMapWidth: gm?.width ?? 0,
                gainMapHeight: gm?.height ?? 0,
                gainMapChannels: gm?.channels ?? 0,
                scale: scale,
                creativity: creativity,
                forceStrip512MiB: forceStrip512MiB,
                resumeState: resumeState,
                onTileProgress: onTileProgress,
                onTileBoundaryRaw: boundaryHandler,
                beforeRingAccumulate: drainBeforeRing,
                shouldCancel: effectiveCancel
            )
        } catch UpcelloEngineError.pausedForThermal(let done, let total) {
            if let effectiveWriter { _ = await effectiveWriter.drain() }
            throw UpcelloImageIOError.thermalPaused(checkpointID: manifest?.jobID, completedTiles: done, totalTiles: total)
        } catch {
            if let effectiveWriter { _ = await effectiveWriter.drain() }
            throw error
        }
        if let effectiveWriter { _ = await effectiveWriter.drain() }
        checkpointStore?.removeCheckpoint(jobID: jobID)

        let outputGainMap: UpcelloGainMapData?
        if let gm, let resized = rawTurn.outputGainMap {
            outputGainMap = UpcelloGainMapData(
                auxiliaryType: gm.auxiliaryType,
                width: resized.width,
                height: resized.height,
                channels: gm.channels,
                plane: resized.plane,
                metadata: gm.metadata,
                colorSpace: gm.colorSpace
            )
        } else {
            outputGainMap = nil
        }

        let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1000.0
        let summary = UpcelloFileUpscaleSummary(
            inputPath: inputPath,
            outputPath: "",
            format: "memory",
            bitDepth: decoded.originalBitDepth,
            inputWidth: decoded.width,
            inputHeight: decoded.height,
            workingWidth: plan.workingInputSize.width,
            workingHeight: plan.workingInputSize.height,
            outputWidth: rawTurn.upscaled.outputWidth,
            outputHeight: rawTurn.upscaled.outputHeight,
            scale: scale.rawValue,
            creativity: creativity.rawValue,
            creativityLabel: creativity.semanticLabel,
            wasDownscaledForOutputCap: plan.wasDownscaledForOutputCap,
            preservedICCProfile: decoded.colorSpaceICCData != nil,
            preservedAlpha: rawTurn.outputAlpha != nil,
            preservedGainMap: outputGainMap != nil,
            tierID: rawTurn.loadStats.tierID,
            heapMiB: rawTurn.upscaled.heapSizeBytes / (1024 * 1024),
            ringBufferMiB: Double(rawTurn.upscaled.ringBufferBytes) / (1024.0 * 1024.0),
            psoArchiveHit: rawTurn.loadStats.psoArchiveHit,
            psoCompileMilliseconds: rawTurn.loadStats.psoCompileMilliseconds,
            tileRows: rawTurn.upscaled.tileRows,
            tileColumns: rawTurn.upscaled.tileColumns,
            totalTiles: rawTurn.upscaled.totalTiles,
            vaeEncGpuMilliseconds: rawTurn.upscaled.vaeEncGpuMilliseconds,
            ditGpuMilliseconds: rawTurn.upscaled.ditGpuMilliseconds,
            vaeDecGpuMilliseconds: rawTurn.upscaled.vaeDecGpuMilliseconds,
            tilingGpuMilliseconds: rawTurn.upscaled.tilingGpuMilliseconds,
            totalGpuMilliseconds: rawTurn.upscaled.totalGpuMilliseconds,
            totalWallMilliseconds: wallMs
        )
        return InMemoryResult(
            rgbHWC: rawTurn.upscaled.rgbHWC,
            alphaPlane: rawTurn.outputAlpha,
            gainMap: outputGainMap,
            width: rawTurn.upscaled.outputWidth,
            height: rawTurn.upscaled.outputHeight,
            isPreviewCrop: false,
            previewCropNormalizedRect: CGRect(x: 0, y: 0, width: 1, height: 1),
            summary: summary
        )
    }

    /// Runs a single-tile (`1024 × 1024` output) preview crop in memory for instant Creativity testing.
    public static func previewCropInMemory(
        decoded: UpcelloDecodedImage,
        inputPath: String,
        modelURL: URL,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        cropOriginX: Int,
        cropOriginY: Int,
        forceStrip512MiB: Bool = false,
        engine: UpcelloInferenceEngine = .shared
    ) async throws -> InMemoryResult {
        let wallStart = CFAbsoluteTimeGetCurrent()
        let initialThermal = try await checkThermalSafetyBeforeDispatch()
        await engine.setCommandBufferOverlapEnabled(initialThermal.allowCommandBufferOverlap)

        let lqSize = scale.lqTileSize
        let cropW = min(decoded.width, lqSize)
        let cropH = min(decoded.height, lqSize)
        let ox = min(max(cropOriginX, 0), max(0, decoded.width - cropW))
        let oy = min(max(cropOriginY, 0), max(0, decoded.height - cropH))

        var cropRGB = [Float](repeating: 0, count: cropW * cropH * 3)
        var cropAlpha: [Float]? = decoded.alphaPlane != nil ? [Float](repeating: 1, count: cropW * cropH) : nil
        for y in 0..<cropH {
            for x in 0..<cropW {
                let srcP = (oy + y) * decoded.width + (ox + x)
                let dstP = y * cropW + x
                cropRGB[dstP * 3 + 0] = decoded.rgbHWC[srcP * 3 + 0]
                cropRGB[dstP * 3 + 1] = decoded.rgbHWC[srcP * 3 + 1]
                cropRGB[dstP * 3 + 2] = decoded.rgbHWC[srcP * 3 + 2]
                if let a = decoded.alphaPlane {
                    cropAlpha?[dstP] = a[srcP]
                }
            }
        }

        let rawTurn = try await engine.runCompleteUpscaleTurn(
            modelURL: modelURL,
            srcRGBHWC: cropRGB,
            srcWidth: cropW,
            srcHeight: cropH,
            workingWidth: cropW,
            workingHeight: cropH,
            wasDownscaledForOutputCap: false,
            alphaPlane: cropAlpha,
            gainMapPlane: nil,
            gainMapWidth: 0,
            gainMapHeight: 0,
            gainMapChannels: 0,
            scale: scale,
            creativity: creativity,
            forceStrip512MiB: forceStrip512MiB,
            onTileProgress: nil,
            shouldCancel: { Task.isCancelled }
        )

        let normRect = CGRect(
            x: Double(ox) / Double(max(1, decoded.width)),
            y: Double(oy) / Double(max(1, decoded.height)),
            width: Double(cropW) / Double(max(1, decoded.width)),
            height: Double(cropH) / Double(max(1, decoded.height))
        )
        let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1000.0
        let summary = UpcelloFileUpscaleSummary(
            inputPath: inputPath,
            outputPath: "",
            format: "preview",
            bitDepth: decoded.originalBitDepth,
            inputWidth: cropW,
            inputHeight: cropH,
            workingWidth: cropW,
            workingHeight: cropH,
            outputWidth: rawTurn.upscaled.outputWidth,
            outputHeight: rawTurn.upscaled.outputHeight,
            scale: scale.rawValue,
            creativity: creativity.rawValue,
            creativityLabel: creativity.semanticLabel,
            wasDownscaledForOutputCap: false,
            preservedICCProfile: decoded.colorSpaceICCData != nil,
            preservedAlpha: rawTurn.outputAlpha != nil,
            preservedGainMap: false,
            tierID: rawTurn.loadStats.tierID,
            heapMiB: rawTurn.upscaled.heapSizeBytes / (1024 * 1024),
            ringBufferMiB: 0,
            psoArchiveHit: rawTurn.loadStats.psoArchiveHit,
            psoCompileMilliseconds: rawTurn.loadStats.psoCompileMilliseconds,
            tileRows: 1,
            tileColumns: 1,
            totalTiles: 1,
            vaeEncGpuMilliseconds: rawTurn.upscaled.vaeEncGpuMilliseconds,
            ditGpuMilliseconds: rawTurn.upscaled.ditGpuMilliseconds,
            vaeDecGpuMilliseconds: rawTurn.upscaled.vaeDecGpuMilliseconds,
            tilingGpuMilliseconds: rawTurn.upscaled.tilingGpuMilliseconds,
            totalGpuMilliseconds: rawTurn.upscaled.totalGpuMilliseconds,
            totalWallMilliseconds: wallMs
        )
        return InMemoryResult(
            rgbHWC: rawTurn.upscaled.rgbHWC,
            alphaPlane: rawTurn.outputAlpha,
            gainMap: nil,
            width: rawTurn.upscaled.outputWidth,
            height: rawTurn.upscaled.outputHeight,
            isPreviewCrop: true,
            previewCropNormalizedRect: normRect,
            summary: summary
        )
    }
}
