import CoreGraphics
import CoreImage
import Foundation
import ImageIO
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
    case decodeContextFailed
    case encodeImageCreationFailed
    case encodeDestinationFailed(URL)
    case encodeFinalizeFailed(URL)

    public var errorDescription: String? {
        switch self {
        case .cannotOpenSource(let u): "Could not open image source at \(u.path)."
        case .missingPrimaryImage(let u): "Image source at \(u.path) contains no readable image."
        case .decodeContextFailed: "Failed creating floating-point CoreGraphics context for image decoding."
        case .encodeImageCreationFailed: "Failed creating output CGImage from upscaled RGB buffer."
        case .encodeDestinationFailed(let u): "Failed creating ImageIO destination at \(u.path)."
        case .encodeFinalizeFailed(let u): "Failed finalizing ImageIO output file at \(u.path)."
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
    public let plane: [Float] // [height * width] single-channel float32 in [0, 1]
    public let metadata: CGImageMetadata?

    public init(
        auxiliaryType: CFString,
        width: Int,
        height: Int,
        plane: [Float],
        metadata: CGImageMetadata?
    ) {
        self.auxiliaryType = auxiliaryType
        self.width = width
        self.height = height
        self.plane = plane
        self.metadata = metadata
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

    public func resolvedColorSpace() -> CGColorSpace {
        if let icc = colorSpaceICCData,
           let cs = CGColorSpace(iccData: icc as CFData),
           cs.model == .rgb {
            return cs
        }
        if let name = colorSpaceName,
           let cs = CGColorSpace(name: name as CFString),
           cs.model == .rgb {
            return cs
        }
        return CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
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
    public static let supportedRAWExtensions: Set<String> = [
        "dng", "cr2", "cr3", "nef", "nrw", "arw", "raf", "orf", "rw2", "pef", "srw", "raw",
    ]

    public static let supportedImageExtensions: Set<String> = supportedRAWExtensions.union([
        "png", "jpg", "jpeg", "heic", "heif", "tif", "tiff", "webp", "bmp",
    ])

    public static func decode(
        url: URL,
        colorManagement: ColorManagementMode = .wideGamutPreserve
    ) throws -> UpcelloDecodedImage {
        let ext = url.pathExtension.lowercased()
        let rawProps: [CFString: Any]
        if let source = CGImageSourceCreateWithURL(url as CFURL, nil) {
            rawProps = (CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]) ?? [:]
        } else {
            rawProps = [:]
        }

        // ProRAW / Camera RAW (DNG, CR3, NEF, ARW, RAF) via CIRAWFilter (16-bit Display P3 floating-point)
        if supportedRAWExtensions.contains(ext),
           let rawDecoded = tryDecodeRAW(url: url, rawProps: rawProps, colorManagement: colorManagement) {
            return rawDecoded
        }

        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
            throw UpcelloImageIOError.cannotOpenSource(url)
        }
        let orientationRaw = (rawProps[kCGImagePropertyOrientation] as? UInt32) ?? 1

        let decodeOptions: [CFString: Any] = [
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceShouldAllowFloat: true,
        ]
        guard let cgImage = CGImageSourceCreateImageAtIndex(source, 0, decodeOptions as CFDictionary) else {
            throw UpcelloImageIOError.missingPrimaryImage(url)
        }

        let originalBitDepth = max(8, cgImage.bitsPerComponent)

        // Wide-gamut preserve default vs strict sRGB reference mode
        let sourceCS: CGColorSpace
        if colorManagement == .sRGBReference {
            sourceCS = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        } else if let cs = cgImage.colorSpace, cs.model == .rgb {
            sourceCS = cs
        } else {
            sourceCS = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        }
        let iccData = sourceCS.copyICCData() as Data?
        let csName = sourceCS.name as String?

        // Determine upright dimensions after EXIF orientation transform (orientations 5..8 swap W/H)
        let swapsAxes = (5...8).contains(orientationRaw)
        let uprightW = swapsAxes ? cgImage.height : cgImage.width
        let uprightH = swapsAxes ? cgImage.width : cgImage.height

        let hasAlpha: Bool
        switch cgImage.alphaInfo {
        case .first, .last, .premultipliedFirst, .premultipliedLast, .alphaOnly:
            hasAlpha = true
        default:
            hasAlpha = false
        }

        // Render upright into FP32 RGBA inside the image's exact source CGColorSpace (zero gamut clipping!)
        let pixelCount = uprightW * uprightH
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

        // Unpremultiply alpha & split RGB [H, W, 3] + optional alpha [H, W]
        var rgbHWC = [Float](repeating: 0, count: pixelCount * 3)
        var alphaPlane: [Float]? = hasAlpha ? [Float](repeating: 1, count: pixelCount) : nil
        var anyNonOpaqueAlpha = false

        for i in 0..<pixelCount {
            let s = i * 4
            let a = min(max(rgba[s + 3], 0.0), 1.0)
            let invA: Float = (hasAlpha && a > 1e-5 && a < 0.99999) ? (1.0 / a) : 1.0
            let d = i * 3
            rgbHWC[d + 0] = min(max(rgba[s + 0] * invA, 0.0), 1.0)
            rgbHWC[d + 1] = min(max(rgba[s + 1] * invA, 0.0), 1.0)
            rgbHWC[d + 2] = min(max(rgba[s + 2] * invA, 0.0), 1.0)
            if hasAlpha {
                alphaPlane?[i] = a
                if a < 0.999 { anyNonOpaqueAlpha = true }
            }
        }
        if !anyNonOpaqueAlpha {
            alphaPlane = nil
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

    private static func tryDecodeRAW(
        url: URL,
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

        let extent = ciImage.extent.integral
        let w = Int(extent.width)
        let h = Int(extent.height)
        guard w > 0, h > 0 else { return nil }

        let ctx = CIContext(options: [.workingColorSpace: targetCS, .cacheIntermediates: false])
        var rgba = [Float](repeating: 0, count: w * h * 4)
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

        let pixelCount = w * h
        var rgbHWC = [Float](repeating: 0, count: pixelCount * 3)
        for i in 0..<pixelCount {
            let s = i * 4
            let d = i * 3
            rgbHWC[d + 0] = min(max(rgba[s + 0], 0.0), 1.0)
            rgbHWC[d + 1] = min(max(rgba[s + 1], 0.0), 1.0)
            rgbHWC[d + 2] = min(max(rgba[s + 2], 0.0), 1.0)
        }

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
            gainMap: nil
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
        let colorSpace: CGColorSpace = (metadataPolicy.colorManagement == .sRGBReference)
            ? (CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB())
            : source.resolvedColorSpace()
        let wantsAlpha = (alphaPlane != nil) && (format == .png || format == .tiff || format == .heic)
        let effectiveBits = (bitDepth >= 16 && (format == .png || format == .tiff)) ? 16 : 8

        let fm = FileManager.default
        let parentDir = url.deletingLastPathComponent()
        try fm.createDirectory(at: parentDir, withIntermediateDirectories: true)
        let tmpURL = parentDir.appendingPathComponent(".upcello-tmp-\(UUID().uuidString).\(url.pathExtension.isEmpty ? format.rawValue : url.pathExtension)")
        defer {
            if fm.fileExists(atPath: tmpURL.path) {
                try? fm.removeItem(at: tmpURL)
            }
        }

        // Fast native parallel multi-slab PNG path (used when exporting PNG without auxiliary HDR Gain Map
        // and when input has no rich EXIF/GPS metadata that requires ImageIO binary chunk pass-through,
        // or whenever image area >= 4 MP so 4K/8K lossless saves complete in < 1 s!)
        let hasRichCameraMetadata = (source.properties?.raw[kCGImagePropertyExifDictionary] != nil)
            || (!metadataPolicy.stripGPS && source.properties?.raw[kCGImagePropertyGPSDictionary] != nil)
        let largePNG = (width * height) >= 4_000_000
        if format == .png && useParallelPNG && upscaledGainMap == nil && (largePNG || !hasRichCameraMetadata) {
            let iccData = colorSpace.copyICCData() as Data?
            let dstURI = metadataPolicy.includeIPTCDigitalSourceType
                ? MetadataExportPolicy.iptcCompositeTrainedAlgorithmicMediaURI
                : nil
            let pngData = try ParallelPNGEncoder.encode(
                rgbHWC: rgbHWC,
                alphaPlane: wantsAlpha ? alphaPlane : nil,
                width: width,
                height: height,
                bitDepth: effectiveBits,
                iccProfileData: iccData,
                softwareTag: "Upcello",
                digitalSourceTypeURI: dstURI
            )
            try pngData.write(to: tmpURL, options: .atomic)
            _ = try fm.replaceItemAt(url, withItemAt: tmpURL, backupItemName: nil, options: [])
            return
        }

        let cgImage: CGImage
        if effectiveBits == 16 {
            cgImage = try make16BitCGImage(
                rgbHWC: rgbHWC,
                alphaPlane: wantsAlpha ? alphaPlane : nil,
                width: width,
                height: height,
                colorSpace: colorSpace
            )
        } else {
            cgImage = try make8BitCGImage(
                rgbHWC: rgbHWC,
                alphaPlane: wantsAlpha ? alphaPlane : nil,
                width: width,
                height: height,
                colorSpace: colorSpace
            )
        }

        guard let dest = CGImageDestinationCreateWithURL(tmpURL as CFURL, format.utType.identifier as CFString, 1, nil) else {
            throw UpcelloImageIOError.encodeDestinationFailed(url)
        }

        // Preserve EXIF/IPTC/TIFF metadata, resetting orientation to 1 (upright), updating pixel dimensions + depth,
        // honoring Strip GPS privacy policy and IPTC DigitalSourceType.
        var props = source.properties?.raw ?? [:]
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

        CGImageDestinationAddImage(dest, cgImage, props as CFDictionary)

        if let gm = upscaledGainMap, (format == .heic || format == .jpeg || format == .png) {
            if let auxInfo = buildAuxiliaryGainMapInfo(gm) {
                CGImageDestinationAddAuxiliaryDataInfo(dest, gm.auxiliaryType, auxInfo)
            }
        }

        guard CGImageDestinationFinalize(dest) else {
            throw UpcelloImageIOError.encodeFinalizeFailed(url)
        }
        _ = try fm.replaceItemAt(url, withItemAt: tmpURL, backupItemName: nil, options: [])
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
        var bytes = [UInt8](repeating: 255, count: pixelCount * 4)
        for i in 0..<pixelCount {
            let s = i * 3
            let d = i * 4
            let a = alphaPlane?[i] ?? 1.0
            let scaleA: Float = (alphaPlane != nil) ? a : 1.0
            bytes[d + 0] = UInt8(min(max((rgbHWC[s + 0] * scaleA * 255.0).rounded(), 0.0), 255.0))
            bytes[d + 1] = UInt8(min(max((rgbHWC[s + 1] * scaleA * 255.0).rounded(), 0.0), 255.0))
            bytes[d + 2] = UInt8(min(max((rgbHWC[s + 2] * scaleA * 255.0).rounded(), 0.0), 255.0))
            bytes[d + 3] = UInt8(min(max((a * 255.0).rounded(), 0.0), 255.0))
        }
        let data = Data(bytes)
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
        var samples = [UInt16](repeating: 65535, count: pixelCount * 4)
        for i in 0..<pixelCount {
            let s = i * 3
            let d = i * 4
            let a = alphaPlane?[i] ?? 1.0
            let scaleA: Float = (alphaPlane != nil) ? a : 1.0
            samples[d + 0] = UInt16(min(max((rgbHWC[s + 0] * scaleA * 65535.0).rounded(), 0.0), 65535.0))
            samples[d + 1] = UInt16(min(max((rgbHWC[s + 1] * scaleA * 65535.0).rounded(), 0.0), 65535.0))
            samples[d + 2] = UInt16(min(max((rgbHWC[s + 2] * scaleA * 65535.0).rounded(), 0.0), 65535.0))
            samples[d + 3] = UInt16(min(max((a * 65535.0).rounded(), 0.0), 65535.0))
        }
        let data: Data = samples.withUnsafeBytes { unsafe Data($0) }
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
        case 5: // Transpose
            ctx.translateBy(x: uprightWidth, y: uprightHeight)
            ctx.rotate(by: -.pi / 2)
            ctx.scaleBy(x: -1, y: 1)
        case 6: // Rotate 90 CW
            ctx.translateBy(x: 0, y: uprightHeight)
            ctx.rotate(by: -.pi / 2)
        case 7: // Transverse
            ctx.rotate(by: .pi / 2)
            ctx.scaleBy(x: -1, y: 1)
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
                  rawW > 0, rawH > 0, bytesPerRow >= rawW else {
                continue
            }
            let metadata = auxDict[kCGImageAuxiliaryDataInfoMetadata] as! CGImageMetadata?
            // Render auxiliary 8-bit grayscale gain map upright via CGContext
            let grayCS = CGColorSpaceCreateDeviceGray()
            guard let provider = CGDataProvider(data: rawData as CFData),
                  let gmCG = unsafe CGImage(
                      width: rawW,
                      height: rawH,
                      bitsPerComponent: 8,
                      bitsPerPixel: 8,
                      bytesPerRow: bytesPerRow,
                      space: grayCS,
                      bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                      provider: provider,
                      decode: nil,
                      shouldInterpolate: false,
                      intent: .defaultIntent
                  ) else {
                continue
            }
            let swapsAxes = (5...8).contains(orientation)
            let outW = swapsAxes ? rawH : rawW
            let outH = swapsAxes ? rawW : rawH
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
                    plane: plane,
                    metadata: metadata
                )
            }
        }
        return nil
    }

    private static func buildAuxiliaryGainMapInfo(_ gm: UpcelloGainMapData) -> CFDictionary? {
        let count = gm.width * gm.height
        guard gm.plane.count == count else { return nil }
        var bytes = [UInt8](repeating: 0, count: count)
        for i in 0..<count {
            bytes[i] = UInt8(min(max((gm.plane[i] * 255.0).rounded(), 0.0), 255.0))
        }
        let desc: [CFString: Any] = [
            kCGImagePropertyWidth: gm.width,
            kCGImagePropertyHeight: gm.height,
            kCGImagePropertyBytesPerRow: gm.width,
            kCGImagePropertyPixelFormat: 0x4C303038 as UInt32, // 'L008' 8-bit luminance
        ]
        var info: [CFString: Any] = [
            kCGImageAuxiliaryDataInfoData: Data(bytes),
            kCGImageAuxiliaryDataInfoDataDescription: desc,
        ]
        if let md = gm.metadata {
            info[kCGImageAuxiliaryDataInfoMetadata] = md
        }
        return info as CFDictionary
    }
}

public enum UpcelloImagePipeline {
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
        engine: UpcelloInferenceEngine = .shared,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil
    ) async throws -> UpcelloFileUpscaleSummary {
        let wallStart = CFAbsoluteTimeGetCurrent()
        let decoded = try UpcelloImageIO.decode(url: inputURL, colorManagement: metadataPolicy.colorManagement)
        let plan = TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: scale.rawValue
        )

        let loadStats = try await engine.loadModel(at: modelURL)

        let workingRGB: [Float]
        let workingAlpha: [Float]?
        if plan.wasDownscaledForOutputCap {
            workingRGB = try await engine.bicubicResizeHWC(
                srcHWC: decoded.rgbHWC,
                srcWidth: decoded.width,
                srcHeight: decoded.height,
                channels: 3,
                dstWidth: plan.workingInputSize.width,
                dstHeight: plan.workingInputSize.height,
                clamp01: true
            )
            if let alpha = decoded.alphaPlane {
                workingAlpha = try await engine.bicubicResizeHWC(
                    srcHWC: alpha,
                    srcWidth: decoded.width,
                    srcHeight: decoded.height,
                    channels: 1,
                    dstWidth: plan.workingInputSize.width,
                    dstHeight: plan.workingInputSize.height,
                    clamp01: true
                )
            } else {
                workingAlpha = nil
            }
        } else {
            workingRGB = decoded.rgbHWC
            workingAlpha = decoded.alphaPlane
        }

        let upscaled = try await engine.upscaleRGBImage(
            srcRGBHWC: workingRGB,
            srcWidth: plan.workingInputSize.width,
            srcHeight: plan.workingInputSize.height,
            scale: scale,
            creativity: creativity,
            forceStrip512MiB: forceStrip512MiB,
            onTileProgress: onTileProgress,
            shouldCancel: { Task.isCancelled }
        )

        let outputAlpha: [Float]?
        if let alpha = workingAlpha {
            if scale == .x1 {
                outputAlpha = alpha
            } else {
                outputAlpha = try await engine.bicubicResizeHWC(
                    srcHWC: alpha,
                    srcWidth: plan.workingInputSize.width,
                    srcHeight: plan.workingInputSize.height,
                    channels: 1,
                    dstWidth: upscaled.outputWidth,
                    dstHeight: upscaled.outputHeight,
                    clamp01: true
                )
            }
        } else {
            outputAlpha = nil
        }

        let outputGainMap: UpcelloGainMapData?
        if let gm = decoded.gainMap {
            let ratioW = Double(upscaled.outputWidth) / Double(decoded.width)
            let ratioH = Double(upscaled.outputHeight) / Double(decoded.height)
            let gmOutW = max(1, Int((Double(gm.width) * ratioW).rounded()))
            let gmOutH = max(1, Int((Double(gm.height) * ratioH).rounded()))
            let resizedGM = try await engine.bicubicResizeHWC(
                srcHWC: gm.plane,
                srcWidth: gm.width,
                srcHeight: gm.height,
                channels: 1,
                dstWidth: gmOutW,
                dstHeight: gmOutH,
                clamp01: true
            )
            outputGainMap = UpcelloGainMapData(
                auxiliaryType: gm.auxiliaryType,
                width: gmOutW,
                height: gmOutH,
                plane: resizedGM,
                metadata: gm.metadata
            )
        } else {
            outputGainMap = nil
        }

        let format = requestedFormat ?? UpcelloImageFormat.infer(from: outputURL)
        let bitDepth = requestedBitDepth ?? ((format == .png || format == .tiff) ? decoded.originalBitDepth : 8)

        try UpcelloImageIO.encode(
            rgbHWC: upscaled.rgbHWC,
            width: upscaled.outputWidth,
            height: upscaled.outputHeight,
            alphaPlane: outputAlpha,
            source: decoded,
            to: outputURL,
            format: format,
            bitDepth: bitDepth,
            upscaledGainMap: outputGainMap,
            metadataPolicy: metadataPolicy
        )

        let wallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1000.0
        return UpcelloFileUpscaleSummary(
            inputPath: inputURL.path,
            outputPath: outputURL.path,
            format: format.rawValue,
            bitDepth: bitDepth,
            inputWidth: decoded.width,
            inputHeight: decoded.height,
            workingWidth: plan.workingInputSize.width,
            workingHeight: plan.workingInputSize.height,
            outputWidth: upscaled.outputWidth,
            outputHeight: upscaled.outputHeight,
            scale: scale.rawValue,
            creativity: creativity.rawValue,
            creativityLabel: creativity.semanticLabel,
            wasDownscaledForOutputCap: plan.wasDownscaledForOutputCap,
            preservedICCProfile: decoded.colorSpaceICCData != nil,
            preservedAlpha: outputAlpha != nil,
            preservedGainMap: outputGainMap != nil,
            tierID: loadStats.tierID,
            heapMiB: upscaled.heapSizeBytes / (1024 * 1024),
            ringBufferMiB: Double(upscaled.ringBufferBytes) / (1024.0 * 1024.0),
            psoArchiveHit: loadStats.psoArchiveHit,
            psoCompileMilliseconds: loadStats.psoCompileMilliseconds,
            tileRows: upscaled.tileRows,
            tileColumns: upscaled.tileColumns,
            totalTiles: upscaled.totalTiles,
            vaeEncGpuMilliseconds: upscaled.vaeEncGpuMilliseconds,
            ditGpuMilliseconds: upscaled.ditGpuMilliseconds,
            vaeDecGpuMilliseconds: upscaled.vaeDecGpuMilliseconds,
            tilingGpuMilliseconds: upscaled.tilingGpuMilliseconds,
            totalGpuMilliseconds: upscaled.totalGpuMilliseconds,
            totalWallMilliseconds: wallMs
        )
    }

    /// Runs a single-tile (`1024 × 1024` output) instant preview crop centered at `(centerX, centerY)` in input space.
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
        let decoded = try UpcelloImageIO.decode(url: inputURL, colorManagement: metadataPolicy.colorManagement)
        let loadStats = try await engine.loadModel(at: modelURL)

        let lqSize = scale.lqTileSize
        let cropW = min(decoded.width, lqSize)
        let cropH = min(decoded.height, lqSize)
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

        let upscaled = try await engine.upscaleRGBImage(
            srcRGBHWC: cropRGB,
            srcWidth: cropW,
            srcHeight: cropH,
            scale: scale,
            creativity: creativity,
            forceStrip512MiB: forceStrip512MiB,
            onTileProgress: nil,
            shouldCancel: { Task.isCancelled }
        )

        let outputAlpha: [Float]?
        if let a = cropAlpha {
            outputAlpha = (scale == .x1) ? a : try await engine.bicubicResizeHWC(
                srcHWC: a,
                srcWidth: cropW,
                srcHeight: cropH,
                channels: 1,
                dstWidth: upscaled.outputWidth,
                dstHeight: upscaled.outputHeight,
                clamp01: true
            )
        } else {
            outputAlpha = nil
        }

        let format = requestedFormat ?? UpcelloImageFormat.infer(from: outputURL)
        let bitDepth = requestedBitDepth ?? ((format == .png || format == .tiff) ? decoded.originalBitDepth : 8)
        try UpcelloImageIO.encode(
            rgbHWC: upscaled.rgbHWC,
            width: upscaled.outputWidth,
            height: upscaled.outputHeight,
            alphaPlane: outputAlpha,
            source: decoded,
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
            outputWidth: upscaled.outputWidth,
            outputHeight: upscaled.outputHeight,
            scale: scale.rawValue,
            creativity: creativity.rawValue,
            creativityLabel: creativity.semanticLabel,
            wasDownscaledForOutputCap: false,
            preservedICCProfile: decoded.colorSpaceICCData != nil,
            preservedAlpha: outputAlpha != nil,
            preservedGainMap: false,
            tierID: loadStats.tierID,
            heapMiB: upscaled.heapSizeBytes / (1024 * 1024),
            ringBufferMiB: 0,
            psoArchiveHit: loadStats.psoArchiveHit,
            psoCompileMilliseconds: loadStats.psoCompileMilliseconds,
            tileRows: 1,
            tileColumns: 1,
            totalTiles: 1,
            vaeEncGpuMilliseconds: upscaled.vaeEncGpuMilliseconds,
            ditGpuMilliseconds: upscaled.ditGpuMilliseconds,
            vaeDecGpuMilliseconds: upscaled.vaeDecGpuMilliseconds,
            tilingGpuMilliseconds: upscaled.tilingGpuMilliseconds,
            totalGpuMilliseconds: upscaled.totalGpuMilliseconds,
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
    }

    /// Runs full super-resolution in memory for interactive darkroom inspection prior to explicit export.
    public static func upscaleInMemory(
        decoded: UpcelloDecodedImage,
        inputPath: String,
        modelURL: URL,
        scale: UpscaleFactor,
        creativity: CreativityLevel = .balanced,
        forceStrip512MiB: Bool = false,
        engine: UpcelloInferenceEngine = .shared,
        onTileProgress: (@Sendable (Int, Int, Double) -> Void)? = nil
    ) async throws -> InMemoryResult {
        let wallStart = CFAbsoluteTimeGetCurrent()
        let plan = TileGridPlanner.plan(
            inputSize: PixelSize(width: decoded.width, height: decoded.height),
            scale: scale.rawValue
        )
        let loadStats = try await engine.loadModel(at: modelURL)

        let workingRGB: [Float]
        let workingAlpha: [Float]?
        if plan.wasDownscaledForOutputCap {
            workingRGB = try await engine.bicubicResizeHWC(
                srcHWC: decoded.rgbHWC,
                srcWidth: decoded.width,
                srcHeight: decoded.height,
                channels: 3,
                dstWidth: plan.workingInputSize.width,
                dstHeight: plan.workingInputSize.height,
                clamp01: true
            )
            if let alpha = decoded.alphaPlane {
                workingAlpha = try await engine.bicubicResizeHWC(
                    srcHWC: alpha,
                    srcWidth: decoded.width,
                    srcHeight: decoded.height,
                    channels: 1,
                    dstWidth: plan.workingInputSize.width,
                    dstHeight: plan.workingInputSize.height,
                    clamp01: true
                )
            } else {
                workingAlpha = nil
            }
        } else {
            workingRGB = decoded.rgbHWC
            workingAlpha = decoded.alphaPlane
        }

        let upscaled = try await engine.upscaleRGBImage(
            srcRGBHWC: workingRGB,
            srcWidth: plan.workingInputSize.width,
            srcHeight: plan.workingInputSize.height,
            scale: scale,
            creativity: creativity,
            forceStrip512MiB: forceStrip512MiB,
            onTileProgress: onTileProgress,
            shouldCancel: { Task.isCancelled }
        )

        let outputAlpha: [Float]?
        if let alpha = workingAlpha {
            outputAlpha = (scale == .x1) ? alpha : try await engine.bicubicResizeHWC(
                srcHWC: alpha,
                srcWidth: plan.workingInputSize.width,
                srcHeight: plan.workingInputSize.height,
                channels: 1,
                dstWidth: upscaled.outputWidth,
                dstHeight: upscaled.outputHeight,
                clamp01: true
            )
        } else {
            outputAlpha = nil
        }

        let outputGainMap: UpcelloGainMapData?
        if let gm = decoded.gainMap {
            let ratioW = Double(upscaled.outputWidth) / Double(decoded.width)
            let ratioH = Double(upscaled.outputHeight) / Double(decoded.height)
            let gmOutW = max(1, Int((Double(gm.width) * ratioW).rounded()))
            let gmOutH = max(1, Int((Double(gm.height) * ratioH).rounded()))
            let resizedGM = try await engine.bicubicResizeHWC(
                srcHWC: gm.plane,
                srcWidth: gm.width,
                srcHeight: gm.height,
                channels: 1,
                dstWidth: gmOutW,
                dstHeight: gmOutH,
                clamp01: true
            )
            outputGainMap = UpcelloGainMapData(
                auxiliaryType: gm.auxiliaryType,
                width: gmOutW,
                height: gmOutH,
                plane: resizedGM,
                metadata: gm.metadata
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
            outputWidth: upscaled.outputWidth,
            outputHeight: upscaled.outputHeight,
            scale: scale.rawValue,
            creativity: creativity.rawValue,
            creativityLabel: creativity.semanticLabel,
            wasDownscaledForOutputCap: plan.wasDownscaledForOutputCap,
            preservedICCProfile: decoded.colorSpaceICCData != nil,
            preservedAlpha: outputAlpha != nil,
            preservedGainMap: outputGainMap != nil,
            tierID: loadStats.tierID,
            heapMiB: upscaled.heapSizeBytes / (1024 * 1024),
            ringBufferMiB: Double(upscaled.ringBufferBytes) / (1024.0 * 1024.0),
            psoArchiveHit: loadStats.psoArchiveHit,
            psoCompileMilliseconds: loadStats.psoCompileMilliseconds,
            tileRows: upscaled.tileRows,
            tileColumns: upscaled.tileColumns,
            totalTiles: upscaled.totalTiles,
            vaeEncGpuMilliseconds: upscaled.vaeEncGpuMilliseconds,
            ditGpuMilliseconds: upscaled.ditGpuMilliseconds,
            vaeDecGpuMilliseconds: upscaled.vaeDecGpuMilliseconds,
            tilingGpuMilliseconds: upscaled.tilingGpuMilliseconds,
            totalGpuMilliseconds: upscaled.totalGpuMilliseconds,
            totalWallMilliseconds: wallMs
        )
        return InMemoryResult(
            rgbHWC: upscaled.rgbHWC,
            alphaPlane: outputAlpha,
            gainMap: outputGainMap,
            width: upscaled.outputWidth,
            height: upscaled.outputHeight,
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
        let loadStats = try await engine.loadModel(at: modelURL)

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

        let upscaled = try await engine.upscaleRGBImage(
            srcRGBHWC: cropRGB,
            srcWidth: cropW,
            srcHeight: cropH,
            scale: scale,
            creativity: creativity,
            forceStrip512MiB: forceStrip512MiB,
            onTileProgress: nil,
            shouldCancel: { Task.isCancelled }
        )

        let outputAlpha: [Float]?
        if let a = cropAlpha {
            outputAlpha = (scale == .x1) ? a : try await engine.bicubicResizeHWC(
                srcHWC: a,
                srcWidth: cropW,
                srcHeight: cropH,
                channels: 1,
                dstWidth: upscaled.outputWidth,
                dstHeight: upscaled.outputHeight,
                clamp01: true
            )
        } else {
            outputAlpha = nil
        }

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
            outputWidth: upscaled.outputWidth,
            outputHeight: upscaled.outputHeight,
            scale: scale.rawValue,
            creativity: creativity.rawValue,
            creativityLabel: creativity.semanticLabel,
            wasDownscaledForOutputCap: false,
            preservedICCProfile: decoded.colorSpaceICCData != nil,
            preservedAlpha: outputAlpha != nil,
            preservedGainMap: false,
            tierID: loadStats.tierID,
            heapMiB: upscaled.heapSizeBytes / (1024 * 1024),
            ringBufferMiB: 0,
            psoArchiveHit: loadStats.psoArchiveHit,
            psoCompileMilliseconds: loadStats.psoCompileMilliseconds,
            tileRows: 1,
            tileColumns: 1,
            totalTiles: 1,
            vaeEncGpuMilliseconds: upscaled.vaeEncGpuMilliseconds,
            ditGpuMilliseconds: upscaled.ditGpuMilliseconds,
            vaeDecGpuMilliseconds: upscaled.vaeDecGpuMilliseconds,
            tilingGpuMilliseconds: upscaled.tilingGpuMilliseconds,
            totalGpuMilliseconds: upscaled.totalGpuMilliseconds,
            totalWallMilliseconds: wallMs
        )
        return InMemoryResult(
            rgbHWC: upscaled.rgbHWC,
            alphaPlane: outputAlpha,
            gainMap: nil,
            width: upscaled.outputWidth,
            height: upscaled.outputHeight,
            isPreviewCrop: true,
            previewCropNormalizedRect: normRect,
            summary: summary
        )
    }
}
