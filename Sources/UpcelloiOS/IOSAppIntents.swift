import AppIntents
import Foundation
import UniformTypeIdentifiers
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies

enum UpscaleScaleAppEnum: Int, AppEnum {
    case x1 = 1
    case x2 = 2
    case x4 = 4

    static let typeDisplayRepresentation = TypeDisplayRepresentation(name: "Upscale Factor")
    static let caseDisplayRepresentations: [UpscaleScaleAppEnum: DisplayRepresentation] = [
        .x1: DisplayRepresentation(title: "1× Enhance", subtitle: "Native resolution restoration"),
        .x2: DisplayRepresentation(title: "2× Upscale", subtitle: "Double width and height"),
        .x4: DisplayRepresentation(title: "4× Super-Resolution", subtitle: "Four times width and height"),
    ]

    var factor: UpscaleFactor {
        switch self {
        case .x1: .x1
        case .x2: .x2
        case .x4: .x4
        }
    }
}

enum ExportFormatAppEnum: String, AppEnum {
    case heic
    case png
    case jpeg

    static let typeDisplayRepresentation = TypeDisplayRepresentation(name: "Export Format")
    static let caseDisplayRepresentations: [ExportFormatAppEnum: DisplayRepresentation] = [
        .heic: DisplayRepresentation(title: "HEIC (HDR Gain Map)"),
        .png: DisplayRepresentation(title: "PNG (Lossless)"),
        .jpeg: DisplayRepresentation(title: "JPEG"),
    ]

    var imageFormat: UpcelloImageFormat {
        switch self {
        case .heic: .heic
        case .png: .png
        case .jpeg: .jpeg
        }
    }
}

enum UpcelloIntentError: Error, CustomLocalizedStringResourceConvertible {
    case unsupportedHardware(String)
    case modelNotInstalled
    case invalidImageInput

    var localizedStringResource: LocalizedStringResource {
        switch self {
        case .unsupportedHardware(let reason):
            "Upcello requires Apple Silicon with Metal 4.1: \(reason)"
        case .modelNotInstalled:
            "No Upcello AI model is installed yet. Open Upcello to download Compact (3.05 GB) or Studio (4.20 GB)."
        case .invalidImageInput:
            "The selected file is not a readable image."
        }
    }
}

struct UpscaleImageIntent: AppIntent {
    static let title: LocalizedStringResource = "Upscale Image with Upcello"
    static let description = IntentDescription(
        "Upscales or enhances an image locally on-device using Kandinsky-ImageSR-2.0 and Metal 4.1 while preserving color profiles and HDR Gain Maps."
    )
    static let openAppWhenRun: Bool = false

    @Parameter(title: "Image", supportedContentTypes: [.image])
    var image: IntentFile

    @Parameter(title: "Scale", default: .x4)
    var scale: UpscaleScaleAppEnum

    @Parameter(title: "Creativity (0–8)", default: 4, inclusiveRange: (0, 8))
    var creativity: Int

    @Parameter(title: "Format", default: .heic)
    var format: ExportFormatAppEnum

    @Parameter(title: "Strip GPS Metadata", default: false)
    var stripGPS: Bool

    static var parameterSummary: some ParameterSummary {
        Summary("Upscale \(\.$image) by \(\.$scale)") {
            \.$creativity
            \.$format
            \.$stripGPS
        }
    }

    func perform() async throws -> some IntentResult & ReturnsValue<IntentFile> & ProvidesDialog {
        let hw = HardwareProfile.current()
        let eligibility = DeviceProfilePolicy.evaluate(
            DeviceCapabilitiesSnapshot(
                platform: .iOS,
                deviceName: hw.deviceName,
                supportsApple10: hw.supportsApple10,
                supportsMetal4: hw.supportsMetal4,
                physicalMemoryBytes: hw.physicalMemoryBytes
            )
        )
        guard case .supported(let defaultTierID) = eligibility else {
            if case .unsupported(let reason) = eligibility {
                throw UpcelloIntentError.unsupportedHardware(reason)
            }
            throw UpcelloIntentError.unsupportedHardware("Apple10 GPU and 12 GB RAM required.")
        }

        let modelURL: URL
        do {
            modelURL = try await ModelStore.shared.resolveModelURL(specifier: nil)
        } catch {
            throw UpcelloIntentError.modelNotInstalled
        }

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("upcello-intent-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let safeExt = image.fileURL?.pathExtension.isEmpty == false ? image.fileURL!.pathExtension : "png"
        let inURL = tmpDir.appendingPathComponent("input.\(safeExt)")
        try image.data.write(to: inURL, options: .atomic)
        guard UpcelloImageIO.probeDimensions(url: inURL) != nil else {
            throw UpcelloIntentError.invalidImageInput
        }

        let outExt = format.imageFormat.rawValue
        let stem = (image.filename as NSString).deletingPathExtension
        let outName = "\(stem.isEmpty ? "upcello" : stem)_\(scale.rawValue)x.\(outExt)"
        let outURL = tmpDir.appendingPathComponent(outName)

        let creativityLevel = CreativityLevel(rawValue: min(max(creativity, 0), 8)) ?? .balanced
        let forceStrip512 = hw.physicalMemoryBytes < 16 * 1_073_741_824
            || modelURL.lastPathComponent.contains("compact")
        let policy = MetadataExportPolicy(
            stripGPS: stripGPS,
            includeIPTCDigitalSourceType: true,
            colorManagement: .wideGamutPreserve
        )

        let summary = try await UpcelloImagePipeline.upscaleFile(
            inputURL: inURL,
            outputURL: outURL,
            modelURL: modelURL,
            scale: scale.factor,
            creativity: creativityLevel,
            requestedFormat: format.imageFormat,
            metadataPolicy: policy,
            forceStrip512MiB: forceStrip512,
            checkpointStore: .shared,
            modelTierID: defaultTierID
        )

        if let historyStore = try? UpcelloHistoryStore() {
            _ = try? await historyStore.record(from: summary, modelTierID: defaultTierID, strippedGPS: stripGPS)
        }

        let outData = try Data(contentsOf: outURL)
        let resultFile = IntentFile(
            data: outData,
            filename: outName,
            type: format.imageFormat.utType
        )
        return .result(
            value: resultFile,
            dialog: "Upscaled to \(summary.outputWidth)×\(summary.outputHeight) on-device."
        )
    }
}

struct CheckUpcelloStatusIntent: AppIntent {
    static let title: LocalizedStringResource = "Check Upcello Model Status"
    static let description = IntentDescription(
        "Reports installed Upcello models, device Metal 4.1 readiness, and storage usage."
    )
    static let openAppWhenRun: Bool = false

    func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
        let hw = HardwareProfile.current()
        let statuses = await ModelStore.shared.listStatuses(verifyChecksums: false)
        let installedNames = statuses.compactMap { st -> String? in
            if case .installed = st.state { return st.entry.displayName }
            return nil
        }
        let message: String
        if installedNames.isEmpty {
            message = "\(hw.deviceName): No Upcello model installed yet. Open Upcello to download Compact (3.05 GB) or Studio (4.20 GB)."
        } else {
            message = "\(hw.deviceName): Ready with \(installedNames.joined(separator: ", ")) installed locally."
        }
        return .result(value: message, dialog: IntentDialog(stringLiteral: message))
    }
}

struct UpcelloShortcutsProvider: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: UpscaleImageIntent(),
            phrases: [
                "Upscale photo with \(.applicationName)",
                "Enhance image in \(.applicationName)",
                "Super-resolve image with \(.applicationName)",
            ],
            shortTitle: "Upscale Image",
            systemImageName: "wand.and.rays"
        )
        AppShortcut(
            intent: CheckUpcelloStatusIntent(),
            phrases: [
                "Check \(.applicationName) model status",
                "Check \(.applicationName) readiness",
            ],
            shortTitle: "Check Readiness",
            systemImageName: "cpu"
        )
    }
}
