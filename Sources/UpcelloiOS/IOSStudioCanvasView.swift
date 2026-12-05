import PhotosUI
import SwiftUI
import UniformTypeIdentifiers
import UpcelloCore
import UpcelloEngine
import UpcelloPolicies
import UpcelloUI

/// Canvas-first Darkroom workspace for iPhone & M5 iPad Pro:
/// - Neutral `#0D0E12` / `#121214` darkroom surround (zero ambient tint behind active photos)
/// - 120 Hz Metal 4 `DarkroomCanvasView` with Split-Curtain Wipe, Loupe, Tile Grid, and 1-Tile Preview Reticle
/// - Apple Pencil hover reticle on iPadOS (`onContinuousHover`)
/// - Collapsible `GatedGlass` bottom control deck (suspends Liquid Glass during GPU compute)
/// - `IOSBottomEdgeSheet` Export (`ShareLink`, Save to Photos, Save to Files)
struct IOSStudioCanvasView: View {
    @Bindable var store: IOSStudioStore
    let isCompactWidth: Bool

    @State private var selectedPhotoItems: [PhotosPickerItem] = []
    @State private var hoverPoint: CGPoint?

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        let surroundColor = store.viewport.useProofingGraySurround
            ? UpcelloTheme.Surface.proofingNeutral
            : UpcelloTheme.Surface.card

        Group {
            if store.sourceCGImage != nil {
                VStack(spacing: 0) {
                    ZStack(alignment: .bottom) {
                        activeDarkroomStage

                        floatingStatusStack
                            .padding(.horizontal, isCompactWidth ? 12 : 20)
                            .padding(.bottom, 8)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                    collapsibleControlDeck
                        .padding(.horizontal, isCompactWidth ? 12 : 20)
                        .padding(.top, 6)
                        .padding(.bottom, isCompactWidth ? 10 : 16)
                }
                .background(surroundColor.ignoresSafeArea())
            } else {
                ZStack(alignment: .bottom) {
                    emptyStudioStage

                    floatingStatusStack
                        .padding(.horizontal, isCompactWidth ? 12 : 20)
                        .padding(.bottom, isCompactWidth ? 10 : 16)
                }
            }
        }
        .task(id: store.statusBanner) {
            guard let current = store.statusBanner, !current.isEmpty else { return }
            try? await Task.sleep(for: .seconds(5))
            if store.statusBanner == current {
                withAnimation(UpcelloTheme.Motion.animation(for: .dissolve, reduceMotion: reduceMotion)) {
                    store.statusBanner = nil
                }
            }
        }
        .onChange(of: selectedPhotoItems) { _, newItems in
            guard !newItems.isEmpty else { return }
            let picked = newItems
            selectedPhotoItems = []
            store.importPhotosPickerItems(picked, intoBatch: false)
        }
        .sheet(isPresented: $store.showExportSheet) {
            IOSBottomEdgeExportSheet(store: store)
                .presentationDetents([.fraction(0.82), .large])
                .presentationDragIndicator(.visible)
        }
    }

    private var floatingStatusStack: some View {
        VStack(spacing: 8) {
            if let banner = store.thermalBannerText, store.isProcessing || store.thermalLevel == .serious || store.thermalLevel == .critical {
                statusPill(text: banner, icon: "thermometer.high", tint: UpcelloTheme.Status.guarded)
            }

            if let error = store.errorMessage {
                statusPill(text: error, icon: "exclamationmark.triangle.fill", tint: UpcelloTheme.Status.critical) {
                    store.errorMessage = nil
                }
            } else if let info = store.statusBanner {
                statusPill(text: info, icon: "sparkles", tint: UpcelloTheme.Brand.prism) {
                    store.statusBanner = nil
                }
            }

            if let checkpoint = store.resumableCheckpoints.first, !store.isProcessing {
                resumableCheckpointBanner(checkpoint)
            }
        }
    }

    // MARK: - Active 120 Hz Metal Darkroom Stage

    private var activeDarkroomStage: some View {
        ZStack(alignment: .topLeading) {
            DarkroomCanvasView(
                state: store.viewport,
                beforeImage: store.sourceCGImage,
                afterImage: store.resultCGImage,
                isPreviewOverlay: store.lastInMemoryResult?.isPreviewCrop ?? false,
                previewNormalizedRect: store.lastInMemoryResult?.previewCropNormalizedRect ?? CGRect(x: 0, y: 0, width: 1, height: 1),
                tilePlan: store.currentPlan,
                isProcessing: store.isProcessing,
                completedTiles: store.completedTiles,
                totalTiles: store.totalTiles,
                activeTileMs: store.activeTileMs,
                scaleFactor: (store.resultCGImage == nil && store.openedHistoryEntry != nil) ? 1 : store.scale.rawValue,
                showProcessingPill: !store.isControlDeckExpanded
            )
            .onContinuousHover { phase in
                switch phase {
                case .active(let location):
                    hoverPoint = location
                case .ended:
                    hoverPoint = nil
                }
            }
            .overlay {
                // Apple Pencil / Trackpad optical hover reticle on iPadOS
                if !isCompactWidth, let pt = hoverPoint, !store.isProcessing {
                    Circle()
                        .strokeBorder(UpcelloTheme.Brand.prism.opacity(0.65), lineWidth: 1.2)
                        .frame(width: 32, height: 32)
                        .position(pt)
                        .allowsHitTesting(false)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("ios_studio_darkroomCanvas")
        }
    }

    // MARK: - Empty Studio Stage

    private var emptyStudioStage: some View {
        ZStack {
            AmbientBackdrop(accent: UpcelloTheme.Brand.prism, intensity: .warm)

            VStack(spacing: 22) {
                UpcelloHeaderMark(size: 56)

                VStack(spacing: 8) {
                    Text("Pocket Darkroom")
                        .font(.system(.title2, design: .rounded, weight: .semibold))
                        .foregroundStyle(UpcelloTheme.Text.primary)

                    Text("Select a photo from Photos or Files to upscale up to 4× locally on your \(store.formattedDeviceGPUName) with full HDR Gain Map and color preservation.")
                        .font(.subheadline)
                        .multilineTextAlignment(.center)
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .frame(maxWidth: 340)
                }

                if !store.hasAnyInstalledModel {
                    Button {
                        store.showOnboardingSheet = true
                    } label: {
                        Label("Download Studio Model (4.20 GB)", systemImage: "arrow.down.circle")
                            .font(.subheadline.weight(.semibold))
                            .frame(minHeight: 46)
                            .padding(.horizontal, 18)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.gold, prominence: .primary))
                    .accessibilityIdentifier("ios_studio_downloadModelButton")
                }

                HStack(spacing: 12) {
                    PhotosPicker(
                        selection: $selectedPhotoItems,
                        maxSelectionCount: 10,
                        matching: .images,
                        photoLibrary: .shared()
                    ) {
                        Label("Photos", systemImage: "photo.on.rectangle")
                            .font(.subheadline.weight(.semibold))
                            .frame(minWidth: 126, minHeight: 48)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .primary))
                    .accessibilityIdentifier("ios_studio_photosButton")

                    Button {
                        store.showFileImporter = true
                    } label: {
                        Label("Files", systemImage: "folder")
                            .font(.subheadline.weight(.semibold))
                            .frame(minWidth: 110, minHeight: 48)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
                    .accessibilityIdentifier("ios_studio_filesButton")
                }

                Button {
                    store.pasteImageFromClipboard()
                } label: {
                    Label("Paste from Clipboard", systemImage: "doc.on.clipboard")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                        .frame(minHeight: 36)
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("ios_studio_pasteButton")
            }
            .padding(28)
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("ios_studio_emptyStage")
        }
    }

    // MARK: - Collapsible Floating GatedGlass Control Deck

    private var collapsibleControlDeck: some View {
        VStack(spacing: 10) {
            if store.isControlDeckExpanded {
                VStack(spacing: 12) {
                    HStack(spacing: 10) {
                        ScaleCapsuleSelector(selection: $store.scale, isDisabled: store.isProcessing)
                        Spacer(minLength: 4)
                        Button {
                            withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                                store.isControlDeckExpanded = false
                            }
                            IOSHaptics.selection()
                        } label: {
                            Image(systemName: "chevron.down")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                                .frame(width: 32, height: 32)
                                .background(UpcelloTheme.Surface.card.opacity(0.75), in: Circle())
                                .frame(minWidth: 44, minHeight: 44)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Collapse controls")
                        .accessibilityIdentifier("ios_studio_collapseDeckButton")
                    }

                    CreativityDetentDial(creativity: $store.creativity, isDisabled: store.isProcessing)

                    if let decoded = store.decodedImage, let plan = store.currentPlan {
                        ScrollView(.horizontal, showsIndicators: false) {
                            PreFlightRibbon(
                                inputWidth: decoded.width,
                                inputHeight: decoded.height,
                                plan: plan,
                                bitDepth: decoded.originalBitDepth,
                                hasGainMap: decoded.gainMap != nil,
                                colorSpaceLabel: store.colorSpaceLabel,
                                isRAW: store.isSourceRAW,
                                compact: false
                            )
                        }
                    } else if let history = store.openedHistoryEntry {
                        HStack(spacing: 8) {
                            Text("\(String(history.inputWidth))×\(String(history.inputHeight)) → \(String(history.outputWidth))×\(String(history.outputHeight)) · ×\(history.scale) · C\(history.creativity)")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(UpcelloTheme.Brand.prism)
                                .lineLimit(1)
                            Spacer(minLength: 4)
                            Text("\(history.format.uppercased()) \(history.bitDepth)-bit")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(UpcelloTheme.Text.secondary)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(UpcelloTheme.Surface.card, in: Capsule(style: .continuous))
                        }
                    }

                    actionButtonsRow
                }
                .padding(14)
                .upcelloGatedGlass(cornerRadius: 22, gatedFill: UpcelloTheme.Surface.stage)
                .frame(maxWidth: isCompactWidth ? .infinity : 580)
            } else {
                // Collapsed slim inspection bar
                HStack(spacing: 12) {
                    Button {
                        withAnimation(UpcelloTheme.Motion.animation(for: .spatial, reduceMotion: reduceMotion)) {
                            store.isControlDeckExpanded = true
                        }
                        IOSHaptics.selection()
                    } label: {
                        Label("\(store.scale.rawValue)× · C\(store.creativity.rawValue)", systemImage: "slider.horizontal.3")
                            .font(.subheadline.weight(.semibold).monospacedDigit())
                            .foregroundStyle(UpcelloTheme.Text.primary)
                            .padding(.horizontal, 14)
                            .frame(minHeight: 44)
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("ios_studio_expandDeckButton")

                    if store.hasExportableResult && !store.isProcessing {
                        Button {
                            store.showExportSheet = true
                        } label: {
                            Label("Export", systemImage: "square.and.arrow.up")
                                .font(.subheadline.weight(.semibold))
                                .padding(.horizontal, 14)
                                .frame(minHeight: 40)
                        }
                        .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .primary))
                        .accessibilityIdentifier("ios_studio_exportButton")
                    } else if store.isProcessing {
                        Button {
                            store.cancelActiveWork()
                        } label: {
                            Label("Pause", systemImage: "pause.fill")
                                .font(.subheadline.weight(.semibold))
                                .padding(.horizontal, 14)
                                .frame(minHeight: 40)
                        }
                        .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Status.guarded, prominence: .subtle))
                        .accessibilityIdentifier("ios_studio_pauseButton")
                    }
                }
                .padding(6)
                .upcelloGatedGlass(cornerRadius: 24, gatedFill: UpcelloTheme.Surface.stage)
            }
        }
    }

    private var actionButtonsRow: some View {
        HStack(spacing: 10) {
            if store.isProcessing {
                VStack(alignment: .leading, spacing: 4) {
                    ProgressView(
                        value: Double(store.completedTiles),
                        total: Double(max(1, store.totalTiles))
                    )
                    .tint(UpcelloTheme.Brand.prism)
                    Text("Tile \(min(store.completedTiles + 1, max(1, store.totalTiles))) of \(max(1, store.totalTiles)) · Background GPU active")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(UpcelloTheme.Text.secondary)
                }
                .frame(maxWidth: .infinity)

                Button {
                    store.cancelActiveWork()
                    IOSHaptics.warning()
                } label: {
                    Text("Pause")
                        .font(.subheadline.weight(.semibold))
                        .padding(.horizontal, 16)
                        .frame(minHeight: 44)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Status.guarded, prominence: .subtle))
                .accessibilityIdentifier("ios_studio_pauseButton")
            } else if store.decodedImage == nil && store.hasExportableResult {
                if let srcURL = store.sourceURL {
                    Button {
                        store.loadImage(from: srcURL, displayNameOverride: store.sourceFilename)
                    } label: {
                        Label("Re-Upscale", systemImage: "arrow.clockwise")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                            .frame(minHeight: 46)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.gold, prominence: .subtle))
                    .accessibilityIdentifier("ios_studio_reupscaleButton")
                }

                Button {
                    store.showExportSheet = true
                } label: {
                    Label("Export / Save", systemImage: "square.and.arrow.up")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .frame(minHeight: 46)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .primary))
                .accessibilityLabel("Export upscaled image")
                .accessibilityIdentifier("ios_studio_exportButton")
            } else {
                Button {
                    store.runPreviewCrop()
                } label: {
                    Label("Preview", systemImage: "viewfinder")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .frame(minHeight: 46)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
                .accessibilityIdentifier("ios_studio_previewButton")

                Button {
                    store.runFullUpscale()
                } label: {
                    Label(store.scale == .x1 ? "Enhance 1×" : "Upscale \(store.scale.rawValue)×", systemImage: "sparkles")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .frame(minHeight: 46)
                }
                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .primary))
                .accessibilityIdentifier("ios_studio_upscaleButton")

                if store.hasExportableResult {
                    Button {
                        store.showExportSheet = true
                    } label: {
                        Image(systemName: "square.and.arrow.up")
                            .font(.system(size: 16, weight: .semibold))
                            .frame(width: 46, height: 46)
                    }
                    .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
                    .accessibilityLabel("Export upscaled image")
                    .accessibilityIdentifier("ios_studio_exportButton")
                }
            }
        }
    }

    // MARK: - Checkpoint & Status Pills

    private func resumableCheckpointBanner(_ checkpoint: TileCheckpointManifest) -> some View {
        HStack(spacing: 10) {
            Image(systemName: "arrow.clockwise.circle.fill")
                .foregroundStyle(UpcelloTheme.Brand.gold)
            VStack(alignment: .leading, spacing: 2) {
                Text("Resume \(checkpoint.inputFilename)")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(UpcelloTheme.Text.primary)
                    .lineLimit(1)
                Text("\(checkpoint.completedTiles) of \(checkpoint.totalTiles) tiles saved on disk")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(UpcelloTheme.Text.secondary)
            }
            Spacer()
            Button("Resume") {
                store.resumeCheckpoint(checkpoint)
            }
            .font(.caption.weight(.semibold))
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(UpcelloTheme.Brand.prism.opacity(0.24), in: Capsule(style: .continuous))
            .foregroundStyle(UpcelloTheme.Text.primary)

            Button {
                store.discardCheckpoint(checkpoint)
            } label: {
                Image(systemName: "xmark")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(UpcelloTheme.Text.tertiary)
                    .frame(minWidth: 44, minHeight: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Discard saved checkpoint")
        }
        .padding(.leading, 14)
        .padding(.trailing, 4)
        .padding(.vertical, 6)
        .upcelloGatedGlass(cornerRadius: 16, gatedFill: UpcelloTheme.Surface.stage)
        .frame(maxWidth: isCompactWidth ? .infinity : 580)
    }

    private func statusPill(text: String, icon: String, tint: Color, onDismiss: (() -> Void)? = nil) -> some View {
        HStack(spacing: 8) {
            Image(systemName: icon)
                .font(.caption.weight(.semibold))
                .foregroundStyle(tint)
            Text(text)
                .font(.caption)
                .foregroundStyle(UpcelloTheme.Text.primary)
                .lineLimit(2)
            Spacer(minLength: 4)
            if let onDismiss {
                Button(action: onDismiss) {
                    Image(systemName: "xmark")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(UpcelloTheme.Text.tertiary)
                        .frame(minWidth: 44, minHeight: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Dismiss notification")
            }
        }
        .padding(.leading, 12)
        .padding(.trailing, onDismiss == nil ? 12 : 2)
        .padding(.vertical, onDismiss == nil ? 8 : 0)
        .background(UpcelloTheme.Surface.stage.opacity(0.95), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(tint.opacity(0.45), lineWidth: 0.85)
        )
        .frame(maxWidth: isCompactWidth ? .infinity : 580)
    }
}

// MARK: - IOSBottomEdgeSheet Export (`ShareLink`, Save to Photos, Save to Files)

struct IOSBottomEdgeExportSheet: View {
    @Bindable var store: IOSStudioStore
    @Environment(\.dismiss) private var dismiss

    @State private var readyShareURL: URL?

    var body: some View {
        NavigationStack {
            ZStack {
                UpcelloTheme.Surface.canvas.ignoresSafeArea()

                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        if let res = store.lastInMemoryResult {
                            HStack {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(store.sourceFilename.isEmpty ? "Upscaled Photo" : store.sourceFilename)
                                        .font(.headline)
                                        .foregroundStyle(UpcelloTheme.Text.primary)
                                        .lineLimit(1)
                                    Text("\(String(res.width))×\(String(res.height)) · \(res.summary.scale)× · Creativity \(res.summary.creativity)")
                                        .font(.caption.monospacedDigit())
                                        .foregroundStyle(UpcelloTheme.Text.secondary)
                                }
                                Spacer()
                                if res.gainMap != nil && (store.exportFormat == .heic || store.exportFormat == .jpeg) {
                                    Text("HDR Gain Map")
                                        .font(.caption2.weight(.semibold))
                                        .foregroundStyle(UpcelloTheme.Brand.gold)
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 4)
                                        .background(UpcelloTheme.Brand.gold.opacity(0.16), in: Capsule(style: .continuous))
                                }
                            }
                            .padding(14)
                            .background(UpcelloTheme.Surface.card, in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous))
                        } else if let hist = store.openedHistoryEntry {
                            HStack {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(hist.inputFilename)
                                        .font(.headline)
                                        .foregroundStyle(UpcelloTheme.Text.primary)
                                        .lineLimit(1)
                                    Text("\(String(hist.outputWidth))×\(String(hist.outputHeight)) · \(hist.scale)× · Creativity \(hist.creativity)")
                                        .font(.caption.monospacedDigit())
                                        .foregroundStyle(UpcelloTheme.Text.secondary)
                                }
                                Spacer()
                                HStack(spacing: 6) {
                                    Text("\(hist.format.uppercased()) \(hist.bitDepth)-bit")
                                        .font(.caption2.weight(.semibold))
                                        .foregroundStyle(UpcelloTheme.Brand.prism)
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 4)
                                        .background(UpcelloTheme.Brand.prism.opacity(0.16), in: Capsule(style: .continuous))
                                    if hist.preservedGainMap {
                                        Text("HDR")
                                            .font(.caption2.weight(.semibold))
                                            .foregroundStyle(UpcelloTheme.Brand.gold)
                                            .padding(.horizontal, 8)
                                            .padding(.vertical, 4)
                                            .background(UpcelloTheme.Brand.gold.opacity(0.16), in: Capsule(style: .continuous))
                                    }
                                }
                            }
                            .padding(14)
                            .background(UpcelloTheme.Surface.card, in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous))
                        }

                        if store.lastInMemoryResult != nil {
                            // Format & Metadata Controls (available when live in-memory pixels can be re-encoded)
                            VStack(alignment: .leading, spacing: 12) {
                                Text("FORMAT & METADATA")
                                    .font(.caption2.weight(.semibold))
                                    .tracking(0.85)
                                    .foregroundStyle(UpcelloTheme.Text.tertiary)

                                Picker("Format", selection: $store.exportFormat) {
                                    Text("HEIC").tag(UpcelloImageFormat.heic)
                                    Text("PNG").tag(UpcelloImageFormat.png)
                                    Text("JPEG").tag(UpcelloImageFormat.jpeg)
                                    Text("TIFF").tag(UpcelloImageFormat.tiff)
                                }
                                .pickerStyle(.segmented)
                                .accessibilityIdentifier("ios_export_formatPicker")
                                .onChange(of: store.exportFormat) { _, _ in
                                    store.invalidateStagedExport()
                                    readyShareURL = nil
                                }

                                if store.exportFormat == .png || store.exportFormat == .tiff {
                                    Picker("Bit Depth", selection: $store.exportBitDepth) {
                                        Text("8-bit").tag(8)
                                        Text("16-bit").tag(16)
                                    }
                                    .pickerStyle(.segmented)
                                    .onChange(of: store.exportBitDepth) { _, _ in
                                        store.invalidateStagedExport()
                                        readyShareURL = nil
                                    }
                                }

                                Toggle("Strip GPS Location", isOn: $store.stripGPS)
                                    .tint(UpcelloTheme.Brand.prism)
                                    .foregroundStyle(UpcelloTheme.Text.primary)
                                    .onChange(of: store.stripGPS) { _, _ in
                                        store.invalidateStagedExport()
                                        readyShareURL = nil
                                    }

                                Toggle("Include IPTC AI Provenance Tag", isOn: $store.includeIPTCDigitalSourceType)
                                    .tint(UpcelloTheme.Brand.prism)
                                    .foregroundStyle(UpcelloTheme.Text.primary)
                                    .onChange(of: store.includeIPTCDigitalSourceType) { _, _ in
                                        store.invalidateStagedExport()
                                        readyShareURL = nil
                                    }
                            }
                            .padding(14)
                            .background(UpcelloTheme.Surface.stage, in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous))
                        } else if let staged = readyShareURL ?? store.stagedExportURL {
                            let savedFmt = UpcelloImageFormat.infer(from: staged).rawValue.uppercased()
                            VStack(alignment: .leading, spacing: 6) {
                                Text("SAVED OUTPUT")
                                    .font(.caption2.weight(.semibold))
                                    .tracking(0.85)
                                    .foregroundStyle(UpcelloTheme.Text.tertiary)
                                Text("Saved as \(savedFmt). Save directly to Photos, Files, or Share without re-encoding.")
                                    .font(.caption)
                                    .foregroundStyle(UpcelloTheme.Text.secondary)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(14)
                            .background(UpcelloTheme.Surface.stage, in: RoundedRectangle(cornerRadius: UpcelloTheme.Radius.card, style: .continuous))
                        }

                        if let err = store.errorMessage {
                            HStack(spacing: 8) {
                                Image(systemName: "exclamationmark.triangle.fill")
                                    .foregroundStyle(UpcelloTheme.Status.critical)
                                Text(err)
                                    .font(.caption)
                                    .foregroundStyle(UpcelloTheme.Text.primary)
                            }
                            .padding(12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(UpcelloTheme.Surface.stage, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .strokeBorder(UpcelloTheme.Status.critical.opacity(0.45), lineWidth: 0.85)
                            )
                        }

                        // Destination Actions (iPhone + iPad safe: zero raw unanchored UIKit popovers!)
                        VStack(spacing: 10) {
                            Button {
                                Task { await store.saveResultToPhotos() }
                            } label: {
                                Label(
                                    store.savedToPhotosBanner ? "Saved to Photos" : "Save to Photos",
                                    systemImage: store.savedToPhotosBanner ? "checkmark.circle.fill" : "photo.badge.arrow.down"
                                )
                                .font(.subheadline.weight(.semibold))
                                .frame(maxWidth: .infinity)
                                .frame(minHeight: 48)
                            }
                            .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.prism, prominence: .primary))
                            .disabled(store.isExporting)
                            .accessibilityIdentifier("ios_export_savePhotosButton")

                            Button {
                                Task {
                                    if let url = await store.prepareExportFileIfNeeded() {
                                        readyShareURL = url
                                        store.showFileExporter = true
                                    }
                                }
                            } label: {
                                Label("Save to Files", systemImage: "folder.badge.plus")
                                    .font(.subheadline.weight(.semibold))
                                    .frame(maxWidth: .infinity)
                                    .frame(minHeight: 46)
                            }
                            .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.glacier, prominence: .subtle))
                            .disabled(store.isExporting)
                            .accessibilityIdentifier("ios_export_saveFilesButton")

                            if let shareURL = readyShareURL {
                                ShareLink(item: shareURL) {
                                    Label("Share…", systemImage: "square.and.arrow.up")
                                        .font(.subheadline.weight(.semibold))
                                        .frame(maxWidth: .infinity)
                                        .frame(minHeight: 46)
                                }
                                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
                                .accessibilityIdentifier("ios_export_shareButton")
                            } else {
                                Button {
                                    Task {
                                        readyShareURL = await store.prepareExportFileIfNeeded()
                                    }
                                } label: {
                                    Label(store.isExporting ? "Encoding…" : "Prepare Share Sheet", systemImage: "square.and.arrow.up")
                                        .font(.subheadline.weight(.semibold))
                                        .frame(maxWidth: .infinity)
                                        .frame(minHeight: 46)
                                }
                                .buttonStyle(LitButtonStyle(accent: UpcelloTheme.Brand.silver, prominence: .subtle))
                                .disabled(store.isExporting)
                                .accessibilityIdentifier("ios_export_shareButton")
                            }
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.top, 8)
                    .padding(.bottom, 20)
                }
            }
            .navigationTitle("Export")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .foregroundStyle(UpcelloTheme.Brand.prism)
                        .accessibilityIdentifier("ios_export_doneButton")
                }
            }
            .task {
                if readyShareURL == nil {
                    readyShareURL = await store.prepareExportFileIfNeeded()
                }
            }
            .fileExporter(
                isPresented: $store.showFileExporter,
                document: readyShareURL.map(ExportedImageFileDocument.init(fileURL:)),
                contentType: (readyShareURL.map(UpcelloImageFormat.infer(from:)) ?? store.exportFormat).utType,
                defaultFilename: readyShareURL?.lastPathComponent ?? "Upcello_Upscaled.\(store.exportFormat.rawValue)"
            ) { result in
                if case .success = result {
                    store.statusBanner = "Exported to Files."
                    IOSHaptics.success()
                } else if case .failure(let err) = result {
                    store.errorMessage = err.localizedDescription
                }
            }
        }
        .preferredColorScheme(.dark)
    }
}
