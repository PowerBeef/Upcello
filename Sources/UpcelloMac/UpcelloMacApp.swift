import AppKit
import SwiftUI
import UpcelloCore
import UpcelloUI

@MainActor
final class UpcelloMacAppDelegate: NSObject, NSApplicationDelegate {
    var onOpenURLs: (([URL]) -> Void)?
    private var pendingURLs: [URL] = []

    func application(_ application: NSApplication, open urls: [URL]) {
        guard !urls.isEmpty else { return }
        if let handler = onOpenURLs {
            handler(urls)
        } else {
            pendingURLs.append(contentsOf: urls)
        }
    }

    func drainPendingURLs() -> [URL] {
        let copy = pendingURLs
        pendingURLs.removeAll()
        return copy
    }
}

@main
struct UpcelloMacApp: App {
    @NSApplicationDelegateAdaptor(UpcelloMacAppDelegate.self) private var appDelegate
    @State private var studioStore = StudioStore()

    var body: some Scene {
        WindowGroup {
            MacRootView(store: studioStore)
                .preferredColorScheme(.dark)
                .onAppear {
                    appDelegate.onOpenURLs = { urls in
                        handleIncomingURLs(urls)
                    }
                    let pending = appDelegate.drainPendingURLs()
                    if !pending.isEmpty {
                        handleIncomingURLs(pending)
                    }
                }
        }
        .handlesExternalEvents(matching: ["*"])
        .defaultSize(width: 1200, height: 760)
        .windowToolbarStyle(.unified)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Image…") {
                    studioStore.presentOpenPanel()
                }
                .keyboardShortcut("o", modifiers: .command)

                Button("Paste Image") {
                    studioStore.pasteImageFromClipboard()
                }
                .keyboardShortcut("v", modifiers: .command)

                Divider()

                Button("Export Upscaled Image…") {
                    studioStore.presentExportPanel()
                }
                .keyboardShortcut("e", modifiers: .command)
                .disabled(studioStore.resultCGImage == nil || studioStore.isProcessing)

                Button("Reveal in Finder") {
                    studioStore.revealLastExportInFinder()
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])
                .disabled(studioStore.lastExportURL == nil && studioStore.sourceURL == nil)
            }

            CommandMenu("Studio") {
                Button("Upscale Full Image") {
                    studioStore.runFullUpscale()
                }
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(studioStore.decodedImage == nil || studioStore.isAnyGPUWorkActive || !studioStore.hasReadyModel)

                Button("Preview 1-Tile Crop") {
                    studioStore.runPreviewCrop()
                }
                .keyboardShortcut("p", modifiers: [])
                .disabled(studioStore.decodedImage == nil || studioStore.isAnyGPUWorkActive || !studioStore.hasReadyModel)

                Button("Cancel Processing") {
                    studioStore.cancelInference()
                }
                .keyboardShortcut(".", modifiers: .command)
                .disabled(!studioStore.isAnyGPUWorkActive)

                Divider()

                Button("Decrease Creativity") {
                    studioStore.stepCreativity(delta: -1)
                }
                .keyboardShortcut("[", modifiers: [])
                .disabled(studioStore.isProcessing)

                Button("Increase Creativity") {
                    studioStore.stepCreativity(delta: 1)
                }
                .keyboardShortcut("]", modifiers: [])
                .disabled(studioStore.isProcessing)

                Divider()

                Button("Flicker A/B Compare") {
                    studioStore.viewport.isFlickerShowingOriginal.toggle()
                }
                .keyboardShortcut("\\", modifiers: [])
                .disabled(studioStore.resultCGImage == nil)

                Button("Toggle Tile Grid") {
                    studioStore.viewport.showTileGrid.toggle()
                }
                .keyboardShortcut("g", modifiers: [])
                .disabled(studioStore.decodedImage == nil)

                Button("Zoom to Fit") {
                    studioStore.viewport.resetView()
                }
                .keyboardShortcut("0", modifiers: .command)
                .disabled(studioStore.decodedImage == nil)

                Button("Zoom to 1:1 Physical Pixels") {
                    let size = CGSize(
                        width: CGFloat(studioStore.resultCGImage?.width ?? studioStore.sourceCGImage?.width ?? 0),
                        height: CGFloat(studioStore.resultCGImage?.height ?? studioStore.sourceCGImage?.height ?? 0)
                    )
                    studioStore.viewport.applyZoomPreset(
                        .oneToOne,
                        imagePixelSize: size,
                        viewportPointSize: CGSize(width: 960, height: 640),
                        backingScaleFactor: NSScreen.main?.backingScaleFactor ?? 2.0
                    )
                }
                .keyboardShortcut("1", modifiers: .command)
                .disabled(studioStore.decodedImage == nil)
            }
        }
    }

    @MainActor
    private func handleIncomingURLs(_ urls: [URL]) {
        let imageURLs = urls.filter { UpcelloImageIO.supportedImageExtensions.contains($0.pathExtension.lowercased()) }
        if imageURLs.count == 1, let single = imageURLs.first {
            studioStore.loadImage(from: single)
        } else if imageURLs.count > 1 {
            studioStore.addBatchURLs(imageURLs)
            studioStore.selectedDestination = .batch
        }
    }
}
