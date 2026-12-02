import CoreGraphics
import Foundation
import ImageIO
import SwiftUI
import UIKit
import UniformTypeIdentifiers
import UpcelloCore
import UpcelloPolicies

/// Low-memory (`<= 120 MiB` cap) Share Extension that streams shared images straight into the
/// App Group inbox (`group.com.patricedery.upcello/Inbox/`) using `CGImageSource` header-only
/// probing (zero full-resolution pixel decoding) and hands off to `UpcelloiOS`.
@objc(ShareViewController)
final class ShareViewController: UIViewController {
    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = UIColor(red: 0.086, green: 0.094, blue: 0.137, alpha: 1.0)

        let host = UIHostingController(
            rootView: ShareExtensionRootView(
                extensionContextProvider: { [weak self] in self?.extensionContext },
                onComplete: { [weak self] deepLinkURL in
                    guard let self else { return }
                    if let url = deepLinkURL {
                        self.extensionContext?.open(url) { [weak vc = self] _ in
                            Task { @MainActor in
                                vc?.extensionContext?.completeRequest(returningItems: nil)
                            }
                        }
                    } else {
                        self.extensionContext?.completeRequest(returningItems: nil)
                    }
                },
                onCancel: { [weak self] in
                    self?.extensionContext?.cancelRequest(
                        withError: NSError(domain: "com.patricedery.upcello.share", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cancelled"])
                    )
                }
            )
        )
        addChild(host)
        host.view.translatesAutoresizingMaskIntoConstraints = false
        host.view.backgroundColor = .clear
        view.addSubview(host.view)
        NSLayoutConstraint.activate([
            host.view.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            host.view.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            host.view.topAnchor.constraint(equalTo: view.topAnchor),
            host.view.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])
        host.didMove(toParent: self)
    }
}

private struct ShareExtensionRootView: View {
    let extensionContextProvider: () -> NSExtensionContext?
    let onComplete: (URL?) -> Void
    let onCancel: () -> Void

    @State private var isStaging = true
    @State private var stagedItems: [UpcelloShareInboxItem] = []
    @State private var previewThumb: CGImage?
    @State private var batchID = UUID()
    @State private var errorMessage: String?

    var body: some View {
        ZStack {
            LinearGradient(
                colors: [
                    Color(red: 0.086, green: 0.094, blue: 0.137),
                    Color(red: 0.038, green: 0.044, blue: 0.056),
                ],
                startPoint: .top,
                endPoint: .bottom
            )
            .ignoresSafeArea()

            VStack(spacing: 20) {
                HStack {
                    Text("Send to Upcello")
                        .font(.system(.headline, design: .rounded, weight: .semibold))
                        .foregroundStyle(Color(red: 0.95, green: 0.94, blue: 0.92))
                    Spacer()
                    Button("Cancel", action: onCancel)
                        .font(.subheadline)
                        .foregroundStyle(Color(red: 0.78, green: 0.76, blue: 0.72))
                }

                if isStaging {
                    VStack(spacing: 12) {
                        ProgressView()
                            .tint(Color(red: 0.478, green: 0.769, blue: 0.729))
                        Text("Preparing original photo without recompression…")
                            .font(.caption)
                            .foregroundStyle(Color(red: 0.78, green: 0.76, blue: 0.72))
                    }
                    .frame(maxWidth: .infinity, minHeight: 160)
                } else if let errorMessage {
                    VStack(spacing: 10) {
                        Image(systemName: "exclamationmark.triangle")
                            .font(.title2)
                            .foregroundStyle(Color(red: 0.85, green: 0.50, blue: 0.50))
                        Text(errorMessage)
                            .font(.subheadline)
                            .multilineTextAlignment(.center)
                            .foregroundStyle(Color(red: 0.78, green: 0.76, blue: 0.72))
                    }
                    .frame(maxWidth: .infinity, minHeight: 160)
                } else {
                    VStack(spacing: 14) {
                        if let thumb = previewThumb {
                            Image(decorative: thumb, scale: 2.0)
                                .resizable()
                                .scaledToFit()
                                .frame(maxHeight: 160)
                                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                                        .strokeBorder(Color.white.opacity(0.12), lineWidth: 0.8)
                                )
                        }

                        if let first = stagedItems.first {
                            Text(stagedItems.count == 1 ? first.originalFilename : "\(stagedItems.count) photos ready")
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(Color(red: 0.95, green: 0.94, blue: 0.92))
                                .lineLimit(1)

                            Text("\(first.pixelWidth)×\(first.pixelHeight) · Original quality preserved")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(Color(red: 0.478, green: 0.769, blue: 0.729))
                        }
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity)
                    .background(
                        Color(red: 0.110, green: 0.118, blue: 0.149),
                        in: RoundedRectangle(cornerRadius: 18, style: .continuous)
                    )

                    Button {
                        let deepLink = URL(string: "\(UpcelloAppGroup.urlScheme)://import/\(batchID.uuidString)")
                        onComplete(deepLink)
                    } label: {
                        Text(stagedItems.count == 1 ? "Open in Upcello" : "Queue \(stagedItems.count) Photos in Upcello")
                            .font(.headline.weight(.semibold))
                            .foregroundStyle(Color(red: 0.06, green: 0.07, blue: 0.09))
                            .frame(maxWidth: .infinity)
                            .frame(minHeight: 50)
                            .background(
                                Color(red: 0.478, green: 0.769, blue: 0.729),
                                in: Capsule(style: .continuous)
                            )
                    }
                    .buttonStyle(.plain)
                }

                Spacer(minLength: 0)
            }
            .padding(20)
        }
        .preferredColorScheme(.dark)
        .task {
            await stageSharedAttachments()
        }
    }

    private func stageSharedAttachments() async {
        guard let context = extensionContextProvider() else {
            errorMessage = "No shared attachment context found."
            isStaging = false
            return
        }
        let items = (context.inputItems as? [NSExtensionItem]) ?? []
        let providers = items.flatMap { $0.attachments ?? [] }
            .filter { $0.hasItemConformingToTypeIdentifier(UTType.image.identifier) }

        guard !providers.isEmpty else {
            errorMessage = "No supported image attachments were provided."
            isStaging = false
            return
        }

        let inboxDir = UpcelloAppGroup.shareInboxDirectory()
        try? FileManager.default.createDirectory(at: inboxDir, withIntermediateDirectories: true)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: inboxDir)

        var collected: [UpcelloShareInboxItem] = []
        var firstThumb: CGImage?

        for provider in providers.prefix(10) {
            if let staged = await ShareAttachmentStager.streamProviderToInbox(provider: provider, inboxDir: inboxDir) {
                if firstThumb == nil {
                    let thumbURL = inboxDir.appendingPathComponent(staged.relativeFilePath)
                    firstThumb = await Task.detached(priority: .userInitiated) {
                        ShareAttachmentStager.makeTinyPreviewThumbnail(at: thumbURL)
                    }.value
                }
                collected.append(staged)
            }
        }

        guard !collected.isEmpty else {
            errorMessage = "Could not import the shared image."
            isStaging = false
            return
        }

        let batch = UpcelloShareInboxBatch(id: batchID, items: collected)
        do {
            try UpcelloShareInboxStore.saveBatch(batch, root: inboxDir)
            stagedItems = collected
            previewThumb = firstThumb
            isStaging = false
        } catch {
            errorMessage = "Could not stage image for Upcello: \(error.localizedDescription)"
            isStaging = false
        }
    }
}

/// Non-isolated Share Extension attachment stager so `NSItemProvider.loadFileRepresentation`
/// callbacks and ImageIO thumbnail decoding never inherit `@MainActor` isolation under Swift 6.
private enum ShareAttachmentStager {
    /// Streams image bytes straight to disk via `loadFileRepresentation` without loading decoded bitmaps into RAM.
    static func streamProviderToInbox(provider: NSItemProvider, inboxDir: URL) async -> UpcelloShareInboxItem? {
        await withCheckedContinuation { continuation in
            _ = provider.loadFileRepresentation(forTypeIdentifier: UTType.image.identifier) { tempURL, _ in
                guard let tempURL else {
                    continuation.resume(returning: nil)
                    return
                }
                let ext = tempURL.pathExtension.isEmpty ? "heic" : tempURL.pathExtension
                let relName = "share_\(UUID().uuidString).\(ext)"
                let destURL = inboxDir.appendingPathComponent(relName, isDirectory: false)
                do {
                    try FileManager.default.copyItem(at: tempURL, to: destURL)
                    try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: destURL.path)
                    _ = try? StorageProtectionPolicy.excludeFromBackup(at: destURL)
                    let dims = UpcelloImageIO.probeDimensions(url: destURL) ?? PixelSize(width: 0, height: 0)
                    let attrs = try? FileManager.default.attributesOfItem(atPath: destURL.path)
                    let size = (attrs?[.size] as? UInt64) ?? 0
                    let item = UpcelloShareInboxItem(
                        originalFilename: tempURL.lastPathComponent,
                        relativeFilePath: relName,
                        pixelWidth: dims.width,
                        pixelHeight: dims.height,
                        byteCount: size
                    )
                    continuation.resume(returning: item)
                } catch {
                    continuation.resume(returning: nil)
                }
            }
        }
    }

    /// Bounded <= 320 px thumbnail via ImageIO (uses < 1 MiB RAM vs full-resolution decode).
    static func makeTinyPreviewThumbnail(at url: URL) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 320,
            kCGImageSourceShouldCacheImmediately: false,
        ]
        return CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)
    }
}
