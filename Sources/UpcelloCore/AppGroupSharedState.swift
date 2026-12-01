import Foundation
import UpcelloPolicies

/// Shared App Group container paths (`group.com.patricedery.upcello`) used by `UpcelloiOS`,
/// `UpcelloShare`, and `UpcelloWidgets`, with automatic `Guideline 2.23` backup exclusion.
public enum UpcelloAppGroup {
    public static let identifier = "group.com.patricedery.upcello"
    public static let urlScheme = "upcello"

    public static func containerRootURL() -> URL {
        let fm = FileManager.default
        #if os(iOS)
        if let group = fm.containerURL(forSecurityApplicationGroupIdentifier: identifier) {
            return group
        }
        #endif
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        return appSupport.appendingPathComponent("Upcello", isDirectory: true)
    }

    public static func checkpointsDirectory() -> URL {
        containerRootURL().appendingPathComponent("Checkpoints", isDirectory: true)
    }

    public static func shareInboxDirectory() -> URL {
        containerRootURL().appendingPathComponent("Inbox", isDirectory: true)
    }

    public static func widgetDirectory() -> URL {
        containerRootURL().appendingPathComponent("Widget", isDirectory: true)
    }

    public static func exportsStagingDirectory() -> URL {
        containerRootURL().appendingPathComponent("Exports", isDirectory: true)
    }

    /// Enforces Guideline 2.23 (`isExcludedFromBackup = true`) across all regenerable / staging App Group dirs.
    public static func enforceAllStorageExclusions() {
        let fm = FileManager.default
        let dirs = [
            checkpointsDirectory(),
            shareInboxDirectory(),
            widgetDirectory(),
            exportsStagingDirectory(),
        ]
        for dir in dirs {
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
            _ = StorageProtectionPolicy.enforceRecursiveBackupExclusion(at: dir)
        }
    }
}

/// Lightweight handoff payload written by `UpcelloShare` (`<= 120 MiB` memory cap) into the App Group
/// container and picked up by `UpcelloiOS` via `upcello://import/<batchID>`.
public struct UpcelloShareInboxItem: Codable, Equatable, Identifiable, Sendable {
    public let id: UUID
    public let originalFilename: String
    public let relativeFilePath: String
    public let pixelWidth: Int
    public let pixelHeight: Int
    public let byteCount: UInt64
    public let createdAt: Date

    public init(
        id: UUID = UUID(),
        originalFilename: String,
        relativeFilePath: String,
        pixelWidth: Int,
        pixelHeight: Int,
        byteCount: UInt64,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.originalFilename = originalFilename
        self.relativeFilePath = relativeFilePath
        self.pixelWidth = pixelWidth
        self.pixelHeight = pixelHeight
        self.byteCount = byteCount
        self.createdAt = createdAt
    }
}

public struct UpcelloShareInboxBatch: Codable, Equatable, Identifiable, Sendable {
    public let id: UUID
    public let createdAt: Date
    public let items: [UpcelloShareInboxItem]

    public init(id: UUID = UUID(), createdAt: Date = Date(), items: [UpcelloShareInboxItem]) {
        self.id = id
        self.createdAt = createdAt
        self.items = items
    }
}

/// Manages streaming image handoffs from `UpcelloShare` into `UpcelloiOS`.
public enum UpcelloShareInboxStore {
    public static func manifestURL(for batchID: UUID, root: URL = UpcelloAppGroup.shareInboxDirectory()) -> URL {
        root.appendingPathComponent("batch-\(batchID.uuidString).json", isDirectory: false)
    }

    public static func saveBatch(_ batch: UpcelloShareInboxBatch, root: URL = UpcelloAppGroup.shareInboxDirectory()) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: root)
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        let data = try enc.encode(batch)
        let url = manifestURL(for: batch.id, root: root)
        try data.write(to: url, options: .atomic)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: url)
    }

    private static func normalizedPath(_ url: URL) -> String {
        url.resolvingSymlinksInPath().standardizedFileURL.path
    }

    public static func consumeBatch(id: UUID, root: URL = UpcelloAppGroup.shareInboxDirectory()) -> [URL] {
        let fm = FileManager.default
        let url = manifestURL(for: id, root: root)
        guard let data = try? Data(contentsOf: url) else { return [] }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        guard let batch = try? dec.decode(UpcelloShareInboxBatch.self, from: data) else { return [] }
        let now = Date()
        let resolvedURLs: [URL] = batch.items.compactMap { item in
            let resolved = root.appendingPathComponent(item.relativeFilePath, isDirectory: false)
            guard fm.fileExists(atPath: resolved.path) else { return nil }
            try? fm.setAttributes([.modificationDate: now], ofItemAtPath: resolved.path)
            return resolved
        }
        try? fm.removeItem(at: url)
        return resolvedURLs
    }

    public static func consumeAllPendingBatches(root: URL = UpcelloAppGroup.shareInboxDirectory()) -> [URL] {
        let fm = FileManager.default
        guard let files = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.contentModificationDateKey], options: [.skipsHiddenFiles]) else {
            return []
        }
        let batchFiles = files
            .filter { $0.lastPathComponent.hasPrefix("batch-") && $0.pathExtension == "json" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        let now = Date()
        var urls: [URL] = []
        for bf in batchFiles {
            guard let data = try? Data(contentsOf: bf),
                  let batch = try? dec.decode(UpcelloShareInboxBatch.self, from: data) else {
                continue
            }
            for item in batch.items {
                let resolved = root.appendingPathComponent(item.relativeFilePath, isDirectory: false)
                if fm.fileExists(atPath: resolved.path) {
                    try? fm.setAttributes([.modificationDate: now], ofItemAtPath: resolved.path)
                    urls.append(resolved)
                }
            }
            try? fm.removeItem(at: bf)
        }
        return urls
    }

    public static func pruneOldFiles(olderThanHours hours: Int = 24, root: URL = UpcelloAppGroup.shareInboxDirectory()) {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.contentModificationDateKey], options: [.skipsHiddenFiles]) else {
            return
        }
        let cutoff = Date().addingTimeInterval(-Double(max(1, hours)) * 3600.0)

        // Parse any pending `batch-*.json` manifests first so staged payloads referenced by an
        // unconsumed manifest are never deleted even if their original filesystem mtime is > 24h old.
        var protectedPaths: Set<String> = []
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        for url in items where url.lastPathComponent.hasPrefix("batch-") && url.pathExtension == "json" {
            guard let data = try? Data(contentsOf: url),
                  let batch = try? dec.decode(UpcelloShareInboxBatch.self, from: data) else {
                continue
            }
            for item in batch.items {
                let referenced = root.appendingPathComponent(item.relativeFilePath, isDirectory: false)
                protectedPaths.insert(normalizedPath(referenced))
            }
        }

        for url in items {
            if protectedPaths.contains(normalizedPath(url)) {
                continue
            }
            if let mod = try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate,
               mod < cutoff {
                try? fm.removeItem(at: url)
            }
        }
    }
}

/// Lightweight status snapshot read by `UpcelloWidgets` (zero SwiftData or Metal overhead in widget extension).
public struct UpcelloWidgetStatusSnapshot: Codable, Equatable, Sendable {
    public let updatedAt: Date
    public let installedTierName: String?
    public let installedModelCount: Int
    public let lastFilename: String?
    public let lastInputDimensions: String?
    public let lastOutputDimensions: String?
    public let lastScale: Int?
    public let lastDurationSeconds: Double?
    public let activeJobTitle: String?
    public let activeCompletedTiles: Int
    public let activeTotalTiles: Int
    public let resumableCheckpointCount: Int

    public init(
        updatedAt: Date = Date(),
        installedTierName: String? = nil,
        installedModelCount: Int = 0,
        lastFilename: String? = nil,
        lastInputDimensions: String? = nil,
        lastOutputDimensions: String? = nil,
        lastScale: Int? = nil,
        lastDurationSeconds: Double? = nil,
        activeJobTitle: String? = nil,
        activeCompletedTiles: Int = 0,
        activeTotalTiles: Int = 0,
        resumableCheckpointCount: Int = 0
    ) {
        self.updatedAt = updatedAt
        self.installedTierName = installedTierName
        self.installedModelCount = installedModelCount
        self.lastFilename = lastFilename
        self.lastInputDimensions = lastInputDimensions
        self.lastOutputDimensions = lastOutputDimensions
        self.lastScale = lastScale
        self.lastDurationSeconds = lastDurationSeconds
        self.activeJobTitle = activeJobTitle
        self.activeCompletedTiles = activeCompletedTiles
        self.activeTotalTiles = activeTotalTiles
        self.resumableCheckpointCount = resumableCheckpointCount
    }

    public static func statusFileURL(root: URL = UpcelloAppGroup.widgetDirectory()) -> URL {
        root.appendingPathComponent("status.json", isDirectory: false)
    }

    public static func save(_ snapshot: UpcelloWidgetStatusSnapshot, root: URL = UpcelloAppGroup.widgetDirectory()) {
        let fm = FileManager.default
        try? fm.createDirectory(at: root, withIntermediateDirectories: true)
        _ = try? StorageProtectionPolicy.excludeFromBackup(at: root)
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        if let data = try? enc.encode(snapshot) {
            let url = statusFileURL(root: root)
            try? data.write(to: url, options: .atomic)
            _ = try? StorageProtectionPolicy.excludeFromBackup(at: url)
        }
    }

    public static func load(root: URL = UpcelloAppGroup.widgetDirectory()) -> UpcelloWidgetStatusSnapshot {
        let url = statusFileURL(root: root)
        guard let data = try? Data(contentsOf: url) else {
            return UpcelloWidgetStatusSnapshot()
        }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        return (try? dec.decode(UpcelloWidgetStatusSnapshot.self, from: data)) ?? UpcelloWidgetStatusSnapshot()
    }
}
