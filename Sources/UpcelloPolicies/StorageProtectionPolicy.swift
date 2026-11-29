import Foundation

public struct BackupExclusionAuditResult: Codable, Equatable, Sendable {
    public let inspectedCount: Int
    public let updatedCount: Int
    public let failedPaths: [String]

    public var succeeded: Bool { failedPaths.isEmpty }
}

/// Enforces App Store Guideline 2.23 (`URLResourceValues.isExcludedFromBackup = true`)
/// on re-downloadable model weights, Metal 4 PSO archives, and intermediate tile checkpoints.
public enum StorageProtectionPolicy {
    @discardableResult
    public static func excludeFromBackup(at url: URL) throws -> Bool {
        var mutableURL = url
        let current = try? mutableURL.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup
        if current == true {
            return false
        }
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try mutableURL.setResourceValues(values)
        return true
    }

    public static func isExcludedFromBackup(at url: URL) -> Bool {
        (try? url.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup) ?? false
    }

    /// Recursively enforces `isExcludedFromBackup = true` on a directory and all its descendants.
    /// Call on creation and on every app launch for `Models/`, `pso-archives/`, and `checkpoints/`.
    public static func enforceRecursiveBackupExclusion(at rootDirectory: URL) -> BackupExclusionAuditResult {
        let fm = FileManager.default
        guard fm.fileExists(atPath: rootDirectory.path) else {
            return BackupExclusionAuditResult(inspectedCount: 0, updatedCount: 0, failedPaths: [])
        }
        var inspected = 0
        var updated = 0
        var failed: [String] = []

        func mark(_ url: URL) {
            inspected += 1
            do {
                if try excludeFromBackup(at: url) {
                    updated += 1
                }
            } catch {
                failed.append(url.path)
            }
        }

        mark(rootDirectory)
        if let enumerator = fm.enumerator(
            at: rootDirectory,
            includingPropertiesForKeys: [.isExcludedFromBackupKey],
            options: []
        ) {
            for case let childURL as URL in enumerator {
                mark(childURL)
            }
        }
        return BackupExclusionAuditResult(inspectedCount: inspected, updatedCount: updated, failedPaths: failed)
    }

    public static func availableStorageBytes(at url: URL) -> UInt64 {
        let fm = FileManager.default
        var target = url.standardizedFileURL
        while !fm.fileExists(atPath: target.path) {
            let parent = target.deletingLastPathComponent()
            if parent.path == target.path { break }
            target = parent
        }
        let keys: Set<URLResourceKey> = [
            .volumeAvailableCapacityForImportantUsageKey,
            .volumeAvailableCapacityKey,
        ]
        guard let values = try? target.resourceValues(forKeys: keys) else {
            return 0
        }
        if let important = values.volumeAvailableCapacityForImportantUsage, important > 0 {
            return UInt64(important)
        }
        if let avail = values.volumeAvailableCapacity, avail > 0 {
            return UInt64(avail)
        }
        return 0
    }
}
