import Foundation
import SwiftData

public enum UpcelloSchemaV1: VersionedSchema {
    public static let versionIdentifier = Schema.Version(1, 0, 0)

    public static var models: [any PersistentModel.Type] {
        [UpscaleHistoryRecord.self]
    }

    @Model
    public final class UpscaleHistoryRecord {
        @Attribute(.unique) public var id: UUID
        public var createdAt: Date
        public var inputFilename: String
        public var inputPath: String
        public var outputPath: String
        public var inputWidth: Int
        public var inputHeight: Int
        public var outputWidth: Int
        public var outputHeight: Int
        public var scale: Int
        public var creativity: Int
        public var modelTierID: String
        public var format: String
        public var bitDepth: Int
        public var totalTiles: Int
        public var totalGpuMilliseconds: Double
        public var totalWallMilliseconds: Double
        public var preservedGainMap: Bool
        public var strippedGPS: Bool

        public init(
            id: UUID = UUID(),
            createdAt: Date = Date(),
            inputFilename: String,
            inputPath: String,
            outputPath: String,
            inputWidth: Int,
            inputHeight: Int,
            outputWidth: Int,
            outputHeight: Int,
            scale: Int,
            creativity: Int,
            modelTierID: String,
            format: String,
            bitDepth: Int,
            totalTiles: Int,
            totalGpuMilliseconds: Double,
            totalWallMilliseconds: Double,
            preservedGainMap: Bool = false,
            strippedGPS: Bool = false
        ) {
            self.id = id
            self.createdAt = createdAt
            self.inputFilename = inputFilename
            self.inputPath = inputPath
            self.outputPath = outputPath
            self.inputWidth = inputWidth
            self.inputHeight = inputHeight
            self.outputWidth = outputWidth
            self.outputHeight = outputHeight
            self.scale = scale
            self.creativity = creativity
            self.modelTierID = modelTierID
            self.format = format
            self.bitDepth = bitDepth
            self.totalTiles = totalTiles
            self.totalGpuMilliseconds = totalGpuMilliseconds
            self.totalWallMilliseconds = totalWallMilliseconds
            self.preservedGainMap = preservedGainMap
            self.strippedGPS = strippedGPS
        }
    }
}

public enum UpcelloMigrationPlan: SchemaMigrationPlan {
    public static var schemas: [any VersionedSchema.Type] {
        [UpcelloSchemaV1.self]
    }

    public static var stages: [MigrationStage] {
        []
    }
}

public struct UpscaleHistoryEntrySnapshot: Codable, Equatable, Identifiable, Sendable {
    public let id: UUID
    public let createdAt: Date
    public let inputFilename: String
    public let inputPath: String
    public let outputPath: String
    public let inputWidth: Int
    public let inputHeight: Int
    public let outputWidth: Int
    public let outputHeight: Int
    public let scale: Int
    public let creativity: Int
    public let modelTierID: String
    public let format: String
    public let bitDepth: Int
    public let totalTiles: Int
    public let totalGpuMilliseconds: Double
    public let totalWallMilliseconds: Double
    public let preservedGainMap: Bool
    public let strippedGPS: Bool
}

public actor UpcelloHistoryStore {
    private let container: ModelContainer

    public init(inMemory: Bool = false, storeURL: URL? = nil) throws {
        let schema = Schema(versionedSchema: UpcelloSchemaV1.self)
        let config: ModelConfiguration
        if inMemory {
            config = ModelConfiguration(schema: schema, isStoredInMemoryOnly: true)
        } else if let url = storeURL {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            config = ModelConfiguration(schema: schema, url: url)
        } else {
            let defaultURL = Self.defaultStoreURL()
            try FileManager.default.createDirectory(at: defaultURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            config = ModelConfiguration(schema: schema, url: defaultURL)
        }
        self.container = try ModelContainer(
            for: schema,
            migrationPlan: UpcelloMigrationPlan.self,
            configurations: [config]
        )
    }

    public static func defaultStoreURL() -> URL {
        let fm = FileManager.default
        #if os(iOS)
        if let group = fm.containerURL(forSecurityApplicationGroupIdentifier: "group.com.patricedery.upcello") {
            return group.appendingPathComponent("History/upcello-history.store")
        }
        #endif
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        return appSupport
            .appendingPathComponent("Upcello", isDirectory: true)
            .appendingPathComponent("History", isDirectory: true)
            .appendingPathComponent("upcello-history.store")
    }

    @discardableResult
    public func record(from summary: UpcelloFileUpscaleSummary, modelTierID: String, strippedGPS: Bool = false) throws -> UUID {
        let ctx = ModelContext(container)
        let item = UpcelloSchemaV1.UpscaleHistoryRecord(
            inputFilename: URL(fileURLWithPath: summary.inputPath).lastPathComponent,
            inputPath: summary.inputPath,
            outputPath: summary.outputPath,
            inputWidth: summary.inputWidth,
            inputHeight: summary.inputHeight,
            outputWidth: summary.outputWidth,
            outputHeight: summary.outputHeight,
            scale: summary.scale,
            creativity: summary.creativity,
            modelTierID: modelTierID,
            format: summary.format,
            bitDepth: summary.bitDepth,
            totalTiles: summary.totalTiles,
            totalGpuMilliseconds: summary.totalGpuMilliseconds,
            totalWallMilliseconds: summary.totalWallMilliseconds,
            preservedGainMap: summary.preservedGainMap,
            strippedGPS: strippedGPS
        )
        ctx.insert(item)
        try ctx.save()
        return item.id
    }

    public func fetchRecent(limit: Int = 100) throws -> [UpscaleHistoryEntrySnapshot] {
        let ctx = ModelContext(container)
        var desc = FetchDescriptor<UpcelloSchemaV1.UpscaleHistoryRecord>(
            sortBy: [SortDescriptor(\.createdAt, order: .reverse)]
        )
        desc.fetchLimit = limit
        let rows = try ctx.fetch(desc)
        return rows.map { r in
            UpscaleHistoryEntrySnapshot(
                id: r.id,
                createdAt: r.createdAt,
                inputFilename: r.inputFilename,
                inputPath: r.inputPath,
                outputPath: r.outputPath,
                inputWidth: r.inputWidth,
                inputHeight: r.inputHeight,
                outputWidth: r.outputWidth,
                outputHeight: r.outputHeight,
                scale: r.scale,
                creativity: r.creativity,
                modelTierID: r.modelTierID,
                format: r.format,
                bitDepth: r.bitDepth,
                totalTiles: r.totalTiles,
                totalGpuMilliseconds: r.totalGpuMilliseconds,
                totalWallMilliseconds: r.totalWallMilliseconds,
                preservedGainMap: r.preservedGainMap,
                strippedGPS: r.strippedGPS
            )
        }
    }

    public func updateOutputPath(id: UUID, outputPath: String, format: String, bitDepth: Int) throws {
        let ctx = ModelContext(container)
        let pred = #Predicate<UpcelloSchemaV1.UpscaleHistoryRecord> { $0.id == id }
        var desc = FetchDescriptor<UpcelloSchemaV1.UpscaleHistoryRecord>(predicate: pred)
        desc.fetchLimit = 1
        guard let record = try ctx.fetch(desc).first else { return }
        record.outputPath = outputPath
        record.format = format
        record.bitDepth = bitDepth
        try ctx.save()
    }

    public func delete(id: UUID) throws {
        let ctx = ModelContext(container)
        let pred = #Predicate<UpcelloSchemaV1.UpscaleHistoryRecord> { $0.id == id }
        try ctx.delete(model: UpcelloSchemaV1.UpscaleHistoryRecord.self, where: pred)
        try ctx.save()
    }
}
