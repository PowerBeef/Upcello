import Foundation

public struct PixelSize: Codable, Equatable, Sendable {
    public let width: Int
    public let height: Int

    public init(width: Int, height: Int) {
        self.width = max(1, width)
        self.height = max(1, height)
    }
}

public struct PlannedTile: Codable, Equatable, Sendable {
    public let index: Int
    public let row: Int
    public let column: Int
    public let lqOriginX: Int
    public let lqOriginY: Int
    public let hrOriginX: Int
    public let hrOriginY: Int
    public let clampTopHalf: Bool
    public let clampBottomHalf: Bool
    public let clampLeftHalf: Bool
    public let clampRightHalf: Bool
}

public struct TileGridPlan: Codable, Equatable, Sendable {
    public let originalInputSize: PixelSize
    public let workingInputSize: PixelSize
    public let paddedInputSize: PixelSize
    public let outputSize: PixelSize
    public let scale: Int
    public let wasDownscaledForOutputCap: Bool
    public let rows: Int
    public let columns: Int
    public let tiles: [PlannedTile]

    public var totalTiles: Int { tiles.count }
}

public enum TileGridPlanner {
    public static let hrTileSize = 1024
    public static let hrTileStride = 768
    public static let defaultMaxOutputSide = 8192

    /// Matches upstream `tiling.py:tile_positions(length, tile_size, stride)`.
    public static func tilePositions(length: Int, tileSize: Int, stride: Int) -> [Int] {
        guard length > tileSize else { return [0] }
        let safeStride = max(1, stride)
        var positions: [Int] = []
        var cursor = 0
        while cursor < length - tileSize {
            positions.append(cursor)
            cursor += safeStride
        }
        if let last = positions.last {
            if last + tileSize < length {
                positions.append(length - tileSize)
            }
        } else {
            positions.append(length - tileSize)
        }
        return positions
    }

    public static func plan(
        inputSize: PixelSize,
        scale: Int,
        maxOutputSide: Int = defaultMaxOutputSide
    ) -> TileGridPlan {
        let clampedScale: Int
        switch scale {
        case 1: clampedScale = 1
        case 2: clampedScale = 2
        default: clampedScale = 4
        }
        let maxInputSide = max(1, maxOutputSide / clampedScale)
        let longestSide = max(inputSize.width, inputSize.height)

        let workingSize: PixelSize
        let downscaled: Bool
        if longestSide > maxInputSide {
            let ratio = Double(maxInputSide) / Double(longestSide)
            workingSize = PixelSize(
                width: min(maxInputSide, max(1, Int((Double(inputSize.width) * ratio).rounded()))),
                height: min(maxInputSide, max(1, Int((Double(inputSize.height) * ratio).rounded())))
            )
            downscaled = true
        } else {
            workingSize = inputSize
            downscaled = false
        }

        let lqTileSize = hrTileSize / clampedScale
        let lqStride = max(1, (lqTileSize * 3) / 4)
        let paddedSize = PixelSize(
            width: max(workingSize.width, lqTileSize),
            height: max(workingSize.height, lqTileSize)
        )

        let ys = tilePositions(length: paddedSize.height, tileSize: lqTileSize, stride: lqStride)
        let xs = tilePositions(length: paddedSize.width, tileSize: lqTileSize, stride: lqStride)

        var planned: [PlannedTile] = []
        planned.reserveCapacity(ys.count * xs.count)
        var idx = 0
        for (r, topLQ) in ys.enumerated() {
            for (c, leftLQ) in xs.enumerated() {
                planned.append(
                    PlannedTile(
                        index: idx,
                        row: r,
                        column: c,
                        lqOriginX: leftLQ,
                        lqOriginY: topLQ,
                        hrOriginX: leftLQ * clampedScale,
                        hrOriginY: topLQ * clampedScale,
                        clampTopHalf: r == 0,
                        clampBottomHalf: r == ys.count - 1,
                        clampLeftHalf: c == 0,
                        clampRightHalf: c == xs.count - 1
                    )
                )
                idx += 1
            }
        }

        return TileGridPlan(
            originalInputSize: inputSize,
            workingInputSize: workingSize,
            paddedInputSize: paddedSize,
            outputSize: PixelSize(
                width: workingSize.width * clampedScale,
                height: workingSize.height * clampedScale
            ),
            scale: clampedScale,
            wasDownscaledForOutputCap: downscaled,
            rows: ys.count,
            columns: xs.count,
            tiles: planned
        )
    }
}
