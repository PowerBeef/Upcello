// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "UpcelloRuntime",
    platforms: [
        .macOS("27.0"),
        .iOS("27.0"),
    ],
    products: [
        .library(
            name: "UpcelloEngine",
            targets: ["UpcelloEngine"]
        ),
    ],
    targets: [
        .target(
            name: "CUpcelloMetal4",
            publicHeadersPath: "include",
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("Foundation"),
            ]
        ),
        .target(
            name: "UpcelloKernels",
            exclude: ["OfflineQC"],
            resources: [
                .copy("Shaders"),
            ]
        ),
        .target(
            name: "UpcelloEngine",
            dependencies: [
                "CUpcelloMetal4",
                "UpcelloKernels",
            ],
            swiftSettings: [
                .strictMemorySafety(),
                .enableUpcomingFeature("MemberImportVisibility"),
                .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
                .enableUpcomingFeature("InferIsolatedConformances"),
            ]
        ),
        .testTarget(
            name: "UpcelloRuntimeTests",
            dependencies: ["UpcelloEngine"],
            swiftSettings: [
                .strictMemorySafety(),
                .enableUpcomingFeature("MemberImportVisibility"),
                .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
                .enableUpcomingFeature("InferIsolatedConformances"),
            ]
        ),
    ],
    cxxLanguageStandard: .cxx20
)
