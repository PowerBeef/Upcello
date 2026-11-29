import Foundation

public enum UpcelloKernelSourceError: Error, Sendable {
    case missingShaderResource(String)
}

public enum UpcelloKernelLibrary {
    private static let resourceBundleName = "UpcelloRuntime_UpcelloKernels.bundle"

    /// Locates the `UpcelloRuntime_UpcelloKernels.bundle` safely across app bundles, symlinked
    /// CLI binaries (`/usr/local/bin/upcello` -> `Upcello.app/Contents/Helpers/upcello`),
    /// standalone CLI payloads, and SwiftPM test runners without triggering `Bundle.module`'s
    /// fatalError when launched through a symlink.
    private static func resolvedResourceBundle() -> Bundle {
        var candidates: [URL] = []

        if let exeURL = Bundle.main.executableURL?.resolvingSymlinksInPath() {
            let exeDir = exeURL.deletingLastPathComponent()
            candidates.append(exeDir.appendingPathComponent(resourceBundleName))
            candidates.append(
                exeDir
                    .deletingLastPathComponent()
                    .appendingPathComponent("Resources")
                    .appendingPathComponent(resourceBundleName)
            )
        }
        if let resURL = Bundle.main.resourceURL {
            candidates.append(resURL.appendingPathComponent(resourceBundleName))
        }
        candidates.append(Bundle.main.bundleURL.appendingPathComponent(resourceBundleName))

        for candidate in candidates {
            if let bundle = Bundle(url: candidate) {
                return bundle
            }
        }
        return Bundle.module
    }

    public static func precompiledMetallibURL() -> URL? {
        let bundle = resolvedResourceBundle()
        if let url = bundle.url(forResource: "UpcelloKernels", withExtension: "metallib", subdirectory: "Shaders") {
            return url
        }
        if let url = bundle.url(forResource: "UpcelloKernels", withExtension: "metallib") {
            return url
        }
        if let exeURL = Bundle.main.executableURL?.resolvingSymlinksInPath() {
            let exeDir = exeURL.deletingLastPathComponent()
            let siblingDefault = exeDir.appendingPathComponent("default.metallib")
            if FileManager.default.fileExists(atPath: siblingDefault.path) {
                return siblingDefault
            }
            let siblingNamed = exeDir.appendingPathComponent("UpcelloKernels.metallib")
            if FileManager.default.fileExists(atPath: siblingNamed.path) {
                return siblingNamed
            }
            let parentResourcesDefault = exeDir
                .deletingLastPathComponent()
                .appendingPathComponent("Resources")
                .appendingPathComponent("default.metallib")
            if FileManager.default.fileExists(atPath: parentResourcesDefault.path) {
                return parentResourcesDefault
            }
        }
        if let url = Bundle.main.url(forResource: "UpcelloKernels", withExtension: "metallib") {
            return url
        }
        if let url = Bundle.main.url(forResource: "default", withExtension: "metallib") {
            return url
        }
        return nil
    }

    public static func loadShaderSource(named name: String) throws -> String {
        let bundle = resolvedResourceBundle()
        if let url = bundle.url(forResource: name, withExtension: "metal", subdirectory: "Shaders") {
            return try String(contentsOf: url, encoding: .utf8)
        }
        if let url = bundle.url(forResource: name, withExtension: "metal") {
            return try String(contentsOf: url, encoding: .utf8)
        }
        throw UpcelloKernelSourceError.missingShaderResource("Shaders/\(name).metal")
    }

    public static func loadSmokeShaderSource() throws -> String {
        try loadShaderSource(named: "UpcelloSmokeKernels")
    }

    public static func loadDiTShaderSource() throws -> String {
        try loadShaderSource(named: "UpcelloDiTKernels")
    }

    public static func loadVAEShaderSource() throws -> String {
        try loadShaderSource(named: "UpcelloVAEKernels")
    }

    public static func loadTilingShaderSource() throws -> String {
        try loadShaderSource(named: "UpcelloTilingKernels")
    }
}
