import Foundation

public enum UpcelloKernelSourceError: Error, Sendable {
    case missingShaderResource(String)
}

public enum UpcelloKernelLibrary {
    public static func loadShaderSource(named name: String) throws -> String {
        let bundle = Bundle.module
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
