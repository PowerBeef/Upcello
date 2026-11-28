import Foundation

public enum UpcelloKernelSourceError: Error, Sendable {
    case missingShaderResource(String)
}

public enum UpcelloKernelLibrary {
    public static func loadSmokeShaderSource() throws -> String {
        let bundle = Bundle.module
        if let url = bundle.url(forResource: "UpcelloSmokeKernels", withExtension: "metal", subdirectory: "Shaders") {
            return try String(contentsOf: url, encoding: .utf8)
        }
        if let url = bundle.url(forResource: "UpcelloSmokeKernels", withExtension: "metal") {
            return try String(contentsOf: url, encoding: .utf8)
        }
        throw UpcelloKernelSourceError.missingShaderResource("Shaders/UpcelloSmokeKernels.metal")
    }
}
