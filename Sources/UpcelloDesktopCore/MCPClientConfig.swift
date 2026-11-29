import Foundation

/// Generates strictly escaped MCP client configuration snippets for Claude Desktop,
/// Cursor, and other MCP-compatible hosts.
public enum UpcelloMCPClientConfig {
    public static func serverConfigJSON(commandPath: String, allowDirectory: String) -> String {
        let payload: [String: Any] = [
            "mcpServers": [
                "upcello": [
                    "command": commandPath,
                    "args": ["mcp", "--allow-dir", allowDirectory],
                ] as [String: Any],
            ],
        ]
        let options: JSONSerialization.WritingOptions = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        if let data = try? JSONSerialization.data(withJSONObject: payload, options: options),
           let json = String(data: data, encoding: .utf8) {
            return json
        }
        return "{}"
    }
}
