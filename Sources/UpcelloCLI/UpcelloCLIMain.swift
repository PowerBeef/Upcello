import Darwin
import Foundation
import UpcelloCLICore

@main
struct UpcelloCLIMain {
    static func main() async {
        let code = await UpcelloCLIRunner.run(arguments: CommandLine.arguments)
        exit(code)
    }
}
