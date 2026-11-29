import Darwin
import Foundation
import os
import UpcelloCLICore

@main
struct UpcelloCLIMain {
    static func main() async {
        // Intercept SIGINT and SIGTERM so running Metal 4.1 inference aborts cleanly at the next
        // command-buffer boundary, releases EngineHostLease, and exits with 130 (SIGINT) or 143 (SIGTERM).
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)

        let receivedSignal = OSAllocatedUnfairLock<Int32>(initialState: 0)
        let runTask = Task<Int32, Never> {
            await UpcelloCLIRunner.run(arguments: CommandLine.arguments)
        }

        let sigQueue = DispatchQueue(label: "com.patricedery.upcello.cli-signals")
        let sigIntSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: sigQueue)
        let sigTermSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: sigQueue)

        sigIntSrc.setEventHandler {
            receivedSignal.withLock { if $0 == 0 { $0 = SIGINT } }
            runTask.cancel()
        }
        sigTermSrc.setEventHandler {
            receivedSignal.withLock { if $0 == 0 { $0 = SIGTERM } }
            runTask.cancel()
        }
        sigIntSrc.resume()
        sigTermSrc.resume()

        let code = await runTask.value
        sigIntSrc.cancel()
        sigTermSrc.cancel()

        let sig = receivedSignal.withLock { $0 }
        if sig == SIGINT {
            exit(UpcelloExitCode.cancelled.rawValue)
        } else if sig == SIGTERM {
            exit(UpcelloExitCode.terminated.rawValue)
        }
        exit(code)
    }
}
