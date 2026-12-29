@AGENTS.md

## Claude Code

AGENTS.md above is shared with other coding agents. This section covers only what differs here.

**Enforced by hooks** in `.claude/hooks`:

- Commands that run a model, use a physical device, delete with `--apply`, or sign and publish ask the user first. That prompt is the approval. Say what will run and for how long before it appears, then run each approved study as one command.
- A model run is refused while another one is active.
- Edits to `Upcello.xcodeproj`, `Models/` and the golden oracle are refused. Existing benchmark baselines ask first.
- Ruff and ShellCheck report on each edited file. A new Swift file that is missing from the project triggers a regenerate reminder.

The guard matches the usual command forms. It does not replace the rules in AGENTS.md. Never reword a command to avoid it.

**Skills and agents**

| Task | Use |
|---|---|
| Choose and run a check | `/upcello-verify` |
| Change a kernel, schedule, heap or quantizer | `/upcello-kernel-change`, then the `upcello-metal-reviewer` agent on the diff |
| Judge images | `/upcello-image-review`, or the `upcello-image-reviewer` agent when there are more than a few |
| Metal 4 API, residency, barriers, validation, GPU capture | `game-porting-skills` (`managing-metal4-resources`, `managing-metal4-synchronization`, `using-metal-validation`, `using-gpucapture`, `using-gpudebug`) |
| Swift, SwiftUI, concurrency, tests, performance traces | Axiom routers and auditors, and its `xcprof`, `axsym` and `xclog` tools |
| Apple API signatures | SDK headers first, then Sosumi or the Xcode MCP `DocumentationSearch` |
| UI design work | Impeccable, inside the palette in AGENTS.md section 8 |

**Builds.** The scripts are the evidence. Use MobileBuildMCP for interactive builds, simulator UI and devices. `.mcp.json` presets the project, the UpcelloMac scheme, Release and the shared DerivedData, so pass a scheme only for iOS or UI tests. Use the Xcode MCP for SwiftUI previews and per-file diagnostics. Never build Debug, since the project has no such configuration.

**Long jobs.** Run `check`, `verify`, `bench` and `study` as background commands and wait for the notification. Do not poll. Read the final counts from the output, not only the exit code.

**Worktrees.** New worktrees link `Models/` and copy the golden NPZ. Run `./scripts/dev.sh bootstrap` there first. The GPU is still shared, so only one session may run inference.

**Local notes.** Put personal overrides in the ignored `CLAUDE.local.md` or `.claude/settings.local.json`.
