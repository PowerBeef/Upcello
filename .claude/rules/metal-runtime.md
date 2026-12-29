---
paths:
  - "Packages/UpcelloRuntime/Sources/UpcelloKernels/**"
  - "Packages/UpcelloRuntime/Sources/CUpcelloMetal4/**"
---

# Metal runtime changes

- Before the first edit in this area, run `./scripts/dev.sh save-control LABEL`. After a rebuild the matching control is gone. Skip it for comments or a change that cannot affect output or timing.
- Follow the `upcello-kernel-change` skill. AGENTS.md sections 4 to 6 list traps that compile cleanly and then hang the GPU or corrupt output.
- Run `./scripts/dev.sh metal-check` after each shader edit, then have the `upcello-metal-reviewer` agent review the diff before any inference.
