---
name: upcello-kernel-change
description: Make and prove a Metal kernel, dispatch, heap, barrier or quantizer change in Upcello. Covers the control snapshot, shader checks, exact image suite, balanced timing and the benchmark write-up. Use before editing any .metal file or the CUpcelloMetal4 engine.
---

The goal is a change whose output is provably unchanged, or changed on purpose, with timing measured against a matched control. Work from the repository root.

1. **Save the control before editing.** Run `./scripts/dev.sh save-control LABEL`. It copies the Studio and offline Reference builds with their Metal libraries into `build/controls/` and records hashes. If it warns that sources are newer than the build, restore those sources, run `./scripts/dev.sh cli` and `./scripts/build_offline_qc.sh`, then save again. If you have already edited kernels, build the control from a clean worktree.
2. **Read the invariants.** Re-read sections 4 to 6 of AGENTS.md and the benchmark note for the kernel you are changing. Check Metal and MPP signatures against the SDK headers. Do not rely on memory for cooperative tensor rank, offsets or barrier stages.
3. **Probe first when the idea is uncertain.** `benchmarks/experiments/*.mm` hold synthetic-tensor probes. A probe rejects a bad idea in seconds without loading weights.
4. **Edit, then compile.** Run `./scripts/dev.sh metal-check`, then `runtime-test`. If the host selects a new kernel, add its name to `scripts/check_studio_build.sh`. Keep new schedules gated to the hardware and OS you measured.
5. **Get an independent review** of the diff before spending GPU time. In Claude Code use the `upcello-metal-reviewer` agent.
6. **Rebuild the candidate.** Run `./scripts/dev.sh cli` and `./scripts/build_offline_qc.sh`.
7. **Ask for inference approval once, for the whole study.** Show the plan with `./scripts/quality_eval.sh study --control build/controls/NAME --label LABEL --dry-run`. After approval, run it without `--dry-run` in the background. It runs 56 exact-image tiles, then 200 sustained tiles in both orders, and stops at the first failure. Use `--images-only` while iterating.
8. **Read the evidence.** Every `exact_checks` entry must pass for a lossless change. If one fails, locate it with `./scripts/quality_eval.sh inspect` and the `upcello-image-review` skill. For timing, check that both orders agree in sign before quoting the pooled mean, and report each `paired_wall_delta_ms`. If the sign flips or the effect is inside the pair-to-pair spread, call it unresolved.
9. **Profile separately.** `./scripts/dev.sh bench --cases studio studio-strip --runs 6 --profile` attributes the change to kernel buckets. Kernel savings are not export savings. Report both.
10. **Record it.** Add a `benchmarks/*.md` note and sanitized CSVs from the receipts, link it from docs/ROADMAP.md, and state which hardware and OS ran the code. Never extrapolate to Apple10 or iOS. Then run `./scripts/dev.sh verify`.
