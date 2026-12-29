---
name: upcello-verify
description: Select and run Upcello’s local Swift, Metal, UPCM, image parity, GPU benchmark or physical-device verification workflows. Use for Upcello regressions, performance comparisons and image quality evidence.
---

Work from the repository root. Read AGENTS.md and the relevant section of docs/DEVELOPMENT.md. Start with `./scripts/dev.sh doctor` for a new machine or missing prerequisites.

- For tooling or fixture edits run `./scripts/dev.sh quick` and `lint`. For core edits use `./scripts/dev.sh test`. Use `./scripts/dev.sh check` for integrated Release verification. Test runs end with passed, failed and skipped counts plus runtime warnings. Report those, and the stage that failed. `./scripts/dev.sh results` prints the newest bundle again. A cold throughput miss deserves an isolated rerun and disclosure.
- Pause for explicit permission before running model inference unless the user already approved that run. Downloading weights does not authorize evaluation. This includes `./scripts/dev.sh live-test`, `bench`, the `oracle`, `photo`, `attention`, `reference`, `sustained` and `study` modes of `./scripts/quality_eval.sh`, UI-driven upscaling and physical-device verification. Run one model process at a time.
- Run `./scripts/dev.sh preflight` before timing. It checks power, thermal and memory pressure, competing processes, Metal validation variables and the engine lease. Fix or disclose every issue. Keep device tests, GUI inference, model packing, Metal validation and profiling separate from performance measurements.
- To change a kernel, dispatch schedule, heap or barrier, use the `upcello-kernel-change` skill. To judge images, use `upcello-image-review`.
- Use `./scripts/quality_eval.sh prepare` for the packer's architectural fixture. Use `oracle` for upstream parity and `photo` for exports. Both default to Studio. For offline Reference QC, first build `./scripts/build_offline_qc.sh` and set `UPCELLO_TIERS=studio,reference` on the oracle or photo command. Compare reports with the same input, reference encoding, tier and heap. Never substitute a synthetic run for missing parity inputs.
- Use `./scripts/dev.sh bench` for Studio at 768 and 512 MiB. Reference cases are explicit and require the offline QC build. Match machine, tile workload, run count, heap and model digest before comparing timings. Inspect individual samples and variability before recommending kernel changes.
- Use MobileBuildMCP `session_show_defaults` before interactive Apple builds. Simulator results cover UI and unsupported-device behavior. Only a provisioned physical device can qualify mobile GPU, memory and thermal behavior.
- Report the commands, revision, hardware, artifacts, failures and unavailable evidence. Keep private images, weights, raw dumps and traces local. Leave historical measurements unchanged unless explicitly updating them from verified receipts. Follow AGENTS.md for distribution or uploads.
