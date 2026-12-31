# Developing Upcello

Start in the repository root. Use [AGENTS.md](../AGENTS.md) for hardware, numerical and release constraints. The same scripts and skills serve Claude Code, Codex and manual work. See the [workflow review](WORKFLOW_REVIEW.md) for the findings, evidence and remaining work.

## Set up this checkout

Use Xcode 27.2 or newer with the Metal 4.1 toolchain, XcodeGen and uv. ShellCheck and Ruff support the separate lint step. Run the doctor first. It reports tool paths, SDK versions, the Python environment and local artifact presence. It does not download or verify weights.

```sh
./scripts/dev.sh doctor
./scripts/dev.sh bootstrap
./scripts/dev.sh quick
./scripts/dev.sh lint
```

Bootstrap syncs the packer's Python 3.12 environment from the tracked lock and can download packages. Run it on first setup or after a dependency change. All NumPy, PyTorch, packer and QC commands use `tools/model-packer/.venv/bin/python`. For intentional dependency edits, run `uv lock --directory tools/model-packer`, inspect the lock diff and bootstrap again.

### Claude Code

[CLAUDE.md](../CLAUDE.md) imports AGENTS.md and adds the Claude-only notes. Accept the project's MCP server prompt on first use. Install the plugins listed in [settings.json](../.claude/settings.json) with `/plugin` if they are missing, since a project can enable them but does not install them.

| File | Purpose |
|---|---|
| [`.mcp.json`](../.mcp.json) | MobileBuildMCP with the workflows this project uses and defaults for the UpcelloMac scheme, Release and `build/DerivedData`. It replaces a user-level server of the same name here. |
| [`guard.py`](../.claude/hooks/guard.py) | Runs before tool calls. Asks before model runs, device tests, releases, uploads and `--apply` deletions. Refuses a second model run, timing under Metal validation, and edits to generated projects, weights and the golden oracle. |
| [`after_edit.py`](../.claude/hooks/after_edit.py) | Reports Ruff and ShellCheck findings on the edited file and reminds you to regenerate the project. |
| [`.claude/agents`](../.claude/agents) | Two read-only reviewers, one for Metal changes and one for images. |
| [`metal-runtime.md`](../.claude/rules/metal-runtime.md) | Loads when Claude opens the kernels or engine. Asks for a control before the first edit. |
| [`.worktreeinclude`](../.worktreeinclude) | Copies the golden NPZ into new worktrees. Settings link `Models/` instead of copying it. |

The guard recognizes the usual forms of these commands. It is a reminder at the right moment, not a sandbox. Test changes to it with `./scripts/dev.sh quick`.

### Codex

The [project configuration](../.codex/config.toml) uses the Apple Silicon Homebrew path for MobileBuildMCP. Check it with `codex mcp get mobilebuildmcp`. Codex loads [project MCP configuration](https://developers.openai.com/codex/mcp/) in trusted projects. Use a fresh session if the current tool list predates the change. Invoke the [repository skills](../.agents/skills) with `$upcello-verify`, `$upcello-kernel-change` and `$upcello-image-review`. See [Codex skills](https://developers.openai.com/codex/skills/) for discovery.

### Working with either agent

1. For an interactive Xcode session call MobileBuildMCP `session_show_defaults` before any build, then `session_set_defaults` using the absolute path to `Upcello.xcodeproj`, the intended scheme and `Release`. Keep device IDs and DerivedData settings local. Choose `UpcelloMac` for core tests and `UpcelloiOS` for the app. `UpcelloMacUITests` is a separate scheme. Claude Code already receives these defaults from `.mcp.json`. Confirm them, then pass a scheme only for iOS or UI tests.
2. Use Axiom for platform guidance, Sosumi for declarations, and the selected Xcode SDK for exact type checking. Use MemoryDetective and Axiom profiling tools on targeted traces. A 512 MiB activation heap is only part of the process footprint.
3. Run the scripts below for reproducible gates. Use the narrow command in an approved environment if Xcode services, caches or Metal access are sandboxed. Keep approval policies and global Codex settings unchanged.
4. Use the agent's computer-use tool for native visual checks and MobileBuildMCP for simulator snapshots. Confirm inference permission before running end-to-end UI flows. For manual MCP integration, the [README](../README.md#install-and-requirements) shows an opt-in workspace for images. Development does not require a running Upcello MCP server.

## Select a verification path

| Change | Commands | Evidence |
|---|---|---|
| Python, harness or documentation | `./scripts/dev.sh quick` and `./scripts/dev.sh lint` | Offline lock check, Bash syntax, deterministic artwork, packer and QC tests, ShellCheck and Ruff |
| Project layout or source membership | `./scripts/dev.sh regenerate` | Inspect generated diff after editing `project.yml` or adding sources |
| macOS runtime and GPU work | `./scripts/dev.sh mac-check` | Offline Metal compilation, runtime tests, Release CLI build, Mac tests, CLI doctor and smoke. Skips the generic iOS build and live models. Use `verify` for cross-platform changes. |
| CLI or app compilation | `./scripts/dev.sh cli` or `./scripts/dev.sh build` | Unsigned Release products under `build/DerivedData/Build/Products/`. Build CLI before Mac for the shared metallib |
| Mac model management UI | `UpcelloMacUITests/UpcelloMacSmokeUITests/test02_ResponsiveWindowSizeMatrix` in the `UpcelloMacUITests` Release scheme | Use local ad hoc signing for the XCTest runner. Check actual sizes in attachment names because the window manager may ignore a resize. |
| Mac windows and files opened from Finder | `UpcelloMacUITests/UpcelloMacSmokeUITests/test06_OpenedFilesReuseTheMainWindow` in the same scheme | Opens two files in the running app and expects one window. Loads no model |
| iOS test changes | `./scripts/dev.sh ios-test-build` | Unsigned app and hosted/UI test bundles in `build/DerivedData-iOSTests`. No install or execution |
| Selected Mac tests | `./scripts/dev.sh test -only-testing:UpcelloCoreTests/UpcelloCoreTests` | Fast owned-target overrides within Release. Quote function selectors ending in `()` |
| Mac app jobs, cancelling and quitting | `./scripts/dev.sh test -only-testing:UpcelloCoreTests/MacJobLifecycleTests` | Drives the Mac app's `StudioStore` with a stand-in engine. Loads no model |
| A finished test run | `./scripts/dev.sh results [bundle.xcresult]` | Passed, failed and skipped counts, failure messages and runtime warnings. Uses the newest bundle by default |
| Shaders or runtime | `./scripts/dev.sh metal-check`, then `./scripts/dev.sh runtime-test` | Offline MSL 4.1 with warnings as errors, then SwiftPM tests including live kernel smoke on supported hardware |
| Integrated changes | `./scripts/dev.sh check`, or `./scripts/dev.sh verify` to include quick first | Regeneration, shader compilation, runtime tests, CLI build, Mac core tests, generic iOS build, doctor and kernel smoke. No signing or upload |

Normal core tests leave the three live Studio tests disabled by default. Keep `UPCELLO_RUN_LIVE_*` and `TEST_RUNNER_UPCELLO_RUN_LIVE_*` unset during ordinary checks. Neither `check` nor `verify` qualifies physical iOS, Mac UI, upstream parity or signed releases. A successful Swift Testing run includes the Swift Testing totals, even if the XCTest preamble mentions zero cases. `test`, `check` and `mac-check` end with the Xcode test counts and any runtime warnings, and fail if no test passed. Check passed and skipped counts against the selection.

## Storage maintenance

Run these commands at the repository root after `./scripts/dev.sh bootstrap`. They use the local Python environment and do not run inference or fetch weights. The planning commands are read-only.

| Command | What it reports |
|---|---|
| `./scripts/dev.sh storage` | Checkout size, available volume space, large directories and estimated savings for both cleanup commands |
| `./scripts/dev.sh clean` | Compiler caches and intermediates in local Xcode, SwiftPM, Metal and dated benchmark builds |
| `./scripts/dev.sh prune-qc` | Older QC runs eligible for removal of generated `.f32`, `.bin` and `.png` files |

Review the previews while builds, tests and QC are idle. To delete the selected files permanently, run the applicable command with `--apply`. Each invocation recalculates its plan. Run `storage` again to check the result.

```sh
./scripts/dev.sh clean --apply
./scripts/dev.sh prune-qc --apply
./scripts/dev.sh storage
```

`clean` leaves products, matching shader bundles, control executables, result bundles and benchmark records in place. The next build may take longer while the compiler recreates its caches. Neither command targets model weights, the Python environment, the golden NPZ, `golden-dumps/prepared/`, or global Xcode caches. The estimates use allocated blocks and account for hard links. APFS shared blocks, snapshots and other disk activity can change the space actually recovered.

### Keeping QC evidence

Use `golden-dumps/<label>-YYYYMMDD/suite` as the output directory for an exact run. Put related validation and export results in sibling folders under the same dated run. Reserve the entire dated folder for generated outputs. Store original photos elsewhere. A `.keep` file at the dated folder's root protects the whole run.

- The newest complete, passing `--require-exact` suite is retained. The date suffix determines order, with the modification time of `suite/results.json` breaking ties. The command checks the retained per-scene outputs against their SHA-256 receipts before pruning. It keeps everything if there is no validated exact suite and stops on a missing or damaged baseline output.
- Only older dated runs with a passing suite receipt are eligible by default. Runs with newer files, links or failed checks stay in place. All JSON, JSONL, Markdown and log files remain. Old reports can still show scores, but links to pruned images will no longer open.
- For a reviewed run from before pass/fail receipts existed, supply `--legacy-run NAME` to `storage` and `prune-qc`. Use just the dated folder name and repeat the option for multiple runs. Preview with the same names before applying. This option does not override the retained suite, a `.keep` marker or an explicit failure.

## Prepare and inspect existing files without inference

```sh
./scripts/quality_eval.sh prepare --device
./scripts/quality_eval.sh compare \
  --candidate golden-dumps/prepared/golden_bicubic.f32 \
  --reference golden-dumps/prepared/golden_tile_rgb.f32 \
  --label "Bicubic input" --out-json build/model-free-qc.json \
  --contact-sheet build/model-free-qc.png
```

The existing packer archive defaults to `golden-dumps/golden_tile_arch_x4_c4.npz`. Set `UPCELLO_GOLDEN_NPZ` for another packer-generated ×4, creativity 4 file. Preparation checks the timestep, baked index, finite samples, range, shape and dtype. It writes planar FP32 tensors and an `oracle.json` hash record. The optional `--device` adds Display P3 photos with synthetic GPS metadata and verifies the resulting files on macOS. Reuse the original archive for historical scene comparisons. Generating a replacement via the [packer](../tools/model-packer/README.md) runs inference and requires the original input and crop to reproduce a scene.

Use `compare --candidate FILE --reference FILE` on existing files. Optional `--min-psnr`, `--min-ms-ssim`, `--max-delta-e` and `--exact` return a failing exit status on unmet criteria and include `failed_checks` in JSON. Set limits from a matched control. Exact comparison covers decoded RGB values after color conversion and clipping. File images are compared in 8-bit sRGB and raw tensors in normalized RGB. Keep the native ImageIO tests for 16-bit, alpha, metadata and HDR. The PSNR identity sentinel is 99 dB. For large photos, prefer representative crops for full-reference metrics. Use `seams --candidate FILE` for the full multi-tile output. A single tile has no boundaries, so this command fails if none could be measured.

Use `inspect` to see where two images differ. It crops the regions with the highest mean ΔE₀₀ and shows candidate, reference and a 10× difference at whole-pixel zoom. The proof sheets from the suites use one detailed crop, which can miss a local defect. The output directory must be new.

```sh
./scripts/quality_eval.sh inspect \
  --candidate golden-dumps/prepared/golden_bicubic.f32 \
  --reference golden-dumps/prepared/golden_tile_rgb.f32 \
  --out-dir build/image-review/bicubic
```

Weights live in ignored `Models/packed`. Use `./scripts/quality_eval.sh fetch studio` for production. Add `reference` only for offline comparisons. The downloader checks `config/model-catalog.json` for Studio and `tools/quality-harness/reference-model.json` for the optional offline control. Fetching both downloads up to 12.33 GB, resumes incomplete downloads and checks bytes and SHA-256 before exposing each container. Keep partial downloads local. A mismatched existing file is left for inspection. Set `UPCELLO_MODELS_DIR` for audits and benchmarks that use another directory. The downloader and the live checkpoint test use the repository folder.

## Run only with inference approval

Start with `./scripts/dev.sh preflight`. It checks power, Low Power Mode, thermal and memory pressure, validation variables, CLI eligibility and other active engines without loading a model. Benchmark and sustained receipts now record the same host state, so a slow run can be checked against its conditions.

Run one model job at a time. Check the CLI `doctor --json` for eligibility and an active engine lease. Avoid other GPU workloads. The 16 GiB development host cannot run two model processes concurrently. Never use a simulator for timing or model parity.

| Goal | Command | Result |
|---|---|---|
| Live Studio integration | `./scripts/dev.sh live-test` | Three sequential Release tests for PNG streaming, checkpoint resume and an export that saves checkpoints in the background as the iOS app does. Separate result bundles under `build/live-tests.*` must each show one pass |
| Matched golden tile | `./scripts/quality_eval.sh oracle` | Studio against the saved PyTorch float32 output, with proof sheet, JSON and Markdown in `golden-dumps/quality-oracle` |
| One strip-heap run | `UPCELLO_TIERS=studio UPCELLO_STRIP_512=1 ./scripts/quality_eval.sh oracle golden-dumps/strip` | Studio at 512 MiB in its own directory |
| Photo export | `./scripts/quality_eval.sh photo input.png golden-dumps/photo 4 4` | Studio and a Pillow bicubic baseline, independent of PyTorch |
| Hardware timing | `./scripts/dev.sh bench` | CLI rebuild and serial Studio 768 and Studio 512. One warm-up and three samples per case, each saved under a unique `build/benchmarks/` directory |
| Engine change | `./scripts/quality_eval.sh study --control build/controls/NAME --label LABEL` | Exact 56-tile suite, then sustained exports in both orders and their pooled summary under `golden-dumps/LABEL-YYYYMMDD/` |
| Device evidence | `./scripts/ios_device_verify.sh --device DEVICE_ID` | Signs and installs on the selected provisioned device, runs real model and UI tests, then makes fresh Mac strip references. Use the device identifier from MobileBuildMCP. Allow for provisioning and several GB on device |

Rebuild with `./scripts/dev.sh cli` before QC or physical-device comparisons. Use a distinct output directory for retained audit reports. `UPCELLO_CLI_BIN` selects another built executable for these checks. `--skip-4k-soak` omits that device comparison. `--ui-only` still upscales via UI and needs an installed model. It produces UI evidence only.

Use `./scripts/dev.sh bench --cases studio --runs 5 --warmup 1` for a narrower timing run. Repeat with the same options and `--compare <previous-run-directory> --max-regression-pct <limit>` for a regression gate. Save the original receipt. A failed process can leave partial files, so only adopt a completed run. Review mean, median, p95, coefficient of variation and individual samples, plus device, OS, Xcode, commit, dirty state and digests. Avoid setting universal limits from one idle machine. Use `--profile` for an additional untimed profiling pass. Disable Metal validation for timing. The native CLI accepts `--compare` with a single raw or wrapped receipt, including the curated v1.1.0 Mac full-heap profiles. Physical iOS summaries and nested strip profiles have a separate schema.

### Verify Reference heap parity

The product runs Studio only, even when a caller supplies an explicit file path. Reference stays in a separate unsigned macOS executable under `build/OfflineQC`. Build it again after changes to the engine or Metal sources. Building it does not run the model. It uses local files, has no install command or MCP server, and accepts only Reference. Never copy this build into a distribution product.

After inference approval, run these commands sequentially. The optional `reference-strip` case requests a real 512 MiB allocation. The default benchmark, oracle and photo commands require only Studio.

```sh
./scripts/build_offline_qc.sh
UPCELLO_TIERS=studio,reference ./scripts/quality_eval.sh oracle golden-dumps/paired-oracle
./scripts/dev.sh bench --cases reference reference-strip --runs 5 --profile
./scripts/quality_eval.sh reference --out-dir golden-dumps/reference-check
```

The last command runs the same eight fixtures on both heaps. It checks all raw float bit patterns, including signed zero, before any display conversion. It saves hashes, mismatch counts and the maximum absolute error to `results.json`. The architecture fixture adds direct scores against the saved PyTorch BF16 output and a `proof.png` sheet. Only use a run with both `complete` and `passed` set to true. A mismatch returns a nonzero exit status after collecting the remaining cases.

For a change that should preserve the desktop result, save the previous offline QC executable and matching shaders as shown below **before rebuilding**. Supply `--control-cli "$control/reference/upcello-reference-qc"` to the `reference` command to require byte equality with that build's 768 MiB output as well. Add `--all-timesteps` to expand the suite to 30 cases covering all 27 scale and creativity pairs, a second image at ×4 creativity 4, and two baked indices outside the UI mappings. This runs 60 tiles, or 90 with the control. Use a new output directory for each run. The raw tensors stay local.

### Studio performance changes

Use the [Studio migration](../benchmarks/STUDIO_ONLY_M6.md), [W8A8 results](../benchmarks/STUDIO_W8A8_M6.md) and [FlashAttention measurements](../benchmarks/STUDIO_FLASHATTENTION_M6.md) for context. Capture a fresh control from the checkout you are changing. Record the commit, worktree status, device, OS, compiler, model digest and executable and shader hashes. The Swift package can load its bundled Metal library first, so keep the entire matching product set together.

`scripts/check_studio_build.sh` checks the main Metal library and the package copy for the Studio projection and VAE attention symbols used by the host. A missing feed-forward kernel after an incremental build can mean the bundle still contains older shaders. Rebuild the CLI before testing the app, then rerun `./scripts/dev.sh verify`. Keep the saved control and its bundled shaders together.

The [M6 feed-forward input probe](../benchmarks/STUDIO_FF_IN_M6.md#reproduction) compares the original and paired 512-channel kernels on synthetic tensors. It checks the INT8 activations, FP32 scales and row padding before and after timing. Use this to catch quantization changes early, then confirm with the full image and export checks below.

The [M6 VAE probe](../benchmarks/STUDIO_VAE_M6.md#reproduction) alternates the two Studio attention kernels on identical tensors with four and eight split-KV chunks. Follow it with the two-heap image suite. In the separate profiles compare encoder and decoder `conv3x3`, `mid_flash_attn` and `groupnorm_silu` times. Include `vae_dec.upsample_strip` for the 512 MiB heap. Use the unprofiled stage times for the full VAE comparison.

1. Compare the same Studio heap and workload with `./scripts/dev.sh bench --cases studio studio-strip --runs 6 --warmup 1 --profile`. Record the projection and quantization buckets, then compare unprofiled runs. Include any new reductions or conversion dispatches in the totals.
2. Alternate which executable runs first. Preserve individual samples and report timing changes in both directions. Confirm small differences with the [sustained export](#measure-sustained-exports). Avoid attributing a single short kernel timing to end-to-end performance.
3. For changes to dispatch or memory layout, compare each Studio heap byte for byte with its control. Run Metal API validation separately. Keep the offline BF16 output as a common image reference. A stable QC build can be checked against its saved, independently verified outputs when the change affects only Studio.
4. Keep raw images, control builds and full logs in ignored local directories. Check in aggregate results and anonymized timing or hash tables. State which platforms actually ran the code.

### Run the complete comparison

Save the control before the first source edit, because the next build replaces it. The command copies the Studio CLI and, if present, the offline Reference build. It records hashes, the commit and any source newer than the build. Rebuild and save again if it reports newer sources.

```sh
./scripts/dev.sh save-control ff-reduction
# edit, then
./scripts/dev.sh cli
./scripts/build_offline_qc.sh
./scripts/dev.sh preflight
./scripts/quality_eval.sh study --control build/controls/ff-reduction-YYYYMMDD-HHMMSS --label ff-reduction --dry-run
```

Remove `--dry-run` after inference approval. The study stops at the first failure, so a changed image never reaches the timing stage. It covers 56 single tiles and eight 25-tile exports. Use `--images-only` to skip timing. Use `--accept-host` only to record a run under known unfavorable conditions. The sections below explain each stage and how to run it alone.

### Compare Studio attention builds and check lossless optimizations

`save-control` performs the copies shown here. Keep a control's matching shader bundle beside its executable. Benchmark, attention and Reference receipts include `metallib_sha256` for the compiled library in the Release CLI layout. Shader-only comparisons can use identical executables when both libraries are present and differ. Use a fresh directory for every run. The following example expects the previous production and offline builds to be present. Keep the shader libraries in separate directories because their filenames match.

```sh
products=build/DerivedData/Build/Products/Release
qc=build/OfflineQC/Build/Products/Release
control="$(mktemp -d "$PWD/build/attention-control.XXXXXX")"
run="golden-dumps/attention-$(date +%H%M%S-%Y%m%d)"
mkdir "$control/reference"
cp -R "$qc/upcello-reference-qc" "$qc/default.metallib" "$qc/UpcelloRuntime_UpcelloKernels.bundle" "$control/reference/"
cp -R "$products/upcello" "$products/default.metallib" "$products/UpcelloRuntime_UpcelloKernels.bundle" "$control/"
./scripts/build_offline_qc.sh
./scripts/dev.sh bench --profile --runs 6
./scripts/quality_eval.sh attention --control-cli "$control/upcello" --out-dir "$run/suite" --reference-strip
```

For a scheduling or synchronization change that should preserve every RGB bit, replace `--reference-strip` with `--require-exact --reference-control-cli "$control/reference/upcello-reference-qc"`. This requires two distinct offline QC builds, or a saved pre-split control that supports Reference. This runs 56 tiles sequentially across eight scenes and fails on any mismatched tensor. Each Studio heap must match its own control. Both Reference heaps must match the original 768 MiB output. Check `complete`, `passed` and the per-scene `exact_checks` in `results.json`. This mode retains the comparison sheets and results even if a tensor differs. Use a fresh output directory for each comparison.

Check `result.ditQKPrecision` in the benchmark JSON along with the GPU, OS, heap and tier. The field describes DiT queries and keys. The model's weight precision is separate. Profiling runs after timed samples. Use the same run count and warm-ups for historical timing comparisons.

The QC command compares the two Studio executables on both heap sizes with the candidate's 768 MiB Reference output. It verifies the catalog files, captures executable and tensor hashes, and writes `results.json`, `summary.md` and 16 linked proof sheets under the requested local directory. Check `complete` before summarizing. Each sheet shows the same detail crop for the control, candidate, Reference and a 10× difference view. Only the architecture fixture has a PyTorch oracle. The other seven cases measure relative agreement on a generated chart, generated typography and center crops from repository photos. The optional `--reference-strip` records raw byte equivalence and error metrics for Reference. A completed run can contain mismatches. Inspect each scene and heap individually. Use `oracle` and `photo` for separate golden and exported-image checks. See the [M6 measurements and Reference investigation](../benchmarks/STUDIO_FP16_M6.md).

### Measure sustained exports

Save the controls as above, rebuild with `./scripts/dev.sh cli` and `./scripts/build_offline_qc.sh`, and prepare the repository's Display P3 fixture with `./scripts/quality_eval.sh prepare --device` if missing. Preparation is local and does not need a phone. With inference approval, run one tier at a time.

```sh
./scripts/quality_eval.sh sustained --tier reference --control-cli "$control/reference/upcello-reference-qc" --out-dir "$run/reference-grid"
./scripts/quality_eval.sh sustained --tier studio --control-cli "$control/upcello" --out-dir "$run/studio-grid"
```

Each invocation renders four 4096 × 4096 PNGs in separate processes, in control, candidate, candidate, control order. That is 100 tiles per tier. The command verifies the model before timing. This reads the file and can affect the OS page cache. A fresh process does not guarantee cold storage. The harness records the input, CLI, Metal library, model and output hashes. It requires 25 ordered tile events per export and identical PNGs across all four runs. A timing change alone does not change the pass status.

For a small scheduling change, repeat the Studio test with the opposite order. Keep the same CLI paths so that the control remains the denominator.

```sh
./scripts/quality_eval.sh sustained --tier studio --candidate-first \
  --control-cli "$control/upcello" --out-dir "$run/studio-reverse"
./scripts/quality_eval.sh sustained-summary "$run/studio-grid" "$run/studio-reverse"
```

The second round runs candidate, control, control, candidate. The model-free `sustained-summary` command takes equal numbers of rounds in both orders. Run it before pruning the original PNGs and event logs. It checks both builds and libraries, input and model digests, hardware, OS, request IDs, event timings and PNG hashes. It rejects duplicate exports or differences between images, then prints per-round and pooled JSON. Negative `paired_wall_delta_ms` entries mean the candidate finished sooner than its adjacent control.

Compare the two orders separately before using the pooled mean. Treat each export as one observation. Tiles within a single image share startup, memory and thermal conditions. Exact images alone do not establish a speedup.

Use `results.json` for the comparison and each `.jsonl` for the source events. Check both `complete` and `passed`. The report separates mean end-to-end export time (`mean_wall_ms`), GPU time per tile for tiles 2–25 (`mean_steady_ms`) and total transformer time per export (`mean_dit_ms`). The last measure requires both builds to report stage timings. The harness checks that the encoder, transformer, decoder and tiling times add up to the GPU total. Negative percentage changes indicate lower latency.

The harness measures event arrival with a monotonic clock. The startup estimate subtracts the first tile's GPU time from the interval between model loading and the first tile event. This includes decoding, initialization and residency work. Older CLIs can buffer events on stdout, so the harness leaves intervals and the startup estimate null for those traces. Keep profiling, API validation and other GPU jobs out of these timings.

## Release and evidence handling

- Reserve `scripts/release_ios.sh` for a requested signed candidate. It regenerates, archives, exports and runs both repository and conformance scanners. Set `UPCELLO_IOS_AUDITOR` if the skill is installed elsewhere. Review all findings, device evidence, app identity and signing before any upload.
- `scripts/release_macos.sh --skip-notarize` still signs and replaces local staging output. Omitting that option submits for notarization. Keep publishing, external submissions and model uploads separately authorized.
- Keep weights, raw outputs, traces, result bundles, logs, personal file paths and photos in ignored local locations. Publish only reviewed, measured values and sanitized summaries. Never rewrite a historical receipt to match a new method.
