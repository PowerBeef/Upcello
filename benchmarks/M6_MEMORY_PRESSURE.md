# Memory pressure on the 16 GiB M6

22 December 2026 · macOS 27.3 · Xcode 27.3 · AC power · Release CLI · 768 MiB heap

**Keep Studio for batch work and multitasking on 16 GiB Macs.** Studio completed the matched exports in 25% less time. The system needed about 3.62 GiB less additional wired memory during Studio inference. Reference remains a good quality choice when other applications have enough headroom. The clearest difference under load was the headroom left for other applications. Both tiers kept similar tile times across their respective completed load steps.

## Matched comparison

Four runs per tier used the same active background loads of 64, 128, 256 and 256 MiB. Each run produced a nine-tile PNG. All eight runs retained the requested competing allocation and completed at normal pressure with no swapouts. These comparisons include both 256 MiB runs. The later check after a change in system conditions is reported separately.

| Mean per export | Studio | Reference |
|---|---:|---:|
| Wall time | 22.295 s | 29.732 s |
| GPU per tile, tiles 2–9 | 2,459 ms | 3,277 ms |
| Interval between tile completions | 2,462 ms | 3,280 ms |
| CLI peak footprint | 975.9 MiB | 935.8 MiB |
| System wired increase | 4.80 GiB | 8.42 GiB |
| System compressor size change | −8 MiB | +123 MiB |

Studio saved 7.44 seconds per export. Its throughput was 33% higher for this workload. The rows above come from groups of exports on one computer. They establish a practical difference on this Mac, with limited precision for small changes between adjacent load levels.

## Progressively less headroom

The table shows steady GPU milliseconds per tile. The 0 MiB row uses the immediate cache repeats. The other rows use the initial active series, averaging the 256 MiB repeats. A warning or a gap in coverage is shown explicitly. Small timing differences across steps should be interpreted as run-to-run variation.

| Requested background data | Studio | Reference |
|---|---:|---:|
| 0 MiB | 2,432 | 3,323 |
| 64 MiB | 2,466 | 3,282 |
| 128 MiB | 2,454 | 3,281 |
| 256 MiB | 2,458 | 3,272 |
| 512 MiB | 2,424 | Warning, helper released |
| 1 GiB | 2,418 | Sweep stopped |
| 1.5 GiB | 2,414 | Sweep stopped |
| 2 GiB | 2,407 with some compression | Sweep stopped |

Studio completed the active 1.5 GiB test with a minimum helper RSS of 1,557 MiB. At 2 GiB, the helper averaged 2,016 MiB and briefly fell to 1,253 MiB. Revisiting the helper data took up to 111 ms. System compression processed 1,138 MiB of page data during that export. The GPU stayed fast, but the competing process incurred a cost. The helper timed its memory reads. The experiment did not measure GUI latency.

In the first active Reference run at 512 MiB the warning arrived about 0.42 seconds after launching the CLI. The helper released its memory before the first tile finished. The resulting 29.76-second export cannot establish performance with 512 MiB held. The observed warning point is specific to these runs. The helper adds demand to a running system. Upcello can still access the full 16 GiB pool.

### Checking whether the warning point repeats

Swap usage fell from about 1.61 GiB to 1.00 GiB during the second Studio baseline. The follow-up Reference runs (`post`) tested whether the first warning point would repeat. The first launch after switching from Studio triggered a warning even with no additional allocation. The next launches used cached weights.

| Extra data | Export time | Steady GPU per tile | Outcome |
|---|---:|---:|---|
| 0 MiB after switching | 31.29 s | 3,329 ms | Warning while loading |
| 256 MiB | 30.35 s | 3,328 ms | Normal, load held |
| 512 MiB | 30.44 s | 3,364 ms | Normal, helper averaged 522 MiB but dipped to 332 MiB |
| 768 MiB | 30.44 s | 3,369 ms | Normal, load held |
| 1 GiB | Excluded | Excluded | Warning, helper released during startup |

Reference sustained 768 MiB in this follow-up. Its earlier 512 MiB warning illustrates how strongly background conditions can influence the result. Neither figure is a hardware limit. For choosing a default model, the repeatable difference in wired memory and export time is more informative than any single warning threshold.

### Loading the model and keeping it resident

Two launches per tier with substantial file reads (`a-0` and `b-0`) averaged 4,014 MiB read for Studio and 7,756 MiB for Reference. In those exports Reference triggered a warning both times and Studio triggered none. One Reference launch coincided with 73 MiB of system swapouts. The first launch of each tier also missed the pipeline archive. Immediate same-tier repeats (`warm-0`) read under 1 MiB each and neither triggered a warning.

The 768 MiB activation heap was the same in every run. The lower CLI footprint for Reference therefore does not establish that it leaves more RAM available to other applications. The difference in system wired memory is consistent with the roughly 3.63 GiB difference in Metal resource allocation in the prior profiles. Memory pressure depended on what else was resident, including the file cache.

### Why the background helper matters

The first Studio sweep left the competing data idle. The helper held the full 1 GiB and 2 GiB allocations through the export. At 3 GiB its mean resident set fell to about 1.22 GiB. The system compressed roughly 2.08 GiB of page data during that test. Reference also displaced idle helper pages at 64 MiB. Treating all the requested memory as continuously resident would overstate the headroom.

In a separate Reference run, the helper started adding 64 MiB after every other tile. macOS warned about 13.3 seconds into the job, after the second addition. The remaining additions were cancelled. This run shows that warnings can also occur after startup. The active-load tests above use a helper that revisits its data to represent ongoing use.

## Scope and verification

All 30 exports completed, covering 270 tiles. No critical memory event or thermal warning was recorded. Studio had zero warnings across 14 trials. Reference had warnings in seven of 16 trials. Three were model switches with no added allocation. Four caused early release of the background load, including one in which allocation began after the first tile. The different trial mixes mean these counts should not be treated as probabilities. No sustained performance claim is based on a released load.

Every result was a nine-tile, 2048 × 2048 PNG with the input ICC profile preserved. All output hashes matched within each tier. The comparison checks repeatability under pressure. It does not measure fidelity to an independent high-resolution image.

| File | SHA-256 |
|---|---|
| Wildlife input | `ff0fa944705cb63286c992f276b309b511efeeb257ec9540e9289a83aa642295` |
| Studio output | `160df6063915380284ce97c9954a8b9e7d587cde5e43c578a48cd630d5783963` |
| Reference output | `712ccb99fd5bf276cc8703789206da34e1044ad95b65702348f902fb3f695823` |

The CLI reported an idle engine lease at the end. The helper exited, and macOS reported normal pressure. Existing swap usage was about 1,654 MiB before testing and 1,020 MiB afterward. Other processes also affect these values. No application or model settings were changed.

## How to read the measurements

The [per-run CSV](m6-memory-runs.csv) contains all nine GPU tile times, including trials where the background data was compressed or released. Each row represents a separate export. Only rows marked `held` with an `active` or `repeat` prefix enter the active-load comparison. The requested load is the size of the background data. Rows marked `compressed` fell below 85% of the target in at least one steady RSS sample. This operational label includes possible eviction. Rows marked `released` had the competing process stop before export completed. The helper's resident set also includes the Python interpreter. Its minimum and mean RSS were sampled between the first and last tile events.

- **Wall time** covers the CLI's export from decoding through publication. **Steady GPU time** averages tiles 2–9. The matching event intervals include time between GPU submissions. The first event time in the CSV runs from launching the CLI through completion of tile 1.
- **Process footprint** is the latest available lifetime peak for the CLI, sampled with `proc_pid_rusage`. The process resident set and footprint are separate counters. Both omit part of the physical effect of the workload.
- **Wired increase** is the median system wired memory between tile events 1 and 9 minus its value immediately before launching the CLI, after setting up the helper. It can include unrelated OS activity. It cannot be added to process footprint or Metal allocations.
- **Disk reads** are bytes attributed to the CLI by macOS. **Compression** and **swap** are system-wide. Compressed input counts bytes processed, including repeated activity. The compressor size change measures the net change in RAM occupied by the compressor. Swapout counts represent page data sent to swap, measured before compression.
- **Pressure** comes from the system VM pressure level. The monitor sampled about every 200 ms and also on CLI progress events. These samples can miss very short events. The longest sampling gap was 375 ms.

## Protocol

The runs used the [tuned Release CLI and matching Metal library](M6_DIT_KERNELS.md#reproducing-the-comparison) built from the working tree based on `81f377e`. The repository catalog verified both model hashes. The input was the 1024 × 1024 Display P3 wildlife demonstration composite. Each fresh CLI process produced a 2048 × 2048 8-bit PNG at creativity 4 using the 768 MiB heap. The models ran sequentially. There was no concurrent model execution, GPU counter profiling or Metal API validation.

```sh
"$cli" upscale "$PWD/golden-dumps/prepared/wildlife_1024x1024.png" \
  --model "$PWD/Models/packed/kandinsky-sr2-$tier.upcello" \
  --scale 2 --creativity 4 --format png --bit-depth 8 --strip-gps \
  --ndjson -o "$output"
```

The local test helper used pageable anonymous memory, populated in 32 MiB steps from an initially random 1 MiB block. The idle trials left the data alone. In the active trials the helper read one byte per 16 KiB page approximately once a second. No pages were locked, caches purged or system settings changed. Each export started at normal system pressure with a free engine lease.

A warning triggered release of the test allocation and stopped that sequence from moving to the next load. The guard also watched critical pressure, a 256 MiB increase in swap usage, 512 MiB of new swapouts, timeouts and early helper termination. An export could finish after the helper exited. The runner stopped escalating after a large loss of helper residency. Each follow-up series checked for recovery before starting. The test did not drive the Mac to exhaustion.

The CSV uses `a` and `b` for initial runs and model changes, `warm` for cache repeats and idle Reference trials, and `late` for incremental allocation after the first tile. The `active` and `repeat` runs exercised the regularly accessed helper. The final series (`post`) rechecked Reference with a different background working set. The CSV is chronological. The tiers ran in separate groups to avoid repeatedly evicting each other's weights. File cache and concurrent system activity were uncontrolled. The figures characterize this session on one Mac.
