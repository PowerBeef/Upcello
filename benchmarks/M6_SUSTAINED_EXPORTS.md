# Sustained Mac exports on Apple M6

22 December 2026 · 16 GiB · macOS 27.3 · Xcode 27.3 (27C47) · unsigned Release · AC power

## What changed

The first command on the Metal queue brings the weight allocations into use, even when it only clears a small output buffer. In an instrumented two-tile Reference run the engine opened the file and finished loading in 35 ms. Metal accepted the first submission immediately. Its completion arrived 3,316 ms later and reported 0.138 ms of GPU execution. The next submission completed in under 1 ms.

On Apple11 Macs running macOS 27.3 or later, the engine now maps the immutable UPCM file read-only with `MAP_SHARED`. On first use it advises the OS to read ahead across the file in cancellable 32 MiB chunks. This reuses the existing serial prefetch queue. A failed shared mapping falls back to the previous private mapping and individual slab hints. No model is copied to a second allocation. Model contents, GPU code, command buffer order and thermal policies are unchanged.

Read-ahead alone with the private mapping took 3,424 ms on that first submission in a separate probe. Shared mapping alone varied from seconds down to about a tenth of a second as the OS cached pages. Explicit residency requests did not show a clear additional improvement in warm tests. These probes informed the choice of implementation. Only the uninstrumented runs below count toward the comparison.

## Method

The test used the repository's Display P3 wildlife demonstration composite. The 1024 × 1024 input was enlarged 4× at creativity 4 and exported as an 8-bit Display P3 PNG with GPS stripped. The 4096 × 4096 output requires 25 overlapping tiles on the 768 MiB heap.

Both builds included the same CLI change that writes each NDJSON progress event directly to stdout. The control had the [previous Mac runtime](MACOS_TUNING_M6.md). This isolates the mapping and prefetch change. Each export used a fresh process. For each model, the control ran first and last, with two tuned runs between them. Reference ran before Studio. No other inference, Metal validation, kernel counter pass or build ran concurrently. Each run used the same cached pipeline archive for its tier. The OS file cache was neither flushed nor held constant. The samples show what happened in this session and do not guarantee cold-start times.

The CLI measures wall time from decoding through file export. GPU time comes from Metal feedback. The startup estimate is the interval from the model-loading event to the first tile event, minus the first tile's GPU time. It includes host work, residency and event delivery. The steady-state mean covers GPU work on tiles 2–25. A small initial ring clear is included only in the job GPU total. The process footprint and page faults come from macOS `/usr/bin/time -l`. The footprint is separate from the activation heap size.

## 25-tile results

| Tier | Mean wall, control → tuned | Wall change | Estimated startup | Mean GPU per tile, tiles 2–25 | Average peak footprint |
|---|---:|---:|---:|---:|---:|
| Reference | 92.171 → 90.225 s | **−2.11%** | 2.804 → 0.764 s | 3,569.75 → 3,573.96 ms | 994.0 → 995.1 MiB |
| Studio | 62.632 → 61.603 s | **−1.64%** | 1.104 → 0.200 s | 2,456.06 → 2,451.22 ms | 1,032.3 → 1,036.0 MiB |

The benefit came from reducing the wait before the first tile. After that, Reference GPU time per tile increased 0.12% and Studio decreased 0.20%. With two exports per build and tier, the data do not establish a change in sustained GPU throughput. The average interval between tile completions exceeded the reported GPU work by about 4 ms for Reference and 3 ms for Studio. Those gaps leave little time to recover through additional host-side overlap.

| Tier | Order | Build | Wall, s | Total GPU, s | Startup estimate, s | First / last five tiles, mean GPU ms | Page faults |
|---|---:|---|---:|---:|---:|---:|---:|
| Reference | 1 | Control | 93.356 | 89.616 | 3.573 | 3,505 / 3,651 | 496,835 |
| Reference | 2 | Tuned | 91.075 | 89.594 | 1.335 | 3,577 / 3,571 | 1,647 |
| Reference | 3 | Tuned | 89.375 | 89.026 | 0.193 | 3,580 / 3,555 | 1,070 |
| Reference | 4 | Control | 90.986 | 88.818 | 2.036 | 3,540 / 3,560 | 204,020 |
| Studio | 1 | Control | 63.235 | 61.316 | 1.798 | 2,449 / 2,455 | 257,316 |
| Studio | 2 | Tuned | 61.667 | 61.279 | 0.268 | 2,451 / 2,453 | 1,793 |
| Studio | 3 | Tuned | 61.540 | 61.286 | 0.131 | 2,451 / 2,455 | 6 |
| Studio | 4 | Control | 62.029 | 61.493 | 0.410 | 2,456 / 2,460 | 8 |

The initial Reference control slowed in its later rows. That pattern did not repeat consistently. The Mac reported no thermal warnings after either sequence. This does not establish constant GPU clocks. The [200 tile measurements](m6-sustained-tiles.csv) include arrival intervals in milliseconds, starting at the model-loading event. GPU totals exclude profiling passes and include a small initial ring clear outside individual tile times.

## Short export check

A separate four-run sequence per tier used the 384 × 256 version of the same fixture at 2×, producing a single tile. The first run in each sequence used the control. The warm file cache can affect the two middle runs disproportionately.

| Tier | Control wall times | Tuned wall times | Control mean | Tuned mean |
|---|---:|---:|---:|---:|
| Reference | 6.873, 5.308 s | 4.714, 3.583 s | 6.091 s | 4.148 s |
| Studio | 4.327, 2.836 s | 2.714, 2.585 s | 3.582 s | 2.649 s |

The first sequence produced identical bytes within each tier. The largest observed difference in peak footprint between builds was under 0.2 MiB in that sequence.

We then ran the opposite order after switching models, with the tuned build first and last. All PNGs again matched the first sequence.

| Tier | Control wall times | Tuned wall times | Control mean | Tuned mean |
|---|---:|---:|---:|---:|
| Reference | 5.513, 6.781 s | 4.815, 5.038 s | 6.147 s | 4.927 s |
| Studio | 3.101, 3.057 s | 3.313, 2.649 s | 3.079 s | 2.981 s |

Pooling the two orders gave a mean of 6.119 → 4.537 s for Reference (−25.84%) and 3.330 → 2.815 s for Studio (−15.47%). Individual loads varied. Studio's first tuned run after switching models took 0.212 s longer than its next control. A process that keeps its model resident between files should see this benefit primarily on the first file.

## Evidence and reproduction

The four 4096 × 4096 PNGs matched byte for byte within each tier. Reference also matched the PNG from the previous Mac study. This includes blending, quantization, encoding and metadata. These checks establish preservation of existing output for the tested images. They do not measure fidelity to an independent high-resolution photograph.

We separately rerendered the eight scenes from the [previous quality suite](MACOS_TUNING_M6.md#image-quality) with each model and each heap. All 32 raw tensors matched the saved controls, covering 100,663,296 float32 RGB samples. Both Reference heaps matched the same full-heap target. Studio retained its existing heap-specific results. Four additional architecture renders with Metal API validation enabled also matched. A 1536 × 1024 two-tile 16-bit Reference export preserved every byte of the earlier PNG.

| Artifact | SHA-256 |
|---|---|
| 1024 × 1024 input | `ff0fa944705cb63286c992f276b309b511efeeb257ec9540e9289a83aa642295` |
| Reference PNG | `4ca5da156499409f954b287d84a777f0f1ab98be21e551d9ae019fd8c984af1a` |
| Studio PNG | `25f27d6eb7acb3ceeb71752829fb9d74be71b8a0bb4c4d477654bf8145fa14ec` |
| Control CLI with streamed progress | `2c2b4251a0e858f3557dac1b76c6efdc24c8f61e016b66c39ec55aadcb2761a6` |
| Tuned CLI | `b9acff2017009245f52e0c8af05ec3a880ffb8322178f5bb838bc0e2538430af` |
| Shared Metal library | `176052fce3372544079e37a580713d8f301eb41e2621e1fddf9306c85e05cbef` |

Both builds used the working tree based on `81f377e`. The measurements came from serial `upcello upscale --ndjson` processes with a monotonic clock in the reader. The new [sustained export workflow](../docs/DEVELOPMENT.md#measure-sustained-exports) automates the four-run comparison and validates receipts. We checked it by replaying the recorded events and files. It also supports earlier controls whose NDJSON was buffered, omitting the unreliable interval estimates for those builds.

The next opportunity during long exports is the GPU compute itself. The mean transformer time per tuned 25-tile job was 66.92 seconds on Reference and 42.59 seconds on Studio. Prioritize attention and matrix kernels for further experiments. The small measured gaps between tiles provide little evidence for changing the streaming encoder or adding simultaneous inference processes.
