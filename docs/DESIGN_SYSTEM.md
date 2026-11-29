# Upcello — `-ello` Family Design System, Product UX & CLI Contract

> **Sibling DNA:** Built directly on the shared visual tokens, engineering craft, and calm privacy-first philosophy of [**Vocello**](https://github.com/PowerBeef/Vocello) and [**Agello**](https://github.com/PowerBeef/Agello).

---

## 1. Shared `-ello` Visual Design System (`UpcelloTheme`)

Upcello preserves **100% of Vocello and Agello's byte-identical dark surface ramp, warm ivory typography, hairlines, radii, elevation, and motion curves** (forced `.preferredColorScheme(.dark)`):

### 1.1 Surface, Text & Status Tokens (Family Constants)

| Token Role | Exact SwiftUI RGB (`sRGB`) | Hex | Usage |
|---|---|---|---|
| `Surface.canvas` | `(0.086, 0.094, 0.137)` | `#161823` | Primary obsidian-indigo top canvas |
| `Surface.canvasBottom` | `(0.038, 0.044, 0.056)` | `#0A0B0E` | Bottom gradient anchor |
| `Surface.stage` | `(0.110, 0.118, 0.149)` | `#1C1E26` | Raised stage & `GatedGlass` / Reduce Transparency fill |
| `Surface.card` | `(0.051, 0.055, 0.071)` | `#0D0E12` | Recessed dark well & neutral image darkroom surround |
| `Surface.hairline` | `(0.97, 0.92, 0.82, 0.08)` | `#F7EBD1` @ 8% | Warm cream dividers & card strokes (8–12%) |
| `Surface.glassOuterStroke` | `white @ 0.12` | — | `0.8 pt` outer Liquid Glass stroke (+ `0.55 pt` inner `4%`, top sheen `22% → clear`) |
| `Text.primary` | `(0.95, 0.94, 0.92)` | `#F2F0EB` | Warm ivory (**never pure `#FFFFFF`**) |
| `Text.secondary` | `(0.78, 0.76, 0.72)` | `#C7C2B8` | Secondary labels & descriptions |
| `Text.tertiary` | `(0.62, 0.60, 0.55)` | `#9E998C` | Captions, metadata, eyebrows (`+0.88–0.90 pt` tracking) |
| `Text.placeholder` | `(0.60, 0.63, 0.68)` | `#99A1AD` | Cool placeholder (`≥ 4.5:1` WCAG AA) |
| `Status.healthy / guarded / critical` | Sage / Ochre / Coral | `#8CB38C` / `#D9B373` / `#D98080` | Muted status indicators |

### 1.2 Upcello Signature Accent Palette (WCAG 2.1 AA Verified)

| Token | RGB (`sRGB`) | Hex | Role in Upcello | `Text.primary` on `LitTint` Rest / Press | `Text.tertiary` on `Ambient.loud` |
|---|---|---|---|---:|---:|
| **`Brand.prism`** *(Signature)* | `(0.478, 0.769, 0.729)` | `#7AC4BA` | Optical lens-coating teal-jade — Balanced Creativity (`3–5`), default CTA, active loupe reticle | **`6.24:1`** / **`5.42:1`** | **`4.80:1`** |
| **`Brand.glacier`** *(Faithful)* | `(0.541, 0.690, 0.784)` | `#8AB0C8` | Faithful Creativity (`0–2`), optical truth, 1:1 badge | `6.68:1` / `5.86:1` | `4.90:1` |
| **`Brand.lavender`** *(Reimagined)* | `(0.749, 0.667, 0.863)` | `#BFAADC` | Reimagined Creativity (`6–8`), generative micro-texture synthesis | `6.36:1` / `5.54:1` | `4.83:1` |
| **`Brand.gold`** *(Batch / HDR)* | `(0.929, 0.800, 0.541)` | `#EDCC8A` | Batch Queue, active tile bracket, HDR Gain Map badge | `5.39:1` / `4.59:1` | `4.59:1` |
| **`Brand.rose`** *(History)* | `(0.749, 0.627, 0.671)` | `#BFA0AB` | History destination (matches Vocello) | `6.80:1` / `5.98:1` | `4.93:1` |
| **`Brand.silver`** *(Settings)* | `(0.680, 0.710, 0.760)` | `#ADB5C2` | Settings, neutral chrome, EXIF inspector | `6.30:1` / `5.48:1` | `4.81:1` |

### 1.3 Brand Identity, Liquid Glass Discipline & Darkroom Rule

- **Sculpted `"U"` Ribbon AppIcon:** Deep charcoal-indigo squircle (`#2E333E → #14171F`) hosting a 3D satin/porcelain folded **"U"** ribbon (Ivory descending → Optical Prism Teal curve → Champagne Gold rising stroke), paired with `SF Pro Rounded Semibold` wordmark and Default / Dark / Tinted iOS 27 variants.
- **The Color-Accurate Darkroom Rule:** Top-edge normal-blended `AmbientBackdrop` (`.whisper 0.08`, `.warm 0.11`, `.loud 0.135`) renders on empty states, sidebar, drawer, onboarding, Batch list, History, and Settings; **active images always render on a neutral matte surround (`#0D0E12` / toggleable `#121214` proofing gray)** with zero ambient color cast.
- **`GatedGlass` Performance Gate:** Single non-branching `ViewModifier` (`Glass.identity` + `gatedFill`) drops Liquid Glass compositor overhead whenever Metal 4.1 inference is running (or Reduce Transparency is enabled) so GPU ALUs stay 100% focused on tile compute.
- **Typography, Radii & Motion:** Explicit 5-step macOS type ladder (`17 / 15 / 13 / 12 / 11 pt`), `.monospacedDigit()` + `.contentTransition(.numericText())` for all live metrics, 100% `.continuous` squircles (`8 / 10 / 12 / 16 / 18 / 22 / 28 pt`), critically-damped springs (`response 0.31, damping 0.84`, zero bounce), and `AppMotionKind` Reduce Motion split (`.spatial` → `nil`, `.dissolve` → `0.18 s` fade).

---

## 2. Model-Grounded Controls & 120 Hz Metal 4 Viewport

Because `Kandinsky-ImageSR-2.0` is a 1-step deterministic Rectified Flow model, Upcello omits fake sampling steps, CFG, and seed knobs:

- **Scale (`2×` | `4×`):** Sliding matched-geometry capsule updating live output dimensions & tile count.
- **Creativity Detent Dial (`0..8`):** Tactile ruler mapped 1-to-1 to the 26 baked timesteps (`×1`, `×2`, `×4`; `0` Faithful → `4` Balanced default → `8` Reimagined) with Taptic Engine clicks on every stop and stronger detents at `0 / 4 / 8`.
- **1-Tile Preview Crop (`P`):** Runs a single `1024 × 1024` output tile over a user-positioned reticle (`~1–4 s` on M5 Macs, `~8–12 s` on A19 Pro iPhone) to compare Creativity stops interactively before committing to a 25- or 121-tile run.
- **Pre-Flight Dimension/Tile/ETA Ribbon:** Displays exact pixel geometry, tile count, hardware-calibrated ETA (e.g., `1024 × 1024 → 4096 × 4096 · 25 tiles · ~25 s` on M5 Max / `~1m 40s` on M5 Base), and non-blocking `MAX_OUTPUT_SIDE = 8192` guard banner.
- **Zero-Copy 120 Hz `CAMetalLayer` Viewport (5 Inspection Modes):**
  1. **Split-Curtain Wipe:** Real-time GPU baseline (Keys Bicubic `a = -0.75` or Nearest) vs `Upcello`, Liquid Glass grab handle with 50% haptic snap.
  2. **1:1 Physical-Pixel / 200% / 400% Synchronized Loupe:** Exact `1.0 / backingScaleFactor` physical Retina pixel mapping + draggable overview reticle nudged with `Arrow` (`10%`) / `Shift+Arrow` (`50%`).
  3. **Hold-to-Compare (`Space` / Long-Press):** Instant baseline hold.
  4. **Flicker A/B (`\`):** Latched full-frame toggle for artifact detection.
  5. **Live Row-Major Progressive Tile Reveal + Tile Grid (`G`):** Active tile bracket in `Brand.gold`, seamless row-by-row sharpening straight from the FP32 Hanning ring, and optional per-tile ms timing overlay.

---

## 3. Platform Experiences (macOS 27 & iOS/iPadOS 27)

- **macOS 27 Studio Workstation (`UpcelloMac`):**
  - Default `1200 × 760 pt` (`min 860 × 580 pt`), 4-destination `NavigationSplitView` (`Studio`, `Batch` filmstrip + Watch Folder, `History`, `Settings`), synchronized `MacModeBackdrop`, transparent toolbar, bottom floating `GatedGlass` dock, Finder Quick Action (`UpcelloQuickAction`), and full keyboard map (`⌘O`, `⌘V`, `⌘↩`, `⌘.`, `P`, `Space`, `\`, `G`, `⌘0`, `⌘1`, `[`/`]`, `⌘E`, `⌘⇧R`).
- **iOS & iPadOS 27 Pocket Studio (`UpcelloiOS`):**
  - Strict `Apple10` + `≥ 12 GB` floor (`iPhone 17 Pro / Pro Max / Air`, `M5+ iPad Pro`); unsupported devices open on `UnsupportedDeviceView`.
  - **iPhone:** Canvas-first layout + concentric slide-over drawer (`History`, `Batch`, `Settings`) + collapsible `.safeAreaBar` control deck + `IOSBottomEdgeSheet` export (`ShareLink` / Save to Photos / Save to Files).
  - **M5 iPad Pro:** Native adaptive split view with Apple Pencil hover preview & hardware keyboard shortcuts.
  - **System Integrations:** `PhotosPicker` (original asset without recompression), `UpcelloShare` (`CGImageSource` streaming under 120 MB cap), `AppIntents` / Shortcuts, `BGContinuedProcessingTaskRequest` (`.gpu`, `try await submitTaskRequest`, per-tile `task.progress`), tile-checkpoint thermal pause/resume (`ThermalPolicy`), and single-screen transparent onboarding (`4.2.3(ii)`).

---

## 4. Photographic Color, HDR Gain Map & Metadata Pipeline

- **Decode:** `CGImageSource` + `CIRAWFilter` (16-bit ProRAW/DNG), always applying `exif_transpose` and normalizing output `Orientation = 1`.
- **Color Management:** Wide-Gamut Preserve default (Display P3 preservation with sRGB-calibrated inference stability) + Strict `sRGB Reference` toggle matching upstream parity.
- **ISO 21496-1 HDR Gain Map Preservation:** Extracts `kCGImageAuxiliaryDataTypeHDRGainMap`, upscales the SDR base via Kandinsky-ImageSR-2.0, upscales the auxiliary Gain Map on GPU aligned to upscaled luminance, and re-embeds Gain Map + headroom metadata into exported HEIC/JPEG so HDR photos retain full specular brightness in Apple Photos.
- **Metadata & Export:** Preserves full EXIF/IPTC/GPS/XMP/ICC (with one-tap **Strip GPS** privacy toggle and configurable IPTC `DigitalSourceType = compositeWithTrainedAlgorithmicMedia`), atomic write-then-replace export (`HEIC 8/10-bit`, `JPEG`, `TIFF 16-bit`, and **native parallel multi-slab `PNG`** matching upstream `png.py`'s algebraic Adler-32 deflate for `< 1 s` 8K saves).

---

## 5. `upcello` CLI & MCP Machine Contract (macOS 27)

Shares the Mac app's models, settings, History, and cross-process `EngineHostLease` (`~/Library/Caches/com.patricedery.upcello/engine-hosts/`):

```sh
upcello upscale photo.heic --scale 4 --creativity 4 --out photo_4x.png
upcello batch ./raw_scans/ --scale 2 --creativity 2 --format tiff16 --out-dir ./upscaled/ --ndjson
upcello preview photo.jpg --scale 4 --creativity 6 --crop 512,384 --out crop_c6.png
upcello models list --json
upcello models install kandinsky-sr2-studio
upcello doctor --json
upcello bench --resolution 1024 --scale 4 --iterations 5
upcello mcp --allow-dir ~/Pictures/Exports
```

- **v1 Contract:** Declarative `UpcelloCommandTree` generating parser, shell completions, and `upcello capabilities --json`; strict JSON envelope (`{schemaVersion, ok, command, requestID, result, error, warnings, meta}`), NDJSON streaming events (`started`, `model_loading`, `tile_completed`, `output_published`, `result`), and standard BSD exit codes (`0, 1, 2, 66, 69, 73, 74, 75, 77, 130, 143`).
