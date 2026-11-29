# Upcello `-ello` Family Design System, Product UX & CLI Contract

> **Sibling DNA:** Built directly on the shared visual tokens, engineering craft, and calm privacy-first philosophy of [**Vocello**](https://github.com/PowerBeef/Vocello) and [**Agello**](https://github.com/PowerBeef/Agello).

---

## 1. Shared `-ello` Visual Design System (`UpcelloTheme`)

Upcello preserves **100% of Vocello and Agello's dark surface ramp, warm ivory typography, hairlines, radii, elevation, and motion curves** (forced `.preferredColorScheme(.dark)`):

### 1.1 Surface, Text & Status Tokens (Family Constants)

| Token Role | Exact SwiftUI RGB (`sRGB`) | Hex | Usage |
|---|---|---|---|
| `Surface.canvas` | `(0.086, 0.094, 0.137)` | `#161823` | Primary obsidian-indigo top canvas |
| `Surface.canvasBottom` | `(0.038, 0.044, 0.056)` | `#0A0B0E` | Bottom gradient anchor |
| `Surface.stage` | `(0.110, 0.118, 0.149)` | `#1C1E26` | Raised stage & `GatedGlassModifier` / Reduce Transparency fill |
| `Surface.card` | `(0.051, 0.055, 0.071)` | `#0D0E12` | Recessed dark well & neutral image darkroom surround |
| `Surface.hairline` | `(0.97, 0.92, 0.82, 0.08)` | `#F7EBD1` @ 8% | Warm cream dividers & card strokes (8-12%) |
| `Surface.glassOuterStroke` | `white @ 0.12` | N/A | `0.8 pt` outer Liquid Glass stroke in `GatedGlassModifier` (`LitButtonStyle` adds `16%/8% -> clear` top sheen) |
| `Text.primary` | `(0.95, 0.94, 0.92)` | `#F2F0EB` | Warm ivory (**never pure `#FFFFFF`**) |
| `Text.secondary` | `(0.78, 0.76, 0.72)` | `#C7C2B8` | Secondary labels & descriptions |
| `Text.tertiary` | `(0.62, 0.60, 0.55)` | `#9E998C` | Captions, metadata, eyebrows (`+0.88 pt` tracking) |
| `Text.placeholder` | `(0.60, 0.63, 0.68)` | `#99A1AD` | Cool placeholder (`>= 4.5:1` WCAG AA) |
| `Status.healthy / guarded / critical` | Sage / Ochre / Coral | `#8CB38C` / `#D9B373` / `#D98080` | Muted status indicators |

### 1.2 Upcello Signature Accent Palette (WCAG 2.1 AA Verified)

| Token | RGB (`sRGB`) | Hex | Role in Upcello | `Text.primary` on `LitTint` Rest / Press | `Text.tertiary` on `Ambient.loud` |
|---|---|---|---|---:|---:|
| **`Brand.prism`** *(Signature)* | `(0.478, 0.769, 0.729)` | `#7AC4BA` | Optical lens-coating teal-jade: Balanced Creativity (`3-5`), default CTA, active loupe reticle | **`6.24:1`** / **`5.42:1`** | **`4.80:1`** |
| **`Brand.glacier`** *(Faithful)* | `(0.541, 0.690, 0.784)` | `#8AB0C8` | Faithful Creativity (`0-2`), optical truth, 1:1 badge | `6.68:1` / `5.86:1` | `4.90:1` |
| **`Brand.lavender`** *(Reimagined)* | `(0.749, 0.667, 0.863)` | `#BFAADC` | Reimagined Creativity (`6-8`), generative micro-texture synthesis | `6.36:1` / `5.54:1` | `4.83:1` |
| **`Brand.gold`** *(Batch / HDR)* | `(0.929, 0.800, 0.541)` | `#EDCC8A` | Batch Queue, active tile bracket, HDR Gain Map badge | `5.39:1` / `4.59:1` | `4.59:1` |
| **`Brand.rose`** *(History)* | `(0.749, 0.627, 0.671)` | `#BFA0AB` | History destination (matches Vocello) | `6.80:1` / `5.98:1` | `4.93:1` |
| **`Brand.silver`** *(Settings)* | `(0.680, 0.710, 0.760)` | `#ADB5C2` | Settings, neutral chrome, EXIF inspector | `6.30:1` / `5.48:1` | `4.81:1` |

### 1.3 Brand Identity, Liquid Glass Discipline & Darkroom Rule

- **Sculpted `"U"` Ribbon AppIcon:** Deep charcoal-indigo squircle (`#2E343F -> #11141B`) hosting a 3D satin/porcelain folded **"U"** ribbon (Ivory descending -> Optical Prism Teal curve -> Champagne Gold rising stroke), paired with `SF Pro Rounded Semibold` UI headers and Default / Dark / Tinted iOS 27 variants.
- **The Color-Accurate Darkroom Rule:** Top-edge normal-blended `AmbientBackdrop` (`.whisper 0.08`, `.warm 0.11`, `.loud 0.135`) renders on empty states, sidebar, drawer, onboarding, Batch list, History, and Settings; **active images always render on a neutral matte surround (`#0D0E12` / toggleable `#121214` proofing gray)** with zero ambient color cast.
- **`GatedGlassModifier` Performance Gate:** Single non-branching `ViewModifier` (`.upcelloGatedGlass`, applying `Glass.identity` + `Surface.stage` fill) suspends Liquid Glass compositor blur whenever Metal 4.1 GPU inference or smoke self-check is running (or Reduce Transparency is enabled) so GPU ALUs stay 100% focused on compute.
- **Typography, Radii & Motion:** Explicit 6-step `UpcelloType` ladder (`20 / 17 / 15 / 13 / 12 / 11 pt`), `.monospacedDigit()` + `.contentTransition(.numericText())` for live metrics, 100% `.continuous` squircles (`8 / 10 / 12 / 16 / 18 / 22 / 28 pt`), critically-damped springs (`response 0.31, damping 0.84`, zero bounce), and `UpcelloTheme.MotionKind` Reduce Motion split (`.spatial` -> `nil`, `.dissolve` -> `0.18 s` ease-out fade).

---

## 2. Model-Grounded Controls & Display P3 Metal Viewport

Because `Kandinsky-ImageSR-2.0` is a 1-step deterministic Rectified Flow model, Upcello omits fake sampling steps, CFG, and seed knobs:

- **Scale (`×1 Enhance` | `×2 Upscale` | `×4 Upscale`):** Sliding matched-geometry `ScaleCapsuleSelector` updating live output dimensions & tile count.
- **Creativity Detent Dial (`0..8`):** Tactile ruler mapped 1-to-1 to the 26 baked timesteps (`×1`, `×2`, `×4`; `0` Faithful -> `4` Balanced default -> `8` Reimagined) with Taptic Engine clicks on every stop and stronger detents at `0 / 4 / 8`.
- **1-Tile Preview Crop (`P`):** Runs a single `1024 × 1024` output tile over a draggable reticle (`~4.5 - 4.7 s` Studio / `~7.2 s` Reference on Apple M6 Mac; `~10.9 - 11.5 s` Studio on iPhone 17 Pro) to compare Creativity stops before committing to a multi-tile run.
- **Pre-Flight Dimension/Tile/ETA Ribbon:** Displays exact pixel geometry, tile count, tier-estimated ETA (`1024×1024 -> 4096×4096 · 25 tiles · ~1m 58s` on Mac Studio), and inline `"8192 px cap"` guard chip when `MAX_OUTPUT_SIDE = 8192` clamps output dimensions.
- **GPU-Accelerated `MTKView` / `CAMetalLayer` Display P3 Viewport (`MetalViewportView`):**
  1. **Split-Curtain Wipe:** Real-time GPU baseline (Keys Bicubic `a = -0.75` or Nearest) vs. `Upcello`, with grab handle and 50% haptic snap.
  2. **Fit / 1:1 Physical-Pixel / 200% / 400% Loupe:** Exact `1.0 / backingScaleFactor` physical Retina pixel mapping + corner mini-map indicator (`zoomScale > 1.25`) + keyboard pan nudging (`Arrow` / `Shift+Arrow` on macOS).
  3. **Hold-to-Compare (`Space` on macOS):** Instant baseline hold while pressed.
  4. **Flicker A/B (`\` on macOS & HUD toggle):** Latched full-frame baseline/result toggle for artifact inspection.
  5. **Hann Tile Grid (`G`) & Active Tile Bracket:** Overlays exact `1024²` / `768`-stride tile seams, highlights the active tile in `Brand.gold`, and displays a live `"Tile X of Y · Z.ZZ s/tile"` progress pill during rendering.

---

## 3. Platform Experiences (macOS 27 & iOS/iPadOS 27)

- **macOS 27 Studio Workstation (`UpcelloMac`):**
  - Default `1200 × 760 pt` (`min 860 × 580 pt`), 4-destination `NavigationSplitView` (`Studio`, `Batch` filmstrip + Watch Folder, `History`, `Settings`), synchronized `UpcelloModeBackdrop`, transparent toolbar, bottom floating `GatedGlass` dock, Finder Open With (`CFBundleDocumentTypes` + `UpcelloMacAppDelegate`), and full keyboard map (`⌘1..⌘4` destinations, `⌘⇧M` Models, `⌘O` Open, `⌘V` Paste, `⌘↩` Upscale, `⌘.` Cancel, `P` Preview Reticle, `Space` Hold Original, `\` Flicker A/B, `G` Tile Grid, `0` / `⌘0` Fit, `1` / `⌘⌥1` 1:1 Pixels, `[`/`]` Creativity, `Arrow`/`Shift+Arrow` Pan, `⌘E` Export, `⌘⇧R` Reveal).
- **iOS & iPadOS 27 Pocket Studio (`UpcelloiOS`):**
  - Strict `Apple10` + `>= 12 GB` floor (`iPhone 17 Pro / Pro Max / Air`, `M5+ iPad Pro`); unsupported devices open on `UnsupportedDeviceView`.
  - **iPhone:** Canvas-first layout + concentric slide-over drawer (`Studio`, `Batch`, `History`, `Settings`) + collapsible bottom control deck + `IOSBottomEdgeExportSheet` (`Save to Photos`, `Save to Files`, `Share...`).
  - **M5+ iPad Pro:** Native adaptive split view with `32 pt` Apple Pencil hover reticle & hardware keyboard shortcuts (`⌘O`, `⌘↩`, `⌘.`, `⌘E`, `⌘0`, `P`, `G`, `[`/`]`).
  - **System Integrations:** `PhotosPicker` (original asset without recompression), `UpcelloShare` (`CGImageSource` streaming under 120 MB cap into App Group `Inbox/`), `UpcelloWidgets` (Home/Lock Screen widgets + Dynamic Island Live Activity), `AppIntents` / Shortcuts, `BGContinuedProcessingTaskRequest` (`.gpu`, `.queue`, `try await submitTaskRequest`, per-tile `task.progress`), atomic tile-checkpoint thermal pause/resume (`ThermalPolicy`), and single-screen transparent onboarding (`4.2.3(ii)`).

---

## 4. Photographic Color, HDR Gain Map & Metadata Pipeline

- **Decode:** `CGImageSource` + `CIRAWFilter` (16-bit ProRAW/DNG), always applying EXIF orientation and normalizing output `Orientation = 1`.
- **Color Management:** Wide-Gamut Preserve default (Display P3 / Adobe RGB ICC preservation) + Strict `sRGB Reference` toggle matching upstream parity.
- **ISO 21496-1 HDR Gain Map Preservation:** Extracts `kCGImageAuxiliaryDataTypeHDRGainMap`, upscales the SDR base via Kandinsky-ImageSR-2.0, resizes the auxiliary Gain Map on GPU via Keys Bicubic (`bicubicResizeHWC`) to match output dimensions, and re-embeds Gain Map + headroom metadata into exported HEIC/JPEG so HDR photos retain full specular brightness in Apple Photos.
- **Metadata & Export:** Preserves EXIF/IPTC/GPS/XMP/ICC (with optional **Strip GPS** privacy toggle and configurable IPTC `DigitalSourceType = compositeWithTrainedAlgorithmicMedia`), atomic write-then-replace export (`HEIC` 8-bit, `JPEG` 8-bit, `TIFF` 8/16-bit, and **native parallel multi-slab `PNG` 8/16-bit** using algebraic `adler32_combine` for `< 1 s` 8K saves).

---

## 5. `upcello` CLI & MCP Machine Contract (macOS 27)

Shares the Mac app's installed models (`~/Library/Application Support/Upcello/Models`), `MTL4Archive` shader cache, and cross-process `EngineHostLease` (`~/Library/Caches/com.patricedery.upcello/engine-hosts/`):

```sh
upcello upscale photo.heic --scale 4 --creativity 4 --out photo_4x.png
upcello batch ./raw_scans/ --scale 2 --creativity 2 --format tiff16 --out-dir ./upscaled/ --ndjson
upcello preview photo.jpg --scale 4 --creativity 6 --crop 512,384 --out crop_c6.png
upcello models list --json
upcello models install studio
upcello doctor --json
upcello bench --model studio --resolution 1024x1024 --scale 4 --iterations 5
upcello mcp --allow-dir ~/Pictures/Exports
```

- **v1 Contract:** Declarative `UpcelloCommandTree` driving `upcello capabilities --json` and `upcello completions <zsh|bash|fish>` alongside `UpcelloCLIRunner`; strict JSON envelope (`{schemaVersion, ok, command, requestID, result, error, warnings, meta}`), NDJSON streaming events (`started`, `model_loading`, `tile_completed`, `output_published`, `result`, `error`), and standard BSD exit codes (`0, 1, 2, 66, 69, 73, 74, 75, 77, 130, 143`).
