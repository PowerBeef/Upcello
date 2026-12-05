# Upcello iOS / iPadOS - App Store Review Notes Packet

Paste ONLY the block inside the fenced section below into **App Store Connect > App Version > App Review Information > Notes**.

- **Hard Limit:** `4,000` UTF-8 bytes (verified `< 3,850` bytes below).
- **Attachment Required:** Upload a real-device physical iPhone 17 Pro (iOS 27.2.1) screen recording (`.mp4`/`.mov`) directly into **App Store Connect > Version > App Review Information > Attachment** showing launch, model download/ready state, photo selection, 1-tile preview, 4x upscale, Split-Curtain inspection, `Save to Photos` permission prompt, Export Sheet, and Settings.
- **Release Mode:** Choose **Manual Release (`Pending Developer Release`)** for v1.1.0 first submission.

---

## Pasteable Review Notes (`<= 4,000` UTF-8 bytes)

```text
Upcello v1.1.0 - App Review Notes (Guideline 2.1 Checklist)

1. Physical-Device Screen Recording
Attached in App Review Information > Attachment: unedited capture on a physical iPhone 17 Pro (iOS 27.2.1) showing app launch, model storage verification (Studio 4.2 GB), selecting a photo via Photos, 1-tile Preview, Upscale 4x with Split-Curtain Wipe and zoom inspection, Export Sheet with native Photos add-only permission prompt, Share Extension handoff, and Settings.

2. Purpose, Target Audience & Value
Upcello is a local-first AI image super-resolution darkroom for photographers, illustrators, and creatives. It restores soft photos, tight crops, and artwork at x1 Enhance, x2, or x4 up to 8192x8192 natively on Apple Silicon using a custom Swift 6 + Metal 4.1 engine (Kandinsky-ImageSR-2.0 + FLUX.1 VAE). It preserves Display P3/sRGB/Adobe RGB ICC profiles, 8/16-bit PNG/TIFF and 8-bit HEIC/JPEG, Apple ProRAW/DNG, EXIF/IPTC metadata (with an optional one-tap Strip GPS privacy toggle), and ISO 21496-1 HDR Gain Maps entirely on device.

3. Step-by-Step Review Instructions
- Hardware requirement: Requires an Apple10+ GPU (A19 Pro or M5+) with 12 GB+ RAM (iPhone 17 Pro/Pro Max/Air, M5+ iPad Pro) running iOS/iPadOS 27.0+. Older devices cleanly display an unsupported-hardware screen without crashing.
- No account, login, or paywall: Upcello is 100% free with no sign-in or in-app purchases.
- First launch: The Model Setup screen discloses exact download sizes and active GPU heap upfront ("Download Studio (4.2 GB)" with 512 MiB GPU heap on 12 GB devices; Reference 8.1 GB optional for 16 GB+ iPads) per Guideline 4.2.3(ii), with Pause/Resume, cellular confirmation ("Download Anyway" / "Wait for Wi-Fi"), SHA-256 verification, and automatic iCloud backup exclusion (Guideline 2.23). Tap "Download Studio (4.2 GB)" once (partial or installed models can also be managed or deleted in Settings > On-Device Models & Storage).
- Core workflow: Tap Photos or Files > pick Scale (x1/x2/x4) and Creativity (0-8) > tap Preview (~6.8 s on iPhone 17 Pro) or Upscale 4x > drag the Split-Curtain Wipe or zoom 1:1/200%/400% > tap the Share/Export button (bottom-right of the control deck, or Export Result in the top-right menu) > tap Save to Photos (triggers native Photos add-only prompt), Save to Files, or Share.
- Extensions & Background GPU: Share an image from Photos/Files via "Upscale in Upcello"; long jobs continue via BGContinuedProcessingTaskRequest (.gpu) with Dynamic Island Live Activity and bit-exact per-tile thermal checkpoints.
- Diagnostics: Open the top-left drawer > Settings > scroll to "Metal 4.1 Hardware & Telemetry" and tap "Run Metal 4.1 Self-Check".

4. External Services & Offline Privacy
Zero backend servers, zero accounts, zero cloud AI APIs, zero analytics/crash SDKs, and zero tracking (NSPrivacyTracking = false). The sole outbound HTTPS traffic is user-initiated download of read-only static open-weight .upcello files from Hugging Face (https://huggingface.co/PowerBeef02/Upcello-Models). Once downloaded, all inference works 100% offline (verifiable in Airplane Mode).

5. Regional Differences
None. Functionality, model availability, and behavior are identical across all enabled territories.

6. Single-Author Ownership & Third-Party Licenses
- Ownership (Guidelines 4.1 / 5.2): Patrice Dery (Team FK2D8X36G2) is the sole author and copyright holder of Upcello on GitHub (https://github.com/PowerBeef/Upcello, Apache-2.0), the macOS companion app, the Hugging Face model repository (PowerBeef02/Upcello-Models), and sibling app Vocello (com.patricedery.vocello).
- Upstream Model Licenses: Uses commercially permissive open weights: kandinskylab/Kandinsky-ImageSR-2.0 (MIT License) and black-forest-labs/FLUX.1-schnell VAE (Apache-2.0), attributed in Settings > Open-Source Licenses.

If revisions are needed, please list all findings together so every item can be resolved in one pass.
```
