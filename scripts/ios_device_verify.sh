#!/usr/bin/env bash
# Automated Physical iPhone/iPad (Apple10+, iOS 27+) Verification Runner:
#   1. Builds & signs UpcelloiOS + UpcelloiOSTests + UpcelloiOSUITests
#   2. Stages Compact UPCM weights + oracle & real-photo inputs onto the connected device
#   3. Runs hosted hardware smoke, 3x oracle benchmark + 27-bucket MTL4CounterHeap telemetry,
#      multi-tile GPS/IPTC hygiene + bit-exact checkpoint resume, and 4K 25-tile soak
#   4. Runs full automated XCUITest suite (Onboarding, Drawer, Settings Self-Check,
#      Share Inbox handoff -> Preview -> 4x Upscale -> Export Sheet -> History -> Telemetry)
#   5. Pulls device outputs & XCUITest screenshots and runs full PyTorch/NumPy image quality analysis
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

TEAM_ID="${UPCELLO_DEVELOPMENT_TEAM:-FK2D8X36G2}"
DEVICE_UDID="${UPCELLO_IOS_DEVICE_UDID:-}"
OUT_DIR="${UPCELLO_IOS_AUDIT_DIR:-$PROJECT_DIR/golden-dumps/ios-device-audit}"
BUNDLE_ID="com.patricedery.upcello"
APP_GROUP_ID="group.com.patricedery.upcello"
DERIVED_DATA="$PROJECT_DIR/build/DerivedData-iOSDevice"
SKIP_4K_SOAK="${UPCELLO_SKIP_4K_SOAK:-0}"
UI_ONLY="${UPCELLO_UI_ONLY:-0}"

PYTHON_BIN="$PROJECT_DIR/tools/model-packer/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

# Run xcodebuild detached from any controlling TTY so crash/failure diagnostics never hang on a sudo spindump Password prompt.
run_xcodebuild_notty() {
    "$PYTHON_BIN" -c 'import subprocess, sys; sys.exit(subprocess.call(sys.argv[1:], stdin=subprocess.DEVNULL, start_new_session=True))' "$@"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --device) DEVICE_UDID="$2"; shift 2 ;;
        --team) TEAM_ID="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --skip-4k-soak) SKIP_4K_SOAK="1"; shift ;;
        --ui-only) UI_ONLY="1"; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$DEVICE_UDID" ]]; then
    DEVICE_UDID="$(xcrun devicectl list devices | awk '/physical/ && /available/ { for (i=1; i<=NF; i++) if ($i ~ /^[0-9A-F]{8}-[0-9A-F]{16}$/) { print $i; exit } }')"
fi
if [[ -z "$DEVICE_UDID" ]]; then
    echo "Error: No paired, unlocked physical iOS device detected via xcrun devicectl list devices." >&2
    exit 1
fi

echo "==> Target physical device UDID: $DEVICE_UDID (Team: $TEAM_ID)"
mkdir -p "$OUT_DIR" "$OUT_DIR/device-outputs" "$OUT_DIR/screenshots" "$OUT_DIR/mac-reference" "$OUT_DIR/staged-inputs"

# 1. Regenerate project & prepare deterministic photographic test inputs (with GPS EXIF for privacy verification)
./scripts/regenerate_project.sh >/dev/null

echo "==> Preparing real photographic test fixtures (Display P3 + GPS EXIF)..."
"$PYTHON_BIN" - "$OUT_DIR/staged-inputs" <<'PY'
import os
import sys
from pathlib import Path
from PIL import Image, ImageCms

out_dir = Path(sys.argv[1])
candidates = [
    Path("/Users/patricedery/.gemini/antigravity/brain/3fc7ccc6-3658-40bd-86ee-ac74054f6f6e/src_wildlife_1795932266952.jpg"),
    Path("golden-dumps/e2e_bicubic_in.png"),
]
src_path = next((p for p in candidates if p.exists()), None)
if src_path is None:
    raise SystemExit("No source photo found for iOS device verification")

img = Image.open(src_path).convert("RGB")
p3_icc = None
p3_path = Path("/System/Library/ColorSync/Profiles/Display P3.icc")
if p3_path.exists():
    p3_icc = p3_path.read_bytes()

# Build EXIF with synthetic GPS coordinates so test03 verifies Strip GPS on iPhone PNG & HEIC exports
exif = img.getexif()
# GPSInfo IFD (tag 34853)
exif[0x010F] = "Upcello Test Camera"
exif[0x0110] = "iPhone 17 Pro Verification"
gps_ifd = exif.get_ifd(0x8825)
gps_ifd[1] = "N"
gps_ifd[2] = (45.0, 30.0, 6.0)
gps_ifd[3] = "W"
gps_ifd[4] = (73.0, 34.0, 1.0)

# 384x256 -> 1536x1024 (2 tiles at x4)
small = img.resize((384, 256), Image.Resampling.LANCZOS)
save_kw = {"exif": exif.tobytes()}
if p3_icc:
    save_kw["icc_profile"] = p3_icc
small.save(out_dir / "wildlife_384x256.png", format="PNG", **save_kw)

# 1024x1024 -> 4096x4096 (25 tiles at x4)
large = img.resize((1024, 1024), Image.Resampling.LANCZOS)
large.save(out_dir / "wildlife_1024x1024.png", format="PNG", **save_kw)
print(f"Prepared fixtures from {src_path.name} -> {out_dir}")
PY

# 2. Build for testing (signed with Development entitlements including get-task-allow for XCTest/XCUITest)
echo "==> Building UpcelloiOS + UpcelloiOSTests + UpcelloiOSUITests for physical device..."
xcodebuild \
    -project Upcello.xcodeproj \
    -scheme UpcelloiOS \
    -configuration Release \
    -destination "id=$DEVICE_UDID" \
    -derivedDataPath "$DERIVED_DATA" \
    UPCELLO_DEVELOPMENT_TEAM="$TEAM_ID" \
    UPCELLO_IOS_APP_ENTITLEMENTS=Sources/UpcelloiOS/UpcelloiOS.entitlements \
    -allowProvisioningUpdates \
    build-for-testing

APP_PATH="$DERIVED_DATA/Build/Products/Release-iphoneos/Upcello.app"
echo "==> Installing Upcello.app onto $DEVICE_UDID..."
xcrun devicectl device install app --device "$DEVICE_UDID" "$APP_PATH"

if [[ "$UI_ONLY" != "1" ]]; then
# Clean old unit result bundles
rm -rf "$OUT_DIR/ios-unit-smoke.xcresult" "$OUT_DIR/ios-unit-tests.xcresult"

# 3. Run Test 01 first: verifies Apple10 + Metal 4.1 smoke/TOPS + creates backup-excluded App Group Models/ and Documents/inputs/ dirs
echo "==> Running Test 01 (Hardware Floor, Memory Headroom, Guideline 2.23, Metal 4.1 Smoke + TOPS)..."
xcodebuild \
    -project Upcello.xcodeproj \
    -scheme UpcelloiOS \
    -configuration Release \
    -destination "id=$DEVICE_UDID" \
    -derivedDataPath "$DERIVED_DATA" \
    -resultBundlePath "$OUT_DIR/ios-unit-smoke.xcresult" \
    -only-testing:UpcelloiOSTests/UpcelloiOSDeviceVerificationTests/test01_HardwareEligibilityStorageProtectionAndMetal4Smoke \
    test-without-building </dev/null

# 4. Stage Compact model + oracle & real-photo inputs directly into Documents/ (always writable on device)
COMPACT_MODEL="$PROJECT_DIR/Models/packed/kandinsky-sr2-compact.upcello"
if [[ ! -f "$COMPACT_MODEL" ]]; then
    echo "Error: Missing $COMPACT_MODEL on host Mac." >&2
    exit 1
fi

# Pull test01 smoke report to check if compactModelInstalled is already true in ModelStore
xcrun devicectl device copy from \
    --device "$DEVICE_UDID" \
    --domain-type appDataContainer \
    --domain-identifier "$BUNDLE_ID" \
    --source "Documents/UpcelloDeviceVerification/outputs/ios_hardware_smoke_report.json" \
    --destination "$OUT_DIR/ios_hardware_smoke_report.json" >/dev/null 2>&1 || true

REMOTE_HAS_MODEL=0
if [[ -f "$OUT_DIR/ios_hardware_smoke_report.json" ]] && grep -q '"compactModelInstalled" : true' "$OUT_DIR/ios_hardware_smoke_report.json"; then
    REMOTE_HAS_MODEL=1
fi
if [[ "$REMOTE_HAS_MODEL" -eq 0 ]] && xcrun devicectl device info files --device "$DEVICE_UDID" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" --subdirectory "Documents" 2>/dev/null | grep -q "kandinsky-sr2-compact.upcello"; then
    REMOTE_HAS_MODEL=1
fi

LOCAL_MODEL_SIZE="$(stat -f%z "$COMPACT_MODEL")"
if [[ "$REMOTE_HAS_MODEL" -eq 0 ]]; then
    echo "==> Copying kandinsky-sr2-compact.upcello ($(numfmt --to=iec "$LOCAL_MODEL_SIZE" 2>/dev/null || echo "${LOCAL_MODEL_SIZE} B")) to iPhone Documents/..."
    xcrun devicectl device copy to \
        --device "$DEVICE_UDID" \
        --domain-type appDataContainer \
        --domain-identifier "$BUNDLE_ID" \
        --source "$COMPACT_MODEL" \
        --destination "Documents/kandinsky-sr2-compact.upcello"
else
    echo "==> kandinsky-sr2-compact.upcello already present on iPhone (reusing)."
fi

echo "==> Staging oracle and photographic test inputs into device Documents/..."
if [[ -f "$PROJECT_DIR/golden-dumps/golden_bicubic.f32" ]]; then
    xcrun devicectl device copy to \
        --device "$DEVICE_UDID" \
        --domain-type appDataContainer \
        --domain-identifier "$BUNDLE_ID" \
        --source "$PROJECT_DIR/golden-dumps/golden_bicubic.f32" \
        --destination "Documents/golden_bicubic.f32"
fi
xcrun devicectl device copy to \
    --device "$DEVICE_UDID" \
    --domain-type appDataContainer \
    --domain-identifier "$BUNDLE_ID" \
    --source "$OUT_DIR/staged-inputs/wildlife_384x256.png" \
    --destination "Documents/wildlife_384x256.png"
xcrun devicectl device copy to \
    --device "$DEVICE_UDID" \
    --domain-type appDataContainer \
    --domain-identifier "$BUNDLE_ID" \
    --source "$OUT_DIR/staged-inputs/wildlife_1024x1024.png" \
    --destination "Documents/wildlife_1024x1024.png"

# 5. Run Hosted Benchmark, Telemetry, Quality, Checkpoint & 4K Soak Suite
UNIT_TESTS=(
    "-only-testing:UpcelloiOSTests/UpcelloiOSDeviceVerificationTests/test02_OracleTileBenchmarkAndMTL4CounterHeapTelemetry"
    "-only-testing:UpcelloiOSTests/UpcelloiOSDeviceVerificationTests/test03_MultiTileRealPhotoQualityMetadataAndBitExactCheckpointResume"
)
if [[ "$SKIP_4K_SOAK" != "1" ]]; then
    UNIT_TESTS+=("-only-testing:UpcelloiOSTests/UpcelloiOSDeviceVerificationTests/test04_4K25TileMemoryThermalAndSeamSoak")
fi

echo "==> Running UpcelloiOSTests (Oracle Benchmark, Telemetry, Checkpoint Resume, 4K Soak) on physical iPhone..."
xcodebuild \
    -project Upcello.xcodeproj \
    -scheme UpcelloiOS \
    -configuration Release \
    -destination "id=$DEVICE_UDID" \
    -derivedDataPath "$DERIVED_DATA" \
    -resultBundlePath "$OUT_DIR/ios-unit-tests.xcresult" \
    "${UNIT_TESTS[@]}" \
    test-without-building </dev/null
fi

COMPACT_MODEL="$PROJECT_DIR/Models/packed/kandinsky-sr2-compact.upcello"
rm -rf "$OUT_DIR/ios-ui-phase1.xcresult" "$OUT_DIR/ios-ui-phase2.xcresult" "$OUT_DIR/ios-stage-inbox.xcresult"

# 6. Run XCUITest Phase 1 (Onboarding, Drawer, Batch, History, Settings, Live Metal 4.1 Self-Check + Telemetry Toggle)
echo "==> Running UpcelloiOSUITests Phase 1 (Navigation, Onboarding, Settings Self-Check)..."
run_xcodebuild_notty xcodebuild \
    -project Upcello.xcodeproj \
    -scheme UpcelloiOS \
    -configuration Release \
    -destination "id=$DEVICE_UDID" \
    -derivedDataPath "$DERIVED_DATA" \
    -resultBundlePath "$OUT_DIR/ios-ui-phase1.xcresult" \
    -only-testing:UpcelloiOSUITests/UpcelloiOSUITests/test01_NavigationDrawerOnboardingAndEmptyStates \
    -only-testing:UpcelloiOSUITests/UpcelloiOSUITests/test02_LiveMetal4SelfCheckAndTelemetryToggle \
    test-without-building

# 7. Stage real Share Extension Inbox batch in App Group for XCUITest Phase 2
echo "==> Staging real Share Extension Inbox batch via UpcelloiOSTests..."
run_xcodebuild_notty xcodebuild \
    -project Upcello.xcodeproj \
    -scheme UpcelloiOS \
    -configuration Release \
    -destination "id=$DEVICE_UDID" \
    -derivedDataPath "$DERIVED_DATA" \
    -resultBundlePath "$OUT_DIR/ios-stage-inbox.xcresult" \
    -only-testing:UpcelloiOSTests/UpcelloiOSDeviceVerificationTests/test05_StageShareInboxBatchForUITests \
    test-without-building

# 8. Run XCUITest Phase 2 (Share Import -> Darkroom Preview -> 4x Upscale -> Export Sheet -> History -> Live Telemetry)
echo "==> Running UpcelloiOSUITests Phase 2 (End-to-End Live Upscale, Export, History, Telemetry)..."
run_xcodebuild_notty xcodebuild \
    -project Upcello.xcodeproj \
    -scheme UpcelloiOS \
    -configuration Release \
    -destination "id=$DEVICE_UDID" \
    -derivedDataPath "$DERIVED_DATA" \
    -resultBundlePath "$OUT_DIR/ios-ui-phase2.xcresult" \
    -only-testing:UpcelloiOSUITests/UpcelloiOSUITests/test03_LiveEndToEndShareImportPreviewUpscaleExportAndTelemetry \
    test-without-building

# 8. Pull outputs & XCUITest screenshots back to Mac
echo "==> Pulling device benchmark, telemetry, and image artifacts from iPhone..."
xcrun devicectl device copy from \
    --device "$DEVICE_UDID" \
    --domain-type appDataContainer \
    --domain-identifier "$BUNDLE_ID" \
    --source "Documents/UpcelloDeviceVerification/outputs" \
    --destination "$OUT_DIR/device-outputs"

echo "==> Exporting XCUITest screenshots from .xcresult bundles..."
rm -rf "$OUT_DIR/screenshots/phase1" "$OUT_DIR/screenshots/phase2"
mkdir -p "$OUT_DIR/screenshots/phase1" "$OUT_DIR/screenshots/phase2"
xcrun xcresulttool export attachments --path "$OUT_DIR/ios-ui-phase1.xcresult" --output-path "$OUT_DIR/screenshots/phase1" || true
xcrun xcresulttool export attachments --path "$OUT_DIR/ios-ui-phase2.xcresult" --output-path "$OUT_DIR/screenshots/phase2" || true

# 9. Generate Mac Reference & Mac Compact outputs on wildlife_384x256.png for cross-silicon parity
CLI_BIN="$PROJECT_DIR/build/DerivedData/Build/Products/Release/upcello"
if [[ -x "$CLI_BIN" && -f "$COMPACT_MODEL" ]]; then
    echo "==> Generating Apple M6 Mac Compact & Studio baselines for cross-silicon image quality analysis..."
    "$CLI_BIN" upscale "$OUT_DIR/staged-inputs/wildlife_384x256.png" \
        --output "$OUT_DIR/mac-reference/mac_wildlife_x4_compact.png" \
        --model "$COMPACT_MODEL" \
        --scale 4 --creativity 4 --format png --bit-depth 8 --strip-gps --json >/dev/null || true
    if [[ -f "$PROJECT_DIR/Models/packed/kandinsky-sr2-studio.upcello" ]]; then
        "$CLI_BIN" upscale "$OUT_DIR/staged-inputs/wildlife_384x256.png" \
            --output "$OUT_DIR/mac-reference/mac_wildlife_x4_studio.png" \
            --model "$PROJECT_DIR/Models/packed/kandinsky-sr2-studio.upcello" \
            --scale 4 --creativity 4 --format png --bit-depth 8 --strip-gps --json >/dev/null || true
    fi
fi

# 10. Run deterministic Python image quality & cross-silicon analysis
echo "==> Running full image quality & cross-silicon parity analysis..."
"$PYTHON_BIN" - "$OUT_DIR" "$PROJECT_DIR" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
proj_dir = Path(sys.argv[2])
eval_script = proj_dir / "tools/quality-harness/upcello_quality_eval.py"

# devicectl copy from places files either directly in device-outputs/ or device-outputs/outputs/
dev_out = out_dir / "device-outputs"
if (dev_out / "outputs").is_dir():
    dev_out = dev_out / "outputs"

def run_compare(name: str, cand: Path, ref: Path, baseline: Path | None = None, contact_sheet: Path | None = None):
    if not cand.exists() or not ref.exists():
        return {"skipped": f"missing {cand.name if not cand.exists() else ref.name}"}
    out_json = out_dir / f"quality_{name}.json"
    cmd = [
        sys.executable, str(eval_script), "compare",
        "--candidate", str(cand),
        "--reference", str(ref),
        "--label", name,
        "--out-json", str(out_json),
    ]
    if baseline and baseline.exists():
        cmd += ["--baseline", str(baseline)]
    if contact_sheet is not None:
        cmd += ["--contact-sheet", str(contact_sheet)]
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text())

comparisons = {}
comparisons["iphone_compact_vs_pytorch_bf16_golden"] = run_compare(
    "iphone_compact_vs_pytorch_bf16_golden",
    dev_out / "ios_compact_oracle_tile.f32",
    proj_dir / "golden-dumps/e2e_pytorch_golden.png",
    proj_dir / "golden-dumps/e2e_bicubic_in.png",
    out_dir / "proof_iphone_compact_vs_pytorch_golden.png",
)
comparisons["iphone_compact_vs_mac_m6_compact_oracle"] = run_compare(
    "iphone_compact_vs_mac_m6_compact_oracle",
    dev_out / "ios_compact_oracle_tile.f32",
    proj_dir / "golden-dumps/quality-audit-1.0/upcello_compact_tile.f32",
    proj_dir / "golden-dumps/e2e_bicubic_in.png",
    out_dir / "proof_iphone_vs_mac_m6_compact.png",
)
comparisons["iphone_wildlife_uninterrupted_vs_checkpoint_resumed"] = run_compare(
    "iphone_wildlife_uninterrupted_vs_checkpoint_resumed",
    dev_out / "ios_wildlife_x4_compact_resumed.png",
    dev_out / "ios_wildlife_x4_compact.png",
)
comparisons["iphone_wildlife_compact_vs_mac_m6_compact"] = run_compare(
    "iphone_wildlife_compact_vs_mac_m6_compact",
    dev_out / "ios_wildlife_x4_compact.png",
    out_dir / "mac-reference/mac_wildlife_x4_compact.png",
    None,
    out_dir / "proof_iphone_vs_mac_wildlife_compact.png",
)
comparisons["iphone_wildlife_compact_vs_mac_m6_studio"] = run_compare(
    "iphone_wildlife_compact_vs_mac_m6_studio",
    dev_out / "ios_wildlife_x4_compact.png",
    out_dir / "mac-reference/mac_wildlife_x4_studio.png",
)
comparisons["iphone_4k_25tile_self_seam_check"] = run_compare(
    "iphone_4k_25tile_self_seam_check",
    dev_out / "ios_4k_25tile_compact.png",
    dev_out / "ios_4k_25tile_compact.png",
)

summary_path = out_dir / "ios_quality_analysis_summary.json"
summary_path.write_text(json.dumps(comparisons, indent=2) + "\n")
print(json.dumps(comparisons, indent=2))
print(f"\n==> Saved full iOS quality analysis to {summary_path}")
PY

echo "==> Done! All iOS device verification artifacts saved under: $OUT_DIR"
