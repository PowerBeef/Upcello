#!/usr/bin/env bash
# Automated Physical iPhone/iPad (Apple10+, iOS 27+) Verification Runner:
#   1. Builds & signs UpcelloiOS + UpcelloiOSTests + UpcelloiOSUITests
#   2. Stages Studio UPCM weights (4.20 GB) + oracle & real-photo inputs onto the connected device
#   3. Runs hosted hardware smoke, 3x Studio 512 MiB strip oracle benchmark + 25-bucket MTL4CounterHeap telemetry,
#      multi-tile GPS stripping + bit-exact checkpoint resume, and 4K 25-tile soak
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
MODELS_DIR="${UPCELLO_MODELS_DIR:-$PROJECT_DIR/Models/packed}"
STUDIO_MODEL="$MODELS_DIR/kandinsky-sr2-studio.upcello"
CLI_BIN="${UPCELLO_CLI_BIN:-$PROJECT_DIR/build/DerivedData/Build/Products/Release/upcello}"
DERIVED_DATA="$PROJECT_DIR/build/DerivedData-iOSDevice"
SKIP_4K_SOAK="${UPCELLO_SKIP_4K_SOAK:-0}"
UI_ONLY="${UPCELLO_UI_ONLY:-0}"

PYTHON_BIN="$PROJECT_DIR/tools/model-packer/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Missing packer environment. Run ./scripts/dev.sh bootstrap" >&2
    exit 1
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
mkdir -p "$OUT_DIR"
OUT_DIR="$(mktemp -d "$OUT_DIR/run.XXXXXX")"
echo "==> Verification run: $OUT_DIR"
mkdir -p "$OUT_DIR/screenshots" "$OUT_DIR/mac-reference" "$OUT_DIR/staged-inputs"
./scripts/regenerate_project.sh >/dev/null
if [[ "$UI_ONLY" != "1" ]]; then
    [[ -x "$CLI_BIN" ]] || { echo "Run ./scripts/dev.sh cli before device comparison" >&2; exit 1; }
    ./scripts/quality_eval.sh prepare --device --out-dir "$OUT_DIR/staged-inputs" --verify-studio "$MODELS_DIR"
fi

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

# 4. Stage Studio model + oracle & real-photo inputs directly into Documents/ (always writable on device)
# Pull test01 smoke report to check if studioModelInstalled is already true in ModelStore
xcrun devicectl device copy from \
    --device "$DEVICE_UDID" \
    --domain-type appDataContainer \
    --domain-identifier "$BUNDLE_ID" \
    --source "Documents/UpcelloDeviceVerification/outputs/ios_hardware_smoke_report.json" \
    --destination "$OUT_DIR/ios_hardware_smoke_report.json"

REMOTE_HAS_MODEL="$("$PYTHON_BIN" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["studioModelInstalled"]))' "$OUT_DIR/ios_hardware_smoke_report.json")"

LOCAL_MODEL_SIZE="$(stat -f%z "$STUDIO_MODEL")"
if [[ "$REMOTE_HAS_MODEL" -eq 0 ]]; then
    echo "==> Copying kandinsky-sr2-studio.upcello ($(numfmt --to=iec "$LOCAL_MODEL_SIZE" 2>/dev/null || echo "${LOCAL_MODEL_SIZE} B")) to iPhone Documents/..."
    xcrun devicectl device copy to \
        --device "$DEVICE_UDID" \
        --domain-type appDataContainer \
        --domain-identifier "$BUNDLE_ID" \
        --source "$STUDIO_MODEL" \
        --destination "Documents/kandinsky-sr2-studio.upcello"
else
    echo "==> kandinsky-sr2-studio.upcello already present on iPhone (reusing)."
fi

echo "==> Staging oracle and photographic test inputs into device Documents/..."
for fixture in golden_bicubic.f32 wildlife_384x256.png wildlife_1024x1024.png; do
    xcrun devicectl device copy to \
        --device "$DEVICE_UDID" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
        --source "$OUT_DIR/staged-inputs/$fixture" --destination "Documents/$fixture"
done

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
    -parallel-testing-enabled NO "${UNIT_TESTS[@]}" \
    test-without-building </dev/null
fi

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

# Verify every selected case actually ran. XCTest permits successful all-skipped runs.
verify_result() {
    xcrun xcresulttool get test-results summary --path "$OUT_DIR/$1.xcresult" | \
        "$PYTHON_BIN" -c 'import json,sys; r=json.load(sys.stdin); sys.exit(0 if r["passedTests"] == int(sys.argv[1]) and r["skippedTests"] == 0 else "Incomplete device test run")' "$2"
}
verify_result ios-ui-phase1 2
verify_result ios-stage-inbox 1
verify_result ios-ui-phase2 1
for phase in phase1 phase2; do
    xcrun xcresulttool export attachments --path "$OUT_DIR/ios-ui-$phase.xcresult" --output-path "$OUT_DIR/screenshots/$phase"
done
if [[ "$UI_ONLY" == "1" ]]; then
    echo "==> UI-only results saved under $OUT_DIR. No device quality report requested."
    exit 0
fi
verify_result ios-unit-smoke 1
verify_result ios-unit-tests "${#UNIT_TESTS[@]}"

echo "==> Pulling device artifacts and generating fresh Mac Studio 512 MiB references..."
xcrun devicectl device copy from \
    --device "$DEVICE_UDID" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --source "Documents/UpcelloDeviceVerification/outputs" --destination "$OUT_DIR/device-outputs"

"$CLI_BIN" bench-tile "$STUDIO_MODEL" --strip-512 --t 0.244 --tidx 19 \
    --rgb-in "$OUT_DIR/staged-inputs/golden_bicubic.f32" \
    --out-rgb "$OUT_DIR/mac-reference/studio.f32" --json >"$OUT_DIR/mac-reference/tile.json"
"$CLI_BIN" upscale "$OUT_DIR/staged-inputs/wildlife_384x256.png" \
    --output "$OUT_DIR/mac-reference/wildlife.png" --model "$STUDIO_MODEL" --strip-512 \
    --scale 4 --creativity 4 --format png --bit-depth 8 --strip-gps --json >"$OUT_DIR/mac-reference/photo.json"

"$PYTHON_BIN" tools/quality-harness/device_report.py "$OUT_DIR" "$SKIP_4K_SOAK"
echo "==> Device verification artifacts saved under $OUT_DIR"
