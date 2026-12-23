#!/usr/bin/env bash
# Build, sign, export, and audit the Upcello iOS / iPadOS 27 App Store Release IPA.
# Strictly local export + conformance gate; never uploads to App Store Connect automatically.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

TEAM_ID="${UPCELLO_DEVELOPMENT_TEAM:-FK2D8X36G2}"
OUT_DIR="${UPCELLO_IOS_RELEASE_DIR:-$PROJECT_DIR/build/ios-release}"
DERIVED_DATA="$PROJECT_DIR/build/DerivedData-iOS-Archive"
ARCHIVE_PATH="$OUT_DIR/UpcelloiOS.xcarchive"
EXPORT_DIR="$OUT_DIR/export"
EXPORT_PLIST="$OUT_DIR/ExportOptions.plist"
IPA_PATH="$EXPORT_DIR/Upcello.ipa"

AUDITOR="${UPCELLO_IOS_AUDITOR:-${CODEX_HOME:-$HOME/.codex}/skills/ios-app-store-conformance/scripts/audit_ios_release_bundle.py}"
if [[ ! -f "$AUDITOR" ]]; then
    echo "Missing iOS conformance scanner. Set UPCELLO_IOS_AUDITOR to audit_ios_release_bundle.py." >&2
    exit 1
fi
./scripts/regenerate_project.sh
mkdir -p "$OUT_DIR"
rm -rf "$ARCHIVE_PATH" "$EXPORT_DIR"

cat > "$EXPORT_PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>destination</key>
    <string>export</string>
    <key>method</key>
    <string>app-store-connect</string>
    <key>signingStyle</key>
    <string>automatic</string>
    <key>stripSwiftSymbols</key>
    <true/>
    <key>teamID</key>
    <string>${TEAM_ID}</string>
    <key>uploadSymbols</key>
    <true/>
</dict>
</plist>
PLIST

echo "==> 1/3 Archiving UpcelloiOS (Release, Team ${TEAM_ID})..."
xcodebuild \
    -project Upcello.xcodeproj \
    -scheme UpcelloiOS \
    -configuration Release \
    -destination "generic/platform=iOS" \
    -derivedDataPath "$DERIVED_DATA" \
    -archivePath "$ARCHIVE_PATH" \
    -allowProvisioningUpdates \
    UPCELLO_INTERNAL_DIAGNOSTICS_SWIFT_FLAG="" \
    UPCELLO_DEVELOPMENT_TEAM="$TEAM_ID" \
    UPCELLO_IOS_APP_ENTITLEMENTS="Sources/UpcelloiOS/UpcelloiOSRelease.entitlements" \
    clean archive

app="$ARCHIVE_PATH/Products/Applications/Upcello.app"
bash "$SCRIPT_DIR/check_studio_build.sh" "$app/Upcello" "$app/default.metallib"

echo "==> 2/3 Exporting signed App Store IPA -> $IPA_PATH"
xcodebuild \
    -exportArchive \
    -archivePath "$ARCHIVE_PATH" \
    -exportPath "$EXPORT_DIR" \
    -exportOptionsPlist "$EXPORT_PLIST" \
    -allowProvisioningUpdates

echo "==> 3/3 Running Upcello iOS App Store conformance audit..."
python3 "$SCRIPT_DIR/verify_ios_release_artifacts.py" \
    --ipa "$IPA_PATH" \
    --check-toolchain

BUNDLE_ID="$(python3 -c 'import json; print(json.load(open("config/public-product-facts.json"))["platforms"]["iOS"]["bundleIdentifier"])')"
VERSION="$(python3 -c 'import json; print(json.load(open("config/public-product-facts.json"))["version"])')"
BUILD_NUMBER="$(awk '/^    CURRENT_PROJECT_VERSION:/ {gsub(/"/,"",$2); print $2}' project.yml)"
[[ "$BUILD_NUMBER" =~ ^[0-9]+$ ]] || { echo "Missing project build number" >&2; exit 1; }
python3 "$AUDITOR" --ipa "$IPA_PATH" --check-toolchain \
    --expect-bundle-id "$BUNDLE_ID" --expect-version "$VERSION" --expect-build "$BUILD_NUMBER" \
    --deny-prefix UPCELLO_DEBUG_ --deny-prefix UPCELLO_TEST_ --deny-prefix UPCELLO_RUN_LIVE_

echo "==> Both automated IPA audits completed. Review warnings before distribution: $IPA_PATH"
echo "    (Review notes packet: docs/APP_STORE_REVIEW_NOTES.md)"
echo "    Upload manually or via asc after explicit confirmation:"
echo "      /opt/homebrew/bin/asc builds upload --app <APP_ID> --ipa \"$IPA_PATH\" --wait"
