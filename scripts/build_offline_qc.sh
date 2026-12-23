#!/usr/bin/env bash
# Compile a separate macOS-only tool. Never write into the distribution product tree.
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/regenerate_project.sh
derived="$PWD/build/OfflineQC"
xcodebuild -quiet -project Upcello.xcodeproj -scheme UpcelloCLI -configuration Release \
    -destination 'platform=macOS,arch=arm64' -derivedDataPath "$derived" CODE_SIGNING_ALLOWED=NO \
    'OTHER_CPLUSPLUSFLAGS=$(inherited) -DUPCELLO_OFFLINE_QC=1' \
    'MTL_PREPROCESSOR_DEFINITIONS=$(inherited) UPCELLO_OFFLINE_QC=1' \
    'SWIFT_ACTIVE_COMPILATION_CONDITIONS=$(inherited) UPCELLO_OFFLINE_QC' build
products="$derived/Build/Products/Release"
if [[ "$("$products/upcello" version)" != "Upcello Reference offline QC" ]] ||
    ! LC_ALL=C grep -aq 'dit_matmul_bf16_qkv_fused' "$products/default.metallib"; then
    echo "Missing offline QC executable or Reference shaders." >&2
    exit 1
fi
cp -f "$products/upcello" "$products/upcello-reference-qc"
"$products/upcello-reference-qc" version
