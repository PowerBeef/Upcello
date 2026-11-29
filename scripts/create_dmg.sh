#!/usr/bin/env bash
# Creates a compressed UDZO macOS disk image (DMG) from a staging directory.
# Usage: scripts/create_dmg.sh <source_dir> <output_dmg> <volume_name> [sign_identity]
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <source_dir> <output_dmg> <volume_name> [sign_identity]" >&2
    exit 2
fi

SOURCE_DIR="$1"
OUTPUT_DMG="$2"
VOLUME_NAME="$3"
SIGN_IDENTITY="${4:-}"

if [[ ! -d "$SOURCE_DIR" ]]; then
    echo "Error: source directory does not exist: $SOURCE_DIR" >&2
    exit 1
fi

mkdir -p "$(dirname "$OUTPUT_DMG")"
rm -f "$OUTPUT_DMG"

TMP_RW_DMG="$(mktemp -u /tmp/upcello-dmg-rw-XXXXXX).dmg"
cleanup() {
    rm -f "$TMP_RW_DMG"
}
trap cleanup EXIT

# Size RW image cleanly from staging dir + 32 MiB APFS/HFS+ headroom
SRC_KB="$(du -sk "$SOURCE_DIR" | awk '{print $1}')"
SIZE_MB="$(( (SRC_KB / 1024) + 40 ))"
if [[ "$SIZE_MB" -lt 48 ]]; then
    SIZE_MB=48
fi

echo "==> Creating DMG '$VOLUME_NAME' (${SIZE_MB} MiB staging) -> $OUTPUT_DMG"
hdiutil create \
    -srcfolder "$SOURCE_DIR" \
    -volname "$VOLUME_NAME" \
    -fs HFS+ \
    -fsargs "-c c=64,a=16,e=16" \
    -format UDRW \
    -size "${SIZE_MB}m" \
    "$TMP_RW_DMG" >/dev/null

# Compress to read-only UDZO (level 9)
hdiutil convert \
    "$TMP_RW_DMG" \
    -format UDZO \
    -imagekey zlib-level=9 \
    -o "$OUTPUT_DMG" >/dev/null

if [[ -n "$SIGN_IDENTITY" ]]; then
    echo "==> Signing DMG with Developer ID..."
    codesign --force --sign "$SIGN_IDENTITY" --timestamp "$OUTPUT_DMG"
    codesign --verify --verbose=2 "$OUTPUT_DMG"
fi

echo "==> Built DMG: $OUTPUT_DMG ($(du -h "$OUTPUT_DMG" | awk '{print $1}'))"
