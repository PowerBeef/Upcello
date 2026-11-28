#!/usr/bin/env bash
# Regenerate Upcello.xcodeproj from project.yml (never hand-edit .xcodeproj).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

if ! command -v xcodegen >/dev/null 2>&1; then
    echo "error: xcodegen is required (brew install xcodegen)." >&2
    exit 1
fi

BACKUP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/upcello-entitlements.XXXXXX")"
cleanup() {
    for f in Sources/UpcelloMac/UpcelloMac.entitlements Sources/UpcelloiOS/UpcelloiOS.entitlements Sources/UpcelloiOS/UpcelloiOSRelease.entitlements; do
        if [[ -f "$BACKUP_DIR/$(basename "$f")" ]]; then
            cp "$BACKUP_DIR/$(basename "$f")" "$f"
        fi
    done
    rm -rf "$BACKUP_DIR"
}
trap cleanup EXIT

for f in Sources/UpcelloMac/UpcelloMac.entitlements Sources/UpcelloiOS/UpcelloiOS.entitlements Sources/UpcelloiOS/UpcelloiOSRelease.entitlements; do
    if [[ -f "$f" ]]; then
        cp "$f" "$BACKUP_DIR/$(basename "$f")"
    fi
done

echo "==> Running xcodegen generate..."
xcodegen generate
echo "==> Upcello.xcodeproj regenerated cleanly."
