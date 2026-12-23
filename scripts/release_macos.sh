#!/usr/bin/env bash
# Builds, Developer ID signs (inside-out), Apple notarizes, staples, and verifies
# macOS release artifacts for Upcello (App + bundled CLI/MCP DMG + standalone CLI/MCP DMG).
#
# Usage:
#   ./scripts/release_macos.sh [--skip-notarize]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

SKIP_NOTARIZE=0
for arg in "$@"; do
    case "$arg" in
        --skip-notarize) SKIP_NOTARIZE=1 ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

VERSION="$(/usr/bin/python3 -c 'import json; print(json.load(open("config/public-product-facts.json"))["version"])')"
SIGN_IDENTITY="${UPCELLO_SIGN_IDENTITY:-Developer ID Application: PATRICE DERY (FK2D8X36G2)}"
ASC_BIN="${UPCELLO_ASC_BIN:-/opt/homebrew/bin/asc}"
DERIVED_DATA="$PROJECT_DIR/build/ReleaseDerivedData"
DIST_DIR="$PROJECT_DIR/dist/macos"

APP_DMG="$DIST_DIR/Upcello-${VERSION}-macos27.dmg"
CLI_DMG="$DIST_DIR/Upcello-${VERSION}-macos27-cli.dmg"
APP_OUT="$DIST_DIR/Upcello.app"
CLI_STAGE_ROOT="$DIST_DIR/cli-dmg-stage"
APP_STAGE_ROOT="$DIST_DIR/app-dmg-stage"

echo "======================================================================"
echo " Upcello macOS ${VERSION} Release Pipeline"
echo " Identity : ${SIGN_IDENTITY}"
echo " Notarize : $([[ $SKIP_NOTARIZE -eq 1 ]] && echo 'SKIPPED' || echo 'ENABLED (asc)')"
echo "======================================================================"

# 1. Verify signing identity & tooling up front
if ! security find-identity -v -p codesigning | grep -Fq "$SIGN_IDENTITY"; then
    echo "ERROR: Signing identity not found in keychain: $SIGN_IDENTITY" >&2
    exit 1
fi
if [[ $SKIP_NOTARIZE -eq 0 ]]; then
    if [[ ! -x "$ASC_BIN" ]]; then
        echo "ERROR: asc CLI not found at $ASC_BIN" >&2
        exit 1
    fi
    "$ASC_BIN" auth status >/dev/null
fi

# 2. Regenerate Xcode project from project.yml (single source of truth)
bash "$SCRIPT_DIR/regenerate_project.sh"

# 3. Clean Release arm64 builds (strict Swift 6, -O wholemodule, ZERO diagnostics flags)
rm -rf "$DIST_DIR"
mkdir -p "$DIST_DIR"

echo "==> Building UpcelloMac (Release, arm64)..."
xcodebuild \
    -project Upcello.xcodeproj \
    -scheme UpcelloMac \
    -configuration Release \
    -destination "platform=macOS,arch=arm64" \
    -derivedDataPath "$DERIVED_DATA" \
    UPCELLO_INTERNAL_DIAGNOSTICS_SWIFT_FLAG="" \
    UPCELLO_OWNED_SWIFT_OPTIMIZATION="-O" \
    UPCELLO_OWNED_SWIFT_COMPILATION_MODE="wholemodule" \
    CODE_SIGNING_ALLOWED=NO \
    build | tail -n 15

echo "==> Building UpcelloCLI (Release, arm64)..."
xcodebuild \
    -project Upcello.xcodeproj \
    -scheme UpcelloCLI \
    -configuration Release \
    -destination "platform=macOS,arch=arm64" \
    -derivedDataPath "$DERIVED_DATA" \
    UPCELLO_INTERNAL_DIAGNOSTICS_SWIFT_FLAG="" \
    UPCELLO_OWNED_SWIFT_OPTIMIZATION="-O" \
    UPCELLO_OWNED_SWIFT_COMPILATION_MODE="wholemodule" \
    CODE_SIGNING_ALLOWED=NO \
    build | tail -n 15

PRODUCTS_DIR="$DERIVED_DATA/Build/Products/Release"
BUILT_APP="$PRODUCTS_DIR/Upcello.app"
BUILT_CLI="$PRODUCTS_DIR/upcello"
BUILT_KERNELS_BUNDLE="$PRODUCTS_DIR/UpcelloRuntime_UpcelloKernels.bundle"

[[ -d "$BUILT_APP" ]] || { echo "ERROR: Missing built Upcello.app at $BUILT_APP" >&2; exit 1; }
[[ -x "$BUILT_CLI" ]] || { echo "ERROR: Missing built upcello CLI at $BUILT_CLI" >&2; exit 1; }
[[ -d "$BUILT_KERNELS_BUNDLE" ]] || { echo "ERROR: Missing shader bundle at $BUILT_KERNELS_BUNDLE" >&2; exit 1; }

# 4. Assemble Upcello.app with bundled signed upcello CLI in Contents/Helpers/
echo "==> Assembling dist/macos/Upcello.app (with embedded Contents/Helpers/upcello)..."
ditto "$BUILT_APP" "$APP_OUT"
mkdir -p "$APP_OUT/Contents/Helpers"
cp "$BUILT_CLI" "$APP_OUT/Contents/Helpers/upcello"
chmod 755 "$APP_OUT/Contents/Helpers/upcello"

# Ensure UpcelloRuntime_UpcelloKernels.bundle and precompiled metallib are staged inside Contents/Resources
APP_KERNELS_BUNDLE="$APP_OUT/Contents/Resources/UpcelloRuntime_UpcelloKernels.bundle"
if [[ ! -d "$APP_KERNELS_BUNDLE" ]]; then
    ditto "$BUILT_KERNELS_BUNDLE" "$APP_KERNELS_BUNDLE"
fi
if [[ ! -s "$APP_OUT/Contents/Resources/default.metallib" && -s "$PRODUCTS_DIR/default.metallib" ]]; then
    cp -f "$PRODUCTS_DIR/default.metallib" "$APP_OUT/Contents/Resources/default.metallib"
fi
[[ -s "$APP_OUT/Contents/Resources/default.metallib" ]] || {
    echo "ERROR: Missing precompiled default.metallib in $APP_OUT/Contents/Resources/" >&2
    exit 1
}
if [[ -d "$APP_KERNELS_BUNDLE/Contents/Resources" ]]; then
    cp -f "$APP_OUT/Contents/Resources/default.metallib" "$APP_KERNELS_BUNDLE/Contents/Resources/UpcelloKernels.metallib"
else
    cp -f "$APP_OUT/Contents/Resources/default.metallib" "$APP_KERNELS_BUNDLE/UpcelloKernels.metallib"
fi

# Strip Finder/quarantine xattrs before signing
xattr -cr "$APP_OUT"

# Static hygiene check: verify zero forbidden private APIs or debug env hooks in release binaries
echo "==> Running release binary hygiene check (Guideline 2.5.1 / 2.5.2 / 2.5.19)..."
for bin in "$APP_OUT/Contents/MacOS/Upcello" "$APP_OUT/Contents/Helpers/upcello"; do
    bash scripts/check_studio_build.sh "$bin" "$APP_OUT/Contents/Resources/default.metallib"
    if nm -u "$bin" 2>/dev/null | grep -E "_ANEClient|_dlopen" >/dev/null; then
        echo "ERROR: Forbidden private/dynamic symbol found in $bin" >&2
        exit 1
    fi
    if strings "$bin" | grep -E "UPCELLO_DEBUG_|UPCELLO_TEST_" >/dev/null; then
        echo "ERROR: Debug hook string leaked into release binary $bin" >&2
        exit 1
    fi
done
echo "    Binary hygiene PASS (0 private symbols, 0 debug hooks)."

# 5. Developer ID sign Upcello.app inside-out (Hardened Runtime + Secure Timestamp)
echo "==> Signing Upcello.app inside-out..."
if [[ -d "$APP_OUT/Contents/Resources/UpcelloRuntime_UpcelloKernels.bundle" ]]; then
    codesign --force --timestamp --sign "$SIGN_IDENTITY" \
        "$APP_OUT/Contents/Resources/UpcelloRuntime_UpcelloKernels.bundle"
fi

codesign --force --options runtime --timestamp --sign "$SIGN_IDENTITY" \
    "$APP_OUT/Contents/Helpers/upcello"

codesign --force --options runtime --timestamp \
    --entitlements "$PROJECT_DIR/Sources/UpcelloMac/UpcelloMac.entitlements" \
    --sign "$SIGN_IDENTITY" \
    "$APP_OUT"

codesign --verify --deep --strict --verbose=2 "$APP_OUT"
echo "    Upcello.app signature verified strict."

staple_with_retry() {
    local target="$1"
    local attempt=1
    while [[ $attempt -le 4 ]]; do
        if xcrun stapler staple "$target"; then
            xcrun stapler validate "$target"
            return 0
        fi
        echo "    Stapler attempt ${attempt} failed (transient CloudKit blip); retrying in 5s..." >&2
        sleep 5
        attempt=$((attempt + 1))
    done
    echo "ERROR: stapler failed for $target after 4 attempts." >&2
    return 1
}

# 6. Notarize & staple Upcello.app BEFORE creating its DMG so Upcello.app carries an offline ticket too
if [[ $SKIP_NOTARIZE -eq 0 ]]; then
    APP_NOTARY_ZIP="$DIST_DIR/Upcello-${VERSION}-notary.zip"
    echo "==> Zipping Upcello.app for direct Apple notarization..."
    ditto -c -k --sequesterRsrc --keepParent "$APP_OUT" "$APP_NOTARY_ZIP"

    echo "==> Submitting Upcello.app zip to Apple Notarization via asc..."
    "$ASC_BIN" notarization submit --file "$APP_NOTARY_ZIP" --wait --output json \
        > "$DIST_DIR/notarization-app.json"
    cat "$DIST_DIR/notarization-app.json"
    /usr/bin/python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
status = d.get("status") or d.get("data", {}).get("attributes", {}).get("status")
if status != "Accepted":
    print("ERROR: App notarization status =", status, file=sys.stderr)
    sys.exit(1)
' "$DIST_DIR/notarization-app.json"

    echo "==> Stapling notarization ticket to Upcello.app..."
    staple_with_retry "$APP_OUT"
    rm -f "$APP_NOTARY_ZIP"
fi

# 7. Create & sign Upcello.app DMG (with /Applications drop target)
mkdir -p "$APP_STAGE_ROOT"
ditto "$APP_OUT" "$APP_STAGE_ROOT/Upcello.app"
ln -s /Applications "$APP_STAGE_ROOT/Applications"
bash "$SCRIPT_DIR/create_dmg.sh" "$APP_STAGE_ROOT" "$APP_DMG" "Upcello ${VERSION}" "$SIGN_IDENTITY"
rm -rf "$APP_STAGE_ROOT"

# 8. Assemble, sign, and package standalone Upcello CLI + MCP DMG
echo "==> Assembling standalone Upcello CLI & MCP payload..."
CLI_DIR="$CLI_STAGE_ROOT/Upcello CLI"
mkdir -p "$CLI_DIR"
cp "$BUILT_CLI" "$CLI_DIR/upcello"
chmod 755 "$CLI_DIR/upcello"
ditto "$BUILT_KERNELS_BUNDLE" "$CLI_DIR/UpcelloRuntime_UpcelloKernels.bundle"
CLI_KERNELS_BUNDLE="$CLI_DIR/UpcelloRuntime_UpcelloKernels.bundle"
if [[ -d "$CLI_KERNELS_BUNDLE/Contents/Resources" ]]; then
    CLI_METALLIB="$CLI_KERNELS_BUNDLE/Contents/Resources/UpcelloKernels.metallib"
else
    CLI_METALLIB="$CLI_KERNELS_BUNDLE/UpcelloKernels.metallib"
fi
if [[ ! -s "$CLI_METALLIB" && -s "$PRODUCTS_DIR/default.metallib" ]]; then
    cp -f "$PRODUCTS_DIR/default.metallib" "$CLI_METALLIB"
fi
[[ -s "$CLI_METALLIB" ]] || {
    echo "ERROR: Missing precompiled UpcelloKernels.metallib in standalone CLI payload ($CLI_METALLIB)" >&2
    exit 1
}
cp "$PROJECT_DIR/LICENSE" "$CLI_DIR/LICENSE"

cat > "$CLI_DIR/install.sh" <<'EOF'
#!/usr/bin/env bash
# Installs the signed Upcello CLI + MCP server and its Metal 4.1 shader bundle.
# Usage:
#   ./install.sh                  # installs to /usr/local/lib/upcello + /usr/local/bin/upcello
#   ./install.sh --prefix ~/.local
set -euo pipefail

PREFIX="/usr/local"
if [[ "${1:-}" == "--prefix" && -n "${2:-}" ]]; then
    PREFIX="$2"
fi

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
LIB_DIR="${PREFIX}/lib/upcello"
BIN_DIR="${PREFIX}/bin"

path_is_writable() {
    local p="$1"
    while [[ ! -e "$p" && "$p" != "/" ]]; do
        p="$(dirname "$p")"
    done
    [[ -w "$p" ]]
}

install_files() {
    mkdir -p "$LIB_DIR" "$BIN_DIR"
    rm -rf "$LIB_DIR/UpcelloRuntime_UpcelloKernels.bundle"
    cp "$SRC_DIR/upcello" "$LIB_DIR/upcello"
    chmod 755 "$LIB_DIR/upcello"
    ditto "$SRC_DIR/UpcelloRuntime_UpcelloKernels.bundle" "$LIB_DIR/UpcelloRuntime_UpcelloKernels.bundle"
    ln -sf "$LIB_DIR/upcello" "$BIN_DIR/upcello"
}

if path_is_writable "$BIN_DIR" && path_is_writable "$LIB_DIR"; then
    install_files
else
    echo "Administrator privileges required to install into ${PREFIX}..."
    sudo mkdir -p "$LIB_DIR" "$BIN_DIR"
    sudo rm -rf "$LIB_DIR/UpcelloRuntime_UpcelloKernels.bundle"
    sudo cp "$SRC_DIR/upcello" "$LIB_DIR/upcello"
    sudo chmod 755 "$LIB_DIR/upcello"
    sudo ditto "$SRC_DIR/UpcelloRuntime_UpcelloKernels.bundle" "$LIB_DIR/UpcelloRuntime_UpcelloKernels.bundle"
    sudo ln -sf "$LIB_DIR/upcello" "$BIN_DIR/upcello"
fi

echo "Installed upcello -> ${BIN_DIR}/upcello"
"${BIN_DIR}/upcello" version
"${BIN_DIR}/upcello" doctor
EOF
chmod 755 "$CLI_DIR/install.sh"

cat > "$CLI_DIR/uninstall.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
PREFIX="/usr/local"
if [[ "${1:-}" == "--prefix" && -n "${2:-}" ]]; then
    PREFIX="$2"
fi
BIN_DIR="${PREFIX}/bin"
LIB_DIR="${PREFIX}/lib/upcello"

path_is_writable() {
    local p="$1"
    while [[ ! -e "$p" && "$p" != "/" ]]; do
        p="$(dirname "$p")"
    done
    [[ -w "$p" ]]
}

if path_is_writable "$BIN_DIR" && path_is_writable "$(dirname "$LIB_DIR")" && { [[ ! -e "$LIB_DIR" ]] || [[ -w "$LIB_DIR" ]]; }; then
    rm -f "${BIN_DIR}/upcello"
    rm -rf "${LIB_DIR}"
else
    sudo rm -f "${BIN_DIR}/upcello"
    sudo rm -rf "${LIB_DIR}"
fi
echo "Uninstalled upcello from ${PREFIX}."
EOF
chmod 755 "$CLI_DIR/uninstall.sh"

cat > "$CLI_DIR/README.txt" <<EOF
Upcello CLI & MCP Server (${VERSION}) — macOS 27.0+ (Apple Silicon M5+ / Apple10+)
================================================================================

Quick Install:
  ./install.sh                    # Installs to /usr/local/bin/upcello (prompts sudo if needed)
  ./install.sh --prefix ~/.local  # User-local install (no sudo; ensure ~/.local/bin is in PATH)

Essential Commands:
  upcello doctor                              # Verify Apple10+ Metal 4.1 hardware & lease health
  upcello models list                         # Inspect the local Studio installation
  upcello models install studio               # Download & SHA-256 verify Studio (4.20 GB)
  upcello upscale photo.png -o photo_4x.png   # 4x super-resolution (supports --scale 1|2|4)
  upcello bench --model studio --profile      # Hardware MTL4CounterHeap kernel benchmark
  upcello mcp --allow-dir ~/Pictures          # Start sandboxed stdio MCP server for AI agents

Codex project MCP config (.codex/config.toml, use a dedicated image folder):
  [mcp_servers.upcello]
  command = "/usr/local/bin/upcello"
  args = ["mcp", "--allow-dir", "/Users/<you>/Pictures/Upcello"]

JSON MCP clients (Claude Desktop / Cursor / Antigravity):
  {
    "mcpServers": {
      "upcello": {
        "command": "/usr/local/bin/upcello",
        "args": ["mcp", "--allow-dir", "/Users/<you>/Pictures"]
      }
    }
  }
EOF

xattr -cr "$CLI_DIR"

echo "==> Signing standalone upcello CLI & shader bundle..."
codesign --force --timestamp --sign "$SIGN_IDENTITY" "$CLI_DIR/UpcelloRuntime_UpcelloKernels.bundle"
codesign --force --options runtime --timestamp --sign "$SIGN_IDENTITY" "$CLI_DIR/upcello"
codesign --verify --strict --verbose=2 "$CLI_DIR/upcello"

# Generate package-manifest.json with SHA-256 digests
/usr/bin/python3 - "$CLI_DIR" "$VERSION" <<'PY'
import hashlib, json, os, sys
from datetime import datetime, timezone

cli_dir, version = sys.argv[1], sys.argv[2]
files = {}
for root, _, names in os.walk(cli_dir):
    for name in sorted(names):
        if name == "package-manifest.json":
            continue
        p = os.path.join(root, name)
        rel = os.path.relpath(p, cli_dir)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        files[rel] = {"bytes": os.path.getsize(p), "sha256": h.hexdigest()}

manifest = {
    "product": "upcello-cli",
    "version": version,
    "platform": "macos-arm64",
    "minimumMacOS": "27.0",
    "builtAtUTC": datetime.now(timezone.utc).isoformat(),
    "files": files,
}
with open(os.path.join(cli_dir, "package-manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
PY

bash "$SCRIPT_DIR/create_dmg.sh" "$CLI_STAGE_ROOT" "$CLI_DMG" "Upcello CLI ${VERSION}" "$SIGN_IDENTITY"
rm -rf "$CLI_STAGE_ROOT"

# 9. Notarize & staple BOTH DMGs via asc
if [[ $SKIP_NOTARIZE -eq 0 ]]; then
    for dmg_pair in "app-dmg:$APP_DMG" "cli-dmg:$CLI_DMG"; do
        label="${dmg_pair%%:*}"
        dmg_path="${dmg_pair#*:}"
        echo "==> Submitting $(basename "$dmg_path") to Apple Notarization via asc..."
        "$ASC_BIN" notarization submit --file "$dmg_path" --wait --output json \
            > "$DIST_DIR/notarization-${label}.json"
        cat "$DIST_DIR/notarization-${label}.json"
        /usr/bin/python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
status = d.get("status") or d.get("data", {}).get("attributes", {}).get("status")
if status != "Accepted":
    print("ERROR: DMG notarization status =", status, file=sys.stderr)
    sys.exit(1)
' "$DIST_DIR/notarization-${label}.json"

        echo "==> Stapling notarization ticket to $(basename "$dmg_path")..."
        staple_with_retry "$dmg_path"
    done
fi

# 10. Gatekeeper & Live Smoke Verification from Mounted DMGs
echo "==> Running Gatekeeper & live DMG verification..."
if [[ $SKIP_NOTARIZE -eq 0 ]]; then
    spctl -a -vvv -t exec "$APP_OUT"
    spctl -a -vvv -t open --context context:primary-signature "$APP_DMG"
    spctl -a -vvv -t open --context context:primary-signature "$CLI_DMG"
fi

# Mount CLI DMG, test direct + symlinked execution + live MCP JSON-RPC initialize/tools/list
MNT_CLI="$(mktemp -d /tmp/upcello-mnt-cli-XXXXXX)"
SYMLINK_TEST="$(mktemp -u /tmp/upcello-symlink-XXXXXX)"
cleanup_mnt() {
    rm -f "$SYMLINK_TEST"
    hdiutil detach "$MNT_CLI" -quiet 2>/dev/null || true
    rmdir "$MNT_CLI" 2>/dev/null || true
}
trap cleanup_mnt EXIT

hdiutil attach "$CLI_DMG" -nobrowse -readonly -mountpoint "$MNT_CLI" >/dev/null
CLI_MOUNTED="$MNT_CLI/Upcello CLI/upcello"
ln -sf "$CLI_MOUNTED" "$SYMLINK_TEST"

echo "    Testing mounted CLI version, precompiled metallib & doctor..."
[[ -s "$MNT_CLI/Upcello CLI/UpcelloRuntime_UpcelloKernels.bundle/Contents/Resources/UpcelloKernels.metallib" || \
   -s "$MNT_CLI/Upcello CLI/UpcelloRuntime_UpcelloKernels.bundle/UpcelloKernels.metallib" ]] || {
    echo "ERROR: Mounted CLI DMG is missing precompiled UpcelloKernels.metallib" >&2
    exit 1
}
"$CLI_MOUNTED" version
"$CLI_MOUNTED" doctor --json | head -n 8
echo "    Testing symlinked CLI shader lookup (smoke)..."
"$SYMLINK_TEST" smoke
echo "    Testing bundled Upcello.app/Contents/Helpers/upcello via symlink..."
APP_CLI_LINK="$(mktemp -u /tmp/upcello-appcli-XXXXXX)"
ln -sf "$APP_OUT/Contents/Helpers/upcello" "$APP_CLI_LINK"
"$APP_CLI_LINK" version
"$APP_CLI_LINK" smoke
rm -f "$APP_CLI_LINK"
echo "    Testing live MCP stdio initialize + tools/list..."
MCP_OUT="$(printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n' | "$SYMLINK_TEST" mcp --allow-dir /tmp)"
echo "$MCP_OUT" | grep -q '"protocolVersion"' || { echo "ERROR: MCP initialize failed" >&2; exit 1; }
echo "$MCP_OUT" | grep -q 'upcello_upscale_image' || { echo "ERROR: MCP tools/list failed" >&2; exit 1; }
echo "    Mounted CLI & MCP live smoke PASS."

cleanup_mnt
trap - EXIT

# 11. Emit SHA256SUMS.txt & release-metadata.json
(
    cd "$DIST_DIR"
    shasum -a 256 "$(basename "$APP_DMG")" "$(basename "$CLI_DMG")" > SHA256SUMS.txt
)
cat "$DIST_DIR/SHA256SUMS.txt"

/usr/bin/python3 - "$DIST_DIR" "$VERSION" "$APP_DMG" "$CLI_DMG" "$SKIP_NOTARIZE" <<'PY'
import hashlib, json, os, subprocess, sys
from datetime import datetime, timezone

dist_dir, version, app_dmg, cli_dmg, skip_notarize = sys.argv[1:]
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
meta = {
    "version": version,
    "gitCommit": git_rev,
    "builtAtUTC": datetime.now(timezone.utc).isoformat(),
    "notarized": skip_notarize == "0",
    "artifacts": [
        {
            "kind": "macos-app-dmg",
            "filename": os.path.basename(app_dmg),
            "bytes": os.path.getsize(app_dmg),
            "sha256": sha256(app_dmg),
        },
        {
            "kind": "macos-cli-dmg",
            "filename": os.path.basename(cli_dmg),
            "bytes": os.path.getsize(cli_dmg),
            "sha256": sha256(cli_dmg),
        },
    ],
}
with open(os.path.join(dist_dir, "release-metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)
PY

echo "======================================================================"
echo " Upcello macOS ${VERSION} Release Artifacts Ready:"
echo "   App DMG : $APP_DMG"
echo "   CLI DMG : $CLI_DMG"
echo "   Checksums: $DIST_DIR/SHA256SUMS.txt"
echo "======================================================================"
