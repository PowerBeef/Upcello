#!/usr/bin/env bash
# Unified Upcello developer loop: regenerate, build, test, metal-check, smoke.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DERIVED_DATA="$PROJECT_DIR/build/DerivedData"
cd "$PROJECT_DIR"

CMD="${1:-check}"

resolve_metal_bin() {
    local search_path
    search_path="$(xcodebuild -showComponent MetalToolchain 2>/dev/null | awk -F': ' '/Toolchain Search Path:/ {print $2; exit}')"
    if [[ -n "$search_path" && -x "$search_path/Metal.xctoolchain/usr/bin/metal" ]]; then
        echo "$search_path/Metal.xctoolchain/usr/bin"
        return 0
    fi
    return 1
}

compile_metal_shaders() {
    echo "==> Verifying offline MSL 4.1 compilation (metal -std=metal4.1 -Werror)..."
    mkdir -p "$PROJECT_DIR/build/metal"
    local sdk_path metal_bin shader base air_out
    sdk_path="$(xcrun --sdk macosx --show-sdk-path)"
    metal_bin="$(resolve_metal_bin || true)"
    local air_files=()
    for shader in Packages/UpcelloRuntime/Sources/UpcelloKernels/Shaders/*.metal; do
        base="$(basename "$shader" .metal)"
        air_out="$PROJECT_DIR/build/metal/${base}.air"
        echo "    Compiling $base.metal..."
        if [[ -n "$metal_bin" ]]; then
            "$metal_bin/metal" -isysroot "$sdk_path" -std=metal4.1 -Werror -c "$shader" -o "$air_out"
        else
            xcrun -sdk macosx metal -std=metal4.1 -Werror -c "$shader" -o "$air_out"
        fi
        air_files+=("$air_out")
    done
    if [[ -n "$metal_bin" ]]; then
        "$metal_bin/metallib" "${air_files[@]}" -o "$PROJECT_DIR/build/metal/UpcelloKernels.metallib"
    else
        xcrun -sdk macosx metallib "${air_files[@]}" -o "$PROJECT_DIR/build/metal/UpcelloKernels.metallib"
    fi
    echo "==> Compiled build/metal/UpcelloKernels.metallib cleanly (${#air_files[@]} shaders)."
}

case "$CMD" in
    regenerate)
        bash "$SCRIPT_DIR/regenerate_project.sh"
        ;;
    metal-check)
        compile_metal_shaders
        ;;
    runtime-test)
        swift test --package-path Packages/UpcelloRuntime -c release
        ;;
    build)
        [[ -d Upcello.xcodeproj ]] || bash "$SCRIPT_DIR/regenerate_project.sh"
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloMac -configuration Release \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloCLI -configuration Release \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloiOS -configuration Release \
            -destination "generic/platform=iOS" \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        ;;
    test)
        [[ -d Upcello.xcodeproj ]] || bash "$SCRIPT_DIR/regenerate_project.sh"
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloMac -configuration Release \
            -derivedDataPath "$DERIVED_DATA" \
            UPCELLO_OWNED_SWIFT_OPTIMIZATION=-Onone \
            UPCELLO_OWNED_SWIFT_COMPILATION_MODE=singlefile \
            UPCELLO_OWNED_TESTABILITY=YES \
            CODE_SIGNING_ALLOWED=NO test
        ;;
    smoke)
        [[ -d Upcello.xcodeproj ]] || bash "$SCRIPT_DIR/regenerate_project.sh"
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloCLI -configuration Release \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        "$DERIVED_DATA/Build/Products/Release/upcello" doctor
        "$DERIVED_DATA/Build/Products/Release/upcello" smoke --bench
        ;;
    check)
        bash "$SCRIPT_DIR/regenerate_project.sh"
        compile_metal_shaders
        swift test --package-path Packages/UpcelloRuntime -c release
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloMac -configuration Release \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO test
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloCLI -configuration Release \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloiOS -configuration Release \
            -destination "generic/platform=iOS" \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        "$DERIVED_DATA/Build/Products/Release/upcello" doctor --json
        "$DERIVED_DATA/Build/Products/Release/upcello" smoke --bench
        ;;
    *)
        echo "usage: ./scripts/dev.sh [regenerate|metal-check|runtime-test|build|test|smoke|check]" >&2
        exit 2
        ;;
esac
