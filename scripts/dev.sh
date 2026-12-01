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

refresh_derived_metallib_if_stale() {
    local bundle_dir="$DERIVED_DATA/Build/Products/Release/UpcelloRuntime_UpcelloKernels.bundle"
    local app_bundle_dir="$DERIVED_DATA/Build/Products/Release/Upcello.app/Contents/Resources/UpcelloRuntime_UpcelloKernels.bundle"
    local target=""
    if [[ -f "$bundle_dir/Contents/Resources/UpcelloKernels.metallib" ]]; then
        target="$bundle_dir/Contents/Resources/UpcelloKernels.metallib"
    elif [[ -f "$bundle_dir/UpcelloKernels.metallib" ]]; then
        target="$bundle_dir/UpcelloKernels.metallib"
    else
        return 0
    fi

    local precompiled="$PROJECT_DIR/build/metal/UpcelloKernels.metallib"
    local need_compile=0
    local need_copy=0
    local shader
    for shader in Packages/UpcelloRuntime/Sources/UpcelloKernels/Shaders/*.metal; do
        if [[ "$shader" -nt "$target" ]]; then
            need_compile=1
            need_copy=1
            break
        fi
    done

    if [[ "$need_compile" -eq 0 && -f "$precompiled" && "$precompiled" -nt "$target" ]]; then
        need_copy=1
    fi

    if [[ "$need_compile" -eq 1 ]]; then
        echo "==> Cached DerivedData UpcelloKernels.metallib is stale; recompiling shaders..."
        compile_metal_shaders
    fi

    if [[ "$need_copy" -eq 1 && -f "$precompiled" ]]; then
        cp -f "$precompiled" "$target"
        if [[ -f "$app_bundle_dir/Contents/Resources/UpcelloKernels.metallib" ]]; then
            cp -f "$precompiled" "$app_bundle_dir/Contents/Resources/UpcelloKernels.metallib"
        fi
        echo "==> Refreshed cached UpcelloKernels.metallib in DerivedData."
    fi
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
        # Build UpcelloCLI first so its post-build script refreshes UpcelloKernels.metallib
        # inside UpcelloRuntime_UpcelloKernels.bundle before UpcelloMac embeds it.
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloCLI -configuration Release \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloMac -configuration Release \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloiOS -configuration Release \
            -destination "generic/platform=iOS" \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        ;;
    test)
        [[ -d Upcello.xcodeproj ]] || bash "$SCRIPT_DIR/regenerate_project.sh"
        refresh_derived_metallib_if_stale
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
        # Build UpcelloCLI before UpcelloMac test so incremental DerivedData runs always
        # refresh UpcelloRuntime_UpcelloKernels.bundle/Contents/Resources/UpcelloKernels.metallib.
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloCLI -configuration Release \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        xcodebuild -project Upcello.xcodeproj -scheme UpcelloMac -configuration Release \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO test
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
