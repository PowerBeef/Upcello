#!/usr/bin/env bash
# Unified Upcello developer loop: regenerate, build, test, metal-check, smoke.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DERIVED_DATA="$PROJECT_DIR/build/DerivedData"
cd "$PROJECT_DIR"

CMD="${1:-check}"
shift || true
PYTHON_BIN="$PROJECT_DIR/tools/model-packer/.venv/bin/python"
CLI_BIN="$DERIVED_DATA/Build/Products/Release/upcello"

build_cli() {
    # Refresh both the CLI and the shared kernel bundle before either app embeds it.
    xcodebuild -quiet -project Upcello.xcodeproj -scheme UpcelloCLI -configuration Release \
        -destination 'platform=macOS,arch=arm64' -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
    bash "$SCRIPT_DIR/check_studio_build.sh" "$CLI_BIN" "$(dirname "$CLI_BIN")/default.metallib"
}

require_python() {
    if [[ ! -x "$PYTHON_BIN" ]]; then
        echo "Missing packer environment. Run ./scripts/dev.sh bootstrap" >&2
        exit 1
    fi
}

quick_checks() {
    require_python
    uv lock --directory tools/model-packer --check --offline --cache-dir "$PROJECT_DIR/build/uv-cache"
    local script
    for script in scripts/*.sh; do bash -n "$script"; done
    "$PYTHON_BIN" scripts/generate_readme_art.py --check
    "$PYTHON_BIN" -m pytest -q tools/model-packer/tests tools/quality-harness/tests
}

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
    local cache_flag="-fmodules-cache-path=$PROJECT_DIR/build/metal/ModuleCache"
    local sdk_path metal_bin shader base air_out
    sdk_path="$(xcrun --sdk macosx --show-sdk-path)"
    metal_bin="$(resolve_metal_bin || true)"
    local air_files=()
    for shader in Packages/UpcelloRuntime/Sources/UpcelloKernels/Shaders/*.metal; do
        base="$(basename "$shader" .metal)"
        air_out="$PROJECT_DIR/build/metal/${base}.air"
        echo "    Compiling $base.metal..."
        if [[ -n "$metal_bin" ]]; then
            "$metal_bin/metal" -isysroot "$sdk_path" -std=metal4.1 -Werror "$cache_flag" -c "$shader" -o "$air_out"
        else
            xcrun -sdk macosx metal -std=metal4.1 -Werror "$cache_flag" -c "$shader" -o "$air_out"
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

report_results() {
    # Quiet xcodebuild runs hide counts, skips and runtime warnings. Always show them.
    xcrun xcresulttool get test-results summary --path "$1" | "$PYTHON_BIN" -B "$SCRIPT_DIR/test_summary.py" "$1"
}

run_mac_tests() {
    require_python
    local marker status=0 bundle
    marker="$(mktemp "${TMPDIR:-/tmp}/upcello-tests.XXXXXX")"
    xcodebuild -quiet -project Upcello.xcodeproj -scheme UpcelloMac -destination "platform=macOS,arch=arm64" \
        -configuration Release -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO "$@" || status=$?
    bundle="$(newest_results -newer "$marker")"
    rm -f "$marker"
    if [[ -n "$bundle" ]]; then
        report_results "$bundle" || [[ "$status" -ne 0 ]] || status=1
    else
        echo "No new result bundle in DerivedData. Test counts are unavailable." >&2
    fi
    return "$status"
}

newest_results() {
    [[ -d "$DERIVED_DATA/Logs/Test" ]] || return 0
    find "$DERIVED_DATA/Logs/Test" -maxdepth 1 -name '*.xcresult' "$@" | sort | tail -1
}

case "$CMD" in
    results)
        require_python
        bundle="${1:-$(newest_results)}"
        [[ -n "$bundle" ]] || { echo "No result bundle. Run ./scripts/dev.sh test" >&2; exit 1; }
        report_results "$bundle"
        ;;
    preflight)
        require_python
        exec "$PYTHON_BIN" tools/quality-harness/preflight.py --cli "$CLI_BIN"
        ;;
    save-control)
        require_python
        exec "$PYTHON_BIN" tools/quality-harness/control.py "$@"
        ;;
    storage|clean|prune-qc)
        require_python
        exec "$PYTHON_BIN" -B "$SCRIPT_DIR/maintenance.py" "$CMD" "$@"
        ;;
    doctor)
        for tool in xcodegen swift xcrun uv mobilebuildmcp asc shellcheck ruff; do
            printf '%-18s %s\n' "$tool" "$(command -v "$tool" || echo missing)"
        done
        xcodebuild -version
        xcrun --sdk iphoneos --show-sdk-version
        resolve_metal_bin || xcrun --find metal
        if [[ -x "$PYTHON_BIN" ]]; then
            "$PYTHON_BIN" -c 'import numpy, PIL, pytest, sys, torch; print("Python", sys.version.split()[0], "torch", torch.__version__, "numpy", numpy.__version__, "Pillow", PIL.__version__, "pytest", pytest.__version__)'
        else
            echo "Missing packer environment. Run ./scripts/dev.sh bootstrap"
        fi
        for file in "$CLI_BIN" "${UPCELLO_GOLDEN_NPZ:-golden-dumps/golden_tile_arch_x4_c4.npz}" \
            "${UPCELLO_MODELS_DIR:-Models/packed}"/kandinsky-sr2-studio.upcello \
            "${UPCELLO_IOS_AUDITOR:-$HOME/.claude/skills/ios-app-store-conformance/scripts/audit_ios_release_bundle.py}"; do
            if [[ -s "$file" ]]; then echo "Present  $file"; else echo "Missing  $file"; fi
        done
        for file in "${UPCELLO_MODELS_DIR:-Models/packed}"/kandinsky-sr2-reference.upcello build/OfflineQC/Build/Products/Release/upcello-reference-qc; do
            if [[ -s "$file" ]]; then echo "Offline QC present  $file"; else echo "Optional offline QC absent  $file"; fi
        done
        ;;
    bootstrap)
        uv sync --directory tools/model-packer --locked --python 3.12 --extra dev
        ;;
    quick)
        quick_checks
        ;;
    lint)
        shellcheck -S warning scripts/*.sh
        ruff check --select E9,F scripts tools .claude/hooks
        ;;
    cli)
        bash "$SCRIPT_DIR/regenerate_project.sh"
        build_cli
        ;;
    bench)
        require_python
        if [[ "${1:-}" != "--help" ]]; then
            bash "$SCRIPT_DIR/regenerate_project.sh"
            build_cli
        fi
        "$PYTHON_BIN" tools/quality-harness/benchmark.py --cli "$CLI_BIN" --reference-cli "build/OfflineQC/Build/Products/Release/upcello-reference-qc" "$@"
        ;;
    ios-test-build)
        bash "$SCRIPT_DIR/regenerate_project.sh"
        xcodebuild -quiet -project Upcello.xcodeproj -scheme UpcelloiOS -configuration Release \
            -destination "generic/platform=iOS" -derivedDataPath "$PROJECT_DIR/build/DerivedData-iOSTests" \
            CODE_SIGNING_ALLOWED=NO build-for-testing
        ;;
    live-test)
        # Keep model tests out of the regular Swift Testing parallel test run.
        require_python
        "$PYTHON_BIN" -c 'import sys; sys.path.insert(0, "tools/quality-harness"); from fixtures import ROOT, verify_models; verify_models(ROOT / "Models/packed", ["studio"])'
        bash "$SCRIPT_DIR/regenerate_project.sh"
        build_cli
        export TEST_RUNNER_UPCELLO_RUN_LIVE_STREAM_TEST=1 TEST_RUNNER_UPCELLO_RUN_LIVE_CHECKPOINT_TEST=1
        run_dir="$(mktemp -d "$PROJECT_DIR/build/live-tests.XXXXXX")"
        echo "Live Studio receipts: $run_dir"
        for test in Phase2DRuntimeIOAndPipelineTests/liveStudioStreamingPNGParity M5iOSCheckpointAndPolicyTests/liveMetal4MultiTileCheckpointResumeBitExact \
            M5iOSCheckpointAndPolicyTests/liveCheckpointedExportDrainsPendingWrites; do
            result="$run_dir/${test##*/}.xcresult"
            xcodebuild -quiet -project Upcello.xcodeproj -scheme UpcelloMac -configuration Release \
                -destination "platform=macOS,arch=arm64" -derivedDataPath "$DERIVED_DATA" \
                -only-testing:"UpcelloCoreTests/$test()" -resultBundlePath "$result" CODE_SIGNING_ALLOWED=NO test
            xcrun xcresulttool get test-results summary --path "$result" | "$PYTHON_BIN" -c \
                'import json,sys; r=json.load(sys.stdin); sys.exit(0 if r["passedTests"] == 1 and r["skippedTests"] == 0 else "Live test did not run")'
        done
        ;;
    verify)
        quick_checks
        bash "$SCRIPT_DIR/dev.sh" check
        ;;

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
        [[ -f Upcello.xcodeproj/project.pbxproj && Upcello.xcodeproj/project.pbxproj -nt project.yml ]] || bash "$SCRIPT_DIR/regenerate_project.sh"
        # Build UpcelloCLI first so its post-build script refreshes UpcelloKernels.metallib
        # inside UpcelloRuntime_UpcelloKernels.bundle before UpcelloMac embeds it.
        build_cli
        xcodebuild -quiet -project Upcello.xcodeproj -scheme UpcelloMac -destination "platform=macOS,arch=arm64" -configuration Release \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        xcodebuild -quiet -project Upcello.xcodeproj -scheme UpcelloiOS -configuration Release \
            -destination "generic/platform=iOS" \
            -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
        ;;
    test)
        [[ -f Upcello.xcodeproj/project.pbxproj && Upcello.xcodeproj/project.pbxproj -nt project.yml ]] || bash "$SCRIPT_DIR/regenerate_project.sh"
        refresh_derived_metallib_if_stale
        run_mac_tests \
            UPCELLO_OWNED_SWIFT_OPTIMIZATION=-Onone \
            UPCELLO_OWNED_SWIFT_COMPILATION_MODE=singlefile \
            UPCELLO_OWNED_TESTABILITY=YES \
            test "$@"
        ;;
    smoke)
        [[ -f Upcello.xcodeproj/project.pbxproj && Upcello.xcodeproj/project.pbxproj -nt project.yml ]] || bash "$SCRIPT_DIR/regenerate_project.sh"
        build_cli
        "$CLI_BIN" doctor
        "$CLI_BIN" smoke --bench
        ;;
    check|mac-check)
        bash "$SCRIPT_DIR/regenerate_project.sh"
        compile_metal_shaders
        swift test --package-path Packages/UpcelloRuntime -c release
        # Build UpcelloCLI before UpcelloMac test so incremental DerivedData runs always
        # refresh UpcelloRuntime_UpcelloKernels.bundle/Contents/Resources/UpcelloKernels.metallib.
        build_cli
        run_mac_tests test
        app="$DERIVED_DATA/Build/Products/Release/Upcello.app/Contents"
        bash "$SCRIPT_DIR/check_studio_build.sh" "$app/MacOS/Upcello" "$app/Resources/default.metallib"
        if [[ "$CMD" == check ]]; then
            xcodebuild -quiet -project Upcello.xcodeproj -scheme UpcelloiOS -configuration Release \
                -destination "generic/platform=iOS" \
                -derivedDataPath "$DERIVED_DATA" CODE_SIGNING_ALLOWED=NO build
            app="$DERIVED_DATA/Build/Products/Release-iphoneos/Upcello.app"
            bash "$SCRIPT_DIR/check_studio_build.sh" "$app/Upcello" "$app/default.metallib"
        fi
        "$CLI_BIN" doctor --json
        "$CLI_BIN" smoke --bench
        ;;
    *)
        echo "usage: ./scripts/dev.sh [doctor|bootstrap|storage|clean|prune-qc|quick|lint|regenerate|metal-check|runtime-test|cli|build|ios-test-build|test|results|smoke|mac-check|check|verify|preflight|save-control|live-test|bench]" >&2
        exit 2
        ;;
esac
