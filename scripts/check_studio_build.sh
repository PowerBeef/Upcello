#!/usr/bin/env bash
# Reject a development QC product before testing or signing the app or CLI.
set -euo pipefail
export LC_ALL=C
bin="$1"
library="$2"
[[ -s "$bin" && -s "$library" ]] || { echo "Missing Studio executable or shader library." >&2; exit 1; }
if grep -aqE 'kandinsky-sr2-reference|Upcello Reference offline QC' "$bin"; then
    echo "Unexpected offline QC identity in $bin" >&2
    exit 1
fi
check_projections() {
    if grep -aq 'dit_matmul_bf16_qkv_fused' "$1" ||
        ! grep -aq 'dit_matmul_w8a8_qkv_fused' "$1"; then
        echo "Expected only Studio transformer projections in $1" >&2
        exit 1
    fi
}
check_projections "$library"
# The Swift package resource bundle takes precedence over default.metallib.
bundle="$(dirname "$library")/UpcelloRuntime_UpcelloKernels.bundle"
for dir in "$bundle" "$bundle/Contents/Resources"; do
    for path in "$dir/UpcelloKernels.metallib" "$dir/Shaders/UpcelloKernels.metallib"; do
        if [[ -f "$path" ]]; then check_projections "$path"; fi
    done
done
