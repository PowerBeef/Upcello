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
check_kernels() {
    if grep -aq 'dit_matmul_bf16_qkv_fused' "$1" ||
        ! grep -aq 'dit_matmul_w8a8_qkv_fused' "$1"; then
        echo "Expected only Studio transformer projections in $1" >&2
        exit 1
    fi
    # A stale bundle can pass the tier check but lack a pipeline the host selects.
    local kernel
    for kernel in dit_matmul_w8a8_ff_in_g512_paired \
                  dit_matmul_w8a8_ff_out_g256_32x128 \
                  dit_matmul_w8a8_ff_out_g512_64x256_8sg \
                  dit_matmul_w8a8_ff_out_g512_direct \
                  vae_mid_flash_attention_d512_i8qk_8sg \
                  vae_mid_flash_attention_d512_i8qk_local_8sg; do
        if grep -aqF "$kernel" "$bin" && ! grep -aqF "$kernel" "$1"; then
            echo "Missing Studio kernel $kernel in $1" >&2
            exit 1
        fi
    done
}
check_kernels "$library"
# The Swift package resource bundle takes precedence over default.metallib.
bundle="$(dirname "$library")/UpcelloRuntime_UpcelloKernels.bundle"
for dir in "$bundle" "$bundle/Contents/Resources"; do
    for path in "$dir/UpcelloKernels.metallib" "$dir/Shaders/UpcelloKernels.metallib"; do
        if [[ -f "$path" ]]; then check_kernels "$path"; fi
    done
done
