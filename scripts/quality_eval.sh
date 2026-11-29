#!/usr/bin/env bash
# Reproducible Upcello Image Quality, Upstream Parity & Benchmark Verification Runner.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

PYTHON_BIN="tools/model-packer/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

CLI_BIN="${UPCELLO_CLI_BIN:-$PROJECT_DIR/build/DerivedData/Build/Products/Release/upcello}"
require_cli() {
    if [[ ! -x "$CLI_BIN" ]]; then
        echo "Error: upcello CLI not found at $CLI_BIN. Build first with ./scripts/dev.sh build." >&2
        exit 1
    fi
}

MODE="${1:-oracle}"
shift || true

case "$MODE" in
    oracle)
        require_cli
        OUT_DIR="${1:-golden-dumps/quality-audit-1.0}"
        "$PYTHON_BIN" tools/quality-harness/upcello_quality_eval.py audit-tiers \
            --cli "$CLI_BIN" \
            --models-dir Models/packed \
            --tiers compact,studio,reference \
            --bicubic-f32 golden-dumps/golden_bicubic.f32 \
            --bicubic-in golden-dumps/e2e_bicubic_in.png \
            --golden-ref golden-dumps/e2e_pytorch_golden.png \
            --out-dir "$OUT_DIR"
        ;;
    photo)
        require_cli
        [[ $# -ge 1 ]] || { echo "Usage: $0 photo <image> [out-dir] [scale] [creativity]" >&2; exit 2; }
        INPUT_IMG="$1"
        OUT_DIR="${2:-golden-dumps/quality-photo-audit}"
        SCALE="${3:-4}"
        CREATIVITY="${4:-4}"
        "$PYTHON_BIN" tools/quality-harness/upcello_quality_eval.py audit-tiers \
            --cli "$CLI_BIN" \
            --models-dir Models/packed \
            --tiers compact,studio,reference \
            --input-image "$INPUT_IMG" \
            --scale "$SCALE" \
            --creativity "$CREATIVITY" \
            --out-dir "$OUT_DIR"
        ;;
    compare)
        "$PYTHON_BIN" tools/quality-harness/upcello_quality_eval.py compare "$@"
        ;;
    *)
        echo "Usage: $0 [oracle [out-dir] | photo <image> [out-dir] [scale] [creativity] | compare ...]" >&2
        exit 2
        ;;
esac
