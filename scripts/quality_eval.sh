#!/usr/bin/env bash
# Local parity and image quality workflows. No automatic downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="$PWD/tools/model-packer/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Missing packer environment. Run ./scripts/dev.sh bootstrap" >&2
    exit 1
fi
CLI_BIN="${UPCELLO_CLI_BIN:-$PWD/build/DerivedData/Build/Products/Release/upcello}"
QC_BIN="$PWD/build/OfflineQC/Build/Products/Release/upcello-reference-qc"
HARNESS=tools/quality-harness
MODE="${1:-help}"
shift || true
case "$MODE" in
    prepare) exec "$PYTHON_BIN" "$HARNESS/fixtures.py" "$@" ;;
    fetch) exec "$PYTHON_BIN" "$HARNESS/fetch_models.py" "$@" ;;
    compare|seams|inspect) exec "$PYTHON_BIN" "$HARNESS/upcello_quality_eval.py" "$MODE" "$@" ;;
    reference) exec "$PYTHON_BIN" "$HARNESS/reference_qc.py" --cli "$QC_BIN" "$@" ;;
    attention) exec "$PYTHON_BIN" "$HARNESS/attention_qc.py" --reference-cli "$QC_BIN" --cli "$CLI_BIN" "$@" ;;
    sustained) exec "$PYTHON_BIN" "$HARNESS/sustained.py" --reference-cli "$QC_BIN" --cli "$CLI_BIN" "$@" ;;
    sustained-summary) exec "$PYTHON_BIN" "$HARNESS/sustained_summary.py" "$@" ;;
    study) exec "$PYTHON_BIN" "$HARNESS/study.py" "$@" ;;
    oracle|photo)
        [[ -x "$CLI_BIN" ]] || { echo "Missing $CLI_BIN. Run ./scripts/dev.sh cli" >&2; exit 1; }
        args=(--reference-cli "$QC_BIN" --cli "$CLI_BIN" --models-dir "${UPCELLO_MODELS_DIR:-Models/packed}" --tiers "${UPCELLO_TIERS:-studio}")
        if [[ "$MODE" == oracle ]]; then
            [[ $# -le 1 ]] || { echo "Usage: $0 oracle [out-dir]" >&2; exit 2; }
            out="${1:-golden-dumps/quality-oracle}"
            "$PYTHON_BIN" "$HARNESS/fixtures.py" --out-dir "$out/inputs"
            args+=(--bicubic-f32 "$out/inputs/golden_bicubic.f32" --bicubic-in "$out/inputs/golden_bicubic.f32" --golden-ref "$out/inputs/golden_tile_rgb.f32")
        else
            [[ $# -ge 1 && $# -le 4 ]] || { echo "Usage: $0 photo <image> [out-dir] [scale] [creativity]" >&2; exit 2; }
            out="${2:-golden-dumps/quality-photo}"
            args+=(--input-image "$1" --scale "${3:-4}" --creativity "${4:-4}")
        fi
        if [[ "${UPCELLO_STRIP_512:-0}" == 1 ]]; then args+=(--strip-512); fi
        exec "$PYTHON_BIN" "$HARNESS/upcello_quality_eval.py" audit-tiers "${args[@]}" --out-dir "$out"
        ;;
    help|-h|--help)
        echo "Usage: $0 {prepare|fetch|oracle|photo|attention|reference|sustained|sustained-summary|study|compare|inspect|seams} ..."
        echo "Oracle, photo, attention, reference, sustained and study run model inference. See docs/DEVELOPMENT.md."
        ;;
    *) echo "Usage: $0 {prepare|fetch|oracle|photo|attention|reference|sustained|sustained-summary|study|compare|inspect|seams} ..." >&2; exit 2 ;;
esac
