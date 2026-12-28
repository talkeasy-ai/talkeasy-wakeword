#!/usr/bin/env bash
# Fetch license-clean negative audio sources for the Swahili wake word pipeline.
# Resumable downloads (-C -); safe to re-run.
#
# Sources:
#   MUSAN (OpenSLR 17)  — noise + speech subsets only. The music subset is skipped:
#                         ~213 of its tracks are CC BY-SA (per-file licensing), so it is
#                         not safe for a commercial product without per-file filtering.
#   FMA small            — 8,000 x 30s music tracks (CC-BY-4.0 dataset release).
#
# Usage: bash cloud/swahili/fetch_negatives.sh [data_dir]
set -euo pipefail

DATA_DIR="${1:-cloud/swahili/data}"
mkdir -p "$DATA_DIR"

# ---- MUSAN (noise + speech) -------------------------------------------------
# Downloaded via a Hugging Face mirror (openslr.org stalls on big transfers).
# The music subset is skipped: ~213 of its tracks are CC BY-SA (per-file licensing),
# so it is not safe for a commercial product without per-file filtering.
if [ ! -d "$DATA_DIR/musan/noise" ] || [ ! -d "$DATA_DIR/musan/speech" ]; then
    echo "Downloading MUSAN noise+speech via HF mirror (FluidInference/musan)..."
    PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
    if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
        PYTHON_BIN=python
    fi
    "$PYTHON_BIN" - "$DATA_DIR/musan" <<'EOF'
import sys

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="FluidInference/musan",
    repo_type="dataset",
    allow_patterns=["noise/**", "speech/**", "README*"],
    local_dir=sys.argv[1],
)
EOF
fi

# ---- FMA small (music) -------------------------------------------------------
if [ ! -d "$DATA_DIR/fma_small" ]; then
    echo "Downloading FMA small (~7.2 GB)..."
    curl -L -C - --retry 3 -o "$DATA_DIR/fma_small.zip" \
        https://os.unil.cloud.switch.ch/fma/fma_small.zip
    # Sanity check: refuse to extract anything that isn't a zip (mirrors sometimes
    # return error pages with a 200/redirect instead of the archive)
    if ! unzip -l "$DATA_DIR/fma_small.zip" >/dev/null 2>&1; then
        echo "ERROR: downloaded file is not a valid zip (mirror returned an error page?)."
        echo "Removing it; re-run the script to retry."
        rm -f "$DATA_DIR/fma_small.zip"
        exit 1
    fi
    echo "Extracting FMA small..."
    unzip -q "$DATA_DIR/fma_small.zip" -d "$DATA_DIR"
    rm "$DATA_DIR/fma_small.zip"
fi

echo "Done. Audio now at:"
echo "  $DATA_DIR/musan/noise  ($(find "$DATA_DIR/musan/noise" -name '*.wav' | wc -l | tr -d ' ') files)"
echo "  $DATA_DIR/musan/speech ($(find "$DATA_DIR/musan/speech" -name '*.wav' | wc -l | tr -d ' ') files)"
echo "  $DATA_DIR/fma_small    ($(find "$DATA_DIR/fma_small" -type f | wc -l | tr -d ' ') files)"
