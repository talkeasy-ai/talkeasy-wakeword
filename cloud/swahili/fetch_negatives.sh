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
if [ ! -d "$DATA_DIR/musan" ]; then
    echo "Downloading MUSAN (~11.7 GB)..."
    curl -L -C - --retry 3 -o "$DATA_DIR/musan.tar.gz" \
        https://www.openslr.org/resources/17/musan.tar.gz
    echo "Extracting MUSAN..."
    tar -xzf "$DATA_DIR/musan.tar.gz" -C "$DATA_DIR"
    rm "$DATA_DIR/musan.tar.gz"
    # Keep only the license-clean subsets
    rm -rf "$DATA_DIR/musan/music"
fi

# ---- FMA small (music) -------------------------------------------------------
if [ ! -d "$DATA_DIR/fma_small" ]; then
    echo "Downloading FMA small (~7.2 GB)..."
    curl -L -C - --retry 3 -o "$DATA_DIR/fma_small.tar.gz" \
        https://os.unil.cloud.switch.ch/fma/fma_small.tar.gz
    echo "Extracting FMA small..."
    tar -xzf "$DATA_DIR/fma_small.tar.gz" -C "$DATA_DIR"
    rm "$DATA_DIR/fma_small.tar.gz"
fi

echo "Done. Audio now at:"
echo "  $DATA_DIR/musan/noise  ($(find "$DATA_DIR/musan/noise" -name '*.wav' | wc -l | tr -d ' ') files)"
echo "  $DATA_DIR/musan/speech ($(find "$DATA_DIR/musan/speech" -name '*.wav' | wc -l | tr -d ' ') files)"
echo "  $DATA_DIR/fma_small    ($(find "$DATA_DIR/fma_small" -type f | wc -l | tr -d ' ') files)"
