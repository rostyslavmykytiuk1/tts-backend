#!/usr/bin/env bash
# Prepare a fresh Linux machine with an NVIDIA GPU for the English test runs.
# Run from the project root with internet access and `uv` on PATH.
set -euo pipefail

uv sync --extra cu126 --extra eval
scripts/download_models.sh

if [ ! -f data/ljspeech/train.jsonl ]; then
    mkdir -p data/raw
    curl -fsSL --retry 3 -o data/raw/LJSpeech-1.1.tar.bz2 \
        https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
    tar -xjf data/raw/LJSpeech-1.1.tar.bz2 -C data/raw
    rm data/raw/LJSpeech-1.1.tar.bz2
    uv run python -m lighttts.data.prepare --raw data/raw/LJSpeech-1.1 --out data/ljspeech \
        --config configs/base.yaml configs/ljspeech.yaml --exclude configs/ljspeech_exclude.txt
    rm -rf data/raw/LJSpeech-1.1  # only the download; anything else in data/raw stays
fi

uv run python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
