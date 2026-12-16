#!/usr/bin/env bash
# Prepare a fresh Linux machine with an NVIDIA GPU for the English test runs.
# Run from the project root with internet access and `uv` on PATH.
set -euo pipefail

uv sync --extra cu126 --extra eval

if [ ! -f data/ljspeech/train.jsonl ]; then
    mkdir -p data/raw
    curl -sSL --retry 3 -o data/raw/LJSpeech-1.1.tar.bz2 \
        https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
    tar -xjf data/raw/LJSpeech-1.1.tar.bz2 -C data/raw
    rm data/raw/LJSpeech-1.1.tar.bz2
    uv run python -m lighttts.data.prepare --raw data/raw/LJSpeech-1.1 --out data/ljspeech \
        --config configs/base.yaml configs/ljspeech.yaml --exclude configs/ljspeech_exclude.txt
    rm -rf data/raw
fi

uv run python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("charactr/vocos-mel-24khz", local_dir="models/vocos-mel-24khz",
                  allow_patterns=["config.yaml", "pytorch_model.bin", "README.md"])
PY
uv run python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
