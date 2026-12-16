#!/usr/bin/env bash
# Download the model files into models/ (needs internet; run once, from the project root).
#   models/vocos-mel-24khz              official Vocos vocoder weights (MIT)
#   models/faster-whisper-large-v3-turbo Whisper for transcript checks and evaluation (MIT)
set -euo pipefail
uv run --no-project --with huggingface_hub python - <<'PY'
from huggingface_hub import snapshot_download

for repo, folder in [("charactr/vocos-mel-24khz", "models/vocos-mel-24khz"),
                     ("mobiuslabsgmbh/faster-whisper-large-v3-turbo",
                      "models/faster-whisper-large-v3-turbo")]:
    snapshot_download(repo, local_dir=folder)
    print("ready:", folder)
PY
rm -rf models/*/.cache
