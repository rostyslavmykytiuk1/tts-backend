#!/usr/bin/env bash
# Build a folder that installs lighttts on a Linux x86_64 machine with no internet.
# Run from the project root on an online Linux x86_64 machine:
#   scripts/build_offline_bundle.sh [output folder, default dist/lighttts-offline]
# Copy the output folder to the offline machine and run install.sh inside it.
set -euo pipefail

OUT=$(realpath -m "${1:-dist/lighttts-offline}")
WHISPER_REPO=${WHISPER_REPO:-mobiuslabsgmbh/faster-whisper-large-v3-turbo}
rm -rf "$OUT"
mkdir -p "$OUT/wheels" "$OUT/bin" "$OUT/models" "$OUT/project"

echo "== uv and a standalone Python 3.12"
cp "$(command -v uv)" "$OUT/bin/uv"
UV_PYTHON_INSTALL_DIR="$OUT/python" uv python install 3.12
# uv adds a convenience link with an absolute path into this folder; it would break after
# the bundle moves, so keep only the real cpython-3.12.<patch> folder.
find "$OUT/python" -mindepth 1 -maxdepth 1 \( -type l -o -name ".lock" -o -name ".temp" \) \
    -exec rm -rf {} +
PY=$(ls -d "$OUT"/python/cpython-3.12.*/bin/python3.12 | head -1)

echo "== package wheels (CUDA 12.6 PyTorch, evaluation and test tools)"
uv export --frozen --no-hashes --no-emit-project --extra cu126 --extra eval --group dev \
    --format requirements-txt -o "$OUT/requirements.txt"
tmp=$(mktemp -d)
uv venv --quiet --seed --python "$PY" "$tmp/venv"
"$tmp/venv/bin/pip" download --quiet --only-binary=:all: --dest "$OUT/wheels" \
    --extra-index-url https://download.pytorch.org/whl/cu126 -r "$OUT/requirements.txt"
rm -rf "$tmp"
uv build --wheel --quiet --out-dir "$OUT/wheels"
# the wheel must hold every source module (a .gitignore rule once dropped two subpackages)
python3 - "$OUT"/wheels/lighttts-*.whl <<'PY'
import pathlib, sys, zipfile
inside = {n for n in zipfile.ZipFile(sys.argv[1]).namelist() if n.endswith(".py")}
expected = {str(p.relative_to("src")) for p in pathlib.Path("src/lighttts").rglob("*.py")}
missing = sorted(expected - inside)
sys.exit(f"wheel is missing: {missing}" if missing else 0)
PY

echo "== model files"
cp -r models/vocos-mel-24khz "$OUT/models/"
uv run python - "$OUT/models" "$WHISPER_REPO" <<'PY'
import sys
from huggingface_hub import snapshot_download
out, repo = sys.argv[1], sys.argv[2]
snapshot_download(repo, local_dir=f"{out}/faster-whisper-{repo.split('faster-whisper-')[-1]}")
PY
rm -rf "$OUT"/models/*/.cache

echo "== project files"
cp -r src configs eval scripts tests pyproject.toml uv.lock README.md GUIDE.md .python-version \
    "$OUT/project/"
if [ -d exported ]; then cp -r exported "$OUT/project/"; fi  # ready-made English demo model
find "$OUT/project" -name __pycache__ -prune -exec rm -rf {} +
cp scripts/offline_install.sh "$OUT/install.sh"

du -sh "$OUT" "$OUT"/wheels "$OUT"/models "$OUT"/python
echo "bundle ready: $OUT"
