#!/usr/bin/env bash
# Install lighttts from a bundle built by scripts/build_bundle.sh; needs no internet.
# Usage (inside the bundle folder): ./install.sh [target folder, default ~/lighttts]
set -euo pipefail

BUNDLE=$(cd "$(dirname "$0")" && pwd)
TARGET=$(realpath -m "${1:-$HOME/lighttts}")
export UV_OFFLINE=1 UV_NO_CACHE=1 HF_HUB_OFFLINE=1

mkdir -p "$TARGET"
cp -r "$BUNDLE/project/." "$TARGET/"
mkdir -p "$TARGET/models"
cp -r "$BUNDLE/models/." "$TARGET/models/"
rm -rf "$TARGET/.tools"
mkdir -p "$TARGET/.tools"
cp -r "$BUNDLE/python" "$TARGET/.tools/python"
find "$TARGET/.tools/python" -mindepth 1 -maxdepth 1 -type l -delete  # links into the bundle
cp "$BUNDLE/bin/uv" "$TARGET/.tools/uv"
PY=$(ls -d "$TARGET"/.tools/python/cpython-3.12.*/bin/python3.12 | head -1)
UV="$TARGET/.tools/uv"

cd "$TARGET"
mkdir -p data/raw runs exported  # where recordings, training output and voices go
rm -rf .venv
"$UV" venv --quiet --python "$PY" .venv
"$UV" pip install --quiet --python .venv/bin/python --offline --no-index \
    --find-links "$BUNDLE/wheels" -r "$BUNDLE/requirements.txt"
"$UV" pip install --quiet --python .venv/bin/python --offline --no-index --no-deps \
    --find-links "$BUNDLE/wheels" lighttts

.venv/bin/python -c "import torch, lighttts; print('installed: torch', torch.__version__, \
'| CUDA available:', torch.cuda.is_available())"
echo "done. Activate with: source $TARGET/.venv/bin/activate"
echo "check it with:      cd $TARGET && scripts/selftest.sh"
