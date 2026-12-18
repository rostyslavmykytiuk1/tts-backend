#!/usr/bin/env bash
# Build a folder that installs lighttts on a Linux x86_64 machine with no internet.
# Run from the project root on an online Linux x86_64 machine:
#   scripts/build_packages.sh [output folder, default dist/lighttts-packages]
# Copy the output folder to the target machine and run install.sh inside it.
set -euo pipefail

OUT=$(realpath -m "${1:-dist/lighttts-packages}")
# Never wipe a folder that is not an earlier package folder (".", ~/Downloads, a USB drive ...).
if [ -e "$OUT" ] && ! [ -f "$OUT/.lighttts-packages" ] \
        && ! { [ -f "$OUT/install.sh" ] && [ -f "$OUT/requirements.txt" ]; }; then
    echo "refusing to overwrite $OUT: it exists and is not an earlier package folder" >&2; exit 1
fi
# The packages must match a commit, so a fix is never shipped half-done.
if [ -n "$(git status --porcelain 2>/dev/null)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
    echo "uncommitted changes: commit first (or set ALLOW_DIRTY=1 for a test build)" >&2; exit 1
fi
if [ ! -f exported/ljspeech/model.json ] && [ "${NO_DEMO:-0}" != 1 ]; then
    echo "exported/ljspeech (the English demo voice) is missing: export it first, or set NO_DEMO=1" >&2
    exit 1
fi
[ -f models/vocos-mel-24khz/pytorch_model.bin ] && [ -f models/faster-whisper-large-v3-turbo/model.bin ] \
    || scripts/download_models.sh
rm -rf "$OUT"
mkdir -p "$OUT/wheels" "$OUT/bin" "$OUT/models" "$OUT/project"
touch "$OUT/.lighttts-packages"  # marks the folder as ours, so a failed build can be rerun

echo "== uv and a standalone Python 3.12"
cp "$(command -v uv)" "$OUT/bin/uv"
UV_PYTHON_INSTALL_DIR="$OUT/python" uv python install 3.12
# uv adds a convenience link with an absolute path into this folder; it would break after
# the folder moves, so keep only the real cpython-3.12.<patch> folder.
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
"$PY" - "$OUT"/wheels/lighttts-*.whl <<'PY'
import pathlib, sys, zipfile
inside = {n for n in zipfile.ZipFile(sys.argv[1]).namelist() if n.endswith(".py")}
expected = {str(p.relative_to("src")) for p in pathlib.Path("src/lighttts").rglob("*.py")}
missing = sorted(expected - inside)
sys.exit(f"wheel is missing: {missing}" if missing else 0)
PY

echo "== model files"
cp -r models/vocos-mel-24khz models/faster-whisper-large-v3-turbo "$OUT/models/"

echo "== project files"
cp -r src configs eval scripts tests pyproject.toml uv.lock README.md GUIDE.md .python-version \
    "$OUT/project/"
if [ "${NO_DEMO:-0}" != 1 ]; then  # only the English demo voice, never other voices in exported/
    mkdir -p "$OUT/project/exported" && cp -r exported/ljspeech "$OUT/project/exported/"
fi
find "$OUT/project" -name __pycache__ -prune -exec rm -rf {} +
cp scripts/packages_install.sh "$OUT/install.sh"
printf 'commit %s\nbuilt %s\n' "$(git rev-parse HEAD 2>/dev/null || echo unknown)" \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/BUILD_INFO.txt"

du -sh "$OUT" "$OUT"/wheels "$OUT"/models "$OUT"/python
echo "packages ready: $OUT"
