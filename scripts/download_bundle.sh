#!/usr/bin/env bash
# Download the offline bundle from the private GitHub release, then join and check it.
# Needs a GitHub token that can read the repository (classic token with "repo" scope, or a
# fine-grained token with Contents: read on it), passed in the GITHUB_TOKEN variable:
#   GITHUB_TOKEN=ghp_... scripts/download_bundle.sh [output folder, default .]
# Optional: TAG (default offline-bundle-v0.1.0), ONLY (download only names matching a pattern).
set -euo pipefail

REPO=rostyslavmykytiuk1/tts-backend
TAG=${TAG:-offline-bundle-v0.1.0}
OUT=${1:-.}
: "${GITHUB_TOKEN:?set GITHUB_TOKEN to a token that can read $REPO}"
mkdir -p "$OUT"
auth=(-H "Authorization: Bearer $GITHUB_TOKEN")

curl -fsS "${auth[@]}" -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/$REPO/releases/tags/$TAG" > "$OUT/.release.json"
python3 - "$OUT/.release.json" "${ONLY:-}" > "$OUT/.assets.txt" <<'PY'
import json, re, sys
release, only = json.load(open(sys.argv[1])), sys.argv[2]
for a in release["assets"]:
    if not only or re.search(only, a["name"]):
        print(a["id"], a["name"], a["size"])
PY
while read -r id name size; do
    echo "downloading $name ($((size / 1000000)) MB)"
    curl -fL --retry 3 -C - "${auth[@]}" -H "Accept: application/octet-stream" \
        -o "$OUT/$name" "https://api.github.com/repos/$REPO/releases/assets/$id"
done < "$OUT/.assets.txt"
rm -f "$OUT/.release.json" "$OUT/.assets.txt"

cd "$OUT"
if ls lighttts-offline.tar.part-* >/dev/null 2>&1; then
    cat lighttts-offline.tar.part-* > lighttts-offline.tar
    sha256sum -c lighttts-offline.tar.sha256
    rm lighttts-offline.tar.part-*
    echo "bundle ready: $(pwd)/lighttts-offline.tar (see HOW-TO-INSTALL.txt)"
fi
