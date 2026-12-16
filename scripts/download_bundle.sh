#!/usr/bin/env bash
# Download the offline bundle parts from the private GitHub release and check them.
# The parts (each under 2 GB, so they fit any USB drive) are kept; join them on the
# offline machine as HOW-TO-INSTALL.txt says. Needs a GitHub token that can read the
# repository, in GITHUB_TOKEN:
#   GITHUB_TOKEN=... scripts/download_bundle.sh [output folder, default .]
# Optional: TAG (default: the latest release), ONLY (download only names matching a pattern).
set -euo pipefail

REPO=rostyslavmykytiuk1/tts-backend
OUT=$(realpath -m "${1:-.}")
: "${GITHUB_TOKEN:?set GITHUB_TOKEN to a token that can read $REPO}"
mkdir -p "$OUT"
header=$(mktemp)                       # the token goes in a file, not on the command line
trap 'rm -f "$header" "$OUT/.release.json" "$OUT/.assets.txt"' EXIT
chmod 600 "$header"
printf 'Authorization: Bearer %s\n' "$GITHUB_TOKEN" > "$header"
release=${TAG:+tags/$TAG}

curl -fsS -H @"$header" -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/$REPO/releases/${release:-latest}" > "$OUT/.release.json"
python3 - "$OUT/.release.json" "${ONLY:-}" > "$OUT/.assets.txt" <<'PY'
import json, re, sys
release, only = json.load(open(sys.argv[1])), sys.argv[2]
print("release:", release["tag_name"], file=sys.stderr)
for a in release["assets"]:
    if not only or re.search(only, a["name"]):
        print(a["id"], a["name"], a["size"])
PY
while read -r id name size; do
    echo "downloading $name ($((size / 1000000)) MB)"
    curl -fL --retry 3 -C - -H @"$header" -H "Accept: application/octet-stream" \
        -o "$OUT/$name" "https://api.github.com/repos/$REPO/releases/assets/$id"
done < "$OUT/.assets.txt"

cd "$OUT"
if ls lighttts-offline.tar.part-* >/dev/null 2>&1; then
    # check the parts as one stream, without writing a joined copy
    expected=$(cut -d' ' -f1 lighttts-offline.tar.sha256)
    actual=$(cat lighttts-offline.tar.part-* | sha256sum | cut -d' ' -f1)
    if [ "$expected" != "$actual" ]; then
        echo "checksum mismatch: delete the lighttts-offline.tar.part-* files and run again" >&2
        exit 1
    fi
    echo "parts checked: OK. Copy this folder to the offline machine and follow HOW-TO-INSTALL.txt"
fi
