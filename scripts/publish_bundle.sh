#!/usr/bin/env bash
# Pack an offline bundle folder and publish it as a GitHub release, in parts under 2 GB.
#   GITHUB_TOKEN=... TAG=offline-bundle-v0.1.1 scripts/publish_bundle.sh [bundle folder]
# The token needs write access to the repository (classic "repo" scope, or fine-grained
# Contents: read and write). An existing release with the same tag gets its files replaced.
set -euo pipefail

REPO=rostyslavmykytiuk1/tts-backend
BUNDLE=$(realpath "${1:-dist/lighttts-offline}")
: "${GITHUB_TOKEN:?set GITHUB_TOKEN}" "${TAG:?set TAG, e.g. offline-bundle-v0.1.1}"
[ -f "$BUNDLE/install.sh" ] || { echo "$BUNDLE is not a bundle folder" >&2; exit 1; }
WORK=$(dirname "$BUNDLE")/publish-$TAG
rm -rf "$WORK"  # parts left by a failed run must not be uploaded
mkdir -p "$WORK"
header=$(mktemp)
trap 'rm -f "$header"' EXIT
chmod 600 "$header"
printf 'Authorization: Bearer %s\n' "$GITHUB_TOKEN" > "$header"
API=https://api.github.com/repos/$REPO

echo "== packing"
tar -C "$(dirname "$BUNDLE")" -cf "$WORK/lighttts-offline.tar" "$(basename "$BUNDLE")"
(cd "$WORK" && sha256sum lighttts-offline.tar > lighttts-offline.tar.sha256 \
    && split -b 1900M -d -a 1 lighttts-offline.tar lighttts-offline.tar.part- \
    && rm lighttts-offline.tar)
cat > "$WORK/HOW-TO-INSTALL.txt" <<TXT
lighttts offline bundle $TAG (Linux x86_64; training needs an NVIDIA GPU, driver 560 or newer)
$(cat "$BUNDLE/BUILD_INFO.txt" 2>/dev/null)

1. Download every file of this release into one folder (or run scripts/download_bundle.sh).
   Each part is under 2 GB, so the files fit on any USB drive. Copy the folder to the
   offline machine.
2. On the offline machine, in that folder:
     cat lighttts-offline.tar.part-* > lighttts-offline.tar
     sha256sum -c lighttts-offline.tar.sha256       # must print: lighttts-offline.tar: OK
     tar -xf lighttts-offline.tar
     lighttts-offline/install.sh ~/lighttts
     cd ~/lighttts && scripts/offline_selftest.sh   # must end with "offline self-test passed"
3. Continue with GUIDE.md (in ~/lighttts): section 3, "Check that the GPU is visible".
TXT

echo "== release $TAG"
# An unknown tag gives an empty answer; then a new release is created below.
id=$(curl -fsS -H @"$header" "$API/releases/tags/$TAG" 2>/dev/null \
     | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])" 2>/dev/null || true)
if [ -z "$id" ]; then
    body=$(python3 -c "import json,sys; print(json.dumps({'tag_name': sys.argv[1], 'name': 'Offline bundle (Linux x86_64) ' + sys.argv[1], 'body': open(sys.argv[2]).read()}))" "$TAG" "$WORK/HOW-TO-INSTALL.txt")
    id=$(curl -fsS -H @"$header" -X POST "$API/releases" -d "$body" \
         | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")
fi
# Remove every earlier bundle file, so a re-publish with fewer parts leaves no stale part.
# (Listed first, outside the loop, so a failed listing stops the script.)
old_ids=$(curl -fsS -H @"$header" "$API/releases/$id/assets?per_page=100" | python3 -c \
        "import json,sys; print(' '.join(str(a['id']) for a in json.load(sys.stdin)
         if a['name'] == 'HOW-TO-INSTALL.txt' or a['name'].startswith('lighttts-offline.tar')))")
for old in $old_ids; do
    curl -fsS -H @"$header" -X DELETE "$API/releases/assets/$old"
done
cd "$WORK"
for f in HOW-TO-INSTALL.txt lighttts-offline.tar.sha256 lighttts-offline.tar.part-*; do
    curl -fsS -o /dev/null -H @"$header" -H "Content-Type: application/octet-stream" -X POST \
        -T "$WORK/$f" "https://uploads.github.com/repos/$REPO/releases/$id/assets?name=$f"
    echo "uploaded $f"
done
cd "$(dirname "$WORK")" && rm -rf "$WORK"
echo "published $TAG"
