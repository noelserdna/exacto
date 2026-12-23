#!/usr/bin/env bash
# Downloads the official TinyDecide build from Hugging Face at a pinned commit and checks every file's SHA-256.
# The weights are not part of this repository (Apache-2.0, TheREZOR): they land in weights/tinydecide, which git
# ignores. Then: python3 tools/export_int.py  (writes the integer blobs to weights/int12).
#
#   tools/fetch_model.sh [destination]        default: weights/tinydecide
set -euo pipefail
REPO="TheREZOR/TinyDecide"
COMMIT="aa745b73a2db9a43bce731f0e8e5c90a6899fe2c"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/weights/tinydecide}"

# file                                SHA-256
FILES="
model.bin                          23fe9d93f2eafadbe4dc686a7dc5f309fbcba9ea1a4873d457e75d17c5bf3441
meta.json                          2fb895cfb0cdd6b11fcfb5573033e846bf4defadb3c78b9989cccfeefe06758f
README.md                          56d5fc20714431b93c628d178c6e1655e2545131dd6ce8d211cb0409cb5f8a3a
python/tinydecide/__init__.py      090f59168bf31430f802f5c6ce698bd14525ecd3128418ea812d31c78ad9adb3
python/tinydecide/corrections.py   1c6edb5ad3b9aa90db8b9321bf509f484726917b19cf747985541fdd879d092e
python/tinydecide/engine.py        c125108b87e747ed27714c4c42d6f479b909ee151e4f1a1f9be7057941d415cd
python/tests/test_conformance.py   f81203ec26252b4fcb93ad9c69540a70a7c96ef1f36587466caabe742451c7ab
conformance/cases.json             dad27cff3d51fbb4a711a419ced994d954e9d689404c4b4e8ff1372cf6c6e3e8
conformance/expected.S768.json     2615f092b6003088a8e07bf6bdf90a1a911d6b86f4627c155318871d33aedfc0
"

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

echo "$FILES" | while read -r f want; do
  [ -z "$f" ] && continue
  out="$DEST/$f"
  if [ -f "$out" ] && [ "$(sha "$out")" = "$want" ]; then
    echo "ok (cached)  $f"
    continue
  fi
  mkdir -p "$(dirname "$out")"
  curl -fsSL --retry 3 -o "$out.part" "https://huggingface.co/$REPO/resolve/$COMMIT/$f"
  got="$(sha "$out.part")"
  if [ "$got" != "$want" ]; then
    echo "SHA-256 mismatch for $f: got $got, want $want" >&2
    rm -f "$out.part"
    exit 1
  fi
  mv "$out.part" "$out"
  echo "ok           $f"
done
echo "TinyDecide $COMMIT in $DEST"
