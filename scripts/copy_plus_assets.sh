#!/usr/bin/env bash
# Copy LIBERO-Plus's assets into the package in parallel (small-file copies on
# a network filesystem benefit greatly from parallelism)
# Source directory: download assets.zip from HF Sylvest/LIBERO-plus, unzip it,
# and pass the path -- or set LIBERO_PLUS_ASSETS_SRC.
set -euo pipefail
S="${1:-${LIBERO_PLUS_ASSETS_SRC:?assets source directory required, see docs/running.md}}"
[ -d "$S" ] || { echo "assets source directory does not exist: $S"; exit 1; }
R0="${LIBERO_ONE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
T="$R0/repos/LIBERO-Plus/libero_plus/libero/assets"
J="${COPY_JOBS:-16}"
mkdir -p "$T"
echo "[$(date +%T)] phase 1: everything except new_objects"
copied=0
for e in "$S"/*; do
  [ -e "$e" ] || continue
  b=$(basename "$e")
  [ "$b" = "new_objects" ] && continue
  cp -a "$e" "$T/"
  echo "  ok $b"
  copied=$((copied + 1))
done
if [ -d "$S/new_objects" ]; then
  echo "[$(date +%T)] phase 2: object directories under new_objects ($J-way parallel)"
  mkdir -p "$T/new_objects"
  find "$S/new_objects" -mindepth 1 -maxdepth 1 -print0 \
    | xargs -0 -r -P "$J" -I{} cp -a "{}" "$T/new_objects/"
  copied=$((copied + 1))
fi
if [ "$copied" -eq 0 ]; then
  echo "ERROR: assets source directory is empty: $S" >&2
  exit 1
fi
echo "[$(date +%T)] COPY_DONE -> $T"
