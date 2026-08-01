#!/usr/bin/env bash

set -euo pipefail

RAW_DIR="data/raw/wu_2021_breast_atlas"
MANIFEST="data_manifest/wu_2021_breast_visium_archives.csv"

mkdir -p "$RAW_DIR"

tail -n +2 "$MANIFEST" | while IFS=, read -r archive description url md5 size_mb; do
  out="$RAW_DIR/$archive"
  if [[ -s "$out" ]]; then
    echo "Already downloaded: $out"
  else
    echo "Downloading $archive"
    curl -L --fail --retry 3 "$url" -o "$out"
  fi

  if command -v md5sum >/dev/null 2>&1; then
    echo "$md5  $out" | md5sum -c -
  elif command -v md5 >/dev/null 2>&1; then
    actual="$(md5 -q "$out")"
    [[ "$actual" == "$md5" ]] || { echo "MD5 mismatch for $out: $actual != $md5"; exit 1; }
  fi
done

mkdir -p "$RAW_DIR/extracted"
for archive in "$RAW_DIR"/*.tar.gz; do
  echo "Extracting $archive"
  tar -xzf "$archive" -C "$RAW_DIR/extracted"
done

echo "Wu 2021 breast atlas downloaded and extracted into $RAW_DIR"
