#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$ROOT/bin"
mkdir -p "$OUT"

if ! command -v swiftc >/dev/null 2>&1; then
  echo "Error: swiftc not found (install Xcode Command Line Tools)." >&2
  exit 1
fi

build_dir() {
  local dir="$ROOT/$1"
  [[ -d "$dir" ]] || return 0
  for src in "$dir"/*.swift; do
    [[ -f "$src" ]] || continue
    local name
    name="$(basename "$src" .swift)"
    echo "Compiling $1/$name.swift -> bin/$name"
    swiftc -O "$src" -framework Metal -framework Foundation -o "$OUT/$name"
  done
}

build_dir "tile/engines"
build_dir "lut/engines"
build_dir "lut/bench"

echo "Done. Binaries written to $OUT/"
ls -lh "$OUT"
swiftc -O lut/engines/flash3b_lut_engine_v3.swift -framework Metal -framework Foundation -o bin/flash3b_lut_engine_v3
