#!/usr/bin/env bash
# Verify the toolchain needed to build the `mlx` feature (safemlx).
set -uo pipefail

ok=0
fail() { echo "FAIL: $*"; ok=1; }

dev_dir=$(xcode-select -p 2>/dev/null || true)
echo "developer dir: ${dev_dir:-<none>}"
case "$dev_dir" in
  /Applications/Xcode*.app/Contents/Developer) ;;
  *) fail "active developer dir is not full Xcode; run: sudo xcode-select -s /Applications/Xcode.app/Contents/Developer" ;;
esac

if metal=$(xcrun --find metal 2>/dev/null); then
  echo "metal: $metal"
  xcrun --sdk macosx metal --version 2>&1 | head -2
else
  fail "no metal compiler; install the Metal Toolchain (xcodebuild -downloadComponent MetalToolchain)"
fi

if xcrun --sdk macosx --show-sdk-path >/dev/null 2>&1; then
  echo "macOS SDK: $(xcrun --sdk macosx --show-sdk-path)"
else
  fail "no macOS SDK for the active developer dir"
fi

if command -v cmake >/dev/null 2>&1; then
  echo "cmake: $(cmake --version | head -1)"
else
  echo "note: cmake not on PATH; build via: nix shell nixpkgs#cmake --command ..."
fi

if [ "$ok" -eq 0 ]; then
  echo "OK: ready to build with --features mlx"
else
  exit 1
fi
