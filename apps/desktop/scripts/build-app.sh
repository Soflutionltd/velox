#!/usr/bin/env bash
# Builds Velox.app for Apple Silicon, with its inference engine inside, signed with the
# Developer ID of Soflution. Extra arguments go to `cargo tauri build`.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
DESKTOP="$PWD"
ENGINE_REPO="$(cd ../.. && pwd)"
IDENTITY="Developer ID Application: Soflution ltd (TB8CC687M3)"
TAURI_SIGNING_PRIVATE_KEY="$(cat "$HOME/.tauri/velox_updater.key")"
export TAURI_SIGNING_PRIVATE_KEY TAURI_SIGNING_PRIVATE_KEY_PASSWORD=""

for script in ui/*.js; do node --check "$script"; done

(cd "$ENGINE_REPO" && cargo build --release --features mlx --bin velox)

# MLX first looks for its GPU programs next to the binary.
METALLIB="$(ls -t "$ENGINE_REPO"/target/release/build/mlx-sys*/out/build/lib/mlx.metallib \
  "$ENGINE_REPO"/target/release/build/mlx-sys/*/out/build/lib/mlx.metallib 2>/dev/null | head -1 || true)"
[[ -f "$METALLIB" ]] || { echo "mlx.metallib not found in target/release" >&2; exit 1; }
mkdir -p src-tauri/engine
cp "$ENGINE_REPO/target/release/velox" "$METALLIB" src-tauri/engine/
codesign --force --options runtime --timestamp --sign "$IDENTITY" src-tauri/engine/velox

cd "$DESKTOP/src-tauri"
cargo tauri build --bundles app --config tauri.bundle.conf.json "$@"
codesign --verify --deep --strict "$DESKTOP/target/release/bundle/macos/Velox.app"
echo "$DESKTOP/target/release/bundle/macos/Velox.app"
