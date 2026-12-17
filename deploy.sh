#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_DIR="$ROOT_DIR/deploy"
WASM_FILE="$ROOT_DIR/target/wasm32-unknown-unknown/release/mandelbrot_wasm.wasm"

echo "Building WASM release binary..."
cargo build --manifest-path "$ROOT_DIR/Cargo.toml" --target wasm32-unknown-unknown --release

echo "Preparing $DEPLOY_DIR..."
rm -rf "$DEPLOY_DIR"
mkdir -p "$DEPLOY_DIR"

cp -r "$ROOT_DIR/web/"* "$DEPLOY_DIR/"
cp "$WASM_FILE" "$DEPLOY_DIR/"

echo "Deploy directory ready at: $DEPLOY_DIR"
ls -lh "$DEPLOY_DIR"
