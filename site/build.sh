#!/usr/bin/env bash
# Build the website into site/_site (or the directory given):
#
#     site/build.sh [output directory]
#
# Needs Rust with the wasm32-unknown-unknown target
# (`rustup target add wasm32-unknown-unknown`) and Python 3.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-site/_site}
manifest=rust/Cargo.toml

target=$(cargo metadata --format-version 1 --no-deps --manifest-path "$manifest" |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')

rm -rf "$out"
mkdir -p "$out/js" "$out/data"

# The engine, built twice: with WebAssembly's vector instructions, and
# without for browsers that lack them (site/js/engine.js picks).
flags=${CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS:-}
engine() {
    CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="$flags $2" \
        cargo build --release -q --manifest-path "$manifest" --target wasm32-unknown-unknown -p num9-web
    cp "$target/wasm32-unknown-unknown/release/num9_web.wasm" "$out/$1"
}
engine num9-simd.wasm "-C target-feature=+simd128"
engine num9.wasm ""

cp site/index.html site/style.css "$out/"
cp site/js/*.js "$out/js/"
cp site/challenges.json "$out/data/"
cp records/free-order-262.txt records/proof/NMBR9-262.pdf "$out/data/"
touch "$out/.nojekyll"
echo "built $out ($(du -sh "$out" | cut -f1))"
