#!/bin/sh
# 첫 화면 장면을 static/scene.wasm으로 빌드해요. 이 맥의 경로가 남으면 실패해요.
set -eu
cd "$(dirname "$0")/.."
root=$(pwd)
sep=$(printf '\037')
cargo_home=${CARGO_HOME:-$HOME/.cargo}
rustup_home=${RUSTUP_HOME:-$HOME/.rustup}
CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=$HOME=home${sep}--remap-path-prefix=$rustup_home=rustup${sep}--remap-path-prefix=$cargo_home=cargo${sep}--remap-path-prefix=$root=blog" \
  cargo build --locked --release --manifest-path scene/Cargo.toml --target wasm32-unknown-unknown
built=scene/target/wasm32-unknown-unknown/release/scene.wasm
if grep -aqE "/Users/|/home/|$HOME" "$built"; then
  echo "wasm에 이 컴퓨터의 경로가 남아 있어요. 올리지 않아요." >&2
  exit 1
fi
cp "$built" static/scene.wasm
cargo run --locked --release -q --manifest-path scene/Cargo.toml --example poster -- static/og.png 1200 630 4 1 0
ls -l static/scene.wasm static/og.png | awk '{ print $5, $9 }'
echo "압축하면 $(gzip -9c static/scene.wasm | wc -c | tr -d ' ')바이트예요."
