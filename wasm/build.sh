#!/bin/sh
# Requires clang with the wasm32 target and wasm-ld (macOS: `brew install lld`).
set -e
cd "$(dirname "$0")"
FLAGS="--target=wasm32 -O3 -nostdlib -Wl,--no-entry -Wl,--export=__heap_base"
LD="-fuse-ld=$(command -v wasm-ld)"
clang $FLAGS $LD sobel.c -o sobel-scalar.wasm
clang $FLAGS $LD -msimd128 sobel.c -o sobel-simd.wasm
ls -l *.wasm
