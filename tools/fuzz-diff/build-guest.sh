#!/bin/bash
# Builds the guest WASM the way the Scrypto toolchain (scrypto-compiler 1.4.0) builds a contract: target-cpu mvp,
# +mutable-globals,+sign-ext, panic abort, the standard library rebuilt with those flags (build-std).
set -e
cd "$(dirname "$0")/guest"
export RUSTC_BOOTSTRAP=1
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS='-Ctarget-cpu=mvp -Ctarget-feature=+mutable-globals,+sign-ext -Zunstable-options -Cpanic=abort -Awarnings'
export CFLAGS_wasm32_unknown_unknown='-mcpu=mvp -mmutable-globals -msign-ext'
cargo build --target wasm32-unknown-unknown --release -Zbuild-std=std,panic_abort -Zbuild-std-features=optimize_for_size "$@"
ls -la target/wasm32-unknown-unknown/release/fuzz_guest.wasm
