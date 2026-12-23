# fuzz-diff: native against WASM, and x86-64 against arm64

The same dispatcher (`core/`, `no_std`, over `exacto`) is compiled twice:

- **native**, release profile with `overflow-checks = false` (panics still unwind, so they can be caught);
- **WASM**: `wasm32-unknown-unknown` with a smart-contract profile (opt-level 3, LTO, `codegen-units = 1`,
  `panic = abort`) and the flags of `scrypto-compiler` 1.4.0 (`-Ctarget-cpu=mvp +mutable-globals,+sign-ext`,
  `-Zbuild-std`), run in **wasmi 0.39.1** with `LazyTranslation`, the interpreter and configuration of the Radix
  Engine 1.4.0.

Every case must give the same output byte for byte, error results included (an `Err` is written with its Debug
text), and a native panic must be a WASM trap and vice versa. A digest of all native outputs per category lets two
machines be compared: same seed, same digest.

| Category | Default cases | What it covers |
|---|---:|---|
| `td_full` | 300 | the whole model: embedding, every split piece of the 24 half layers and the answer, hashing every intermediate state; T from 2 to 320 (a third at 289-320), the four question types, 2 and 32 options, token ids 0 and 15999, positions 0 and 511; 4 % outside the accepted layout |
| `td_embed_head` | 3,000 | embedding and head with 25 % invalid requests (ids ≥ 16000, positions ≥ 512, s = 0 or s = t, T = 1, 0/1/33/40 options, answer token out of range) |
| `td_step_adv` | 3,000 | one step on an **adversarial** state: step 0-23, activations saturated at 12 bits, ±32767, random; 15 % with flipped bytes, 3 % truncated |
| `td_head_adv` | 6,000 | the head on adversarial states after the last step (and 10 % before it) |
| `kernels` | 100 (100,000 pairs) | `gelu`, `exp_neg`, `isqrt`, `sat`, `requant`, `requant64` on extreme inputs |

```
tools/fuzz-diff/build-guest.sh
(cd tools/fuzz-diff/host && cargo build --release)
tools/fuzz-diff/host/target/release/fuzz-host weights/int12 \
    tools/fuzz-diff/guest/target/wasm32-unknown-unknown/release/fuzz_guest.wasm fuzz-x86.json
```

Arguments: `fuzz-host <weights dir> <guest.wasm> <out.json> [seed, default 20261222] [name=n,...]` (`name=0` skips a
category; `FUZZ_FROM=n` shifts the case indices, to split `td_full` over processes). On a mismatch, its input is
saved as `mismatch-<category>-<n>.bin` in the working directory. Compare two machines with
`jq '.categories | map_values(.native_digest)'` on both outputs.

The full default run is long: on a laptop-class x86-64 CPU, about 2 h of CPU, almost all of it `td_full` in the
interpreter (~20 s per case); an Apple M2 takes less than half.

## Reference digests (seed 20261222)

The native digest of a category depends only on the seed, the weights and the engine, so it is the same on every
machine. These are the digests of the original runs, identical on x86-64 Linux and arm64 macOS (each category also
with 0 native/WASM differences on both). This trimmed harness reproduced the three `td_*` categories it re-ran, digest
for digest, on x86-64 (12,000 cases, 0 differences). `kernels` was narrowed to this crate's kernels, so its digest is
new.

| Category | Cases | Native digest (Blake2b-256 chain) |
|---|---:|---|
| `td_full`, cases 0..150 (`FUZZ_FROM=0`, `td_full=150`) | 150 | `1510eafdd7b31ed9408315eb8b357e3f7c090c39c4cf89bfbbb65c6ae3d05d48` |
| `td_full`, cases 150..300 (`FUZZ_FROM=150`, `td_full=150`) | 150 | `6e0c4e1c04ec4bec0692a323bba2325d9a8915992843cf693d1eb8460348f582` |
| `td_embed_head` | 3,000 | `3a3a19fe233ac82827a4a710bf900fb696e36cedfe911fc8fd3db69f92300d7c` |
| `td_step_adv` | 3,000 | `e855ba32c431d05a9356108b54a66dd2f7df14b3e91bcfb74cac997bbbe86ecf` |
| `td_head_adv` | 6,000 | `b075481853ed9917a6fe3858aa4bb6c865963e34ea20016fc19f0f4a651dfa7f` |
| `kernels` (this harness, x86-64) | 100 | `a4741ae3cf71a23ff6e8a0a74e600b180ebcfcef1627736395d9ccedf1705621` |
