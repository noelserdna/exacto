<p align="center"><img src="assets/banner.jpg" alt="A precise graphite grid of bits crossed by a single signal-red line" width="100%">
  <br><img src="assets/banner.svg" alt="Exacto: integer-only transformer inference. The same bits on every machine." width="100%"></p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-1E2124?style=flat-square"></a>
  <img alt="no_std" src="https://img.shields.io/badge/no__std-yes-1E2124?style=flat-square">
  <img alt="wasm32-unknown-unknown" src="https://img.shields.io/badge/wasm32-unknown--unknown-E63B2E?style=flat-square">
  <img alt="Rust 1.92" src="https://img.shields.io/badge/rust-1.92-1E2124?style=flat-square">
</p>

<p align="center"><b>10.4 M parameters · 12 layers · 0 floating-point operations · 3,424 golden steps, bit for bit · 104,400 fuzz cases per platform, 0 differences</b></p>

<p align="center"><a href="README.es.md">Leer en español</a></p>


> **Live on Radix mainnet.** A sentiment classifier runs *inside* a smart contract on Radix mainnet, in one
> transaction (~0.35 XRD), with the same integer approach as this engine. Try it with your Radix Wallet:
> **[ia.aprendescrypto.com](https://ia.aprendescrypto.com)** · the paper (EN/ES) is linked there.

---

## What it is

Exacto runs a transformer with integers and nothing else. It is a `no_std` Rust crate, without dependencies, that
evaluates [TinyDecide](https://huggingface.co/TheREZOR/TinyDecide), a 10.4 M-parameter decision model built on
ELECTRA-small, from token ids to an answer: a yes/no probability, a choice among up to 32 options, a score, or the
span of the message that answers a question.

Every operation is integer addition, multiplication, shift, comparison or table lookup, with every width and every
rounding written down. So the result is a function of the input and the weights alone: not of the CPU, the compiler,
the operating system or the instruction set. The same code, compiled natively or to WebAssembly, produces the same
bytes, and each intermediate state has a hash you can compare with anyone else's.

## Why

Floating point is deterministic on one machine and negotiable across several. Fused multiply-add or not, SIMD width,
the order of a reduction, `-ffast-math`, the implementation of `exp`: each can move the last bit, and a transformer
carries that bit through twelve layers. For a single user this does not matter. For a group of machines that must
*agree* on a result, it is the whole problem: a consensus can compare hashes, not tolerances.

Exacto takes the other road. Weights keep their original 4-bit values; activations are 12-bit integers with fixed
scales; accumulators are `i32` and `i64`; the non-linear functions (GELU, `exp`) are tables of integers; LayerNorm uses
an integer square root. There is nothing left to negotiate.

TinyDecide already has an official integer-ish engine, for the ESP32-S3. It rounds activations to 8 bits but still
mixes in floats, and differs from the reference by about ±0.02. Exacto is a new design, not a port of it: no float
anywhere, and a format chosen so that it can be checked and split into steps.

## What for

- **Verifiable inference on blockchains.** A smart contract can run the model itself, in WebAssembly, and every
  validator re-executes it and arrives at the same state hash. Exacto has run inside a Radix (Scrypto) contract on a
  public test network, with every state hash equal to the native one.
- **Nodes that must agree.** An off-chain node can answer at once and post a bond; anyone can check a single step on
  chain if they doubt it. That only works if the node and the contract compute the same bits, from the same crate.
- **Reproducible results**, anywhere a model's output becomes evidence: an audit, a test vector, a dispute.

## How it works

| Quantity | Format |
|---|---|
| Weight matrices | the original 4-bit values, untouched; one `i16` scale per block of 32 weights |
| Matrix inputs | 12-bit unsigned, affine, with a fixed scale and zero point per tensor (three tokens per `u64`) |
| q, k / v | 12 bits / 8 bits, one unit per attention head |
| State between steps | `i16` per value, in a fixed unit per step |
| Accumulators | `i32` / `i64`; every rescale is `(acc · mult + bias) >> shift`, a floor, rounding folded into the bias |
| GELU, `exp` | 4,096-entry integer tables (`tables/`, hashed) |
| LayerNorm | integer mean and variance, `isqrt`, no epsilon |
| Probabilities | Q16 (65,536 = 1) |

The scales come from the official float engine run once over 300 real texts; they are frozen
(`tools/calibration.json`), so the conversion from the official `model.bin` is a pure function. The matrix kernel
uses lookup tables over pairs of 4-bit weights, which avoids one multiplication per weight and handles negative
scales. The details, down to the byte, are in [`docs/format.md`](docs/format.md).

The API is split into steps, because a blockchain transaction has a computation limit and one inference does not fit:

```rust
use exacto::{embed, head, step, Q12};

let mut st = embed::embed::<Q12>(&emb, &embed::WordBlob(&word), &ids, &pos, s)?;   // step 0
while st.step < step::STEPS {                    // 24 half layers, each maybe in pieces
    step::piece_step::<Q12>(&halves[st.step as usize], &mut st)?;
    let h = blake2b_256(&st.encode());           // what a contract publishes after each step
}
let a = head::answer(&head_blob, &st, head::Kind::Noul, ans, &[])?;
// a.probs = [P(no), P(yes)] in Q16, a.pick = 1 if P(yes) >= 1/2
```

Each step is a pure function of (weights, state). The state has a canonical byte encoding (`TDS1`) and its
Blake2b-256 is its name. A long request splits a half layer into pieces by ranges of tokens, according to a plan that
depends only on the request's length; splitting changes the sequence of states, never the arithmetic (tested: the
state after every half layer is the same under three different plans).

The model is named by `model_id` = Blake2b-256 of a version string (formats and plan) followed by the hashes of the
42 weight blobs in canonical order. Change one bit of one weight, or the split plan, and the name changes.

## Results

**Identity.** From the pinned Hugging Face commit, `tools/fetch_model.sh` and `tools/export_int.py` produce the 27 weight
files byte for byte, and

```
model_id a16fd5abfd8dde7364680584b2ee28faa8996785e9a741424b60381d8745de6c
```

which is the `model_id` the deployed contract computed on chain. The golden trace (`golden/trace.json`: 56 requests,
T from 2 to 320, the four question types, 2 to 32 options, extreme token ids and positions) is reproduced in full:
3,424 steps, every state hash and every answer equal.

**Same bits everywhere.** The same state hashes natively and in WebAssembly, on Intel and AMD x86-64, and on arm64.
Differential fuzzing compared native code with the WebAssembly build run in wasmi (the interpreter of the Radix
Engine): **104,400 cases per platform, 0 differences, on x86-64 Linux and on arm64 macOS**, and the digests of all
native outputs were identical between the two platforms. 12,400 of those cases exercise this engine (whole inferences
up to T = 320, invalid requests, adversarial states and heads, the scalar kernels); the rest exercised smaller integer
models from the same research project. The harness for this engine is in [`tools/fuzz-diff`](tools/fuzz-diff),
with the reference digests; re-run from this repository, it reproduced the three categories checked (12,000 cases).

**Inside a contract.** On Radix's public test network (Stokenet), a test campaign ran 26 requests up to T = 318:
1,114 steps, **every state hash identical to the native engine**. A short request takes 26 transactions
(embedding, 24 half layers, answer); the longest, 134. The arithmetic costs 1.2 to 1.7 execution units per
multiply-accumulate.

**Fidelity to the float model.** The whole integer model against the official float engine, each question alone:

| Set | Answers | Same decision | \|Δp\| ≤ 0.02 | Mean \|Δp\| | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Official conformance requests (yes/no, choice, score) | 63 | 100 % | 100 % | 0.0025 | 0.0080 | 0.0134 |
| 120 real texts × 4 questions | 480 | 100 % | 100 % | 0.0017 | 0.0042 | 0.0110 |

| `span` | Answers | P(present) within 0.02 | Max | Same tokens | Same tokens when a span is present |
|---|---:|---:|---:|---:|---:|
| Official conformance requests | 43 | 100 % | 0.0073 | 41 (95 %) | 15 of 16 |
| 120 real texts, "Extract the time or date." | 120 | 99.2 % | 0.0267 | 118 (98 %) | 31 of 31 |

The relative error of the state is 0.1 % after the embedding and 1 to 1.6 % after the last layers. Four of the five
token differences in `span` are questions with no span (P(present) ≤ 0.012), where the pair means nothing. The
conformance rows are reproduced by `tools/fidelity.py` from this repository; the 120 texts (SMS messages and DAO
proposals) are not redistributed here.

## Quick start

```sh
cargo test --release                       # all tests; those that need weights skip with a warning
cargo build --release --target wasm32-unknown-unknown

tools/fetch_model.sh                       # TinyDecide @ aa745b73, SHA-256 checked, into weights/ (git-ignored)
python3 -m pip install -r tools/requirements.txt
python3 tools/export_int.py                # -> weights/int12
cargo test --release --test golden -- --nocapture    # model_id, the golden trace, split == whole

cargo build --release --example infer
python3 tools/fidelity.py                  # against the official float engine
```

`EXACTO_WEIGHTS` points the tests at integer weights elsewhere. The toolchain is pinned in `rust-toolchain.toml`.
Exacto takes token ids: tokenize with the official engine (`encode_request` in its Python package, used by
`tools/fidelity.py`). In a contract the client sends the ids, and the text only as an event, so it stays readable.

## Limits

- **One model.** The kernels are general (4-bit block matrices, 12-bit inputs), but the blob formats and the export
  follow TinyDecide's shape: width 256, 4 heads, feed-forward 768, 16,000 tokens. Another transformer needs a new export.
- **Close to the float model, not equal to it.** The guarantee is bit-identity between machines, not with the float
  reference. A near-tie can fall the other way; on `span` one real case was 0.027 off.
- **Fixed calibration.** Activations outside the calibrated range saturate. It was calibrated on SMS messages and DAO
  proposals; other domains were not measured.
- **What `model_id` does not bind.** It covers the weights, the formats and the plan, not the code that runs them nor
  the lookup tables. A verifier pins the code too (the hash of the WebAssembly) and checks it against the golden trace.
- **Inherited from TinyDecide.** English only; at most 127 message tokens and 192 question tokens (T ≤ 320).
- **Verifiable is not robust.** The weights are public, so an input can be tuned offline until the answer flips; in
  tests a few dozen queries were enough. And whether a small model beats a keyword rule depends on the task.
- **On chain it is slow and expensive**: dozens of transactions per inference. Natively it is an ordinary program.
- Little-endian targets only (it refuses to compile otherwise). Not audited.

## The name

*Exacto* is Spanish for *exact*. It also names what the engine declines to be: approximately reproducible.

## Origin, credits and license

Exacto grew out of a research project on verifiable AI inference on Radix, where it was the engine of a contract
that runs a model inside the ledger. Its version string still reads `tinydecide-int`, the working name it had there:
renaming it would change the `model_id` of what is already deployed.

- **TinyDecide** by TheREZOR, Apache-2.0: [huggingface.co/TheREZOR/TinyDecide](https://huggingface.co/TheREZOR/TinyDecide).
  The weights are not in this repository; integer weights converted from them remain a derivative of TinyDecide.
- **ELECTRA-small** (Clark, Luong, Le and Manning, ICLR 2020; `google/electra-small-discriminator`, Apache-2.0),
  TinyDecide's backbone.

Exacto is licensed under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE). It is an independent implementation,
not affiliated with the authors of TinyDecide or ELECTRA.
