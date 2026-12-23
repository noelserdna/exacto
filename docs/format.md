# Numeric format and model identity

This is the contract between Exacto and anyone who wants to reproduce it: what every number is, how every rescale
rounds, how the weights and the state are laid out in bytes, and what `model_id` hashes. The code is the
specification; this page is its map. Section references point to the source files.

## 1. Rules

- No floating point, anywhere in `src/` (the CI greps for it). No platform-sized integers in arithmetic.
- Every overflow that could happen is ruled out by a bound checked once, when the weights are accepted
  (`validate_*`); wrapping arithmetic is written explicitly where it is intended.
- Every rescale is an arithmetic shift right, i.e. a floor. Rounding to nearest is obtained by folding
  `1 << (shift - 1)` into the bias at export time.
- Data is little-endian and read in place; the crate refuses to compile on big-endian targets.
- Ties are broken by position: the first maximum wins (argmax of options, span start and end).

## 2. Model shape

TinyDecide, 10.4 M build: ELECTRA-small backbone, 12 layers, width 256, 4 heads of 64, feed-forward 768, vocabulary
16,000, 512 positions, embedding width 128 projected to 256. A request is `t` tokens: a state marker and up to 127
message tokens (`s` of them in total), then up to 192 question tokens. Message tokens attend only to the message;
question tokens attend to everything. `t ≤ 320`.

## 3. Matrices (`src/lib.rs`, `src/swar.rs`)

A weight matrix keeps TinyDecide's original 4-bit values `w = n − 8` (nibble `n`), in blocks of 32 along the input
dimension. The official build stores one bfloat16 scale per block; the export turns it into an integer multiplier
`m[r, b]` (`i16`, normalized to 15 bits per row) times a per-row factor that goes into the output rescale.

Inputs are 12-bit unsigned integers `q` with a zero point `zp` per tensor (in practice per block of 32 inputs, all
equal). For token `t` and row `r`:

```
acc = Σ_b m[r,b] · Σ_{i∈b} w[r,i] · (q[t,i] − zp[b])             (i64; |acc| < 2^40)
y   = clamp((acc · mult[r] + bias[r]) >> shift, BITS signed bits)
```

Blob layout of one matrix (`Mat`):

```
nibbles  u8  [rows][cols/32][16]
m        i16 [rows][cols/32]
mult     i32 [rows]
bias     i64 [rows]
stat     i64 [rows]     stat[r] = Σ_b m[r,b] · (OFFSET + zp[b] · Σ_i w[r,i])
```

`stat` is a precomputed correction for the packed kernels. Three 12-bit inputs are packed per `u64` (`Q12`), and
the kernel looks up pairs of weights in a table built from the packed inputs, so it needs no multiplication per
weight and accepts negative block scales. `|mult| < 2^22` and `|acc · mult| + |bias| < 2^62` are checked by
`Mat::validate`. An 8-bit input format (`Q8`, four tokens per word) exists and is tested, but the model uses `Q12`:
8 bits was 11-19 % cheaper per step and moved about 5 % of the probabilities by more than 0.02.

## 4. Activations

| Tensor | Format |
|---|---|
| State between steps | `i16`, one fixed unit per step (`weights/int12/units.json` holds its real value) |
| Residual sums | both operands share the unit `R = max(|x|, |sublayer output|) · 1.05 / 32767` |
| Matrix inputs | 12-bit affine, scale and zero point per tensor, from the calibration with a 1.05 margin |
| q, k | 12-bit signed, one unit per head |
| v | 8-bit signed, one unit per head |
| Attention scores | `i32`, units of 1/256 nat, `(q·k · mult[h]) >> shift` |
| Attention output | Q16 of the v unit, then mapped to the 12-bit input of `o` |
| `o`, `fc2` outputs | 16 bits, in the residual unit |
| `fc` output | 16 bits in units of 1/256 (GELU input covers ±128) |

## 5. Non-linear functions (`src/nonlinear.rs`, `tables/`)

- **GELU**: table of 4,096 `i16`, `x = (i − 2048)/256`, value in units of 1/2048, exact erf. Outside [−8, 8) GELU is
  `x` or 0, to within 1e-14.
- **exp**: table of 4,096 `u16`, `round(16383 · exp(−i/256))`, clamped to the end (where it is 0). Used by softmax
  (max subtracted first) and by the sigmoid of the yes/no head.
- **LayerNorm**: integer mean and variance over the row, `isqrt` (floor), output `(n · w + bias) >> S`. The epsilon of
  the float model (1e-12; 1e-5 in the head) is ignored.

The tables are generated once by `tools/gen_tables.py` and committed. They are not part of `model_id` (§9); their
Blake2b-256 is recorded in the golden trace and checked by `tests/golden.rs`.

## 6. Embedding (`src/embed.rs`)

```
raw[i] = (nibble − 8) · wm[id, block] + pos[p, i] · pm[p] + type[i]      one integer unit, |raw| ≤ 2^19
c      = 128 · raw − Σ raw                                               |c| ≤ 2^27, Σ c² < 2^62
```

then an integer LayerNorm over 128 values (zero point folded into the bias) and the projection 128 → 256 with the
12-bit kernel (columns 128..256 have zero multipliers, so the same kernel serves).

## 7. Answer heads (`src/head.rs`)

`hq` = LayerNorm of the answer token (and of each option marker), `i16`. Probabilities are Q16.

- **noul** (yes/no): `z = (Σ nw_i hq_i + nb) / 2^24` in natural-log units already divided by the temperature;
  sigmoid from the exp table. `pick = 1` when P(yes) ≥ 1/2.
- **choice / score**: `qa = sat16(A hq · am >> s)`, `ov = sat16(O hq_opt · om >> s)`, `z_k = qa · ov · zm >> zs` in
  1/256, softmax with the exp table. `score` is the expectation over the ordered levels.
- **span**: start logit of message token `t` = `hq_t · (skᵀ (sq hq_ans))`, against a null logit `snull · hq_ans` that
  gives P(present); the end is the first maximum of `hq_t · (ekᵀ (eq hq_ans + es hq_start))` in
  `[start, start + span_max)`. All in exact `i128`; factoring the key projection out of the token loop is exact and
  the tests compare it with the naive route.

## 8. Steps, pieces and the state (`src/step.rs`, `src/state.rs`)

Half layer `k` (0 ≤ k < 24) is the attention half of layer `k/2` when `k` is even, its feed-forward half when odd.
A step is a pure function of (blob, state); it refuses a blob of another kind, format or layer than the state's next
step, and a finished state.

A long request splits a half layer into **pieces** by ranges of tokens. Feed-forward pieces take runs of tokens.
Attention pieces first compute keys and values of runs of tokens (kept in the state), then take runs of queries that
read every key and value and update only their own rows. Runs are multiples of 12 tokens. The split depends only on
`t`, through the plan:

```
attn_whole 108   longest t whose attention half runs whole
kv_chunk   288   tokens per key/value piece, at most
q_budget 28900, q_base 62   queries per piece = q_budget / (q_base + t), down to a multiple of 12
ffn_chunk   96   tokens per feed-forward piece, at most
```

So `t ≤ 96` takes 26 steps (embedding, 24 half layers, answer) and `t = 320` takes 134. Splitting never changes the
arithmetic of a token: under any valid plan the state after each half layer is the same (`tests/golden.rs`,
`split_equals_whole`).

Canonical state bytes:

```
"TDS1" | t u16 | s u16 | next_step u16 | piece u16 | x i16 [t][256]
       [ | k i16 [t][256] | v i8 [t][256] ]          only inside a split attention half
```

Between whole half layers `piece` is 0. The Blake2b-256 of these bytes is what a contract publishes after each step,
and what two machines compare. The tests check that `decode(encode(x)) == x` for every state of every piece.

## 9. Weight blobs and `model_id` (`src/identity.rs`)

Each blob starts with an 8-byte header: magic, input bits, layer, two zero bytes. `validate_*` checks, once, every
bound the kernels rely on.

| Blob | Magic | Bytes |
|---|---|---:|
| `attn0..11.bin` | `TDA1` | 171,232 each |
| `ffn0..11.bin` | `TDF1` | 245,136 each |
| `embed.bin` | `TDE1` | 111,632 |
| `word.bin` (word table: per token, four `i32` block multipliers and 64 bytes of nibbles) | `TDW1` | 1,280,008 |
| `head.bin` | `TDH2` | 303,688 |

6.70 MB in total. For hashing (and on chain) the word table is cut into 16 chunks of 1,000 rows (80 KB each). Then

```
model_id = Blake2b-256( ENGINE ‖ H(attn0) ‖ H(ffn0) ‖ … ‖ H(attn11) ‖ H(ffn11) ‖ H(embed) ‖ H(head) ‖ H(word chunk 0) ‖ … ‖ H(word chunk 15) )
ENGINE   = "tinydecide-int 0.3 Q12 TDA1 TDF1 TDE1 TDW1 TDH2 TDS1 plan 108 288 28900 62 96"
```

with `H` = Blake2b-256 and the word chunks without the header. `ENGINE` names the formats and the plan, since the
plan fixes which states a request goes through; it keeps the engine's original working name so as not to change
existing `model_id`s. For the pinned TinyDecide build and the frozen calibration:

```
model_id a16fd5abfd8dde7364680584b2ee28faa8996785e9a741424b60381d8745de6c
```

`model_id` binds the weights, the formats and the plan. It does **not** bind the code or the lookup tables: two
builds with different code and the same `ENGINE` give the same `model_id`. That gap is closed outside it, by pinning
the hash of the compiled code and by the golden trace.

## 10. The golden trace (`golden/trace.json`)

Format `tinydecide-golden-1`: the engine string, the `model_id`, the Blake2b-256 of both tables, and 56 requests
(real requests from the test-network runs, a grid of `t` across every boundary of the plan, and edge inputs: token
ids 0 and 15999, positions 448-511, 32 options at `t = 320`). Each request has its encoded input (`ids`, `pos`, `s`,
kind, answer and option positions), the number of steps, the hash of every state and the answer. A build that
reproduces it bit for bit computes what the deployed contract computes.

## 11. Calibration and export (`tools/export_int.py`, `tools/calibration.json`)

The official float engine was run once over 300 real texts (150 SMS messages and 150 DAO proposals, seed 7), three
questions each, recording the minimum and maximum of every tensor (and of q, k, v per head). Those ranges, and
nothing else from the texts, are stored in `tools/calibration.json`. From them and the official `model.bin`, the
export derives every scale, zero point, multiplier and shift in IEEE double precision, once, and writes integers.
From then on nothing is a float. `--calibrate texts.json` records a new calibration; it gives a different, equally
valid model with a different `model_id`.
