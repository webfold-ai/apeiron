# Item 328: the two deciding experiments of item 327

| | |
|---|---|
| Orca item | 328 |
| Operately task | `orca-item-328-deciding-GnZqLsz3z4OHR4kLRi6Ail` |
| Registration | item 327 report, sha256 `35a34a00b04a6764cebf0665cf6f8d818388747911e08dad48caf55eb735accc`, §1.4 and §2.4 |
| Worktree / branch | `sweep-328-experiments-r2` on `origin/main` `434c2c15` |
| `max_rounds` | 2 (the PR review loop of experiment 1) |
| Box budget | 8 box round-trips for builds; at most 6 hours of box compute across both experiments, each long run under `timeout` |
| Used | 7 round-trips, well inside 6 hours of compute |

The criteria are the registered ones, unchanged after measuring. Split sizes and sample sizes
are measurement parameters and are stated with every number.

## 1. WhiteMatter cache-geometry probe

### 1.1 The model geometry (exact, read from the checkpoint)

Read from the GGUF metadata and tensor directory of the Qwen4-35B-A3B-UD-Q4_K_M checkpoint
(`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`) on the build box
(2026-12-09; size and name verified, not the contents):

| input | value | source |
|---|---|---|
| `n_head_kv` | 2 | `qwen4exp.attention.head_count_kv` |
| `head_dim` (K and V) | 256 | `qwen4exp.attention.key_length` / `value_length` |
| KV-carrying attention layers | 10 in the trunk | blocks 3, 7, …, 39 of the 40-block trunk (`blk.N.attn_k.weight` present); the other 30 are DeltaNet (`ssm.*`); `block_count` is 41 and the nextn block also carries `attn_k` / `v` |
| carrier bytes | Q32 8, F32 4, I8 1 + a scale per row | `src/engine/attn.rs:1286` `bytes_per_position` |

`bytes_per_position = 2·n_head_kv·head_dim·k·carrier` (`src/engine/attn.rs:1286`, extended to read
the pool's bookkeeping). Q32, one position:

| k | KV plane bytes | pool bookkeeping (amortised, cap = 1 048 576) | bytes/position | cut vs k = 10 |
|---|---|---|---|---|
| 10 (identity control) | 81 920 | 1 | 81 921 | 1.00× |
| 8 | 65 536 | 1 | 65 537 | 1.25× |
| 4 | 32 768 | 1 | 32 769 | 2.50× |
| 2 | 16 384 | 1 | 16 385 | 5.00× |
| 1 | 8 192 | 1 | 8 193 | 10.00× |

Bookkeeping is `8·L + 8·k·L` bytes per cache (the layer→channel map and the Q32.32 weight table),
constant, amortised over `cap`; at `cap = 1 048 576` it is 1 byte per position. The geometry's
ceiling is 10× because ten trunk layers carry KV; the 41st block is the nextn block, which also
carries `attn_k` / `v`.

### 1.2 The perplexity column (proxy, measured)

apeiron cannot today run Qwen4-35B-A3B end to end: `src/gpu/decode/model.rs:9` states the fused
GPU decode admits "dense softmax attention only (no recurrent layers, MoE, …)" and `:13` "no
`seed_kv` prefill bridge, no delta-net reset", while Qwen4 is an MoE with 30 DeltaNet layers. The
CPU loader resolves a Qwen2 block stack (`src/engine/loader.rs`), not Qwen4's block mix. So the
perplexity column runs on the stated proxy `qwen05b-Q4_K_M` (`n_layer` 24, `n_head` 14,
`n_head_kv` 2, `head_dim` 64) through the CPU engine, Q32.32 KV, on a fixed split of 128 token ids:
`tests/fixtures/qwen05b-prompts.ids`, sha256
`f50cbbe8577b6177eae7c14ce2f25af75ae4377a7d6e33169074991669d077ec`, truncated to 128.
**The proxy matches `n_head_kv` but not `head_dim` (64 vs 256)**; the bytes column above is the
real geometry and the perplexity column is the proxy's.

The pooled cache is the converted baseline's (a completed baseline pass), re-read token by token
in frozen mode; a consumer layer reads channel `ℓ mod k`, with uniform static weights.

| k | bytes/position | cut | perplexity | Δ vs baseline | wall (128 tok) | s / 1000 tok |
|---|---|---|---|---|---|---|
| baseline, no pool | 49 152 | 1.00× | 35.187387 | — | 49.544 | 387.060 |
| 24 (identity control) | 49 190 | 0.999× | 35.187387 | +0.0000 % | 50.474 | 394.325 |
| 1 | 2 051 | 23.965× | 1 133 996.589405 | +3 222 636 % | 42.221 | 329.853 |
| 2 | 4 101 | 11.985× | 1 297 385.382292 | +3 686 975 % | 39.761 | 310.629 |
| 4 | 8 200 | 5.994× | 152 333.520687 | +432 821 % | 41.067 | 320.839 |
| 8 | 16 398 | 2.997× | 96 413.881652 | +273 901 % | 41.055 | 320.746 |

The identity control reproduces the baseline perplexity exactly (the harness asserts the nll
differs by < 1e-9; the two printed values are equal at six decimals). The proxy has 24 layers, so
its cut is 24/k, not 10/k; the Qwen4 row is §1.1. At 387 s per 1000 tokens, the registered
10M-token split on this proxy costs about **1 075 hours**, which is why a subset was measured.

### 1.3 Verdict against the registered criterion

Quoted from §1.4: *Go to a training proposal iff k=1 gives at least an 8× KV cut (the
geometry's ceiling is 10×) and the untrained perplexity tax is bounded enough to be recovered by
router training; No-Go if the tax is outside that bound or the bytes do not fall.*

- **Bytes clause: Go.** At the real geometry k=1 gives 81 920 → 8 192 plane bytes, a 10.00× cut,
  ≥ 8×.
- **Tax clause: no registered bound.** The report registers no number for "bounded enough", and
  none was sourced. The measured untrained tax is enormous on the proxy (×32 228 at k=1). This is
  recorded, not converted into a verdict the registration does not authorise.
- **Honest read:** the bytes clause passes; the tax clause cannot pass without a registered bound
  and a demonstration that router training recovers it. Until then this is not a Go to a training
  proposal.

### 1.4 The code

`src/engine/attn/pool.rs`: `KvState::convert_to_pool(channels, channel_of, weights)` builds the
cross-layer pool behind a conversion procedure. The pool's `slot` mapping is applied at the read
entries, storage is channel-indexed, `bytes_per_position` reads the pool's bookkeeping, and the
pool is read-only (an online write would need the prefill fixed point, which is not measured).
The identity control is the first test: `identity_router_reproduces_baseline_bit_for_bit` compares
every key and value plane word for word and every attention read, at two geometries.

PR: see the item's report / worker_done. Tests on the box: 4 pool tests pass
(`engine::attn::pool::tests`, `logs/box-gate2.log:48-53`).

The committed `logs/` are masked copies: the build-mirror directory is `<mirror>`, the cargo target
directory `<target>`, any other home-directory prefix `~`, a host name `the build box`, a login name
`a user (name removed)`; no line was added or removed.

## 2. PHOTON two-chunk scan at the real DeltaNet geometry

`dk = dv = 128` (`qwen4exp.ssm.state_size = 128`), chunk lengths 2, 4, 8, 16, 32, 64, against the
per-step oracle `delta_head_step_ref`. The bounds are the shared scan tests' own:
`scan_state_lsb` at `src/engine/mixer/tests.rs:2603` and `scan_readout_lsb` at
`src/engine/mixer/tests.rs:2611`, both on `chunk_discrepancy_bounds` (`:976`). New test file
`src/engine/mixer/scan_geometry_tests.rs`.

| C | exit state worst | bound | inside | corrected readout worst (sampled rows) | bound | inside |
|---|---|---|---|---|---|---|
| 2 | 4 | 416 | yes | 1 | 212 | yes |
| 4 | 3 | 905 | yes | 2 | 367 | yes |
| 8 | 4 | 2 116 | yes | 2 | 744 | yes |
| 16 | 5 | 5 578 | yes | 2 | 1 829 | yes |
| 32 | 5 | 18 011 | yes | 1 | 5 632 | yes |
| 64 | 5 | 83 003 | yes | 1 | 25 286 | yes |

The readout rows are sampled (`{0, c2/2, c2−1}` of the second chunk, `c2 = C − c1`; `src/engine/mixer/scan_geometry_tests.rs:333`);
the bound column is the largest bound among the sampled rows and the worst column their largest
deviation. Source: `logs/box-gate2.log` (the `state C=` / `readout C=` lines; the C=8 bound 744 is
`:100`).

**Verdict: Go.** Every deviation is inside the stated bounds, per the registered criterion (*Go
iff every deviation is inside the bounds; No-Go if any case exceeds them*).

## 3. Comparisons named by the review

Each citation was fetched and its abstract read on 2026-12-10; one sentence each on whether it is a
like-for-like comparison for cross-layer KV sharing at this geometry.

- **CLA** (Cross-Layer Attention), Brandon et al., arXiv:2405.12981, read 2026-12-10: it shares key
  and value heads between adjacent layers for another 2× KV reduction at nearly MQA accuracy, so it
  is like-for-like as cross-layer KV sharing, but its sharing is between adjacent layers only, not a
  k-way pool with a router over ten layers.
- **YOCO**, Sun et al., arXiv:2405.05254, read 2026-12-10: it caches KV once in a self-decoder and
  reuses it in a cross-decoder through cross-attention, so it is like-for-like in that every layer
  reads one KV cache, but that cache is one attention stack's, not a pooled mixture of ten layers' KV.
- **Mamba-2 SSD**, Dao and Gu, arXiv:2405.21060, read 2026-12-10: it is a state-space-duality
  framework whose Mamba-2 layer refines a selective SSM, so it is not like-for-like - it carries a
  recurrent state, not an attention KV cache to share across layers.

## 4. What was not run, and why

- **Qwen4-35B-A3B end to end** (bytes and perplexity at the real model): the GPU decode refuses
  MoE/DeltaNet (`src/gpu/decode/model.rs:9,13`) and the CPU loader has no Qwen4 block mix.
- **The registered 10M-token split**: 1 075 h on the proxy (387 s / 1000 tok); the subset is
  128 tokens.
- **Router training / the prefill fixed point**: training is out of scope; the fixed point is the
  unproved research row the registration excludes.
- **The full workspace gate**: the targeted filters were run on the box
  (`engine::attn::tests`, `engine::mixer::tests::chunk_scan/chunk_pair/chunk_exit/chunk_compose`,
  all green in `logs/box-gate-1.log`). `cargo fmt --all -- --check` reports a pre-existing diff in
  `src/engine/loader/nq.rs` on `origin/main`, untouched by this branch; every file this branch
  changes is `rustfmt --check` clean.

## 5. Ready-to-post comment for item 328

> Both registered experiments ran on the box (7 of 8 round-trips, under the build rule).
> **1 WhiteMatter bytes:** at Qwen4-35B-A3B's real geometry (n_head_kv 2, head_dim 256, 10 KV
> layers, Q32) k=1 is 81 920 → 8 192 bytes/position, a **10.00× cut**, so the bytes clause is
> **Go** (≥8×). The tax clause has **no registered bound**; on the qwen05b proxy (head_dim 64, not
> 256) the untrained tax is ×32 228 at k=1, so no Go to a training proposal is claimed. Identity
> control: baseline perplexity reproduced exactly, planes bit-for-bit.
> **2 PHOTON scan** at dk=dv=128, C=2..64: worst exit-state deviation 5 LSB (bound ≥416), worst
> corrected readout 2 LSB (bound ≥212) → **Go**.
> PR for experiment 1: see the dispatch report.
