# The SSD MoE expert tier and the iotadb-backed KV store

Owner directive 2026-12-07: the MoE expert cold tier is file/SSD-backed through
[iotadb](https://github.com/webfold-ai/iotadb), not RAM-resident. This note maps the tiering
techniques of four papers onto apeiron, states the executing design, and names what is not
established. Where this note and the source disagree, the source wins.

## The tier model

| tier | holds | apeiron object | bytes at `n_embd=896`, F16, `n_ff=4864` |
|---|---|---|---|
| GPU | experts of the current step, KV blocks under decode | `src/gpu/vulkan.rs` decode; expert staging **not implemented** | expert ≈ 26 MiB |
| RAM (hot) | the staged expert set, the dense KV plane | `KvState`, `ExpertTier` staging cache | `k·26 MiB` per layer vs `E·26 MiB` resident |
| SSD (cold) | every published expert, every sealed KV block | `ExpertTier`, `SsdKvTier` over iotadb | all `L·E` experts, all blocks |

Today's layout keeps every expert in RAM (`ExpertWeights` slices over resident payloads) and
`ColdStore` (RAM `Table`) outside the dense plane but inside the heap. The tier moves the cold
end to SSD; RAM holds a byte-budgeted staging cache; the GPU tier is unchanged and its expert
staging stays open work.

**The GPU tier's budget under the bench box's RTX 3060 (12 GiB).** At the product line's
≤ 1.00 b/w expert pack, one expert of a Qwen3-30B-A3B-class MoE (`n_embd` 2048, expert FFN 768,
three projections) is about 590 KiB, so its whole cold expert table — 128 experts × 48 layers ×
590 KiB ≈ 3.4 GiB — fits resident in the 12 GiB VRAM pool alongside hot KV; the SSD tier on that
class is a cold-start and multi-model play, not a per-token path. The class the SSD tier serves
per-token is the one whose expert table exceeds the VRAM pool (the 35B-and-up packs). The
`ExpertTier` staging budget is a caller parameter (`budget` bytes), so a GPU-resident layer is
expressed as a larger budget, not new code; the harness's `--budget-experts` is the sweep knob
the unit-economics receipt uses.

## Substrate: iotadb

`iotadb::blob::BlobStore` is the executing substrate for both faces. What it gives, from its own
module docs:

- content-defined chunking (256 KiB / 1 MiB / 4 MiB), each chunk stored once under its BLAKE3
  digest and re-hashed on every read — a corrupt read is a refusal, never silent bytes;
- streaming upload: each chunk is fsync'd the moment it completes; the name moves in ONE record of
  a CRC-framed, fsync-per-record journal after the declared SHA-256 matches — a crash leaves the
  previous name in force;
- `read_range` streams chunks into a caller sink: RAM during a cold read is one chunk, not the
  whole record;
- in-process, file-only: no socket, no listener, no client. The engine's no-network property on
  the inference path holds; the server binary and its wire faces are not linked into the call
  graph the tier uses.

The crate is a git dependency pinned by rev, like the other substrate deps:

```toml
iotadb = { git = "https://github.com/webfold-ai/iotadb", rev = "33ca3fa9ae38c61a43eca3c43eef19b0dc144118", optional = true }
```

It is behind the `iotadb` feature. The default build still has zero dependencies, and the
Charon/Aeneas extraction unit is untouched: the tier lives in new `#[cfg(feature = "iotadb")]`
modules, the proved bodies (`route_topk`, `gate_weights`, `matvec_fixed`, `ffn_fixed`,
`moe_ffn_fixed`) are called, never edited. One cost is stated: iotadb's dependency tree (through
`aim-core`) needs rustc ≥ 1.94, so feature builds run on a newer toolchain than the 1.89 floor of
the default build.

`resp_durable::RowJournal` was considered for the KV directory and rejected: replay holds every
value in RAM — the wrong tier again. Row counts recover from the blob manifest (record bytes =
`2·rows·head_dim·8`), so no separate directory is needed.

## Paper mapping

| paper | technique | apeiron mapping |
|---|---|---|
| MoE-Infinity (arXiv 2401.14361) | sparsity-aware expert cache; activation traces drive replacement and prefetch | `ExpertTier` staging cache, byte-budgeted LRU over `(layer, expert)`; per-expert activation counters feed admission; batch-1 decode is the apeiron serving shape |
| HybriMoE (arXiv 2504.05897) | impact-driven inter-layer prefetch; score-based caching against activation instability | after `route_topk` selects layer `L`'s experts, the tier prefetches layer `L+1` with the carried selection while the FFN computes; the cache admits on the running score (count), not first-touch |
| AdaOffload (arXiv 2611.10219) | adaptive expert offloading across heterogeneous GPUs, online workload observation | observation half lands (activation counters, cache hit/miss and SSD-read stats); the multi-GPU placement half is out of scope on the one 12 GiB RTX 3060 of the bench box (hardware swap 2026-12-07: RTX 4060 8 GiB → RTX 3060 12 GiB, same driver) |
| Edge0 (arXiv 2609.18063) | prerouter head predicts layer `N+1`'s routing one token ahead; prediction consumed as routing | `Predictor` seam on `ExpertTier`: v0 carries the last selection forward; the trained prerouter head below (the foldtrain-face ridge seed) is the landed improvement, consumed as a cache hint, never as the routing itself |

The carried-selection predictor is a **mapping, not evidence**: expert selection is temporally
correlated (MoE-Infinity's measured skew) but not equal layer-to-layer; a wrong prediction costs
one redundant SSD read, never a wrong answer — staging is a cache, and the executed selection is
always `route_topk` on the real logits.

## The proven prerouter head

The carried-selection predictor is the v0 floor; the prerouter head is trained, and every part of
it stands on proven webfold work.

**The training face: modelfold `foldtrain`.** Training a linear map as an order-free fold —
accumulate the drag `U = XᵀX` and the cross term `C = XᵀY` as a `+`-monoid over rows, then one
Cholesky solve gives the unique ridge head `W = (U + λI)⁻¹C` (`Train.ridgeHead_unique`, proven
external). One pass over the pairs, no epochs, no learning rate, exact unlearn (`unfold`) and
order-free sharding (`merge`) by construction. The prerouter head is exactly this face's product:
a linear map `n_embd → E` per adjacent-layer pair.

**The structural template: the Qwen4-35B native sparse-attention indexer.** The `qwen4exp`
checkpoint (Q4_K_XL shards, 911 tensors, 73 kv — parsed from
`/srv/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` on twn-desktop-liam) carries a
trained top-`k` token selector: `indexer.q_proj.weight [2048, 512]`,
`indexer.k_proj.weight [2048, 128]`, `indexer.q_norm.weight [128]`, `indexer.k_norm.weight
[128]` on interleaved blocks, with `attention.indexer.head_count = 4`, `key_length = 128`,
`top_k = 2048`. Its shape — one small projection of the hidden state, a per-head norm, a scored
top-`k`, deployed sparsely, ~1.3 M params against an ~805 M-param expert block — is the proven
template the expert-prerouter copies: small projection of the layer activation, top-`k` over
experts, running beside the block it serves.

**The evidence base: webfold-research X-looped-001/002.** The alpha plan's experiments already
ran closed-form heads on real apeiron primitives: X-looped-001 v2 trained a ridge readout
through `wsyrk` + `chol_solve` on the apeiron `e8dab3e` code (integer and dyadic cells exact,
0 silent wrong in 42,000 overflow cases); X-looped-002 measured learned-cell gains of 0.15–0.26
bits/byte and located the failure mode of a wrong state design — the state must retain the
information the head reads. The prerouter's state is the layer's own pre-FFN activation, which
is precisely the input the next layer's router consumes, so the one-step-ahead target
(`logits_{L+1} = router_{L+1} · x_{L+1}`) is in the head's reach by construction, with the
non-linear residue `x_{L+1} − x_L` as the fitting error.

**The escalation: `boost`.** If ridge underfits a real model's one-step relation, the
gradient-boosting leaf/split primitive (`webfold-ai/boost`, the single home of
`modelfold::boost`, Lean statements `Song/Boost.lean`) classifies the next selection directly
over the same folded features. Not on this seed's path; named as the escalation.

**The gate: guardfold.** The split-conformal admission guard (`Guard::calibrate` /
`admits`, the switchyard tier router) is the precedent for spending prefetch bandwidth only on
admitted predictions. The seed implements the margin-threshold shape of that pattern: the
predicted set is prefetched only when its predicted top-`k` margin clears a threshold
calibrated on the training steps; below it the tier falls back to carried selection. A full
conformal calibration over a witness set would bound the wasted-read rate at a chosen alpha and
is the next step.

**The seed procedure (one pass, per the standard).** Run the static-RAM decode once; per step
and layer, record the MoE input `x_L` and the router logits `route_topk` consumed at layer
`L + 1` — from the same proved [`matvec_fixed`] call the FFN makes, so the pairs are the
executed routing's own inputs and targets bit for bit. Fit one ridge head per adjacent-layer
pair on the first 3/4 of the steps (host `f64` of the Q32.32 words, the RoPE-table load
boundary); quantize once onto the f16 grid (round-to-nearest-even, the grid every f16 weight in
the engine already lives on); the executed predictor is [`matvec_fixed`] on the f16 payload
followed by [`route_topk`] — the proved router kernels only. `ExpertTier::set_predictor`
installs it; the prefetch worker consumes the predicted set exactly as it consumed the carried
selection. The predictor is a cache hint: the executed routing stays `route_topk` on the true
logits, so a wrong prediction costs one redundant SSD read and never changes an output.

**What the seed does not cover.** It is trained and measured on the synthetic checkpoint's
routing traces, where layer-to-layer coupling is weak and the one-step relation is easy; a real
MoE's traces need the MoE decode path (the engine's open half). The guardfold-conformal gate and
the boost escalation are named, not run.

## Measured (mixed quantization)

One receipt, `bench/moe-tier/mixed-quant/moe_tier_bench.md` (and `.json`, plus the polar-head
run in `mixed-quant-polar/`), from the same harness on twn-desktop-liam: seven arms, 64 greedy
steps × 3 cold passes each, ladder HOT/WARM/COLD = top 25 % / next 35 % / tail by access count.
Uniform: f16-carried 22.25 tok/s (20/384 prefetch hits), f16-ridge 26.87 (108/384), q8_0 44.16
(119/384), q4_k 66.25 tok/s at 606 MB per pass (211/384, 54.9 %). Mixed (HOT q8_0 / WARM q4_k /
COLD PQ2_0): 59.74 tok/s at 718 MB per pass (192/384, 50.0 %). Mixed-lean (HOT q4_k / WARM
Q2_K / COLD PQ2_0): 64.81 tok/s at 397 MB per pass (243/384, 63.3 %) — 2.9× the f16-carried
floor's throughput at one-ninth of its cold bytes. The quantized arms' perplexity deltas vanish
at the printed precision on this fixture (the weights are tiny, so the ladder's relative error
is proportionally tiny); a real MoE's quality delta is the open measurement. The polar
(orthogonal transport) head lands at the carried floor with a bounded f16 error — its ranking
carried no routing signal on this fixture, and the margin gate correctly held it at carried:
a wrong prediction costs a read, never a bit. Footprint, measured per expert and scaled to a
128 × 48 table: f16 18.0 GiB, q8_0 9.56 GiB, q4_k 5.06 GiB, q2_k 2.95 GiB, pq2_0 2.39 GiB —
every ladder layout fits the 12 GiB RTX 3060 pool and the 64 GiB RAM budget; only the uniform
f16 table does not fit VRAM.

## References

**Determinism (Thinking Machines, "Defeating Nondeterminism in LLM Inference", Sep 2025).** The
paper locates inference nondeterminism in batch-size-dependent kernel choices, not atomics. The
tier's guarantee is stronger than batch invariance: the executing path is fixed-order integer
arithmetic — the chunked matvec splits output rows, never the reduction dimension, so one output
row is one thread with one fixed reduction order — and the cold records are immutable
content-addressed bytes. The same expert fetched from SSD or staged from RAM yields the same
logits bit for bit, whatever the load; each mixed-quant receipt arm asserts its passes replayed
identical logits.

**Scalable forecasting agent (Mantic + Thinking Machines, Nov 2026).** The prerouter is a demand
forecaster for expert access, and the paper's agent-plus-forecast loop is the shape a trained
prerouter would take at scale. What transfers: their reward mixes the outcome log score with an
expected log score under a reference forecast (a forward KL to the reference) to de-noise
stochastic rewards — the analogous prerouter reward would mix the executed selection against the
carried-selection reference distribution; and their point-in-time data discipline matches the
access-trace capture the assignment policy reads. The landed seed stays the closed-form
foldtrain fit; this reference names the RL escalation and its stabilization recipe.

**Task expertise into RL (Zhu et al., Aug 2026).** Their finding — distill the task expertise
into the model itself, with expert-verified data and shaped rewards, instead of scaffolding — is
the prerouter's template in miniature: the head is the distilled module (16 KiB per layer-pair),
and its training pairs are expert-verified by construction, because the labels are
`route_topk`'s own executed decisions captured bit-exactly. The RL framing does not change the
closed-form seed at this scale (deterministic samples, no reward noise); it names the same
escalation path as the boost face when real traces grow noisy.

**End-to-end 4-bit training (Cook et al., Nov 2026).** Their MoE-forward low-precision recipe —
block-scaled 4-bit expert computation with per-expert outer scales, last layers held higher —
is the training-time analogue of this tier's ladder, and their accuracy trade-off table is the
one the mixed-quant receipt measures on the serving side. The ladder's scales are static today
(per-block max/min); learned per-expert outer scales are the cited improvement direction, the
same face the PQ2_0 codebook work in modelfold covers.

**hilbnet (Clabaugh et al., NeurIPS 2026, arXiv 2605.06395).** The prerouter's learned map is
parametrized as an orthogonal transport — the polar factor of the unconstrained ridge fit, the
closest column-orthonormal map in Frobenius norm — entries bounded by 1 with spectral norm 1, so
the f16 grid can neither overflow nor blow the scale: the defect class the unconstrained fit
exposed (a `-Inf` scale at the dequant) is closed structurally. The mapping: orthogonal
transport maps on the expert graph ARE the prerouter; hilbnet's sheaf convergence — routing
prediction improves as trace data accumulates — is the mathematical grounding of MoE-Infinity's
routing-prediction premise. Householder products (their `direct` transport, whose reflectors
renormalize under quantization and stay exactly orthogonal) are the expressive option; the
delivering seed executes the polar head through the proved `matvec_fixed` as an F16 payload.
Their `bundle_validation.py` sampled-state pattern is the tier's validation test
(`src/engine/tier/validation.rs`): sampled decode states checked against the all-resident
reference — F16 at tolerance zero (bit for bit), each ladder rung within a stated norm-relative
bound derived from its own precision, and provenance invariance (cold fetch vs warm cache
identical). The test earned its keep immediately: it caught a publisher that sealed the down
projection with a quarter of its rows.

## Composition contract (packed-face bytes in, matvec bytes out)

`publish_with_types` seals caller bytes plus one ggml type id verbatim — shape 1 for the
peregrine composition: fetch is a pread plus an insert into the staged cache, with no decode on
the tier, and the decode happens in-kernel at use, dispatched by the type id through
`dequant_row_fixed` (the LUT `matvec_fixed` consumes per row, to Q32.32). The dispatch covers
fourteen ggml types: `F16`, `BF16`, `Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`, `Q2_K`, `Q3_K`, and the six
low-bit faces `Q1_0`, `Q2_0`, `PQ2_0` (type 142, covered verbatim), `TQ2_0`, `TQ1_0`,
`PTQ1_0`; anything else refuses with `UnsupportedEmbeddingQuant`. `Q4_K_XL` is a quant-mix
label, not a tensor type — its tensors are already per-tensor covered types, so mixed-GGUF
content needs no conversion at publish; conversion is only for a caller holding higher-precision
bytes, and the measured convert-plus-seal path runs 402 MB in 0.83-0.87 s wall (`bench/moe-tier/`
publish line), fsync included.

The layout-contract wording PeeWee's `tiers_gguf.rs` (branch `peewee/gguf-tiers`, omnigenous PR
33 lane) defines is what peregrine writes and what this store passes through unchanged: the
record header carries the type id and length, the payload is whatever packed-face bytes the
caller sealed. The branch was not on `webfold-ai/omnigenous` origin when this section was written
(checked laptop clone, desktop clone, guitarfish worktree, all remote refs), so the byte-level
cross-check against `tiers_gguf.rs` is pending that ref being pushed; the passthrough contract
holds regardless, because the tier never rewrites payload bytes.

## Executing design

### Expert tier (`src/engine/tier/experts.rs`)

- `publish(layer, expert, gate, up, down)` seals three blobs `experts/<layer>/<expert>/{gate,up,down}`
  from a RAM-loaded checkpoint. Publish once, then free the RAM copy; the SSD holds the only
  authority.
- `stage(layer, expert)` returns the three payloads as `Arc<Vec<u8>>`, cache hit or SSD read; the
  decode thread's own selected expert may still miss — a prefetch can only hide the reads of
  experts selected *before* the routing exists, which is exactly the next layer's set under the
  carried-selection predictor.
- `moe_ffn_fixed_tiered(router, k, renorm, x, layer)`: `matvec_fixed` → `route_topk` →
  `gate_weights` (the proved router kernels), one `ffn_fixed` per selected expert over staged
  payloads, the checked `i128` multiply-accumulate and the single `round_shift_32` epilogue of
  `moe_ffn_fixed`, then the prefetch hook for `layer + 1`. Given identical expert bytes the
  result is bit-identical to `moe_ffn_fixed`; the parity test asserts it.
- prefetch: one worker thread drains an `mpsc` queue into the same cache. No in-flight registry:
  a record is immutable once published, so a duplicate read writes identical bytes and the loser
  is dropped. `stats()` reports `ssd_reads`, `cache_hits`, `prefetch_enqueued`, `evictions` and
  `staged_bytes`.

### KV tier (`src/engine/tier/kv.rs`)

- Same record layout as `ColdStore`: key rows then value rows, Q32.32 words, one record per
  `(layer, kv-head, block)`, sealed under `kv/<layer>/<head>/<block>`.
- `put` validates geometry like `ColdStore::put` (whole rows, `rows ≤ block`, replace on re-put
  republishes the name). `gather` returns owned rows — the bytes come from a chunk read, so there
  is no borrowed view of a resident table; a small block cache (position-budgeted) serves
  repeated gathers.
- After a restart, `gather` works from the blob manifest alone; the tier's counters are
  session-local and say so.

## Measured

One receipt, `bench/moe-tier/moe_tier_bench.md` with its `.json`, from the harness command
`cargo run --release --locked --features iotadb --example moe_tier_bench` on twn-desktop-liam
(AMD Ryzen 9 9950X3D, rustc 1.100): synthetic 4 × 32-expert checkpoint, 402,653,184 cold bytes,
12 MiB staging budget, 64 greedy steps × 3 passes per arm, the tier dropped and reopened per
pass so every pass reads cold. Static RAM: 81.23 tok/s mean (80.94–81.80). Tiered SSD, carried
selection: 26.90 tok/s mean at 875 record reads per pass and 21 cache hits — the floor.
Tiered SSD, trained prerouter: 30.07 tok/s mean (29.89–30.22) at 784 reads and **111 of 384
prefetches converted to cache hits (28.9 %, 5.3× the floor)**. The seed fit 3 of 3 heads in
68 ms, one pass, max f16 quant error 7.6e-2, zero clamps. The staged-budget sweep
(`bench/moe-tier/budget-{2,4,16}/`) shows the carried floor needing a 48 MiB budget to reach
the hit rate the prerouter delivers at 12 MiB (109 vs 111), and 33.2 tok/s prerouted there.
Publishing 128 experts sealed in 0.83 s. The logits are asserted bit-identical on a parity step
and on the last token, so the reported perplexity is one number across the layouts: a parity
witness, not a model-quality metric. The predictor is a cache hint; the executed routing stays
`route_topk` on the true logits. On the synthetic fixture the one-step relation is easy and the
28.9 % hit rate is its ceiling at k = 2 of 32; a real MoE's traces are the open measurement.

## What is not established

- Timing numbers are `measured`, one machine (see `bench/moe-tier/`), mean of three runs with
  spread; they are not a claim about any NVMe other than this one.
- The carried-selection predictor and the paper mappings above are `model`/`anchor`: design
  assumptions, not correctness evidence.
- The GPU tier: expert weights are not staged into `src/gpu/vulkan.rs` decode; only the CPU path
  is tiered. GPU↔SSD prefetch is open work.
- iotadb has no chunk garbage collector (its own PR-B): republishing an expert leaves the old
  chunks until that lands.
- Perplexity parity in the harness is over a synthetic checkpoint: it asserts the tier changes no
  bits, not model quality. A real MoE checkpoint roundtrip is future work; no MoE GGUF exists in
  the fixtures.
- rustc/LLVM code generation, the kernel ABI, Vulkan drivers and the GPU, and the `unsafe`
  container are out of scope, as for the rest of the engine.
