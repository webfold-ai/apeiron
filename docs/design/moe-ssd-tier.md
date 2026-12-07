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
| AdaOffload (arXiv 2611.10219) | adaptive expert offloading across heterogeneous GPUs, online workload observation | observation half lands (activation counters, cache hit/miss and SSD-read stats); the multi-GPU placement half is out of scope on one RTX 4060 |
| Edge0 (arXiv 2609.18063) | prerouter head predicts layer `N+1`'s routing one token ahead; prediction consumed as routing | `Predictor` seam on `ExpertTier`: a `Fn(&[i64]) -> Vec<u32>` from logits to predicted selection. v0 carries the last selection forward (the identity predictor). A trained prerouter head is future work and needs a training loop this repo does not have |

The carried-selection predictor is a **mapping, not evidence**: expert selection is temporally
correlated (MoE-Infinity's measured skew) but not equal layer-to-layer; a wrong prediction costs
one redundant SSD read, never a wrong answer — staging is a cache, and the executed selection is
always `route_topk` on the real logits.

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
12 MiB staging budget, 64 greedy steps × 3 passes per layout, the tier dropped and reopened per
pass so every pass reads cold. Static RAM: 91.06 tok/s mean (90.87–91.37). Tiered SSD: 27.38
tok/s mean (27.15–27.51) at 875 record reads per pass, 384 prefetches enqueued and completed,
0 refusals, 21 cache hits. Publishing 128 experts sealed in 0.87 s. The logits are asserted
bit-identical on a parity step and on the last token, so the reported perplexity is one number
across the layouts: a parity witness, not a model-quality metric. The carried-selection
predictor hits 21 of 384 predictions at E = 32, k = 2 — the tiered number is therefore the
cold-tier floor, and a trained prerouter head (the Edge0 seam) is the open improvement.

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
