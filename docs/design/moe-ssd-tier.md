# The SSD MoE expert tier and the KV block tier

Owner directive 2026-12-07: the MoE expert cold tier is file/SSD-backed, not RAM-resident. This
note is the executing design after the realignment onto `main` (PR #49's tier, reworked). It is
written against the webfold-research anchor map (`docs/moe-ssd-survey/INVENTORY.md`, A1–A8) and
the top-10 adoption shortlist that feeds item 194's tiered-serving design; where this note and a
source disagree, the source wins.

## What this lane owns, and what it does not duplicate

| anchor | owner | this lane |
|---|---|---|
| A3 `apeiron:src/engine/ops/planner.rs` (`choose_format`, `plan_tiers`, `tally_routes`) | apeiron `main` | the tier plan this lane serves under |
| A4 `apeiron:src/engine/attn/kvplane.rs` (KV in one file-backed plane) | apeiron `main` | the resident KV face |
| A5 peregrine `expert_cache.rs` + `TierCache` + `vram_pool` | omnigenous | **not duplicated**: the serving expert cache is the MoE-Infinity-shape policy (survey row 3, "fully covered in shape") |
| A6 peregrine `serve/model/moe.rs` + `SERVEFOLD_ROUTE_TRACE_FILE` | omnigenous | **not duplicated**: the route trace is the serving logger's |
| A7 `omnigenous:tools/route-sim` | omnigenous | **not duplicated**: predictor analysis and the like-for-like arms live there (`LANE-RECEIPTS.md` maps every lane receipt to its owner) |
| A8 items 194 / 303 / 298 / 299 | both repos | 303 is adopted (below); 194 is the tiered-serving design the receipts feed |

The survey's shortlist levers this lane does not implement, named so their absence is a choice:
cache-conditional routing (shortlist #3, the direct miss-rate lever), energy-aware `plan_tiers`
(#2 — prefetch hides latency, not read energy), block-granular KV over `kvplane` (#4),
Director-style online migration (#6), Klotski I/O–compute overlap (#7).

## The tier model

| tier | holds | apeiron object |
|---|---|---|
| GPU | the decode path's resident slice | `src/gpu/decode/model.rs` (A2: its own restriction list admits no routed experts — the gap most offloading papers address) |
| RAM (hot) | the staged expert set, the dense KV plane | `KvState`/`KvPlane` (A4), `ExpertTier` staging cache |
| SSD (cold) | every published expert; sealed KV blocks for the 1 M-tail | `ExpertTier`, `SsdKvTier` over the cold-tier record store |

**Attention KV is the item-328 pool's mechanism, not this lane's SSD tier.** The cross-layer KV
channel pool (`src/engine/attn/pool.rs`, PR #67; WhiteMatter, arXiv:2608.18486; registered
experiment item 327 report §1.4, run under item 328 — Operately Sanguine is the source of
record) measured on real Qwen4: at `k = 1` the attention-KV cost falls from 10,400 to 1,040
bytes per position (10×), with the identity-router control (`k = L`) bit-identical to the
baseline planes; at that cost a 200k-context attention KV is ~1.6 GB, inside the 8 GiB card.
The read-only finding on the same record: the pool works as a shadow cache over the served
state for 1.3–3.25×/token. Part b — the online write path — attaches at
`serve/model/state.rs`, `serve/model/hybrid.rs`, `serve/model/attn.rs` and `serve/model/probe.rs`
in omnigenous; that is the named serving-win round and **this lane does not duplicate it**.

**The KV SSD tier is therefore re-scoped**: attention KV at 200k fits the card under the pool,
so `SsdKvTier` is the 1 M-tail/extreme-context mechanism — the case where even the pooled plane
exceeds the card, and the sealed-block stream (one contiguous pread per gathered block,
concurrent by construction) is the capacity answer. The resident wall at 1 M context remains
the sparse-attention **indexer keys** (~10.2 GB resident at 1 M), which have no tier yet;
indexer-key compression or tiering is the 1 M work item this lane names and does not build.

## Substrate: the cold-tier record store

`SsdStore` is main-native: one digest-verified, fsync-sealed file per record under
`<data_dir>/records`, over `std::fs` and the in-tree `crypto::sha256`. iotadb was dropped:
apeiron purged it (PR #26 `iotadb-purge-apeiron`) and iotadb is now a semver-tagged substrate
consumed by telos and the research stack, not a dependency of the kernel. What the store
gives, from its module docs:

- a put appends the SHA-256 of the sealed bytes as a footer, fsyncs the file under a temporary
  name, renames it into place and fsyncs the directory — a returned put survives a crash, and a
  crash mid-put leaves the previous file in force;
- a read verifies the whole file against its footer before a byte is served — a corrupt read is
  a refusal, never silent bytes;
- restart serves any file that hashes to its own footer; no journal replay;
- record names are validated paths (`kv/2/1/0`, `experts/1/2/gate`); single writer by contract,
  concurrent readers;
- no socket, no listener, no client — the engine's no-network property holds with the feature
  on, and the default build stays zero-dependency (`cold-tier = []` adds no crate).

The record framing is the lane's original contract, unchanged: a 16-byte header (magic, ggml
type id, payload length) over the payload verbatim; the footer is storage overhead and is not
part of the sealed length the receipts count. The digest is the in-tree SHA-256 where the old
build used the sha2 crate as the upload oracle; the semantics are the same digest over the same
bytes. The layout contract peregrine's `tiers_gguf.rs` defines is what the serving side writes;
this store passes packed-face bytes through unchanged, so the composition contract (fetch is a
pread plus a cache insert, decode happens in-kernel through `dequant_row_fixed` at use) holds.

## Paper mapping (annotated against the survey corpus)

| paper | survey row | apeiron mapping |
|---|---|---|
| MoE-Infinity (arXiv 2401.14361) | row 3, "fully covered in shape" by `expert_cache.rs` + `route-sim` | `ExpertTier`'s staging cache is the kernel-side face of the same policy; the access-trace input is the tier's own counters |
| HybriMoE (arXiv 2504.05897) | outside the 64-row corpus | impact-driven inter-layer prefetch: after `route_topk` selects layer L's experts, the tier prefetches L+1 while the FFN computes |
| AdaOffload (arXiv 2611.10219) | row 65 | the observation half landed (per-record counters, hit/miss and SSD-read stats); the multi-GPU placement half is out of scope on the one 12 GiB RTX 3060 |
| Edge0 (arXiv 2609.18063) | outside the 64-row corpus | the prerouter seam: a trained head predicts layer L+1's routing one token ahead, consumed as a cache hint, never as the routing |

The carried-selection predictor is a **mapping, not evidence**: a wrong prediction costs one
redundant SSD read, never a wrong answer — staging is a cache, and the executed selection is
always `route_topk` on the real logits.

## The predictor: what was measured, and who owns it now

The lane's measured result stands: on the real Qwen4-35B-A3B traces the adjacent-layer carry
the tier defaults to holds 3.2 % of picks (noise), the temporal lookback holds 29–37 % without
training, and a fitted ridge head adds a few points over temporal out of sample while the
logits head leads every measured out-of-sample cell (the full like-for-like matrix,
`bench/moe-tier/real-traces/`, every cell citing its artifact). The analysis home is
`omnigenous:tools/route-sim` (`cross_trace`, and the hidden-input arm `--x-traces` that ports
this lane's `ridge_fit_refit.rs` estimator unchanged: λ = 1e-3·tr(U)/d, one Cholesky solve
with the λ restart, the head quantized onto the f16 grid). The serving integration point is
`SERVEFOLD_ROUTE_HEADS` (omnigenous PRs #42/#43); a serving run with the temporal warm-start
plus fitted heads is the open measurement, and it belongs to the serving lane.

The predictor's training shape is unchanged: the seed fits per adjacent-layer pair on the
first 3/4 of the steps (host f64 of the Q32.32 words), quantizes once onto the f16 grid, and
the executed predictor is `matvec_fixed` + `route_topk` — the proved kernels only. The margin
gate is the guardfold-conformal shape: below the calibrated margin the tier falls back to
carried selection. A full conformal calibration over a witness set is the next step.

## Executing design

### Expert tier (`src/engine/tier/experts.rs`)

- `publish_with_types(layer, expert, gate, up, down, [t; 3])` seals three records
  `experts/<layer>/<expert>/{gate,up,down}` from a RAM-loaded checkpoint; publish once, then
  free the RAM copy — the SSD copy is the authority.
- `stage(layer, expert)` returns the three payloads as `Arc` clones, cache hit or SSD read;
  the byte-budgeted LRU (a caller `budget`) bounds the cache.
- `moe_ffn_fixed_tiered(...)` composes the proved kernels exactly as `moe_ffn_fixed` does, and
  under item-303 semantics (#63) it mirrors `moe_ffn_fixed_counted`: a selected expert whose
  gate weight is exactly `0` is **never staged** — its geometry is checked from the record
  headers and file sizes, refusing with the resident path's own `ShortPayload`/
  `UnsupportedQuant` numbers, and the saved read is counted in `stats.experts_skipped`. Given
  identical expert bytes the output is bit-identical; the parity tests assert it.
- prefetch: one worker thread drains an mpsc queue into the same cache; records are immutable
  once published, so a duplicate read writes identical bytes and the loser is dropped.
  `stats()` reports `ssd_reads`, `cache_hits`, `prefetch_enqueued`, `prefetch_completed`,
  `prefetch_errors`, `experts_skipped`, `evictions`, `staged_bytes`, `ssd_bytes`.

### KV tier (`src/engine/tier/kv.rs`)

- Same record layout as `ColdStore`: key rows then value rows, Q32.32 words, one record per
  `(layer, kv-head, block)` under `kv/<layer>/<head>/<block>`; `put` validates geometry exactly
  as `ColdStore::put` and replaces on re-put; `gather` returns owned rows or refuses — no
  dense-plane fallback, no silent partial read.
- Re-scoped per item 328 (above): the 1 M-tail/extreme-context mechanism, not the per-token
  attention-KV path.
- After a restart, `gather` works from the directory alone; the tier's counters are
  session-local and say so.

### The seed procedure, unchanged in kind

Run the static-RAM decode once; per step and layer, record the MoE input `x_L` and the router
logits `route_topk` consumed at layer L+1 — from the same proved `matvec_fixed` call the FFN
makes, so the pairs are the executed routing's own inputs and targets bit for bit. Fit one
head per adjacent-layer pair, quantize once onto the f16 grid. The predictor is a cache hint;
the executed routing stays `route_topk` on the true logits. What the seed does not cover: a
real model's serving-window fit needs the desktop serving export, and the conformal gate and
boost escalation are named, not run.

## Measured

Every number below was measured on the iotadb-backed build of the lane (PR #49's substrate) at
the commits the receipts record; the record format is unchanged and the store beneath it is
new, so **each receipt is re-run on the realigned build before any number is re-cited** (the
phase-3 gate covers parity, not timing).

- Synthetic 4×32-expert checkpoint (`bench/moe-tier/moe_tier_bench.md`, desktop Ryzen 9
  9950X3D): static RAM 81.23 tok/s; tiered 26.90; tiered + prerouter 30.07 at 111/384
  prefetch hits vs the carried floor's 21/384; budget sweep 6/12/48 MiB in
  `bench/moe-tier/budget-*/`.
- Mixed-quantization ladder (`bench/moe-tier/mixed-quant*/`): seven arms, f16-carried 22.25
  tok/s at 20/384 hits; q4_k 66.25 tok/s at 54.9 % hits, 606 MB/pass; mixed-lean (HOT q4_k /
  WARM Q2_K / COLD PQ2_0) 64.81 tok/s at 397 MB/pass — 2.9× the f16 floor's throughput at
  one-ninth of its cold bytes. Perplexity deltas vanish at the printed precision on this
  fixture; a real MoE's quality delta is the open measurement.
- Real serving window (`bench/moe-tier/real-traces/`): the miss-stream receipt (1520 tier-2
  misses, 1966080 B per fetch at p50 4.3 ms, 2.9 GiB NVMe for one completion's cold fill);
  the route-trace finding (carried 3.2 %, temporal 37.4 %); the like-for-like predictor matrix
  (logits head 66.6 % held-out, hidden head 63.7 %, cross-trace cells per artifact); the
  route-sim cache curve (64 experts/layer ≈ 84 % hit, 102 MB/token; Belady's oracle gap a few
  points — the predictor's value is miss-latency hiding, not hit rate). The per-layer miss
  rule stands: **count misses per LAYER per budget; drive layers to zero misses; read tok/s as
  the latency effect.**
- Tiered decode, memory-scoped (9950X3D + 3060): ~2 GiB of experts resident decodes at
  1.9–2.4 tok/s; 150 GB read from NVMe per 256 tokens ≈ 586 MB/token, consistent with the
  ladder arithmetic; the desktop cannot hold the 39 GiB file resident, so the tier is not
  optional there.

## The desktop sweep spec (four arms)

The real-model measurement waits on the instrumented capture; its contract, which the sweep
script carries (preflight, arming proof, honest skips, no run on a tree that lacks the knobs):

1. **static-resident** — the whole expert table in RAM, the parity reference.
2. **tiered** — the SSD tier under the per-layer budget ladder, carried selection.
3. **tiered + predictor heads** — the temporal warm-start with the fitted heads layered on
   where the matrix says they help.
4. **pooled-KV arm (item 328)** — pooled attention KV at the measured per-position cost
   together with the expert tier and the predictor heads: the full desktop picture, attention
   KV and expert traffic in one measurement, the item-328 numbers as the KV mechanism and the
   item-194 tiered-sweep receipts as the expert-tier baseline.

Each arm records an experiment record (item 376 format), per-layer miss tables primary.

## What is not established

- Timing numbers are `measured`, one machine, mean of three runs with spread; they are not a
  claim about any NVMe but this one, and they await the re-run on the realigned store before
  re-citation.
- The carried-selection predictor and the paper mappings above are `model`/`anchor`: design
  assumptions, not correctness evidence.
- The GPU tier: expert weights are not staged into `src/gpu/decode` decode; only the CPU path
  is tiered. GPU↔SSD prefetch is open work (the A2 gap).
- Indexer keys at 1 M context (~10.2 GB resident) have no tier; the KV SSD tier covers the
  block stream, not the indexer.
- Perplexity parity in the harness is over a synthetic checkpoint: it asserts the tier changes
  no bits, not model quality. A real MoE checkpoint roundtrip is future work.
- rustc/LLVM code generation, the kernel ABI, Vulkan drivers and the GPU, and the `unsafe`
  container are out of scope, as for the rest of the engine.
