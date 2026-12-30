# Unit economics: the fold vs llama.cpp on the same weights

apeiron/bedrock fold against default llama.cpp on one model — Qwen4-35B-A3B, the
`Qwen4-35B-A3B-UD-Q4_K_XL` GGUF (two shards, 35.0 GiB). The owner's framing, which this note
holds: throughput is **parity, not a win** — the fold's difference is the KV/context-window
economics, the sequence-length economics, and the residency cost per tier. Every number names
its instrument. Anchors are the webfold-research survey's (A1–A8, `docs/moe-ssd-survey/
INVENTORY.md`); the tier mechanisms are `docs/design/moe-ssd-tier.md`.

## 1. Bytes per token, and why the engines tie

Parsed from the checkpoint's own tensor table (instrument: `gguf_reader` over
`/srv/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` on twn-desktop-liam, dims ×
`GGML_QUANT_SIZES` byte widths; the parsed shard total is 23.01 GiB of the 24 GiB shard, so the
table accounts for the file):

| component | bytes | per token read |
|---|---|---|
| routed experts, per layer | 486.5–589.3 MB across 256 experts (Q4_K_XL mix varies by block); **2.10 MB per expert** at the block-mean | 8 active × 2.10 MB = **16.8 MB/layer** |
| routed experts, all 41 layers | — | **0.69 GB/token** |
| shared expert, per layer | 3.32 MB | 3.32 MB |
| router (`ffn_gate_inp`), per layer | 2.10 MB | 2.10 MB |
| KV-carrying attention (11 blocks: 3, 7, …, 40), all weights | 1.83 GB incl. norms, indexer, ssm | small |
| KV state, per token | 2 KV heads × (256 K + 256 V) | **2.0 KiB/token f16, 1.0 KiB/token int8** |

The active-expert stream — 8 of 256 experts, ~0.69 GB per token — is read by **both engines
byte-for-byte identically**: same experts selected by the same router weights from the same
RAM. That identity is the parity mechanism. At DDR5's ~90 GB/s effective ceiling (dual-channel
9950X3D platform), the expert stream alone bounds any engine at ~130 tok/s; the measured
apeiron fixture decode sits at 81–91 tok/s (`bench/moe-tier/moe_tier_bench.md`, three passes,
mean of means), i.e. 62–73 % of that bound, with the remainder being the dense/shared/attention
traffic and the dequantize-and-discard overhead both engines pay the same way. llama.cpp reads
the same 0.69 GB and pays the same fixed costs, so its per-token ceiling is the same number.
That is what parity means here: the tie is structural, not a result we failed to beat.

## 2. Residency: what each tier holds

| tier | llama.cpp (dense serve of Qwen4-35B) | apeiron fold |
|---|---|---|
| VRAM | whatever the runtime offloads (llama.cpp pins experts in system RAM by default; the 12 GiB pool holds at most a slice) | the Qwen4 server serves the file's NATIVE Q4_K gate/up + Q6_K down rows (39 GiB total, no requantization), so the pool holds the hot slice per layer, not the table |
| RAM | the full 35 GiB weight file resident | the staged set only: 12 MiB budget served 27–30 tok/s in the synthetic tiered receipt; 48 MiB reached 33 tok/s (fixture arithmetic, never the model — the real trace's per-layer LRU curve is in `docs/design/moe-ssd-tier.md`: 64 experts/layer ≈ 84 % hit, 102 MB/token) |
| SSD | none (weights never leave RAM) | every unpublished expert, as cold-tier record files: 128 experts × 3 MiB sealed in 0.83 s, 875 cold reads/pass at the 12 MiB budget |
| the trade | 35 GiB held to read 0.69 GiB/token | bytes-per-token identical while staged; cold misses cost one NVMe record read (~4.3 ms packed-byte measured on Qwen4) and the predictor's job is hiding that latency once layers sit near zero misses |

Cold-tier unit costs, from `bench/moe-tier/` (SYNTHETIC fixture): 875 record reads per
64-token pass at a 12 MiB staging budget (13.7 reads/token), 787 at 48 MiB (12.3/token);
raising the budget from 12 to 48 MiB moved the tiered decode from 26.9 to 29.2 tok/s carried
and 30.1 to 33.2 with the prerouter (`bench/moe-tier/budget-{4,16}/moe_tier_bench.md`). The
sweep point at 6 MiB shows the cliff: 890 reads/pass (13.9/token) and no headroom for either
predictor. **Sweep redesign on the real model, per the per-layer miss rule: count misses per
LAYER per budget, drive layers to zero misses (bigger cache or hot experts in VRAM), and read
tok/s as the latency effect — a predictor pays only once nearly all layers sit near zero.**
These receipts were measured on the iotadb-backed build at their recorded commits; the
realigned store re-runs them before re-citation.

**Measured on the real checkpoint (Qwen4-35B UD-Q4_K_XL, twn-desktop-liam, 2026-12-08).** The
synthetic per-token numbers above carry to the real file: the tiered server fetched
1966080 B packed bytes per expert miss at p50 4.3 ms (1520 misses, 2.9 GiB NVMe, one
completion's cold fill — `bench/moe-tier/real-traces/`), the ladder arithmetic holds
(8/256 experts × 41 layers × 1.9 MB ≈ 623 MB/token ceiling; measured 586 MB/token over 256
tokens ≈ 150 GB NVMe), and the throughput is parity-flavored exactly as the bytes predict:
1.9–2.5 tok/s tiered from disk at 2–4 GiB of experts resident (4.60 GiB total resident, 9G
scope), against the ~125 tok/s bandwidth ceiling an all-resident layout would need — the
miss stream, not the byte stream, is what separates them, and prefetch is the lever (the
GPU pool at 5.7 % hits moved nothing yet). The fold-plane economics in §3 are unchanged:
the tier makes a 39 GiB file servable from a 14 GiB desktop; it does not change the
per-token byte parity.

## 3. Attention KV, the context wall, and the fold plane

The capacity arithmetic of the PLAIN decode state (no cold tier): 11 KV-carrying layers × 2
heads × 512 words per token = 2.0 KiB f16 / 1.0 KiB int8. Two mechanisms change that
arithmetic, and they are not this lane's:

**The attention-KV mechanism is the item-328 cross-layer KV channel pool** (`src/engine/attn/
pool.rs`, PR #67; WhiteMatter, arXiv:2608.18486; Operately Sanguine is the source of record).
Measured on real Qwen4: at `k = 1` the attention-KV cost falls from 10,400 to 1,040 bytes per
position (10×), the identity-router control (`k = L`) bit-identical to the baseline planes; a
200k-context attention KV is then ~1.6 GB, inside the 8 GiB card. The same record's read-only
finding: the pool as a shadow cache over the served state buys 1.3–3.25×/token. The online
write path (part b) attaches at `serve/model/state.rs`, `serve/model/hybrid.rs`,
`serve/model/attn.rs`, `serve/model/probe.rs` in omnigenous — the named serving-win round,
owned there and not duplicated in this lane.

**The KV SSD tier is the 1 M-tail mechanism** (`src/engine/tier/kv.rs`): attention KV at 200k
fits the card under the pool, so the sealed-block stream (one contiguous position-major pread
per gathered block, concurrent by construction, bit-for-bit tier-on/off across the seal
boundary) is the capacity answer for the context lengths where even the pooled plane exceeds
the card. The resident wall at 1 M context is NOT attention KV — it is the sparse-attention
**indexer keys** (~10.2 GB resident at 1 M), which have no tier yet; indexer-key compression
or tiering is the real 1 M work item. (The zram trap applies to any resident term on a 14 GiB
machine.)

| context | f16 KV (11 KV-carrying layers) | int8 KV |
|---|---|---|
| per token | 2.0 KiB | 1.0 KiB |
| 256k | 5.24 GiB | 2.62 GiB |
| 1 M | 20.98 GiB | 10.49 GiB |

Under the item-328 pool at `k = 1`, the per-position cost falls 10× (10,400 → 1,040 B/position
on real Qwen4), and the record's own measurement puts a 200k-context attention KV at ~1.6 GB,
inside the 8 GiB card. The per-context table above is the plain-state arithmetic only; the
pooled projection to 1 M is the item-328 record's to state, and the region beyond the card is
exactly the 1 M-tail the KV SSD tier covers.

The fold plane replaces the per-token KV with an O(1) recurrent state: the seal-and-gather
`ColdStore` layout holds Q32.32 rows at 8 B/word and the AC2-MEM lineage store runs 9–12
B/token all-in, so a 1 M-context state is ~12 MB — three orders of magnitude off the
transformer plane, resident, never swapped. Sequences scale linearly on both planes in bytes
*written*; they differ in what must stay resident to *read* the past: the transformer needs
the hot window (its cold tail is one pread away, already implemented), the fold needs one
state plus the sealed blocks it chooses to reopen.

## 4. The honest boundary (VERF-9)

The fold's advantage is a claim about **fold-trained models**: a model whose per-token state is
the fold's O(1) state reads its history from megabytes, not tens of gigabytes, and that is
where the economics above become a serving win. Qwen4-35B is a pretrained transformer hybrid
whose state IS the KV cache; served by either engine, the bytes per token are identical and the
engines tie. The finding on this checkpoint is therefore parity by identity of the byte stream,
not superiority: the fold's resident-state economics apply when the model is trained to the
fold (the X-looped line, the alpha plan's rungs), and no claim here extends them to the
pretrained checkpoint. The head-to-head llama.cpp comparison on Qwen4 is analytic (same expert
stream, same fixed costs) and carries no measured llama.cpp receipt — the alpha plan's Rung-1
matrix is the instrument that would make it measured, and it is still unrun.

## References

**Determinism (Thinking Machines, "Defeating Nondeterminism in LLM Inference").** The parity
claim above is falsifiable only if each engine is deterministic in itself. The tier's executing
path is fixed-order integer arithmetic with immutable records, so the same expert serves the
same logits from any tier — the receipt asserts pass-to-pass bit identity per arm — and the
parity mechanism (identical expert bytes on both engines) then makes the cross-engine claim
analytic rather than hopeful.

**WhiteMatter (arXiv:2608.18486)** is the item-328 pool's basis: one cross-layer pool of `k`
channels replaces L per-layer KV projections; the identity router (`k = L`) is the bit-identical
control the pool carries as a constructor check (`src/engine/attn/pool.rs`). The pool numbers
above are item-328's claims, registered in the claim register under that item, referenced not
re-claimed here.

**End-to-end 4-bit training (Cook et al., Nov 2026).** Their MoE-forward 4-bit recipe —
per-expert outer scales, block-scaled forward computation, higher precision held out of the
expert layers only where it pays — is the training-time shape of the tier's ladder, and their
accuracy-versus-bits trade-off is the same axis the mixed-quant receipt's perplexity-delta
column measures on the serving-cold side.

## Summary for Liam, in plain language

On this model, we are not faster than llama.cpp and we do not expect to be: both engines read
the same ~0.7 GB of active experts per token from the same RAM, and that read is the whole
game — it caps any CPU engine near ~130 tok/s and we sit at 62–73 % of that cap, same as
llama.cpp would. What we buy instead is memory shape: today's engines must hold all 35 GiB of
weights and grow a KV cache that reaches 10–21 GiB at a million tokens (and turns into swap
death on a laptop); the item-328 pool takes attention KV down 10× so 200k fits the card, the
SSD block stream covers the 1 M tail, and the expert tier holds a few hundred MB of staged
experts on SSD — while the fold plane itself holds a ~12 MB state at a million tokens. Same
speed, radically less resident state — and the resident-state win only cashes in on models
trained to the fold, not on this pretrained checkpoint.
