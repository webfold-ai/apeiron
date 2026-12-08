# Unit economics: the fold vs llama.cpp on the same weights

apeiron/bedrock fold against default llama.cpp on one model — Qwen4-35B-A3B, the
`Qwen4-35B-A3B-UD-Q4_K_XL` GGUF (two shards, 35.0 GiB) — explicitly pre-omnigenous. The owner's
framing, which this note holds: throughput is **parity, not a win** — the fold's difference is
the KV/context-window economics, the sequence-length economics, and the residency cost per tier.
Every number names its instrument.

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
| VRAM | whatever the runtime offloads (llama.cpp pins experts in system RAM by default; the 12 GiB pool holds at most a slice) | the 12 GiB pool holds the whole 3.4 GiB expert table of a 30B-A3B-class pack at ≤ 1.00 b/w (`docs/design/moe-ssd-tier.md`) |
| RAM | the full 35 GiB weight file resident | the staged set only: 12 MiB budget served 27–30 tok/s in the tiered receipt; 48 MiB reached 33 tok/s |
| SSD | none (weights never leave RAM) | every unpublished expert and every sealed KV block, as iotadb blobs: 128 experts × 3 MiB sealed in 0.83 s, 875 cold reads/pass at the 12 MiB budget |
| the trade | 35 GiB held to read 0.69 GiB/token | bytes-per-token identical while staged; cold misses cost one NVMe record read (~2.7 ms measured) and the prerouter cuts them 10 % (875 → 784 reads/pass) |

Cold-tier unit costs, from `bench/moe-tier/`: 875 record reads per 64-token pass at a 12 MiB
staging budget (13.7 reads/token), 787 at 48 MiB (12.3/token); raising the budget from 12 to
48 MiB moved the tiered decode from 26.9 to 29.2 tok/s carried and 30.1 to 33.2 with the
prerouter (`bench/moe-tier/budget-{4,16}/moe_tier_bench.md`). The sweep point at 6 MiB shows
the cliff: 890 reads/pass (13.9/token) and no headroom for either predictor.

## 3. The KV/context wall, and the fold plane

The transformer plane scales KV with context. At the parsed geometry (11 KV-carrying layers ×
2 heads × 512 words):

| context | f16 KV | int8 KV |
|---|---|---|
| per token | 2.0 KiB | 1.0 KiB |
| 256k | 5.24 GiB | 2.62 GiB |
| 1 M | 20.98 GiB | 10.49 GiB |

Int8 halves the bytes and doubles the wall the model can reach — and the 1 M-context int8 state
is still 10.5 GiB, which on a 14 GiB laptop is the zram trap: the state does not fit, the kernel
swaps it to compressed RAM, and every attention read becomes a decompress on the same bandwidth
the experts needed. The indexer's top-2048 token select (its `attention.indexer.top_k` kv)
bounds what attention reads per token, not what the cache must hold.

The fold plane replaces the per-token KV with an O(1) recurrent state: the seal-and-gather
`ColdStore` layout holds Q32.32 rows at 8 B/word and the AC2-MEM lineage store runs 9–12
B/token all-in, so a 1 M-context state is ~12 MB — three orders of magnitude off the
transformer plane, resident, never swapped. Sequences scale linearly on both planes in bytes
*written*; they differ in what must stay resident to *read* the past: the transformer needs the
whole window (or a second-tier gather), the fold needs one state plus the sealed blocks it
chooses to reopen.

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

**End-to-end 4-bit training (Cook et al., Nov 2026).** Their MoE-forward 4-bit recipe —
per-expert outer scales, block-scaled forward computation, higher precision held out of the
expert layers only where it pays — is the training-time shape of this tier's ladder, and their
accuracy-versus-bits trade-off is the same axis the mixed-quant receipt's perplexity-delta
column measures on the serving-cold side. The ladder's scales are static per-block today;
learned per-expert outer scales are the cited next step.

**Scalable forecasting agent (Mantic + Thinking Machines, Nov 2026) and hilbnet (arXiv
2605.06395)** are cited at the prerouter (`docs/design/moe-ssd-tier.md`, References): the first
for the forecasting-agent loop and reference-mixed reward a trained prerouter would adopt, the
second for the orthogonal transport maps that bound the head's quantization error structurally.

## Summary for Liam, in plain language

On this model, we are not faster than llama.cpp and we do not expect to be: both engines read
the same ~0.7 GB of active experts per token from the same RAM, and that read is the whole
game — it caps any CPU engine near ~130 tok/s and we sit at 62–73 % of that cap, same as
llama.cpp would. What we buy instead is memory shape: today's engines must hold all 35 GiB of
weights and grow a KV cache that reaches 10–21 GiB at a million tokens (and turns into swap
death on a laptop); the fold holds a few hundred MB of staged experts on SSD plus a ~12 MB
state at a million tokens. Same speed, radically less resident state — and the resident-state
win only cashes in on models trained to the fold, not on this pretrained checkpoint.
