# arXiv survey, 29 Nov 2026: the count space is crowded, and every 2026 gain is a learned read

## Scope

Nine arXiv API queries over cs.CL/cs.NE, sorted by submitted date, deduped: 185 papers, span
2001–2026, 79 from 2026. Queries: `"n-gram language model"`, `"Kneser-Ney"`, `"infini-gram"`,
`suffix array in cs.CL`, `"count-based" + "language model"`, `"n-gram" + "mixture of experts"`,
`"n-gram" + "scaling"`, `"bits per byte"`, `"cortical column"`/`thalamocortical` in cs.NE`.
Radar was not the instrument: `../research-radar/interests/apeiron/` holds only
`projective-holography.md`, `refinement.md`, `two-dimensional-algebras.md`, no count-model unit.

## The 2026 line

| paper | date | mechanism | headline | transfer |
|---|---|---|---|---|
| Engram, `2601.07372` | 01-12 | deterministic n-gram lookup, no transformer-native retrieval | 27B memory params, beats iso-param iso-FLOP MoE; U-shaped memory/compute allocation law; host-memory prefetch | the allocation law is the argument for memory at our compute corner |
| COUNT, `2610.20456` | 10-14 | precomputed n-gram **counts** on host, weight the LM's own unembeddings; no learned params | 1B LM gains as much as 57% more compute | closest to us; independent support that counts substitute for compute |
| Chorus, `2611.23386` | 11-17 | one shared table, per-layer rescale from hidden state | 1.2B table > Engram/FactorEngram at 9.6B; 87% smaller | sharing across "layers"; we have no layers, we have orders |
| FactorEngram, `2609.35578` | 09-28 | factorized basis dictionary, basis-level gating | 340M and 1B backbones | replaces one hot slot with a sparse code |
| TN-gram, `2606.08347` | 06-06 | CP factors shared across n-gram orders | matches Engram, far fewer params | our four tables are separate; CP over them is the same trick |
| Low-bit N-gram, `2610.31646` | 10-22 | 4-bit tables | 75% memory saved, >99% of val-loss gain kept; DeepSeek-V4.1-Flash 196B Engram params | mechanical, applies to `PairTable` now |
| CP 2-bit, `2610.21810` | 10-15 | Gaussian trellis row code | 203 GB → 51 GB, 41–63% lower KL than RTN | second-order; after 4-bit |
| MoME, `2609.15126` | 09-14 | M memory slots per token + learned gate over the hidden state, **nanochat** backbones | beats bigram/value-embedding at iso-param iso-FLOPs | our hyperbolic tilt, arrived at independently |
| Semantic smoothing, `2605.07994` | 05-08 | KN smoothed toward embedding-near contexts; KL risk `O(min{Δ, d/n})` | reduces WikiText-103 bigram perplexity with Word2Vec/GloVe/GPT-2 | the only count-space *quality* paper in the set; targets the backbone |
| X-GRAM, `2604.21724` | 04-23 | frequency-aware hashing, hybrid/alias mixing | +4.4 pts vs backbone at 0.73B/1.15B | tail compression via hashing |
| infini-gram, `2401.17377` / mini `2506.12229` | 2024/25 | suffix array / FM-index, unbounded n | 5T tokens, 47% next-token accuracy; index 44% of corpus | engine, not quality |
| Cascade, `2610.15254` | 10-11 | GPU out-of-core suffix array | 3.0–8.2× faster than infini-gram pipeline | systems only |

## The finding

Every 2026 gain in this space is a **learned read of a static table**, with a transformer supply-
ing the state. No paper in the set reports a backbone-free count LM at bits/byte under a CPU
budget. The field's verdict is counts-as-complement: COUNT attaches counts to a 1B transformer;
Engram scales memory to 27B params at iso-FLOPs; DeepSeek-V4.1-Flash carries 196B Engram params.
Our convex EM mixture is the backbone-free form of that read, and nothing in the set prices it.

Bounded claim: 185 abstracts, nine queries. Not a proof of absence; a proof that the axis is
unoccupied by the visible literature.

## What transfers, ranked

1. **4-bit counts.** `PairTable` is `keys: Vec<u64>` + `counts: Vec<u32>` = 12 B/slot
   (`src/token_kn.rs:138`). 4-bit count + 2-byte key = 4.5 B/slot = **2.7×**. Threshold at 200M:
   ≤0.005 b/B loss while table bytes halve.
2. **Keyless addressing.** Engram stores no key: the n-gram is hashed to a row. A keyless table is
   a coarsening `f = hash` of the context, so `2026-11-29-coarsening-loss.md` bounds its cost.
   Collision load `live/2^31`: bigram 1.3%, trigram 10.5%, 4-gram 10.8%. Diagnostic, no build:
   pool each context's counts under the proposed hash on the tune half, measure
   `Σ_g M(g)·KL(ν_g⊗p_κ ‖ ν_g⊗p̄_g)`. Admit under 0.01 b/B.
3. **Shared factors across orders** (TN-gram CP, Chorus sharing). Deferred behind 1–2.
4. **Semantic smoothing.** The only count-space quality paper; read in full and get its numbers
   before setting a bar.
5. **Context-gated read** (MoME). Our tilt is the same operator; external support for step 1.

## The column question

| cortical element | our stack | gap |
|---|---|---|
| synaptic memory | the count tables | — |
| thalamic gate (TRN/pulvinar) | EM mixture: one constant weight per bucket | no context gate |
| gamma / phase multiplexing | `src/phase.rs` key | tested as a key, not as a read; weight ≤1e-4 |
| dendritic integration | `Σ w_k p_k` | linear; no product term |
| laminar microcircuit | order-n tables read order-(n−1) | levels never interact except through the mixture |
| column count | 12 experts | cortex: ~1.5×10⁵ macrocolumns |

Engram's U-shaped allocation law is the quantitative form of the intuition: memory-only is a
corner of the optimum, not the optimum, and the optimum trades memory for conditional compute.
We sit at zero conditional compute. The cheapest column-shaped operator we lack is a product of
two reads gated by a count feature — one extra term on step 1's tilt, not a rewrite.

## Consequences for the goal memo

- Add step 0.5: 4-bit counts (mechanical 2.7×) and the keyless coarsening diagnostic.
- Keep step 1 (tilt); MoME now supports it externally.
- Re-target step 2: the bigram is the *weakest* component under the corrected denominator
  (0.134 of 0.543), so warm-starting a low-rank read from bigram PMI optimises the wrong term.
  Measure the trigram's count-weighted effective rank with `examples/count_rank.rs` first.
- 0.9 still has no backbone-free precedent in the visible literature; the only modelled path
  remains the learned read plus a running state.
