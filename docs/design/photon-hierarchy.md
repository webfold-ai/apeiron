# PHOTON's lesson for apeiron: a hierarchy of chunks, composed in parallel

Design note, 8 December 2026. State: a plan with one piece landed (the MoE prefill of several
rows); the DeltaNet composition law is the first primitive to make here. Nothing in this note is
a measurement of ours unless it says so.

## The source

- Fujitsu, "Fujitsu accelerates transformer-based LLMs up to 10x with new AI architecture and
  model conversion technology", 4 December 2026. Its page answers a bot checkpoint to a script;
  this note reads it through ZDNet Japan (4 December 2026) and MediaDogs
  (5 December 2026). The architecture: "Fujitsu Kozuchi Parallel Hierarchical Operation for
  Top-down Networks" (Kozuchi PHOTON).
- The paper: "PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient
  Language Generation", arXiv 2512.20687, ACL 2026 (read in its HTML form on 8 December 2026).

## What PHOTON is, from the paper

- Levels `l` with a chunk length `C_l`: level `l` holds `M_l` contiguous chunks, each of `C_l`
  units of level `l - 1`.
- A bottom-up encoder: a chunker maps the chunk's level-`(l-1)` representations to one chunk
  representation; a causal Transformer, the context encoder, contextualizes the chunk
  representations of the level.
- A top-down decoder: a converter expands a level-`l` representation into `R_l` conditioning
  vectors; a local autoregressive decoder reconstructs the level-`(l-1)` rows of the chunk,
  attending to the `R_l` vectors and the preceding rows of the same chunk only. The longest
  attention in a chunk is `R_l + C_l - 1`, independent of the sequence length.
- Inference: one hierarchical prefill builds the states of every level; generation advances at
  the coarse levels while the rows of a chunk are produced locally, chunks in parallel.
- Training: next-token prediction, with two auxiliary objectives that make the levels one state:
  the encoder's chunk summaries are aligned with the decoder's reconstructions at each level
  (recursive consistency), and each chunk representation is made predictable from its prefix
  (next-context prediction).

What is claimed there, not measured by us: Fujitsu converts two open-weight Transformer models
into PHOTON at equal accuracy and reports 11.4 and 9.3 times the inference throughput on documents
of about a million tokens (one PRIMERGY node, four of eight B300 GPUs, input to output 15 to 1,
a KV-cache hit rate of 90 percent, concurrent requests: throughput, not the latency of one
answer); its from-scratch 35B-A3B PHOTON model scores 56.5 against Gemma 4 26B A4B's 37.6 on
the geometric mean of 26 benchmarks; the paper reports up to a thousand times the throughput per
unit of memory against a Transformer.

## The lesson for this stack

1. **The unit of work is the chunk, not the token.** Our Qwen4 prefill ran its MoE quarter per
   row, so every token fetched its experts of every layer. Since 8 December 2026 the prefill
   obtains each of a layer's experts once for all rows of a super-chunk
   (`SERVEFOLD_PREFILL_ROWS`, omnigenous `peewee/moe-chunk-prefill`): by arithmetic 16 times
   less drive traffic a token at 512 rows. Not measured yet.
2. **The gated DeltaNet layers are already a bottom-up compressor.** The recurrent state after a
   chunk is that chunk's summary, and the transition is affine in the entry state: the state
   after a chunk is `a · S_in + b`, with `a` the chunk's exit decay and `b` its exit state from
   the zero entry state, both from `delta_head_chunk`. Two chunks compose as
   `(a₂, b₂) ∘ (a₁, b₁) = (a₂ a₁, a₂ b₁ + b₂)`, the monoid of the spinor scan in the research
   tree. So the chunks of a sequence can be computed in parallel from the zero state and
   composed by a prefix scan of depth `log M`: the parallel half of PHOTON, on a kernel we
   already extract and prove.
3. **The readout of a row needs one correction.** For a row `t` of a chunk with `D_t` the
   product of the decays up to it and `B_t` its state from the zero entry state,
   `readout_t = q_t · B_t + (q_t · D_t) · S_in`: the first term is computed inside the chunk, the
   second is one vector against the chunk's entry state, after the scan.
4. **Attention is the part that is a model change.** PHOTON bounds attention to the chunk and
   the conditioning vectors; Qwen4's ten attention layers select 2048 tokens through their
   indexer. Making cross-chunk context a coarse stream of chunk summaries is the conversion
   Fujitsu trains for; it is a research item (webfold-research), not a serving change.
5. **The KV of the coarse stream belongs in the cold tier.** With the DeltaNet layers carrying
   the long range, the KV of the attention layers is the only growing state; `SsdKvTier` is its
   store.

## The crack, from apeiron

Three pure functions beside `delta_head_chunk` in `src/engine/mixer.rs`, integer Q32.32 like it:

- `delta_chunk_pair`: for a chunk, `(a, b)`, the exit decay and the exit state from the zero
  entry state.
- `delta_chunk_compose`: `(a₂, b₂) ∘ (a₁, b₁)`.
- `delta_readout_correct`: the second term of the readout for a row, against a given entry
  state.

The laws, on the extracted bodies, in Lean beside `MixerChunk.lean`:

- `compose` is associative with the identity `(1, 0)`.
- Two chunks in sequence: the state after `compose(pair(c₂), pair(c₁))` is the per-step
  oracle's state after `c₁ ; c₂`, within the bound `B(C₁ + C₂)` least significant bits that
  `MixerChunk.lean` already states for one chunk. This is the "chunk laws for two steps or
  more" that is open today.
- The readout of a row of the second chunk through the corrected form equals the oracle's.

The consumer: a parallel prefill of the thirty DeltaNet layers over `M` chunks, the scan, the
corrected readouts. Brief: `handoff/brief-chunkskan.md` in the Home Chat.
