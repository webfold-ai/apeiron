# The count fold: 2.16 bits/byte on a new play, level with a 10.77M GPT

Date: 2026-11-28. Status: **surviving unit; the fold is the better online model, the GPT is the
better frozen model**. Grade: `measured` for every table here (`bench/notes/2026-11-28-kn-order.py`,
`…-kn-bridge.py`, `…-gpt-anchor.py` and their `.out` logs); the Rust body is `tested` by
`cargo test --locked --lib count_stream` (9 unit tests) and `cargo test --locked --test count_stream`
(6 contract tests) on the OVH box. No Lean kernel check ran on this host, so `KneserNey`,
`MirasCountLM` and `CountLMFloor` are `anchor`, not `proved`.

## What was tried

The `A = I` transition of the stream fold: state is a map from context to counts, and one observation
adds one to its tally. Addition commutes, so the fold is order-free; the update is exact, with no
gradient, momentum or decay (`Substrate.Algebra.Neural.MirasCountLM.hebb`/`hebb_comm`, anchor).

The read is interpolated absolute discounting (Kneser–Ney) at every order up to `n`:

```text
p1(c)   = (c1(c) + a) / (N1 + a·V)
pj(c|h) = max(cj(h,c) − Dj, 0)/Nj(h) + (Dj·N1plusj(h)/Nj(h))·p(j−1)(c|h')
```

The backoff weight is the shaved mass, so each level is a proper distribution
(`KneserNey.kn_normalizes`, anchor). `Dj = n1/(n1 + 2·n2)` is derived from that order's count table
after the fit, never tuned on the held-out split.

Protocol: 81 % fit, 9 % calibration folded **unscored**, 10 % test scored. Every byte is predicted
before it is folded. The frozen arm is the same code with the test-time update removed; both arms
start from 90 % of the corpus.

| corpus | bytes | sha256 | V |
|---|---:|---|---:|
| Tiny Shakespeare (`karpathy/char-rnn` `input.txt`) | 1,115,394 | `86c4e6aa…65ed` | 65 |
| King John, held out (`2026-11-28-kingjohn.py`) | 119,667 | `f08099d3…acd2fa` | 65 |

**Why order and not repetition.** An exact fold is deterministic: running it 100 times gives the same
counts and the same 2.8314 at order 3. The compute budget can buy *order and state*, so it was spent
there.

## The order sweep

Bits/byte on the 10 % test split, all positions; the unseen column is the 1,553 positions whose
trigram was absent from the frozen table. State is fit+calibration, 32 B/entry.

| order | frozen | streaming | frozen unseen | stream unseen | entries | state | build+score |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2.9718 | 2.8314 | 12.1383 | 5.4839 | 12,609 | 0.38 MiB | — |
| 4 | 2.5941 | **2.3649** | 14.9115 | 4.4577 | 63,671 | 1.94 MiB | 6.6 s (3+4) |
| 5 | **2.4657** | **2.1954** | 16.3483 | 4.4023 | 194,440 | 5.93 MiB | **8.7 s** (3–5) |
| 6 | 2.5242 | 2.2270 | 17.1404 | 4.5841 | 488,005 | 14.89 MiB | 13.2 s (3–6) |
| 7 | 2.6295 | 2.3204 | 17.4800 | 4.7393 | 901,625 | 27.51 MiB | 19.0 s (3–7) |

The wall is the whole script run that built orders 2..n and scored both arms, not one order alone.

Order 6 regresses: the 6-gram table is sparse (most counts 1), its derived discount is 0.6486, and
it shaves more than the extra context is worth. The optimum at 1.1 MB is order 5.

The target in the request was 2.5 bits/byte. Order 4 streaming reaches 2.3649, order 5 reaches
2.1954, and even the order-5 **frozen** table reaches 2.4657 with no test-time update. Order 3
reproduces the original probe exactly (2.9718 / 2.8314), so the order-k script and the order-3
probe agree on the control.

AGY's independent probe (`kn_stream.py`, log `kn_stream.out` in its scratch directory) reproduces the
4-gram and 5-gram rows to four decimals and extends the chain: order 9 online 2.4924, order 13
2.6079, order 17 2.9119. (AGY labels an arm by its context bytes, so its `KN8` is order 9 here.) The
fixed chain is past its optimum at order 5.

## Longer context: order 12 and order 32

A fixed chain spends budget on every intermediate order, and those orders are sparse past five
bytes. The two-tier read keeps the order-5 model as the base and adds one long level:

```text
p_high(c|h) = max(c_high(h,c) − D, 0)/N_high(h) + (D·T_high(h)/N_high(h)) · p5(c)
```

so the long context is used only when it is present, and the read stays a proper distribution.

| read | frozen | streaming | frozen unseen | stream unseen | state | wall |
|---|---:|---:|---:|---:|---:|---:|
| order 5 | 2.4657 | 2.1954 | 16.3483 | 4.4023 | 5.93 MiB | 8.7 s |
| order 5 + order 12 (11 B) | **2.4525** | **2.1765** | 16.3525 | 4.3802 | 36.50 MiB | 13.1 s |
| order 5 + order 32 (31 B) | 2.4658 | 2.1953 | 16.3483 | 4.4021 | 36.50 MiB | 29 s (both) |

The order-12 level gains 0.0132 frozen and 0.0189 streaming over order 5. The order-32 level is
**within 0.0001 of order 5** (2.4658 / 2.1953): at 31 bytes almost every context is unique, the
level's discount is clipped at 0.9, and its backoff mass restores the order-5 read. Long exact
contexts are exhausted at 11 bytes on this corpus.

The block-shuffle control for the order-12 read: contiguous 2.4525 → 2.1765 (gain −0.2760); shuffled
2.3408 → 2.3332 (gain −0.0076, 2.8 % retained). The long level's test-time gain is local too.

## The gain is local; the frozen table is not

| split | frozen | streaming | gain |
|---|---:|---:|---:|
| contiguous, order 5 | 2.4657 | 2.1954 | **−0.2703** |
| seeded 64-byte block shuffle, order 5 | 2.3569 | 2.3504 | **−0.0065** |
| contiguous, order 5 + order 12 | 2.4525 | 2.1765 | **−0.2760** |
| seeded 64-byte block shuffle, order 5 + order 12 | 2.3408 | 2.3332 | **−0.0076** |

The falsifier fixed before the run: if the shuffled streaming gain falls below half the contiguous
gain, the advantage is a contiguity artifact. It falls to 2.4–2.8 % of it.

Two distinct claims have to be kept apart, and AGY is right about this:

- **Within-document adaptation.** Folding a prefix improves the rest of the same stream. That is what
  in-context learning and induction heads do; a compressor reuses document-local statistics. It is
  real, and it is what the −0.27 measures.
- **Transfer.** Does something learned at test time help on *different, non-identical* contexts?
  Counts cannot do this by construction: the fold only adds the exact context. This is the open
  half, and the block shuffle is its control.

The shuffle also improves the **frozen** table (2.4657 → 2.3569, and 2.4525 → 2.3408) because the
90 % fit then covers blocks from the whole corpus rather than only its first 81 %. That is a
distribution effect, not adaptation, and it is the cleaner generalisation number: the table predicts
held-out blocks at 2.34–2.36 bits with no exposure to them.

The extrapolation gap is explicit: at order 5, the 1,553 unseen trigrams cost 4.40 bits streaming
against 2.16 on seen trigrams; on the held-out code file (AGY's probe) unseen trigrams cost 10.59
against 1.18. More context length does not move that column.

## The 10.77M GPT on the same unseen bytes

The earlier version of this note used about 2.12 bits/char as a pointer to nanoGPT. It is now
measured. The checkpoint is `sosier/nanoGPT-shakespeare-char-weights-not-tied` on Hugging Face:
6 layers, 384 dim, 6 heads, block 256, untied head, 10,770,048 parameters (10.77M),
43,084,240 bytes (41.09 MiB) f32, sha256
`66184261d111ec32e4c0fccba1385fcf114a44355aac735b8c4907beff510daa`. The author publishes
per-token training counts; they sum to 1,003,854 and match the first 1,003,854 bytes of this corpus
exactly, so the checkpoint's 90/10 split is this 90/10 split and all 111,540 test bytes are unseen by
gradient descent.

There is no torch on the host, so the forward pass is NumPy (`bench/notes/2026-11-28-gpt-anchor.py`)
following the checkpoint's `model.py`: LayerNorm with weight only and eps 1e-5, causal
self-attention, exact GELU, untied head. Every test byte is scored once with 128–255 bytes of true
preceding context (256-byte window, stride 129). The port scores **2.1051 bits/B**. The canonical
nanoGPT `shakespeare_char` run reports val loss 1.4697 nats, 2.1205 bits (pointer to the nanoGPT
README, not re-run here); the 0.015 difference is the cross-block context this scan gives every byte.

| arm | overall | seen trigram | unseen trigram (1,553) |
|---|---:|---:|---:|
| GPT, 10.77M params, frozen | **2.1051** | **2.0016** | 9.4351 |
| count fold, order 5, frozen | 2.4657 | 2.2697 | 16.3483 |
| count fold, order 5, streaming | 2.1954 | 2.1643 | **4.4023** |

Paired per byte, 64-byte moving-block bootstrap (2,000 resamples), GPT minus count:

| comparison | overall | seen | unseen |
|---|---:|---:|---:|
| GPT − frozen | −0.3607 [−0.3718, −0.3495] | −0.2681 | −6.9132 [−7.2642, −6.5470] |
| GPT − streaming | −0.0903 [−0.1098, −0.0704] | −0.1627 | +5.0328 [+3.1166, +6.6893] |

The GPT wins 81.8 % of the frozen model's unseen-trigram positions and loses 79.1 % of them to the
streaming fold. The decomposition is exact: on the 98.6 % seen stratum the GPT is better by 0.163
bits and wins 61.4 % of the positions; the streaming fold's 5.03-bit win on the 1.4 % novel stratum
turns the frozen table's 6.91-bit loss there into a win and cuts the average lead from 0.361 to
0.090.

This splits the unseen-context worry in two. A **frozen** table does collapse on novel contexts
(16.35 bits); the GPT is the stronger zero-shot model and beats it by 0.36 bits overall. A
**streaming** table does not collapse (4.40); it beats the GPT on exactly those novel positions,
because predict-then-fold learns the context on its first occurrence. The GPT's remaining edge is
broad but small: 0.09 bits overall.

## King John: a play outside the corpus

The tail is unseen but from the same distribution. The stronger test is a document the GPT never saw
at all: *King John*, absent from Tiny Shakespeare, extracted from Open Source Shakespeare
(`bench/notes/2026-11-28-kingjohn.py`), mapped onto the 65-byte alphabet, 119,667 bytes, sha256
`f08099d3ebd37f0fa51f1979183e2a4a2548e34197b2f1c0c3b25c30bdacd2fa`. Both arms score the same
119,539 positions, from byte 128.

| arm | overall | seen trigram | unseen trigram (1,214) |
|---|---:|---:|---:|
| GPT, 10.77M, frozen | 2.1928 | 2.1121 | 10.0555 |
| count fold, order 5, frozen | 2.5117 | 2.3774 | 15.6031 |
| count fold, order 5, streaming | **2.1643** | 2.1284 | **5.6549** |
| xz -9e, conditional on the 90 % prefix | 2.5027 | — | — |

| comparison | overall | seen | unseen |
|---|---:|---:|---:|
| GPT − frozen | −0.3190 [−0.3293, −0.3085] | −0.2653 | −5.5477 [−6.4167, −4.2456] |
| GPT − streaming | +0.0285 [+0.0025, +0.0534] | −0.0163 [−0.0380, +0.0038] | +4.4005 [+2.8368, +5.9702] |

The GPT transfers: 2.1928 on a new play is 0.088 above its in-domain 2.1051, and it beats the frozen
table by 0.319 bits and conditional xz by 0.310. But the streaming fold, starting with nothing in
this document, ends 0.0285 bits *ahead* of the GPT overall and 4.40 bits ahead on the novel-trigram
stratum. On seen contexts the GPT is 0.016 bits ahead and the interval includes zero.

This is one document; the bootstrap is over bytes, not plays. It says the online fold is competitive
with a frozen 10.77M GPT on a 120 KB new document. It does not say the fold wins on average over
plays.

## Attention and the compression bar

A NumPy char transformer (`bench/notes/2026-11-28-attn.py`): pre-LN, `D=64`, `H=4`, `L=2`, `T=64`,
`F=256`, 112,577 parameters (0.43 MiB f32), Adam `3e-4` with warmup and cosine, batch 32×64, 4,000
steps on the same 90 % prefix. The gradient check passes at 0.0161 relative error before training.
Held-out bits/byte is scored on offsets 1..63 of each 64-byte chunk; the count rows are over all
positions (the order-3 matched-grid value differs by 0.0005, 2.8309 vs 2.8314).

| arm | bits/byte | state | context | wall |
|---|---:|---:|---:|---:|
| count fold, order 3, streaming | 2.8309 | 0.38 MiB | 2 B | — |
| count fold, order 4, streaming | 2.3649 | 1.94 MiB | 3 B | 6.6 s build+score |
| **count fold, order 5, streaming** | **2.1954** | 5.93 MiB | 4 B | **8.7 s build+score** |
| count fold, order 5 + order 12, streaming | **2.1765** | 36.50 MiB | 11 B | 13.1 s build+score |
| count fold, order 5 + order 32, streaming | 2.1953 | 36.50 MiB | 31 B | 29 s build+score (both) |
| count fold, order 5, frozen | 2.4657 | 5.93 MiB | 4 B | 8.7 s build+score |
| GPT 10.77M, frozen, held-out tail | 2.1051 | 43.08 MB f32 | 255 B | 244 s score (NumPy, 2 threads) |
| GPT 10.77M, frozen, King John | 2.1928 | 43.08 MB f32 | 255 B | 253 s score |
| xz -9e, conditional on the training text | 2.5183 | — | — | — |
| char transformer | 2.5913 | 0.43 MiB | 63 B within chunk | 749 s fit |

The count arm is **86× cheaper to fit and score** at order 5 (8.7 s against 749 s of training for the
112k arm), **113×** at order 4 (6.6 s), and **57×** at order 5 + order 12 (13.1 s). It reads one pass
of 1.115 MB; the 112k transformer reads about 8.19 MB, roughly eight passes. The 112k arm wins only
against the order-3 fold (by 0.24 bits); from order 4 it loses on bits and compute, and at order 5 it
loses by 0.40 bits
with a **4-byte** context against 63 bytes.

The real bar is the 10.77M GPT, and it is measured: 2.1051 on the tail, 0.090 ahead of the order-5
stream; 2.1928 on King John, 0.0285 behind it. The GPT has 95.7× the parameters and 6.9× the f32
state (41.09 MiB against 5.93 MiB). Scoring the 111,540 tail bytes took 244 s in this NumPy port on
two threads, 2.19 ms/byte; the order-5 read and update is 0.97 s for the same bytes, 8.7 µs/byte,
about 250× faster. The constants depend on the implementation; the scaling does not: the count read
is seven table reads per byte, the GPT is six layers of 256-token attention. The GPT's
training wall is not reproduced on this host.

So the scale statement is sharper than the earlier pointer. A 5.93 MiB exact count table, built and
scored in 8.7 s, is within 0.09 bits of a 43 MB, 10.77M-parameter transformer on held-out English and
0.03 bits ahead on a new play. It is behind the GPT zero-shot (0.36 bits on the tail, 0.32 on the play)
and ahead of it on contexts after their first occurrence. Neither model dominates.

The other bar is compression. On Shakespeare, order 5 beats conditional `xz -9e` (2.1954 against
2.5183) and the frozen table beats it too (2.4657). On King John the order is xz 2.5027, frozen
2.5117, GPT 2.1928, streaming fold 2.1643. On code the ordering reverses: AGY measures KN8 online at
0.8179 on `ApeironWord.lean` against xz 0.5912, and 1.1965 against 1.0226 on the held-out
`src/engine/attn.rs`. English rewards local counts; code rewards long verbatim copies, which a fixed
order cannot follow. The best context is corpus-dependent: 4 bytes on Shakespeare, 8 bytes on code.

## What is ruled out

- **Low-rank bilinear interaction.** The centered trigram conditional has effective rank 43.28
  (energy 17.62) and the double-centered interaction 58.90 (energy 20.12). The interaction's
  count-weighted SVD captures 59.6 / 93.4 / 98.6 % of the energy at ranks 2 / 32 / 64 on ApeironWord
  (73.5 / 97.3 / 100.0 % on Shakespeare), yet the additive-plus-rank read loses to the trigram table:
  ApeironWord 3.1114 bits at rank 32 and 2.5064 at rank 64 (676 KiB) versus the table's 2.4075;
  Shakespeare rank-64 2.9481 (316 KiB) versus 2.9514, a tie. The energy is in the head, the bits are
  in the tail. The probe is `bench/notes/2026-11-28-matrix-probe.py`, its logs
  `…-matrix-probe-{apeiron,shakespeare}.out`.
- **The free channel mixture.** `C+` and `C−` are the same rational read at `q = ±1`
  (`bench/notes/2026-11-28-channel-mix-dead-end.md`), and both lose to the plain bigram.
- **The signed direction as a low-rank rescue.** 79.5 % of the trigram gain is multiplicative, but the
  interaction is high-rank and concentrated in rare contexts; it diagnoses the failure, it does not
  fix it.
- **A fixed high-order chain as the long-range lever.** Past order 5 the chain degrades (2.23 at
  order 6, 2.32 at order 7, 2.49 at order 9, 2.61 at order 13, 2.91 at order 17), and an order-32
  level on top of order 5 adds 0.0001 bits. The long-range lever is a copy/match model, not a higher
  count order.

## What remains

The three paths AGY set out, each with the bar fixed before the run:

1. **Counts plus a match model, mixed by a small solved mixer.** A rolling-hash longest-match
   predictor (an induction head in linear time) plus the count streams, combined by the committed
   `Gram` over about 16 expert outputs, where low rank holds by construction. Falsifier: beat the
   better of the streaming count and the 10.77M GPT on each corpus — 2.1051 on the Shakespeare tail
   (GPT), 2.1643 on King John (count), 0.5912 on `ApeironWord.lean` (xz), 1.0226 on the held-out
   `attn.rs` (xz).
2. **Class keys for unseen contexts.** Group contexts by the directed PMI SVD, keeping the signed and
   directional parts a symmetric fold throws away, and add class-sequence streams as extra experts.
   Falsifier: unseen-trigram cost drops by at least 1 b/B (5.65 → 4.65 on King John, 4.40 → 3.40 on
   the tail) with seen contexts no worse, and the gain survives the block shuffle. The GPT's 10.06 on
   King John's novel trigrams is the zero-shot target for this path.
3. **A chunk-and-pass ladder.** Each level counts over lossless chunks minted from the level below
   (`SangAdapt.discover`), about 4–6 chunks of context per level. Falsifier: at equal state, beats
   16 bytes of byte context (1.2637 on the held-out code file).

The low-rank signed read stays parked: rank 2 is refuted by the spectrum, rank 32/64 by the matrix
probe.

## What this does not cover

- No Lean kernel check for the read; the normalization argument is an anchor to
  `KneserNey.kn_normalizes`, and no theorem refines the Rust body.
- The order-5 and bridge results are a Python reference on 1.1 MB. The Rust `CountStream` is fixed at
  order 3; the higher-order Rust path is not built, so no Rust wall is claimed.
- The 10.77M GPT is a published checkpoint scored through a NumPy port; its training run and wall are
  not reproduced here. It is frozen: no fine-tuning and no adaptation beyond its 256-byte window.
  The port is checked against the canonical 2.1205-bit nanoGPT result (a pointer, not a re-run); the
  checkpoint's own training log is not reproduced.
- The GPT-vs-count intervals bootstrap bytes within one document. They do not sample plays or
  corpora; King John is one document, so the 0.03-bit lead there is a paired byte result, not a
  population estimate.
- King John is normalized to the corpus alphabet (curly quotes, em dash, brackets and scene headings
  removed); the extractor and its sha256 pin the text.
- Byte-level only; the 4-byte context at order 5 is not a word-level 5-gram. No BPE, no discourse.
- The `FreqMap` carrier's `2^-64` non-member false-positive rate is not exercised: every key here is
  a byte n-gram, all inserted. The carrier's refinement to the canonical table is open.

## Reproduce

```sh
# corpora
curl -L -o /tmp/opencode/tinyshakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python3 bench/notes/2026-11-28-kingjohn.py --out /tmp/opencode/kingjohn.txt

# count streams
python3 bench/notes/2026-11-28-count-stream.py /tmp/opencode/tinyshakespeare.txt
python3 bench/notes/2026-11-28-count-stream.py /tmp/opencode/tinyshakespeare.txt --shuffle-blocks
python3 bench/notes/2026-11-28-kn-order.py /tmp/opencode/tinyshakespeare.txt 4 --orders 3,4
python3 bench/notes/2026-11-28-kn-order.py /tmp/opencode/tinyshakespeare.txt 7 --orders 3,4,5,6,7
python3 bench/notes/2026-11-28-kn-order.py /tmp/opencode/tinyshakespeare.txt 5 --orders 5 --shuffle-blocks
python3 bench/notes/2026-11-28-kn-bridge.py /tmp/opencode/tinyshakespeare.txt --high 12
python3 bench/notes/2026-11-28-kn-bridge.py /tmp/opencode/tinyshakespeare.txt --high 12 --shuffle-blocks

# 10.77M GPT anchor: fetch, pin and score (NumPy, no torch)
mkdir -p /tmp/opencode/gpt-anchor
curl -L -o /tmp/opencode/gpt-anchor/model.safetensors \
  https://huggingface.co/sosier/nanoGPT-shakespeare-char-weights-not-tied/resolve/main/model.safetensors
sha256sum /tmp/opencode/gpt-anchor/model.safetensors   # 66184261…510daa
python3 bench/notes/2026-11-28-gpt-anchor.py tail
python3 bench/notes/2026-11-28-gpt-anchor.py count-tail
python3 bench/notes/2026-11-28-gpt-anchor.py play
python3 bench/notes/2026-11-28-gpt-anchor.py count-play
python3 bench/notes/2026-11-28-gpt-anchor.py compare

python3 bench/notes/2026-11-28-attn.py /tmp/opencode/tinyshakespeare.txt 4000
```

The logs are `bench/notes/2026-11-28-kn-order-*.out`, `…-kn-bridge12-*.out`,
`…-count-stream-*.out`, `…-attn-shakespeare.out` and `…-gpt-anchor-*.out`. The Python walls are the
reference implementation's; `cargo run --release --example count_stream -- proof/ApeironWord.lean` is
the Rust harness at order 3 and prints its own walls under `agent-guard`. On the box it reads
**2.2092 bits/byte** on the last 10 % of `ApeironWord.lean` (593,027 scored bytes, 103-symbol
alphabet).

## ClimbMix

The corpus-transfer run is `2026-11-28-climbmix.md`: the order-`k` fold (`src/count_fold.rs`,
which reproduces this note's order-3 stream bit-for-bit), fitted on 4.79 GB of ClimbMix and scored
on a disjoint 16 MB shard. It is the measurement of the web-text claim these Shakespeare rows
cannot make, and it carries the published transformer references on the same corpus. The fixed bar
is `TARGET-climbmix.md`.

