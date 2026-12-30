# The n-gram-memory papers against the count fold

Date: 2026-12-04. Status: **reading note, no benchmark ran**. Grade: `anchor` for every claim about
another paper (their reported number, not reproduced here); `tested` references below name the test
that covers our side.

Eight papers were pulled to `~/Workspace/papers/count-ngram/` (PDF and `pdftotext -layout` text). Only
The COUNT ships code for the table path, Apache-2.0, cloned to `count-code/`; Homebrewed SLMs has a
tutorial repo, not cloned. The question is what a native count model needs from them, not what a
797 GB table does on an H200.

## The papers

| Paper | arXiv | Code | The one mechanism worth taking |
|---|---|---|---|
| The COUNT | 2610.20456 | yes | Unembedding rows weighted by n-gram scores, fused into the input; packed top-K table |
| N-Gram Memories at Two Bits (CP) | 2610.21810 | no | 2-bit trellis row codes with a per-row scale, independently decodable |
| GateRQ / Let the Gate Decide | 2610.35985 | no | Precision allocated by the gate that scales a lookup, not by access frequency |
| FactorEngram | 2609.35578 | no | Coefficients over a shared basis dictionary, gated per basis vector |
| TF-Engram | 2607.07388 | no | Train-free phrase memory built offline, SSD-tiered, prefetched across decode |
| HOLA | 2607.02303 | no | Exact bounded KV cache written by surprise, read with decoupled RMSNorm-γ |
| FlexEngram | 2611.37738 | no | Tiered HBM/DRAM/CXL/PCM placement; lookahead scheduling |
| Homebrewed SLMs | 2610.40533 | yes (not cloned) | A 6-gram Kneser–Ney floor as the preregistered baseline for a small model |

## What we already have

| Module | Alphabet | Order | Read | State |
|---|---|---|---|---|
| `src/count_stream.rs` | byte, 65–256 | 3 fixed | interpolated absolute discounting, one `D` per level, derived from count-of-counts | 7 `FreqMap`s, 32 B/entry measured |
| `src/count_fold.rs` | byte | 1..=8 | same read, `u64` context key; optional cell partition with a measured `λ` mixture | 3 maps per live context |
| `src/token_kn.rs` | BPE `u32` | 1..=8 | modified KN, `D1/D2/D3+`, exact packing or rolling mix | 3 maps per live n-gram |

The measured floor is 2.1954 bits/byte streaming at order 5 on Tiny Shakespeare, 5.93 MiB of state,
and 2.1643 against 2.1928 for a 10.77M char GPT on *King John*
(`bench/notes/2026-11-28-count-stream.md`).

## Mechanism by mechanism

| Mechanism | Theirs | Ours | Verdict |
|---|---|---|---|
| Backoff rule | stupid backoff, `log10(count/total)`, `α = 0.4`, **not renormalized** | interpolated absolute discounting, shaved mass returned as backoff weight, distribution sums to one | keep ours. Their scores can stay unnormalized because the backbone trains around them; a standalone read has no such correction |
| Table build | counts → scores → pack, offline, 256 range partitions, external sort | in-memory `FreqMap`, rebuilt per run | **gap**: no persistent table |
| Table format | `COUN` header, per-order section headers, prefix/token/code/mask arrays, 8-bit linear scores, numeric-token order for binary search, SHA-256 manifest; mmapped at read | none | **gap** |
| Candidate set | top-32 stored per history, top-8 read; the head of the distribution where counts are reliable | full alphabet, `O(vocab)` (`distribution()`, `count_fold.rs:400`, `count_stream.rs:328`) | fine at 256 bytes, **blocking at 50k tokens** |
| Score precision | 8-bit log10 per order, linear between the lowest finite score and zero | `i64` counts, 32 B/entry | **gap** at token scale |
| Adaptation | swap the table at inference; interpolate two tables with `λ` at lookup | fold the stream, predict-then-update, no rebuild | complementary, not competing: theirs is a document-level prior, ours is within-document |
| Neural interface | `f_t = (1/J) Σ_j Σ_k S(w_k|h_j) B[w_k]`, `B` = unembedding, added to `e_t`, then `√d·LayerNorm` | none; the read is the output | optional, and the only reason to own a backbone |
| Throughput | compiled host lookup, prefetch, fused gather: 93.1–97.8% of training, 95.9–96.7% of decode retained | single-threaded, cache-resident | different regime; nothing to port |

## The reader, from the code

`count_table.py` (536 lines) is specific enough to port, and three choices in it are not obvious
from the paper:

- **`K` is a runtime dial.** The file stores 32 rows; the reader takes `K <= 32` and keeps the
  highest-scoring candidates. Score calibration therefore matters for truncation, not only for
  ranking.
- **A missing order is a zero row, not a renormalization.** Slots are token 0 with score `-inf`;
  `exp(-inf) = 0`, and the mean over `J` orders still divides by `J`. A shorter context is diluted
  by the orders it lacks.
- **The scores weight the unembedding rows, and the gradient reaches the head.** `vectors * exp(score)`
  summed over `K`, averaged over `J`, added to the token embedding, then `LayerNorm × √d`. The count
  table trains the output head through this path, which is why an unnormalized backoff score is
  acceptable there and would not be in a standalone read.

Two more facts a port needs: the reader binary-searches big-endian key bytes per order, so rows are
sorted by numeric token order; and table mixing takes a per-context Python path that scores each
exact history in both tables before order selection, which is the slow path and the one that buys
inference-time domain adaptation.

## What compact storage costs

Three numbers from the memory papers bound what compact storage can do. CP's 2-bit code lowers output
KL by 41–63% against 2-bit round-to-nearest and takes a 203 GB table to 51 GB. GateRQ's 1-bit
residual ladder cuts GPU table memory 7.8× for 11–31% more vLLM throughput, at −1 PopQA point at
1.50 bits per lookup and −0.2 at 2.10. Neither is a free lunch; both are the price of a table that
does not fit.

GateRQ's finding is the one that contradicts an intuition we might carry: refining lookups by access
frequency is **worse than refining them at random**, because the gate that scales a row is small for
frequent n-grams and large for the rare ones where the error is paid. Our fold has no gate, but it
has the same asymmetry in the count table: the mass a rare context carries on the novel-trigram
stratum is where the bits should go, not the frequent contexts that already predict well.

## What blocks a native Count model

1. **No persistent table.** Every run rebuilds. A model needs a file: header, manifest, checksum, a
   reader that maps it. COUNT's format is a working template, not a dependency.
2. **No candidate set.** `distribution()` at BPE scale is one lookup per vocabulary entry per token.
   The fold is only affordable at byte scale until a top-K row exists. `TokenKn` has `read_view`,
   not a row.
3. **Uniform precision.** 32 B/entry is right for a 5.9 MiB byte table and wrong for a token table.
   CP and GateRQ are the two published answers.

## Order of work

1. **Packed table, byte fold first.** Write `CountFold` to COUNT's shape: 64-byte header, per-order
   sections, 8-bit scores, binary search on numeric order. Falsifier: the packed table scores
   bit-identically to the in-memory fold on the same val file; a difference above 0.001 bits/byte
   means the score calibration or the row ordering is wrong.
2. **Top-K rows for `TokenKn`.** Store K continuations per context and read K. Falsifier: on our val
   split, K = 8 must stay within 0.05 bits/byte of the full-vocabulary read; if it does not, the
   candidate set is the model, and the fold needs a wider K before any precision work. The ordering
   was measured first (`2026-12-04-count-pack.md`): gain over count is +0.0016–0.0045 b/B at a
   matched pair budget, so the row cap, not the ordering, is the next capacity lever.
3. **2-bit codes on the token table only.** CP's trellis with a per-row scale. Falsifier: bits/byte
   at 2 bits must beat 8-bit-round-to-nearest by the margin CP reports (41–63% KL), or the trellis is
   not worth the decoder.
4. **Allocate precision by stratum, not frequency.** Test on the 1,553 unseen trigrams, not on the
   average. This is GateRQ's mechanism translated to a model with no gate; it is a hypothesis until
   the stratum moves.
5. **Fusion only if a backbone is wanted.** COUNT's `f_t` is the cheapest published way to give the
   fold transfer, and it adds no learned parameters. It is not on the path to a standalone model,
   and nothing above depends on it.

## What this does not establish

No number here is reproduced. The 57% compute equivalence, the KL reductions, the throughput
retention and the PopQA deltas are the authors' measurements on their hardware and corpora. Our
2.1954 / 2.1643 rows are the existing `measured` note, not a new run. The comparison is of
mechanisms and formats, which is what a port decision needs; it is not evidence that any borrowed
mechanism improves our bits/byte.
