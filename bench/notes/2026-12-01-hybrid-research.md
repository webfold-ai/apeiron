# The 20 tok/s hybrid: what the sources say, and the one mechanism with a falsifier

Criterion: **T1** (decode), with **Q1**/C1 as the byte context. Grade: `anchor` for every mapping in
this note; nothing here is measured. The measurement that decides it is
`bench/cpu/2026-12-01-nq8b-20tps.md`.

Scope: a 45-minute read before the first timed run. Each row is a source that was opened, the
mechanism it states in its own words, and why it is or is not a lever here. A paper not opened is
not cited. Local paths are on this host.

## The arithmetic the hybrid has to satisfy

Speculative decoding with per-draft acceptance `a` and `d` drafts per round emits `1 + a·d` ids per
round and costs `1 + c·d` token-equivalents, where `c` is the marginal cost of one extra verified
column as a fraction of a plain step. The speedup is

```text
S = (1 + a·d) / (1 + c·d)
```

- `c = 1` (a column costs a token): `S = 1` for every drafter. Speculation is inert.
- `c = 0` (weights read once, all columns folded in the same pass): `S = 1 + a·d`, the textbook
  bound.
- The measured 8B draft row is 118.14 ms/token against 73.72 ms plain with 48 rounds, 80 proposals,
  80 accepted (`bench/cpu/1795814289-nq8b-pair.md` §1). That is `a = 80/(48·8) = 0.208`, and
  118.14 · 128 / 48 = 315 ms per round against 73.72 ms per plain step, so `c = (315/73.72 − 1)/8 =
  0.409`. `S = (1+1.667)/(1+3.27) = 0.62`, the measured 1.60× loss. **The reader, not the drafter,
  set that number.**

So the target decomposes: `S · base ≥ 20`. At the 1.00-pack base this receipt measures (≈4.5 tok/s
at ctx 0, ≈3.5 at 2k), the hybrid needs `S ≈ 4.4–5.7`; with `c` unchanged at 0.41 that needs
`a ≈ 1.4`, i.e. more than one accepted token per draft — impossible for an exact greedy stream. The
only routes are `c → 0.05` (weight reuse across columns) or a faster base. Both are the reader.

## Sources opened

| source | mechanism in its own terms | lever here |
|---|---|---|
| Leviathan, Kalman, Matias, *Fast Inference from Transformers via Speculative Decoding*, arXiv:2211.17192 (v2 HTML, §2.2–3.3) | draft `γ` tokens, verify in one pass, accept the longest prefix that matches the target's own distribution; walltime gain is `(1−α^{γ+1})/((1−α)(γc+1))` with `c` the draft cost ratio | names `c` explicitly: the gain is bounded by the verification pass being cheaper than `γ` serial steps. Our `c` is 0.41, so the bound is a loss. |
| Fu, Bailis, Stoica, Zhang, *Break the Sequential Dependency … Lookahead Decoding*, arXiv:2402.02057 (§3.1–3.2, App. B) | no draft model: keep a window of `(n, n)`-gram pool entries, verify a batch of columns, grow the pool from verified n-grams | same `c` problem, and its pool is a lookup table over the stream — the same object as `Engine::generate_lookup` |
| Cheng et al., *Conditional Memory via Scalable Lookup* (Engram), arXiv:2601.07372 (abstract, §1) | deterministic n-gram lookup as a separate memory axis; host-memory prefetch; a memory/compute allocation law | the allocation law argues memory is cheap at our compute corner; it does not lower `c` |
| Magnusson, Smith, Koh, *The COUNT*, arXiv:2610.20456 (§2.2–2.3, §4.1) | precomputed n-gram counts on host RAM weight the LM's own unembeddings; no learned parameters; table swapped at inference | the count table is a **scoring** device, not a drafter; it says nothing about acceptance on a greedy 8B stream. Usable only as a drafter proposal source, which is what workstream B measures. |
| `github.com/apoorvumang/prompt-lookup-decoding` (README, `prompt_lookup_decoding.py`) | match the trailing `n` tokens against the prompt/stream, propose the continuation, verify exactly | already implemented as `Engine::generate_lookup`; exact by construction |
| `github.com/hao-ai-lab/LookaheadDecoding` (README, `lookahead/decoding.py`) | Jacobi iteration on a fixed window; pool of n-grams keyed by the last 2 tokens | same `c`; the pool is a hash table over generated tokens |
| `~/llama.cpp` @ `049326a`, `ggml/src/ggml-cpu/arch/x86/repack.cpp:2042` `ggml_gemm_q4_K_8x8_q8_K` | 8 weight rows interleaved × 4 activation rows per pass; the inner loop unpacks a super-block of 8 rows once and folds it against 32 quantised activation values in 16 FP accumulators | **the only mechanism here that lowers `c`**: the carrier decode is paid once per 8×4 tile, not once per column |
| same, `quants.c:2038` `ggml_vec_dot_q4_K_q8_K` | per-row dot with `vpmaddubsw`/`vpmaddwd` on nibble pairs | a dot dial, not a second path |
| `vec.cpp:11` `ggml_vec_dot_f32` | the scalar reference the vector dots are checked against | the oracle shape we already have |
| `~/Workspace/sanguine-ref/Closures/Engineering/FinderRecall.lean` | the LZ match finder is a bounded memory: `R` rows × `G` FIFO lanes; an anchor survives until its own row is handed `G` newer entries | recall/selection for the cold tier, not the decode reader; no T1 lever |
| `~/Workspace/apeiron/bench/cpu/1795814289-nq8b-pair.md` §3 | the NQ reader is 16.3 GB/s against the head's 90.4 GB/s in the same binary, 6.2× above its own byte floor | the reader's decode, not DRAM, is the wall |
| `~/Workspace/apeiron/bench/cpu/1794919269-nq8b-split.md` §"What the numbers say" | 12–14 instructions per 32 sign terms; halving it lands at 5.84 tok/s | the instruction ceiling, before any `c` argument |

## Rejected

| source | why rejected |
|---|---|
| COUNT as a **quality** path (arXiv:2610.20456) | it needs the LM's unembeddings and a fitted mixing weight; that is a `nq_fit`-class campaign, forbidden by the goal, and it does not draft |
| Engram as a **model** change (arXiv:2601.07372) | 27B-parameter memory trained with the model; from-scratch training is forbidden |
| Lookahead's Jacobi window (arXiv:2402.02057) | it trades `c` for more columns; with `c = 0.41` it loses for the same reason prompt lookup does. Revisit only after `c` moves. |
| `FinderRecall` cold tier (`sanguine-ref`) | C1/C2 work, not T1; the goal keeps the cold store out |
| llama.cpp's repacked **layout** verbatim | the pack is 1.00 b/w sign words, not `Q4_K` nibbles; the port is the tile shape and the once-per-tile unpack, not the block struct |

## The chosen mechanism and its falsifier

**Mechanism.** Lower `c` in `matmat_q8act` so one weight read serves every activation column of the
call, in the shape `ggml_gemm_q4_K_8x8_q8_K` uses: a weight tile decoded once into registers, folded
against all `k` columns before the next tile. `AGENTS.md` already declares this the one path
("walks the weight rows once … folds that group against every activation column in the call"); the
measurement question is whether the shipped loop does it or re-decodes per column.

**Falsifier.** Time `verify_round` at `d = 1, 2, 4, 8` on a fixed stream and fit `c` from
`t(d) = t(0)·(1 + c·d)`. If `c ≥ a` at the measured acceptance, the multi-column lever is refuted on
this pack and the honest report is the base rate and the gap; if `c < a`, the hybrid is admitted and
`S = (1+a·d)/(1+c·d)` is the predicted wall, checked against a 3-run measurement.

**Second falsifier.** If the reader's instruction count cannot fall below ~7 per 32 terms at the
measured IPC, the base cannot pass ~6 tok/s on four cores and no drafter closes 20; the receipt then
states the instruction ceiling beside the measured base, per `AGENTS.md` "Ceilings".

## What this note does not cover

No timing, no PPL, no acceptance number. The `c` fit above is arithmetic on a published row from a
different pack (1.178 b/w), not a measurement of the 1.00 pack. The COUNT and Engram mechanisms are
described from their abstracts and method sections, not reproduced.
