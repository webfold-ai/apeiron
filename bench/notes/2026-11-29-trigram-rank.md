# Trigram rank at 200M: energy@128 = 0.799 over the head, gate passed

Step 0.6 of the goal. Instrument: `examples/count_rank.rs`, extended to `--order N` (context =
the previous `order−1` tokens, packed into a `u64`) and `--contexts K` (keep the `K` contexts with
the largest total count; the spectrum is over that head block, and the mass it covers is printed).

Command:

```sh
count_rank --fit ~/data/tok/train800.tok --order 2 --rank 128 --power 4 --weight count
count_rank --fit ~/data/tok/train800.tok --order 3 --rank 128 --power 4 --weight count --contexts 200000
```

## Sanity: order 2 reproduces the recorded number

| statistic | recorded (bigram note) | this run |
|---|---:|---:|
| energy@128, count-weighted | 0.866 | **0.8655** |

The instrument is unchanged in what it measures; the rewrite only generalises the context key.

## Order 3 (200M tokens, 199.1M pairs, top 200k of the 2-token contexts)

`coverage 0.7106` — the head block holds 71.1% of the 199.1M pairs.

| k | energy@k |
|---:|---:|
| 1 | 0.134 |
| 2 | 0.224 |
| 4 | 0.316 |
| 8 | 0.443 |
| 16 | 0.569 |
| 32 | 0.668 |
| 64 | 0.741 |
| **128** | **0.799** |

erank amplitude 102.1, energy 38.2, captured 0.8031, tail 0.1969 of the count-weighted interaction.

## Verdict against the stated gate

The goal's gate is `energy@128 ≥ 0.60 → the read targets order 3`. **0.7990 passes.** The read of
step 2 keeps the trigram term; the bigram-only branch is not taken.

The program's own 0.90 line printed `DEAD`; that line is the original *bigram* bar, not the order-3
gate. Both numbers are printed so the two bars cannot be confused again.

## What this does and does not establish

- **Does**: a 128-dimensional shared read can carry 80% of the trigram's count-weighted
  context→token interaction on the 71% of pairs in the head. Rank 128 is not obviously too small.
- **Does not**: measure the tail. The 200k head contexts are the ones with the most observations,
  so this is the most favourable subset; the remaining 29% of pairs are unmeasured and a rank-128
  read there would capture less.
- **Does not** compare orders on the right scale. Count-weighted interaction energy is 4.77e9 for
  the bigram against 1.68e9 for the trigram, so the bigram's absolute interaction is the larger
  object even though its share of the reduction is smaller. The read must not *drop* the bigram;
  the gate only says the trigram is admissible at rank 128.
- The block is count-weighted, so the spectrum prices each cell by how often it is read. The
  unweighted spectrum on the same block is not reported here.

## Next

Step 0.5's table measurement and step 0's ablation are in flight. Step 2's encoder should carry
both lags 1 and 2 (the `Σ_{l≤16} γ_l ⊙ R(lω) e_{t−l}` term already does), with the trigram term
admissible at 128 dimensions.
