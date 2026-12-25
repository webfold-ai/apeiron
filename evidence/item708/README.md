# Item 708 - the Q5_K batch-tiled DP4A GEMM (the as-stored fold over the 5-bit face)

Operately: `orca-item-708-the-8GDIsybudilKKFjeSGUYN` (Orca item 708). Branch
`yokoszn/item708-q5k-batch` off the `v0.5.0` deref. The receipts (scrubbed of host, address,
login and path detail; `sha256` in `MANIFEST.sha256`):

* `3060/pin-and-bench.txt` - the pins on the RTX 3060 (the build box's GPU, under the item
  lease): every Q5_K class of the 35B UD-Q4_K_M file (512 real rows a class, 16 activation
  columns, `bt` 8) plus the synthetic stream, and the bench rows at the 33 down projections'
  shape (`m` 2048, `k` 512, a 64-row expert chunk, 10 reps, the empty-submit floor beside).
  Every class: the CPU fastrow equals the exact i128 fold bit for bit; the integer face
  bit-exact; the float face within the epilogue bound; the same input twice, zero differing
  cells; the spread constant zeroed, every cell differs.
* `3060/chain-rows.txt`, `3060/chain-*.rows.err`, `3060/chain-*.rows.jsonl` - the chain rows
  through the LOCAL apeiron override at the omniguous draft PR 111 tree (a `[patch]` and one
  routing line in the serving crate, never committed): the B2 configuration's 2K chunk-64 and
  256-token rows beside PR 111's own numbers, the chunk walls and the pool lines beside.

## The headline rows (the RTX 3060, the 35B UD-Q4_K_M file)

The 64-row expert chunk at the down shape (`m` 2048, `k` 512): the batch DP4A (bt 8) mean
125 us, the per-row device path (the MoE row gemv, `n_used` 64) mean 173 us, the host fastrow
(`row_dot_native`, 64 x 2048 row-dots) mean 22,700 us; the empty-submit floor mean 70 us; peak
scratch 1,482,752 B. The chain row: the 2K chunk-64 prefill 8.5416 tok/s beside PR 111's 8.441;
the 256-token chunk-64 prefill 5.7187 beside 6.1099 - the steady 64-row chunks are a wash and
the totals move inside the FILL chunk's prompt-dependent band (24.0-29.1 s across PR 111's own
rows); the mechanism is the per-expert routed-row density at chunk 64 (~2-4 rows of the
64-column tile), which the padded batch computes in full while the row path computes only what
routed.
