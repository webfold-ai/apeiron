# The levers, one at a time (RTX 3060, Orca item 749)

Every dial is checked against the default kernel on the synthetic chart and on three real Bonsai
tensors, 8 tokens × 128 rows, with the integer face `Σ q·xq` the pin and the f32 face against the
f64 law's bound (`3060/oracle-real-3060.txt`: every dial, 0 integer-face mismatches, the f32 face
inside the bound). Then measured at the six dense-projection shapes, one run pair, the default
kernel timed first and last (`3060/occupancy-3060-b.txt`); the device timer is the kernel's time
and the 704 wall around a submission carries the submission overhead. Every row is like-for-like
on one split [split ededc9fc0a8a].

## What each lever does, and what it measured

| dial | the mechanism | the device time (ffn_down k=17408 / ssm_out / attn_qkv) |
|---|---|---|
| none (default) | one thread a row, whole k | 243.6 / 87.5 / 81.4 us |
| `unroll` | the group's eight code words and activation words loaded before the dots, four independent sub-block accumulators | 159.4 / 58.2 / 68.3 |
| `xq_vec` | the four activation words of a code word as one `uvec4` load | 131.4 / 49.1 / 65.9 |
| `unroll xq_vec` | both | 129.7 / 48.1 / 64.6 |
| `split 4` | four segments a row, the partials summed in segment order in workgroup memory | 112.0 / 41.6 / 64.8 |
| `split 4 unroll xq_vec` | both | 107.0 / 40.1 / 65.8 |
| `shared` | the activation chart staged in workgroup memory | - / 41.4 / 64.6 |
| `rows 4 unroll xq_vec` | four rows a thread, one `uvec4` code read | 372.6 / 133.4 / 119.1 |
| `tokens 8 unroll xq_vec` | eight tokens a dispatch, the weight word read once for all of them | 786.4 (8 tokens) / 280.3 (8) / 258.5 (8) |

The workgroup size alone (`local` 32..256) moves nothing at the mid shapes; at the head `l32` is
12 % slower than `l128` [split ededc9fc0a8a]. `rows` trades threads for rows read: it wins only
where the grid is small beside the device (the head, `r4` by 0.5 %) and loses 1.5-2.9x on the mid
shapes. `split` helps where k is long (2.3x at k 17408), because one row's work is cut across
lanes; at k 5120 the eight-segment dial is 90.7 us against 65.8 for four [split ededc9fc0a8a]. The
staged chart is the small shapes' equal of the best dial at no extra register cost.

## The batch form

`tokens 8` reads each weight word once and dots it against eight tokens: the stored-block read is
amortized eight ways. Per token, attn_qkv is 32.3 us against 64.6 for the best one-token dial
(2.0x), and ffn_down is 98.3 against 129.7 (1.3x) and 243.6 for the default (2.5x) [split
ededc9fc0a8a]. It is the prefill lever: the more tokens a dispatch, the closer the kernel comes to
the compute ceiling rather than the read one, which is what a chunked prefill needs.

## The winning levers

`unroll` + `xq_vec` always; `split 4` for k ≥ 6144; `shared` or `split` at the small shapes;
`tokens` for the chunk. They are dials, not a new default: `GemvPq2Dial::default()` stays the
original kernel's shape, so the chain binds what its stage table wants and the pinned module does
not move.
