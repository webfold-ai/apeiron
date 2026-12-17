# Item 616 - the arithmetic of the two forms

Bound Operately task: `apeiron-bit-identical-and-B7WW62eVrDjVrGRlsyMPmr`.
Base: `origin/main` 06205c0f. Source read: `src/gpu/simt/dp4a.rs` (split-K gemv,
`gemv_dp4a_module_moe_sc`), `src/gpu/simt/superblock.rs` (`gemv_dp4a_batch_rt_module`,
the prefill batch GEMM), `src/gpu/simt/gemv.rs` (the f32 reduce and the direct gemv).

## The one definition

For one output row `r`, one token, the chart fold is

```
y = sum_b  t_b,      t_b = ((d_b * float(q_b)) * sx_b) + (lo_b * xs_b)
q_b = sum over the 32 codes of block b of  code * activation   (i32, exact)
```

`d_b`, `lo_b` are the f16 chart scale/offset of block `b` of row `r`; `sx_b` is the
per-block activation scale; `xs_b` is the f32 sum of the block's activations. `q_b` is an
i32 sum of i8 products, so it is exact and order-free (integer addition).

The two kernels emit this epilogue with the SAME op order
(`dq = d*qf; dqs = dq*sx; mxs = lo*xs; sum2 = dqs+mxs; acc = acc+sum2`), which
`superblock.rs` states at the epilogue and which the parity test now checks on the device.

## Where the forms differ: the k schedule, not the block

| | batch GEMM (`gemv_dp4a_batch_rt_module`) | split-K gemv (`gemv_dp4a_module_moe_sc`) |
|---|---|---|
| k walk | every block, one invocation | a window `[s*SEG, min((s+1)*SEG, blocks))`, `SEG = ceil(blocks/segments)` |
| i32 dot | exact within one 32-block | exact within one 32-block |
| f32 rounding | once per block, into one serial chain | once per block, into one chain PER SEGMENT |
| cross-segment | none | partials `p_s` folded serially by the f32 reduce: `(((0+p_0)+p_1)+p_2)` |
| final value | `((t_0+t_1)+t_2)+...` | `(t_0..t_a) + (t_{a+1}..t_b) + ...` reassociated |

So the divergence is exactly one reassociation of the f32 chain at the segment boundaries.
`segments == 1` is the same chain (the reduce is `0 + p_0`, exact), which is why the small
sweep shapes agree and only shapes with `1 < segs < blocks` can differ.

## The fix in this PR: give the batch the gemv's schedule

`gemv_dp4a_batch_rt_seg_module(m, k, local, carrier, bt, rt, segments, batch)`:

* `z` is the k window (`W0 = z*SEG`, `WEND = min(W0+SEG, blocks)`), exactly the gemv's;
* the per-block epilogue is the one already emitted (unchanged);
* segment `z` writes `out[z*(m*batch) + i*m + r]`, so the SAME
  `gemv(m*batch, segments, F32)` reduce folds both forms in the same serial order;
* `segments == 1` emits no new instruction: the module is byte-identical to the shipped one
  (unit test `one_segment_is_byte_identical_to_the_unsplit_module`).

Bit-identity is then by construction: same block terms, same windows, same fold order.

## Measured throughput (RTX 3060, Q4, batch 256, bt 8, rt 8, `gpu.time`)

`cargo test --release --features gpu --test gpu_dp4a_batch_parity -- --ignored --nocapture throughput`

| shape | segs=1 (shipped) | matched segs | ratio |
|---|---|---|---|
| m 896, k 896 (qkv/o) | 194.6 us | 2120.7 us (28) | 10.9x |
| m 4864, k 896 (gate/up) | 475.1 us | 1578.0 us (4) | 3.3x |
| m 896, k 4864 (down) | 856.1 us | 3079.2 us (32) | 3.6x |
| m 151936, k 896 (lm head) | 16688.1 us | segs 1 | 1.0x |

The ratio is `segments` when each segment gets one block and the partial plane is written
`segments` times: the split buys occupancy the prefill already has from its token batch, and
pays the partial traffic. **Matching the decode's schedule in prefill is not affordable for the
product path** (the owner's call on item 616), so the chain keeps the unsplit batch and the
matched schedule is an OPT-IN dial.

## The dial

`PREFILL_MATCH_DECODE=1`, or the servefold chain's spelling `SERVEFOLD_PREFILL_MATCH_DECODE=1`
(both read in `PrefillStack::build`), turns the matched schedule on for every prefill DP4A GEMM
whose shape would split under the decode policy (`segs(m, k/32) > 1`): the node dispatches
`gemv_dp4a_batch_rt_seg_module` with that segment count and a following `gemv(m*bp, segments,
F32)` reduce. Default OFF: the shipped path is the byte-identical unsplit batch. The chain
wiring is compile-checked only in this session (the Q4 fixture is not on the GPU box); the
kernel-level parity below is the measured part.

## The mechanism of the remaining default difference

The default chain reassociates the per-block f32 epilogue chain at the segment boundaries of
the split-K gemv. That is the whole difference:

* the per-block terms `t_b` are identical (same i32 dot, same epilogue op order);
* the chain `((t_0 + t_1) + t_2) + ...` (batch) versus `(t_0..t_a) + (t_{a+1}..t_b) + ...`
  (gemv partials folded serially) rounds differently;
* measured on the 248,320-row head, `segs = 4`: **308,112 of 993,280 outputs differ**, max
  5.00 ulp, and the ulp histogram is `<=0.5: 0, <=1: 286,748, <=2: 20,540, <=4: 812, <=8: 12,
  <=16..>128: 0` - so the difference is one-ulp class (about 93 % within one ulp), not
  "about one ulp" by assumption;
* the engineered top-2 pair is 1.00 ulp apart; the argmax agreed in 0 of 4 columns flipped
  in this run, i.e. the pair's order survived, so the margin is recorded and the flip is not
  claimed;
* on the 35B (item 578's device record) the 16-token pin agrees on 10-11 tokens, the same class
  of prefill-versus-decode difference llama.cpp has between its own GEMM and mul_mat_vec
  paths. It is a last-bit difference, not a wrong answer, but it is a different answer.

## The three routes, measured or read

| route | bit-identical | prefill cost | decode cost | status |
|---|---|---|---|---|
| A: matched segmentation (this PR) | yes, by construction | 10.9x qkv/o, 3.3x gate/up, 3.6x down (measured) | neutral (the gemv is unchanged) | opt-in dial, default off |
| B: per-block i32 partials + one shared epilogue pass | yes, by construction | none (the batch is unchanged) | partial traffic x1 qkv/o (segments already equal blocks), x7 gate/up, x4.75 down (read from the shapes) | not built |
| C: exact fixed-point superaccumulator in both forms | yes, for any segmentation | ~2x ALU (read) | ~2x ALU (read) | filed as item 619 |

C is the only route that keeps both throughputs, and it is the only one that is not a small
change: `d_b` varies per 32-block, so `sum_b d_b*q_b` is not an integer sum; the exact sum of
f32 terms needs a multi-word fixed-point accumulator over the f32 exponent range (~5 int64
words), ~15-25 integer ops per output per block against the 5 float ops of the epilogue. It also
changes both kernels' numerics (the result becomes the correctly-rounded exact sum), so the
accuracy gates re-pin. The owner has filed it as item 619; it is not in this PR.

The arithmetic above is the evidence for these statements; the prefill numbers are measured,
the B traffic ratios are read from the shapes, and the C cost is an estimate from the op counts.

