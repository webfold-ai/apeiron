# The device KV state at q4: design

Item 673. The CPU carrier is `KvCarrier::Q4` (committed, `47d79c72`): int4 key codes, two per
byte, one f32 scale per 32-code group, int8 values with one scale per row. This note states the
device form and every site it touches, so the change can be made in green steps.

## Layout

At `head_dim = hd`, `G = hd / 32` groups, `nkv` KV heads, `tmax` positions:

| plane | int8 today | q4 |
|---|---|---|
| K codes `kcq` | u32, 4 int8 codes per word, `kcq[(kvh·(hd/4) + w)·tmax + s]`, `nkv·hd·tmax` bytes | u32, 8 int4 codes per word, `kcq[(kvh·(hd/8) + w)·tmax + s]`, `nkv·hd·tmax/2` bytes |
| K scale `sk` | f32, `sk[kvh·tmax + s]` | f32, `sk[(kvh·tmax + s)·G + g]` |
| V codes `vc` | f16 `[(kvh·tmax+s)·hd + d]`, or int8 under `v8` | unchanged (int8 under `v8`) |
| V scale `vsc` | f32 `[kvh·tmax + s]` | unchanged |

`G` scales per position are contiguous, so a block of positions is one contiguous run and the
pool's copy stays a stride change, exactly as the int8 scale copy is.

## The nibble order is the DP4A phase order

Codes `8w..8w+7` of word `w` are stored so that the even nibbles (0, 2, 4, 6) are codes
`8w+0..8w+3` and the odd nibbles (1, 3, 5, 7) are codes `8w+4..8w+7`:

```text
nibble(8w+i) = 2·(i mod 4) + (i / 4)
```

Then phase 0 `(W & 0x0F0F0F0F)` dots codes `8w+0..8w+3` against the query word `qq[2w]` and
phase 1 `((W >> 4) & 0x0F0F0F0F)` dots `8w+4..8w+7` against `qq[2w+1]`, where `qq` is the query
packed 4 consecutive int8 per word as it already is. The existing query packing is unchanged,
which is the point of the permutation: the alternative - codes in natural order - forces the
query to be deinterleaved in every kernel that packs a query, and that is a dozen kernels.

**One layout, host and device.** `engine::attn::i8::i4_nibble_slot` is the statement of that
order and the CPU carrier (`KvCarrier::Q4`: `quantise_row_i4`, `dot_codes_i4`) packs and reads
through it, so the plane a Vulkan writer stores is the CPU pack's bytes, word for word
(little-endian, four per word), and the identity against the CPU carrier is a byte identity
(`src/gpu/nn/attn/kv4_pack_tests.rs`). The host carrier stored natural order (code `2j` in the low
nibble of byte `j`) until the layout was fixed on the device's; the device permutation is the one
kept because it leaves the sequential int8 query pack - a dozen kernels - untouched.

## The read

`dp4a_score_i4(kcq, qq, qqp, kbase_w, s, ct, nwords, skg, gbase)`:

```text
fsum = 0
for g in 0..nwords/4:                 # one group = 4 words = 32 codes
    acc = 0
    for w in 4g..4g+4:
        W     = kcq[(kbase_w + w)·ct + s]
        acc  += OpSDot(qq[2w],   W & 0x0F0F0F0F)
        acc  += OpSDot(qq[2w+1], (W >> 4) & 0x0F0F0F0F)
    fsum += f32(acc) · skg[gbase + g]
```

The scale moves inside the loop, per group, where today one `sk[s]` multiplies the whole row in
the epilogue. That is the whole numerical difference: the same integer dot, a finer scale.

## Kernels

Writers (the pack):
- `fused_rope_kv_fold_module` (`src/gpu/nn/attn/sparse.rs`): the dense-decode writer. Per-group
  absmax of the roped K row in shared, `G` scales, the permuted int4 pack.
- `kv_seed_module` (`src/gpu/nn/attn/prefill_glue.rs`): the prefill→decode relayout.
- `pool_fill_module` / `pool_fill_v8_module` (`src/gpu/nn/attn/pool.rs`): the K word copy halves
  and the scale copy grows by `G`.

Readers (the dot):
- `flash_partial_module` and `flash_partial_fold_module` (`sparse.rs`), `dp4a_score_shared`
  for the current position, the sparse scan (`sparse.rs:188-260`), `kd.rs` if it reads K.

Host:
- `LayerW` planes and their sizes (`src/gpu/decode/state.rs`), the bindings (`decode/layer.rs`,
  `decode/prefill.rs`), and the pool sizing.

## Resident bytes at the item 646 geometry (2 KV heads of 256, 10 layers)

| form | per position per layer | 10 layers |
|---|---:|---:|
| int8 K + int8 V (item 646) | 1,040 | 10,400 |
| int4 K (group 32) + int8 V | 840 | 8,400 |
| int4 K + int4 V, per-row V scale | 584 | 5,840 |
| int4 K + int4 V, per-row V scale, per-token K scale | 528 | 5,280 |

The last row is the item's "about 5,200 B/position"; the per-group K scale costs 32 B/position per
layer over the per-token one and is the accuracy fix the first-token bisect argues for.

## The test plan

1. LAVAPIPE first (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`, no lease): the
   synthetic flash tests with the q4 plane against a host f64 reference, and the value identity
   against `KvCarrier::Q4`'s read on the same codes, scales and query.
2. The first-token harness at Q4 and Q8 weights on the 3060 (5 of 5 is the acceptance).
3. `tg128` at 2k and 32k beside the int8 state, with state bytes and perplexity.
4. One lease hold for all the 3060 rows, then release and 900 s free.

## Open

The int32 saturation bound of the accumulated dot (|dot| ≤ 1524 per instruction, |acc| ≤ 97,536
per block) is a Rust comment today (`src/gpu/simt/mod.rs:488-497`), not a Lean theorem. The Lean
carrier statement is `Nous.Model.KvCarrier.dot_error` on item 672's unmerged branch
(`yokoszn/item672-patterns`, `475098c6`): the weighted read error is at most half a scale unit
times the sum of the absolute weights, which at `G` groups applies group by group.

## Status

Not implemented. The design above is the scope; the CPU carrier is the only part landed.
