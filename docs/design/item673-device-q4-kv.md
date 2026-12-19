# The device KV state at q4: design

Item 673. The CPU carrier is `KvCarrier::Q4` (committed, `47d79c72`): int4 key codes, two per
byte, one f32 scale per 32-code group, int8 values with one scale per row. This note states the
device form and every site it touches, so the change can be made in green steps.

## Layout

At `head_dim = hd`, `G = hd / 32` groups, `nkv` KV heads, `tmax` positions:

| plane | int8 today | q4 |
|---|---|---|
| K codes `kcq` | u32, 4 int8 codes per word, `kcq[(kvh·(hd/4) + w)·tmax + s]`, `nkv·hd·tmax` bytes | u32, 8 int4 codes per word, `kcq[(kvh·(hd/8) + w)·tmax + s]`, `nkv·hd·tmax/2` bytes |
| K scale `sk` | f32, `sk[((kvh·NB)+b)·tmax + s]`, `NB = hd/8` blocks of 8 dims (one per row before `d609fc20`) | f32, `sk[(kvh·tmax + s)·G + g]` |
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
(`nous/src/gpu/nn/attn/kv4_pack_tests.rs`). The host carrier stored natural order (code `2j` in the low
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
- `fused_rope_kv_fold_module` (`nous/src/gpu/nn/attn/sparse.rs`): the dense-decode writer. Per-group
  absmax of the roped K row in shared, `G` scales, the permuted int4 pack.
- `kv_seed_module` (`nous/src/gpu/nn/attn/prefill_glue.rs`): the prefill→decode relayout.
- `pool_fill_module` / `pool_fill_v8_module` (`nous/src/gpu/nn/attn/pool.rs`): the K word copy halves
  and the scale copy grows by `G`.

Readers (the dot):
- `flash_partial_module` and `flash_partial_fold_module` (`sparse.rs`), `dp4a_score_shared`
  for the current position, the sparse scan (`sparse.rs:188-260`), `kd.rs` if it reads K.

Host:
- `LayerW` planes and their sizes (`nous/src/gpu/decode/state.rs`), the bindings (`decode/layer.rs`,
  `decode/prefill.rs`), and the pool sizing.

## Resident bytes at the item 646 geometry (2 KV heads of 256, 10 layers)

| form | per position per layer | 10 layers |
|---|---:|---:|
| int8 K (per-8-block scale) + int8 V (item 646) | 1,288 | 12,880 |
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
per block) is a Rust comment today (`nous/src/gpu/simt/mod.rs`), not a Lean theorem. The carrier
statement is `proof/corpus/Nous/Model/KvCarrierRead.lean`: `dot_error` (the single-scale bound,
PR 104's statement), `dot_error_groups` (the per-32-group form this carrier takes), the
ties-even rounding law and the quantiser's per-value premise `2·|code·scale − x| ≤ scale`; the
four extraction roots (`word_i4_*`) call the real `engine::attn::i8` bodies. The link from the
extracted bodies to the statement is not proved.

## Status

Landed behind `APEIRON_KV_BITS` (`4` = this carrier, `8` = the int8 K carrier, word for word the
pre-item emission): `engine::attn::i8::i4_nibble_slot` (the one layout, host and device), the
writers (`fused_rope_kv_fold_k4`, `kv_seed_k4`, `qkv_rope_batch_k4`, `pool_fill_v8_k4`), the
readers (`flash_partial_k4`, `flash_partial_fold_k4`, `escore_k4`), the host planes and the
served decode path. The pack is the CPU `quantise_row_i4`'s bytes word for word and the read is
the CPU `dot_codes_i4` to 1.6e-7 (`nous/src/gpu/nn/attn/kv4_pack_tests.rs`, `kv4_read_tests.rs`).

The result is negative: on Qwen2.5-0.5B the int4 K carrier is less accurate than int8 — the
first-token harness 1/5 against the exact engine (int8 3/5), perplexity 76.2 against 25.0 (exact
24.1), on the device 101.9 against 25.4 — and step 4's 5-of-5 acceptance fails on the carrier,
not on the kernels. The full table, the mechanism and the decision are in
`bench/gpu/item673-int4-k-negative-result.md`: the int4 K carrier with one scale per 32 codes is
refused by name on this model; the int8 K carrier remains. The int8 rows above are the fork's
chart before the merge of `d609fc20`: one absmax per position. Upstream's chart is finer — one
scale per 8-dim block, `sk[((kvh·NB)+b)·tmax + s]` — which is the fix for the outlier mechanism
the 3-of-5 defect names; after the merge `APEIRON_KV_BITS=8` is that chart, and it is the
accuracy baseline of the experiment below, re-measured at the merged head.

## The rotation experiment (pre-registered)

The one carrier change the owner's law allows before the pack is a rotation of the activation:
an orthogonal transform of the key vector at write time and of the query vector at read time, never
composed into a weight. A fixed Sylvester Hadamard of size `hd` per KV head (`H/n`, `n = hd`;
`apeiron`'s `fwht_fixed` butterfly in f32, no learned parameter, the same for every head, layer
and model) is applied to the roped K row before `quantise_row_i4` and to the roped query before
the int8 query chart: `q·k = (Hq/n)·(Hk/n)`. Per head, because the attention dot is per head over
`hd` dims and a transform that mixes heads does not preserve it. The outlier dimension of a key
row is spread over all `hd` dims at magnitude `|k_outlier|/√n`, so every group scale reflects the
row's typical magnitude.

Rule, fixed before any run: the rotated int4 K carrier (`APEIRON_KV_BITS=4 APEIRON_KV_HADAMARD=1`)
is adopted only if, on the same 135-token line and the same five prompts, (1) its device
perplexity is within 2 percent of the int8 K carrier's on the same device and weight file, and
(2) the first-token harness is 5/5 at both weight files. Otherwise the int4 K carrier stays
refused by name on this model and the int8 K carrier remains the carrier; the result is recorded
with the same completeness either way. The int8 K baseline is the merged `d609fc20` carrier (per
8-dim-block scale), measured in the same run. Lavapipe (`DEC_PDL=0`) and the 3060 carry the
identity; the 3090 Ti row follows.

Result (lavapipe, `DEC_UNROLL=1`): the rotated int4 K carrier scores 5448.29 (Q4 weights) and
5220.93 (Q8) against the int8 chart's 24.983 and 25.179, with the first-token harness at 1/5 —
not within 2 percent, not 5/5: not adopted. The Hadamard spreads the outlier over every
32-code group, so every group's scale takes the outlier's magnitude and the 31 groups that were
fine lose their scale; the per-group scale already isolates the outlier, and the rotation
undoes that. The numbers and the mechanism are in `bench/gpu/item673-int4-k-negative-result.md`.
