# The dial API the chain binds (Orca item 749)

The shape the serving chain (`omniguous` PR 115, `serve/model/bonsai/gpu.rs`) consumes by tag, and
the shape item 709's stage table measures. The default kernel is unchanged: `gemv_dp4a_pq2_module`
and `gemv_dp4a_pq2_bytes` still emit the one emitter's default words, and
`gpu_pq2_offset::the_pq2_module_spirv_is_unchanged` pins their digest.

```rust
pub struct GemvPq2Dial {
    pub local: u32,   // threads a workgroup: 1..=1024 (LocalSize.x)
    pub rows: u32,    // rows a thread: 1, 2 or 4 (a uvec2/uvec4 code read)
    pub split: u32,   // K-split segments a row: 1, 2, 4 or 8
    pub tokens: u32,  // tokens a dispatch: 1, 2, 4 or 8
    pub unroll: bool, // the group's 8 code words and activation word-vectors loaded before the dots
    pub xq_vec: bool, // the four activation words of a code word as one uvec4 load
    pub shared: bool, // the activation chart staged in workgroup memory at entry
}

pub fn gemv_dp4a_pq2_dial_module(m: u32, k: u32, dial: &GemvPq2Dial) -> Vec<u32>;
pub fn gemv_dp4a_pq2_dial_bytes(m: u32, k: u32, dial: &GemvPq2Dial) -> Vec<u8>;
pub fn gemv_dp4a_pq2_dial_groups(m: u32, dial: &GemvPq2Dial) -> (u32, u32); // (ceil(m / rows_per_wg), 1)
```

`GemvPq2Dial::default()` is `local 128, rows 1, split 1, tokens 1`, the three flags off: the
default kernel's arithmetic and its dispatch `(ceil(m/128), 1)`.

## Bindings and layout

The six storage-buffer bindings are the default kernel's, in this order:
`0` W (the PQ2_0 code words), `1` XQ (the int8 activation chart), `2` OUT, `3` DM (the `f16`
scale halves), `4` XS, `5` SX. Every binding takes a dynamic offset: token `t` reads XQ at
`t·k` bytes, XS and SX at `t·blocks·4`, and writes OUT at `t·m·4`. `OUT[t·m + r]` is row `r` of
token `t`; the batch dial (`tokens > 1`) covers its tokens in one dispatch with that layout, and a
one-token dial is dispatched once a token through the same offsets.

## The law

The stored block is the one face [real ededc9fc0a8a]: `q` is the raw 2-bit code against the int8
chart, and the `-1` of `w = d·(q−1)` rides the `xs` stream.
`GemvPq2Dial::check` refuses a dial that cannot keep the integer face `Σ q·xq` (a `uvec` code read
over rows it cannot span whole, `local % split != 0`, a staged chart of more than one token, a
K-split reduction array over 4096 floats) by name.

## The recommended bindings (round 2, the merged head, measured on the 3060 and the 3090 Ti)

`GemvPq2Dial::default()` stays the pinned kernel's shape (`local 128, rows 1, split 1, tokens 1`,
the three flags off): the chain binds a dial, the default module never moves. The measured rows
(`3060/merged-device-3060.log`, `3090ti/run-3090ti.log`) give this policy:

| phase | binding | the measured reason |
|---|---|---|
| every dispatch | `unroll true, xq_vec true` | the two levers that moved every shape on both cards (the integer face bit for bit; the f32 face 2.00 ulp, the driver's contraction) |
| decode, one token, `k >= 6144` | `split 4` | ffn_down 243.6 -> 107.0 us on the 3060; 37.1 us on the 3090 Ti; ssm_out 41.9 / 17.7 us |
| decode, one token, `k = 5120` | `split 1` (or 2) | attn_qkv 63.5 us (3060, s2) / 24.5 us (3090 Ti, s4); the eight-segment dial loses at this k |
| the output head | `rows 1`; `rows 4` (3060) or `rows 2` (3090 Ti) is within 0.1-0.3 % | the head is already at the card's read band; `rows` is noise there and 1.5-2.9x worse at the mid shapes |
| prefill, a chunk of T tokens | `tokens = min(8, T)` | the weight word is read once for every token: head 3336.7 us for 8 (417.1 a token) on the 3060 and 956.3 us for 8 (119.5) on the 3090 Ti, against 1448.8 / 352.0 for the best one-token dial |
| `shared` | only at the small shapes, where the 6400 B stage fits | ssm_out 41.4 us (3060), ffn_gate 34.7 us (3090 Ti); a wash to a loss at the large `m` |
| `local` | 128 | the workgroup size alone moves nothing at the mid shapes; 32 is 12 % slower at the head on the 3060 |

The batch form is not a win everywhere: it amortizes the stored-block read, so it wins where the
kernel is read-bound (the head, ffn_gate, attn_qkv) and loses where the K-split already fills the
card (ffn_down, ssm_out, attn_gate at one token). Bind `tokens` for the chunk, `split` for the
small-`m`, long-`k` decode.
