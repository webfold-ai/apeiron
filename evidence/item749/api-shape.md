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
