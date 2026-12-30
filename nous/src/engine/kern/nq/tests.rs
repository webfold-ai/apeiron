//! Unit and equality tests for `NanoQuant` sign-rank kernels.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "test-only small indices and the staged oracle index their vectors as written"
)]

#[path = "tests_bench.rs"]
mod bench;
#[path = "tests_pooled.rs"]
mod pooled;

use super::code::*;
use super::dot::*;
use super::pooled::*;
use super::*;
use crate::engine::chart::{quant_act_grouped, QuantAct};
use crate::engine::num::value::round_shift_32;
use crate::format::nq::PackedLinear;

/// The stated relative bound on [`NqLinear::project_q8`] against [`NqLinear::project`] on the
/// `packed(11)` fixture: `max_dev·32 ≤ max_abs`. The production shapes measure 0.96–1.04% of
/// `|y|` at eight output rows per activation; one int8 activation code per element bounds the
/// error at about `1/127` of the activation's magnitude, so `1/32` of `|y|` is a threefold
/// margin and a route mix-up (a different reader's whole-unit error) leaves it.
const Q8_REL_BOUND: u64 = 32;

/// A deterministic xorshift word source.
fn next_u32(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state as u32
}

/// `f32` to bfloat16 bits, round-to-nearest (test-only; scales only).
fn bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7fff + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

/// A random `PackedLinear` at a caller's shape, for the timing harness; [`packed`] is the
/// fixed small shape the equality tests use. No residual layer, as the 0.6B pack has none.
fn packed_shape(out: usize, inn: usize, rank: usize) -> PackedLinear {
    let u_words = rank.div_ceil(32);
    let v_words = inn.div_ceil(32);
    let mut state =
        0x9e37_79b9_7f4a_7c15u64 ^ ((out as u64) << 40) ^ ((inn as u64) << 20) ^ rank as u64;
    let mut u = Vec::with_capacity(out * u_words);
    let mut v = Vec::with_capacity(rank * v_words);
    for _ in 0..out * u_words {
        u.push(next_u32(&mut state));
    }
    for _ in 0..rank * v_words {
        v.push(next_u32(&mut state));
    }
    PackedLinear {
        layer: 0,
        kind: 0,
        out,
        inn,
        rank,
        u: u.into(),
        v: v.into(),
        s_pre: (0..inn)
            .map(|i| bf16_bits(0.01 + 0.001 * (i % 7) as f32))
            .collect::<Vec<u16>>()
            .into(),
        s_mid: (0..rank)
            .map(|i| bf16_bits(0.5 + 0.01 * (i % 3) as f32))
            .collect::<Vec<u16>>()
            .into(),
        s_post: (0..out)
            .map(|i| bf16_bits(0.02 + 0.002 * (i % 5) as f32))
            .collect::<Vec<u16>>()
            .into(),
        salient_idx: vec![1, 7].into(),
        salient: (0..out * 2)
            .map(|i| 0x2400u16 + (i % 9) as u16)
            .collect::<Vec<u16>>()
            .into(),
        res_layers: 0,
        shared: false,
        res: Vec::new().into(),
        s_res: Vec::new().into(),
    }
}

/// [`packed_shape`] with no salient column and no residual layer: the dense epilogue every
/// linear of the 0.6B pack takes (`k = 0`, `res_layers = 0`).
fn packed_dense(out: usize, inn: usize, rank: usize) -> PackedLinear {
    let mut p = packed_shape(out, inn, rank);
    p.salient_idx = Vec::new().into();
    p.salient = Vec::new().into();
    p
}

/// [`packed_dense`] under a caller's seed: the sign planes and the pre-scale pattern are drawn
/// from the seed, so a gate and its up have different weights and different `s_pre`.
fn packed_dense_seeded(out: usize, inn: usize, rank: usize, seed: u64) -> PackedLinear {
    let mut p = packed_dense(out, inn, rank);
    let mut state = 0x51ed_270b_9e37_79b9u64 ^ seed;
    for w in p.u.iter_mut() {
        *w = next_u32(&mut state);
    }
    for w in p.v.iter_mut() {
        *w = next_u32(&mut state);
    }
    let shift = usize::try_from(seed).expect("small seed");
    for (i, b) in p.s_pre.iter_mut().enumerate() {
        *b = bf16_bits(0.003 + 0.0007 * ((i + shift) % 11) as f32);
    }
    p
}

fn packed(reps: u64) -> PackedLinear {
    let (out, inn, rank) = (37usize, 29usize, 23usize);
    let u_words = rank.div_ceil(32);
    let v_words = inn.div_ceil(32);
    let mut state = 0x1234_5678_9abc_def0u64 ^ reps;
    let mut u = Vec::with_capacity(out * u_words);
    let mut v = Vec::with_capacity(rank * v_words);
    for _ in 0..out * u_words {
        u.push(next_u32(&mut state));
    }
    for _ in 0..rank * v_words {
        v.push(next_u32(&mut state));
    }
    let res_layers = 1usize;
    let res_words = inn.div_ceil(32);
    let mut planes = Vec::with_capacity(res_layers * out * res_words);
    for _ in 0..res_layers * out * res_words {
        planes.push(next_u32(&mut state));
    }
    PackedLinear {
        layer: 0,
        kind: 0,
        out,
        inn,
        rank,
        u: u.into(),
        v: v.into(),
        s_pre: (0..inn)
            .map(|i| bf16_bits(0.01 + 0.001 * (i % 7) as f32))
            .collect::<Vec<u16>>()
            .into(),
        s_mid: (0..rank)
            .map(|i| bf16_bits(0.5 + 0.01 * (i % 3) as f32))
            .collect::<Vec<u16>>()
            .into(),
        s_post: (0..out)
            .map(|i| bf16_bits(0.02 + 0.002 * (i % 5) as f32))
            .collect::<Vec<u16>>()
            .into(),
        salient_idx: vec![1, 7].into(),
        salient: (0..out * 2)
            .map(|i| 0x2400u16 + (i % 9) as u16)
            .collect::<Vec<u16>>()
            .into(),
        res_layers,
        shared: false,
        res: planes.into(),
        s_res: (0..res_layers * out)
            .map(|i| bf16_bits(0.0005 + 0.0001 * (i % 7) as f32))
            .collect::<Vec<u16>>()
            .into(),
    }
}

/// The staged product written out one term at a time: the kernel must equal it word for word.
fn sequential(p: &PackedLinear, x: &[i64]) -> Vec<i64> {
    let s_pre: Vec<i64> = p
        .s_pre
        .iter()
        .map(|&b| bf16_to_fixed(b).expect("scale"))
        .collect();
    let s_mid: Vec<i64> = p
        .s_mid
        .iter()
        .map(|&b| bf16_to_fixed(b).expect("scale"))
        .collect();
    let s_post: Vec<i64> = p
        .s_post
        .iter()
        .map(|&b| bf16_to_fixed(b).expect("scale"))
        .collect();
    let salient: Vec<i64> = p
        .salient
        .iter()
        .map(|&b| f16_to_fixed(b).expect("salient"))
        .collect();
    let s_res: Vec<i64> = p
        .s_res
        .iter()
        .map(|&b| bf16_to_fixed(b).expect("residual scale"))
        .collect();
    let t: Vec<i64> = (0..p.inn)
        .map(|j| mul_q32(x[j], s_pre[j]).expect("t"))
        .collect();
    let v_words = p.inn.div_ceil(32);
    let z: Vec<i64> = (0..p.rank)
        .map(|k| {
            let mut acc: i128 = 0;
            for j in 0..p.inn {
                let bit = (p.v[k * v_words + j / 32] >> (j % 32)) & 1;
                acc += if bit == 1 {
                    i128::from(t[j])
                } else {
                    -i128::from(t[j])
                };
            }
            mul_q32(i64::try_from(acc).expect("z"), s_mid[k]).expect("mid")
        })
        .collect();
    let u_words = p.rank.div_ceil(32);
    (0..p.out)
        .map(|i| {
            let mut acc: i128 = 0;
            for k in 0..p.rank {
                let bit = (p.u[i * u_words + k / 32] >> (k % 32)) & 1;
                acc += if bit == 1 {
                    i128::from(z[k])
                } else {
                    -i128::from(z[k])
                };
            }
            let mut corr: i128 = 0;
            for j in 0..p.salient_idx.len() {
                corr += i128::from(salient[i * p.salient_idx.len() + j])
                    * i128::from(x[p.salient_idx[j] as usize]);
            }
            let mut res: i128 = 0;
            for l in 0..p.res_layers {
                let mut acc = 0i128;
                for j in 0..p.inn {
                    let bit = (p.res[(l * p.out + i) * p.res_words() + j / 32] >> (j % 32)) & 1;
                    acc += if bit == 1 {
                        i128::from(x[j])
                    } else {
                        -i128::from(x[j])
                    };
                }
                res += acc * i128::from(s_res[l * p.out + i]);
            }
            i64::try_from(round_shift_32(acc * i128::from(s_post[i]) + corr + res)).expect("y")
        })
        .collect()
}

#[test]
fn the_kernel_equals_the_sequential_staged_product() {
    let p = packed(1);
    let linear = NqLinear::from_packed(p.clone()).expect("decode");
    let x: Vec<i64> = (0..p.inn)
        .map(|i| ((i as i64 * 37 + 11) % 101 - 50) << 24)
        .collect();
    assert_eq!(linear.project(&x).expect("project"), sequential(&p, &x));
}

/// The value the wide tile returns for one column, from the kernel's safe twin.
fn sign_dot_of(terms: &CodeTerms<'_>, words: &[u32], len: usize) -> i64 {
    code_sign_dot_twin(&terms.codes, terms.scales, words, len, terms.sum)
        .expect("the fixture's sign dot fits i64")
}

/// The eight-column source against its per-column twins over the whole vector domain: each
/// column carries its own codes, scale heights and `e_min`, `len` covers whole 32-term blocks
/// and a tail whose padding bits are set, and the word span leaves slack past the blocks. The
/// group must give every column its single-column sum, and must refuse a group whose columns
/// cannot serve the length without writing the output.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_wide_source_equals_eight_per_column_sources() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut state = 0x51c3_9e27_44d1_0b6au64;
    for len in [32usize, 33, 63, 64, 95, 1000, 1023] {
        let blocks = len.div_ceil(32);
        let mut acts: Vec<QuantAct> = Vec::with_capacity(NQ_TILE_COLS);
        for c in 0..NQ_TILE_COLS {
            #[allow(clippy::cast_possible_truncation, reason = "column index < 8")]
            let e = 3 * c as u32;
            let period = c + 2;
            let codes: Vec<i8> = (0..len)
                .map(|_| {
                    i8::try_from(i32::try_from(next_u32(&mut state) % 255).expect("byte") - 127)
                        .expect("[-127, 127]")
                })
                .collect();
            let scales: Vec<i64> = (0..blocks)
                .map(|b| 1i64 << (e + u32::from(b % period == 0)))
                .collect();
            acts.push(QuantAct::from_parts(scales, codes));
        }
        let terms: Vec<CodeTerms<'_>> = acts
            .iter()
            .map(|q| CodeTerms::new(q).expect("the fixture admits"))
            .collect();
        let cols: [ColRef<'_>; NQ_TILE_COLS] = std::array::from_fn(|c| terms[c].col_ref());
        let stride = blocks + 1;
        let mut words: Vec<u32> = (0..stride).map(|_| next_u32(&mut state)).collect();
        if len % 32 != 0 {
            words[blocks - 1] |= !0u32 << (len % 32);
        }
        let mut got = [0i64; NQ_TILE_COLS];
        assert!(
            CodeTerms::selected_row_cols(&cols, &words, len, &mut got),
            "len {len}: the group refused"
        );
        for c in 0..NQ_TILE_COLS {
            assert_eq!(
                got[c],
                sign_dot_of(&terms[c], &words, len),
                "len {len} column {c}"
            );
        }
    }
    // A column shorter than the length refuses the group, and the caller's fallback is what
    // the domain check protects.
    let q = QuantAct::from_parts(vec![1], vec![1; 32]);
    let terms = CodeTerms::new(&q).expect("the fixture admits");
    let cols: [ColRef<'_>; NQ_TILE_COLS] = std::array::from_fn(|_| terms.col_ref());
    let mut got = [0i64; NQ_TILE_COLS];
    assert!(!CodeTerms::selected_row_cols(
        &cols, &[0u32; 2], 64, &mut got
    ));
    assert_eq!(got, [0i64; NQ_TILE_COLS]);
}

/// The reader's total bound: the eight-lane fold sums `4064·Σ 2^{shifts}`, and one block at
/// `2^20` beside one at `2^0` leaves `i32`, so the reader refuses and the caller keeps the
/// exact path rather than the fold wrapping.
#[test]
fn the_reader_refuses_a_lane_total_that_leaves_i32() {
    let q = QuantAct::from_parts(vec![1, 1 << 20], vec![1; 64]);
    assert!(CodeTerms::new(&q).is_none());
}

/// The wide tile's refusal boundary: a sign dot outside `i64` is `None` from the kernel and
/// from the twin, never a wrapped value. The fixture's selection is `-1`, so
/// `sum - 2·selected` is `i64::MAX + 2`; the group must stay unwritten and the caller's exact
/// `i128` loop remains the referee.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_wide_source_refuses_a_sign_dot_that_leaves_i64() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut codes = [0i8; 32];
    codes[0] = -1;
    let scales = [1i64];
    let shift_vecs = [[0i32; 8]];
    let words = [1u32];
    let col = ColRef {
        codes: &codes,
        scales: &scales,
        shift_vecs: &shift_vecs,
        e_min: 0,
        vector: true,
        group: 1,
        sum: i64::MAX,
    };
    let cols = [col; NQ_TILE_COLS];
    let mut out = [0i64; NQ_TILE_COLS];
    assert!(!CodeTerms::selected_row_cols(&cols, &words, 1, &mut out));
    assert_eq!(out, [0i64; NQ_TILE_COLS]);
    assert_eq!(
        code_sign_dot_twin(&codes, &scales, &words, 1, i64::MAX),
        None
    );
}

/// The wide source's grouped dial: with the NQ quantizer's aligned runs of one scale, the
/// tile folds a run behind one pair accumulator and one shift. Every column must still equal
/// its per-block twin, and a fixture whose runs do not align must fall back to the per-block
/// chain rather than read a wrong run.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_wide_source_folds_equal_block_runs() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut state = 0x9d2c_5680_3f41_7a6bu64;
    for len in [64usize, 480, 736, 1000, 1024, 1025, 1056, 1827, 2048] {
        let blocks = len.div_ceil(32);
        let run = NQ_ACT_GROUP.min(blocks);
        let mut acts: Vec<QuantAct> = Vec::with_capacity(NQ_TILE_COLS);
        for c in 0..NQ_TILE_COLS {
            let codes: Vec<i8> = (0..len)
                .map(|_| {
                    i8::try_from(i32::try_from(next_u32(&mut state) % 255).expect("byte") - 127)
                        .expect("[-127, 127]")
                })
                .collect();
            // One scale per aligned run, the shape `quant_act_grouped` emits.
            #[allow(clippy::cast_possible_truncation, reason = "run index < blocks")]
            let scales: Vec<i64> = (0..blocks)
                .map(|b| 1i64 << ((b / run) as u32 + 2 + c as u32))
                .collect();
            acts.push(QuantAct::from_parts(scales, codes));
        }
        let terms: Vec<CodeTerms<'_>> = acts
            .iter()
            .map(|q| CodeTerms::new(q).expect("the fixture admits"))
            .collect();
        assert!(terms.iter().all(|t| t.group == run), "len {len}: group");
        let cols: [ColRef<'_>; NQ_TILE_COLS] = std::array::from_fn(|c| terms[c].col_ref());
        let mut words: Vec<u32> = (0..blocks).map(|_| next_u32(&mut state)).collect();
        if len % 32 != 0 {
            words[blocks - 1] |= !0u32 << (len % 32);
        }
        let mut got = [0i64; NQ_TILE_COLS];
        assert!(
            CodeTerms::selected_row_cols(&cols, &words, len, &mut got),
            "len {len}: the group refused"
        );
        for c in 0..NQ_TILE_COLS {
            assert_eq!(
                got[c],
                sign_dot_of(&terms[c], &words, len),
                "len {len} column {c}"
            );
        }
    }
    // A per-block fixture and an unaligned mix keep `group == 1`.
    let per_block = QuantAct::from_parts(vec![1, 2, 4], vec![1; 96]);
    assert_eq!(CodeTerms::new(&per_block).expect("admits").group, 1);
    let mixed = QuantAct::from_parts(vec![1, 1, 2, 4], vec![1; 128]);
    assert_eq!(CodeTerms::new(&mixed).expect("admits").group, 1);

    // Mixed column groups: column 0 carries 32-block runs, columns 1–7 per-block scales.
    // The tile must take the per-block chain for all eight, because one column's run is not
    // every column's run, and each column must still equal its twin.
    let len = 1056usize;
    let blocks = len.div_ceil(32);
    let mut acts: Vec<QuantAct> = Vec::with_capacity(NQ_TILE_COLS);
    for c in 0..NQ_TILE_COLS {
        let codes: Vec<i8> = (0..len)
            .map(|_| {
                i8::try_from(i32::try_from(next_u32(&mut state) % 255).expect("byte") - 127)
                    .expect("[-127, 127]")
            })
            .collect();
        #[allow(clippy::cast_possible_truncation, reason = "block index < 33")]
        let scales: Vec<i64> = (0..blocks)
            .map(|b| {
                if c == 0 {
                    1i64 << ((b / NQ_ACT_GROUP) as u32 + 2)
                } else {
                    1i64 << ((b % 5) as u32 + 2)
                }
            })
            .collect();
        acts.push(QuantAct::from_parts(scales, codes));
    }
    let terms: Vec<CodeTerms<'_>> = acts
        .iter()
        .map(|q| CodeTerms::new(q).expect("the fixture admits"))
        .collect();
    assert_eq!(terms[0].group, NQ_ACT_GROUP, "column 0 carries a run");
    assert!(
        terms[1..].iter().all(|t| t.group == 1),
        "columns 1-7 are per-block"
    );
    let cols: [ColRef<'_>; NQ_TILE_COLS] = std::array::from_fn(|c| terms[c].col_ref());
    let mut words: Vec<u32> = (0..blocks).map(|_| next_u32(&mut state)).collect();
    let mut got = [0i64; NQ_TILE_COLS];
    assert!(
        CodeTerms::selected_row_cols(&cols, &words, len, &mut got),
        "the mixed tile refused"
    );
    for c in 0..NQ_TILE_COLS {
        assert_eq!(
            got[c],
            sign_dot_of(&terms[c], &words, len),
            "mixed tile column {c}"
        );
    }
    // The words span has no slack, so the admission above is the reader's whole bound.
    words.truncate(blocks - 1);
    assert!(!CodeTerms::selected_row_cols(&cols, &words, len, &mut got));
}

/// The wide tile over a partial group: `n` columns for every `n` in `1..=8`, with the tile's
/// remaining register slots mirrored from column 0 and never read. Each column must equal its
/// per-column twin, and a group whose word span is short must refuse without writing `out`.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_wide_source_folds_partial_groups() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut state = 0x1357_9bdf_2468_ace0u64;
    let len = 736usize;
    let blocks = len.div_ceil(32);
    // Eight admitted columns, then the tile is told to read only `n` of them.
    let mut acts: Vec<QuantAct> = Vec::with_capacity(NQ_TILE_COLS);
    for c in 0..NQ_TILE_COLS {
        let codes: Vec<i8> = (0..len)
            .map(|_| {
                i8::try_from(i32::try_from(next_u32(&mut state) % 255).expect("byte") - 127)
                    .expect("[-127, 127]")
            })
            .collect();
        #[allow(clippy::cast_possible_truncation, reason = "block index < len / 32")]
        let scales: Vec<i64> = (0..blocks)
            .map(|b| 1i64 << ((b % 7) as u32 + 2 + c as u32))
            .collect();
        acts.push(QuantAct::from_parts(scales, codes));
    }
    let terms: Vec<CodeTerms<'_>> = acts
        .iter()
        .map(|q| CodeTerms::new(q).expect("the fixture admits"))
        .collect();
    let cols: [ColRef<'_>; NQ_TILE_COLS] = std::array::from_fn(|c| terms[c].col_ref());
    let words: Vec<u32> = (0..blocks).map(|_| next_u32(&mut state)).collect();
    let mut n = 1usize;
    while n <= NQ_TILE_COLS {
        let mut got = [i64::MIN; NQ_TILE_COLS];
        assert!(
            CodeTerms::selected_row_cols_ready(&cols, n, &words, len, &mut got),
            "n {n}: the partial group refused"
        );
        for c in 0..n {
            assert_eq!(
                got[c],
                sign_dot_of(&terms[c], &words, len),
                "n {n} column {c}"
            );
        }
        for slot in &got[n..] {
            assert_eq!(*slot, i64::MIN, "n {n}: a mirrored slot was written");
        }
        // The admission is the reader's whole bound: one word short refuses whole group.
        let short = &words[..blocks - 1];
        let mut untouched = [i64::MIN; NQ_TILE_COLS];
        assert!(
            !CodeTerms::selected_row_cols_ready(&cols, n, short, len, &mut untouched),
            "n {n}: a short span was admitted"
        );
        assert!(
            untouched.iter().all(|&v| v == i64::MIN),
            "n {n}: a refused group wrote its output"
        );
        n += 1;
    }
    let mut zero = [i64::MIN; NQ_TILE_COLS];
    assert!(!CodeTerms::selected_row_cols_ready(
        &cols, 0, &words, len, &mut zero
    ));
    assert!(!CodeTerms::selected_row_cols_ready(
        &cols,
        NQ_TILE_COLS + 1,
        &words,
        len,
        &mut zero
    ));
}

/// The group dial reaches the real dispatch: a 1,056-element Q8 activation (33 blocks) is
/// quantized as one 32-block run, the wide tile folds that run, and every column equals the
/// per-column reader, which takes the per-block chain.
///
/// The column count is one band per participant (`NQ_TILE_COLS × width`), because
/// `project_pooled_body` gives a participant `ceil(k/width)` columns and runs the wide tile
/// only when that band holds a full eight. `0..=NQ_TILE_COLS` is below one tile on every pool
/// wider than one and would exercise only the per-column fallback.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_grouped_scale_reaches_the_pooled_reader() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let (out, inn, rank) = (16usize, 1056usize, 16usize);
    let linear = NqLinear::from_packed(packed_shape(out, inn, rank)).expect("decode");
    let k = NQ_TILE_COLS * Pool::global().width().max(1);
    let xs: Vec<Vec<i64>> = (0..k)
        .map(|c| {
            (0..inn)
                .map(|j| ((j * 37 + c * 11 + 5) as i64 % 101 - 50) << 24)
                .collect()
        })
        .collect();
    let q = quant_act_grouped(&xs[0], NQ_ACT_GROUP).expect("quantizes");
    assert_eq!(CodeTerms::new(&q).expect("admits").group, NQ_ACT_GROUP);
    assert_eq!(
        nq_act(&xs[0]).expect("quantizes").scales(),
        q.scales(),
        "the NQ call site must pass NQ_ACT_GROUP"
    );
    let refs: Vec<&[i64]> = xs.iter().map(Vec::as_slice).collect();
    let per_column: Vec<Vec<i64>> = xs
        .iter()
        .map(|x| linear.project_q8(x).expect("q8"))
        .collect();
    let pooled = linear
        .project_pooled_shape(&refs, Reader::Q8, 0, NQ_TILE_COLS)
        .expect("pooled q8");
    assert_eq!(pooled, per_column);
}

/// The fused gate/up `SwiGLU` pass against the path it replaces: the two separate pooled
/// projections and `swiglu_cols_carrier` must equal the one-dispatch pair word for word, at
/// the column counts around the band and eight-column tile boundaries and under both carriers.
/// The gate and up linears carry different sign words and different `s_pre`, so a stage that
/// read the wrong linear's factors or pre-scale would diverge.
#[test]
fn the_fused_gate_up_swiglu_equals_the_separate_path() {
    let (out, inn, rank) = (16usize, 24usize, 12usize);
    let gate = NqLinear::from_packed(packed_dense_seeded(out, inn, rank, 1)).expect("gate");
    let up = NqLinear::from_packed(packed_dense_seeded(out, inn, rank, 2)).expect("up");
    assert_ne!(gate.s_pre, up.s_pre, "the pair must not share s_pre");
    assert_ne!(gate.u, up.u, "the pair must not share the U plane");
    let width = Pool::global().width().max(1);
    for k in [
        1usize,
        2,
        NQ_TILE_COLS,
        NQ_TILE_COLS + 1,
        NQ_TILE_COLS * width,
        NQ_TILE_COLS * width + 1,
    ] {
        // The pair refuses a verify-pass width: one column per column-band task reads both
        // factor planes once per column and puts the SwiGLU epilogue on the critical path
        // (`bench/cpu/1795767214-nq-pair-refusal.md`). The separate path below is the route.
        let refused = k <= NQ_TILE_COLS;
        let xs: Vec<Vec<i64>> = (0..k)
            .map(|c| {
                (0..inn)
                    .map(|j| ((j * 37 + c * 11 + 5) as i64 % 101 - 50) << 24)
                    .collect()
            })
            .collect();
        let refs: Vec<&[i64]> = xs.iter().map(Vec::as_slice).collect();
        for carrier in [Carrier::Q32, Carrier::F32] {
            let g = gate.project_q8_pooled(&refs).expect("gate q8");
            let u = up.project_q8_pooled(&refs).expect("up q8");
            let mut want: Vec<Vec<i64>> = (0..k).map(|_| vec![0i64; out]).collect();
            crate::engine::chart::ffn::swiglu_cols_carrier(&g, &u, &mut want, carrier)
                .expect("separate swiglu");
            for block in [0usize, NQ_BLOCK] {
                for cap in [0usize, PLANE_CAP] {
                    let got = gate.project_gate_up_swiglu_capped(
                        &up,
                        &refs,
                        Reader::Q8,
                        block,
                        NQ_TILE_COLS,
                        cap,
                        carrier,
                    );
                    if refused {
                        assert!(
                            got.is_none(),
                            "k {k}, carrier {carrier:?}, block {block}, cap {cap}: the \
                             pair must refuse a verify-pass width"
                        );
                        continue;
                    }
                    let got = got.expect("fused");
                    assert_eq!(
                        got, want,
                        "k {k}, carrier {carrier:?}, block {block}, cap {cap}, width {width}"
                    );
                }
            }
        }
    }
}

/// The AVX2 quantizer against its scalar twin over the lengths and magnitudes the NQ pack
/// reaches: group boundaries at 32 blocks, a ragged tail, zero groups, ties at the rounding
/// edge, negative extrema and the two `i64` end points. Codes and scales must agree word for
/// word, and both must refuse the same inputs.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_vector_quantizer_equals_the_scalar_quantizer() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut state = 0x5eed_1234_9abc_def1u64;
    let mut patterns: Vec<Vec<i64>> = Vec::new();
    for &shift in &[0u32, 4, 24, 40] {
        for &len in &[0usize, 1, 31, 32, 33, 63, 64, 1023, 1024, 1025, 3071, 3072] {
            let mut v: Vec<i64> = (0..len)
                .map(|_| (i64::from(next_u32(&mut state) % 401) - 200) << shift)
                .collect();
            if len > 0 {
                v[len / 2] = (127i64 << shift) * if len % 2 == 0 { 1 } else { -1 };
            }
            patterns.push(v);
        }
    }
    // Rounding ties: `|x|` exactly `S/2` and `S/2 - 1` for the scale the group picks.
    patterns.push((0..1024).map(|j| if j % 2 == 0 { 1 } else { -1 }).collect());
    patterns.push((0..1024).map(|j| (i64::from(j) % 3) - 1).collect());
    patterns.push(vec![i64::MIN; 33]);
    patterns.push(vec![i64::MAX; 33]);
    patterns.push(vec![i64::MIN; 1]);
    for (which, x) in patterns.iter().enumerate() {
        let fast = nq_act(x);
        let twin = quant_act_grouped(x, NQ_ACT_GROUP);
        match (&fast, &twin) {
            (Some(a), Some(b)) => {
                assert_eq!(
                    a.scales(),
                    b.scales(),
                    "scales at pattern {which} len {}",
                    x.len()
                );
                assert_eq!(
                    a.codes(),
                    b.codes(),
                    "codes at pattern {which} len {}",
                    x.len()
                );
            }
            (None, None) => {}
            _ => panic!(
                "pattern {which} len {} fast {:?} vs twin {:?}",
                x.len(),
                fast.is_some(),
                twin.is_some()
            ),
        }
    }
}

/// The two-column Q8 source against its two per-row twins over the whole vector domain: `len`
/// covers whole 32-term blocks and a tail, the two activations carry different `e_min`s and
/// shift patterns, `stride` is padded past the block count, the tail word's padding bits are
/// set, and the row count steps every block size the pair admits. The pair must give each
/// column the single-column sum, and the pair entry must refuse a row count outside
/// `2..=NQ_BLOCK_MAX` without writing either output.
#[cfg(target_arch = "x86_64")]
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the lengths, exponents, rows, twin comparisons and the refusal guard are one fixture"
)]
fn the_two_column_source_equals_two_per_row_sources() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut state = 0x2c01_7e57_9d3b_44a1u64;
    for len in [32usize, 33, 63, 64, 65, 127, 128, 129, 1000, 1023] {
        let blocks = len.div_ceil(32);
        for e in [0u32, 20, 40] {
            let codes_a: Vec<i8> = (0..len)
                .map(|_| {
                    i8::try_from(i32::try_from(next_u32(&mut state) % 255).expect("byte") - 127)
                        .expect("[-127, 127]")
                })
                .collect();
            let codes_b: Vec<i8> = (0..len)
                .map(|_| {
                    i8::try_from(i32::try_from(next_u32(&mut state) % 255).expect("byte") - 127)
                        .expect("[-127, 127]")
                })
                .collect();
            // Blocks alternate their scale height within each activation, and the second
            // activation's smallest exponent is three above the first's, so the two
            // `shift_vecs` and `e_min`s differ.
            let scales_a: Vec<i64> = (0..blocks)
                .map(|b| 1i64 << (e + u32::from(b % 2 == 0) * 2))
                .collect();
            let scales_b: Vec<i64> = (0..blocks)
                .map(|b| 1i64 << (e + 3 + u32::from(b % 3 == 0)))
                .collect();
            let qa = QuantAct::from_parts(scales_a.clone(), codes_a.clone());
            let qb = QuantAct::from_parts(scales_b.clone(), codes_b.clone());
            let a = CodeTerms::new(&qa).expect("a admits the fixture");
            let b = CodeTerms::new(&qb).expect("b admits the fixture");
            for rows in 2..=NQ_BLOCK_MAX {
                // A stride one word past the block count leaves one word of slack on every
                // row, as an `inn` that is not a multiple of 32 does.
                let stride = blocks + rows % 2;
                let mut words: Vec<u32> =
                    (0..rows * stride).map(|_| next_u32(&mut state)).collect();
                if len % 32 != 0 {
                    for r in 0..rows {
                        words[r * stride + blocks - 1] |= !0u32 << (len % 32);
                    }
                }
                let mut got_a = vec![0i64; rows];
                let mut got_b = vec![0i64; rows];
                assert!(
                    a.selected_rows2(&b, &words, stride, rows, len, &mut got_a, &mut got_b),
                    "len {len} e {e} rows {rows}: the pair refused"
                );
                let mut want_a = vec![0i64; rows];
                let mut want_b = vec![0i64; rows];
                assert!(
                    code_select_rows_twin(
                        &codes_a,
                        &scales_a,
                        &words,
                        stride,
                        rows,
                        len,
                        &mut want_a
                    ),
                    "len {len} e {e} rows {rows}: the a twin refused"
                );
                assert!(
                    code_select_rows_twin(
                        &codes_b,
                        &scales_b,
                        &words,
                        stride,
                        rows,
                        len,
                        &mut want_b
                    ),
                    "len {len} e {e} rows {rows}: the b twin refused"
                );
                assert_eq!(got_a, want_a, "len {len} e {e} rows {rows}: column a");
                assert_eq!(got_b, want_b, "len {len} e {e} rows {rows}: column b");
            }
        }
    }
    // The pair entry's row-count guard runs before its stack scratch is indexed, so a count
    // outside the block is a refusal, not a panic, and it leaves both outputs alone.
    let codes: Vec<i8> = vec![1; 32];
    let scales: Vec<i64> = vec![1];
    let q = QuantAct::from_parts(scales, codes);
    let terms = CodeTerms::new(&q).expect("the fixture admits");
    let stage_a = Stage {
        wide: &[],
        terms: None,
        codes: Some(terms),
        ternary: None,
    };
    let stage_b = Stage {
        wide: &[],
        terms: None,
        codes: Some(CodeTerms::new(&q).expect("the fixture admits")),
        ternary: None,
    };
    let words = vec![u32::MAX; NQ_BLOCK_MAX + 1];
    let mut out_a = vec![0i128; NQ_BLOCK_MAX + 1];
    let mut out_b = vec![0i128; NQ_BLOCK_MAX + 1];
    assert!(!stage_a.dot_rows2(
        &stage_b,
        &words,
        1,
        NQ_BLOCK_MAX + 1,
        32,
        &mut out_a,
        &mut out_b
    ));
    assert!(!stage_a.dot_rows2(&stage_b, &words, 1, 1, 32, &mut out_a[..1], &mut out_b[..1]));
    assert!(!stage_a.dot_rows2(&stage_b, &words, 1, 2, 32, &mut out_a[..1], &mut out_b[..2]));
    assert_eq!(out_a, vec![0i128; NQ_BLOCK_MAX + 1]);
    assert_eq!(out_b, vec![0i128; NQ_BLOCK_MAX + 1]);
}

/// The blocked Q8 reader, its safe twin and the per-row entry must agree for every row count
/// the block admits, at every word boundary and at two block-scale heights, with a padded
/// stride and with the tail word's padding bits set. The blocked source shares one code load
/// and one shift load across the rows; that sharing must not move a single row's sum.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_blocked_code_source_equals_the_per_row_source() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut state = 0x5eed_b10c_0f17_1357u64;
    for len in [1usize, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000, 1023] {
        for e in [0u32, 40] {
            let blocks = len.div_ceil(32);
            let codes: Vec<i8> = (0..len)
                .map(|_| {
                    i8::try_from(i32::try_from(next_u32(&mut state) % 255).expect("byte") - 127)
                        .expect("[-127, 127]")
                })
                .collect();
            let scales: Vec<i64> = (0..blocks)
                .map(|b| 1i64 << (e + u32::from(b % 2 == 0) * 2))
                .collect();
            let q = QuantAct::from_parts(scales.clone(), codes.clone());
            let terms = CodeTerms::new(&q).expect("the code plan admits the fixture");
            for rows in 1..=NQ_BLOCK_MAX {
                // A stride one word past the block count leaves one word of slack on every
                // row, as an `inn` that is not a multiple of 32 does.
                let stride = blocks + rows % 2;
                let mut words: Vec<u32> =
                    (0..rows * stride).map(|_| next_u32(&mut state)).collect();
                if len % 32 != 0 {
                    for r in 0..rows {
                        words[r * stride + blocks - 1] |= !0u32 << (len % 32);
                    }
                }
                let want: Vec<i64> = (0..rows)
                    .map(|r| {
                        terms
                            .selected(&words[r * stride..], len)
                            .expect("the admitted plan is in range")
                    })
                    .collect();
                let mut twin = vec![0i64; rows];
                assert!(
                    code_select_rows_twin(&codes, &scales, &words, stride, rows, len, &mut twin),
                    "len {len} e {e} rows {rows}: the twin refused"
                );
                assert_eq!(twin, want, "len {len} e {e} rows {rows}: twin");
                let mut blocked = vec![0i64; rows];
                assert!(
                    terms.selected_rows(&words, stride, rows, len, &mut blocked),
                    "len {len} e {e} rows {rows}: the blocked source refused"
                );
                assert_eq!(blocked, want, "len {len} e {e} rows {rows}: blocked source");
            }
        }
    }
}

/// The equal-scale run path of the blocked reader against the per-row twin: one 32-block
/// group, a final group shorter than 32 whose blocks are the tail of the run path, a
/// one-block per-block tail after a full run, and a run that covers the whole row. The run
/// accumulates pair sums in `i16` before one shift per row, so every row's total must stay
/// the twin's.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_grouped_block_source_equals_the_per_row_source() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for len in [64usize, 1024, 1025, 2048, 2656, 4096] {
        for e in [0u32, 40] {
            let blocks = len.div_ceil(32);
            let codes: Vec<i8> = (0..len)
                .map(|_| {
                    i8::try_from(i32::try_from(next_u32(&mut state) % 255).expect("byte") - 127)
                        .expect("[-127, 127]")
                })
                .collect();
            // One scale per 32 blocks: 32 groups, the last possibly shorter, so the run path
            // covers every block without a per-block shift and the 33rd block is a tail.
            let scales: Vec<i64> = (0..blocks)
                .map(|b| 1i64 << (e + u32::from((b / 32) % 2 == 0) * 2))
                .collect();
            let q = QuantAct::from_parts(scales.clone(), codes.clone());
            let terms = CodeTerms::new(&q).expect("the code plan admits the fixture");
            assert_eq!(
                terms.group,
                32.min(blocks),
                "len {len} e {e}: the run is admitted"
            );
            for rows in 1..=NQ_BLOCK_MAX {
                let stride = blocks + rows % 2;
                let mut words: Vec<u32> =
                    (0..rows * stride).map(|_| next_u32(&mut state)).collect();
                if len % 32 != 0 {
                    for r in 0..rows {
                        words[r * stride + blocks - 1] |= !0u32 << (len % 32);
                    }
                }
                let mut want = vec![0i64; rows];
                assert!(
                    code_select_rows_twin(&codes, &scales, &words, stride, rows, len, &mut want),
                    "len {len} e {e} rows {rows}: the twin refused"
                );
                let mut blocked = vec![0i64; rows];
                assert!(
                    terms.selected_rows(&words, stride, rows, len, &mut blocked),
                    "len {len} e {e} rows {rows}: the blocked source refused"
                );
                assert_eq!(blocked, want, "len {len} e {e} rows {rows}: grouped source");
            }
        }
    }
}

/// A shorter `len` than the activation takes the per-row twin: the vector body reads full
/// 32-lane blocks, so a set bit past `len` would fold a code the twin never reaches. Every
/// bit through `len` is set and the codes in `[len, n)` are nonzero, so dropping the
/// `len == n` guard would change the result.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_short_length_falls_back_to_the_per_row_source() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let n = 100usize;
    let codes: Vec<i8> = (0..n)
        .map(|j| i8::try_from(i32::try_from(j % 11).expect("small") - 5).expect("code"))
        .collect();
    let scales: Vec<i64> = (0..n.div_ceil(32))
        .map(|b| 1i64 << i32::from(b % 2 != 0))
        .collect();
    let q = QuantAct::from_parts(scales.clone(), codes.clone());
    let terms = CodeTerms::new(&q).expect("the code plan admits the fixture");
    assert_eq!(terms.n, n);
    let len = 93usize;
    let blocks = len.div_ceil(32);
    for rows in 1..=NQ_BLOCK_MAX {
        let words = vec![u32::MAX; rows * blocks];
        let mut want = vec![0i64; rows];
        assert!(
            code_select_rows_twin(&codes, &scales, &words, blocks, rows, len, &mut want),
            "rows {rows}: the twin refused"
        );
        let mut got = vec![0i64; rows];
        assert!(
            terms.selected_rows(&words, blocks, rows, len, &mut got),
            "rows {rows}: the source refused"
        );
        assert_eq!(got, want, "rows {rows}: a short length stays bit-equal");
    }
}

/// The pooled entries are the single-column entries over a group: same pre-scale, same
/// quantization, same reader and the same accumulation order, so every column is equal bit
/// for bit at every group width. The fixture carries a sparse correction and a dense
/// residual, so both are compared too.
#[test]
fn the_pooled_readers_equal_the_per_column_readers() {
    let p = packed(12);
    let linear = NqLinear::from_packed(p.clone()).expect("decode");
    for k in [1usize, 2, 3, 7, 32, 33, 256] {
        let xs: Vec<Vec<i64>> = (0..k)
            .map(|c| {
                (0..p.inn)
                    .map(|j| ((j * 37 + c * 11 + 5) as i64 % 101 - 50) << 24)
                    .collect()
            })
            .collect();
        let refs: Vec<&[i64]> = xs.iter().map(Vec::as_slice).collect();
        let exact: Vec<Vec<i64>> = xs
            .iter()
            .map(|x| linear.project(x).expect("exact"))
            .collect();
        let q8: Vec<Vec<i64>> = xs
            .iter()
            .map(|x| linear.project_q8(x).expect("q8"))
            .collect();
        let ternary: Vec<Vec<i64>> = xs
            .iter()
            .map(|x| linear.project_ternary(x).expect("ternary"))
            .collect();
        assert_eq!(
            linear.project_pooled(&refs).expect("pooled exact"),
            exact,
            "exact, k {k}"
        );
        assert_eq!(
            linear.project_q8_pooled(&refs).expect("pooled q8"),
            q8,
            "q8, k {k}"
        );
        assert_eq!(
            linear
                .project_ternary_pooled(&refs)
                .expect("pooled ternary"),
            ternary,
            "ternary, k {k}"
        );
    }
}

/// Reports the pooled block reader's rate by row block on the `ffn` gate shape (3072×1024,
/// rank 736) at the prefill block's 228 columns; the rates are printed, not asserted, and
/// every arm must agree exactly with block 0.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "reports timing; run in release with --ignored --nocapture"]
fn the_pooled_block_rate_by_block() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        println!("avx2 unavailable; there is no blocked reader to time");
        return;
    }
    let (out, inn, rank, k) = (3072usize, 1024usize, 736usize, 228usize);
    let linear = NqLinear::from_packed(packed_shape(out, inn, rank)).expect("decode");
    let xs: Vec<Vec<i64>> = (0..k)
        .map(|c| {
            (0..inn)
                .map(|j| ((j * 37 + c * 11 + 5) as i64 % 101 - 50) << 24)
                .collect()
        })
        .collect();
    let refs: Vec<&[i64]> = xs.iter().map(Vec::as_slice).collect();
    let terms = (rank * inn + out * rank) as f64 * k as f64;
    println!(
        "pool width {}; {k} columns, {out}x{inn} r{rank}, {:.3} G terms/call",
        Pool::global().width(),
        terms / 1e9
    );
    let mut first: Option<Vec<Vec<i64>>> = None;
    for tile in [2usize, NQ_TILE_COLS] {
        for block in 0..=NQ_BLOCK_MAX {
            let mut ns = [0u128; 3];
            let mut got = Vec::new();
            for slot in &mut ns {
                let start = std::time::Instant::now();
                got = linear
                    .project_pooled_shape(&refs, Reader::Q8, block, tile)
                    .expect("q8 pooled block");
                *slot = start.elapsed().as_nanos();
            }
            match &first {
                None => first = Some(got),
                Some(want) => assert_eq!(
                    &got, want,
                    "tile {tile} block {block} disagrees with tile 2 block 0"
                ),
            }
            let mean = ns.iter().map(|&n| n as f64).sum::<f64>() / 3.0;
            let min = ns.iter().copied().min().unwrap_or(0) as f64;
            println!(
                "tile {tile} block {block}: {:8.2} ms (min {:8.2})  {:6.2} G terms/s",
                mean / 1e6,
                min / 1e6,
                terms / mean
            );
        }
    }
}

/// The pooled block selects the loop nesting, not the arithmetic: every block size from the
/// per-row order through [`NQ_BLOCK_MAX`], plus the clamp edges, reproduces the per-column
/// entries bit for bit for all three readers. The fixture carries a sparse correction and a
/// dense residual, and the group widths exercise a short and a wide column group.
#[test]
fn the_pooled_block_is_bit_equal_at_every_block() {
    let p = packed(12);
    let linear = NqLinear::from_packed(p.clone()).expect("decode");
    for k in [1usize, 7, 33] {
        let xs: Vec<Vec<i64>> = (0..k)
            .map(|c| {
                (0..p.inn)
                    .map(|j| ((j * 37 + c * 11 + 5) as i64 % 101 - 50) << 24)
                    .collect()
            })
            .collect();
        let refs: Vec<&[i64]> = xs.iter().map(Vec::as_slice).collect();
        let exact: Vec<Vec<i64>> = xs
            .iter()
            .map(|x| linear.project(x).expect("exact"))
            .collect();
        let q8: Vec<Vec<i64>> = xs
            .iter()
            .map(|x| linear.project_q8(x).expect("q8"))
            .collect();
        let ternary: Vec<Vec<i64>> = xs
            .iter()
            .map(|x| linear.project_ternary(x).expect("ternary"))
            .collect();
        // `0` is the per-row loop and a value past the register budget clamps, as the
        // environment switch parses them; every value between is a block of factor rows.
        // The column tile is a loop nesting like the row block: the eight-column wide pass
        // and the two-column pair give the same words, alone and together.
        for tile in [2usize, 5, NQ_TILE_COLS, NQ_TILE_COLS + 1] {
            for block in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, NQ_BLOCK_MAX + 5] {
                assert_eq!(
                    linear
                        .project_pooled_shape(&refs, Reader::Exact, block, tile)
                        .expect("pooled exact"),
                    exact,
                    "exact, k {k}, block {block}, tile {tile}"
                );
                assert_eq!(
                    linear
                        .project_pooled_shape(&refs, Reader::Q8, block, tile)
                        .expect("pooled q8"),
                    q8,
                    "q8, k {k}, block {block}, tile {tile}"
                );
                assert_eq!(
                    linear
                        .project_pooled_shape(&refs, Reader::Ternary, block, tile)
                        .expect("pooled ternary"),
                    ternary,
                    "ternary, k {k}, block {block}, tile {tile}"
                );
            }
        }
    }
}

/// The dense epilogue's arithmetic, written out in the test rather than called, and the
/// pooled wide tile's equality with the per-column entry on a linear with no salient column
/// and no residual layer. The `packed` fixture carries both corrections, so this is the only
/// test of the `k = 0`, `res_layers = 0` branch the 0.6B pack takes.
#[test]
fn the_dense_epilogue_rounds_the_scaled_dot() {
    for &dot in &[
        0i128,
        1,
        -1,
        3,
        -3,
        1 << 40,
        -(1 << 40),
        (1 << 62) - 1,
        i128::from(i64::MAX),
        i128::from(i64::MIN),
    ] {
        for &s in &[0i64, 1, -1, 1 << 32, 3 << 30, -(5 << 28)] {
            let want = i64::try_from((dot * i128::from(s) + (1_i128 << 31)) >> 32).ok();
            assert_eq!(project_scaled(dot, s), want, "dot {dot}, s {s}");
        }
    }
    assert_eq!(project_scaled(i128::MAX, 3), None, "product refuses");
    assert_eq!(
        project_scaled(i128::MAX >> 1, 2),
        None,
        "rounding term refuses"
    );
    let dense = packed_dense(37, 29, 23);
    let linear = NqLinear::from_packed(dense.clone()).expect("decode");
    // The pooled body gives each participant `ceil(k / width)` columns and takes the wide U
    // loop only when a band holds eight, so `NQ_TILE_COLS × width` is the first count that
    // reaches the hoisted dense branch; 1, 7 and 33 exercise the per-column fallback's early
    // return.
    let wide = NQ_TILE_COLS * crate::engine::chart::pool::width_global().max(1);
    for k in [1usize, 7, 33, wide] {
        let xs: Vec<Vec<i64>> = (0..k)
            .map(|c| {
                (0..dense.inn)
                    .map(|j| ((j * 37 + c * 11 + 5) as i64 % 101 - 50) << 24)
                    .collect()
            })
            .collect();
        let refs: Vec<&[i64]> = xs.iter().map(Vec::as_slice).collect();
        let q8: Vec<Vec<i64>> = xs
            .iter()
            .map(|x| linear.project_q8(x).expect("q8"))
            .collect();
        for tile in [2usize, NQ_TILE_COLS] {
            for block in [0usize, 3, 8] {
                assert_eq!(
                    linear
                        .project_pooled_shape(&refs, Reader::Q8, block, tile)
                        .expect("pooled q8"),
                    q8,
                    "dense, k {k}, block {block}, tile {tile}"
                );
            }
        }
    }
}

/// The 32-row and 64-row repacked 4-bit nibble LUT kernels equal `code_select_rows_twin` bit for
/// bit across aligned equal-scale runs, ungrouped per-block scales, odd block counts (such as 63
/// blocks = 2016), both exponent bases, extreme `±127` codes, and reject `len < n`.
#[test]
fn the_lut_32row_repacked_source_equals_the_per_row_source() {
    use super::lut::{RepackedPlane, NQ_LUT_ROWS};
    use crate::engine::chart::QuantAct;
    let mut seed = 0x51A7_16F0_CAFE_BABEu64;
    for &len in &[32usize, 64, 96, 100, 1024, 1025, 2016, 2048, 2656, 4096] {
        let blocks = len.div_ceil(32);
        let codes: Vec<i8> = (0..len)
            .map(|i| {
                let r = (next_u32(&mut seed) % 255) as i32 - 127;
                if i % 17 == 0 {
                    127
                } else if i % 19 == 0 {
                    -127
                } else {
                    r as i8
                }
            })
            .collect();
        for &grouped in &[true, false] {
            for &base_e in &[0u32, 32] {
                let scales: Vec<i64> = (0..blocks)
                    .map(|b| {
                        let e = if grouped {
                            base_e + ((b / NQ_ACT_GROUP) % 5) as u32
                        } else {
                            base_e + (b % 5) as u32
                        };
                        1i64 << e
                    })
                    .collect();
                let q = QuantAct::from_parts(scales, codes.clone());
                let terms = CodeTerms::with_lut(&q).expect("admitted");
                assert!(terms.lut.is_some() || !terms.vector);
                let stride = blocks + 1;
                let words: Vec<u32> = (0..NQ_LUT_ROWS * stride)
                    .map(|_| next_u32(&mut seed))
                    .collect();
                let repacked = RepackedPlane::from_words(&words, NQ_LUT_ROWS, stride, blocks);
                let panel = repacked.panel(0).expect("panel 0");
                let mut got = [0i64; NQ_LUT_ROWS];
                let mut want = [0i64; NQ_LUT_ROWS];
                assert!(code_select_rows_twin(
                    &terms.codes,
                    terms.scales,
                    &words,
                    stride,
                    NQ_LUT_ROWS,
                    len,
                    &mut want,
                ));
                if terms.vector && terms.lut.is_some() {
                    assert!(terms.selected_repacked_32(panel, len, &mut got));
                    assert_eq!(
                        got, want,
                        "32-row repacked LUT mismatch: len={len}, grouped={grouped}, base_e={base_e}"
                    );
                    // The pair kernel is the same arithmetic over two panels; the twin's 64 rows
                    // are the two 32-row panels' rows, so the pair must match them bit for bit.
                    let rows = 2 * NQ_LUT_ROWS;
                    let words64: Vec<u32> =
                        (0..rows * stride).map(|_| next_u32(&mut seed)).collect();
                    let plane64 = RepackedPlane::from_words(&words64, rows, stride, blocks);
                    let pair = plane64.panel_pair(0).expect("panel pair 0");
                    let mut got64 = [0i64; 2 * NQ_LUT_ROWS];
                    let mut want64 = [0i64; 2 * NQ_LUT_ROWS];
                    assert!(code_select_rows_twin(
                        &terms.codes,
                        terms.scales,
                        &words64,
                        stride,
                        rows,
                        len,
                        &mut want64,
                    ));
                    assert!(terms.selected_repacked_64(pair, len, &mut got64));
                    assert_eq!(
                        got64, want64,
                        "64-row repacked LUT mismatch: len={len}, grouped={grouped}, base_e={base_e}"
                    );
                }
            }
        }
    }
    // Short-length guard: `len < n` must be refused by `selected_repacked_32` so the caller
    // falls back to the exact per-row twin.
    let n = 100usize;
    let len = 93usize;
    let blocks = n.div_ceil(32);
    let codes: Vec<i8> = (0..n).map(|i| ((i % 127) as i8) + 1).collect();
    let scales = vec![1i64 << 10; blocks];
    let q = QuantAct::from_parts(scales, codes);
    let terms = CodeTerms::with_lut(&q).expect("admitted");
    let words: Vec<u32> = vec![u32::MAX; NQ_LUT_ROWS * blocks];
    let repacked = RepackedPlane::from_words(&words, NQ_LUT_ROWS, blocks, blocks);
    let panel = repacked.panel(0).expect("panel 0");
    let mut got = [0i64; NQ_LUT_ROWS];
    assert!(!terms.selected_repacked_32(panel, len, &mut got));
}

/// Shared-`V` `[q, k, v]` projection equals three independent projections bit for bit across both
/// 32-row repacked panels and `< 32` remainder tails.
#[test]
fn shared_qkv_equals_three_separate_projections() {
    let pq = packed_dense(64, 96, 64);
    let mut pk = packed_dense(40, 96, 64);
    let mut pv = packed_dense(32, 96, 64);
    pk.v = pq.v.clone();
    pk.s_pre = pq.s_pre.clone();
    pk.s_mid = pq.s_mid.clone();
    pk.shared = true;
    pv.v = pq.v.clone();
    pv.s_pre = pq.s_pre.clone();
    pv.s_mid = pq.s_mid.clone();
    pv.shared = true;

    let q = NqLinear::from_packed(pq).expect("q");
    let k = NqLinear::from_packed(pk).expect("k");
    let v = NqLinear::from_packed(pv).expect("v");
    assert!(q.shares_v_with(&k));
    assert!(q.shares_v_with(&v));

    let x: Vec<i64> = (0..96)
        .map(|i| ((i64::from(i) * 17) % 101 - 50) << 24)
        .collect();
    for mode in [
        crate::engine::KernelMode::Exact,
        crate::engine::KernelMode::Q8Act,
    ] {
        let got = NqLinear::project_qkv_shared(&q, &k, &v, &x, mode)
            .expect("shared")
            .expect("eligible");
        let want = match mode {
            crate::engine::KernelMode::Exact => [
                q.project(&x).expect("q"),
                k.project(&x).expect("k"),
                v.project(&x).expect("v"),
            ],
            _ => [
                q.project_q8(&x).expect("q"),
                k.project_q8(&x).expect("k"),
                v.project_q8(&x).expect("v"),
            ],
        };
        assert_eq!(got, want, "shared qkv mismatch for {mode:?}");
    }
}

/// The fused zero-allocation Q8 prologue equals `mul_q32` + `nq_act` + `CodeTerms::with_lut` bit
/// for bit across ragged lengths, zero groups, negative values, both with and without `s_pre`, and
/// propagates `s_pre` overflow identically.
#[test]
fn fused_prologue_equals_code_terms_with_lut() {
    use super::lut::{RepackedPlane, NQ_LUT_ROWS};
    use super::prologue::{prepare_q8_stage, StageScratch};
    let mut seed = 0xF05E_D001_CAFE_9876u64;
    let mut t_buf = Vec::new();
    let mut scratch = StageScratch::default();
    for &n in &[1usize, 3, 31, 32, 33, 93, 100, 1024, 1025, 2528, 4096] {
        let blocks = n.div_ceil(32);
        let mut x: Vec<i64> = (0..n)
            .map(|i| {
                // Include an all-zero group when `n >= 2048` to exercise the `s == 0` branch.
                if n >= 2048 && (1024..2048).contains(&i) {
                    0
                } else {
                    (i64::from(next_u32(&mut seed) % 200_001) - 100_000) << 18
                }
            })
            .collect();
        if n >= 4 {
            x[0] = 0;
        }
        let s_pre: Vec<i64> = (0..n)
            .map(|_| (i64::from(next_u32(&mut seed) % 8193) - 4096) << 21)
            .collect();
        for with_pre in [false, true] {
            let scaled: Vec<i64> = if with_pre {
                x.iter()
                    .zip(&s_pre)
                    .map(|(&a, &b)| mul_q32(a, b).expect("mul"))
                    .collect()
            } else {
                x.clone()
            };
            let q_ref = nq_act(&scaled).expect("nq_act");
            let ct_ref = CodeTerms::with_lut(&q_ref).expect("CodeTerms::with_lut");
            let view = prepare_q8_stage(
                &x,
                with_pre.then_some(s_pre.as_slice()),
                &mut t_buf,
                &mut scratch,
            )
            .expect("no overflow");
            if !ct_ref.vector {
                continue;
            }
            let view = view.expect("admitted");
            assert_eq!(
                view.codes,
                ct_ref.codes.as_slice(),
                "codes n={n} pre={with_pre}"
            );
            assert_eq!(view.scales, ct_ref.scales, "scales n={n} pre={with_pre}");
            assert_eq!(
                view.shift_vecs,
                ct_ref.shift_vecs.as_slice(),
                "shifts n={n}"
            );
            assert_eq!(view.e_min, ct_ref.e_min, "e_min n={n}");
            assert_eq!(view.sum, ct_ref.sum, "sum n={n} pre={with_pre}");
            assert_eq!(view.group, ct_ref.group, "group n={n}");
            // Verify the LUT entries themselves by running a 64-row repacked dot against the twin.
            let rows = 2 * NQ_LUT_ROWS;
            let words: Vec<u32> = (0..rows * blocks).map(|_| next_u32(&mut seed)).collect();
            let repacked = RepackedPlane::from_words(&words, rows, blocks, blocks);
            let mut got = [0i128; 2 * NQ_LUT_ROWS];
            let count = view.dot_tile(&repacked, &words, blocks, 0, rows, n, &mut got);
            assert_eq!(count, rows);
            let mut want_sel = [0i64; 2 * NQ_LUT_ROWS];
            assert!(code_select_rows_twin(
                &ct_ref.codes,
                ct_ref.scales,
                &words,
                blocks,
                rows,
                n,
                &mut want_sel,
            ));
            for r in 0..rows {
                let want = i128::from(ct_ref.sum) - 2 * i128::from(want_sel[r]);
                assert_eq!(got[r], want, "dot mismatch row={r} n={n} pre={with_pre}");
            }
        }
    }
    // `s_pre` overflow must return `Err(NqError::Overflow)`.
    let x_ovf = vec![i64::MAX; 32];
    let sp_ovf = vec![1i64 << 40; 32];
    let err = prepare_q8_stage(&x_ovf, Some(&sp_ovf), &mut t_buf, &mut scratch);
    assert!(matches!(err, Err(NqError::Overflow)));
}
