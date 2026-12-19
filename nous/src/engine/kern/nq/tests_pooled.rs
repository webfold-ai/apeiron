//! Pooled, tile, and residual tests for `NanoQuant` sign-rank kernels.

use super::*;

/// The scratch arm that allocates is the same body as the one that retains: a cap of zero
/// refuses the thread's planes for every width, and the output equals the retained arm's and
/// the single-column oracle's. The retained arm's reuse across calls (and its growth from
/// `k = 1` to `k = 33`) is `the_pooled_block_is_bit_equal_at_every_block`'s.
#[test]
fn the_allocating_arm_matches_the_retained_arm() {
    let p = packed(12);
    let linear = NqLinear::from_packed(p.clone()).expect("decode");
    // Empty this thread's planes first, so the first cap-0 call is the only writer: a cap-0
    // call that took the retained arm would grow them to k = 33's shape and fail the length
    // assertion, whatever ran on this thread before. Descending widths then leave the k = 33
    // words in place for the k = 7 and k = 1 calls, so a word inside the call's prefix that a
    // stage fails to overwrite shows as a difference from the oracle.
    PLANES.with(|planes| {
        let mut planes = planes.borrow_mut();
        planes.t.clear();
        planes.z.clear();
    });
    for k in [33usize, 7, 1] {
        // The words depend on `k` as well as on `(c, j)`: when the k = 33 call leaves its
        // words in the retained planes, a k = 7 or k = 1 stage that skips a write reads a
        // different word than its own oracle, not the same word the larger call wrote.
        let xs: Vec<Vec<i64>> = (0..k)
            .map(|c| {
                (0..p.inn)
                    .map(|j| ((j * 37 + c * 11 + k * 13 + 5) as i64 % 101 - 50) << 24)
                    .collect()
            })
            .collect();
        let refs: Vec<&[i64]> = xs.iter().map(Vec::as_slice).collect();
        let exact: Vec<Vec<i64>> = xs
            .iter()
            .map(|x| linear.project(x).expect("exact"))
            .collect();
        for reader in [Reader::Exact, Reader::Q8, Reader::Ternary] {
            // Cap 0 first: at k = 33 the planes are still empty, so taking the retained arm
            // would grow them and fail the assertion.
            let before = PLANES.with(|p| (p.borrow().t.len(), p.borrow().z.len()));
            let allocated = linear
                .project_pooled_capped(&refs, reader, 8, NQ_TILE_COLS, 0)
                .expect("allocated");
            let after = PLANES.with(|p| (p.borrow().t.len(), p.borrow().z.len()));
            assert_eq!(before, after, "cap 0 must not grow the thread's planes");
            // A cap that straddles the two planes (`z_len <= cap < t_len`) must still
            // allocate: a `||` in the cap test takes the retained arm here, and the planes
            // are still empty at k = 33. The 0.6B shapes have `inn > rank`, so the straddle
            // exists.
            let z_len = k * p.rank;
            let straddle_before = PLANES.with(|p| (p.borrow().t.len(), p.borrow().z.len()));
            let straddled = linear
                .project_pooled_capped(&refs, reader, 8, NQ_TILE_COLS, z_len)
                .expect("straddled");
            let straddle_after = PLANES.with(|p| (p.borrow().t.len(), p.borrow().z.len()));
            assert_eq!(
                straddle_before, straddle_after,
                "a cap between z_len and t_len must allocate"
            );
            assert_eq!(straddled, allocated, "k {k}, {reader:?}, straddled cap");
            let retained = linear
                .project_pooled_capped(&refs, reader, 8, NQ_TILE_COLS, PLANE_CAP)
                .expect("retained");
            assert_eq!(retained, allocated, "k {k}, {reader:?}");
            if reader == Reader::Exact {
                assert_eq!(allocated, exact, "k {k}, exact");
            }
        }
        // `project_pooled_shape` must pass `PLANE_CAP`, not a hardcoded cap: with the thread's
        // planes emptied, the production entry has to grow them to this call's shape.
        if k == 33 {
            PLANES.with(|planes| {
                let mut planes = planes.borrow_mut();
                planes.t.clear();
                planes.z.clear();
            });
            let pooled = linear
                .project_pooled_shape(&refs, Reader::Exact, 8, NQ_TILE_COLS)
                .expect("shape");
            assert_eq!(pooled, exact, "k {k}, shape");
            let (t_len, z_len) = PLANES.with(|p| (p.borrow().t.len(), p.borrow().z.len()));
            assert_eq!(
                (t_len, z_len),
                (k * p.inn, k * p.rank),
                "the production cap retains this shape"
            );
        }
    }
}

/// `grow_to` reserves the exact shortfall, so a plane's capacity is the length it was grown
/// to, not twice it: the retention bound is the cap, not the allocator's doubling.
#[test]
fn grow_to_reserves_exactly_the_length() {
    let mut v: Vec<i64> = Vec::new();
    grow_to(&mut v, 10);
    assert_eq!((v.len(), v.capacity()), (10, 10));
    grow_to(&mut v, 4);
    assert_eq!((v.len(), v.capacity()), (10, 10));
    grow_to(&mut v, 20);
    assert_eq!((v.len(), v.capacity()), (20, 20));
}

/// The environment switch's parse: `0` is the per-row order, a block up to the register budget
/// is kept, a larger value clamps, and an absent or malformed value is the default.
#[test]
fn the_block_switch_parses_the_per_row_order_and_the_clamp() {
    assert_eq!(parse_block(None), NQ_BLOCK);
    assert_eq!(parse_block(Some("")), NQ_BLOCK);
    assert_eq!(parse_block(Some("x")), NQ_BLOCK);
    assert_eq!(parse_block(Some("-1")), NQ_BLOCK);
    assert_eq!(parse_block(Some("0")), 0);
    assert_eq!(parse_block(Some(" 1 ")), 1);
    assert_eq!(parse_block(Some("4")), 4);
    assert_eq!(parse_block(Some("8")), NQ_BLOCK_MAX);
    assert_eq!(parse_block(Some("9")), NQ_BLOCK_MAX);
    assert_eq!(parse_block(Some("999999999999999999999")), NQ_BLOCK);
}

/// The column dial: the default is the wide tile, a value at or above it is the tile, and
/// everything else keeps the two-column pair.
#[test]
fn the_column_switch_parses_the_pair_and_the_tile() {
    assert_eq!(parse_cols(None), NQ_TILE_COLS);
    assert_eq!(parse_cols(Some("")), NQ_TILE_COLS);
    assert_eq!(parse_cols(Some("x")), NQ_TILE_COLS);
    assert_eq!(parse_cols(Some("0")), 2);
    assert_eq!(parse_cols(Some(" 2 ")), 2);
    assert_eq!(parse_cols(Some("5")), 2);
    assert_eq!(parse_cols(Some("8")), NQ_TILE_COLS);
    assert_eq!(parse_cols(Some("64")), NQ_TILE_COLS);
    assert_eq!(parse_cols(Some("999999999999999999999")), NQ_TILE_COLS);
}

/// The served pack has no residual layer and no sparse correction: the pooled reader must
/// skip the `x` stage and still equal the single-column reader.
#[test]
fn the_pooled_reader_skips_the_x_stage_without_a_residual() {
    let mut p = packed(14);
    p.res_layers = 0;
    p.res.clear();
    p.s_res.clear();
    p.salient_idx.clear();
    p.salient.clear();
    let linear = NqLinear::from_packed(p.clone()).expect("decode");
    let xs: Vec<Vec<i64>> = (0..33)
        .map(|c| {
            (0..p.inn)
                .map(|j| (((j * 17 + c * 7) % 61) as i64 - 30) << 25)
                .collect()
        })
        .collect();
    let refs: Vec<&[i64]> = xs.iter().map(Vec::as_slice).collect();
    let single: Vec<Vec<i64>> = xs
        .iter()
        .map(|x| linear.project_q8(x).expect("q8"))
        .collect();
    assert_eq!(linear.project_q8_pooled(&refs).expect("pooled q8"), single);
    // The group's widths are checked before the arithmetic: the whole call refuses.
    let short = &xs[0][..p.inn - 1];
    assert!(matches!(
        linear.project_q8_pooled(&[refs[0], short]),
        Err(NqError::Shape { .. })
    ));
}

#[test]
fn the_wide_accumulator_agrees_when_the_bound_leaves_i64() {
    // Unit scales, sign planes all `-1`, and an alternating activation that cancels inside
    // `V`: `z` is one 2^60 term, the `U` sum is 23·2^60 (past `i64`), and the 2^-8 post-scale
    // brings the output back. `29·2^60` is past `i64`, so both wide sources run.
    let mut p = packed(4);
    p.v.fill(0);
    p.u.fill(0);
    p.s_pre.fill(bf16_bits(1.0));
    p.s_mid.fill(bf16_bits(1.0));
    p.s_post.fill(bf16_bits(1.0 / 256.0));
    p.salient.fill(0);
    p.res_layers = 0;
    p.res.clear();
    p.s_res.clear();
    let linear = NqLinear::from_packed(p.clone()).expect("decode");
    let x: Vec<i64> = (0..p.inn)
        .map(|i| {
            if i % 2 == 0 {
                1i64 << 60
            } else {
                -(1i64 << 60)
            }
        })
        .collect();
    assert_eq!(linear.project(&x).expect("project"), sequential(&p, &x));
    let refs = [x.as_slice(), x.as_slice()];
    let want = vec![
        linear.project(&x).expect("per-column a"),
        linear.project(&x).expect("per-column b"),
    ];
    assert_eq!(linear.project_pooled(&refs).expect("pooled"), want);
}

#[test]
fn wrong_width_and_bad_scale_refuse() {
    let mut p = packed(2);
    let linear = NqLinear::from_packed(p.clone()).expect("decode");
    assert!(matches!(
        linear.project(&[0; 28]),
        Err(NqError::Shape { x: 28, n_in: 29 })
    ));
    p.s_pre[0] = 0x7f80; // +inf
    assert!(matches!(
        NqLinear::from_packed(p),
        Err(NqError::Scale { .. })
    ));
}

#[test]
fn a_single_sign_flip_moves_the_output() {
    let p = packed(3);
    let linear = NqLinear::from_packed(p.clone()).expect("decode");
    let x: Vec<i64> = (0..p.inn).map(|i| (i as i64 + 1) << 26).collect();
    let a = linear.project(&x).expect("a");
    let mut q = p;
    q.u[0] ^= 1;
    let b = NqLinear::from_packed(q)
        .expect("decode")
        .project(&x)
        .expect("b");
    assert_ne!(a, b);
}

#[test]
fn a_residual_sign_flip_moves_the_output() {
    let p = packed(6);
    assert_eq!(p.res_layers, 1);
    let linear = NqLinear::from_packed(p.clone()).expect("decode");
    let x: Vec<i64> = (0..p.inn).map(|i| (i as i64 + 1) << 26).collect();
    let a = linear.project(&x).expect("a");
    let mut q = p;
    q.res[0] ^= 1;
    let b = NqLinear::from_packed(q)
        .expect("decode")
        .project(&x)
        .expect("b");
    assert_ne!(a, b);
}

/// The vector source and the scalar macro must agree at every boundary: empty, below one
/// word, one word, one word plus a bit, several words, and a word count that leaves a
/// partial tail. The padding bits of the tail are then set and both must still agree.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_vector_source_equals_the_scalar_source() {
    if !std::arch::is_x86_feature_detected!("avx2")
        || !std::arch::is_x86_feature_detected!("popcnt")
    {
        return;
    }
    let mut state = 0x5eed_0f17_1234_9876u64;
    for len in [0usize, 1, 31, 32, 33, 64, 127, 128, 1000] {
        let t: Vec<i64> = (0..len)
            .map(|_| i64::from(next_u32(&mut state) as i32))
            .collect();
        let mut words: Vec<u32> = (0..len.div_ceil(32))
            .map(|_| next_u32(&mut state))
            .collect();
        let scalar = sign_dot!(&t, &words, len, i64);
        // SAFETY: AVX2 is detected above and `t.len() == len`.
        let vector = unsafe { sign_dot_avx2(&t, &words, len) };
        assert_eq!(scalar, vector, "len {len}");
        if len % 32 != 0 {
            *words.last_mut().expect("a partial word") |= !0u32 << (len % 32);
        }
        let padded_scalar = sign_dot!(&t, &words, len, i64);
        // SAFETY: as above.
        let padded_vector = unsafe { sign_dot_avx2(&t, &words, len) };
        assert_eq!(
            scalar, padded_scalar,
            "len {len}: padding moved the scalar sum"
        );
        assert_eq!(
            padded_scalar, padded_vector,
            "len {len}: padding moved only the vector sum"
        );
    }
}

/// The byte-plane source's safe twin: the same four signed digits and the same
/// `Σ t − 2·Σ_{bit=1} t`, folded term by term in `i64` without an intrinsic. The vector
/// source's `i32` lane grouping is exact under `lane_sums_fit`, so the two fold one sum.
fn sign_dot_planes_twin(t: &[i64], words: &[u32], len: usize) -> i64 {
    let planes = BytePlanes::of(&t[..len]).expect("four digits");
    let mut sum = 0i64;
    let mut selected = 0i64;
    let mut i = 0usize;
    while i < len {
        let mut term = 0i64;
        let mut b = 0usize;
        while b < 4 {
            term += i64::from(planes.plane[b][i] as i8) << (8 * b);
            b += 1;
        }
        assert_eq!(term, t[i], "digits of term {i}");
        sum += term;
        selected += term * i64::from((words[i / 32] >> (i % 32)) & 1);
        i += 1;
    }
    sum - 2 * selected
}

/// The byte-plane source, its safe twin and the scalar macro must agree at every boundary:
/// empty, below one word, one word, one word plus a bit, several words, and a partial tail,
/// at three term scales up to the four-digit edge. The tail word's padding bits are then set
/// and all three must still agree.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_plane_source_equals_the_scalar_source() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut state = 0x5eed_1234_0f17_abcd_u64;
    for len in [
        0usize, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 1000, 1023,
    ] {
        assert!(lane_sums_fit(len), "len {len}");
        for bound in [1i64 << 8, 1 << 20, 2_139_062_143] {
            let t: Vec<i64> = (0..len)
                .map(|_| i64::from(next_u32(&mut state) as i32) % bound)
                .collect();
            let mut words: Vec<u32> = (0..len.div_ceil(32))
                .map(|_| next_u32(&mut state))
                .collect();
            let planes = BytePlanes::of(&t).expect("four digits");
            let padded = |words: &[u32]| {
                let scalar = sign_dot!(&t, words, len, i64);
                let twin = sign_dot_planes_twin(&t, words, len);
                let sum = t.iter().copied().sum();
                // SAFETY: AVX2 is detected above, `t.len() == len`, `words` covers `len`
                // bits, and `planes` splits every term into four digits.
                let vector = unsafe { sign_dot_planes_avx2(&t, &planes, sum, words, len) };
                assert_eq!(scalar, twin, "len {len} bound {bound}: twin");
                assert_eq!(scalar, vector, "len {len} bound {bound}: plane source");
            };
            padded(&words);
            if len % 32 != 0 {
                *words.last_mut().expect("a partial word") |= !0u32 << (len % 32);
            }
            padded(&words);
        }
    }
}

/// The Q8 reader's safe twin, its AVX2 body and the existing sign dot over the dequantized
/// codes must agree at every boundary, at block scales from `2^0` to `2^42`. The tail word's
/// padding bits are then set and all three must still agree.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_code_source_equals_the_scalar_source() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut state = 0x5eed_c0de_0f17_2468u64;
    for len in [
        0usize, 1, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000, 1023,
    ] {
        for e in [0u32, 1, 12, 40] {
            let blocks = len.div_ceil(32);
            let codes: Vec<i8> = (0..len)
                .map(|_| {
                    i8::try_from(i32::try_from(next_u32(&mut state) % 255).expect("byte") - 127)
                        .expect("[-127, 127]")
                })
                .collect();
            // Adjacent blocks differ by four exponents, so the normalized shifts are
            // exercised on every length, not only the long ones.
            let scales: Vec<i64> = (0..blocks)
                .map(|b| 1i64 << (e + u32::from(b % 2 == 0) * 2))
                .collect();
            let mut words: Vec<u32> = (0..blocks).map(|_| next_u32(&mut state)).collect();
            let q = QuantAct::from_parts(scales.clone(), codes.clone());
            let terms = CodeTerms::new(&q).expect("the code plan admits the fixture");
            let run = |words: &[u32]| {
                let selected = code_select_twin(&codes, &scales, words, len);
                // The exact sign dot over the dequantized codes, and the activation total the
                // selection is subtracted from: `Σ x̂ − 2·selected`.
                let t: Vec<i64> = (0..len)
                    .map(|j| scales[j / 32] * i64::from(codes[j]))
                    .collect();
                let exact = i128::from(sign_dot!(&t, words, len, i64));
                let sum: i128 = t.iter().map(|&v| i128::from(v)).sum();
                // SAFETY: AVX2 is detected above; `terms.codes` is the reader's copy zero-
                // padded to `blocks·32`, `words` covers `len` bits, and `terms` was admitted
                // by `CodeTerms::new`.
                let vector = unsafe {
                    code_select_avx2(
                        &terms.codes,
                        &scales,
                        &terms.shift_vecs,
                        terms.e_min,
                        words,
                        len,
                    )
                    .expect("the admitted plan is in range")
                };
                assert_eq!(
                    sum - 2 * selected,
                    exact,
                    "len {len} e {e}: selection vs the dequantized dot"
                );
                assert_eq!(
                    vector,
                    i64::try_from(selected).expect("fits"),
                    "len {len} e {e}: vector"
                );
            };
            run(&words);
            if len % 32 != 0 {
                *words.last_mut().expect("a partial word") |= !0u32 << (len % 32);
            }
            run(&words);
        }
    }
}

/// The Q8 projection runs off the exact reader and stays inside [`Q8_REL_BOUND`] on the
/// fixture: the q8 route is visible (the deviation is nonzero) and a route mix-up is not.
#[test]
fn q8_projection_is_within_the_bound_of_exact() {
    let p = packed(11);
    let linear = NqLinear::from_packed(p.clone()).expect("decode");
    let x: Vec<i64> = (0..p.inn)
        .map(|i| ((i as i64 * 37 + 11) % 101 - 50) << 24)
        .collect();
    let exact = linear.project(&x).expect("exact");
    let q8 = linear.project_q8(&x).expect("q8");
    let mut max_dev = 0u64;
    let mut max_abs = 0u64;
    for (a, b) in exact.iter().zip(&q8) {
        max_dev = max_dev.max(a.abs_diff(*b));
        max_abs = max_abs.max(a.unsigned_abs());
    }
    assert!(max_dev > 0, "the Q8 reader was bit-identical to exact");
    assert!(
        max_dev.saturating_mul(Q8_REL_BOUND) <= max_abs,
        "max deviation {max_dev} words against |y| {max_abs}, bound 1/{Q8_REL_BOUND}"
    );
}

/// The 64-term ternary twin against the term-by-term sum over the boundary lengths. `p` and
/// `n` are disjoint and masked to `len`; `w` keeps arbitrary padding above `len`, which the
/// masks make irrelevant. The lengths land on the word and block boundaries and on the
/// multiword tail.
#[test]
fn the_ternary_block_equals_the_term_sum() {
    let mut state = 0x5eed_7e12_0f17_9abcu64;
    for len in [
        0usize, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000, 1023,
    ] {
        let blocks = len.div_ceil(64);
        let mut p = vec![0u64; blocks];
        let mut n = vec![0u64; blocks];
        let mut w = vec![0u64; blocks];
        for b in 0..blocks {
            for j in 0..64 {
                match next_u32(&mut state) % 3 {
                    1 => p[b] |= 1u64 << j,
                    2 => n[b] |= 1u64 << j,
                    _ => {}
                }
            }
            w[b] = u64::from(next_u32(&mut state)) | (u64::from(next_u32(&mut state)) << 32);
        }
        if len % 64 != 0 {
            let keep = (1u64 << (len % 64)) - 1;
            let last = blocks - 1;
            p[last] &= keep;
            n[last] &= keep;
        }
        let mut got = 0i128;
        let mut b = 0usize;
        while b < blocks {
            got += i128::from(ternary_block(w[b], p[b], n[b]));
            b += 1;
        }
        let mut want = 0i128;
        let mut i = 0usize;
        while i < len {
            let (b, j) = (i / 64, i % 64);
            let trit = i128::from((p[b] >> j) & 1) - i128::from((n[b] >> j) & 1);
            let sign = 1 - 2 * i128::from((w[b] >> j) & 1);
            want += sign * trit;
            i += 1;
        }
        assert_eq!(got, want, "len {len}");
    }
}

/// A trit-exact activation through the whole staged product: unit scales, every `V`/`U` row a
/// single sign bit, one `x` word `+2^26` and the rest zero. Its ternary code is `±64` at
/// `S = 2^20`, so the dropped residual is zero; every `V` output is that one word with a sign,
/// so the second stage's activation is trit-exact too. Both readers must agree word for word.
/// This checks the masks, the level shift, the block and tail boundaries, and the wiring of
/// both dot stages.
#[test]
fn the_ternary_projection_equals_the_exact_reader_on_trit_exact_words() {
    let (out, inn, rank) = (8usize, 130usize, 9usize);
    let mut state = 0x5eed_7e12_0f17_c0deu64;
    let v_words = inn.div_ceil(32);
    let u_words = rank.div_ceil(32);
    let mut v = vec![0u32; rank * v_words];
    for k in 0..rank {
        let j = (next_u32(&mut state) as usize) % inn;
        v[k * v_words + j / 32] |= 1u32 << (j % 32);
    }
    let mut u = vec![0u32; out * u_words];
    for i in 0..out {
        let k = (next_u32(&mut state) as usize) % rank;
        u[i * u_words + k / 32] |= 1u32 << (k % 32);
    }
    let p = PackedLinear {
        layer: 0,
        kind: 0,
        out,
        inn,
        rank,
        u: u.into(),
        v: v.into(),
        s_pre: vec![bf16_bits(1.0); inn].into(),
        s_mid: vec![bf16_bits(1.0); rank].into(),
        s_post: vec![bf16_bits(1.0); out].into(),
        salient_idx: Vec::<u32>::new().into(),
        salient: Vec::<u16>::new().into(),
        res_layers: 0,
        shared: false,
        res: Vec::<u32>::new().into(),
        s_res: Vec::<u16>::new().into(),
    };
    let linear = NqLinear::from_packed(p).expect("decode");
    // One nonzero input word: every `V` row then reads `±a` (one term, so no residual), and
    // every entry of the second stage's activation `z` is one of those `V` outputs, so the
    // sign-only reader is exact there too. A dense `x` breaks the premise: stage 2's
    // activation is `Σx − 2x_j` (3–7 words here), whose ternary code carries a nonzero
    // residual that this reader deliberately drops.
    let a = 1i64 << 26;
    let mut x = vec![0i64; inn];
    x[(next_u32(&mut state) as usize) % inn] = a;
    let exact = linear.project(&x).expect("exact");
    let ternary = linear.project_ternary(&x).expect("ternary");
    assert!(
        exact.iter().any(|&v| v != 0),
        "the fixture must exercise a nonzero output"
    );
    assert_eq!(exact, ternary);
}

/// The four-digit split is exact up to `2,139,062,143` and down to `−2,155,905,152`, refuses
/// the next value, and a refused split leaves the dispatch on the `i64`-lane source, which
/// still equals the macro.
#[test]
fn the_four_digit_split_refuses_a_fifth_digit() {
    for v in [
        0i64,
        1,
        -1,
        127,
        128,
        255,
        256,
        -255,
        -256,
        -(1 << 24),
        1 << 30,
        -(1 << 30),
        2_139_062_143,
        -2_155_905_152,
        i64::from(i32::MIN),
    ] {
        let planes = BytePlanes::of(&[v]).expect("four digits");
        let mut term = 0i64;
        for (b, plane) in planes.plane.iter().enumerate() {
            term += i64::from(plane[0] as i8) << (8 * b);
        }
        assert_eq!(term, v, "digits of {v}");
    }
    for v in [
        2_139_062_144i64,
        -2_155_905_153,
        i64::from(i32::MAX),
        1 << 40,
    ] {
        assert!(BytePlanes::of(&[v]).is_none(), "{v} split into four digits");
    }
    let t = [
        2_139_062_144i64,
        -1,
        5,
        2_139_062_143,
        -2_155_905_152,
        7,
        1 << 30,
        -8,
    ];
    let words = [0b1010_1010u32];
    let terms = Terms::new(&t);
    assert!(terms.planes.is_none());
    assert_eq!(terms.sum, t.iter().copied().sum());
    assert_eq!(
        terms.dot(&words, t.len()),
        sign_dot!(&t, &words, t.len(), i64)
    );
}

/// Reports scalar and AVX2 nanoseconds for one `V` stage of a 4096-wide linear over three
/// interleaved runs; the speedup and its spread are printed, not asserted.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "reports timing; run in release with --ignored --nocapture"]
fn sign_dot_microbenchmark() {
    const RANK: usize = 1024;
    const INN: usize = 4096;
    if !std::arch::is_x86_feature_detected!("avx2")
        || !std::arch::is_x86_feature_detected!("popcnt")
    {
        println!("avx2 or popcnt unavailable; there is no vector source to time");
        return;
    }
    let words_per_row = INN.div_ceil(32);
    let mut state = 0x00c0_ffee_0bad_f00du64;
    let t: Vec<i64> = (0..INN)
        .map(|_| i64::from(next_u32(&mut state) as i32))
        .collect();
    let planes: Vec<u32> = (0..RANK * words_per_row)
        .map(|_| next_u32(&mut state))
        .collect();
    let pass = |vector: bool| -> i64 {
        let mut acc = 0i64;
        let mut row = 0usize;
        while row < RANK {
            let w = &planes[row * words_per_row..(row + 1) * words_per_row];
            let dot = if vector {
                // SAFETY: AVX2 is detected above and the plane and `t` cover `INN`.
                unsafe { sign_dot_avx2(&t, w, INN) }
            } else {
                sign_dot!(&t, w, INN, i64)
            };
            acc = acc.wrapping_add(dot);
            row += 1;
        }
        acc
    };
    // One untimed pass each, so both timed sources see warm caches.
    std::hint::black_box(pass(false));
    std::hint::black_box(pass(true));
    let mut scalar_ns = [0u128; 3];
    let mut vector_ns = [0u128; 3];
    for run in 0..3 {
        let start = std::time::Instant::now();
        std::hint::black_box(pass(false));
        scalar_ns[run] = start.elapsed().as_nanos();
        let start = std::time::Instant::now();
        std::hint::black_box(pass(true));
        vector_ns[run] = start.elapsed().as_nanos();
    }
    println!(
        "sign dot microbenchmark: rank {RANK} x inn {INN}, {words_per_row} words/row, {RANK} rows"
    );
    println!("run  scalar ns  avx2 ns  ratio");
    for run in 0..3 {
        println!(
            "{run}  {}  {}  {:.2}",
            scalar_ns[run],
            vector_ns[run],
            scalar_ns[run] as f64 / vector_ns[run] as f64
        );
    }
    let mean = |v: &[u128; 3]| v.iter().map(|&n| n as f64).sum::<f64>() / 3.0;
    let spread = |v: &[u128; 3]| {
        let min = *v.iter().min().expect("three runs");
        let max = *v.iter().max().expect("three runs");
        (max - min) as f64 / mean(v) * 100.0
    };
    println!(
        "mean  scalar {:.0} ns  avx2 {:.0} ns  ratio {:.2}",
        mean(&scalar_ns),
        mean(&vector_ns),
        mean(&scalar_ns) / mean(&vector_ns)
    );
    println!(
        "spread  scalar {:.1}%  avx2 {:.1}%",
        spread(&scalar_ns),
        spread(&vector_ns)
    );
}

/// The mean of three runs, in the runs' own unit.
fn mean3(v: &[u128; 3]) -> f64 {
    v.iter().map(|&n| n as f64).sum::<f64>() / 3.0
}

/// The `(max − min)/mean` spread of three runs, in percent.
fn spread3(v: &[u128; 3]) -> f64 {
    let min = *v.iter().min().expect("three runs");
    let max = *v.iter().max().expect("three runs");
    (max - min) as f64 / mean3(v) * 100.0
}

/// The 7B pack's four linear geometries, `(kind, out, inn, rank, per_token)`, and how many of
/// each the 28 layers hold (`bench/cpu/1794781140-nq7b-118-full-pack.md`).
const PRODUCTION: [(&str, usize, usize, usize, usize); 4] = [
    ("q,o", 3584, 3584, 2080, 56),
    ("k,v", 512, 3584, 512, 56),
    ("gate,up", 18944, 3584, 3520, 56),
    ("down", 3584, 18944, 3520, 28),
];

/// A production-shaped packed linear: random sign planes, the staged test's scale pattern, no
/// sparse column and no dense residual. The 1.174 b/w pack stores neither: its bit count is
/// `32·(o·⌈r/32⌉ + r·⌈n/32⌉) + 16·(n + r + o)`, with no `salient` or `res` term.
/// Prices the dispatch itself, so a design that trades one dispatch for another can be
/// compared on measurement rather than on the pool's average wait.
#[test]
#[ignore = "reports timing; run in release with --ignored --nocapture"]
fn an_empty_dispatch_costs_what() {
    use std::time::Instant;
    let pool = Pool::global();
    let n = 20_000usize;
    let t0 = Instant::now();
    for _ in 0..n {
        pool.run(8, &|_| {});
    }
    let empty = t0.elapsed().as_nanos() as f64 / n as f64;
    let t0 = Instant::now();
    for _ in 0..n {
        pool.run(8, &|_| {
            std::hint::spin_loop();
            std::hint::black_box(());
        });
    }
    let spin = t0.elapsed().as_nanos() as f64 / n as f64;
    println!("empty 8-task dispatch {empty:.0} ns; with a spin {spin:.0} ns");
}

/// The narrow tile at a verify pass's width: five columns must serve `dot_row` on the `V` and
/// `U` folds, because below eight columns the wide loop never runs and the row path is the only
/// caller of [`StageCols::dot_row`]. A refusal here sends the fold to one [`Stage::dot`] per
/// column, which is the same arithmetic at four times the instructions.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_narrow_tile_serves_five_columns() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let me =
        NqLinear::from_packed(production_packed(3072, 1024, 736, 11)).expect("the fixture admits");
    let k = 5usize;
    let mut state = 0x5eed_1234_9abc_def0u64;
    let xs_words: Vec<Vec<i64>> = (0..k)
        .map(|_| {
            (0..me.inn)
                .map(|_| i64::from(next_u32(&mut state).cast_signed() >> 8))
                .collect()
        })
        .collect();
    let xs: Vec<&[i64]> = xs_words.iter().map(Vec::as_slice).collect();
    let mut ts = vec![0i64; k * me.inn];
    let mut narrow = vec![false; k];
    t_build(&xs, &me.s_pre, me.inn, 0, &mut ts, &mut narrow).expect("t builds");
    let t_q = quantized_band(&ts, me.inn, Reader::Q8);
    let mut t_masks = ternary_columns(&ts, me.inn, Reader::Q8);
    let t_stages = build_stages(ts.chunks_exact(me.inn), &narrow, &t_q, &mut t_masks);
    let tile = Stage::cols(&t_stages[..k], me.inn).expect("five columns admit the tile");
    let mut dots = [0i64; 8];
    for r in 0..me.rank.min(96) {
        let row = &me.v[r * me.v_words..];
        assert!(
            tile.dot_row(row, &mut dots),
            "V row {r}: the narrow tile refused"
        );
        for (c, stage) in t_stages[..k].iter().enumerate() {
            let want = i64::try_from(stage.dot(row, me.inn)).expect("the fixture stays in i64");
            assert_eq!(dots[c], want, "V row {r} column {c}");
        }
    }
    // The `U` fold's length is the rank, not `inn`: its tile must serve that geometry too.
    let uz: Vec<Vec<i64>> = (0..k)
        .map(|_| {
            (0..me.rank)
                .map(|_| i64::from(next_u32(&mut state).cast_signed() >> 9))
                .collect()
        })
        .collect();
    let urefs: Vec<&[i64]> = uz.iter().map(Vec::as_slice).collect();
    let u_q = quantized_band(&uz.concat(), me.rank, Reader::Q8);
    let mut u_masks = ternary_columns(&uz.concat(), me.rank, Reader::Q8);
    let u_stages = build_stages(urefs.iter().copied(), &narrow, &u_q, &mut u_masks);
    let ut = Stage::cols(&u_stages[..k], me.rank).expect("five columns admit the U tile");
    for r in 0..me.out.min(96) {
        let row = &me.u[r * me.u_words..];
        assert!(
            ut.dot_row(row, &mut dots),
            "U row {r}: the narrow tile refused"
        );
        for (c, stage) in u_stages[..k].iter().enumerate() {
            let want = i64::try_from(stage.dot(row, me.rank)).expect("the fixture stays in i64");
            assert_eq!(dots[c], want, "U row {r} column {c}");
        }
    }
}

/// Times the fold shapes a verify pass can take on one thread at the widest `V` fold in the
/// 0.6B pack: the eight-column tile over `k` live columns, the two-column pair kernel plus a
/// single leftover column, and one [`Stage::dot`] per column. Prints MACs per cycle; asserts
/// that the tile is not slower than the pair kernel at every width, which is the condition a
/// partial group has to meet to replace the leftover loop.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "reports timing; run in release with --ignored --nocapture"]
fn the_tile_beats_the_pair_kernel_at_a_verify_width() {
    use std::time::Instant;
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    // `down`: the widest `V` fold in the 0.6B pack (3,072 inputs, rank 736).
    let me =
        NqLinear::from_packed(production_packed(1024, 3072, 736, 13)).expect("the fixture admits");
    let kmax = 8usize;
    let mut state = 0xfeed_0bad_1234_5678u64;
    let xs_words: Vec<Vec<i64>> = (0..kmax)
        .map(|_| {
            (0..me.inn)
                .map(|_| i64::from(next_u32(&mut state).cast_signed() >> 8))
                .collect()
        })
        .collect();
    let xs: Vec<&[i64]> = xs_words.iter().map(Vec::as_slice).collect();
    let mut ts = vec![0i64; kmax * me.inn];
    let mut narrow = vec![false; kmax];
    t_build(&xs, &me.s_pre, me.inn, 0, &mut ts, &mut narrow).expect("t builds");
    let t_q = quantized_band(&ts, me.inn, Reader::Q8);
    let mut t_masks = ternary_columns(&ts, me.inn, Reader::Q8);
    let t_stages = build_stages(ts.chunks_exact(me.inn), &narrow, &t_q, &mut t_masks);
    let rows = me.rank;
    let block = NQ_BLOCK_MAX.min(rows);
    let iters = 60usize;
    println!(
        "V fold, {rows} rows x {} bits, {iters} passes; MACs/cycle at 3 GHz",
        me.inn
    );
    for k in 2..=kmax {
        let tile = Stage::cols(&t_stages[..k], me.inn).expect("k columns admit the tile");
        let mut sink = 0i64;
        let t0 = Instant::now();
        for _ in 0..iters {
            for r in 0..rows {
                let mut dots = [0i64; 8];
                assert!(tile.dot_row(&me.v[r * me.v_words..], &mut dots));
                sink = sink.wrapping_add(dots[k - 1]);
            }
        }
        let tile_ns = t0.elapsed().as_nanos() as f64;
        let mut a = [0i128; NQ_BLOCK_MAX];
        let mut b = [0i128; NQ_BLOCK_MAX];
        let mut one = [0i128; NQ_BLOCK_MAX];
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut r = 0usize;
            while r + block <= rows {
                let words = &me.v[r * me.v_words..];
                let mut c = 0usize;
                while c + 1 < k {
                    assert!(t_stages[c].dot_rows2(
                        &t_stages[c + 1],
                        words,
                        me.v_words,
                        block,
                        me.inn,
                        &mut a[..block],
                        &mut b[..block],
                    ));
                    sink = sink.wrapping_add(i64::try_from(a[block - 1]).expect("i64"));
                    c += 2;
                }
                if c < k {
                    t_stages[c].dot_rows(words, me.v_words, block, me.inn, &mut one[..block]);
                    sink = sink.wrapping_add(i64::try_from(one[block - 1]).expect("i64"));
                }
                r += block;
            }
        }
        let pair_ns = t0.elapsed().as_nanos() as f64;
        let t0 = Instant::now();
        for _ in 0..iters {
            for r in 0..rows {
                let row = &me.v[r * me.v_words..];
                for stage in &t_stages[..k] {
                    sink = sink.wrapping_add(i64::try_from(stage.dot(row, me.inn)).expect("i64"));
                }
            }
        }
        let per_ns = t0.elapsed().as_nanos() as f64;
        std::hint::black_box(sink);
        let macs = (iters * rows * me.inn * k) as f64;
        println!(
            "  k {k}: tile {:6.2}  pair {:6.2}  per-column {:6.2}  tile/pair {:.2}x",
            macs / tile_ns / 3.0,
            macs / pair_ns / 3.0,
            macs / per_ns / 3.0,
            pair_ns / tile_ns,
        );
        assert!(
            tile_ns <= pair_ns,
            "k {k}: the tile is slower than the pair kernel ({tile_ns:.0} vs {pair_ns:.0} ns)"
        );
    }
}

fn production_packed(out: usize, inn: usize, rank: usize, seed: u64) -> PackedLinear {
    let u_words = rank.div_ceil(32);
    let v_words = inn.div_ceil(32);
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ seed;
    let u: Vec<u32> = (0..out * u_words).map(|_| next_u32(&mut state)).collect();
    let v: Vec<u32> = (0..rank * v_words).map(|_| next_u32(&mut state)).collect();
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
        salient_idx: Vec::new().into(),
        salient: Vec::new().into(),
        res_layers: 0,
        shared: false,
        res: Vec::new().into(),
        s_res: Vec::new().into(),
    }
}

/// Reports the production geometries: the `project` cost in ms, sign terms/s and replaced
/// weights/s over three runs, the term magnitudes and whether the byte source is admitted, and
/// the paired `i64`-lane / byte-plane throughput with the arms alternating order. The per-token
/// totals close with the one-core rate each arm implies. Prints; the only assertion is that
/// the two arms agree.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "reports timing; run in release with --ignored --nocapture"]
#[allow(
    clippy::too_many_lines,
    reason = "one reporting body: the geometry table, the paired arms and the closure totals \
              share the fixture and are printed together"
)]
fn nq_production_shape_throughput() {
    if !std::arch::is_x86_feature_detected!("avx2")
        || !std::arch::is_x86_feature_detected!("popcnt")
    {
        println!("avx2 or popcnt unavailable; there is no vector source to time");
        return;
    }
    println!(
        "nq production shapes; pool width {}",
        Pool::global().width()
    );
    let mut token_terms = 0f64;
    let mut token_weights = 0f64;
    let mut token_project_ns = 0f64;
    let mut token_lane_ns = 0f64;
    let mut token_byte_ns = 0f64;
    let mut token_code_ns = 0f64;
    let mut token_q8_ns = 0f64;
    for &(name, out, inn, rank, per_token) in &PRODUCTION {
        let seed = (out as u64) << 20 ^ (inn as u64) << 8 ^ rank as u64;
        let linear =
            NqLinear::from_packed(production_packed(out, inn, rank, seed)).expect("decode");
        let v_words = inn.div_ceil(32);
        let u_words = rank.div_ceil(32);
        // A Q32.32 activation of magnitude ~2^24, the staged test's pattern.
        let x: Vec<i64> = (0..inn)
            .map(|i| ((i as i64 * 37 + 11) % 101 - 50) << 24)
            .collect();
        let t: Vec<i64> = (0..inn)
            .map(|j| mul_q32(x[j], linear.s_pre[j]).expect("t"))
            .collect();
        let t_terms = Terms::new(&t);
        let z: Vec<i64> = (0..rank)
            .map(|k| {
                let w = &linear.v[k * v_words..(k + 1) * v_words];
                mul_q32(t_terms.dot(w, inn), linear.s_mid[k]).expect("z")
            })
            .collect();
        let z_terms = Terms::new(&z);
        let t_q = quant_act_grouped(&t, NQ_ACT_GROUP);
        let z_q = quant_act_grouped(&z, NQ_ACT_GROUP);
        let t_code = t_q.as_ref().and_then(CodeTerms::new).expect("t code plan");
        let z_code = z_q.as_ref().and_then(CodeTerms::new).expect("z code plan");
        let max_t = t.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        let max_z = z.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        let terms = (rank * inn + out * rank) as f64;
        let weights = (out * inn) as f64;
        // One full `V` + `U` sign-dot pass through one arm, both over the same planes.
        let pass = |byte: bool| -> i64 {
            let mut acc = 0i64;
            let mut row = 0usize;
            while row < rank {
                let w = &linear.v[row * v_words..(row + 1) * v_words];
                let dot = if byte {
                    // SAFETY: AVX2 is detected above; `t` and its planes cover `inn` terms.
                    unsafe {
                        sign_dot_planes_avx2(
                            &t,
                            t_terms.planes.as_ref().expect("t planes"),
                            t_terms.sum,
                            w,
                            inn,
                        )
                    }
                } else {
                    // SAFETY: as above, for the `i64`-lane source.
                    unsafe { sign_dot_avx2(&t, w, inn) }
                };
                acc = acc.wrapping_add(dot);
                row += 1;
            }
            let mut row = 0usize;
            while row < out {
                let w = &linear.u[row * u_words..(row + 1) * u_words];
                let dot = if byte {
                    // SAFETY: as above, over `rank` terms.
                    unsafe {
                        sign_dot_planes_avx2(
                            &z,
                            z_terms.planes.as_ref().expect("z planes"),
                            z_terms.sum,
                            w,
                            rank,
                        )
                    }
                } else {
                    // SAFETY: as above.
                    unsafe { sign_dot_avx2(&z, w, rank) }
                };
                acc = acc.wrapping_add(dot);
                row += 1;
            }
            acc
        };
        std::hint::black_box(pass(false));
        std::hint::black_box(pass(true));
        let pass_codes = || -> i64 {
            let mut acc = 0i64;
            let mut row = 0usize;
            while row < rank {
                let w = &linear.v[row * v_words..(row + 1) * v_words];
                acc = acc.wrapping_add(t_code.selected(w, inn).expect("t selection"));
                row += 1;
            }
            let mut row = 0usize;
            while row < out {
                let w = &linear.u[row * u_words..(row + 1) * u_words];
                acc = acc.wrapping_add(z_code.selected(w, rank).expect("z selection"));
                row += 1;
            }
            acc
        };
        std::hint::black_box(pass_codes());
        let mut lane_ns = [0u128; 3];
        let mut byte_ns = [0u128; 3];
        for run in 0..3 {
            // Alternate the arm order: even runs time the `i64` lanes first.
            let first = run % 2 == 0;
            let start = std::time::Instant::now();
            let a = std::hint::black_box(pass(!first));
            let mid = start.elapsed().as_nanos();
            let b = std::hint::black_box(pass(first));
            let end = start.elapsed().as_nanos();
            assert_eq!(a, b, "{name}: the two arms disagree");
            let (lane, byte) = if first {
                (mid, end - mid)
            } else {
                (end - mid, mid)
            };
            lane_ns[run] = lane;
            byte_ns[run] = byte;
        }
        let mut code_ns = [0u128; 3];
        for ns in &mut code_ns {
            let start = std::time::Instant::now();
            std::hint::black_box(pass_codes());
            *ns = start.elapsed().as_nanos();
        }
        let mut q8_ns = [0u128; 3];
        for ns in &mut q8_ns {
            let start = std::time::Instant::now();
            std::hint::black_box(linear.project_q8(&x).expect("project_q8"));
            *ns = start.elapsed().as_nanos();
        }
        let exact_out = linear.project(&x).expect("exact");
        let q8_out = linear.project_q8(&x).expect("q8");
        let mut max_dev = 0u64;
        let mut max_abs = 0u64;
        for (a, b) in exact_out.iter().zip(&q8_out) {
            max_dev = max_dev.max(a.abs_diff(*b));
            max_abs = max_abs.max(a.unsigned_abs());
        }
        let mut project_ns = [0u128; 3];
        for ns in &mut project_ns {
            let start = std::time::Instant::now();
            std::hint::black_box(linear.project(&x).expect("project"));
            *ns = start.elapsed().as_nanos();
        }
        println!(
            "{name:8} {out:5}x{inn:5} r{rank:4}: project {:8.2} ms (spread {:4.1}%)  {:6.2} G terms/s  {:6.2} G weight/s",
            mean3(&project_ns) / 1e6,
            spread3(&project_ns),
            terms / mean3(&project_ns),
            weights / mean3(&project_ns),
        );
        println!(
            "         max|t| {max_t} (2^{:.1}) byte {}  max|z| {max_z} (2^{:.1}) byte {}  four-digit z headroom {:.2}x  | lanes {:8.2} ms {:6.2} G terms/s | bytes {:8.2} ms {:6.2} G terms/s | ratio {:.2} (spread {:4.1}% / {:4.1}%)",
            (max_t as f64).log2(),
            t_terms.planes.is_some(),
            (max_z as f64).log2(),
            z_terms.planes.is_some(),
            2_139_062_143.0 / max_z.max(1) as f64,
            mean3(&lane_ns) / 1e6,
            terms / mean3(&lane_ns),
            mean3(&byte_ns) / 1e6,
            terms / mean3(&byte_ns),
            mean3(&lane_ns) / mean3(&byte_ns),
            spread3(&lane_ns),
            spread3(&byte_ns),
        );
        println!(
            "         q8 codes {:8.2} ms {:6.2} G terms/s | project_q8 {:8.2} ms | byte/q8 {:.2}x | deviation {max_dev} words of |y| {max_abs}",
            mean3(&code_ns) / 1e6,
            terms / mean3(&code_ns),
            mean3(&q8_ns) / 1e6,
            mean3(&byte_ns) / mean3(&code_ns),
        );
        let per_token = per_token as f64;
        token_terms += terms * per_token;
        token_weights += weights * per_token;
        token_project_ns += mean3(&project_ns) * per_token;
        token_lane_ns += mean3(&lane_ns) * per_token;
        token_byte_ns += mean3(&byte_ns) * per_token;
        token_code_ns += mean3(&code_ns) * per_token;
        token_q8_ns += mean3(&q8_ns) * per_token;
    }
    println!(
        "\nper token: {:.3} G sign terms, {:.3} G replaced weights",
        token_terms / 1e9,
        token_weights / 1e9
    );
    for (arm, ns, one_core) in [
        ("project, pool", token_project_ns, false),
        ("project_q8", token_q8_ns, false),
        ("i64 lanes", token_lane_ns, true),
        ("byte planes", token_byte_ns, true),
        ("q8 codes", token_code_ns, true),
    ] {
        println!(
            "{arm:14} {:8.2} ms/token  {:6.2} G terms/s  {:6.2} G weights/s  {:.2} tok/s{}",
            ns / 1e6,
            token_terms / ns,
            token_weights / ns,
            1e9 / ns,
            if one_core {
                format!(" on one core ({:.2} tok/s at four cores)", 4e9 / ns)
            } else {
                format!(" as run (pool width {})", Pool::global().width())
            },
        );
    }
}

/// The reference's own served factors through the served kernel.
///
/// `APEIRON_NQ_OP_DIR` is `export_op.py`'s directory: `dims.txt`, `U.i8`, `V.i8`,
/// `s_pre.u16`, `s_mid.u16`, `s_post.u16`, `x.f32`, `y_f64.f64`, `y_torch.f32`. The assertion
/// is against the exact product over the reference's bf16 words, so it isolates this kernel
/// from the reference's bf16 matmul; `y_torch`'s gap is printed for the bf16 part.
#[test]
#[ignore = "reads the reference trace at $APEIRON_NQ_OP_DIR; run with --ignored"]
fn the_reference_factors_product_exactly() {
    let dir = std::env::var("APEIRON_NQ_OP_DIR").expect("APEIRON_NQ_OP_DIR");
    let dims = std::fs::read_to_string(format!("{dir}/dims.txt")).expect("dims.txt");
    let d: Vec<usize> = dims
        .split_whitespace()
        .map(|s| s.parse().expect("dimension"))
        .collect();
    let (out, inn, rank) = (d[0], d[1], d[2]);
    let read = |name: &str| std::fs::read(format!("{dir}/{name}")).expect(name);
    let u8s = read("U.i8");
    let v8s = read("V.i8");
    let u16s = |b: &[u8]| -> Vec<u16> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect()
    };
    let f32s = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    let f64s = |b: &[u8]| -> Vec<f64> {
        b.as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect()
    };
    let (u_words, v_words) = (rank.div_ceil(32), inn.div_ceil(32));
    assert_eq!(u8s.len(), out * rank, "U bytes");
    assert_eq!(v8s.len(), rank * inn, "V bytes");
    let mut up = vec![0u32; out * u_words];
    for i in 0..out {
        for k in 0..rank {
            if (u8s[i * rank + k] as i8) > 0 {
                up[i * u_words + k / 32] |= 1 << (k % 32);
            }
        }
    }
    let mut vp = vec![0u32; rank * v_words];
    for k in 0..rank {
        for j in 0..inn {
            if (v8s[k * inn + j] as i8) > 0 {
                vp[k * v_words + j / 32] |= 1 << (j % 32);
            }
        }
    }
    let p = PackedLinear {
        layer: 0,
        kind: 0,
        out,
        inn,
        rank,
        u: up.into(),
        v: vp.into(),
        s_pre: u16s(&read("s_pre.u16")).into(),
        s_mid: u16s(&read("s_mid.u16")).into(),
        s_post: u16s(&read("s_post.u16")).into(),
        salient_idx: Vec::new().into(),
        salient: Vec::new().into(),
        res_layers: 0,
        shared: false,
        res: Vec::new().into(),
        s_res: Vec::new().into(),
    };
    let lin = NqLinear::from_packed(p).expect("decode reference factors");
    let xf = f32s(&read("x.f32"));
    assert_eq!(xf.len(), inn, "x bytes");
    let x: Vec<i64> = xf
        .iter()
        .map(|&v| (f64::from(v) * 4_294_967_296.0).round() as i64)
        .collect();
    let y = lin.project(&x).expect("project");
    let y64 = f64s(&read("y_f64.f64"));
    let yt = f32s(&read("y_torch.f32"));
    assert_eq!(y.len(), out, "output rows");
    let (mut max_exact, mut max_torch, mut max_plus) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..out {
        let yr = y[i] as f64 / 4_294_967_296.0;
        max_exact = max_exact.max((yr - y64[i]).abs());
        max_torch = max_torch.max((f64::from(yt[i]) - y64[i]).abs());
        max_plus = max_plus.max((yr + y64[i]).abs());
    }
    println!(
        "reference operator: max|rust-f64| {max_exact:.3e}  max|torch-f64| {max_torch:.3e}  max|rust+f64| {max_plus:.3e}"
    );
    for i in 0..4 {
        let yr = y[i] as f64 / 4_294_967_296.0;
        println!(
            "  y[{i}] rust {yr:.8e} f64 {:.8e} torch {:.8e}",
            y64[i], yt[i]
        );
    }
    assert!(
        max_exact < 1e-6,
        "the kernel misses the reference product by {max_exact:.3e}"
    );
}

/// Fused single-column Q8 FFN (`gate` + `up` + `SwiGLU` + `down`) equals calling the three
/// projections and `swiglu_cols` separately, bit for bit, across both carriers and non-64-aligned
/// dimensions.
#[test]
fn fused_single_ffn_equals_separate_path() {
    use crate::engine::chart::ffn::swiglu_cols_carrier;
    use crate::engine::mixer::Carrier;
    for (n_embd, n_ff, rank_g, rank_u, rank_d) in [
        (64usize, 128usize, 64usize, 64usize, 64usize),
        (96, 136, 72, 64, 80),
        (128, 256, 128, 96, 128),
    ] {
        let gate = NqLinear::from_packed(packed_dense_seeded(n_ff, n_embd, rank_g, 11)).expect("g");
        let up = NqLinear::from_packed(packed_dense_seeded(n_ff, n_embd, rank_u, 23)).expect("u");
        let down = NqLinear::from_packed(packed_dense_seeded(n_embd, n_ff, rank_d, 37)).expect("d");
        let x: Vec<i64> = (0..n_embd)
            .map(|i| (((i * 29) % 1001) as i64 - 500) << 21)
            .collect();
        for carrier in [Carrier::Q32, Carrier::F32] {
            let got = NqLinear::project_ffn_q8_fused(&gate, &up, &down, &x, carrier)
                .expect("fused")
                .expect("admitted");
            let yg = gate.project_q8(&x).expect("gate");
            let yu = up.project_q8(&x).expect("up");
            let mut hs = vec![vec![0i64; n_ff]];
            swiglu_cols_carrier(&[yg], &[yu], &mut hs, carrier).expect("swiglu");
            let want = down.project_q8(&hs[0]).expect("down");
            assert_eq!(
                got, want,
                "fused single FFN mismatch ({n_embd}x{n_ff}, {carrier:?})"
            );
        }
    }
}
