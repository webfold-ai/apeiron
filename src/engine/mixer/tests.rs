use super::*;

#[test]
fn conv_silu_cols_refuses_i128_accumulator_overflow() {
    let g = AffineGeom {
        conv_kernel: 18,
        n_k_heads: 1,
        n_v_heads: 1,
        head_k: 1,
        head_v: 1,
    };
    let mut state = AffineState::with_slices_carrier(&g, 1, 1, Carrier::Q32);
    let layer = state.layer_mut(0).expect("constructed layer");
    let channels = 2 * g.n_k_heads * g.head_k + g.n_v_heads * g.head_v;
    let scale = 1_i64 << 62;
    for r in 0..g.conv_kernel - 1 {
        let value = if r < 9 { scale } else { -scale };
        layer.conv.as_q32_mut()[r * channels..(r + 1) * channels].fill(value);
    }
    let weights = vec![scale; g.conv_kernel * channels];
    let input = vec![-scale; channels];
    let old_window = layer.conv.clone();

    let result = conv_silu_cols_carrier(layer, &weights, g.conv_kernel, &[&input], Carrier::Q32);

    assert!(matches!(result, Err(StepError::Overflow)));
    assert_eq!(layer.conv, old_window);

    // The same cancellation is valid when every prefix remains within i128.
    let safe_scale = 1_i64 << 60;
    for r in 0..g.conv_kernel - 1 {
        let value = if r < 9 { safe_scale } else { -safe_scale };
        layer.conv.as_q32_mut()[r * channels..(r + 1) * channels].fill(value);
    }
    let safe_weights = vec![safe_scale; g.conv_kernel * channels];
    let safe_input = vec![-safe_scale; channels];
    let result = conv_silu_cols_carrier(
        layer,
        &safe_weights,
        g.conv_kernel,
        &[&safe_input],
        Carrier::Q32,
    );
    assert_eq!(result, Ok(vec![vec![0; channels]]));
}

#[test]
fn conv_silu_cols_refuses_rounding_bias_overflow() {
    let g = AffineGeom {
        conv_kernel: 3,
        n_k_heads: 1,
        n_v_heads: 1,
        head_k: 1,
        head_v: 1,
    };
    let mut state = AffineState::with_slices_carrier(&g, 1, 1, Carrier::Q32);
    let layer = state.layer_mut(0).expect("constructed layer");
    let channels = 2 * g.n_k_heads * g.head_k + g.n_v_heads * g.head_v;
    layer.conv.as_q32_mut()[0] = i64::MIN;
    layer.conv.as_q32_mut()[channels] = i64::MAX;
    let mut weights = vec![0; g.conv_kernel * channels];
    weights[0] = i64::MIN;
    weights[1] = i64::MAX;
    weights[2] = 2;
    let mut input = vec![0; channels];
    input[0] = i64::MAX;
    let old_window = layer.conv.clone();

    let result = conv_silu_cols_carrier(layer, &weights, g.conv_kernel, &[&input], Carrier::Q32);

    assert!(matches!(result, Err(StepError::Overflow)));
    assert_eq!(layer.conv, old_window);
}

/// One `k`-column call equals `k` successive one-column calls on a cloned layer: every output
/// word and the resulting `layer.conv` window. `channels = 100` is not a multiple of 8, and
/// `k = 33` exercises the last column, whose window advance has no successor row to load.
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn conv_silu_cols_k_columns_equal_k_single_column_calls() {
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 1,
        n_v_heads: 1,
        head_k: 16,
        head_v: 68,
    };
    let channels = 2 * g.n_k_heads * g.head_k + g.n_v_heads * g.head_v;
    assert_eq!(channels, 100);
    let mut rng = 0x243f_6a88_85a3_08d3_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };
    let weights: Vec<i64> = (0..g.conv_kernel * channels)
        .map(|_| word(1 << 20))
        .collect();
    let mut state_all = AffineState::with_slices(&g, 1, 1);
    {
        let layer = state_all.layer_mut(0).expect("constructed layer");
        match &mut layer.conv {
            ConvState::Q32(conv) => {
                for v in conv {
                    *v = word(1 << 20);
                }
            }
            ConvState::F32(conv) => {
                for v in conv {
                    *v = f32_carrier::q32_to_f32(word(1 << 20));
                }
            }
        }
    }
    let mut state_one = state_all.clone();
    let layer_all = state_all.layer_mut(0).expect("constructed layer");
    let layer_one = state_one.layer_mut(0).expect("constructed layer");
    for k in [2usize, 5, 33] {
        let xs: Vec<Vec<i64>> = (0..k)
            .map(|_| (0..channels).map(|_| word(1 << 20)).collect())
            .collect();
        let cols: Vec<&[i64]> = xs.iter().map(Vec::as_slice).collect();
        let got_all =
            conv_silu_cols(layer_all, &weights, g.conv_kernel, &cols).expect("no overflow");
        let mut got_one: Vec<Vec<i64>> = Vec::with_capacity(k);
        for x in &xs {
            let single = conv_silu_cols(layer_one, &weights, g.conv_kernel, &[x.as_slice()])
                .expect("no overflow");
            got_one.push(single.into_iter().next().expect("one column"));
        }
        assert_eq!(got_all, got_one, "outputs, k = {k}");
        assert_eq!(layer_all.conv, layer_one.conv, "window, k = {k}");
    }
}

/// Value-column slicing is bit-identical to whole heads: outputs over several multi-column
/// passes, every slice's state words and its deferred decay, for 2, 4 and 8 slices, pooled
/// and serial, including renormalisations (a strong decay drives `c` under the threshold).
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn sliced_heads_equal_whole_heads() {
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 2,
        n_v_heads: 4,
        head_k: 128,
        head_v: 128,
    };
    let key_dim = g.n_k_heads * g.head_k;
    let val_dim = g.n_v_heads * g.head_v;
    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };
    let p = AffineVectors {
        conv: vec![0; g.conv_kernel * (2 * key_dim + val_dim)],
        dt: (0..g.n_v_heads).map(|_| word(1 << 32)).collect(),
        a: (0..g.n_v_heads)
            .map(|_| -(word(1 << 34).abs() + (1 << 32)))
            .collect(),
        norm: (0..g.head_v).map(|_| word(1 << 33)).collect(),
    };
    // `q = k` per column keeps `kᵀq̃ = 1/√head_k` and `β ≥ ½`, so every `o_h` stays inside the
    // gated norm's range `[2⁻²⁰, 2²⁰]` mean square.
    let passes: Vec<Vec<[Vec<i64>; 4]>> = (0..4)
        .map(|_| {
            (0..3)
                .map(|_| {
                    let keys: Vec<i64> = (0..key_dim).map(|_| word(1 << 33)).collect();
                    let mut conv = keys.clone();
                    conv.extend_from_slice(&keys);
                    conv.extend((0..val_dim).map(|_| word(1 << 33)));
                    [
                        conv,
                        (0..val_dim).map(|_| word(1 << 33)).collect(),
                        (0..g.n_v_heads).map(|_| word(1 << 33).abs()).collect(),
                        (0..g.n_v_heads).map(|_| word(1 << 33)).collect(),
                    ]
                })
                .collect()
        })
        .collect();
    let run = |slices: usize, parallel: bool| {
        let mut st = AffineState::with_slices_carrier(&g, 1, slices, Carrier::Q32);
        let layer = st.layer_mut(0).expect("layer");
        let mut outs = Vec::new();
        for pass in &passes {
            let cols: Vec<AffineCol<'_>> = pass
                .iter()
                .map(|[c, z, b, a]| (c.as_slice(), z.as_slice(), b.as_slice(), a.as_slice()))
                .collect();
            outs.push(
                delta_heads_cols_carrier(layer, &g, &p, &cols, 1, parallel, None, Carrier::Q32)
                    .expect("step"),
            );
        }
        let (words, scales) = layer_state_words(layer, &g, slices);
        (outs, words, scales)
    };
    let (want_out, want_words, want_scales) = run(1, false);
    for slices in [2usize, 4, 8] {
        for parallel in [false, true] {
            let (out, words, scales) = run(slices, parallel);
            assert_eq!(
                out, want_out,
                "outputs, {slices} slices, parallel {parallel}"
            );
            assert_eq!(
                words, want_words,
                "state, {slices} slices, parallel {parallel}"
            );
            for (h, c) in scales {
                assert_eq!(c, want_scales[h].1, "decay of head {h}, {slices} slices");
            }
        }
    }
}

#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn shared_decay_table_equals_per_column_gates() {
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 2,
        n_v_heads: 4,
        head_k: 128,
        head_v: 128,
    };
    let key_dim = g.n_k_heads * g.head_k;
    let val_dim = g.n_v_heads * g.head_v;
    let mut rng = 0x1234_5678_9abc_def0_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };
    let p = AffineVectors {
        conv: vec![0; g.conv_kernel * (2 * key_dim + val_dim)],
        dt: (0..g.n_v_heads).map(|_| word(1 << 32)).collect(),
        a: (0..g.n_v_heads)
            .map(|_| -(word(1 << 34).abs() + (1 << 32)))
            .collect(),
        norm: (0..g.head_v).map(|_| word(1 << 33)).collect(),
    };
    let cols: Vec<[Vec<i64>; 4]> = (0..3)
        .map(|_| {
            let keys: Vec<i64> = (0..key_dim).map(|_| word(1 << 33)).collect();
            let mut conv = keys.clone();
            conv.extend_from_slice(&keys);
            conv.extend((0..val_dim).map(|_| word(1 << 33)));
            [
                conv,
                (0..val_dim).map(|_| word(1 << 33)).collect(),
                (0..g.n_v_heads).map(|_| word(1 << 33).abs()).collect(),
                (0..g.n_v_heads).map(|_| word(1 << 33)).collect(),
            ]
        })
        .collect();
    let eps = 4295i64;

    // Sliced/whole path: the per-(head, column) β/decay table.
    let mut st = AffineState::with_slices_carrier(&g, 1, 1, Carrier::Q32);
    let layer = st.layer_mut(0).expect("layer");
    let col_refs: Vec<AffineCol<'_>> = cols
        .iter()
        .map(|[c, z, b, a]| (c.as_slice(), z.as_slice(), b.as_slice(), a.as_slice()))
        .collect();
    let shared = delta_heads_cols_carrier(layer, &g, &p, &col_refs, eps, true, None, Carrier::Q32)
        .expect("step");

    // Oracle: `delta_heads_custom` recomputes β = σ(b_h), α = exp(a_h · softplus(ssm + dt_h))
    // per call, so a corrupted table entry cannot agree with it.
    let mut st_o = AffineState::with_slices_carrier(&g, 1, 1, Carrier::Q32);
    let layer_o = st_o.layer_mut(0).expect("layer");
    let step =
        |s: &mut [i64], c: &mut i64, q: &[i64], k: &[i64], v: &[i64], decay: i64, beta: i64| {
            delta_head_step(s, c, q, k, v, decay, beta)
        };
    let mut oracle = Vec::with_capacity(cols.len());
    for [c, z, b, a] in &cols {
        oracle.push(
            delta_heads_custom(layer_o, &g, &p, c, z, b, a, eps, true, step).expect("oracle"),
        );
    }
    assert_eq!(
        shared, oracle,
        "shared β/decay table differs from per-column gates"
    );
}

#[test]
#[allow(
    clippy::unreadable_literal,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "random synthetic test data generation"
)]
fn test_fast_eq_ref_bit_for_bit_random_and_renorm() {
    let dk = 128;
    let dv = 128;
    let mut rng = 9_876_543_210_123_456_789_u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for trial in 0..50 {
        let mut s_ref = vec![0i64; dk * dv];
        let mut s_fast = vec![0i64; dk * dv];
        for i in 0..dk * dv {
            let v = ((next_u64() as i64) % (1 << 32)).max(-(1 << 32));
            s_ref[i] = v;
            s_fast[i] = v;
        }

        // Start near renorm threshold on half of the trials
        let mut c_ref = if trial % 2 == 0 {
            RENORM_THRESHOLD + (next_u64() as i64 % 500)
        } else {
            1i64 << 32
        };
        let mut c_fast = c_ref;

        let mut q = vec![0i64; dk];
        let mut k = vec![0i64; dk];
        let mut v = vec![0i64; dv];
        for i in 0..dk {
            k[i] = ((next_u64() as i64) % (1 << 31)).max(-(1 << 31));
            q[i] = ((next_u64() as i64) % (1 << 28)).max(-(1 << 28));
        }
        for j in 0..dv {
            v[j] = ((next_u64() as i64) % (1 << 34)).max(-(1 << 34));
        }
        let decay = (0.95 * (1u64 << 32) as f64) as i64;
        let beta = (0.8 * (1u64 << 32) as f64) as i64;

        let o_ref = delta_head_step_ref(&mut s_ref, &mut c_ref, &q, &k, &v, decay, beta)
            .expect("ref step ok");
        let o_fast = delta_head_step_fast(&mut s_fast, &mut c_fast, &q, &k, &v, decay, beta)
            .expect("fast step ok");

        assert_eq!(o_ref, o_fast, "trial {trial}: o mismatch");
        assert_eq!(c_ref, c_fast, "trial {trial}: c mismatch");
        assert_eq!(s_ref, s_fast, "trial {trial}: state matrix mismatch");
    }
}

/// AVX2 write updates match the scalar formula across widths, signs, zero keys, and refusal.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_write_matches_scalar_across_value_widths() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    for dv in [4usize, 16, 32, 64, 128] {
        let k: Vec<i64> = (0..128)
            .map(|i| match i % 5 {
                0 => 0,
                1 => 1_i64 << 32,
                2 => -(1_i64 << 32),
                3 => (1_i64 << 31) + 17,
                _ => -((1_i64 << 31) + 29),
            })
            .collect();
        let d_prime: Vec<i64> = (0..dv)
            .map(|j| {
                let magnitude = if j % 3 == 0 {
                    1_i64 << 46
                } else {
                    (1_i64 << 40) + (i64::try_from(j).expect("dv <= 128") * 37)
                };
                if j % 2 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect();
        let initial: Vec<i64> = (0..128 * dv)
            .map(|n| {
                let magnitude = (1_i64 << 43) + i64::try_from(n % 97).expect("remainder < 97");
                if n % 2 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect();

        let mut fast = initial.clone();
        let result = unsafe { avx2_kern::write_pass_avx2(&mut fast, &k, &d_prime, dv) };
        assert_eq!(result, Ok(()), "AVX2 dv={dv}");

        let mut scalar = initial.clone();
        for i in 0..128 {
            for j in 0..dv {
                let delta = mul_q32(k[i], d_prime[j]).expect("bounded product");
                scalar[i * dv + j] = scalar[i * dv + j]
                    .checked_add(delta)
                    .expect("bounded state addition");
            }
        }
        assert_eq!(fast, scalar, "scalar parity dv={dv}");

        // The state is fully updated before the bound scan reports overflow.
        let overflow_k = vec![1_i64 << 32; 128];
        let overflow_d = vec![1_i64 << 33; dv];
        let overflow_initial = vec![STATE_BOUND - 1; 128 * dv];
        let mut overflow_state = overflow_initial;
        let overflow_result = unsafe {
            avx2_kern::write_pass_avx2(&mut overflow_state, &overflow_k, &overflow_d, dv)
        };
        assert_eq!(overflow_result, Err(StepError::Overflow), "refusal dv={dv}");
        assert_eq!(
            overflow_state,
            vec![STATE_BOUND - 1 + (1_i64 << 33); 128 * dv],
            "all cells updated before refusal, dv={dv}"
        );
    }
}

/// The AVX2 write predicate refuses exactly `|res| > STATE_BOUND`: the boundary word
/// `-(STATE_BOUND + 1)` must refuse, `-STATE_BOUND` must pass. One-word edge that the old
/// `-B - 1` below-bound accepted.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_write_refuses_exact_negative_bound() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    let dv = 4usize;
    let mut k = vec![0i64; 128];
    k[0] = 1i64 << 32; // mul_q32(1 << 32, -1) = -1

    let mut s = vec![0i64; 128 * dv];
    s[0] = -STATE_BOUND;
    let d_prime = [-1i64, 0, 0, 0]; // res[0] = -(STATE_BOUND + 1)
    let result = unsafe { avx2_kern::write_pass_avx2(&mut s, &k, &d_prime, dv) };
    assert_eq!(
        result,
        Err(StepError::Overflow),
        "res = -(STATE_BOUND + 1) must refuse"
    );

    let mut s_in = vec![0i64; 128 * dv];
    s_in[0] = -STATE_BOUND;
    let zero = [0i64; 4]; // res[0] = -STATE_BOUND
    let result = unsafe { avx2_kern::write_pass_avx2(&mut s_in, &k, &zero, dv) };
    assert_eq!(result, Ok(()), "res = -STATE_BOUND must pass");
}

#[test]
#[allow(
    clippy::unreadable_literal,
    clippy::cast_possible_wrap,
    clippy::explicit_iter_loop,
    reason = "synthetic state renormalization test"
)]
fn test_renormalisation_preserves_state_within_bound() {
    let dk = 128;
    let dv = 128;
    let len = dk * dv;
    let mut s_tilde = vec![0i64; len];
    let mut rng = 4_242_424_242_u64;
    for x in &mut s_tilde {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        *x = ((rng as i64) % (1 << 35)).max(-(1 << 35));
    }

    // Near threshold c = 2^-8
    let c: i64 = RENORM_THRESHOLD - 100;
    let mut s_folded = s_tilde.clone();
    for x in &mut s_folded {
        *x = mul_q32(*x, c).expect("mul");
    }

    // Compare un-renormalized exact S = (S̃ · c) / 2^32 vs S_folded
    let mut max_diff: i64 = 0;
    for i in 0..len {
        let exact_s =
            i64::try_from(round_shift_32(i128::from(s_tilde[i]) * i128::from(c))).unwrap();
        let diff = (s_folded[i] - exact_s).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    // Rounding bound: folding rounds each product to nearest integer, so difference is 0 LSB.
    assert_eq!(
        max_diff, 0,
        "folding S̃ · c equals un-renormalized rounded value bit for bit"
    );
}

#[test]
#[allow(
    clippy::unreadable_literal,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "8-step test with realistic model activation ranges"
)]
fn test_delta_head_step_8_real_steps_drift() {
    if crate::engine::testdata::model_path("models/qwen3.5-0.8b/Qwen3.5-0.8B-Q8_0.gguf").is_none() {
        eprintln!("skip 8-step test: model not found");
        return;
    }

    let dk = 128;
    let dv = 128;
    let mut s_v0 = vec![0i64; dk * dv];
    let mut s_new = vec![0i64; dk * dv];
    let mut c_new = 1i64 << 32;

    let mut rng = 555_123_489_u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let decay = (0.95 * (1u64 << 32) as f64) as i64;
    let beta = (0.75 * (1u64 << 32) as f64) as i64;

    let mut max_diff_overall = 0i64;

    for step in 0..8 {
        let mut q_raw = vec![0i64; dk];
        let mut k_raw = vec![0i64; dk];
        let mut v = vec![0i64; dv];
        for i in 0..dk {
            q_raw[i] = (next_u64() as i64 % 20000) - 10000;
            k_raw[i] = (next_u64() as i64 % 20000) - 10000;
        }
        for j in 0..dv {
            v[j] = ((next_u64() as i64 % 50000) - 25000) << 24;
        }

        let eps = 1;
        let q_hat = l2_normalize(&q_raw, eps).expect("norm q");
        let k_hat = l2_normalize(&k_raw, eps).expect("norm k");
        let head_k_fixed = i64::try_from(dk).unwrap() << 32;
        let q_scale = fixed_rsqrt(head_k_fixed).expect("rsqrt");
        let mut q_tilde = Vec::with_capacity(dk);
        for &x in &q_hat {
            q_tilde.push(mul_q32(x, q_scale).expect("mul"));
        }

        let mut s_fast = s_new.clone();
        let mut c_fast = c_new;

        let o_v0 =
            delta_head_step_v0(&mut s_v0, &q_tilde, &k_hat, &v, decay, beta).expect("v0 step ok");
        let o_ref = delta_head_step_ref(&mut s_new, &mut c_new, &q_tilde, &k_hat, &v, decay, beta)
            .expect("ref step ok");
        let o_fast =
            delta_head_step_fast(&mut s_fast, &mut c_fast, &q_tilde, &k_hat, &v, decay, beta)
                .expect("fast step ok");
        assert_eq!(o_ref, o_fast, "step {step}: fast != ref bit-for-bit");
        assert_eq!(c_new, c_fast, "step {step}: c_new != c_fast");
        assert_eq!(s_new, s_fast, "step {step}: s_new != s_fast");

        let mut step_max_diff = 0i64;
        for j in 0..dv {
            let diff = (o_ref[j] - o_v0[j]).abs();
            if diff > step_max_diff {
                step_max_diff = diff;
            }
        }
        if step_max_diff > max_diff_overall {
            max_diff_overall = step_max_diff;
        }
        println!("Step {step}: max |new - v0| = {step_max_diff} counts in Q32.32");
    }
    println!("Max |new - v0| over 8 real steps: {max_diff_overall} counts");
    // Due to deferred decay rounding, difference is small (within ~100 counts in Q32.32, i.e. ~2e-8)
    assert!(
        max_diff_overall <= 256,
        "max |new - v0| {max_diff_overall} must be <= 256 counts"
    );
}

/// Helper evaluating one layer of heads using an explicit per-head step function.
#[allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "test benchmark helper mirroring delta_heads"
)]
fn delta_heads_custom<F>(
    layer: &AffineLayer,
    g: &AffineGeom,
    p: &AffineVectors,
    conv: &[i64],
    z: &[i64],
    b: &[i64],
    a: &[i64],
    eps: i64,
    parallel: bool,
    step_fn: F,
) -> Result<Vec<i64>, StepError>
where
    F: FnMut(&mut [i64], &mut i64, &[i64], &[i64], &[i64], i64, i64) -> Result<Vec<i64>, StepError>
        + Send
        + Sync
        + Clone,
{
    let key_dim = g.n_k_heads * g.head_k;
    let val_dim = g.n_v_heads * g.head_v;
    let head_k_fixed = i64::try_from(g.head_k).unwrap() << 32;
    let q_scale = fixed_rsqrt(head_k_fixed).map_err(|_| StepError::Overflow)?;
    let (q_all, rest) = conv.split_at(key_dim);
    let (k_all, v_all) = rest.split_at(key_dim);
    let mut out = vec![0i64; val_dim];
    let head = |h: usize, dst: &mut [i64]| -> Result<(), StepError> {
        let kh = h % g.n_k_heads;
        let kr = kh * g.head_k..(kh + 1) * g.head_k;
        let vr = h * g.head_v..(h + 1) * g.head_v;
        let q_hat = l2_normalize(&q_all[kr.clone()], eps)?;
        let k_hat = l2_normalize(&k_all[kr], eps)?;
        let mut q_tilde = Vec::with_capacity(g.head_k);
        for &x in &q_hat {
            q_tilde.push(mul_q32(x, q_scale).ok_or(StepError::Overflow)?);
        }
        let beta = fixed_sigmoid(b[h]).map_err(|_| StepError::Overflow)?;
        let sp = fixed_softplus(a[h].checked_add(p.dt[h]).ok_or(StepError::Overflow)?)
            .map_err(|_| StepError::Overflow)?;
        let decay = fixed_exp(mul_q32(p.a[h], sp).ok_or(StepError::Overflow)?)
            .map_err(|_| StepError::Overflow)?;
        let o = {
            let mut head_guard = layer.heads[h].lock();
            let HeadState::Q32 {
                ref mut s,
                ref mut c,
            } = head_guard.state
            else {
                return Err(StepError::BadConfig(String::from("affine carrier")));
            };
            (step_fn.clone())(s, c, &q_tilde, &k_hat, &v_all[vr.clone()], decay, beta)?
        };
        let normed = rms_norm_fixed(&o, eps).map_err(StepError::Norm)?;
        let zh = &z[vr];
        let mut j = 0usize;
        while j < g.head_v {
            let gained = mul_q32(normed[j], p.norm[j]).ok_or(StepError::Overflow)?;
            let gate = silu_fixed(zh[j]).map_err(StepError::Ffn)?;
            dst[j] = mul_q32(gained, gate).ok_or(StepError::Overflow)?;
            j += 1;
        }
        Ok(())
    };
    if let Some((_, e)) = attn_heads(
        g.n_v_heads,
        g.head_v,
        &mut out,
        parallel,
        &crate::engine::chart::task::FnHead(head),
    ) {
        return Err(e);
    }
    Ok(out)
}

/// `chunk_matches_oracle`: the chunked composition tracks the per-step oracle within the epic's
/// bound `ε/(1 − α)` (`Nous.Seq.ChunkedRounding.chunked_discrepancy_uniform_bound`), ε = 1 LSB and
/// α = 99/100, i.e. 100 LSB, on random heads at chunk lengths 2, 8 and `CHUNK_MAX`.
#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "random synthetic head data; the trial loop is the test"
)]
fn chunk_matches_oracle_within_bound() {
    let dk = 128usize;
    let dv = 128usize;
    // α = 99/100: the epic's witness_delta_net_100_lsb instance, bound ε/(1 − α) = 100 LSB.
    let decay = (0.99 * (1u64 << 32) as f64) as i64;
    let eps = 4295i64;
    let q_scale = fixed_rsqrt(i64::try_from(dk).expect("dk fits i64") << 32).expect("rsqrt");
    let mut rng = 0x51ed_2701_9e37_79b9_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };
    let mut max_out_dev = 0i64;
    let mut max_state_dev = 0i64;
    for chunk in [2usize, 8, CHUNK_MAX] {
        for _ in 0..2 {
            let entry: Vec<i64> = (0..dk * dv).map(|_| word(1 << 30)).collect();
            let mut q = vec![0i64; chunk * dk];
            let mut k = vec![0i64; chunk * dk];
            let mut v = vec![0i64; chunk * dv];
            let mut beta = vec![0i64; chunk];
            let decay_step = vec![decay; chunk];
            for t in 0..chunk {
                let q_raw: Vec<i64> = (0..dk).map(|_| word(1 << 20)).collect();
                let k_raw: Vec<i64> = (0..dk).map(|_| word(1 << 20)).collect();
                let q_hat = l2_normalize(&q_raw, eps).expect("q norm");
                let k_hat = l2_normalize(&k_raw, eps).expect("k norm");
                for (i, (&qh, &kh)) in q_hat.iter().zip(&k_hat).enumerate() {
                    q[t * dk + i] = mul_q32(qh, q_scale).expect("q scale");
                    k[t * dk + i] = kh;
                }
                for jv in 0..dv {
                    v[t * dv + jv] = word(1 << 33);
                }
                beta[t] = word(1 << 31).abs() + (1 << 30);
            }

            // Oracle: `chunk` one-step calls on the deferred-decay carrier.
            let mut s_ora = entry.clone();
            let mut c_ora = 1i64 << 32;
            let mut want = Vec::with_capacity(chunk * dv);
            for t in 0..chunk {
                let o = delta_head_step_ref(
                    &mut s_ora,
                    &mut c_ora,
                    &q[t * dk..(t + 1) * dk],
                    &k[t * dk..(t + 1) * dk],
                    &v[t * dv..(t + 1) * dv],
                    decay_step[t],
                    beta[t],
                )
                .expect("oracle step");
                want.extend_from_slice(&o);
            }

            // Candidate: one chunked composition from the same entry.
            let mut s_chk = entry.clone();
            let mut c_chk = 1i64 << 32;
            let got = delta_head_chunk(
                &mut s_chk,
                &mut c_chk,
                &q,
                &k,
                &v,
                &decay_step,
                &beta,
                dk,
                dv,
                chunk,
            )
            .expect("chunk");
            assert_eq!(c_chk, 1i64 << 32, "chunk exit decay, chunk {chunk}");

            for (a, b) in got.iter().zip(&want) {
                max_out_dev = max_out_dev.max((a - b).abs());
            }
            // Real states: the chunk carries `c = 1`, the oracle its deferred `c_ora`.
            for (w, &w_ora) in s_chk.iter().zip(&s_ora) {
                let real_ora = mul_q32(c_ora, w_ora).expect("oracle real state");
                max_state_dev = max_state_dev.max((w - real_ora).abs());
            }
        }
    }
    println!("chunk deviation: readout {max_out_dev} LSB, state {max_state_dev} LSB");
    assert!(
        max_out_dev <= 100,
        "readout deviation {max_out_dev} LSB exceeds the 100 LSB bound for alpha = 99/100"
    );
    assert!(
        max_state_dev <= 100,
        "state deviation {max_state_dev} LSB exceeds the 100 LSB bound for alpha = 99/100"
    );
}

/// The chunk kernel is a pure function of its inputs: two calls from the same entry produce the
/// same readouts, state and exit decay.
#[test]
#[allow(
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs; q, k, v, s, c are \
              the recurrence's symbols"
)]
fn chunk_is_deterministic() {
    let dk = 16usize;
    let dv = 16usize;
    let chunk = 8usize;
    let mut rng = 0x0f0f_1234_5678_9abc_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };
    let entry: Vec<i64> = (0..dk * dv).map(|_| word(1 << 28)).collect();
    let q: Vec<i64> = (0..chunk * dk).map(|_| word(1 << 24)).collect();
    let k: Vec<i64> = (0..chunk * dk).map(|_| word(1 << 24)).collect();
    let v: Vec<i64> = (0..chunk * dv).map(|_| word(1 << 30)).collect();
    let decay: Vec<i64> = (0..chunk).map(|_| word(1 << 32).abs()).collect();
    let beta: Vec<i64> = (0..chunk).map(|_| word(1 << 31).abs()).collect();
    let run = || {
        let mut s = entry.clone();
        let mut c = 1i64 << 32;
        let o = delta_head_chunk(&mut s, &mut c, &q, &k, &v, &decay, &beta, dk, dv, chunk)
            .expect("chunk");
        (o, s, c)
    };
    assert_eq!(run(), run(), "chunk kernel is not deterministic");
}

/// `refuses_on_width`: a chunk outside `1..=CHUNK_MAX`, a state word over [`STATE_BOUND`], a
/// non-positive deferred decay and a geometry mismatch each refuse, and no refusal writes a state
/// word.
#[test]
#[allow(
    clippy::many_single_char_names,
    reason = "q, k, v, s, c, d, b are the recurrence's and the gate's symbols"
)]
fn chunk_refuses_on_width() {
    let (dk, dv, chunk) = (8usize, 8usize, 2usize);
    let entry = vec![0i64; dk * dv];
    let q = vec![0i64; chunk * dk];
    let k = vec![0i64; chunk * dk];
    let v = vec![0i64; chunk * dv];
    let decay = vec![1i64 << 32; chunk];
    let beta = vec![1i64 << 31; chunk];
    let one = 1i64 << 32;

    // Chunk length over CHUNK_MAX and chunk length zero.
    for bad in [CHUNK_MAX + 1, 0] {
        let (mut s, mut c) = (entry.clone(), one);
        let d = vec![1i64 << 32; bad.max(1)];
        let b = vec![1i64 << 31; bad.max(1)];
        let qb = vec![0i64; bad * dk];
        let kb = vec![0i64; bad * dk];
        let vb = vec![0i64; bad * dv];
        let r = delta_head_chunk(&mut s, &mut c, &qb, &kb, &vb, &d, &b, dk, dv, bad);
        assert!(
            matches!(r, Err(StepError::BadConfig(_))),
            "chunk length {bad} must refuse with BadConfig, got {r:?}"
        );
        assert_eq!(s, entry, "refusal wrote a state word, chunk length {bad}");
        assert_eq!(c, one, "refusal wrote the decay, chunk length {bad}");
    }

    // A state word over STATE_BOUND.
    let mut wide = entry.clone();
    wide[0] = STATE_BOUND + 1;
    let mut c = one;
    let r = delta_head_chunk(&mut wide, &mut c, &q, &k, &v, &decay, &beta, dk, dv, chunk);
    assert!(matches!(r, Err(StepError::Overflow)));
    assert_eq!(wide[0], STATE_BOUND + 1, "refusal wrote a state word");
    assert_eq!(c, one, "refusal wrote the decay");

    // Non-positive deferred decay.
    let mut s = entry.clone();
    let mut c = 0i64;
    let r = delta_head_chunk(&mut s, &mut c, &q, &k, &v, &decay, &beta, dk, dv, chunk);
    assert!(matches!(r, Err(StepError::Overflow)));
    assert_eq!(s, entry, "refusal wrote a state word");
    assert_eq!(c, 0, "refusal wrote the decay");

    // Geometry mismatch: `v` carries a whole chunk of the wrong value width.
    let mut s = entry.clone();
    let mut c = one;
    let r = delta_head_chunk(
        &mut s,
        &mut c,
        &q,
        &k,
        &vec![0i64; chunk * (dv + 4)],
        &decay,
        &beta,
        dk,
        dv,
        chunk,
    );
    assert!(matches!(r, Err(StepError::BadConfig(_))));
    assert_eq!(s, entry, "refusal wrote a state word");
}

/// A one-step chunk is the step: `chunk == 1` reduces to [`delta_head_step_ref`] with bit-identical
/// readouts and state.
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn chunk_c1_equals_step() {
    let dk = 32usize;
    let dv = 32usize;
    let mut rng = 0xdead_beef_cafe_1234_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };
    let entry: Vec<i64> = (0..dk * dv).map(|_| word(1 << 28)).collect();
    let q: Vec<i64> = (0..dk).map(|_| word(1 << 24)).collect();
    let k: Vec<i64> = (0..dk).map(|_| word(1 << 24)).collect();
    let v: Vec<i64> = (0..dv).map(|_| word(1 << 30)).collect();
    let decay = [word(1 << 32).abs()];
    let beta = [word(1 << 31).abs()];

    let mut s_ora = entry.clone();
    let mut c_ora = 1i64 << 32;
    let want = delta_head_step_ref(&mut s_ora, &mut c_ora, &q, &k, &v, decay[0], beta[0])
        .expect("oracle step");
    let mut s_chk = entry.clone();
    let mut c_chk = 1i64 << 32;
    let got = delta_head_chunk(&mut s_chk, &mut c_chk, &q, &k, &v, &decay, &beta, dk, dv, 1)
        .expect("one-step chunk");
    assert_eq!(got, want, "one-step chunk readout differs from the step");
    assert_eq!(s_chk, s_ora, "one-step chunk state differs from the step");
    assert_eq!(c_chk, c_ora, "one-step chunk decay differs from the step");
}

/// The least integer `q` with `q·b >= a`, for `a >= 0` and `b > 0`.
fn ceil_div(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}

/// The discrepancy bound of `chunk_exit_matches_steps_for_every_chunk_length`: the largest allowed
/// `|chunked − sequential|` of a readout word and of an exit-state word, in whole Q32.32 LSB, for
/// a chunk of `chunk` steps.
///
/// Derivation. A rounding errs by at most half a unit of its grid: `h = 2⁻³³` on the oracle's
/// `2⁻³²` grid, `g = 2⁻⁴¹ = h/256` on the chunk kernel's `2⁻⁴⁰` grid. In that family `n = 16`,
/// `|s| < 2⁻⁴` at `c = 1`, `‖k‖₂ <= 1.001`, `‖q̃‖₂ < 0.26`, `|v| < 2⁻³`, `β < 3/4` and
/// `0.98 < α < 0.99`, so the exact recurrence's state norm obeys
/// `σ_t <= σ_0 + Σ_t β‖v_t‖₂‖k_t‖₂ < 1 + 0.3754·t` and `|u_t| < 3/4·(2⁻³ + 1.001·σ)`. With
/// `Σ = 2 + 3C/8` and `Û = Σ + 2` every state norm of either kernel up to step `C` (both stay
/// within `10⁻⁵` of the exact one) and every injection is below them, and the oracle's deferred
/// decay stays above `0.98⁶⁴ > 1/4`, so no fold occurs.
///
/// Discrepancies contract. For two evaluations of the step map `S ↦ α(I − βkkᵀ)S + βkvᵀ` from
/// one entry, `‖ΔS_t‖₂ <= α‖ΔS_{t−1}‖₂ + ‖fresh_t‖₂`, because `‖I − βkkᵀ‖₂ = 1` (its
/// eigenvalues are `1` and `1 − β‖k‖² ∈ [0, 1)`). An injection error `e` enters as `k·eᵀ`, of
/// norm `‖e‖₂ <= √n·|e|_∞`; a state error `E` enters with norm at most `n·|E|_max`. With
/// `α < 0.99`, summing the fresh errors over the `C` steps bounds the exit discrepancy.
///
/// * Oracle, one step: `c`, `m̃`, `m`, `d`, `d′` and the write each round by `h`. Against the exact
///   step on its own entry the injection errs by `|e| <= h(3.003Σ + 2.5)` and the state by `4hΣ`
///   (the `c` rounding carried through `S̃ = S/c`) plus `2.001h` per word, so
///   `A = 256·C·(16.1Σ + 42.1)`.
/// * Chunk, step `t`: the `β·v` rounding, the entry read and the `t` substitution terms (three
///   roundings each, `|k_jᵀk_t| <= 1.002`) give `|F_t| <= g(4.01 + t(4.01Û + 1))`. The `G`
///   rounding and the `D` products give `‖E_t‖₂ <= g(1.1 + 4.1Ût²)`: the nested products of
///   steps `t` and `t − 1` nest their shared decay factors in different orders and differ by up to
///   `2(t − j) − 1` roundings for the term of step `j`, which sums to `t²` over `j < t`. So
///   `Z = 4.1·(6.1C + (4.1Û + 1)·C(C+1)/2) + 1.1C + 4.1Û·C(C−1)(2C−1)/6`.
/// * The exit state rounds once more per word (`2C + 1` products, then the narrow). A readout
///   reads the state through `‖q̃‖₂ < 0.26` and adds at most `256(4.9Σ + 3.9)` of its own on the
///   oracle's side and `2.3 + C(1.3Û + 1) + 256` on the chunk's. In units of `g`:
///   `B_S = A + Z + 2C + 257` for an exit-state word and
///   `B_O = 0.3(A + Z) + 256(4.9Σ + 3.9) + 2.3 + C(1.3Û + 1) + 256` for a readout word.
pub(super) fn chunk_discrepancy_bounds(chunk: usize) -> (i64, i64) {
    let c = i64::try_from(chunk).expect("chunk <= CHUNK_MAX");
    // Units: g/10⁴, so that Σ = (20 000 + 3 750·C)/10⁴ and Û = (40 000 + 3 750·C)/10⁴.
    let s1 = c * (c + 1) / 2;
    let s2 = c * (c - 1) * (2 * c - 1) / 6;
    let a = 256 * c * (743_000 + 60_375 * c);
    let z = ceil_div(41 * (61_000 * c + (174_000 + 15_375 * c) * s1), 10)
        + 11_000 * c
        + (164_000 + 15_375 * c) * s2;
    let state = a + z + (2 * c + 257) * 10_000;
    let readout = ceil_div(3 * (a + z), 10)
        + 256 * (137_000 + 18_375 * c)
        + 23_000
        + c * (62_000 + 4_875 * c)
        + 2_560_000;
    (
        ceil_div(readout, 512 * 10_000),
        ceil_div(state, 512 * 10_000),
    )
}

/// `chunk_exit_matches_steps`: for every chunk length `C` from 1 to `CHUNK_MAX`, one
/// [`delta_head_chunk`] call and `C` [`delta_head_step_ref`] calls from the same entry state
/// agree on every readout word and every exit-state word within the bound of
/// `chunk_discrepancy_bounds`; `C = 1` agrees bit for bit. Both exit states are compared as the
/// real value `c·s`, the exact `i128` product. The family is the bound's: the norms the bound
/// assumes are asserted on the inputs.
/// One chunk of the family the bound assumes, drawn from `rng`: `chunk` steps of normalised keys,
/// queries scaled by `q_scale`, values, gates in `[0.25, 0.75)` and decays in `[0.98, 0.99)`, with
/// the norms the bound assumes asserted.
struct ChunkCase {
    /// The queries, `chunk × N`.
    q: Vec<i64>,
    /// The keys, `chunk × N`.
    k: Vec<i64>,
    /// The values, `chunk × N`.
    v: Vec<i64>,
    /// The gates.
    beta: Vec<i64>,
    /// The decays.
    decay: Vec<i64>,
}

#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn chunk_case(
    rng: &mut u64,
    chunk: usize,
    q_scale: i64,
    decay_lo: i64,
    decay_span: i64,
) -> ChunkCase {
    const N: usize = 16;
    let one = 1_i64 << 32;
    let key_norm_max = one + one / 1000;
    let query_norm_max = 26 * one / 100;
    let mut word = |bound: i64| {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        (*rng as i64) % bound
    };
    let norm_sq = |x: &[i64]| -> i128 { x.iter().map(|&w| i128::from(w) * i128::from(w)).sum() };
    let mut q = Vec::with_capacity(chunk * N);
    let mut k = Vec::with_capacity(chunk * N);
    let mut v = Vec::with_capacity(chunk * N);
    let mut beta = Vec::with_capacity(chunk);
    let mut decay = Vec::with_capacity(chunk);
    for _ in 0..chunk {
        let q_raw: Vec<i64> = (0..N).map(|_| word(1 << 20)).collect();
        let k_raw: Vec<i64> = (0..N).map(|_| word(1 << 20)).collect();
        let q_hat = l2_normalize(&q_raw, 4295).expect("q norm");
        let k_hat = l2_normalize(&k_raw, 4295).expect("k norm");
        let q_tilde: Vec<i64> = q_hat
            .iter()
            .map(|&w| mul_q32(w, q_scale).expect("q scale"))
            .collect();
        assert!(
            norm_sq(&k_hat) <= i128::from(key_norm_max) * i128::from(key_norm_max),
            "‖k‖₂ above 1.001"
        );
        assert!(
            norm_sq(&q_tilde) <= i128::from(query_norm_max) * i128::from(query_norm_max),
            "‖q̃‖₂ above 0.26"
        );
        q.extend_from_slice(&q_tilde);
        k.extend_from_slice(&k_hat);
        v.extend((0..N).map(|_| word(1 << 29)));
        beta.push(word(1 << 31).abs() + (1 << 30));
        decay.push(decay_lo + word(decay_span).abs());
    }
    ChunkCase {
        q,
        k,
        v,
        beta,
        decay,
    }
}

#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs; the loop over the \
              chunk lengths is the test"
)]
fn chunk_exit_matches_steps_for_every_chunk_length() {
    const N: usize = 16;
    let one = 1_i64 << 32;
    let decay_lo = 98 * one / 100 + 1;
    let decay_span = one / 100 - 1;
    let q_scale = fixed_rsqrt(i64::try_from(N).expect("N fits i64") << 32).expect("rsqrt");
    let mut rng = 0x2545_f491_4f6c_dd1d_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };
    let entry: Vec<i64> = (0..N * N).map(|_| word(1 << 28)).collect();
    let (mut worst_readout, mut worst_state) = (0i64, 0i128);
    let mut tightest = 0i64;

    for chunk in 1..=CHUNK_MAX {
        let ChunkCase {
            q,
            k,
            v,
            beta,
            decay,
        } = chunk_case(&mut rng, chunk, q_scale, decay_lo, decay_span);

        let mut s_ora = entry.clone();
        let mut c_ora = one;
        let mut want = Vec::with_capacity(chunk * N);
        for t in 0..chunk {
            want.extend(
                delta_head_step_ref(
                    &mut s_ora,
                    &mut c_ora,
                    &q[t * N..(t + 1) * N],
                    &k[t * N..(t + 1) * N],
                    &v[t * N..(t + 1) * N],
                    decay[t],
                    beta[t],
                )
                .expect("oracle step"),
            );
            assert!(
                c_ora >= one / 4,
                "step {t}: the deferred decay left the bound's regime"
            );
        }

        let mut s_chk = entry.clone();
        let mut c_chk = one;
        let got = delta_head_chunk(
            &mut s_chk, &mut c_chk, &q, &k, &v, &decay, &beta, N, N, chunk,
        )
        .expect("chunk");
        if chunk == 1 {
            assert_eq!(got, want, "a one-step chunk is the step: readouts");
            assert_eq!(s_chk, s_ora, "a one-step chunk is the step: state");
            assert_eq!(c_chk, c_ora, "a one-step chunk is the step: decay");
        } else {
            assert_eq!(c_chk, one, "chunk {chunk}: exit decay");
        }

        let readout_dev = got
            .iter()
            .zip(&want)
            .fold(0i64, |m, (x, y)| m.max((x - y).abs()));
        // Both exit states are real values `c·s`, compared in units of 2⁻⁶⁴: the composed chunk
        // exits at `c = 1`, the one-step chunk carries the oracle's deferred pair.
        let state_dev = s_chk.iter().zip(&s_ora).fold(0i128, |m, (&w_chk, &w_ora)| {
            let real_chk = i128::from(c_chk) * i128::from(w_chk);
            let real_ora = i128::from(c_ora) * i128::from(w_ora);
            m.max((real_chk - real_ora).abs())
        });
        let (readout_bound, state_bound) = chunk_discrepancy_bounds(chunk);
        assert!(
            readout_dev <= readout_bound,
            "chunk {chunk}: readout deviation {readout_dev} LSB exceeds the bound {readout_bound}"
        );
        assert!(
            state_dev <= i128::from(state_bound) << 32,
            "chunk {chunk}: exit-state deviation {state_dev} (2⁻⁶⁴ units) exceeds the bound \
             {state_bound} LSB"
        );
        worst_readout = worst_readout.max(readout_dev);
        worst_state = worst_state.max(state_dev);
        tightest = tightest.max(readout_dev * 1000 / readout_bound);
    }
    println!(
        "chunk against steps over C = 1..={CHUNK_MAX}: worst readout deviation {worst_readout} \
         LSB, worst exit-state deviation {worst_state} (2⁻⁶⁴ units), readout deviation at most \
         {tightest}‰ of its bound"
    );
}

/// `chunk_exact_when_no_rounding_reaches_the_carrier`: on a family where no rounding occurs, the
/// chunked composition and the per-step oracle agree bit for bit on every readout word, on the
/// exit state and on the exit decay.
///
/// Condition the family satisfies: `c = 1`; every decay word is `ONE`; every `β` is `0` or `ONE`;
/// every key word is an integer (a multiple of `2³²`); and every state, value and query word is a
/// multiple of `2¹⁶`, a multiple of `2⁻¹⁶`. Every product the two kernels form then has an integer
/// factor or two multiples of `2⁻¹⁶` as factors, so it is exact on the `2⁻³²` and the `2⁻⁴⁰` grid;
/// every sum of multiples of `2⁻¹⁶` stays one; the two products of two such multiples, `d·K̂` and
/// the chunk's readout term, are multiples of `2⁻³²`, exact on both grids. Both kernels then
/// evaluate the same exact recurrence over the reals. Each key has two entries in `{−1, 1}` and
/// the rest zero: `I − kkᵀ` is then a Householder reflection, so the state stays small without
/// L2 normalisation.
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn chunk_exact_when_no_rounding_reaches_the_carrier() {
    const N: usize = 8;
    let one = 1_i64 << 32;
    let n = i64::try_from(N).expect("N fits i64");
    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };
    for chunk in [2usize, 3, 5, 13, CHUNK_MAX] {
        let entry: Vec<i64> = (0..N * N).map(|_| word(16) << 16).collect();
        let mut q = Vec::with_capacity(chunk * N);
        let mut k = Vec::with_capacity(chunk * N);
        let mut v = Vec::with_capacity(chunk * N);
        let mut beta = Vec::with_capacity(chunk);
        for _ in 0..chunk {
            q.extend((0..N).map(|_| word(16) << 16));
            v.extend((0..N).map(|_| word(16) << 16));
            let first = usize::try_from(word(n).abs()).expect("index fits usize") % N;
            let mut second = usize::try_from(word(n).abs()).expect("index fits usize") % N;
            if second == first {
                second = (second + 1) % N;
            }
            let mut key = vec![0i64; N];
            key[first] = if word(2) < 0 { -one } else { one };
            key[second] = if word(2) < 0 { -one } else { one };
            k.extend_from_slice(&key);
            beta.push(if word(4) == 0 { 0 } else { one });
        }
        let decay = vec![one; chunk];

        let mut s_ora = entry.clone();
        let mut c_ora = one;
        let mut want = Vec::with_capacity(chunk * N);
        for t in 0..chunk {
            want.extend(
                delta_head_step_ref(
                    &mut s_ora,
                    &mut c_ora,
                    &q[t * N..(t + 1) * N],
                    &k[t * N..(t + 1) * N],
                    &v[t * N..(t + 1) * N],
                    decay[t],
                    beta[t],
                )
                .expect("oracle step"),
            );
        }
        let mut s_chk = entry.clone();
        let mut c_chk = one;
        let got = delta_head_chunk(
            &mut s_chk, &mut c_chk, &q, &k, &v, &decay, &beta, N, N, chunk,
        )
        .expect("chunk");
        assert_ne!(
            s_ora, entry,
            "chunk {chunk}: the family left the oracle's state unchanged"
        );
        assert!(
            want.iter().any(|&o| o != 0),
            "chunk {chunk}: every oracle readout is zero"
        );
        assert_eq!(got, want, "chunk {chunk}: readouts differ");
        assert_eq!(s_chk, s_ora, "chunk {chunk}: exit states differ");
        assert_eq!(c_chk, c_ora, "chunk {chunk}: exit decays differ");
    }
}

/// `chunk_refusal_leaves_state_untouched`: for every chunk length `C` from 1 to `CHUNK_MAX`, two
/// overflow refusals leave `s` and `c` exactly as they entered. (1) A value near `i64::MAX` as
/// every value word: with `C = 1` the oracle refuses at `v_j − m_j`, `m_j < 0`; with `C >= 2` the
/// chunk refuses in the entry right-hand side `mul_q32_prec(β_t, v_j)` of step 0. (2) Value words
/// of `(2 + t)·2¹⁶`: every product fits and every step composes, and the exit state then leaves
/// [`STATE_BOUND`], so the narrow refuses after the whole composition (`C = 1`: the oracle's
/// first write refuses).
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn chunk_refusal_leaves_state_untouched() {
    const N: usize = 4;
    let one = 1_i64 << 32;
    let near_max = i64::MAX - 7;
    let mut rng = 0x94d0_494e_c133_7b3f_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };
    for chunk in 1..=CHUNK_MAX {
        let k: Vec<i64> = (0..chunk)
            .flat_map(|_| {
                let mut key = vec![0i64; N];
                key[0] = one;
                key
            })
            .collect();
        let q: Vec<i64> = (0..chunk * N).map(|_| word(1 << 20)).collect();
        let beta = vec![one; chunk];
        let decay = vec![one; chunk];

        let mut entry_max: Vec<i64> = (0..N * N).map(|_| word(1 << 20)).collect();
        for x in &mut entry_max[..N] {
            *x = -word(1 << 20).abs() - 1;
        }
        let v_max = vec![near_max; chunk * N];
        let (mut s_max, mut c_max) = (entry_max.clone(), one);
        let r_max = delta_head_chunk(
            &mut s_max, &mut c_max, &q, &k, &v_max, &decay, &beta, N, N, chunk,
        );
        assert!(
            matches!(r_max, Err(StepError::Overflow)),
            "chunk {chunk}: a value near i64::MAX must refuse with Overflow, got {r_max:?}"
        );
        assert_eq!(
            s_max, entry_max,
            "chunk {chunk}: the refusal wrote a state word"
        );
        assert_eq!(c_max, one, "chunk {chunk}: the refusal wrote the decay");

        let entry_wide: Vec<i64> = (0..N * N).map(|_| word(1 << 20)).collect();
        let v_wide: Vec<i64> = (0..chunk)
            .flat_map(|t| {
                let base = i64::try_from(2 + t).expect("step index fits i64");
                vec![base << 48; N]
            })
            .collect();
        let (mut s_wide, mut c_wide) = (entry_wide.clone(), one);
        let r_wide = delta_head_chunk(
            &mut s_wide,
            &mut c_wide,
            &q,
            &k,
            &v_wide,
            &decay,
            &beta,
            N,
            N,
            chunk,
        );
        assert!(
            matches!(r_wide, Err(StepError::Overflow)),
            "chunk {chunk}: an exit state over STATE_BOUND must refuse with Overflow, got {r_wide:?}"
        );
        assert_eq!(
            s_wide, entry_wide,
            "chunk {chunk}: the refusal wrote a state word"
        );
        assert_eq!(c_wide, one, "chunk {chunk}: the refusal wrote the decay");
    }
}

/// An empty head: with no key row the oracle returns `dv` zero readouts and writes only the
/// decay; with no value column it returns no readout; the chunk refuses both with
/// [`StepError::BadConfig`] before any write.
#[test]
fn step_and_chunk_on_an_empty_head() {
    let one = 1_i64 << 32;
    let (decay, beta) = (one - 5, one / 2);

    let v = vec![3 * one / 2, -one / 4];
    let mut no_rows_state: Vec<i64> = Vec::new();
    let mut no_rows_decay = one;
    let no_rows_out = delta_head_step_ref(
        &mut no_rows_state,
        &mut no_rows_decay,
        &[],
        &[],
        &v,
        decay,
        beta,
    )
    .expect("no key row");
    assert_eq!(no_rows_out, vec![0; 2]);
    assert!(no_rows_state.is_empty());
    assert_eq!(no_rows_decay, decay);

    let (k, q) = (vec![one; 3], vec![one / 2; 3]);
    let mut no_cols_state: Vec<i64> = Vec::new();
    let mut no_cols_decay = one;
    let no_cols_out = delta_head_step_ref(
        &mut no_cols_state,
        &mut no_cols_decay,
        &q,
        &k,
        &[],
        decay,
        beta,
    )
    .expect("no value column");
    assert!(no_cols_out.is_empty());
    assert!(no_cols_state.is_empty());
    assert_eq!(no_cols_decay, decay);

    for (dk, dv) in [(0usize, 3usize), (3, 0)] {
        let mut state = vec![7; dk * dv];
        let mut scale = one;
        let r = delta_head_chunk(
            &mut state,
            &mut scale,
            &vec![0; dk],
            &vec![0; dk],
            &vec![0; dv],
            &[decay],
            &[beta],
            dk,
            dv,
            1,
        );
        assert!(
            matches!(r, Err(StepError::BadConfig(_))),
            "dk = {dk}, dv = {dv}: an empty head must refuse with BadConfig, got {r:?}"
        );
        assert!(state.iter().all(|&x| x == 7));
        assert_eq!(scale, one);
    }
}

/// A random multi-column affine block on one layer. `q = k` per column, a unity `ssm_norm` gain,
/// `a = dt = 0`, and `ssm_a` chosen so the engine's `α = exp(ssm_a · softplus(0))` is the witness
/// decay near 0.98. Returns the layer's parameters and the `k` columns.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "random synthetic fixed-point inputs; α target is a real constant"
)]
fn random_affine_block(g: &AffineGeom, k: usize, seed: u64) -> (AffineVectors, Vec<[Vec<i64>; 4]>) {
    let key_dim = g.n_k_heads * g.head_k;
    let val_dim = g.n_v_heads * g.head_v;
    let sp = fixed_softplus(0).expect("softplus(0)");
    let target = 0.98f64;
    let ssm_a = (target.ln() * (1u64 << 32) as f64 * (1u64 << 32) as f64 / sp as f64) as i64;
    let p = AffineVectors {
        conv: vec![0; g.conv_kernel * (2 * key_dim + val_dim)],
        dt: vec![0; g.n_v_heads],
        a: vec![ssm_a; g.n_v_heads],
        norm: vec![1i64 << 32; g.head_v],
    };
    let mut rng = seed;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };
    let cols = (0..k)
        .map(|_| {
            let keys: Vec<i64> = (0..key_dim).map(|_| word(1 << 33)).collect();
            let mut conv = keys.clone();
            conv.extend_from_slice(&keys);
            conv.extend((0..val_dim).map(|_| word(1 << 33)));
            [
                conv,
                (0..val_dim).map(|_| word(1 << 33)).collect(),
                (0..g.n_v_heads).map(|_| word(1 << 33).abs()).collect(),
                vec![0i64; g.n_v_heads],
            ]
        })
        .collect();
    (p, cols)
}

/// Every head's state words in whole-head layout plus each slice's deferred decay `(head, c)`.
fn layer_state_words(
    layer: &AffineLayer,
    g: &AffineGeom,
    slices: usize,
) -> (Vec<i64>, Vec<(usize, i64)>) {
    let w = g.head_v / slices;
    let mut words = vec![0i64; g.n_v_heads * g.head_k * g.head_v];
    let mut scales = Vec::new();
    for (t, m) in layer.heads.iter().enumerate() {
        let head = m.lock();
        let (h, sl) = (t / slices, t % slices);
        let HeadState::Q32 { ref s, c } = head.state else {
            panic!("expected Q32 head state");
        };
        for i in 0..g.head_k {
            let at = h * g.head_k * g.head_v + i * g.head_v + sl * w;
            words[at..at + w].copy_from_slice(&s[i * w..(i + 1) * w]);
        }
        scales.push((h, c));
    }
    (words, scales)
}

/// `flag_off_is_baseline`: the stage-1 per-step path is bit-identical to the existing one-column
/// oracle for a multi-column block (outputs, state words and deferred decay).
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the test builds a random block, runs both paths and compares them"
)]
fn exact_scan_off_is_bit_identical_to_the_per_step_oracle() {
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 2,
        n_v_heads: 4,
        head_k: 128,
        head_v: 128,
    };
    let slices = 1usize;
    let eps = 4295i64;
    let (p, cols) = random_affine_block(&g, 3, 0x0f0f_0f0f_1234_5678);

    let mut st_off = AffineState::with_slices_carrier(&g, 1, slices, Carrier::Q32);
    let layer_off = st_off.layer_mut(0).expect("layer");
    let refs: Vec<AffineCol<'_>> = cols
        .iter()
        .map(|[c, z, b, a]| (c.as_slice(), z.as_slice(), b.as_slice(), a.as_slice()))
        .collect();
    let (out_off, _raw_off) = delta_heads_cols_impl(
        layer_off,
        &g,
        &p,
        &refs,
        eps,
        true,
        None,
        false,
        Carrier::Q32,
    )
    .expect("per-step");
    let (words_off, scales_off) = layer_state_words(layer_off, &g, slices);

    let mut st_o = AffineState::with_slices_carrier(&g, 1, slices, Carrier::Q32);
    let layer_o = st_o.layer_mut(0).expect("oracle layer");
    let step =
        |s: &mut [i64], c: &mut i64, q: &[i64], k: &[i64], v: &[i64], decay: i64, beta: i64| {
            delta_head_step(s, c, q, k, v, decay, beta)
        };
    let mut out_oracle = Vec::with_capacity(cols.len());
    for [conv, z, b, a] in &cols {
        out_oracle.push(
            delta_heads_custom(layer_o, &g, &p, conv, z, b, a, eps, true, step).expect("oracle"),
        );
    }
    let (words_oracle, scales_oracle) = layer_state_words(layer_o, &g, slices);

    assert_eq!(
        out_off, out_oracle,
        "flag-off outputs differ from the oracle"
    );
    assert_eq!(
        words_off, words_oracle,
        "flag-off state differs from the oracle"
    );
    assert_eq!(
        scales_off, scales_oracle,
        "flag-off deferred decay differs from the oracle"
    );
}

/// f32 carrier tracks the Q32 per-step oracle within acceptable numerical tolerance.
#[test]
#[allow(
    clippy::similar_names,
    clippy::cast_precision_loss,
    clippy::uninlined_format_args,
    reason = "test harnesses comparing f32 vs q32 parity and formatting stats"
)]
fn f32_carrier_tracks_q32_per_step_oracle() {
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 2,
        n_v_heads: 4,
        head_k: 128,
        head_v: 128,
    };
    let slices = 1usize;
    let eps = 4295i64;
    let (p, cols) = random_affine_block(&g, 3, 0x0f0f_0f0f_1234_5678);

    let mut st_f32 = AffineState::with_slices_carrier(&g, 1, slices, Carrier::F32);
    let layer_f32 = st_f32.layer_mut(0).expect("layer");
    let refs: Vec<AffineCol<'_>> = cols
        .iter()
        .map(|[c, z, b, a]| (c.as_slice(), z.as_slice(), b.as_slice(), a.as_slice()))
        .collect();
    let (out_f32, _raw_f32) = delta_heads_cols_impl(
        layer_f32,
        &g,
        &p,
        &refs,
        eps,
        true,
        None,
        false,
        Carrier::F32,
    )
    .expect("f32 step");

    let mut st_o = AffineState::with_slices_carrier(&g, 1, slices, Carrier::Q32);
    let layer_o = st_o.layer_mut(0).expect("oracle layer");
    let step =
        |s: &mut [i64], c: &mut i64, q: &[i64], k: &[i64], v: &[i64], decay: i64, beta: i64| {
            delta_head_step(s, c, q, k, v, decay, beta)
        };
    let mut out_oracle = Vec::with_capacity(cols.len());
    for [conv, z, b, a] in &cols {
        out_oracle.push(
            delta_heads_custom(layer_o, &g, &p, conv, z, b, a, eps, true, step).expect("oracle"),
        );
    }

    let mut max_abs_diff = 0.0f64;
    let mut max_rel_diff = 0.0f64;
    for (col_f32, col_q32) in out_f32.iter().zip(&out_oracle) {
        for (&yf, &yq) in col_f32.iter().zip(col_q32) {
            let ff = (yf as f64) / 4_294_967_296.0;
            let fq = (yq as f64) / 4_294_967_296.0;
            let diff = (ff - fq).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
            let denom = ff.abs().max(fq.abs());
            if denom > 1e-6 {
                let rel = diff / denom;
                if rel > max_rel_diff {
                    max_rel_diff = rel;
                }
            }
        }
    }
    println!("f32_carrier vs Q32 oracle: max |Δo| = {max_abs_diff:.6e}, max relative diff = {max_rel_diff:.6e}");
    assert!(
        max_abs_diff < 1e-3,
        "max absolute readout deviation {max_abs_diff:e} exceeded 1e-3"
    );
    assert!(
        max_rel_diff < 1e-3,
        "max relative readout deviation {max_rel_diff:e} exceeded 1e-3"
    );
}

/// `chunk_matches_oracle` at the wiring: a `CHUNK_MAX + 6`-column block run through the chunked
/// stage-1 path agrees with the per-step path on every readout and on the real exit state within
/// the epic's `ε/(1 − α)` bound (`Nous.Seq.ChunkedRounding.chunked_discrepancy_uniform_bound`).
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the test builds a random block, runs both paths and compares them"
)]
fn exact_scan_on_agrees_with_per_step_within_bound() {
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 2,
        n_v_heads: 4,
        head_k: 128,
        head_v: 128,
    };
    let slices = 1usize;
    let eps = 4295i64;
    let (p, cols) = random_affine_block(&g, CHUNK_MAX + 6, 0x9e37_79b9_7f4a_7c15);
    let refs: Vec<AffineCol<'_>> = cols
        .iter()
        .map(|[c, z, b, a]| (c.as_slice(), z.as_slice(), b.as_slice(), a.as_slice()))
        .collect();

    let run = |chunked: bool| {
        let mut st = AffineState::with_slices_carrier(&g, 1, slices, Carrier::Q32);
        let layer = st.layer_mut(0).expect("layer");
        let (out, raw) =
            delta_heads_cols_impl(layer, &g, &p, &refs, eps, true, None, chunked, Carrier::Q32)
                .expect("wiring step");
        let (words, scales) = layer_state_words(layer, &g, slices);
        (out, raw, words, scales)
    };
    let (_out_off, raw_off, words_off, scales_off) = run(false);
    let (_out_on, raw_on, words_on, scales_on) = run(true);

    // The chunked path stores the real state at `c = 1`.
    assert!(
        scales_on.iter().all(|&(_, c)| c == 1i64 << 32),
        "chunked exit decay is not 1.0"
    );
    let one = 1i64 << 32;
    let sp = fixed_softplus(0).expect("softplus(0)");
    let decay = fixed_exp(mul_q32(p.a[0], sp).expect("ssm_a · softplus")).expect("exp");
    assert!(decay > 0 && decay < one, "decay {decay} outside (0, 1)");
    let bound = one / (one - decay);

    let mut dev_out = 0i64;
    for (a, b) in raw_on.iter().zip(&raw_off) {
        dev_out = dev_out.max((a - b).abs());
    }
    let mut dev_state = 0i64;
    for (h, &(_, c_off)) in scales_off.iter().enumerate() {
        let base = h * g.head_k * g.head_v;
        for i in base..base + g.head_k * g.head_v {
            let real_off = mul_q32(c_off, words_off[i]).expect("oracle real state");
            dev_state = dev_state.max((words_on[i] - real_off).abs());
        }
    }
    println!(
        "exact-scan wiring deviation: outputs {dev_out} LSB, state {dev_state} LSB, bound {bound} \
         LSB (alpha = {decay} / 2^32, {} columns)",
        cols.len()
    );
    assert!(
        dev_out <= bound,
        "output deviation {dev_out} LSB exceeds the {bound} LSB bound"
    );
    assert!(
        dev_state <= bound,
        "state deviation {dev_state} LSB exceeds the {bound} LSB bound"
    );
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the test runs the same block at several slice counts and compares"
)]
fn exact_scan_chunked_is_slice_separable() {
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 2,
        n_v_heads: 4,
        head_k: 128,
        head_v: 128,
    };
    let eps = 4295i64;
    let (p, cols) = random_affine_block(&g, 5, 0x1357_9bdf_0246_8ace);
    let refs: Vec<AffineCol<'_>> = cols
        .iter()
        .map(|[c, z, b, a]| (c.as_slice(), z.as_slice(), b.as_slice(), a.as_slice()))
        .collect();
    let run = |slices: usize| {
        let mut st = AffineState::with_slices_carrier(&g, 1, slices, Carrier::Q32);
        let layer = st.layer_mut(0).expect("layer");
        let (out, _raw) =
            delta_heads_cols_impl(layer, &g, &p, &refs, eps, true, None, true, Carrier::Q32)
                .expect("chunked step");
        let (words, scales) = layer_state_words(layer, &g, slices);
        assert!(
            scales.iter().all(|&(_, c)| c == 1i64 << 32),
            "chunked exit decay is not 1.0 at {slices} slices"
        );
        (out, words)
    };
    let (out1, words1) = run(1);
    for slices in [2usize, 4] {
        let (out, words) = run(slices);
        assert_eq!(out1, out, "chunked outputs differ at {slices} slices");
        assert_eq!(words1, words, "chunked state differs at {slices} slices");
    }
}

#[test]
#[ignore = "microbench: cargo test --release -- --ignored bench_delta_heads_50_steps"]
#[allow(
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    reason = "microbench test harness"
)]
fn bench_delta_heads_50_steps() {
    use std::time::Instant;
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 16,
        n_v_heads: 16,
        head_k: 128,
        head_v: 128,
    };
    let key_dim = g.n_k_heads * g.head_k;
    let val_dim = g.n_v_heads * g.head_v;
    let conv = vec![123_456_789_i64; 2 * key_dim + val_dim];
    let z = vec![1_122_334_455_i64; val_dim];
    let b = vec![556_677_889_i64; g.n_v_heads];
    let a = vec![998_877_665_i64; g.n_v_heads];
    let eps = 4295i64;

    let p = AffineVectors {
        conv: vec![0; g.conv_kernel * (2 * key_dim + val_dim)],
        dt: vec![1_000_000_i64; g.n_v_heads],
        a: vec![-10_000_000_i64; g.n_v_heads],
        norm: vec![1i64 << 32; g.head_v],
    };

    let n_steps = 50;

    // 1. Measure v0 (today's baseline)
    let mut st_v0 = AffineState::with_slices_carrier(&g, 1, 1, Carrier::Q32);
    let layer_v0 = st_v0.layer_mut(0).unwrap();
    let step_v0 =
        |s: &mut [i64], _c: &mut i64, q: &[i64], k: &[i64], v: &[i64], decay: i64, beta: i64| {
            delta_head_step_v0(s, q, k, v, decay, beta)
        };
    for _ in 0..5 {
        let _ =
            delta_heads_custom(layer_v0, &g, &p, &conv, &z, &b, &a, eps, true, step_v0).unwrap();
    }
    let mut times_v0 = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        let t0 = Instant::now();
        let _ =
            delta_heads_custom(layer_v0, &g, &p, &conv, &z, &b, &a, eps, true, step_v0).unwrap();
        times_v0.push(t0.elapsed().as_micros());
    }
    times_v0.sort_unstable();
    let median_v0 = times_v0[n_steps / 2];

    // 2. Measure ref (new scalar reference)
    let mut st_ref = AffineState::with_slices_carrier(&g, 1, 1, Carrier::Q32);
    let layer_ref = st_ref.layer_mut(0).unwrap();
    let step_ref =
        |s: &mut [i64], c: &mut i64, q: &[i64], k: &[i64], v: &[i64], decay: i64, beta: i64| {
            delta_head_step_ref(s, c, q, k, v, decay, beta)
        };
    for _ in 0..5 {
        let _ =
            delta_heads_custom(layer_ref, &g, &p, &conv, &z, &b, &a, eps, true, step_ref).unwrap();
    }
    let mut times_ref = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        let t0 = Instant::now();
        let _ =
            delta_heads_custom(layer_ref, &g, &p, &conv, &z, &b, &a, eps, true, step_ref).unwrap();
        times_ref.push(t0.elapsed().as_micros());
    }
    times_ref.sort_unstable();
    let median_ref = times_ref[n_steps / 2];

    // 3. Measure fast (AVX2 SIMD)
    let mut st_fast = AffineState::with_slices_carrier(&g, 1, head_slices(g.head_v), Carrier::Q32);
    let layer_fast = st_fast.layer_mut(0).unwrap();
    for _ in 0..5 {
        let _ = delta_heads(layer_fast, &g, &p, &conv, &z, &b, &a, eps, true).unwrap();
    }
    let mut times_fast = Vec::with_capacity(n_steps);
    for _ in 0..n_steps {
        let t0 = Instant::now();
        let _ = delta_heads(layer_fast, &g, &p, &conv, &z, &b, &a, eps, true).unwrap();
        times_fast.push(t0.elapsed().as_micros());
    }
    times_fast.sort_unstable();
    let median_fast = times_fast[n_steps / 2];

    println!(
        "MICROBENCH delta_heads (16 heads pooled, 50 steps):\n  v0 (baseline): {median_v0} µs\n  ref (scalar):   {median_ref} µs\n  fast (AVX2):    {median_fast} µs"
    );
}

#[test]
#[ignore = "timing benchmark: cargo test --release --lib bench_delta_heads_cols_f32_vs_q32 -- --ignored --nocapture"]
#[allow(
    clippy::similar_names,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::uninlined_format_args,
    reason = "timing benchmark harness comparing Q32 vs F32 full DeltaNet stages"
)]
fn bench_delta_heads_cols_f32_vs_q32() {
    use std::time::Instant;
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 16,
        n_v_heads: 16,
        head_k: 128,
        head_v: 128,
    };
    let k = 200; // prefill 200 tokens
    let eps = 4295i64;
    let slices = head_slices(g.head_v);

    let (p, cols) = random_affine_block(&g, k, 0x1234_5678_9ABC_DEF0);
    let col_refs: Vec<AffineCol<'_>> = cols
        .iter()
        .map(|[c, z, b, a]| (c.as_slice(), z.as_slice(), b.as_slice(), a.as_slice()))
        .collect();

    let runs = 5;

    // Warmup Q32
    let mut st_q32 = AffineState::with_slices_carrier(&g, 1, slices, Carrier::Q32);
    let layer_q32 = st_q32.layer_mut(0).unwrap();
    let _ = delta_heads_cols_impl(
        layer_q32,
        &g,
        &p,
        &col_refs,
        eps,
        false,
        None,
        false,
        Carrier::Q32,
    )
    .unwrap();

    let mut best_q32_us = f64::INFINITY;
    for run in 0..runs {
        let mut st = AffineState::with_slices_carrier(&g, 1, slices, Carrier::Q32);
        let layer = st.layer_mut(0).unwrap();
        let t0 = Instant::now();
        let (out, _) = delta_heads_cols_impl(
            layer,
            &g,
            &p,
            &col_refs,
            eps,
            false,
            None,
            false,
            Carrier::Q32,
        )
        .unwrap();
        let dur_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        std::hint::black_box(out);
        println!(
            "  Q32 run {run}: {dur_us:.2} µs ({:.3} ms)",
            dur_us / 1000.0
        );
        if dur_us < best_q32_us {
            best_q32_us = dur_us;
        }
    }

    // Warmup F32
    let mut st_f32 = AffineState::with_slices_carrier(&g, 1, slices, Carrier::F32);
    let layer_f32 = st_f32.layer_mut(0).unwrap();
    let _ = delta_heads_cols_impl(
        layer_f32,
        &g,
        &p,
        &col_refs,
        eps,
        false,
        None,
        false,
        Carrier::F32,
    )
    .unwrap();

    let mut best_f32_us = f64::INFINITY;
    for run in 0..runs {
        let mut st = AffineState::with_slices_carrier(&g, 1, slices, Carrier::F32);
        let layer = st.layer_mut(0).unwrap();
        let t0 = Instant::now();
        let (out, _) = delta_heads_cols_impl(
            layer,
            &g,
            &p,
            &col_refs,
            eps,
            false,
            None,
            false,
            Carrier::F32,
        )
        .unwrap();
        let dur_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        std::hint::black_box(out);
        println!(
            "  F32 run {run}: {dur_us:.2} µs ({:.3} ms)",
            dur_us / 1000.0
        );
        if dur_us < best_f32_us {
            best_f32_us = dur_us;
        }
    }

    let speedup = best_q32_us / best_f32_us;
    println!(
        "\n=== DeltaNet Stages (0, 0.5, 1, 2) Timing (k={k} tokens, single-thread, best of {runs}) ==="
    );
    println!("  Q32.32: {:.3} ms", best_q32_us / 1000.0);
    println!("  F32:    {:.3} ms", best_f32_us / 1000.0);
    println!("  Speedup: {speedup:.2}x");
}

#[test]
#[allow(
    clippy::similar_names,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::uninlined_format_args,
    reason = "test harnesses comparing f32 vs q32 parity and formatting stats"
)]
fn f32_conv_silu_tracks_q32_oracle() {
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 2,
        n_v_heads: 4,
        head_k: 16,
        head_v: 32,
    };
    let channels = 2 * g.n_k_heads * g.head_k + g.n_v_heads * g.head_v;
    let mut rng = 0x5a5a_5a5a_3c3c_3c3c_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng.cast_signed() % bound
    };
    let weights: Vec<i64> = (0..g.conv_kernel * channels)
        .map(|_| word(1 << 30))
        .collect();
    let k = 10;
    let xs: Vec<Vec<i64>> = (0..k)
        .map(|_| (0..channels).map(|_| word(1 << 30)).collect())
        .collect();
    let col_refs: Vec<&[i64]> = xs.iter().map(Vec::as_slice).collect();

    let mut st_q32 = AffineState::with_slices_carrier(&g, 1, 1, Carrier::Q32);
    let layer_q32 = st_q32.layer_mut(0).expect("layer");
    let mut st_f32 = AffineState::with_slices_carrier(&g, 1, 1, Carrier::F32);
    let layer_f32 = st_f32.layer_mut(0).expect("layer");

    let out_q32 =
        conv_silu_cols_carrier(layer_q32, &weights, g.conv_kernel, &col_refs, Carrier::Q32)
            .expect("q32 conv");
    let out_f32 =
        conv_silu_cols_carrier(layer_f32, &weights, g.conv_kernel, &col_refs, Carrier::F32)
            .expect("f32 conv");

    let mut max_abs_diff = 0.0f64;
    let mut max_rel_diff = 0.0f64;
    for (col_f, col_q) in out_f32.iter().zip(&out_q32) {
        for (&yf, &yq) in col_f.iter().zip(col_q) {
            let ff = (yf as f64) / 4_294_967_296.0;
            let fq = (yq as f64) / 4_294_967_296.0;
            let diff = (ff - fq).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
            let denom = ff.abs().max(fq.abs());
            if denom > 1e-6 {
                let rel = diff / denom;
                if rel > max_rel_diff {
                    max_rel_diff = rel;
                }
            }
        }
    }
    println!("f32 conv+silu vs Q32 oracle: max |Δo| = {max_abs_diff:.6e}, max relative diff = {max_rel_diff:.6e}");
    assert!(
        max_abs_diff < 1e-3,
        "max absolute conv deviation {max_abs_diff:e} exceeded 1e-3"
    );
    assert!(
        max_rel_diff < 1e-3,
        "max relative conv deviation {max_rel_diff:e} exceeded 1e-3"
    );
}

#[test]
#[ignore = "timing benchmark: cargo test --release --lib bench_conv_silu_f32_prefill_and_decode -- --ignored --nocapture"]
#[allow(
    clippy::similar_names,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::uninlined_format_args,
    reason = "timing benchmark harness comparing Q32 vs F32 conv_silu"
)]
fn bench_conv_silu_f32_prefill_and_decode() {
    use std::time::Instant;
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 16,
        n_v_heads: 16,
        head_k: 128,
        head_v: 128,
    };
    let channels = 2 * g.n_k_heads * g.head_k + g.n_v_heads * g.head_v;
    let mut rng = 0x5a5a_5a5a_3c3c_3c3c_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng.cast_signed() % bound
    };
    let weights: Vec<i64> = (0..g.conv_kernel * channels)
        .map(|_| word(1 << 30))
        .collect();

    // 1. Decode benchmark (k = 1, 200 reps)
    let decode_reps = 200;
    let decode_xs: Vec<Vec<i64>> = (0..decode_reps)
        .map(|_| (0..channels).map(|_| word(1 << 30)).collect())
        .collect();

    let runs = 5;

    // Decode Q32
    let mut best_decode_q32_us = f64::INFINITY;
    for _ in 0..runs {
        let mut st = AffineState::with_slices_carrier(&g, 1, 1, Carrier::Q32);
        let layer = st.layer_mut(0).unwrap();
        let t0 = Instant::now();
        for x in &decode_xs {
            let out = conv_silu_cols_carrier(
                layer,
                &weights,
                g.conv_kernel,
                &[x.as_slice()],
                Carrier::Q32,
            )
            .unwrap();
            std::hint::black_box(out);
        }
        let dur_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (decode_reps as f64);
        if dur_us < best_decode_q32_us {
            best_decode_q32_us = dur_us;
        }
    }

    // Decode F32
    let mut best_decode_f32_us = f64::INFINITY;
    for _ in 0..runs {
        let mut st = AffineState::with_slices_carrier(&g, 1, 1, Carrier::F32);
        let layer = st.layer_mut(0).unwrap();
        let t0 = Instant::now();
        for x in &decode_xs {
            let out = conv_silu_cols_carrier(
                layer,
                &weights,
                g.conv_kernel,
                &[x.as_slice()],
                Carrier::F32,
            )
            .unwrap();
            std::hint::black_box(out);
        }
        let dur_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (decode_reps as f64);
        if dur_us < best_decode_f32_us {
            best_decode_f32_us = dur_us;
        }
    }

    // 2. Prefill benchmark (k = 200)
    let k_prefill = 200;
    let prefill_xs: Vec<Vec<i64>> = (0..k_prefill)
        .map(|_| (0..channels).map(|_| word(1 << 30)).collect())
        .collect();
    let prefill_refs: Vec<&[i64]> = prefill_xs.iter().map(Vec::as_slice).collect();

    // Prefill Q32
    let mut best_prefill_q32_us = f64::INFINITY;
    for _ in 0..runs {
        let mut st = AffineState::with_slices_carrier(&g, 1, 1, Carrier::Q32);
        let layer = st.layer_mut(0).unwrap();
        let t0 = Instant::now();
        let out =
            conv_silu_cols_carrier(layer, &weights, g.conv_kernel, &prefill_refs, Carrier::Q32)
                .unwrap();
        std::hint::black_box(out);
        let dur_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        if dur_us < best_prefill_q32_us {
            best_prefill_q32_us = dur_us;
        }
    }

    // Prefill F32
    let mut best_prefill_f32_us = f64::INFINITY;
    for _ in 0..runs {
        let mut st = AffineState::with_slices_carrier(&g, 1, 1, Carrier::F32);
        let layer = st.layer_mut(0).unwrap();
        let t0 = Instant::now();
        let out =
            conv_silu_cols_carrier(layer, &weights, g.conv_kernel, &prefill_refs, Carrier::F32)
                .unwrap();
        std::hint::black_box(out);
        let dur_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        if dur_us < best_prefill_f32_us {
            best_prefill_f32_us = dur_us;
        }
    }

    println!("\n=== Conv+SiLU Timing (channels={channels}, kernel=4, best of {runs}) ===");
    println!(
        "  Decode (k=1) Q32: {:.2} µs/token ({:.4} ms/token)",
        best_decode_q32_us,
        best_decode_q32_us / 1000.0
    );
    println!(
        "  Decode (k=1) F32: {:.2} µs/token ({:.4} ms/token)",
        best_decode_f32_us,
        best_decode_f32_us / 1000.0
    );
    println!(
        "  Decode Speedup:   {:.2}x",
        best_decode_q32_us / best_decode_f32_us
    );
    println!(
        "  Prefill (k=200) Q32: {:.2} µs/token ({:.3} ms total)",
        best_prefill_q32_us / (k_prefill as f64),
        best_prefill_q32_us / 1000.0
    );
    println!(
        "  Prefill (k=200) F32: {:.2} µs/token ({:.3} ms total)",
        best_prefill_f32_us / (k_prefill as f64),
        best_prefill_f32_us / 1000.0
    );
    println!(
        "  Prefill Speedup:     {:.2}x",
        best_prefill_q32_us / best_prefill_f32_us
    );
}

#[test]
#[ignore = "timing benchmark: cargo test --release --lib bench_affine_heads_f32_decode -- --ignored --nocapture"]
#[allow(
    clippy::similar_names,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::uninlined_format_args,
    reason = "timing benchmark harness comparing Q32 vs F32 decode heads"
)]
fn bench_affine_heads_f32_decode() {
    use std::time::Instant;
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 16,
        n_v_heads: 16,
        head_k: 128,
        head_v: 128,
    };
    let eps = 4295i64;
    let slices = head_slices(g.head_v);
    let (p, cols) = random_affine_block(&g, 1, 0x1234_5678_9ABC_DEF0);
    let col_refs: Vec<AffineCol<'_>> = cols
        .iter()
        .map(|[c, z, b, a]| (c.as_slice(), z.as_slice(), b.as_slice(), a.as_slice()))
        .collect();

    let runs = 5;
    let reps = 200;

    let mut best_q32_us = f64::INFINITY;
    for _ in 0..runs {
        let mut st = AffineState::with_slices_carrier(&g, 1, slices, Carrier::Q32);
        let layer = st.layer_mut(0).unwrap();
        let t0 = Instant::now();
        for _ in 0..reps {
            let (out, _) = delta_heads_cols_impl(
                layer,
                &g,
                &p,
                &col_refs,
                eps,
                true,
                None,
                false,
                Carrier::Q32,
            )
            .unwrap();
            std::hint::black_box(out);
        }
        let dur_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (reps as f64);
        if dur_us < best_q32_us {
            best_q32_us = dur_us;
        }
    }

    let mut best_f32_us = f64::INFINITY;
    for _ in 0..runs {
        let mut st = AffineState::with_slices_carrier(&g, 1, slices, Carrier::F32);
        let layer = st.layer_mut(0).unwrap();
        let t0 = Instant::now();
        for _ in 0..reps {
            let (out, _) = delta_heads_cols_impl(
                layer,
                &g,
                &p,
                &col_refs,
                eps,
                true,
                None,
                false,
                Carrier::F32,
            )
            .unwrap();
            std::hint::black_box(out);
        }
        let dur_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (reps as f64);
        if dur_us < best_f32_us {
            best_f32_us = dur_us;
        }
    }

    // Fused conv + DeltaNet decode
    let key_dim = g.n_k_heads * g.head_k;
    let val_dim = g.n_v_heads * g.head_v;
    let channels = 2 * key_dim + val_dim;
    let mut rng = 0x5a5a_1234_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };
    let raw_input: Vec<i64> = (0..channels).map(|_| word(1 << 30)).collect();
    let z_in: Vec<i64> = (0..val_dim).map(|_| word(1 << 30)).collect();
    let b_in: Vec<i64> = (0..g.n_v_heads).map(|_| word(1 << 30).abs()).collect();
    let a_in: Vec<i64> = vec![0i64; g.n_v_heads];

    let mut best_fused_f32_us = f64::INFINITY;
    for _ in 0..runs {
        let mut st = AffineState::with_slices_carrier(&g, 1, slices, Carrier::F32);
        let layer = st.layer_mut(0).unwrap();
        let t0 = Instant::now();
        for _ in 0..reps {
            let conv_staged =
                conv_silu_cols(layer, &p.conv, g.conv_kernel, &[raw_input.as_slice()]).unwrap();
            let col_fused: Vec<AffineCol<'_>> = vec![(
                conv_staged[0].as_slice(),
                z_in.as_slice(),
                b_in.as_slice(),
                a_in.as_slice(),
            )];
            let (out, _) = delta_heads_cols_impl(
                layer,
                &g,
                &p,
                &col_fused,
                eps,
                true,
                None,
                false,
                Carrier::F32,
            )
            .unwrap();
            std::hint::black_box(out);
        }
        let dur_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (reps as f64);
        if dur_us < best_fused_f32_us {
            best_fused_f32_us = dur_us;
        }
    }

    println!("\n=== Affine Heads Decode Timing (k=1, best of {runs}) ===");
    println!(
        "  Q32 (per layer): {:.2} µs/token ({:.4} ms/token for 18 layers)",
        best_q32_us,
        best_q32_us * 18.0 / 1000.0
    );
    println!(
        "  F32 unfused (per layer): {:.2} µs/token ({:.4} ms/token for 18 layers)",
        best_f32_us,
        best_f32_us * 18.0 / 1000.0
    );
    println!(
        "  F32 fused conv+DeltaNet (per layer): {:.2} µs/token ({:.4} ms/token for 18 layers)",
        best_fused_f32_us,
        best_fused_f32_us * 18.0 / 1000.0
    );
    println!("  Speedup vs Q32:  {:.2}x", best_q32_us / best_fused_f32_us);
}

#[test]
#[allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "test comparing Q32 vs F32 fused conv+deltanet"
)]
fn test_fused_conv_deltanet_tracks_oracle_at_k1() {
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 16,
        n_v_heads: 16,
        head_k: 128,
        head_v: 128,
    };
    let key_dim = g.n_k_heads * g.head_k;
    let val_dim = g.n_v_heads * g.head_v;
    let ch = 2 * key_dim + val_dim;
    let slices = 1usize;
    let eps = 4295i64;

    let mut rng = 0xbeef_cafe_1234_5678_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };

    let sp = fixed_softplus(0).expect("softplus(0)");
    let target = 0.98f64;
    let ssm_a = (target.ln() * (1u64 << 32) as f64 * (1u64 << 32) as f64 / sp as f64) as i64;

    let p = AffineVectors {
        conv: (0..g.conv_kernel * ch).map(|_| word(1 << 30)).collect(),
        dt: vec![0i64; g.n_v_heads],
        a: vec![ssm_a; g.n_v_heads],
        norm: vec![1i64 << 32; g.head_v],
    };

    let raw_input: Vec<i64> = (0..ch).map(|_| word(1 << 30)).collect();
    let z: Vec<i64> = (0..val_dim).map(|_| word(1 << 30)).collect();
    let b: Vec<i64> = (0..g.n_v_heads).map(|_| word(1 << 30).abs()).collect();
    let a: Vec<i64> = vec![0i64; g.n_v_heads];

    let mut st_q32 = AffineState::with_slices_carrier(&g, 1, slices, Carrier::Q32);
    let layer_q32 = st_q32.layer_mut(0).expect("layer");
    let conv_q32 = conv_silu_cols(layer_q32, &p.conv, g.conv_kernel, &[raw_input.as_slice()])
        .expect("q32 conv");
    let cols_q32: Vec<AffineCol<'_>> = vec![(
        conv_q32[0].as_slice(),
        z.as_slice(),
        b.as_slice(),
        a.as_slice(),
    )];
    let out_q32 =
        delta_heads_cols_carrier(layer_q32, &g, &p, &cols_q32, eps, true, None, Carrier::Q32)
            .expect("q32 heads");

    let mut st_f32 = AffineState::with_slices_carrier(&g, 1, slices, Carrier::F32);
    let layer_f32 = st_f32.layer_mut(0).expect("layer");
    let conv_f32 = conv_silu_cols(layer_f32, &p.conv, g.conv_kernel, &[raw_input.as_slice()])
        .expect("f32 conv");
    let cols_f32: Vec<AffineCol<'_>> = vec![(
        conv_f32[0].as_slice(),
        z.as_slice(),
        b.as_slice(),
        a.as_slice(),
    )];
    let out_f32 =
        delta_heads_cols_carrier(layer_f32, &g, &p, &cols_f32, eps, true, None, Carrier::F32)
            .expect("f32 heads");

    let mut max_abs_diff = 0.0f64;
    for (yf, yq) in out_f32[0].iter().zip(&out_q32[0]) {
        let ff = (*yf as f64) / 4_294_967_296.0;
        let fq = (*yq as f64) / 4_294_967_296.0;
        let diff = (ff - fq).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
    }
    println!("fused conv+deltanet k=1 vs Q32 oracle: max |Δo| = {max_abs_diff:.6e}");
    assert!(max_abs_diff < 1e-3, "max abs diff {max_abs_diff:e} >= 1e-3");
}

#[test]
#[allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "test comparing Q32 vs F32 fused conv+deltanet"
)]
fn test_fused_conv_deltanet_tracks_oracle_at_k5() {
    let g = AffineGeom {
        conv_kernel: 4,
        n_k_heads: 16,
        n_v_heads: 16,
        head_k: 128,
        head_v: 128,
    };
    let key_dim = g.n_k_heads * g.head_k;
    let val_dim = g.n_v_heads * g.head_v;
    let ch = 2 * key_dim + val_dim;
    let slices = 1usize;
    let eps = 4295i64;
    let k = 5;

    let mut rng = 0xcafe_beef_8765_4321_u64;
    let mut word = |bound: i64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as i64) % bound
    };

    let sp = fixed_softplus(0).expect("softplus(0)");
    let target = 0.98f64;
    let ssm_a = (target.ln() * (1u64 << 32) as f64 * (1u64 << 32) as f64 / sp as f64) as i64;

    let p = AffineVectors {
        conv: (0..g.conv_kernel * ch).map(|_| word(1 << 30)).collect(),
        dt: vec![0i64; g.n_v_heads],
        a: vec![ssm_a; g.n_v_heads],
        norm: vec![1i64 << 32; g.head_v],
    };

    let raw_inputs: Vec<Vec<i64>> = (0..k)
        .map(|_| (0..ch).map(|_| word(1 << 30)).collect())
        .collect();
    let raw_refs: Vec<&[i64]> = raw_inputs.iter().map(Vec::as_slice).collect();

    let z: Vec<Vec<i64>> = (0..k)
        .map(|_| (0..val_dim).map(|_| word(1 << 30)).collect())
        .collect();
    let b: Vec<Vec<i64>> = (0..k)
        .map(|_| (0..g.n_v_heads).map(|_| word(1 << 30).abs()).collect())
        .collect();
    let a: Vec<Vec<i64>> = (0..k).map(|_| vec![0i64; g.n_v_heads]).collect();

    let mut st_q32 = AffineState::with_slices_carrier(&g, 1, slices, Carrier::Q32);
    let layer_q32 = st_q32.layer_mut(0).expect("layer");
    let conv_q32 = conv_silu_cols(layer_q32, &p.conv, g.conv_kernel, &raw_refs).expect("q32 conv");
    let cols_q32: Vec<AffineCol<'_>> = (0..k)
        .map(|c| {
            (
                conv_q32[c].as_slice(),
                z[c].as_slice(),
                b[c].as_slice(),
                a[c].as_slice(),
            )
        })
        .collect();
    let out_q32 =
        delta_heads_cols_carrier(layer_q32, &g, &p, &cols_q32, eps, true, None, Carrier::Q32)
            .expect("q32 heads");

    let mut st_f32 = AffineState::with_slices_carrier(&g, 1, slices, Carrier::F32);
    let layer_f32 = st_f32.layer_mut(0).expect("layer");
    let conv_f32 = conv_silu_cols(layer_f32, &p.conv, g.conv_kernel, &raw_refs).expect("f32 conv");
    let cols_f32: Vec<AffineCol<'_>> = (0..k)
        .map(|c| {
            (
                conv_f32[c].as_slice(),
                z[c].as_slice(),
                b[c].as_slice(),
                a[c].as_slice(),
            )
        })
        .collect();
    let out_f32 =
        delta_heads_cols_carrier(layer_f32, &g, &p, &cols_f32, eps, true, None, Carrier::F32)
            .expect("f32 heads");

    let mut max_abs_diff = 0.0f64;
    for c in 0..k {
        for (yf, yq) in out_f32[c].iter().zip(&out_q32[c]) {
            let ff = (*yf as f64) / 4_294_967_296.0;
            let fq = (*yq as f64) / 4_294_967_296.0;
            let diff = (ff - fq).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
        }
    }
    println!("fused conv+deltanet k=5 vs Q32 oracle: max |Δo| = {max_abs_diff:.6e}");
    assert!(max_abs_diff < 1e-3, "max abs diff {max_abs_diff:e} >= 1e-3");
}

// ---------------------------------------------------------------------------
// The chunk scan: exit pairs, their affine composition, the readout correction.
//
// The pair convention and its laws are stated on `delta_chunk_pair`: `a` is the linear part of
// the chunk's transition (the step map `S ↦ α(I − βkkᵀ)S + βkvᵀ` composed over the chunk, an
// operator — a scalar exit decay only in the inhibition-free degenerate case), `b` the exit
// state from the zero entry state, both handed on at a carrier of 1. Every law here is
// measured against the per-step oracle over the fixture family the chunk discrepancy bound
// assumes, and asserts a stated bound with its measured maximum printed.

/// The pair applied wordwise: `e[l] = mul_q32(S[l], c)` (the entry carrier folded first, the
/// identity at the `2³²` the pairs hand on), then
/// `out[j] = round_shift_32(Σ_l a[j, l]·e[l]) + b[j]` with exact `i128` rows.
#[allow(
    clippy::many_single_char_names,
    reason = "a, b, s, c are the recurrence's symbols"
)]
fn apply_pair(
    a: &[i64],
    b: &[i64],
    s: &[i64],
    c: i64,
    dk: usize,
    dv: usize,
) -> Result<Vec<i64>, StepError> {
    let mut entry = vec![0i64; dk * dv];
    for (w, &word) in s.iter().enumerate() {
        entry[w] = mul_q32(word, c).ok_or(StepError::Overflow)?;
    }
    let mut out = vec![0i64; dk * dv];
    for j in 0..dk {
        for t in 0..dv {
            let mut acc: i128 = 0;
            for l in 0..dk {
                acc = acc
                    .checked_add(i128::from(a[j * dk + l]) * i128::from(entry[l * dv + t]))
                    .ok_or(StepError::Overflow)?;
            }
            let scaled = i64::try_from(round_shift_32(acc)).map_err(|_| StepError::Overflow)?;
            out[j * dv + t] = scaled
                .checked_add(b[j * dv + t])
                .ok_or(StepError::Overflow)?;
        }
    }
    Ok(out)
}

/// The stated exit-state bound of a chunk-scan composition over `pieces`, in whole Q32.32 LSB.
/// Each piece's one-chunk discrepancy ([`chunk_discrepancy_bounds`]) enters the composed
/// result twice, once when the pair's probed operator absorbs the entry response and once when
/// the applied form re-reads it, and the fold multiplies the earlier piece's carry by the
/// later piece's contracted operator (the step map has spectral norm at most `α < 1` on the
/// fixture family), so the pieces add without amplification. Four times their sum, plus the
/// sequential bound over the whole run, holds with the margin the measured maximums print.
pub(super) fn scan_state_lsb(pieces: &[usize]) -> i64 {
    let total: usize = pieces.iter().sum();
    let per: i64 = pieces.iter().map(|&c| chunk_discrepancy_bounds(c).1).sum();
    4 * per + chunk_discrepancy_bounds(total).1
}

/// The stated readout bound of a chunk-scan composition over `pieces`, in whole Q32.32 LSB,
/// derived as [`scan_state_lsb`] is, on the readout half of the discrepancy bounds.
pub(super) fn scan_readout_lsb(pieces: &[usize]) -> i64 {
    let total: usize = pieces.iter().sum();
    let per: i64 = pieces.iter().map(|&c| chunk_discrepancy_bounds(c).0).sum();
    4 * per + chunk_discrepancy_bounds(total).0
}

/// The sequential oracle over `decay.len()` steps from one entry: every step through
/// [`delta_head_step_ref`], the readouts collected in order, the exit state left in
/// `(s, c)` at the deferred carrier.
#[allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "s, c, q, k, v are the recurrence's symbols"
)]
fn oracle_run(
    s_ora: &mut [i64],
    c_ora: &mut i64,
    q: &[i64],
    k: &[i64],
    v: &[i64],
    decay: &[i64],
    beta: &[i64],
    dk: usize,
    dv: usize,
) -> Vec<i64> {
    let steps = decay.len();
    let mut readouts = Vec::with_capacity(steps * dv);
    for t in 0..steps {
        readouts.extend(
            delta_head_step_ref(
                s_ora,
                c_ora,
                &q[t * dk..(t + 1) * dk],
                &k[t * dk..(t + 1) * dk],
                &v[t * dv..(t + 1) * dv],
                decay[t],
                beta[t],
            )
            .expect("oracle step"),
        );
    }
    readouts
}

/// The pairs of `pieces` consecutive chunks, folded through [`delta_chunk_compose`] in
/// sequence order and applied to the entry state words (carrier `2³²`).
#[allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "q, k, v are the recurrence's symbols; the fold is the scan itself"
)]
fn scan_apply(
    entry: &[i64],
    q: &[i64],
    k: &[i64],
    v: &[i64],
    decay: &[i64],
    beta: &[i64],
    pieces: &[usize],
    dk: usize,
    dv: usize,
) -> Result<Vec<i64>, StepError> {
    let mut off_q = 0usize;
    let mut off_v = 0usize;
    let mut off_s = 0usize;
    let mut acc: Option<(Vec<i64>, Vec<i64>)> = None;
    for &len in pieces {
        let pair = delta_chunk_pair(
            &q[off_q..off_q + len * dk],
            &k[off_q..off_q + len * dk],
            &v[off_v..off_v + len * dv],
            &decay[off_s..off_s + len],
            &beta[off_s..off_s + len],
            dk,
            dv,
            len,
        )?;
        off_q += len * dk;
        off_v += len * dv;
        off_s += len;
        acc = Some(match acc {
            None => pair,
            Some((pa, pb)) => delta_chunk_compose(&pair.0, &pair.1, &pa, &pb, dk)?,
        });
    }
    let (a, b) = acc.expect("at least one piece");
    apply_pair(&a, &b, entry, 1_i64 << 32, dk, dv)
}

/// The xorshift word of the scan fixtures, as a free function so its `&mut u64` borrow never
/// outlives a call (a closure over `rng` would hold it across the `chunk_case` draws).
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn scan_word(rng: &mut u64, bound: i64) -> i64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    (*rng as i64) % bound
}

/// `chunk_scan_composition_matches_oracle`: for every total length `C` from 2 to `CHUNK_MAX`,
/// the composition of two chunk exit pairs folded through [`delta_chunk_compose`] and applied
/// to the entry equals the per-step oracle's exit state within the stated bound
/// ([`scan_state_lsb`], the pieces' `B_S` of [`chunk_discrepancy_bounds`] four times over plus
/// the sequential bound over the whole run); at selected lengths three and eight pieces compose
/// too, and `C = 1` is covered by [`chunk_pair_applies_within_bound`]. The measured maximum is
/// printed.
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs; the loop over the \
              chunk lengths is the test"
)]
fn chunk_scan_composition_matches_oracle() {
    const N: usize = 16;
    let one = 1_i64 << 32;
    let decay_lo = 98 * one / 100 + 1;
    let decay_span = one / 100 - 1;
    let q_scale = fixed_rsqrt(i64::try_from(N).expect("N fits i64") << 32).expect("rsqrt");
    let mut rng = 0x7c15_4d3f_8b2e_a911_u64;
    let check = |pieces: &[usize], entry: &[i64], case: &ChunkCase| {
        let (dk, dv) = (N, N);
        let mut s_ora = entry.to_vec();
        let mut c_ora = one;
        oracle_run(
            &mut s_ora,
            &mut c_ora,
            &case.q,
            &case.k,
            &case.v,
            &case.decay,
            &case.beta,
            dk,
            dv,
        );
        let applied = scan_apply(
            entry,
            &case.q,
            &case.k,
            &case.v,
            &case.decay,
            &case.beta,
            pieces,
            dk,
            dv,
        )
        .expect("scan");
        // Real states in 2⁻⁶⁴ units: the applied pair sits at carrier 1, the oracle carries
        // its deferred decay.
        let dev = applied.iter().enumerate().fold(0i128, |m, (w, &got)| {
            let real_got = i128::from(one) * i128::from(got);
            let real_ora = i128::from(c_ora) * i128::from(s_ora[w]);
            m.max((real_got - real_ora).abs())
        });
        let bound = scan_state_lsb(pieces);
        assert!(
            dev <= i128::from(bound) << 32,
            "pieces {pieces:?}: exit-state deviation {dev} (2⁻⁶⁴ units) exceeds the stated \
             bound {bound} LSB"
        );
        (pieces.to_vec(), dev, bound)
    };

    let mut worst: Option<(Vec<usize>, i128, i64)> = None;
    for c in 2..=CHUNK_MAX {
        let entry: Vec<i64> = (0..N * N).map(|_| scan_word(&mut rng, 1 << 28)).collect();
        let case = chunk_case(&mut rng, c, q_scale, decay_lo, decay_span);
        for pieces in [vec![c / 2, c - c / 2], vec![1, c - 1]] {
            let got = check(&pieces, &entry, &case);
            if worst.as_ref().is_none_or(|w| got.1 > w.1) {
                worst = Some(got);
            }
        }
    }
    for (c, pieces) in [
        (6usize, vec![1usize, 2, 3]),
        (16, vec![3, 5, 8]),
        (32, vec![1, 1, 30]),
        (48, vec![7, 17, 24]),
        (CHUNK_MAX, vec![8; 8]),
    ] {
        let entry: Vec<i64> = (0..N * N).map(|_| scan_word(&mut rng, 1 << 28)).collect();
        let case = chunk_case(&mut rng, c, q_scale, decay_lo, decay_span);
        let got = check(&pieces, &entry, &case);
        if worst.as_ref().is_none_or(|w| got.1 > w.1) {
            worst = Some(got);
        }
    }
    let (worst_pieces, worst_dev, worst_bound) = worst.expect("at least one sweep");
    let worst_lsb = i64::try_from((worst_dev >> 32) + 1).expect("deviation fits i64");
    println!(
        "chunk scan against the oracle (two, three and eight pieces, C = 2..={CHUNK_MAX}): \
         worst exit-state deviation {worst_dev} (2⁻⁶⁴ units) = {worst_lsb} LSB of the stated \
         bound {worst_bound} LSB at pieces {worst_pieces:?}"
    );
}

/// `chunk_pair_applies_within_bound`: for every chunk length `C` from 1 to `CHUNK_MAX`, the
/// exit pair applied to an entry state equals [`delta_head_chunk`]'s real exit state
/// (`c·s` in 2⁻⁶⁴ units) within the stated bound — three times the piece's own discrepancy
/// bound. This is the one-chunk law the pairs live on, through the `chunk == 1` shortcut
/// included, and three extra one-step fixtures run their decay under [`RENORM_THRESHOLD`],
/// where the oracle folds the carrier into the words and exits at `2³²`.
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs; the loop over the \
              chunk lengths is the test"
)]
fn chunk_pair_applies_within_bound() {
    const N: usize = 16;
    let one = 1_i64 << 32;
    let decay_lo = 98 * one / 100 + 1;
    let decay_span = one / 100 - 1;
    let q_scale = fixed_rsqrt(i64::try_from(N).expect("N fits i64") << 32).expect("rsqrt");
    let mut rng = 0x3d58_4a92_11c7_be03_u64;
    let (dk, dv) = (N, N);
    let run_case = |case: &ChunkCase, entry: &[i64], c: usize| -> (i128, i64) {
        let mut s_ref = entry.to_vec();
        let mut c_ref = one;
        delta_head_chunk(
            &mut s_ref,
            &mut c_ref,
            &case.q,
            &case.k,
            &case.v,
            &case.decay,
            &case.beta,
            dk,
            dv,
            c,
        )
        .expect("chunk");
        let (a, b) = delta_chunk_pair(
            &case.q,
            &case.k,
            &case.v,
            &case.decay,
            &case.beta,
            dk,
            dv,
            c,
        )
        .expect("pair");
        let applied = apply_pair(&a, &b, entry, one, dk, dv).expect("apply");
        let dev = applied.iter().enumerate().fold(0i128, |m, (w, &got)| {
            let real_got = i128::from(one) * i128::from(got);
            let real_ref = i128::from(c_ref) * i128::from(s_ref[w]);
            m.max((real_got - real_ref).abs())
        });
        let bound = 3 * chunk_discrepancy_bounds(c).1;
        assert!(
            dev <= i128::from(bound) << 32,
            "chunk {c}: pair applied exit-state deviation {dev} (2⁻⁶⁴ units) exceeds the \
             stated bound {bound} LSB"
        );
        (dev, bound)
    };

    let mut worst_dev = 0i128;
    let mut worst_c = 0usize;
    let mut worst_bound = 0i64;
    for c in 1..=CHUNK_MAX {
        let entry: Vec<i64> = (0..N * N).map(|_| scan_word(&mut rng, 1 << 28)).collect();
        let case = chunk_case(&mut rng, c, q_scale, decay_lo, decay_span);
        let (dev, bound) = run_case(&case, &entry, c);
        if dev > worst_dev {
            worst_dev = dev;
            worst_c = c;
            worst_bound = bound;
        }
    }
    // The fold path: one-step chunks whose decay drops below the renormalization threshold,
    // where the oracle folds the carrier into the words before the write pass.
    for decay_word in [1 << 23, one / 8, RENORM_THRESHOLD - 1] {
        let entry: Vec<i64> = (0..N * N).map(|_| scan_word(&mut rng, 1 << 28)).collect();
        let mut case = chunk_case(&mut rng, 1, q_scale, decay_lo, decay_span);
        case.decay[0] = decay_word;
        let (dev, bound) = run_case(&case, &entry, 1);
        if dev > worst_dev {
            worst_dev = dev;
            worst_c = 1;
            worst_bound = bound;
        }
    }
    let worst_lsb = i64::try_from((worst_dev >> 32) + 1).expect("deviation fits i64");
    println!(
        "chunk pair applied against the chunk kernel over C = 1..={CHUNK_MAX} plus the fold \
         path: worst exit-state deviation {worst_dev} (2⁻⁶⁴ units) = {worst_lsb} LSB of the \
         stated bound {worst_bound} LSB at chunk {worst_c}"
    );
}

/// `chunk_scan_readout_correction_matches_oracle`: for two chunks in sequence, the oracle's
/// readout of every row of the second chunk equals the corrected form — the row's readout from
/// the zero entry (`q_t · B_t`, with `B_t` the composed pairs' carry up to the row) plus
/// [`delta_readout_correct`] against the entry — within the stated bound
/// ([`scan_readout_lsb`] plus a small constant for the correction's own single-word roundings).
/// `B_t` and `P_t` are the composed pair of the first chunk and the second chunk's prefix pair
/// up to and including the row, which is exactly the state and the operator the scan has after
/// the prefix.
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs; the loop over the \
              rows is the test"
)]
fn chunk_scan_readout_correction_matches_oracle() {
    const N: usize = 16;
    let one = 1_i64 << 32;
    let decay_lo = 98 * one / 100 + 1;
    let decay_span = one / 100 - 1;
    let q_scale = fixed_rsqrt(i64::try_from(N).expect("N fits i64") << 32).expect("rsqrt");
    let mut rng = 0x5e91_0fa3_77b6_d248_u64;
    let (dk, dv) = (N, N);
    let mut worst_dev = 0i64;
    let mut worst_rows = Vec::new();
    let mut worst_bound = 0i64;

    for c_total in [8usize, 16, 32, CHUNK_MAX] {
        let c1 = c_total / 2;
        let c2 = c_total - c1;
        let entry: Vec<i64> = (0..N * N).map(|_| scan_word(&mut rng, 1 << 28)).collect();
        let case = chunk_case(&mut rng, c_total, q_scale, decay_lo, decay_span);

        let mut s_ora = entry.clone();
        let mut c_ora = one;
        let want = oracle_run(
            &mut s_ora,
            &mut c_ora,
            &case.q,
            &case.k,
            &case.v,
            &case.decay,
            &case.beta,
            dk,
            dv,
        );

        let pair1 = delta_chunk_pair(
            &case.q[..c1 * dk],
            &case.k[..c1 * dk],
            &case.v[..c1 * dv],
            &case.decay[..c1],
            &case.beta[..c1],
            dk,
            dv,
            c1,
        )
        .expect("pair 1");

        // Every row of the second chunk: the prefix pair up to and including the row, composed
        // with the first chunk's pair.
        for t2 in 0..c2 {
            let len = t2 + 1;
            let off = c1 * dk;
            let off_v = c1 * dv;
            let prefix = delta_chunk_pair(
                &case.q[off..(c1 + len) * dk],
                &case.k[off..(c1 + len) * dk],
                &case.v[off_v..(c1 + len) * dv],
                &case.decay[c1..c1 + len],
                &case.beta[c1..c1 + len],
                dk,
                dv,
                len,
            )
            .expect("prefix pair");
            let (a_t, b_t) =
                delta_chunk_compose(&prefix.0, &prefix.1, &pair1.0, &pair1.1, dk).expect("compose");
            // First term: the row's readout from the zero entry state, one exact `i128` dot
            // and one rounding per value column.
            let row = (c1 + t2) * dk;
            let mut got = Vec::with_capacity(dv);
            for j in 0..dv {
                let acc: i128 = (0..dk)
                    .map(|i| i128::from(case.q[row + i]) * i128::from(b_t[i * dv + j]))
                    .sum();
                got.push(i64::try_from(round_shift_32(acc)).expect("readout word fits"));
            }
            // Second term: the correction against the entry state.
            let corr =
                delta_readout_correct(&case.q[row..row + dk], &a_t, &entry).expect("correction");
            for j in 0..dv {
                got[j] = got[j].checked_add(corr[j]).expect("corrected readout fits");
            }
            let dev = got
                .iter()
                .zip(&want[(c1 + t2) * dv..(c1 + t2 + 1) * dv])
                .fold(0i64, |m, (x, &y)| m.max((x - y).abs()));
            let bound = scan_readout_lsb(&[c1, t2 + 1]) + 8;
            assert!(
                dev <= bound,
                "C = {c_total}, row {t2} of the second chunk: corrected readout deviation \
                 {dev} LSB exceeds the stated bound {bound} LSB"
            );
            if dev > worst_dev {
                worst_dev = dev;
                worst_rows = vec![c_total, t2];
                worst_bound = bound;
            }
        }
    }
    println!(
        "corrected readout against the oracle (every row of the second chunk, C = 8, 16, 32, \
         {CHUNK_MAX}): worst deviation {worst_dev} LSB of the stated bound {worst_bound} LSB \
         at (C, row) {worst_rows:?}"
    );
}

/// `chunk_compose_identity_is_exact`: `(2³²·I, 0)` is `delta_chunk_compose`'s two-sided unit,
/// bit for bit, on exit pairs of real fixture chunks.
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn chunk_compose_identity_is_exact() {
    const N: usize = 16;
    let one = 1_i64 << 32;
    let decay_lo = 98 * one / 100 + 1;
    let decay_span = one / 100 - 1;
    let q_scale = fixed_rsqrt(i64::try_from(N).expect("N fits i64") << 32).expect("rsqrt");
    let mut rng = 0x6a07_1d4b_9e25_fc80_u64;
    let (dk, dv) = (N, N);
    for c in [1usize, 7, CHUNK_MAX] {
        let case = chunk_case(&mut rng, c, q_scale, decay_lo, decay_span);
        let (a, b) = delta_chunk_pair(
            &case.q,
            &case.k,
            &case.v,
            &case.decay,
            &case.beta,
            dk,
            dv,
            c,
        )
        .expect("pair");
        let mut eye = vec![0i64; dk * dk];
        for j in 0..dk {
            eye[j * dk + j] = one;
        }
        let zeros = vec![0i64; dk * dv];
        let (a_left, b_left) =
            delta_chunk_compose(&eye, &zeros, &a, &b, dk).expect("left identity");
        assert_eq!(
            (a_left, b_left),
            (a.clone(), b.clone()),
            "left identity changed the pair at chunk {c}"
        );
        let (a_right, b_right) =
            delta_chunk_compose(&a, &b, &eye, &zeros, dk).expect("right identity");
        assert_eq!(
            (a_right, b_right),
            (a, b),
            "right identity changed the pair at chunk {c}"
        );
    }
}

/// `chunk_compose_associates_within_bound`: on fixture chunks split into three pieces, folding
/// the pairs left-associated and right-associated agrees on the composed operator and the
/// composed carry within the stated bound — eight times the pieces' own discrepancy bounds,
/// the two fold orders re-rounding the same carries.
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn chunk_compose_associates_within_bound() {
    const N: usize = 16;
    let one = 1_i64 << 32;
    let decay_lo = 98 * one / 100 + 1;
    let decay_span = one / 100 - 1;
    let q_scale = fixed_rsqrt(i64::try_from(N).expect("N fits i64") << 32).expect("rsqrt");
    let mut rng = 0x2f6e_a9c1_44d8_7b05_u64;
    let (dk, dv) = (N, N);
    let mut worst_a = 0i64;
    let mut worst_b = 0i64;
    let mut worst_c = Vec::new();
    for (c, pieces) in [
        (9usize, vec![2usize, 3, 4]),
        (24, vec![4, 8, 12]),
        (48, vec![5, 15, 28]),
    ] {
        let case = chunk_case(&mut rng, c, q_scale, decay_lo, decay_span);
        let mut pairs = Vec::new();
        let (mut off_q, mut off_v, mut off_s) = (0usize, 0usize, 0usize);
        for &len in &pieces {
            pairs.push(
                delta_chunk_pair(
                    &case.q[off_q..off_q + len * dk],
                    &case.k[off_q..off_q + len * dk],
                    &case.v[off_v..off_v + len * dv],
                    &case.decay[off_s..off_s + len],
                    &case.beta[off_s..off_s + len],
                    dk,
                    dv,
                    len,
                )
                .expect("pair"),
            );
            off_q += len * dk;
            off_v += len * dv;
            off_s += len;
        }
        let (p1, p2, p3) = (&pairs[0], &pairs[1], &pairs[2]);
        let left_inner = delta_chunk_compose(&p2.0, &p2.1, &p1.0, &p1.1, dk).expect("left in");
        let left =
            delta_chunk_compose(&p3.0, &p3.1, &left_inner.0, &left_inner.1, dk).expect("left");
        let right_inner = delta_chunk_compose(&p3.0, &p3.1, &p2.0, &p2.1, dk).expect("right in");
        let right =
            delta_chunk_compose(&right_inner.0, &right_inner.1, &p1.0, &p1.1, dk).expect("right");
        let dev_a = left
            .0
            .iter()
            .zip(&right.0)
            .fold(0i64, |m, (x, &y)| m.max((x - y).abs()));
        let dev_b = left
            .1
            .iter()
            .zip(&right.1)
            .fold(0i64, |m, (x, &y)| m.max((x - y).abs()));
        let bound = pieces
            .iter()
            .map(|&p| 8 * chunk_discrepancy_bounds(p).1)
            .sum::<i64>()
            + 8;
        assert!(
            dev_a.max(dev_b) <= bound,
            "pieces {pieces:?}: associativity deviation {dev_a} (operator) / {dev_b} (carry) \
             LSB exceeds the stated bound {bound} LSB"
        );
        if dev_a.max(dev_b) > worst_a.max(worst_b) {
            worst_a = dev_a;
            worst_b = dev_b;
            worst_c = pieces.clone();
        }
    }
    println!(
        "chunk compose associativity on three-piece fixtures: worst deviation {worst_a} \
         (operator) / {worst_b} (carry) LSB at pieces {worst_c:?}"
    );
}

/// The scan primitives refuse where [`delta_head_chunk`] refuses (pair), on shape (compose),
/// and on shape (readout correction).
#[test]
fn chunk_scan_refusals() {
    const N: usize = 8;
    let one = 1_i64 << 32;
    let (dk, dv) = (N, N);
    let q = vec![one; 2 * dk];
    let k = vec![one; 2 * dk];
    let v = vec![one; 2 * dv];
    let decay = vec![99 * one / 100; 2];
    let beta = vec![one / 2; 2];

    // The pair: chunk length 0 and over CHUNK_MAX, gate length mismatches, geometry
    // mismatches — `delta_head_chunk`'s own refusals.
    for (qq, kk, vv, dd, bb, chunk) in [
        (&q[..], &k[..], &v[..], &decay[..], &beta[..], 0usize),
        (&q[..], &k[..], &v[..], &decay[..], &beta[..], CHUNK_MAX + 1),
        (&q[..dk], &k[..], &v[..], &decay[..], &beta[..], 2),
        (&q[..], &k[..dk], &v[..], &decay[..], &beta[..], 2),
        (&q[..], &k[..], &v[..dv], &decay[..], &beta[..], 2),
        (&q[..], &k[..], &v[..], &decay[..1], &beta[..], 2),
        (&q[..], &k[..], &v[..], &decay[..], &beta[..1], 2),
    ] {
        let r = delta_chunk_pair(qq, kk, vv, dd, bb, dk, dv, chunk);
        assert!(
            matches!(r, Err(StepError::BadConfig(_))),
            "pair must refuse with BadConfig, got {r:?}"
        );
    }
    // `dk = 0` refuses.
    let r = delta_chunk_pair(&q, &k, &v, &decay, &beta, 0, dv, 2);
    assert!(
        matches!(r, Err(StepError::BadConfig(_))),
        "pair dk = 0: {r:?}"
    );

    // The compose: shape refusals.
    let eye = vec![one; dk * dk];
    let carry = vec![one; dk * dv];
    let empty: Vec<i64> = Vec::new();
    for (a2, b2, a1, b1, d) in [
        (&eye[..], &carry[..], &eye[..], &carry[..], 0usize),
        (&eye[..dk * dk - 1], &carry[..], &eye[..], &carry[..], dk),
        (&eye[..], &carry[..], &eye[..dk * dk - 1], &carry[..], dk),
        (&eye[..], &carry[..dk * dv - 1], &eye[..], &carry[..], dk),
        (&eye[..], &carry[..], &eye[..], &carry[..dk * dv - 1], dk),
        (&eye[..], &carry[..], &eye[..], &empty[..], dk),
        (&eye[..], &carry[..], &eye[..], &carry[..dk - 1], dk),
    ] {
        let r = delta_chunk_compose(a2, b2, a1, b1, d);
        assert!(
            matches!(r, Err(StepError::BadConfig(_))),
            "compose must refuse with BadConfig, got {r:?}"
        );
    }

    // The readout correction: shape refusals.
    let prefix = vec![one; dk * dk];
    for (qt, pr, st) in [
        (&q[..0], &prefix[..], &carry[..]),
        (&q[..dk], &prefix[..dk * dk - 1], &carry[..]),
        (&q[..dk], &prefix[..], &carry[..dk - 1]),
        (&q[..=dk], &prefix[..], &carry[..]),
    ] {
        let r = delta_readout_correct(qt, pr, st);
        assert!(
            matches!(r, Err(StepError::BadConfig(_))),
            "readout correction must refuse with BadConfig, got {r:?}"
        );
    }
}
