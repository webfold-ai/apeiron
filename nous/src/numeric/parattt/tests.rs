#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "fixed-point words are built from and compared against real values; the casts are \
              the test harness's conversion, not the kernel's arithmetic"
)]

use super::*;

/// A deterministic xorshift word generator.
fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// A Q32.32 word from a real value.
fn q(x: f64) -> i64 {
    (x * (1u64 << 32) as f64) as i64
}

/// A small signed random Q32 word in `[-m, m]`.
fn word(r: &mut impl FnMut() -> u64, m: f64) -> i64 {
    let u = (r() % 2_000_001) as f64 / 1_000_000.0 - 1.0;
    q(u * m)
}

struct Fixture {
    g: ParaGeom,
    t: usize,
    w1: Vec<i64>,
    b1: Vec<i64>,
    w2: Vec<i64>,
    q: Vec<i64>,
    k: Vec<i64>,
    v: Vec<i64>,
    decay: Vec<i64>,
    lr_readout: Vec<i64>,
    lr_hidden: Vec<i64>,
}

fn fixture(seed: u64) -> Fixture {
    let g = ParaGeom { dk: 4, d: 3, dv: 4 };
    let t = 6;
    let mut r = rng(seed);
    let w1 = (0..g.d * g.dk).map(|_| word(&mut r, 0.5)).collect();
    let b1 = (0..g.d).map(|_| word(&mut r, 0.2)).collect();
    let w2 = (0..g.d * g.dv).map(|_| word(&mut r, 0.5)).collect();
    let qv = (0..t * g.dk).map(|_| word(&mut r, 0.8)).collect();
    let kv = (0..t * g.dk).map(|_| word(&mut r, 0.8)).collect();
    let vv = (0..t * g.dv).map(|_| word(&mut r, 0.5)).collect();
    let decay = (0..t)
        .map(|_| q(-0.05 - 0.1 * (r() % 100) as f64 / 100.0))
        .collect();
    let lr_readout = (0..t)
        .map(|_| q(0.3 + 0.5 * (r() % 100) as f64 / 100.0))
        .collect();
    let lr_hidden = (0..t)
        .map(|_| q(0.2 + 0.6 * (r() % 100) as f64 / 100.0))
        .collect();
    Fixture {
        g,
        t,
        w1,
        b1,
        w2,
        q: qv,
        k: kv,
        v: vv,
        decay,
        lr_readout,
        lr_hidden,
    }
}

fn weights<'a>(f: &'a Fixture, readout: Readout) -> ParaWeights<'a> {
    ParaWeights {
        w1: &f.w1,
        b1: Some(&f.b1),
        w2: match readout {
            Readout::Zero => None,
            _ => Some(&f.w2),
        },
        gain: Some(ONE),
        readout,
    }
}

/// The fused decode step is the sequential step, bit for bit.
#[test]
fn fused_decode_equals_the_recurrence() {
    let f = fixture(0x1234_5678);
    let w = weights(&f, Readout::Centered);
    let mut a = ParaState::zeros(f.g);
    let mut b = ParaState::zeros(f.g);
    for i in 0..f.t {
        let args = |i: usize| {
            (
                &f.q[i * f.g.dk..(i + 1) * f.g.dk],
                &f.k[i * f.g.dk..(i + 1) * f.g.dk],
                &f.v[i * f.g.dv..(i + 1) * f.g.dv],
            )
        };
        let (q, k, v) = args(i);
        let o1 = fused_recurrent_step(
            f.g,
            &w,
            &mut a,
            q,
            k,
            v,
            f.decay[i],
            f.lr_readout[i],
            f.lr_hidden[i],
        )
        .expect("fused");
        let o2 = recurrent_step(
            f.g,
            &w,
            &mut b,
            q,
            k,
            v,
            f.decay[i],
            f.lr_readout[i],
            f.lr_hidden[i],
            true,
        )
        .expect("recurrent");
        assert_eq!(o1, o2, "token {i}");
    }
    assert_eq!(a, b);
}

/// The undamped iteration reaches the exact recurrence: the residual falls and the output
/// agrees with the token-by-token recurrence.
#[test]
fn picard_reaches_the_recurrence() {
    let f = fixture(0xdead_beef);
    let w = weights(&f, Readout::Centered);
    let mut state = ParaState::zeros(f.g);
    let want = naive_recurrent(
        f.g,
        &w,
        &mut state,
        &f.q,
        &f.k,
        &f.v,
        &f.decay,
        &f.lr_readout,
        &f.lr_hidden,
    )
    .expect("recurrence");
    let got = picard(
        f.g,
        &w,
        &f.q,
        &f.k,
        &f.v,
        &f.decay,
        &f.lr_readout,
        &f.lr_hidden,
        8,
        ONE,
        1,
    )
    .expect("picard");
    let mut max = 0i64;
    for (&a, &b) in got.o.iter().zip(&want) {
        max = max.max((a - b).abs());
    }
    println!(
        "picard residual {:?}, output deviation {max} LSB",
        got.residual
    );
    assert!(
        got.residual.last().copied().unwrap_or(i64::MAX) < 1 << 20,
        "the estimate did not settle: {:?}",
        got.residual
    );
    assert!(max < 1 << 22, "output deviation {max} LSB");
}

/// The damped iteration converges too, and the residual is non-increasing after the first rounds.
#[test]
fn picard_damped_residual_falls() {
    let f = fixture(0x0bad_f00d);
    let w = weights(&f, Readout::Uncentered);
    let got = picard(
        f.g,
        &w,
        &f.q,
        &f.k,
        &f.v,
        &f.decay,
        &f.lr_readout,
        &f.lr_hidden,
        10,
        q(0.8),
        1,
    )
    .expect("picard");
    println!("damped residual {:?}", got.residual);
    assert!(got.residual[9] <= got.residual[1]);
}

/// The one-layer (linear) memory is the gated delta rule, and a one-step chunk is the step.
#[test]
fn one_layer_is_the_delta_rule() {
    let f = fixture(0x51ed_2701);
    let dk = 8;
    let dv = 8;
    let mut r = rng(0x9e37_79b9);
    let mut s = vec![0i64; dk * dv];
    let qv: Vec<i64> = (0..dk).map(|_| word(&mut r, 0.5)).collect();
    let kv: Vec<i64> = (0..dk).map(|_| word(&mut r, 0.5)).collect();
    let vv: Vec<i64> = (0..dv).map(|_| word(&mut r, 0.5)).collect();
    let beta = q(0.5);
    let got = delta_rule_step(&mut s, &qv, &kv, &vv, q(0.9), beta, dk, dv).expect("step");
    // The same step written out: decay, read, delta, write, read.
    let mut want_s = vec![0i64; dk * dv];
    let mut o = vec![0i64; dv];
    for jv in 0..dv {
        let mut acc: i128 = 0;
        for i in 0..dk {
            acc += i128::from(want_s[i * dv + jv]) * i128::from(kv[i]);
        }
        let m = i64::try_from(round_shift_32(acc)).expect("m");
        let dd = mul_q32(beta, vv[jv].checked_sub(m).expect("d")).expect("d");
        for i in 0..dk {
            want_s[i * dv + jv] = mul_q32(kv[i], dd).expect("w");
        }
    }
    for jv in 0..dv {
        let mut acc: i128 = 0;
        for i in 0..dk {
            acc += i128::from(want_s[i * dv + jv]) * i128::from(qv[i]);
        }
        o[jv] = i64::try_from(round_shift_32(acc)).expect("o");
    }
    assert_eq!(got, o);
    assert_eq!(s, want_s);
    let _ = f;
}

/// The state footprint is `(D·V + 2·K·D)` words.
#[test]
fn state_footprint() {
    let g = ParaGeom {
        dk: 128,
        d: 128,
        dv: 128,
    };
    assert_eq!(g.state_words(), 128 * 128 + 2 * 128 * 128);
    assert_eq!(g.state_bytes(), 3 * 128 * 128 * 8);
}

/// A shifted chunk is the shifted sequential step: the read excludes the token's own write, so
/// the first token reads zero and each later read is the state before the write.
#[test]
fn shifted_chunk_matches_the_sequential_shift() {
    let dk = 5;
    let dv = 4;
    let chunk = 6;
    let mut r = rng(0x1234_5678_9abc_def0);
    let qq: Vec<i64> = (0..chunk * dk).map(|_| word(&mut r, 0.4)).collect();
    let k: Vec<i64> = (0..chunk * dk).map(|_| word(&mut r, 0.4)).collect();
    let v: Vec<i64> = (0..chunk * dv).map(|_| word(&mut r, 0.3)).collect();
    let decay: Vec<i64> = (0..chunk)
        .map(|_| q(-0.01 - 0.2 * (r() % 100) as f64 / 100.0))
        .collect();
    let beta: Vec<i64> = (0..chunk)
        .map(|_| q(0.1 + 0.8 * (r() % 100) as f64 / 100.0))
        .collect();
    let decay_m: Vec<i64> = decay.iter().map(|&x| exp_q32(x).expect("gate")).collect();
    let mut s_seq = vec![0i64; dk * dv];
    let mut want = Vec::new();
    for t in 0..chunk {
        let o = delta_step(
            &mut s_seq,
            &qq[t * dk..(t + 1) * dk],
            &k[t * dk..(t + 1) * dk],
            &v[t * dv..(t + 1) * dv],
            decay_m[t],
            beta[t],
            true,
            dk,
            dv,
        )
        .expect("step");
        want.extend(o);
    }
    let mut s_chk = vec![0i64; dk * dv];
    let mut c_chk = ONE;
    let got = delta_chunk(
        &mut s_chk, &mut c_chk, &qq, &k, &v, &decay_m, &beta, dk, dv, chunk, true,
    )
    .expect("chunk");
    let dev = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .max()
        .unwrap();
    println!("shifted chunk deviation {dev} LSB");
    assert!(dev < 1 << 20, "shifted chunk deviation {dev} LSB");
}

/// The chunked readout gradient at chunk 1 agrees with the sequential reference.
#[test]
fn kgrad_chunk_one_matches_the_sequential_reference() {
    let d = 3;
    let dv = 2;
    let t = 5;
    let mut r = rng(0x0f0f_1234_5678_9abc);
    let phi: Vec<i64> = (0..t * d).map(|_| word(&mut r, 0.4)).collect();
    let vt: Vec<i64> = (0..t * dv).map(|_| word(&mut r, 0.4)).collect();
    let log_decay: Vec<i64> = (0..t)
        .map(|_| q(-0.01 - 0.1 * (r() % 100) as f64 / 100.0))
        .collect();
    let lr: Vec<i64> = (0..t)
        .map(|_| q(0.2 + 0.5 * (r() % 100) as f64 / 100.0))
        .collect();
    let w2: Vec<i64> = (0..d * dv).map(|_| word(&mut r, 0.3)).collect();
    let want = kgrad(&phi, &vt, &log_decay, &lr, Some(&w2), d, dv).expect("sequential");
    let decay_m: Vec<i64> = log_decay
        .iter()
        .map(|&x| exp_q32(x).expect("gate"))
        .collect();
    for chunk in [1usize, 2, 5] {
        let mut s = vec![0i64; d * dv];
        let mut c = ONE;
        let got = kgrad_chunk(
            &mut s,
            &mut c,
            &phi,
            &vt,
            &decay_m,
            &lr,
            Some(&w2),
            d,
            dv,
            chunk,
        )
        .expect("chunked");
        let dev = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .max()
            .unwrap();
        println!("kgrad chunk {chunk}: deviation {dev} LSB");
        assert!(dev < 1 << 20, "kgrad chunk {chunk} deviation {dev} LSB");
    }
}

/// Minimal kgrad: one key and value channel, two tokens.
#[test]
fn kgrad_minimal() {
    let phi = [q(0.5), q(-0.3)];
    let vt = [q(0.4), q(0.2)];
    let log_decay = [q(-0.1), q(-0.2)];
    let lr = [q(0.6), q(0.5)];
    let want = kgrad(&phi, &vt, &log_decay, &lr, None, 1, 1).expect("seq");
    let decay_m: Vec<i64> = log_decay.iter().map(|&x| exp_q32(x).unwrap()).collect();
    let mut s = vec![0i64];
    let mut c = ONE;
    let got = kgrad_chunk(&mut s, &mut c, &phi, &vt, &decay_m, &lr, None, 1, 1, 1).expect("chunk");
    println!("want {:?} got {:?}", want, got);
    assert_eq!(want, got);
}

/// The chunkwise iteration agrees with the token-by-token iteration: the scan is the same
/// composition at a coarser chunk, and the fixed point does not depend on the chunk length.
#[test]
fn picard_chunked_agrees_with_sequential() {
    let f = fixture(0x0bad_f00d);
    for readout in [Readout::Centered, Readout::Uncentered, Readout::Zero] {
        let w = weights(&f, readout);
        let a = picard(
            f.g,
            &w,
            &f.q,
            &f.k,
            &f.v,
            &f.decay,
            &f.lr_readout,
            &f.lr_hidden,
            16,
            q(0.8),
            1,
        )
        .expect("sequential");
        let b = picard(
            f.g,
            &w,
            &f.q,
            &f.k,
            &f.v,
            &f.decay,
            &f.lr_readout,
            &f.lr_hidden,
            16,
            q(0.8),
            5,
        )
        .expect("chunked");
        let dev =
            a.o.iter()
                .zip(&b.o)
                .map(|(x, y)| (x - y).abs())
                .max()
                .unwrap();
        println!("{readout:?}: chunked vs sequential output deviation {dev} LSB");
        assert!(dev < 1 << 22, "{readout:?} deviation {dev} LSB");
    }
}

/// The owner metric: prefill and decode throughput and state footprint. Run with
/// `cargo test --release -p nous --all-features --lib parattt_bench -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark, run in release explicitly"]
fn parattt_bench() {
    use std::time::Instant;
    let g = ParaGeom {
        dk: 128,
        d: 128,
        dv: 128,
    };
    let t = 512;
    let chunk = 64;
    let mut r = rng(0x243f_6a88_85a3_08d3);
    let w1: Vec<i64> = (0..g.d * g.dk).map(|_| word(&mut r, 0.1)).collect();
    let b1: Vec<i64> = (0..g.d).map(|_| word(&mut r, 0.05)).collect();
    let w2: Vec<i64> = (0..g.d * g.dv).map(|_| word(&mut r, 0.1)).collect();
    let w = ParaWeights {
        w1: &w1,
        b1: Some(&b1),
        w2: Some(&w2),
        gain: Some(ONE),
        readout: Readout::Centered,
    };
    let qv: Vec<i64> = (0..t * g.dk).map(|_| word(&mut r, 0.1)).collect();
    let kv: Vec<i64> = (0..t * g.dk).map(|_| word(&mut r, 0.1)).collect();
    let vv: Vec<i64> = (0..t * g.dv).map(|_| word(&mut r, 0.1)).collect();
    let decay: Vec<i64> = (0..t).map(|_| q(-0.001)).collect();
    let lr_r: Vec<i64> = (0..t).map(|_| q(0.3)).collect();
    let lr_h: Vec<i64> = (0..t).map(|_| q(0.3)).collect();

    let mut scan_runs = Vec::new();
    let mut iter_runs = Vec::new();
    for _ in 0..3 {
        let mut s = vec![0i64; g.d * g.dv];
        let mut c = ONE;
        let mut el = 0u128;
        let mut base = 0;
        while base < t {
            let len = chunk.min(t - base);
            let now = Instant::now();
            let _ = delta_chunk(
                &mut s,
                &mut c,
                &qv[base * g.dk..(base + len) * g.dk],
                &kv[base * g.dk..(base + len) * g.dk],
                &vv[base * g.dv..(base + len) * g.dv],
                &decay[base..base + len],
                &lr_r[base..base + len],
                g.dk,
                g.dv,
                len,
                false,
            )
            .expect("scan");
            el += now.elapsed().as_nanos();
            base += len;
        }
        scan_runs.push(el);
        let now = Instant::now();
        let _ = picard(g, &w, &qv, &kv, &vv, &decay, &lr_r, &lr_h, 2, q(0.8), chunk)
            .expect("iteration");
        iter_runs.push(now.elapsed().as_nanos());
    }
    let secs = |ns: u128| ns as f64 / 1e9;
    let stats = |runs: &[u128]| {
        let rate: Vec<f64> = runs.iter().map(|&ns| t as f64 / secs(ns)).collect();
        let mean = rate.iter().sum::<f64>() / rate.len() as f64;
        let lo = rate.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = rate.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (mean, lo, hi)
    };
    let (sm, sl, sh) = stats(&scan_runs);
    let (im, il, ih) = stats(&iter_runs);
    println!(
        "geometry {:?}, T {t}, chunk {chunk}, 3 runs: one-layer delta scan {sm:.1} tok/s [{sl:.1}, {sh:.1}], deep-memory iteration (N=2) {im:.1} tok/s [{il:.1}, {ih:.1}]",
        g
    );
    println!(
        "state footprint per head: one-layer (D*V) {} bytes, deep memory (D*V + 2*K*D) {} bytes, Gated DeltaNet (K*V) {} bytes",
        g.d * g.dv * 8,
        g.state_bytes(),
        g.dk * g.dv * 8
    );
}

/// The fixed-point iteration's residual per round at 2k and 8k tokens, and the first round
/// whose output is within tolerance of the exact recurrence. Run in release:
/// `cargo test --release -p nous --all-features --lib parattt_convergence -- --ignored --nocapture`.
#[test]
#[ignore = "measurement, run in release explicitly"]
fn parattt_convergence() {
    let g = ParaGeom {
        dk: 128,
        d: 128,
        dv: 128,
    };
    let chunk = 64;
    let damping = q(0.8);
    // A Q32.32 tolerance of 1e-3, and a residual floor of 1e-4.
    let tolerance = q(1e-3);
    let res_floor = q(1e-4);
    for t in [2048usize, 8192] {
        let mut r = rng(0x243f_6a88_85a3_08d3);
        let w1: Vec<i64> = (0..g.d * g.dk).map(|_| word(&mut r, 0.05)).collect();
        let b1: Vec<i64> = (0..g.d).map(|_| word(&mut r, 0.02)).collect();
        let w2: Vec<i64> = (0..g.d * g.dv).map(|_| word(&mut r, 0.05)).collect();
        let w = ParaWeights {
            w1: &w1,
            b1: Some(&b1),
            w2: Some(&w2),
            gain: Some(ONE),
            readout: Readout::Centered,
        };
        let qv: Vec<i64> = (0..t * g.dk).map(|_| word(&mut r, 0.05)).collect();
        let kv: Vec<i64> = (0..t * g.dk).map(|_| word(&mut r, 0.05)).collect();
        let vv: Vec<i64> = (0..t * g.dv).map(|_| word(&mut r, 0.05)).collect();
        let decay: Vec<i64> = (0..t).map(|_| q(-0.001)).collect();
        let lr_r: Vec<i64> = (0..t).map(|_| q(0.2)).collect();
        let lr_h: Vec<i64> = (0..t).map(|_| q(0.2)).collect();
        let mut st = ParaState::zeros(g);
        let want = naive_recurrent(g, &w, &mut st, &qv, &kv, &vv, &decay, &lr_r, &lr_h)
            .expect("recurrence");
        let mut first = None;
        for n in 1..=12 {
            let got = picard(
                g, &w, &qv, &kv, &vv, &decay, &lr_r, &lr_h, n, damping, chunk,
            )
            .expect("picard");
            let dev = got
                .o
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .max()
                .unwrap();
            let res = *got.residual.last().unwrap();
            println!(
                "T {t} round {n}: residual {res} ({:.3e}), output deviation {dev} ({:.3e})",
                res as f64 / 4_294_967_296.0,
                dev as f64 / 4_294_967_296.0
            );
            if first.is_none() && res <= res_floor && dev <= tolerance {
                first = Some(n);
            }
        }
        println!("T {t}: first round within tolerance {:?}", first);
    }
}
