//! The chunk scan at the real DeltaNet geometry of Qwen4-35B-A3B: `dk = dv = 128`.
//!
//! This is the deciding experiment pre-registered in item 327's report §2.4 and run under item
//! 328: the existing two-chunk scan (`delta_chunk_pair`, `delta_chunk_compose`,
//! `delta_readout_correct`) against the per-step oracle `delta_head_step_ref`, for chunk lengths
//! `2, 4, 8, 16, 32, 64`, recording the worst LSB deviation of the composed exit state and of the
//! corrected readout.
//!
//! The stated bounds are the ones the shared scan tests declare, reused rather than restated:
//! `scan_state_lsb` at `src/engine/mixer/tests.rs:2603` and `scan_readout_lsb` at
//! `src/engine/mixer/tests.rs:2611`, both built on `chunk_discrepancy_bounds`
//! (`src/engine/mixer/tests.rs:976`). The registered decision is Go iff every deviation is
//! inside them.
//!
//! The fixture is the bound's own family (normalised keys, `‖q̃‖₂ < 0.26`, gates in
//! `[0.25, 0.75)`, decays in `[0.98, 0.99)`), regenerated here at `N = 128` because the shared
//! `chunk_case` is fixed at `N = 16`.

#![allow(
    clippy::doc_markdown,
    reason = "the geometry and model names are prose in the header"
)]
use super::tests::{scan_readout_lsb, scan_state_lsb};
use super::*;

/// `dk = dv` at the real DeltaNet geometry of Qwen4-35B-A3B.
const N: usize = 128;

/// The chunk lengths the experiment registers.
const LENGTHS: [usize; 6] = [2, 4, 8, 16, 32, 64];

/// One chunk of the discrepancy bound's fixture family at `N = 128`: the same construction as
/// `tests::chunk_case`, with the geometry widened.
struct ChunkCase {
    q: Vec<i64>,
    k: Vec<i64>,
    v: Vec<i64>,
    beta: Vec<i64>,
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

/// The sequential oracle over `decay.len()` steps from one entry: every step through
/// [`delta_head_step_ref`], readouts collected in order, the exit state left in `(s, c)`.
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
) -> Vec<i64> {
    let steps = decay.len();
    let mut readouts = Vec::with_capacity(steps * N);
    for t in 0..steps {
        readouts.extend(
            delta_head_step_ref(
                s_ora,
                c_ora,
                &q[t * N..(t + 1) * N],
                &k[t * N..(t + 1) * N],
                &v[t * N..(t + 1) * N],
                decay[t],
                beta[t],
            )
            .expect("oracle step"),
        );
    }
    readouts
}

/// The pair applied wordwise: `e[l] = mul_q32(S[l], c)`, then
/// `out[j] = round_shift_32(Σ_l a[j, l]·e[l]) + b[j]` with exact `i128` rows.
#[allow(
    clippy::many_single_char_names,
    reason = "a, b, s, c are the recurrence's symbols"
)]
fn apply_pair(a: &[i64], b: &[i64], s: &[i64], c: i64) -> Result<Vec<i64>, StepError> {
    let mut entry = vec![0i64; N * N];
    for (w, &word) in s.iter().enumerate() {
        entry[w] = mul_q32(word, c).ok_or(StepError::Overflow)?;
    }
    let mut out = vec![0i64; N * N];
    for j in 0..N {
        for t in 0..N {
            let mut acc: i128 = 0;
            for l in 0..N {
                acc = acc
                    .checked_add(i128::from(a[j * N + l]) * i128::from(entry[l * N + t]))
                    .ok_or(StepError::Overflow)?;
            }
            let scaled = i64::try_from(round_shift_32(acc)).map_err(|_| StepError::Overflow)?;
            out[j * N + t] = scaled
                .checked_add(b[j * N + t])
                .ok_or(StepError::Overflow)?;
        }
    }
    Ok(out)
}

/// The pairs of `pieces` consecutive chunks, folded through [`delta_chunk_compose`] in sequence
/// order and applied to the entry state words (carrier `2³²`).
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
) -> Result<Vec<i64>, StepError> {
    let mut off_q = 0usize;
    let mut off_v = 0usize;
    let mut off_s = 0usize;
    let mut acc: Option<(Vec<i64>, Vec<i64>)> = None;
    for &len in pieces {
        let pair = delta_chunk_pair(
            &q[off_q..off_q + len * N],
            &k[off_q..off_q + len * N],
            &v[off_v..off_v + len * N],
            &decay[off_s..off_s + len],
            &beta[off_s..off_s + len],
            N,
            N,
            len,
        )?;
        off_q += len * N;
        off_v += len * N;
        off_s += len;
        acc = Some(match acc {
            None => pair,
            Some((pa, pb)) => delta_chunk_compose(&pair.0, &pair.1, &pa, &pb, N)?,
        });
    }
    let (a, b) = acc.expect("at least one piece");
    apply_pair(&a, &b, entry, 1_i64 << 32)
}

/// The worst deviation of `got` from `want`, in 2⁻⁶⁴ units: both are compared as the real value
/// `c·s` (`carrier` is the oracle's deferred decay, `2³²` for the applied pair).
fn worst_dev(got: &[i64], want: &[i64], carrier: i64) -> i128 {
    let one = i128::from(1_i64 << 32);
    got.iter().enumerate().fold(0i128, |m, (w, &g)| {
        let real_got = one * i128::from(g);
        let real_want = i128::from(carrier) * i128::from(want[w]);
        m.max((real_got - real_want).abs())
    })
}

/// The registered experiment 2, exit state: for each chunk length in [`LENGTHS`], two chunks in
/// sequence composed and applied to the entry equal the per-step oracle's exit state within
/// [`scan_state_lsb`]. Prints one row per length and the worst.
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn qwen4_scan_state_at_delta_geometry() {
    let one = 1_i64 << 32;
    let decay_lo = 98 * one / 100 + 1;
    let decay_span = one / 100 - 1;
    let q_scale = fixed_rsqrt(i64::try_from(N).expect("N fits i64") << 32).expect("rsqrt");
    let mut rng = 0x7c15_4d3f_8b2e_a911_u64;
    let mut worst: Option<(usize, i64, i64)> = None;
    for c in LENGTHS {
        let entry: Vec<i64> = (0..N * N)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng as i64) % (1 << 28)
            })
            .collect();
        let case = chunk_case(&mut rng, c, q_scale, decay_lo, decay_span);
        let pieces = [c / 2, c - c / 2];
        let mut s_ora = entry.clone();
        let mut c_ora = one;
        oracle_run(
            &mut s_ora,
            &mut c_ora,
            &case.q,
            &case.k,
            &case.v,
            &case.decay,
            &case.beta,
        );
        let applied = scan_apply(
            &entry,
            &case.q,
            &case.k,
            &case.v,
            &case.decay,
            &case.beta,
            &pieces,
        )
        .expect("scan");
        let dev = worst_dev(&applied, &s_ora, c_ora);
        let bound = scan_state_lsb(&pieces);
        let lsb = i64::try_from((dev >> 32) + 1).expect("deviation fits i64");
        assert!(
            dev <= i128::from(bound) << 32,
            "C = {c}, pieces {pieces:?}: exit-state deviation {dev} (2⁻⁶⁴ units) exceeds the \
             stated bound {bound} LSB"
        );
        println!("state C={c:2} pieces={pieces:?} worst={lsb:3} LSB bound={bound:3} inside=yes");
        if worst.as_ref().is_none_or(|w| lsb > w.1) {
            worst = Some((c, lsb, bound));
        }
    }
    let (c, lsb, bound) = worst.expect("at least one length");
    println!("state worst: C={c} {lsb} LSB of bound {bound} LSB");
}

/// The registered experiment 2, corrected readout: for each chunk length in [`LENGTHS`], the
/// oracle's readout of sampled rows of the second chunk equals the corrected form within
/// [`scan_readout_lsb`] plus the correction's own rounding constant (8 LSB, the same constant the
/// shared test uses). Every row would be `O(C²)` prefix pairs; the sampled rows `{0, c2/2, c2−1}`
/// of the second chunk (`c2 = C − c1`) are the measurement parameter, and the table names the row.
#[test]
#[allow(
    clippy::cast_possible_wrap,
    reason = "xorshift words reinterpreted as signed fixed-point test inputs"
)]
fn qwen4_scan_readout_at_delta_geometry() {
    let one = 1_i64 << 32;
    let decay_lo = 98 * one / 100 + 1;
    let decay_span = one / 100 - 1;
    let q_scale = fixed_rsqrt(i64::try_from(N).expect("N fits i64") << 32).expect("rsqrt");
    let mut rng = 0x5e91_0fa3_77b6_d248_u64;
    let mut worst: Option<(usize, usize, i64, i64)> = None;
    for c_total in LENGTHS {
        let c1 = c_total / 2;
        let c2 = c_total - c1;
        let entry: Vec<i64> = (0..N * N)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng as i64) % (1 << 28)
            })
            .collect();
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
        );
        let pair1 = delta_chunk_pair(
            &case.q[..c1 * N],
            &case.k[..c1 * N],
            &case.v[..c1 * N],
            &case.decay[..c1],
            &case.beta[..c1],
            N,
            N,
            c1,
        )
        .expect("pair 1");
        for t2 in [0usize, c2 / 2, c2 - 1] {
            let len = t2 + 1;
            let off = c1 * N;
            let prefix = delta_chunk_pair(
                &case.q[off..(c1 + len) * N],
                &case.k[off..(c1 + len) * N],
                &case.v[off..(c1 + len) * N],
                &case.decay[c1..c1 + len],
                &case.beta[c1..c1 + len],
                N,
                N,
                len,
            )
            .expect("prefix pair");
            let (a_t, b_t) =
                delta_chunk_compose(&prefix.0, &prefix.1, &pair1.0, &pair1.1, N).expect("compose");
            let row = (c1 + t2) * N;
            let mut got = Vec::with_capacity(N);
            for j in 0..N {
                let acc: i128 = (0..N)
                    .map(|i| i128::from(case.q[row + i]) * i128::from(b_t[i * N + j]))
                    .sum();
                got.push(i64::try_from(round_shift_32(acc)).expect("readout word fits"));
            }
            let corr =
                delta_readout_correct(&case.q[row..row + N], &a_t, &entry).expect("correction");
            for j in 0..N {
                got[j] = got[j].checked_add(corr[j]).expect("corrected readout fits");
            }
            let dev = got
                .iter()
                .zip(&want[(c1 + t2) * N..(c1 + t2 + 1) * N])
                .fold(0i64, |m, (x, &y)| m.max((x - y).abs()));
            let bound = scan_readout_lsb(&[c1, len]) + 8;
            assert!(
                dev <= bound,
                "C = {c_total}, row {t2}: corrected readout deviation {dev} LSB exceeds the \
                 stated bound {bound} LSB"
            );
            println!(
                "readout C={c_total:2} row={t2:2} worst={dev:3} LSB bound={bound:3} inside=yes"
            );
            if worst.as_ref().is_none_or(|w| dev > w.2) {
                worst = Some((c_total, t2, dev, bound));
            }
        }
    }
    let (c, row, dev, bound) = worst.expect("at least one row");
    println!("readout worst: C={c} row={row} {dev} LSB of bound {bound} LSB");
}
