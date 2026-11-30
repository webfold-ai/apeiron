//! `spinor_attention_check` — attention as the spinor, checked in Rust at minimind's head width.
//!
//! ```text
//! cargo run --release --example spinor_attention_check -- [--t 512] [--hd 96] [--feat 256] [--seed 7]
//! ```
//!
//! # What this checks (all inputs are SYNTHETIC and seeded: an algebra/wiring check, not a model result)
//!
//! 1. **Online softmax is a monoid** (`AttentionSpinor.softmax_attention_is_online_spinor`,
//!    `oaDen_fuse`, `oaNum_fuse`): the state `(m, den, num)` fuses associatively. The causal read at
//!    every position `t`, taken (a) as a sequential left fold, and (b) as a randomly chunked,
//!    randomly ordered merge of partial states, must equal the dense `softmax(q·kᵀ/√d)·V`.
//!    Dense is the all-pairs reading; the spinor never forms the table.
//! 2. **The carry is a fold on the integer grid** (`attn_scan_is_fold`, `kernel_attention_is_recurrence`):
//!    with a factorising kernel `⟨φq, φk⟩`, attention is `⟨φq, S⟩ / ⟨φq, z⟩` for the fixed-size carries
//!    `S = Σ φ(k_s)⊗v_s` and `z = Σ φ(k_s)`. On an integer grid the carry is `i64`, so shard merge is
//!    exact and order-free, and removing a shard (unfold) restores the carry of the rest bit for bit.
//!
//! Pass/fail is printed per check; the process exits non-zero if any check fails.

#![allow(clippy::all, clippy::pedantic, reason = "a measurement binary")]

use std::time::Instant;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }
    fn gauss(&mut self) -> f64 {
        // Box-Muller
        let u1 = (self.unit() * 0.5 + 0.5).max(1e-12);
        let u2 = self.unit() * 0.5 + 0.5;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

// ── 1. the online-softmax spinor: (m, den, num) ─────────────────────────────────────────────

#[derive(Clone)]
struct Oa {
    m: f64,
    den: f64,
    num: Vec<f64>,
}

impl Oa {
    /// The identity of the monoid: no keys seen.
    fn zero(hd: usize) -> Self {
        Oa {
            m: f64::NEG_INFINITY,
            den: 0.0,
            num: vec![0.0; hd],
        }
    }
    /// One key: score `s`, value `v`.
    fn leaf(s: f64, v: &[f64]) -> Self {
        Oa {
            m: s,
            den: 1.0,
            num: v.to_vec(),
        }
    }
    /// `oaFuse`: the associative merge. Rescale both sides to the joint max, then add.
    fn fuse(&self, o: &Oa) -> Oa {
        if self.m == f64::NEG_INFINITY {
            return o.clone();
        }
        if o.m == f64::NEG_INFINITY {
            return self.clone();
        }
        let m = self.m.max(o.m);
        let ea = (self.m - m).exp();
        let eb = (o.m - m).exp();
        Oa {
            m,
            den: self.den * ea + o.den * eb,
            num: self
                .num
                .iter()
                .zip(&o.num)
                .map(|(a, b)| a * ea + b * eb)
                .collect(),
        }
    }
    fn read(&self) -> Vec<f64> {
        self.num.iter().map(|x| x / self.den).collect()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The dense, all-pairs reading: `softmax(q·kᵀ/√d)·V` over the causal prefix `0..=t`.
fn dense_read(q: &[f64], k: &[Vec<f64>], v: &[Vec<f64>], t: usize, scale: f64) -> Vec<f64> {
    let sc: Vec<f64> = (0..=t).map(|s| dot(q, &k[s]) * scale).collect();
    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
    let z: f64 = e.iter().sum();
    let hd = v[0].len();
    let mut out = vec![0.0; hd];
    for s in 0..=t {
        for j in 0..hd {
            out[j] += e[s] / z * v[s][j];
        }
    }
    out
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

// ── 2. the φ-carry on the integer grid ──────────────────────────────────────────────────────

/// Positive random features (FAVOR+): `φ(x)_j = exp(w_j·x − |x|²/2) / √M`, so `⟨φ(q), φ(k)⟩ ≈ exp(q·k)`.
fn phi(x: &[f64], w: &[Vec<f64>]) -> Vec<f64> {
    let n2 = dot(x, x) * 0.5;
    let m = w.len() as f64;
    w.iter()
        .map(|wj| (dot(wj, x) - n2).exp() / m.sqrt())
        .collect()
}

const GRID: f64 = 1_048_576.0; // 2^20

fn q(x: f64) -> i64 {
    (x * GRID).round() as i64
}

/// The integer carry: `S[j][d] = Σ φ_j · v_d` and `z[j] = Σ φ_j`, all `i64` on the 2^-20 grid.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Carry {
    feat: usize,
    hd: usize,
    s: Vec<i64>,
    z: Vec<i64>,
}

impl Carry {
    fn zero(feat: usize, hd: usize) -> Self {
        Carry {
            feat,
            hd,
            s: vec![0; feat * hd],
            z: vec![0; feat],
        }
    }
    fn push(&mut self, phik: &[i64], v: &[i64]) {
        for j in 0..self.feat {
            self.z[j] += phik[j];
            for d in 0..self.hd {
                self.s[j * self.hd + d] += phik[j] * v[d];
            }
        }
    }
    fn merge(&mut self, o: &Carry) {
        for (a, b) in self.s.iter_mut().zip(&o.s) {
            *a += b;
        }
        for (a, b) in self.z.iter_mut().zip(&o.z) {
            *a += b;
        }
    }
    fn unfold(&mut self, o: &Carry) {
        for (a, b) in self.s.iter_mut().zip(&o.s) {
            *a -= b;
        }
        for (a, b) in self.z.iter_mut().zip(&o.z) {
            *a -= b;
        }
    }
    /// `⟨φq, S⟩ / ⟨φq, z⟩`, read in f64 from the integer carry.
    fn read(&self, phiq: &[f64]) -> Vec<f64> {
        let den: f64 = (0..self.feat)
            .map(|j| phiq[j] * self.z[j] as f64)
            .sum::<f64>();
        (0..self.hd)
            .map(|d| {
                let num: f64 = (0..self.feat)
                    .map(|j| phiq[j] * self.s[j * self.hd + d] as f64)
                    .sum();
                num / den / GRID // S carries one extra 2^20 from v
            })
            .collect()
    }
}

fn arg(name: &str, default: usize) -> usize {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let t_len = arg("--t", 512);
    let hd = arg("--hd", 96);
    let feat = arg("--feat", 256);
    let seed = arg("--seed", 7) as u64;
    let mut rng = Lcg(seed);
    let scale = 1.0 / (hd as f64).sqrt();

    // Synthetic q, k, v. Scaled so scores are O(1): a stand-in, not minimind's activations.
    let mk = |rng: &mut Lcg, s: f64| -> Vec<Vec<f64>> {
        (0..t_len)
            .map(|_| (0..hd).map(|_| rng.gauss() * s).collect())
            .collect()
    };
    let qs = mk(&mut rng, 1.0);
    let ks = mk(&mut rng, 1.0);
    let vs = mk(&mut rng, 1.0);

    let mut failed = 0;

    // ── check 1 ─────────────────────────────────────────────────────────────────────────────
    let t0 = Instant::now();
    let (mut seq_err, mut tree_err, mut cross_err) = (0f64, 0f64, 0f64);
    for t in 0..t_len {
        let dense = dense_read(&qs[t], &ks, &vs, t, scale);
        // (a) sequential spinor scan.
        let mut st = Oa::zero(hd);
        for s in 0..=t {
            st = st.fuse(&Oa::leaf(dot(&qs[t], &ks[s]) * scale, &vs[s]));
        }
        let seq = st.read();
        // (b) random chunking, random merge order.
        let mut cuts: Vec<usize> = vec![0, t + 1];
        for _ in 0..rng.below(6) {
            cuts.push(rng.below(t + 2).min(t + 1));
        }
        cuts.sort();
        cuts.dedup();
        let mut parts: Vec<Oa> = cuts
            .windows(2)
            .map(|w| {
                let mut p = Oa::zero(hd);
                for s in w[0]..w[1] {
                    p = p.fuse(&Oa::leaf(dot(&qs[t], &ks[s]) * scale, &vs[s]));
                }
                p
            })
            .collect();
        for i in (1..parts.len()).rev() {
            parts.swap(i, rng.below(i + 1));
        }
        let mut acc = Oa::zero(hd);
        for p in &parts {
            acc = acc.fuse(p);
        }
        let tree = acc.read();
        seq_err = seq_err.max(max_abs_diff(&seq, &dense));
        tree_err = tree_err.max(max_abs_diff(&tree, &dense));
        cross_err = cross_err.max(max_abs_diff(&seq, &tree));
    }
    let ok1 = seq_err < 1e-12 && tree_err < 1e-12 && cross_err < 1e-12;
    println!(
        "[1] online-softmax spinor, T={t_len} hd={hd}, {:.2}s: max|seq-dense|={seq_err:.3e} \
         max|shuffled-merge-dense|={tree_err:.3e} max|seq-shuffled|={cross_err:.3e}  {}",
        t0.elapsed().as_secs_f64(),
        if ok1 { "PASS" } else { "FAIL" }
    );
    if !ok1 {
        failed += 1;
    }

    // ── check 2 ─────────────────────────────────────────────────────────────────────────────
    let t1 = Instant::now();
    let w: Vec<Vec<f64>> = (0..feat)
        .map(|_| (0..hd).map(|_| rng.gauss() * scale.sqrt()).collect())
        .collect();
    // Scale q, k so exp(q·k) is well-behaved for the feature map.
    let sq: Vec<Vec<f64>> = qs
        .iter()
        .map(|x| x.iter().map(|y| y * scale.sqrt()).collect())
        .collect();
    let sk: Vec<Vec<f64>> = ks
        .iter()
        .map(|x| x.iter().map(|y| y * scale.sqrt()).collect())
        .collect();
    let phik_q: Vec<Vec<i64>> = sk
        .iter()
        .map(|x| phi(x, &w).iter().map(|&y| q(y)).collect())
        .collect();
    let v_q: Vec<Vec<i64>> = vs
        .iter()
        .map(|x| x.iter().map(|&y| q(y)).collect())
        .collect();

    // Full carry over all positions, built one token at a time (the spinor scan).
    let mut full = Carry::zero(feat, hd);
    for s in 0..t_len {
        full.push(&phik_q[s], &v_q[s]);
    }
    // Shards: random partition, built independently, merged in shuffled order.
    let nshard = 5;
    let mut shards: Vec<Carry> = (0..nshard).map(|_| Carry::zero(feat, hd)).collect();
    let mut owner = vec![0usize; t_len];
    for s in 0..t_len {
        owner[s] = rng.below(nshard);
        shards[owner[s]].push(&phik_q[s], &v_q[s]);
    }
    let mut order: Vec<usize> = (0..nshard).collect();
    for i in (1..nshard).rev() {
        order.swap(i, rng.below(i + 1));
    }
    let mut merged = Carry::zero(feat, hd);
    for &i in &order {
        merged.merge(&shards[i]);
    }
    let merge_exact = merged == full;

    // Unfold: remove shard 0; must equal the carry built from the rest only.
    let mut minus = full.clone();
    minus.unfold(&shards[0]);
    let mut rest = Carry::zero(feat, hd);
    for s in 0..t_len {
        if owner[s] != 0 {
            rest.push(&phik_q[s], &v_q[s]);
        }
    }
    let unfold_exact = minus == rest;

    // The carry read equals the explicit kernel-weighted sum (kernel_attention_is_recurrence), same inputs.
    let mut read_err = 0f64;
    for t in (0..t_len).step_by((t_len / 16).max(1)) {
        let phiq = phi(&sq[t], &w);
        let phiq_g: Vec<f64> = phiq.iter().map(|&y| q(y) as f64 / GRID).collect();
        // carry over the whole sequence (non-causal read: the identity is about the carry, not the mask)
        let via_carry = full.read(&phiq_g);
        let mut num = vec![0f64; hd];
        let mut den = 0f64;
        for s in 0..t_len {
            let kq: f64 = (0..feat)
                .map(|j| phiq_g[j] * phik_q[s][j] as f64 / GRID)
                .sum();
            den += kq;
            for d in 0..hd {
                num[d] += kq * v_q[s][d] as f64 / GRID;
            }
        }
        let explicit: Vec<f64> = num.iter().map(|x| x / den).collect();
        // `Carry::read` divides by GRID once for the v scale; phiq_g is already real-valued.
        let via_carry_real: Vec<f64> = via_carry.iter().map(|x| x * GRID / GRID).collect();
        read_err = read_err.max(max_abs_diff(&via_carry_real, &explicit));
    }
    let ok2 = merge_exact && unfold_exact && read_err < 1e-6;
    println!(
        "[2] φ-carry on the 2^-20 integer grid, feat={feat}, {:.2}s: shard-merge bit-exact={merge_exact} \
         unfold bit-exact={unfold_exact} max|carry-read − explicit-sum|={read_err:.3e}  {}",
        t1.elapsed().as_secs_f64(),
        if ok2 { "PASS" } else { "FAIL" }
    );
    if !ok2 {
        failed += 1;
    }

    println!("SYNTHETIC inputs: an algebra check, not a model result.");
    if failed > 0 {
        std::process::exit(1);
    }
}
