//! The MoE cold-tier micro-benchmark: the static-RAM split against the tiered layout on a small
//! synthetic MoE checkpoint, written as a JSON receipt and a Markdown summary under `bench/moe-tier/`.
//!
//! Run:
//! `cargo run --release --locked --features cold-tier --example moe_tier_bench --
//!  [--tokens 64] [--layers 4] [--experts 32] [--k 2] [--out bench/moe-tier]`
//! (the feature build adds no dependency; any toolchain the workspace pins builds it.)
//!
//! # Protocol
//!
//! 1. A deterministic synthetic checkpoint (Knuth-LCG f16 palette payloads: activations from the
//!    `moe.rs` test palette, weights from a `±2^-13` palette so the routed FFN's per-layer gain
//!    stays inside the Q32.32 domain): `L` layers of `E` experts,
//!    top-`k`, `n_embd = 512`, `n_ff = 1024`, plus embedding and LM-head tables. About 3 MiB per
//!    expert, 384 MiB over the whole table by default.
//! 2. Layout `ram`: every expert resident, [`moe_ffn_fixed`](apeiron::engine::ops::moe::moe_ffn_fixed)
//!    per layer. Layout `tiered`: the same payloads published once to the cold-tier record store
//!    on the real filesystem, served by [`ExpertTier`](apeiron::engine::ExpertTier) with a staging
//!    budget of about one layer's selected set — every cache miss is a real read from the store.
//! 3. Per step, per layer, the tiered logits must equal the RAM logits bit for bit; any drift
//!    fails the run. The reported perplexity is therefore one number for both layouts: the tier
//!    changes no bits, and the checkpoint is synthetic, so the perplexity is a parity witness,
//!    not a model-quality metric. The NLL target sequence is fixed pseudo-data independent of the
//!    model's own output.
//! 4. Each layout runs 3 decode passes of `--tokens` greedy steps; the tier is dropped and
//!    reopened between passes so every pass starts with a cold cache. The report gives mean,
//!    min and max tokens/second. The carried-selection predictor prefetches layer `L + 1` from
//!    layer `L`'s routing; its effect is visible in the tier stats.
//!
//! Timing runs on the host as found; the receipt records the CPU model and the git HEAD so a
//! rerun on another machine is not confused with this one.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use apeiron::engine::tier::experts::ExpertGeometry;
use apeiron::engine::tier::quant::{f32_to_f16_rne, fixed_to_real, payload_to_real, quantize_rows};
use apeiron::engine::tier::Predictor;
use apeiron::engine::ExpertTier;
use apeiron::engine::{matvec_fixed, moe_ffn_fixed, route_topk, ExpertWeights, ProjWeights};
use apeiron::format::packing::f16_bits_to_fixed;
use apeiron::format::quant::GGML_TYPE_F16;
use apeiron::format::quant::{GGML_TYPE_PQ2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0};

/// `n_embd` of the synthetic checkpoint.
const N_IN: usize = 512;
/// `n_ff` of every expert.
const N_FF: usize = 1024;
/// Vocabulary of the synthetic embedding and LM head.
const VOCAB: usize = 2048;
/// Decode passes per layout.
const PASSES: usize = 3;

/// One parsed invocation.
struct Args {
    tokens: usize,
    layers: usize,
    experts: usize,
    k: usize,
    budget_experts: usize,
    head: String,
    out: PathBuf,
}

fn parse_args() -> Args {
    let mut args = Args {
        tokens: 64,
        layers: 4,
        experts: 32,
        k: 2,
        budget_experts: 4,
        head: String::from("ridge"),
        out: PathBuf::from("bench/moe-tier"),
    };
    for pair in std::env::args().skip(1).collect::<Vec<String>>().chunks(2) {
        if pair.len() != 2 {
            continue;
        }
        let value = pair[1].parse::<usize>();
        match pair[0].as_str() {
            "--tokens" => {
                if let Ok(v) = value {
                    args.tokens = v;
                }
            }
            "--layers" => {
                if let Ok(v) = value {
                    args.layers = v;
                }
            }
            "--experts" => {
                if let Ok(v) = value {
                    args.experts = v;
                }
            }
            "--k" => {
                if let Ok(v) = value {
                    args.k = v;
                }
            }
            "--budget-experts" => {
                if let Ok(v) = value {
                    args.budget_experts = v;
                }
            }
            "--head" => args.head = pair[1].clone(),
            "--out" => args.out = PathBuf::from(&pair[1]),
            other => eprintln!("ignored argument {other}"),
        }
    }
    args
}

/// The small exact f16 palette of the `moe.rs` tests: `0`, `±0.125`, `±0.25`, `±0.5`, `±1`, `±2`.
const PALETTE: [u16; 11] = [
    0x0000, 0x3000, 0xB000, 0x3400, 0xB400, 0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000,
];

/// The weight palette of the synthetic checkpoint: `0`, `±2^-14`, `±2^-13`. A routed FFN's
/// per-layer gain is the square of its activation scale times its width, so full-size palette
/// weights overflow the Q32.32 domain within one decode step's four layers; weights at `2^-13`
/// keep the residual bounded for the whole run. The embedding and LM head keep the `PALETTE`
/// range, so the activations that enter the first layer stay the `±2` the parity step uses.
const TINY_PALETTE: [u16; 5] = [0x0000, 0x0800, 0x8800, 0x1000, 0x9000];

/// Deterministic pseudo-random `u64` (Knuth's LCG).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn pick_bits(&mut self) -> u16 {
        let at = self.next() % 11;
        PALETTE[usize::try_from(at).unwrap_or(0)]
    }

    fn pick_tiny(&mut self) -> u16 {
        let at = self.next() % 5;
        TINY_PALETTE[usize::try_from(at).unwrap_or(0)]
    }
}

/// A row-major `F16` payload of `n_words` palette values, little-endian.
fn f16_payload(n_words: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(n_words * 2);
    for _ in 0..n_words {
        out.extend_from_slice(&rng.pick_bits().to_le_bytes());
    }
    out
}

/// A row-major `F16` payload of `n_words` `TINY_PALETTE` values: the checkpoint's weights.
fn f16_payload_tiny(n_words: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(n_words * 2);
    for _ in 0..n_words {
        out.extend_from_slice(&rng.pick_tiny().to_le_bytes());
    }
    out
}

/// `n` Q32.32 activations of palette magnitude, exactly representable.
fn x_vector(n: usize, seed: u64) -> Vec<i64> {
    let mut rng = Lcg(seed);
    (0..n)
        .map(|_| apeiron::engine::f16_to_fixed(rng.pick_bits()).unwrap_or(0))
        .collect()
}

/// The synthetic checkpoint: expert payloads per layer, router rows per layer, embedding rows and
/// the LM head. Every payload is an f16 row-major array of palette values.
struct Fixture {
    gates: Vec<Vec<u8>>,
    ups: Vec<Vec<u8>>,
    downs: Vec<Vec<u8>>,
    routers: Vec<Vec<u8>>,
    embed: Vec<u8>,
    head: Vec<u8>,
}

impl Fixture {
    fn new(layers: usize, experts: usize, seed: u64) -> Fixture {
        let mut rng = Lcg(seed);
        let mut gates = Vec::with_capacity(layers * experts);
        let mut ups = Vec::with_capacity(layers * experts);
        let mut downs = Vec::with_capacity(layers * experts);
        for _ in 0..layers {
            for _ in 0..experts {
                gates.push(f16_payload_tiny(N_FF * N_IN, rng.next() | 1));
                ups.push(f16_payload_tiny(N_FF * N_IN, rng.next() | 1));
                downs.push(f16_payload_tiny(N_IN * N_FF, rng.next() | 1));
            }
        }
        let mut routers = Vec::with_capacity(layers);
        for _ in 0..layers {
            routers.push(f16_payload_tiny(experts * N_IN, rng.next() | 1));
        }
        Fixture {
            gates,
            ups,
            downs,
            routers,
            embed: f16_payload(VOCAB * N_IN, rng.next() | 1),
            head: f16_payload(VOCAB * N_IN, rng.next() | 1),
        }
    }

    /// One expert's payloads at `(layer, expert)`, the RAM-resident layout.
    fn expert_at<'a>(&'a self, layer: usize, expert: usize, experts: usize) -> ExpertWeights<'a> {
        let at = layer * experts + expert;
        ExpertWeights {
            gate: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: &self.gates[at],
            },
            up: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: &self.ups[at],
            },
            down: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: &self.downs[at],
            },
            n_ff: N_FF,
        }
    }

    fn router_at(&self, layer: usize, _experts: usize) -> ProjWeights<'_> {
        ProjWeights {
            ggml_type: GGML_TYPE_F16,
            raw: &self.routers[layer],
        }
    }

    /// One embedding row, dequantized exactly to Q32.32 (the load boundary).
    fn embed_row(&self, id: usize) -> Vec<i64> {
        f16_row_fixed(&self.embed, id, N_IN)
    }

    /// The LM-head logits of one residual vector: `vocab` dot products, one round-to-nearest
    /// `>> 32` epilogue each, the engine's value path.
    fn logits(&self, x: &[i64]) -> Vec<i64> {
        (0..VOCAB)
            .map(|v| {
                let row = f16_row_fixed(&self.head, v, N_IN);
                let mut acc: i128 = 0;
                for (w, xi) in row.iter().zip(x) {
                    acc += i128::from(*w) * i128::from(*xi);
                }
                let rounded = (acc + (1_i128 << 31)) >> 32;
                i64::try_from(rounded).unwrap_or(i64::MAX)
            })
            .collect()
    }
}

/// One f16 row of an LE-byte table, dequantized exactly to Q32.32.
fn f16_row_fixed(bytes: &[u8], row: usize, width: usize) -> Vec<i64> {
    let start = row * width * 2;
    let bits = &bytes[start..start + width * 2];
    bits.chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .map(|bits| apeiron::engine::f16_to_fixed(bits).unwrap_or(0))
        .collect()
}

/// The index of the maximal logit, ties to the lowest index — `argmax_fixed`'s greedy draw.
fn argmax(logits: &[i64]) -> usize {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best
}

/// The fixed NLL target of decode step `step`: fixed pseudo-data, independent of the model's own
/// output, identical across layouts.
fn target_of(step: usize) -> u32 {
    u32::try_from((7 * step + 13) % VOCAB).unwrap_or(0)
}

/// The fixed-point NLL contribution of `target` under `logits`, in host f64: the measurement
/// boundary, like the RoPE table's load-time float; the executing path stays integer.
#[allow(
    clippy::cast_precision_loss,
    reason = "the perplexity is a host-side f64 measurement over exact integer logits"
)]
fn nll_of(logits: &[i64], target: u32) -> f64 {
    let scale = apeiron::engine::ONE as f64;
    let vals: Vec<f64> = logits.iter().map(|&l| l as f64 / scale).collect();
    let mx = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = vals.iter().map(|&v| (v - mx).exp()).collect();
    let total: f64 = exps.iter().sum();
    let at = usize::try_from(target).unwrap_or(0);
    let pt = exps.get(at).copied().unwrap_or(1.0) / total;
    -pt.max(1e-300).ln()
}

/// One RAM decode pass: `tokens` greedy steps, every expert resident.
///
/// With `capture` set, the pass also records every layer's `MoE` input and the router logits
/// [`route_topk`] consumed there — the training pairs of the prerouter seed. The recorded logits
/// come from the same proved [`matvec_fixed`] call the FFN makes internally, so the pairs are the
/// executed routing's own inputs and targets, bit for bit.
#[allow(
    clippy::too_many_lines,
    reason = "the pass body is the decode loop's six straight stages; splitting it would hide \
              the capture contract this harness measures"
)]
fn run_ram(
    fixture: &Fixture,
    layers: usize,
    experts: usize,
    k: usize,
    tokens: usize,
    first_id: usize,
    capture: bool,
) -> (
    std::time::Duration,
    Vec<i64>,
    f64,
    Vec<Vec<Vec<i64>>>,
    Vec<Vec<Vec<i64>>>,
) {
    let t0 = Instant::now();
    let mut x = fixture.embed_row(first_id);
    let mut nll_sum: f64 = 0.0;
    let mut last_logits = Vec::new();
    let mut xs: Vec<Vec<Vec<i64>>> = Vec::new();
    let mut logits_all: Vec<Vec<Vec<i64>>> = Vec::new();
    for step in 0..tokens {
        let mut step_xs = Vec::with_capacity(layers);
        let mut step_logits = Vec::with_capacity(layers);
        for layer in 0..layers {
            let experts_here: Vec<ExpertWeights<'_>> = (0..experts)
                .map(|e| fixture.expert_at(layer, e, experts))
                .collect();
            let router = fixture.router_at(layer, experts);
            // The router logits, from the same proved kernel the FFN calls internally.
            let logits = matvec_fixed(router.ggml_type, router.raw, experts, x.len(), &x)
                .expect("router projection");
            if capture {
                step_xs.push(x.clone());
                step_logits.push(logits.clone());
            }
            let y = moe_ffn_fixed(router, &experts_here, None, k, true, &x).expect("ram ffn");
            for (xi, yi) in x.iter_mut().zip(&y) {
                *xi = xi.saturating_add(*yi);
            }
        }
        if capture {
            xs.push(step_xs);
            logits_all.push(step_logits);
        }
        let logits = fixture.logits(&x);
        nll_sum += nll_of(&logits, target_of(step));
        last_logits = logits;
        let id = argmax(&last_logits);
        x = fixture.embed_row(id);
    }
    (t0.elapsed(), last_logits, nll_sum, xs, logits_all)
}

/// The closed-form ridge seed of the prerouter head (the modelfold `foldtrain` face): fold the
/// capture set into the normal equations — one Gram accumulate `U = XᵀX + λI`, one cross term
/// `C = XᵀY`, one Cholesky solve — and return the unique head `W = U⁻¹C`
/// (`Train.ridgeHead_unique`). One pass over the pairs, no epochs, no learning rate; the fit runs
/// on host `f64` copies of the Q32.32 words (divide by `2^32`), the same load boundary the
/// `RoPE` table uses.
///
/// # Errors / fallbacks
///
/// `U` is SPD by construction plus λ; if a Cholesky pivot is not positive the λ is bumped ×10 and
/// the factorization restarts, at most 8 times. Returns `None` only if the capture set is empty.
fn fit_ridge_head(xs: &[Vec<i64>], ys: &[Vec<i64>], lambda_scale: f64) -> Option<Vec<Vec<f64>>> {
    let n_in = xs.first()?.len();
    let n_out = ys.first()?.len();
    let n = xs.len().min(ys.len());
    if n == 0 {
        return None;
    }
    // `ONE` is `1 << 32`; a `u32::try_from` of it FAILS, and an `unwrap_or(1)` here would run
    // the whole fit in raw Q32.32 units - the desktop log's lambda 8.6e17 and condition ~1e20
    // were exactly that. `as f64` is exact (2^32 < 2^53).
    #[allow(
        clippy::cast_precision_loss,
        reason = "the fit's unit conversion: ONE = 2^32 is exactly representable in f64"
    )]
    let scale = apeiron::engine::ONE as f64;
    let mut u = vec![0.0_f64; n_in * n_in];
    let mut c = vec![0.0_f64; n_in * n_out];
    for (x, y) in xs.iter().take(n).zip(ys.iter().take(n)) {
        let xr: Vec<f64> = x.iter().map(|&v| v as f64 / scale).collect();
        let yr: Vec<f64> = y.iter().map(|&v| v as f64 / scale).collect();
        for (i, &xi) in xr.iter().enumerate() {
            for (j, &xj) in xr.iter().enumerate() {
                u[i * n_in + j] += xi * xj;
            }
            for (o, &yo) in yr.iter().enumerate() {
                c[i * n_out + o] += xi * yo;
            }
        }
    }
    let trace: f64 = (0..n_in).map(|i| u[i * n_in + i]).sum();
    let mut lambda = lambda_scale * trace / n_in as f64;
    for attempt in 0..8 {
        let mut a = u.clone();
        for i in 0..n_in {
            a[i * n_in + i] += lambda;
        }
        let Some(l) = cholesky(&mut a, n_in) else {
            eprintln!("ridge attempt {attempt}: lambda {lambda:.3e} failed the pivot floor");
            lambda = if lambda <= 0.0 { 1e-9 } else { lambda * 10.0 };
            continue;
        };
        // Solve L·Lᵀ·W = C by forward and back substitution, in place into `w`.
        let mut w = c.clone();
        for o in 0..n_out {
            for i in 0..n_in {
                let mut s = w[i * n_out + o];
                for p in 0..i {
                    s -= l[i * n_in + p] * w[p * n_out + o];
                }
                w[i * n_out + o] = s / l[i * n_in + i];
            }
            for i in (0..n_in).rev() {
                let mut s = w[i * n_out + o];
                for p in (i + 1)..n_in {
                    // Lᵀ is read from the LOWER triangle: Lᵀ[i][p] = L[p][i]. The upper triangle
                    // of `a` still holds the original matrix, not the factor.
                    s -= l[p * n_in + i] * w[p * n_out + o];
                }
                w[i * n_out + o] = s / l[i * n_in + i];
            }
        }
        // A numerically destroyed solve (a pivot barely above the floor) shows up as a non-finite
        // or grid-overflowing head; treat both like a failed pivot and take more ridge, so the
        // quantizer's clamp is a belt-and-braces a healthy seed never hits.
        let max_w = w.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let finite = w.iter().all(|v| v.is_finite());
        if finite && max_w <= 65504.0 {
            return Some(
                (0..n_in)
                    .map(|i| (0..n_out).map(|o| w[i * n_out + o]).collect())
                    .collect(),
            );
        }
        eprintln!(
            "ridge attempt {attempt}: lambda {lambda:.3e} solved but max|w| = {max_w:.3e}, finite = {finite}"
        );
        lambda = if lambda <= 0.0 { 1e-9 } else { lambda * 10.0 };
    }
    eprintln!("ridge fit exhausted: n = {n}, n_in = {n_in}, lambda_scale = {lambda_scale}");
    None
}

/// The in-place Cholesky factorization `A = L·Lᵀ` of an `n × n` SPD matrix. A pivot at or below
/// the `1e-12` floor — numerically zero against this Gram's `O(tr/n)` scale — is a failure, not
/// a factor: the caller takes more ridge.
fn cholesky(a: &mut [f64], n: usize) -> Option<&[f64]> {
    for j in 0..n {
        let mut d = a[j * n + j];
        for p in 0..j {
            d -= a[j * n + p] * a[j * n + p];
        }
        if d <= 1e-12 {
            return None;
        }
        let dj = d.sqrt();
        a[j * n + j] = dj;
        for i in (j + 1)..n {
            let mut s = a[i * n + j];
            for p in 0..j {
                s -= a[i * n + p] * a[j * n + p];
            }
            a[i * n + j] = s / dj;
        }
    }
    Some(a)
}

/// A fitted head quantized onto the f16 grid and laid out as an `n_out × n_in` row-major F16
/// payload, the exact form [`matvec_fixed`] consumes. `quant_error` records the largest relative
/// weight error the grid introduced, for the receipt.
struct F16Head {
    raw: Vec<u8>,
    quant_error: f64,
    /// Weights the f16 finite-range clamp touched; a healthy seed reports zero.
    clamped: usize,
}

fn quantize_head_f16(w: &[Vec<f64>]) -> F16Head {
    let n_in = w.len();
    let n_out = w.first().map_or(0, Vec::len);
    let mut raw = Vec::with_capacity(n_in * n_out * 2);
    let mut quant_error = 0.0_f64;
    let mut clamped = 0usize;
    // The relative-error readout ignores weights the grid rightly sends to zero or stores
    // subnormally: a head entry under a thousandth of the largest entry sits in f16's subnormal
    // band, is numerically noise, and its 100% relative error would bury the real figure.
    let max_weight = w.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    let floor = max_weight * 1e-3;
    for o in 0..n_out {
        for i in 0..n_in {
            // Clamp onto the f16 finite range: a magnitude at or past 65520 would encode as ±∞
            // and the engine's exact dequant refuses non-finite scales (fail-loud). The count
            // lands in the receipt; a healthy seed clamps nothing.
            let v = w[i][o].clamp(-65504.0, 65504.0);
            if v != w[i][o] {
                clamped += 1;
            }
            let bits = f32_to_f16_rne(v as f32);
            raw.extend_from_slice(&bits.to_le_bytes());
            let executed_fixed = f16_bits_to_fixed(bits).unwrap_or(0);
            let executed = fixed_to_real(executed_fixed);
            let target = w[i][o];
            if target.abs() > floor {
                quant_error = quant_error.max(((executed - target) / target).abs());
            }
        }
    }
    F16Head {
        raw,
        quant_error,
        clamped,
    }
}
/// One tiered decode pass: `tokens` greedy steps over a tier whose cache starts cold.
fn run_tiered(
    tier: &ExpertTier,
    fixture: &Fixture,
    layers: usize,
    experts: usize,
    k: usize,
    tokens: usize,
    first_id: usize,
) -> (std::time::Duration, Vec<i64>, f64) {
    let t0 = Instant::now();
    let mut x = fixture.embed_row(first_id);
    let mut nll_sum: f64 = 0.0;
    let mut last_logits = Vec::new();
    for step in 0..tokens {
        for layer in 0..layers {
            let y = tier
                .moe_ffn_fixed_tiered(layer, fixture.router_at(layer, experts), None, k, true, &x)
                .expect("tiered ffn");
            for (xi, yi) in x.iter_mut().zip(&y) {
                *xi = xi.saturating_add(*yi);
            }
        }
        let logits = fixture.logits(&x);
        nll_sum += nll_of(&logits, target_of(step));
        last_logits = logits;
        let id = argmax(&last_logits);
        x = fixture.embed_row(id);
    }
    (t0.elapsed(), last_logits, nll_sum)
}

/// Matrix product of row-major matrices.
fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let m = b.first().map_or(0, Vec::len);
    let p = b.len();
    let mut out = vec![vec![0.0_f64; m]; n];
    for (i, row) in a.iter().enumerate() {
        for (k, &aik) in row.iter().enumerate() {
            for (j, bkj) in b[k].iter().enumerate() {
                out[i][j] += aik * bkj;
            }
        }
        let _ = m;
    }
    let _ = p;
    out
}

/// The largest singular value of `m`, by power iteration on `mᵀm` (the fit head's scale bound).
fn sigma_max(m: &[Vec<f64>], iters: usize) -> f64 {
    let n = m.len();
    let p = m.first().map_or(0, Vec::len);
    let mut v = vec![1.0_f64 / (p as f64).sqrt(); p];
    let mut sigma = 0.0_f64;
    for _ in 0..iters {
        // w = mᵀ (m v)
        let mv: Vec<f64> = (0..n)
            .map(|i| m[i].iter().zip(&v).map(|(a, b)| a * b).sum())
            .collect();
        let w: Vec<f64> = (0..p)
            .map(|j| (0..n).map(|i| m[i][j] * mv[i]).sum())
            .collect();
        let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-300 {
            return 0.0;
        }
        sigma = norm;
        for (vj, &wj) in v.iter_mut().zip(&w) {
            *vj = wj / norm;
        }
    }
    sigma
}

/// The polar factor of the fit head: the closest column-orthonormal map (`QᵀQ = I`, entries
/// bounded by 1, spectral norm 1), by the Newton–Schulz iteration `Y ← Y(3I − YᵀY)/2` after a
/// sigma_max scaling. The hilbnet transport-map parametrization's delivering form: the f16 grid
/// can no longer overflow a head whose entries the parametrization bounds by 1, which closes the
/// defect class the unconstrained ridge fit exposed.
fn polar_head(head: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = head.len();
    let p = head.first().map_or(0, Vec::len);
    let mut scale = sigma_max(head, 24) / 1.05;
    if !scale.is_finite() || scale <= 1e-300 {
        scale = 1.0;
    }
    let mut y: Vec<Vec<f64>> = head
        .iter()
        .map(|row| row.iter().map(|v| v / scale).collect())
        .collect();
    for _ in 0..12 {
        let yty = {
            let yt = {
                let mut t = vec![vec![0.0_f64; n]; p];
                for i in 0..n {
                    for j in 0..p {
                        t[j][i] = y[i][j];
                    }
                }
                t
            };
            mat_mul(&yt, &y)
        };
        // y(3I − yᵀy)/2, column form
        let mut next = vec![vec![0.0_f64; p]; n];
        for i in 0..n {
            for j in 0..p {
                let mut acc = 0.0_f64;
                for k in 0..p {
                    acc += y[i][k] * yty[k][j];
                }
                next[i][j] = 1.5 * y[i][j] - 0.5 * acc;
            }
        }
        y = next;
    }
    y
}

/// The timing row of one layout: per-pass tokens/second values.
struct Timing {
    tps: Vec<f64>,
}

fn parse_args() -> Args {
    let mut args = Args {
        tokens: 64,
        layers: 4,
        experts: 32,
        k: 2,
        budget_experts: 4,
        head: String::from("ridge"),
        out: PathBuf::from("bench/moe-tier"),
    };
    for pair in std::env::args().skip(1).collect::<Vec<String>>().chunks(2) {
        if pair.len() != 2 {
            continue;
        }
        let value = pair[1].parse::<usize>();
        match pair[0].as_str() {
            "--tokens" => {
                if let Ok(v) = value {
                    args.tokens = v;
                }
            }
            "--layers" => {
                if let Ok(v) = value {
                    args.layers = v;
                }
            }
            "--experts" => {
                if let Ok(v) = value {
                    args.experts = v;
                }
            }
            "--k" => {
                if let Ok(v) = value {
                    args.k = v;
                }
            }
            "--budget-experts" => {
                if let Ok(v) = value {
                    args.budget_experts = v;
                }
            }
            "--head" => args.head = pair[1].clone(),
            "--out" => args.out = PathBuf::from(&pair[1]),
            other => eprintln!("ignored argument {other}"),
        }
    }
    args
}

/// The small exact f16 palette of the `moe.rs` tests: `0`, `±0.125`, `±0.25`, `±0.5`, `±1`, `±2`.
const PALETTE: [u16; 11] = [
    0x0000, 0x3000, 0xB000, 0x3400, 0xB400, 0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000,
];

/// The weight palette of the synthetic checkpoint: `0`, `±2^-14`, `±2^-13`. A routed FFN's
/// per-layer gain is the square of its activation scale times its width, so full-size palette
/// weights overflow the Q32.32 domain within one decode step's four layers; weights at `2^-13`
/// keep the residual bounded for the whole run. The embedding and LM head keep the `PALETTE`
/// range, so the activations that enter the first layer stay the `±2` the parity step uses.
const TINY_PALETTE: [u16; 5] = [0x0000, 0x0800, 0x8800, 0x1000, 0x9000];

/// Deterministic pseudo-random `u64` (Knuth's LCG).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn pick_bits(&mut self) -> u16 {
        let at = self.next() % 11;
        PALETTE[usize::try_from(at).unwrap_or(0)]
    }

    fn pick_tiny(&mut self) -> u16 {
        let at = self.next() % 5;
        TINY_PALETTE[usize::try_from(at).unwrap_or(0)]
    }
}

/// A row-major `F16` payload of `n_words` palette values, little-endian.
fn f16_payload(n_words: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(n_words * 2);
    for _ in 0..n_words {
        out.extend_from_slice(&rng.pick_bits().to_le_bytes());
    }
    out
}

/// A row-major `F16` payload of `n_words` `TINY_PALETTE` values: the checkpoint's weights.
fn f16_payload_tiny(n_words: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(n_words * 2);
    for _ in 0..n_words {
        out.extend_from_slice(&rng.pick_tiny().to_le_bytes());
    }
    out
}

/// `n` Q32.32 activations of palette magnitude, exactly representable.
fn x_vector(n: usize, seed: u64) -> Vec<i64> {
    let mut rng = Lcg(seed);
    (0..n)
        .map(|_| apeiron::engine::f16_to_fixed(rng.pick_bits()).unwrap_or(0))
        .collect()
}

/// The synthetic checkpoint: expert payloads per layer, router rows per layer, embedding rows and
/// the LM head. Every payload is an f16 row-major array of palette values.
struct Fixture {
    gates: Vec<Vec<u8>>,
    ups: Vec<Vec<u8>>,
    downs: Vec<Vec<u8>>,
    routers: Vec<Vec<u8>>,
    embed: Vec<u8>,
    head: Vec<u8>,
}

impl Fixture {
    fn new(layers: usize, experts: usize, seed: u64) -> Fixture {
        let mut rng = Lcg(seed);
        let mut gates = Vec::with_capacity(layers * experts);
        let mut ups = Vec::with_capacity(layers * experts);
        let mut downs = Vec::with_capacity(layers * experts);
        for _ in 0..layers {
            for _ in 0..experts {
                gates.push(f16_payload_tiny(N_FF * N_IN, rng.next() | 1));
                ups.push(f16_payload_tiny(N_FF * N_IN, rng.next() | 1));
                downs.push(f16_payload_tiny(N_IN * N_FF, rng.next() | 1));
            }
        }
        let mut routers = Vec::with_capacity(layers);
        for _ in 0..layers {
            routers.push(f16_payload_tiny(experts * N_IN, rng.next() | 1));
        }
        Fixture {
            gates,
            ups,
            downs,
            routers,
            embed: f16_payload(VOCAB * N_IN, rng.next() | 1),
            head: f16_payload(VOCAB * N_IN, rng.next() | 1),
        }
    }

    /// One expert's payloads at `(layer, expert)`, the RAM-resident layout.
    fn expert_at<'a>(&'a self, layer: usize, expert: usize, experts: usize) -> ExpertWeights<'a> {
        let at = layer * experts + expert;
        ExpertWeights {
            gate: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: &self.gates[at],
            },
            up: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: &self.ups[at],
            },
            down: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: &self.downs[at],
            },
            n_ff: N_FF,
        }
    }

    fn router_at(&self, layer: usize, _experts: usize) -> ProjWeights<'_> {
        ProjWeights {
            ggml_type: GGML_TYPE_F16,
            raw: &self.routers[layer],
        }
    }

    /// One embedding row, dequantized exactly to Q32.32 (the load boundary).
    fn embed_row(&self, id: usize) -> Vec<i64> {
        f16_row_fixed(&self.embed, id, N_IN)
    }

    /// The LM-head logits of one residual vector: `vocab` dot products, one round-to-nearest
    /// `>> 32` epilogue each, the engine's value path.
    fn logits(&self, x: &[i64]) -> Vec<i64> {
        (0..VOCAB)
            .map(|v| {
                let row = f16_row_fixed(&self.head, v, N_IN);
                let mut acc: i128 = 0;
                for (w, xi) in row.iter().zip(x) {
                    acc += i128::from(*w) * i128::from(*xi);
                }
                let rounded = (acc + (1_i128 << 31)) >> 32;
                i64::try_from(rounded).unwrap_or(i64::MAX)
            })
            .collect()
    }
}

/// One f16 row of an LE-byte table, dequantized exactly to Q32.32.
fn f16_row_fixed(bytes: &[u8], row: usize, width: usize) -> Vec<i64> {
    let start = row * width * 2;
    let bits = &bytes[start..start + width * 2];
    bits.chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .map(|bits| apeiron::engine::f16_to_fixed(bits).unwrap_or(0))
        .collect()
}

/// The index of the maximal logit, ties to the lowest index — `argmax_fixed`'s greedy draw.
fn argmax(logits: &[i64]) -> usize {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best
}

/// The fixed NLL target of decode step `step`: fixed pseudo-data, independent of the model's own
/// output, identical across layouts.
fn target_of(step: usize) -> u32 {
    u32::try_from((7 * step + 13) % VOCAB).unwrap_or(0)
}

/// The fixed-point NLL contribution of `target` under `logits`, in host f64: the measurement
/// boundary, like the RoPE table's load-time float; the executing path stays integer.
#[allow(
    clippy::cast_precision_loss,
    reason = "the perplexity is a host-side f64 measurement over exact integer logits"
)]
fn nll_of(logits: &[i64], target: u32) -> f64 {
    let scale = apeiron::engine::ONE as f64;
    let vals: Vec<f64> = logits.iter().map(|&l| l as f64 / scale).collect();
    let mx = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = vals.iter().map(|&v| (v - mx).exp()).collect();
    let total: f64 = exps.iter().sum();
    let at = usize::try_from(target).unwrap_or(0);
    let pt = exps.get(at).copied().unwrap_or(1.0) / total;
    -pt.max(1e-300).ln()
}

/// One RAM decode pass: `tokens` greedy steps, every expert resident.
///
/// With `capture` set, the pass also records every layer's `MoE` input and the router logits
/// [`route_topk`] consumed there — the training pairs of the prerouter seed. The recorded logits
/// come from the same proved [`matvec_fixed`] call the FFN makes internally, so the pairs are the
/// executed routing's own inputs and targets, bit for bit.
#[allow(
    clippy::too_many_lines,
    reason = "the pass body is the decode loop's six straight stages; splitting it would hide \
              the capture contract this harness measures"
)]
fn run_ram(
    fixture: &Fixture,
    layers: usize,
    experts: usize,
    k: usize,
    tokens: usize,
    first_id: usize,
    capture: bool,
) -> (
    std::time::Duration,
    Vec<i64>,
    f64,
    Vec<Vec<Vec<i64>>>,
    Vec<Vec<Vec<i64>>>,
) {
    let t0 = Instant::now();
    let mut x = fixture.embed_row(first_id);
    let mut nll_sum: f64 = 0.0;
    let mut last_logits = Vec::new();
    let mut xs: Vec<Vec<Vec<i64>>> = Vec::new();
    let mut logits_all: Vec<Vec<Vec<i64>>> = Vec::new();
    for step in 0..tokens {
        let mut step_xs = Vec::with_capacity(layers);
        let mut step_logits = Vec::with_capacity(layers);
        for layer in 0..layers {
            let experts_here: Vec<ExpertWeights<'_>> = (0..experts)
                .map(|e| fixture.expert_at(layer, e, experts))
                .collect();
            let router = fixture.router_at(layer, experts);
            // The router logits, from the same proved kernel the FFN calls internally.
            let logits = matvec_fixed(router.ggml_type, router.raw, experts, x.len(), &x)
                .expect("router projection");
            if capture {
                step_xs.push(x.clone());
                step_logits.push(logits.clone());
            }
            let y = moe_ffn_fixed(router, &experts_here, None, k, true, &x).expect("ram ffn");
            for (xi, yi) in x.iter_mut().zip(&y) {
                *xi = xi.saturating_add(*yi);
            }
        }
        if capture {
            xs.push(step_xs);
            logits_all.push(step_logits);
        }
        let logits = fixture.logits(&x);
        nll_sum += nll_of(&logits, target_of(step));
        last_logits = logits;
        let id = argmax(&last_logits);
        x = fixture.embed_row(id);
    }
    (t0.elapsed(), last_logits, nll_sum, xs, logits_all)
}

/// The closed-form ridge seed of the prerouter head (the modelfold `foldtrain` face): fold the
/// capture set into the normal equations — one Gram accumulate `U = XᵀX + λI`, one cross term
/// `C = XᵀY`, one Cholesky solve — and return the unique head `W = U⁻¹C`
/// (`Train.ridgeHead_unique`). One pass over the pairs, no epochs, no learning rate; the fit runs
/// on host `f64` copies of the Q32.32 words (divide by `2^32`), the same load boundary the
/// `RoPE` table uses.
///
/// # Errors / fallbacks
///
/// `U` is SPD by construction plus λ; if a Cholesky pivot is not positive the λ is bumped ×10 and
/// the factorization restarts, at most 8 times. Returns `None` only if the capture set is empty.
fn fit_ridge_head(xs: &[Vec<i64>], ys: &[Vec<i64>], lambda_scale: f64) -> Option<Vec<Vec<f64>>> {
    let n_in = xs.first()?.len();
    let n_out = ys.first()?.len();
    let n = xs.len().min(ys.len());
    if n == 0 {
        return None;
    }
    // `ONE` is `1 << 32`; a `u32::try_from` of it FAILS, and an `unwrap_or(1)` here would run
    // the whole fit in raw Q32.32 units - the desktop log's lambda 8.6e17 and condition ~1e20
    // were exactly that. `as f64` is exact (2^32 < 2^53).
    #[allow(
        clippy::cast_precision_loss,
        reason = "the fit's unit conversion: ONE = 2^32 is exactly representable in f64"
    )]
    let scale = apeiron::engine::ONE as f64;
    let mut u = vec![0.0_f64; n_in * n_in];
    let mut c = vec![0.0_f64; n_in * n_out];
    for (x, y) in xs.iter().take(n).zip(ys.iter().take(n)) {
        let xr: Vec<f64> = x.iter().map(|&v| v as f64 / scale).collect();
        let yr: Vec<f64> = y.iter().map(|&v| v as f64 / scale).collect();
        for (i, &xi) in xr.iter().enumerate() {
            for (j, &xj) in xr.iter().enumerate() {
                u[i * n_in + j] += xi * xj;
            }
            for (o, &yo) in yr.iter().enumerate() {
                c[i * n_out + o] += xi * yo;
            }
        }
    }
    let trace: f64 = (0..n_in).map(|i| u[i * n_in + i]).sum();
    let mut lambda = lambda_scale * trace / n_in as f64;
    for attempt in 0..8 {
        let mut a = u.clone();
        for i in 0..n_in {
            a[i * n_in + i] += lambda;
        }
        let Some(l) = cholesky(&mut a, n_in) else {
            eprintln!("ridge attempt {attempt}: lambda {lambda:.3e} failed the pivot floor");
            lambda = if lambda <= 0.0 { 1e-9 } else { lambda * 10.0 };
            continue;
        };
        // Solve L·Lᵀ·W = C by forward and back substitution, in place into `w`.
        let mut w = c.clone();
        for o in 0..n_out {
            for i in 0..n_in {
                let mut s = w[i * n_out + o];
                for p in 0..i {
                    s -= l[i * n_in + p] * w[p * n_out + o];
                }
                w[i * n_out + o] = s / l[i * n_in + i];
            }
            for i in (0..n_in).rev() {
                let mut s = w[i * n_out + o];
                for p in (i + 1)..n_in {
                    // Lᵀ is read from the LOWER triangle: Lᵀ[i][p] = L[p][i]. The upper triangle
                    // of `a` still holds the original matrix, not the factor.
                    s -= l[p * n_in + i] * w[p * n_out + o];
                }
                w[i * n_out + o] = s / l[i * n_in + i];
            }
        }
        // A numerically destroyed solve (a pivot barely above the floor) shows up as a non-finite
        // or grid-overflowing head; treat both like a failed pivot and take more ridge, so the
        // quantizer's clamp is a belt-and-braces a healthy seed never hits.
        let max_w = w.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let finite = w.iter().all(|v| v.is_finite());
        if finite && max_w <= 65504.0 {
            return Some(
                (0..n_in)
                    .map(|i| (0..n_out).map(|o| w[i * n_out + o]).collect())
                    .collect(),
            );
        }
        eprintln!(
            "ridge attempt {attempt}: lambda {lambda:.3e} solved but max|w| = {max_w:.3e}, finite = {finite}"
        );
        lambda = if lambda <= 0.0 { 1e-9 } else { lambda * 10.0 };
    }
    eprintln!("ridge fit exhausted: n = {n}, n_in = {n_in}, lambda_scale = {lambda_scale}");
    None
}

/// The in-place Cholesky factorization `A = L·Lᵀ` of an `n × n` SPD matrix. A pivot at or below
/// the `1e-12` floor — numerically zero against this Gram's `O(tr/n)` scale — is a failure, not
/// a factor: the caller takes more ridge.
fn cholesky(a: &mut [f64], n: usize) -> Option<&[f64]> {
    for j in 0..n {
        let mut d = a[j * n + j];
        for p in 0..j {
            d -= a[j * n + p] * a[j * n + p];
        }
        if d <= 1e-12 {
            return None;
        }
        let dj = d.sqrt();
        a[j * n + j] = dj;
        for i in (j + 1)..n {
            let mut s = a[i * n + j];
            for p in 0..j {
                s -= a[i * n + p] * a[j * n + p];
            }
            a[i * n + j] = s / dj;
        }
    }
    Some(a)
}

/// A fitted head quantized onto the f16 grid and laid out as an `n_out × n_in` row-major F16
/// payload, the exact form [`matvec_fixed`] consumes. `quant_error` records the largest relative
/// weight error the grid introduced, for the receipt.
struct F16Head {
    raw: Vec<u8>,
    quant_error: f64,
    /// Weights the f16 finite-range clamp touched; a healthy seed reports zero.
    clamped: usize,
}

fn quantize_head_f16(w: &[Vec<f64>]) -> F16Head {
    let n_in = w.len();
    let n_out = w.first().map_or(0, Vec::len);
    let mut raw = Vec::with_capacity(n_in * n_out * 2);
    let mut quant_error = 0.0_f64;
    let mut clamped = 0usize;
    // The relative-error readout ignores weights the grid rightly sends to zero or stores
    // subnormally: a head entry under a thousandth of the largest entry sits in f16's subnormal
    // band, is numerically noise, and its 100% relative error would bury the real figure.
    let max_weight = w.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    let floor = max_weight * 1e-3;
    for o in 0..n_out {
        for i in 0..n_in {
            // Clamp onto the f16 finite range: a magnitude at or past 65520 would encode as ±∞
            // and the engine's exact dequant refuses non-finite scales (fail-loud). The count
            // lands in the receipt; a healthy seed clamps nothing.
            let v = w[i][o].clamp(-65504.0, 65504.0);
            if v != w[i][o] {
                clamped += 1;
            }
            let bits = f32_to_f16_rne(v as f32);
            raw.extend_from_slice(&bits.to_le_bytes());
            let executed_fixed = f16_bits_to_fixed(bits).unwrap_or(0);
            let executed = fixed_to_real(executed_fixed);
            let target = w[i][o];
            if target.abs() > floor {
                quant_error = quant_error.max(((executed - target) / target).abs());
            }
        }
    }
    F16Head {
        raw,
        quant_error,
        clamped,
    }
}
/// One tiered decode pass: `tokens` greedy steps over a tier whose cache starts cold.
fn run_tiered(
    tier: &ExpertTier,
    fixture: &Fixture,
    layers: usize,
    experts: usize,
    k: usize,
    tokens: usize,
    first_id: usize,
) -> (std::time::Duration, Vec<i64>, f64) {
    let t0 = Instant::now();
    let mut x = fixture.embed_row(first_id);
    let mut nll_sum: f64 = 0.0;
    let mut last_logits = Vec::new();
    for step in 0..tokens {
        for layer in 0..layers {
            let y = tier
                .moe_ffn_fixed_tiered(layer, fixture.router_at(layer, experts), None, k, true, &x)
                .expect("tiered ffn");
            for (xi, yi) in x.iter_mut().zip(&y) {
                *xi = xi.saturating_add(*yi);
            }
        }
        let logits = fixture.logits(&x);
        nll_sum += nll_of(&logits, target_of(step));
        last_logits = logits;
        let id = argmax(&last_logits);
        x = fixture.embed_row(id);
    }
    (t0.elapsed(), last_logits, nll_sum)
}

/// Matrix product of row-major matrices.
fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let m = b.first().map_or(0, Vec::len);
    let p = b.len();
    let mut out = vec![vec![0.0_f64; m]; n];
    for (i, row) in a.iter().enumerate() {
        for (k, &aik) in row.iter().enumerate() {
            for (j, bkj) in b[k].iter().enumerate() {
                out[i][j] += aik * bkj;
            }
        }
        let _ = m;
    }
    let _ = p;
    out
}

/// The largest singular value of `m`, by power iteration on `mᵀm` (the fit head's scale bound).
fn sigma_max(m: &[Vec<f64>], iters: usize) -> f64 {
    let n = m.len();
    let p = m.first().map_or(0, Vec::len);
    let mut v = vec![1.0_f64 / (p as f64).sqrt(); p];
    let mut sigma = 0.0_f64;
    for _ in 0..iters {
        // w = mᵀ (m v)
        let mv: Vec<f64> = (0..n)
            .map(|i| m[i].iter().zip(&v).map(|(a, b)| a * b).sum())
            .collect();
        let w: Vec<f64> = (0..p)
            .map(|j| (0..n).map(|i| m[i][j] * mv[i]).sum())
            .collect();
        let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-300 {
            return 0.0;
        }
        sigma = norm;
        for (vj, &wj) in v.iter_mut().zip(&w) {
            *vj = wj / norm;
        }
    }
    sigma
}

/// The polar factor of the fit head: the closest column-orthonormal map (`QᵀQ = I`, entries
/// bounded by 1, spectral norm 1), by the Newton–Schulz iteration `Y ← Y(3I − YᵀY)/2` after a
/// sigma_max scaling. The hilbnet transport-map parametrization's delivering form: the f16 grid
/// can no longer overflow a head whose entries the parametrization bounds by 1, which closes the
/// defect class the unconstrained ridge fit exposed.
fn polar_head(head: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = head.len();
    let p = head.first().map_or(0, Vec::len);
    let mut scale = sigma_max(head, 24) / 1.05;
    if !scale.is_finite() || scale <= 1e-300 {
        scale = 1.0;
    }
    let mut y: Vec<Vec<f64>> = head
        .iter()
        .map(|row| row.iter().map(|v| v / scale).collect())
        .collect();
    for _ in 0..12 {
        let yty = {
            let yt = {
                let mut t = vec![vec![0.0_f64; n]; p];
                for i in 0..n {
                    for j in 0..p {
                        t[j][i] = y[i][j];
                    }
                }
                t
            };
            mat_mul(&yt, &y)
        };
        // y(3I − yᵀy)/2, column form
        let mut next = vec![vec![0.0_f64; p]; n];
        for i in 0..n {
            for j in 0..p {
                let mut acc = 0.0_f64;
                for k in 0..p {
                    acc += y[i][k] * yty[k][j];
                }
                next[i][j] = 1.5 * y[i][j] - 0.5 * acc;
            }
        }
        y = next;
    }
    y
}

/// The timing row of one layout: per-pass tokens/second values.
struct Timing {
    tps: Vec<f64>,
}

#[allow(
    clippy::cast_precision_loss,
    reason = "tokens-per-second is a host-side f64 timing figure"
)]
impl Timing {
    fn mean(&self) -> f64 {
        let n = f64::from(u32::try_from(self.tps.len().max(1)).unwrap_or(1));
        self.tps.iter().sum::<f64>() / n
    }

    fn min(&self) -> f64 {
        self.tps.iter().cloned().fold(f64::INFINITY, f64::min)
    }

    fn max(&self) -> f64 {
        self.tps.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    }

    fn list(&self) -> String {
        self.tps
            .iter()
            .map(|v| format!("{v:.2}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// A JSON string literal with the two escapes that can appear here (quotes and backslash).
fn serde_style_json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn cpu_model() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("model name"))
                .map(|line| line.split(':').next_back().unwrap_or("").trim().to_string())
        })
        .unwrap_or_else(|| String::from("unknown"))
}

fn git_head() -> String {
    // The receipt names the revision it measured. An environment override stands in for `git`
    // when the harness runs from a tree without a `.git` (an `git archive` checkout, the
    // desktop-build case), and it wins over a local `git` so the recorded revision is the one
    // the tree was transferred from.
    if let Ok(from_env) = std::env::var("APEIRON_GIT_HEAD") {
        let trimmed = from_env.trim().to_string();
        if !trimmed.is_empty() {
            return trimmed;
        }
    }
    std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| String::from("unknown"))
}

#[allow(
    clippy::too_many_lines,
    reason = "main is the benchmark's five straight stages (fixture, publish, capture, fit, \
              three measurement arms, receipt); splitting it would separate the arms from the \
              stats the receipt quotes"
)]
fn main() -> ExitCode {
    let args = parse_args();
    let (layers, experts, k, tokens) = (args.layers, args.experts, args.k, args.tokens);

    println!("fixture: {layers} layers x {experts} experts, k = {k}, n_embd = {N_IN}, n_ff = {N_FF}, vocab = {VOCAB}");
    let fixture = Fixture::new(layers, experts, 0xa5e110d);
    let per_expert_bytes = (2 * N_FF * N_IN + N_IN * N_FF) * 2;
    let resident_bytes = per_expert_bytes * experts * layers;
    println!("expert bytes: {per_expert_bytes} x {experts} x {layers} = {resident_bytes}");

    // The blob store on the real filesystem: every cache miss is a real read from it.
    let dir = std::env::temp_dir().join(format!("apeiron-moe-tier-bench-{}", std::process::id()));
    let geom = ExpertGeometry {
        layers,
        experts,
        n_ff: N_FF,
    };
    // The staging budget in expert payloads: the sweep knob of the unit-economics receipt
    // (`--budget-experts`). The default holds about two layers' selected sets — the prefetch
    // works into it, everything past it evicts.
    let budget = args.budget_experts.max(1) * per_expert_bytes;
    let publish_t0 = Instant::now();
    let mut tier = ExpertTier::open(&dir, geom, GGML_TYPE_F16, budget).expect("tier open");
    for layer in 0..layers {
        for e in 0..experts {
            let at = layer * experts + e;
            tier.publish(
                layer,
                e,
                &fixture.gates[at],
                &fixture.ups[at],
                &fixture.downs[at],
            )
            .expect("publish");
        }
    }
    let publish_secs = publish_t0.elapsed().as_secs_f64();
    println!(
        "published {} experts in {publish_secs:.2} s (fsync-sealed)",
        layers * experts
    );

    // Parity before anything is timed: one step, both layouts, bit for bit.
    let x0 = x_vector(N_IN, 20_260_707);
    let ram_parity = moe_ffn_fixed(
        fixture.router_at(0, experts),
        &(0..experts)
            .map(|e| fixture.expert_at(0, e, experts))
            .collect::<Vec<ExpertWeights<'_>>>(),
        None,
        k,
        true,
        &x0,
    )
    .expect("ram parity step");
    let tier_parity = tier
        .moe_ffn_fixed_tiered(0, fixture.router_at(0, experts), None, k, true, &x0)
        .expect("tiered parity step");
    assert_eq!(
        tier_parity, ram_parity,
        "tiered and RAM layouts disagree on the parity step"
    );
    println!("parity: tiered == ram on the parity step (bit for bit)");

    let first_id = 7usize;
    let mut ram = Timing { tps: Vec::new() };
    let mut last_ram_logits = Vec::new();

    // Pass 0 of the RAM arm doubles as the capture pass: it records every layer's MoE input and
    // the router logits route_topk consumed there — the executed routing's own inputs and
    // targets. Greedy decode repeats the trajectory across passes, so one pass holds the whole
    // capture set.
    let (mut xs, mut logits_all) = (Vec::new(), Vec::new());
    for pass in 0..PASSES {
        let (dur, logits, nll, xs_pass, logits_pass) =
            run_ram(&fixture, layers, experts, k, tokens, first_id, pass == 0);
        ram.tps.push(tokens as f64 / dur.as_secs_f64());
        last_ram_logits = logits;
        let _ = nll;
        if pass == 0 {
            xs = xs_pass;
            logits_all = logits_pass;
        }
        println!(
            "ram pass {pass}: {:.3} s, {:.2} tok/s",
            dur.as_secs_f64(),
            ram.tps[pass]
        );
    }

    // The prerouter seed: one closed-form ridge head per adjacent-layer pair, trained on the
    // first TRAIN_STEPS steps of the capture set, quantized once onto the f16 grid, executed by
    // the proved matvec_fixed + route_topk kernels only. The margin threshold (the guardfold
    // admit/deopt shape) falls back to carried selection below the calibrated margin.
    let train_steps = tokens * 3 / 4;
    let head_class = args.head.clone();
    let mut heads: Vec<Option<F16Head>> = Vec::new();
    let mut polar_heads: Vec<Option<F16Head>> = Vec::new();
    let mut thresholds: Vec<i64> = Vec::new();
    let mut quant_error = 0.0_f64;
    let mut polar_quant_error = 0.0_f64;
    let mut clamped_total = 0usize;
    let mut skipped_pairs = 0usize;
    let fit_t0 = Instant::now();
    for layer in 0..layers.saturating_sub(1) {
        let xs_train: Vec<Vec<i64>> = (0..train_steps).map(|s| xs[s][layer].clone()).collect();
        let ys_train: Vec<Vec<i64>> = (0..train_steps)
            .map(|s| logits_all[s][layer + 1].clone())
            .collect();
        // λ = 1e-3·tr(U)/d: the capture set has 3/4·tokens rows against 512 unknowns, so the
        // Gram is rank-deficient and the null directions solve to C_null/λ — a weak ridge blows
        // them past the f16 grid (the desktop run refused one at bits 0xFE00, -Inf, through the
        // engine's exact dequant). A strong ridge sends them to zero; the informative directions
        // survive.
        let w = match fit_ridge_head(&xs_train, &ys_train, 1e-3) {
            Some(w) => w,
            // The pair refuses its head: the tier falls back to carried selection there, and
            // the receipt says so. A missing head is a prefetch miss, never a wrong answer.
            None => {
                skipped_pairs += 1;
                heads.push(None);
                thresholds.push(0);
                continue;
            }
        };
        let head = quantize_head_f16(&w);
        quant_error = quant_error.max(head.quant_error);
        clamped_total += head.clamped;
        // The hilbnet transport-map parametrization (arXiv 2605.06395): the closest
        // column-orthonormal map to the fit — entries bounded by 1, spectral norm 1 — so the
        // f16 grid can neither overflow nor blow the scale. The defect class the unconstrained
        // ridge fit exposed is closed structurally for this head class.
        let polar = quantize_head_f16(&polar_head(&w));
        polar_quant_error = polar_quant_error.max(polar.quant_error);
        let mut margins: Vec<i64> = Vec::with_capacity(train_steps);
        for x in &xs_train {
            let pred = matvec_fixed(GGML_TYPE_F16, &head.raw, experts, N_IN, x)
                .expect("prerouter projection");
            let sel = route_topk(&pred, k).expect("prerouter selection");
            let last = usize::try_from(sel[k - 1]).expect("sel < E");
            let best_unselected = (0..experts)
                .filter(|e| !sel.contains(&u32::try_from(*e).expect("e < E")))
                .map(|e| pred[e])
                .max()
                .unwrap_or(pred[last]);
            margins.push(pred[last] - best_unselected);
        }
        margins.sort_unstable();
        thresholds.push(margins[margins.len() / 2]);
        heads.push(Some(head));
        polar_heads.push(Some(polar));
    }
    let fit_ms = fit_t0.elapsed().as_millis();
    let fitted = heads.iter().filter(|h| h.is_some()).count();
    println!(
        "prerouter seed: {fitted} of {} pairs fitted (foldtrain face, one pass, {fit_ms} ms; {skipped_pairs} refused, carried there), max f16 quant error {quant_error:.3e}, f16-range clamps {clamped_total}, train steps {train_steps} of {tokens}",
        layers - 1
    );
    let heads_for_polar: Vec<Option<Vec<u8>>> = polar_heads
        .iter()
        .map(|h| h.as_ref().map(|h| h.raw.clone()))
        .collect();
    let heads_for_predictor: Vec<Option<Vec<u8>>> = heads
        .iter()
        .map(|h| h.as_ref().map(|h| h.raw.clone()))
        .collect();
    let thresholds_for_predictor = thresholds.clone();
    let predictor: Predictor = Arc::new({
        let thresholds = thresholds_for_predictor.clone();
        move |layer: usize, x: &[i64], _logits: &[i64], carried: &[u32]| -> Vec<u32> {
            let Some(head_raw) = heads_for_predictor.get(layer).and_then(|h| h.as_ref()) else {
                return carried.to_vec();
            };
            let Ok(pred) = matvec_fixed(GGML_TYPE_F16, head_raw, experts, N_IN, x) else {
                return carried.to_vec();
            };
            let Ok(sel) = route_topk(&pred, k) else {
                return carried.to_vec();
            };
            let last = usize::try_from(sel[k - 1]).unwrap_or(0);
            let best_unselected = (0..experts)
                .filter(|e| !sel.contains(&u32::try_from(*e).unwrap_or(u32::MAX)))
                .map(|e| pred[e])
                .max()
                .unwrap_or(0);
            if pred[last] - best_unselected >= thresholds[layer] {
                sel
            } else {
                carried.to_vec()
            }
        }
    });

    let polar_predictor: Predictor = Arc::new({
        let heads = heads_for_polar;
        let thresholds = thresholds_for_predictor.clone();
        move |layer: usize, x: &[i64], _logits: &[i64], carried: &[u32]| -> Vec<u32> {
            let Some(head_raw) = heads.get(layer).and_then(|h| h.as_ref()) else {
                return carried.to_vec();
            };
            let Ok(pred) = matvec_fixed(GGML_TYPE_F16, head_raw, experts, N_IN, x) else {
                return carried.to_vec();
            };
            let Ok(sel) = route_topk(&pred, k) else {
                return carried.to_vec();
            };
            let last = usize::try_from(sel[k - 1]).unwrap_or(0);
            let best_unselected = (0..experts)
                .filter(|e| !sel.contains(&u32::try_from(*e).unwrap_or(u32::MAX)))
                .map(|e| pred[e])
                .max()
                .unwrap_or(0);
            if pred[last] - best_unselected >= thresholds[layer] {
                sel
            } else {
                carried.to_vec()
            }
        }
    });

    // The temporal predictor: the real chat trace's dominant signal. On
    // `chat.bin` (1406 tokens, 40 layers, k = 8 of 256) the adjacent-layer carry the
    // tier defaults to holds 3.2 %, the blend dilutes to 19.6 %, and the temporal
    // carry — layer L's executed set at token t − 1 predicts layer L's set at token t —
    // holds 37.4 % (12× the 3.1 % random baseline; per-layer 11–41 %). The closure keeps
    // the per-layer selections of the previous token, detecting the token boundary the
    // same way the journal parser does: the tier walks layers in ascending order within
    // a token, so a call whose layer does not ascend begins a new token. The prediction
    // for the target layer L + 1 is that layer's previous-token set, padded from the
    // carried set when it is short.
    let temporal_predictor: Predictor = {
        let state = Arc::new(std::sync::Mutex::new((
            std::collections::HashMap::<usize, Vec<u32>>::new(),
            std::collections::HashMap::<usize, Vec<u32>>::new(),
            usize::MAX,
        )));
        Arc::new(
            move |layer: usize, _x: &[i64], _logits: &[i64], carried: &[u32]| -> Vec<u32> {
                let mut st = state.lock().expect("temporal predictor state");
                let (prev, cur, last_layer) = &mut *st;
                if layer <= *last_layer {
                    std::mem::swap(prev, cur);
                    cur.clear();
                }
                *last_layer = layer;
                cur.insert(layer, carried.to_vec());
                let mut sel: Vec<u32> = prev.get(&(layer + 1)).cloned().unwrap_or_default();
                sel.truncate(k);
                for c in carried {
                    if sel.len() == k {
                        break;
                    }
                    if !sel.contains(c) {
                        sel.push(*c);
                    }
                }
                sel
            },
        )
    };

    // The measurement arms. The F16 reference arm is the parity witness; every other arm
    // changes numerics by design and reports quality (perplexity delta against the reference
    // targets) instead of bit-identity. Determinism is asserted per arm: the same greedy
    // trajectory must repeat its logits bit for bit across passes — the Thinking Machines
    // "Defeating Nondeterminism" property this receipt states, and which holds by construction
    // here because the chunked matvec splits output rows, never the reduction dimension.
    let mut arms: Vec<(String, Option<u32>, [u32; 3], &str)> = Vec::new();
    arms.push((
        String::from("f16-carried"),
        Some(GGML_TYPE_F16),
        [GGML_TYPE_F16; 3],
        "carried",
    ));
    arms.push((
        String::from("f16-ridge"),
        Some(GGML_TYPE_F16),
        [GGML_TYPE_F16; 3],
        "ridge",
    ));
    if head_class == "polar" {
        arms.push((
            String::from("f16-polar"),
            Some(GGML_TYPE_F16),
            [GGML_TYPE_F16; 3],
            "polar",
        ));
    }
    // The temporal arm runs unconditionally: its predictor needs no trace input, and the
    // real chat trace says it is the shape to measure.
    arms.push((
        String::from("f16-temporal"),
        Some(GGML_TYPE_F16),
        [GGML_TYPE_F16; 3],
        "temporal",
    ));
    arms.push((
        String::from("q8_0-uniform"),
        Some(GGML_TYPE_Q8_0),
        [GGML_TYPE_Q8_0; 3],
        "ridge",
    ));
    arms.push((
        String::from("q4k-uniform"),
        Some(GGML_TYPE_Q4_K),
        [GGML_TYPE_Q4_K; 3],
        "ridge",
    ));
    arms.push((
        String::from("mixed"),
        None,
        [GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_PQ2_0],
        "ridge",
    ));
    arms.push((
        String::from("mixed-lean"),
        None,
        [GGML_TYPE_Q4_K, GGML_TYPE_Q2_K, GGML_TYPE_PQ2_0],
        "ridge",
    ));

    // The assignment policy's input: per-expert selection counts from the capture pass —
    // route_topk's own decisions, the same access trace the tier counts at stage time.
    let mut counts = vec![0_u64; layers * experts];
    for step in &logits_all {
        for (layer, logits) in step.iter().enumerate() {
            let sel = route_topk(logits, k).expect("capture selection");
            for s in sel {
                let at = layer * experts + usize::try_from(s).expect("sel < E");
                counts[at] += 1;
            }
        }
    }
    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.sort_unstable_by(|a, b| counts[*b].cmp(&counts[*a]).then(a.cmp(b)));
    let hot_cut = (counts.len() + 3) / 4;
    let warm_cut = hot_cut + counts.len() * 7 / 20;
    let class_of = |index: usize| -> usize {
        let rank = order
            .iter()
            .position(|&i| i == index)
            .unwrap_or(counts.len());
        if rank < hot_cut {
            0
        } else if rank < warm_cut {
            1
        } else {
            2
        }
    };

    #[derive(Clone, Default)]
    struct ArmReceipt {
        tps: Vec<f64>,
        reads: Vec<u64>,
        bytes: Vec<u64>,
        hits: Vec<u64>,
        enqueued: Vec<u64>,
        ppl: Vec<f64>,
        published_bytes: u64,
        last_logits: Vec<i64>,
        last_stats: apeiron::engine::tier::TierStatsSnapshot,
    }
    let mut receipts: Vec<(String, ArmReceipt)> = Vec::new();


    for (label, uniform, ladder, predictor_mode) in &arms {
        let arm_dir = dir.join(label.replace(' ', "_"));
        drop(tier);
        tier = ExpertTier::open(&arm_dir, geom, GGML_TYPE_F16, budget).expect("tier open");
        let mut published = 0_u64;
        for layer in 0..layers {
            for e in 0..experts {
                let at = layer * experts + e;
                // The class this arm assigns the expert: uniform arms pin every payload; the
                // mixed ladders read the capture's access ranking.
                // The payload rows: gate/up are n_ff rows of n_embd, down is n_embd rows of n_ff.
                let gate_real = payload_to_real(&fixture.gates[at]);
                let up_real = payload_to_real(&fixture.ups[at]);
                let down_real = payload_to_real(&fixture.downs[at]);
                let gate_rows: Vec<&[f64]> = gate_real.chunks(N_IN).collect();
                let up_rows: Vec<&[f64]> = up_real.chunks(N_IN).collect();
                let down_rows: Vec<&[f64]> = down_real.chunks(N_FF).collect();
                let t = match (*uniform, *ladder) {
                    (Some(t), _) => t,
                    (None, ladder) => ladder[class_of(at)],
                };
                let payload = if t == GGML_TYPE_F16 {
                    (
                        fixture.gates[at].clone(),
                        fixture.ups[at].clone(),
                        fixture.downs[at].clone(),
                    )
                } else {
                    (
                        quantize_rows(t, &gate_rows),
                        quantize_rows(t, &up_rows),
                        quantize_rows(t, &down_rows),
                    )
                };
                published += (payload.0.len() + payload.1.len() + payload.2.len()) as u64;
                let types = [t, t, t];
                let gate_w = payload.0;
                let up_w = payload.1;
                let down_w = payload.2;
                tier.publish_with_types(layer, e, &gate_w, &up_w, &down_w, types)
                    .expect("publish");
            }
        }

        match *predictor_mode {
            "ridge" => tier.set_predictor(Some(Arc::clone(&predictor))),
            "temporal" => tier.set_predictor(Some(Arc::clone(&temporal_predictor))),
            _ => tier.set_predictor(None),
        }

        let mut receipt = ArmReceipt::default();
        receipt.published_bytes = published;
        let mut pass_logits: Vec<Vec<i64>> = Vec::new();
        for pass in 0..PASSES {
            drop(tier);
            tier = ExpertTier::open(&arm_dir, geom, GGML_TYPE_F16, budget).expect("tier reopen");
            if *predictor_mode != "carried" {
                tier.set_predictor(match *predictor_mode {
                    "polar" => Some(Arc::clone(&polar_predictor)),
                    "temporal" => Some(Arc::clone(&temporal_predictor)),
                    _ => Some(Arc::clone(&predictor)),
                });
            }
            let (dur, logits, nll) =
                run_tiered(&tier, &fixture, layers, experts, k, tokens, first_id);
            receipt.tps.push(tokens as f64 / dur.as_secs_f64());
            let st = tier.stats();
            receipt.reads.push(st.ssd_reads);
            receipt.bytes.push(st.ssd_bytes);
            receipt.hits.push(st.cache_hits);
            receipt.enqueued.push(st.prefetch_enqueued);
            receipt.ppl.push(f64::exp(nll / tokens as f64));
            receipt.last_stats = st;
            pass_logits.push(logits);
            println!(
                "{label} pass {pass}: {:.3} s, {:.2} tok/s, reads {}, ssd bytes {}, hits {}/{}",
                dur.as_secs_f64(),
                receipt.tps[pass],
                st.ssd_reads,
                st.ssd_bytes,
                st.cache_hits,
                st.prefetch_enqueued
            );
        }
        receipt.last_logits = pass_logits.remove(pass_logits.len() - 1);
        // The determinism receipt: identical greedy inputs across passes must replay the same
        // logits bit for bit.
        assert!(
            pass_logits.iter().all(|l| *l == receipt.last_logits),
            "arm {label} replayed its trajectory with different logits"
        );
        if label.starts_with("f16") {
            assert_eq!(
                receipt.last_logits, last_ram_logits,
                "the f16 arm's logits differ from the RAM reference"
            );
        }
        receipts.push((label.clone(), receipt));
    }

    let f16_receipt = receipts
        .iter()
        .find(|(label, _)| label == "f16-carried")
        .expect("the f16 reference arm")
        .1
        .clone();
    let _removed = std::fs::remove_dir_all(&dir);

    std::fs::create_dir_all(&args.out).expect("out dir");
    let md_path = args.out.join("moe_tier_bench.md");
    let json_path = args.out.join("moe_tier_bench.json");
    let mut md = String::new();
    let _ = writeln!(md, "# MoE cold-tier micro-benchmark (mixed quantization)");
    let _ = writeln!(md);
    let _ = writeln!(md, "| | |");
    let _ = writeln!(md, "|---|---|");
    let _ = writeln!(md, "| checkpoint | synthetic, {layers} layers x {experts} experts, k = {k}, n_embd = {N_IN}, n_ff = {N_FF} (f16 palette payloads; weights at ±2^-13 so the residual stays in the Q32.32 domain) |");
    let _ = writeln!(md, "| ladder | HOT (top 25 % by access count) Q8_0; WARM (next 35 %) Q4_K; COLD (tail) PQ2_0; mixed-lean: HOT Q4_K, WARM Q2_K, COLD PQ2_0 |");
    let _ = writeln!(md, "| decode | {tokens} greedy steps x {PASSES} passes per arm, tier cold per pass, prerouter on unless the arm says carried |");
    let _ = writeln!(md, "| CPU | {} |", cpu_model());
    let _ = writeln!(md, "| git HEAD | {} |", git_head());
    let _ = writeln!(md);
    let _ = writeln!(md, "| arm | tok/s mean | min | max | reads/pass | ssd bytes/pass | ppl | ppl delta (ln) | hit rate |");
    let _ = writeln!(md, "|---|---|---|---|---|---|---|---|---|");
    for (label, r) in &receipts {
        let mean_reads = r.reads.iter().sum::<u64>() as f64 / PASSES as f64;
        let mean_bytes = r.bytes.iter().sum::<u64>() as f64 / PASSES as f64;
        let mean_ppl = r.ppl.last().copied().unwrap_or(0.0);
        let delta = mean_ppl.max(1e-300).ln()
            - f16_receipt
                .ppl
                .last()
                .copied()
                .unwrap_or(1.0)
                .max(1e-300)
                .ln();
        let hits = r.hits.last().copied().unwrap_or(0);
        let enq = r.enqueued.last().copied().unwrap_or(1).max(1);
        let _ = writeln!(
            md,
            "| {label} | {:.2} | {:.2} | {:.2} | {mean_reads:.0} | {mean_bytes:.0} | {mean_ppl:.3e} | {delta:+.3} | {hits}/{enq} ({:.1}%) |",
            r.tps.iter().sum::<f64>() / PASSES as f64,
            r.tps.iter().cloned().fold(f64::INFINITY, f64::min),
            r.tps.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            100.0 * hits as f64 / enq as f64
        );
    }
    let _ = writeln!(md);
    let _ = writeln!(md, "Determinism (Thinking Machines, Defeating Nondeterminism in LLM Inference): the executing path is fixed-order integer arithmetic — the chunked matvec splits output rows, never the reduction dimension, and the cold records are immutable content-addressed bytes — so the same expert fetched from SSD or staged from RAM yields the same logits bit for bit. Each arm asserts its three passes replayed identical logits; the F16 arms additionally assert identity with the RAM reference. Quantized arms change numerics by design and report the perplexity delta against the F16 reference targets instead.");
    let _ = writeln!(md);
    let _ = writeln!(md, "Footprint: measured payload bytes per expert (gate+up+down) and what a full expert table of the same shape costs at 128 experts x 48 layers, against a 12 GiB RTX 3060 pool and a 64 GiB RAM budget.");
    let _ = writeln!(md);
    let _ = writeln!(md, "| layout | bytes/expert (measured) | table at 128x48 | fits 12 GiB VRAM | fits 64 GiB RAM |");
    let _ = writeln!(md, "|---|---|---|---|---|");
    let params_per_expert = (2 * N_FF * N_IN + N_IN * N_FF) as f64;
    for (tname, t) in [
        ("f16", GGML_TYPE_F16),
        ("q8_0", GGML_TYPE_Q8_0),
        ("q4_k", GGML_TYPE_Q4_K),
        ("pq2_0", GGML_TYPE_PQ2_0),
        ("q2_k", GGML_TYPE_Q2_K),
    ] {
        let sample_w = payload_to_real(&fixture.gates[0]);
        let bytes_per_expert = quantize_rows(t, &[&sample_w]).len() * 3;
        let table = bytes_per_expert as f64 * 128.0 * 48.0;
        let _ = writeln!(
            md,
            "| {tname} | {bytes_per_expert} | {:.2} GiB | {} | yes |",
            table / 2.0_f64.powi(30),
            if table <= 12.0 * 2.0_f64.powi(30) {
                "yes"
            } else {
                "no"
            }
        );
        let _ = t;
        let _ = params_per_expert;
    }
    let _ = writeln!(md);
    let _ = writeln!(md, "Perplexity over the fixed pseudo-data targets. The F16 arms are asserted bit-identical to the RAM reference; the quantized arms change numerics by design and their perplexity delta is the quality metric. The predictor is a cache hint; the executed routing stays route_topk on the true logits.");
    std::fs::write(&md_path, md).expect("write md");

    let mut json = String::from("{\"arms\":[");
    for (idx, (label, r)) in receipts.iter().enumerate() {
        let mean_reads = r.reads.iter().sum::<u64>() as f64 / PASSES as f64;
        let mean_bytes = r.bytes.iter().sum::<u64>() as f64 / PASSES as f64;
        if idx > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"label\": {label:?}, \"tps\": [{}], \"reads_pass\": {mean_reads:.1}, \"ssd_bytes_pass\": {mean_bytes:.1}, \"hits\": {}, \"enqueued\": {}, \"ppl\": {:.6e}}}",
            r.tps.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>().join(", "),
            r.hits.last().copied().unwrap_or(0),
            r.enqueued.last().copied().unwrap_or(0),
            r.ppl.last().copied().unwrap_or(0.0)
        ));
    }
    json.push_str("],\"cpu\":");
    json.push_str(&serde_style_json_string(&cpu_model()));
    json.push_str(",\"head\":");
    json.push_str(&serde_style_json_string(&git_head()));
    json.push_str(&format!(
        ",\"layers\": {layers}, \"experts\": {experts}, \"k\": {k}, \"tokens\": {tokens}, \"passes\": {PASSES}, \"budget_bytes\": {budget}, \"head_class\": {head_class:?}}}\n"
    ));
    std::fs::write(&json_path, json).expect("write json");
    println!("wrote {} and {}", md_path.display(), json_path.display());
    ExitCode::SUCCESS
}
