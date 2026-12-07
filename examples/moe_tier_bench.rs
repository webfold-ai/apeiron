//! The MoE cold-tier micro-benchmark: the static-RAM split against the tiered layout on a small
//! synthetic MoE checkpoint, written as a JSON receipt and a Markdown summary under `bench/moe-tier/`.
//!
//! Run:
//! `cargo run --release --locked --features iotadb --example moe_tier_bench --
//!  [--tokens 64] [--layers 4] [--experts 32] [--k 2] [--out bench/moe-tier]`
//! (iotadb's tree needs rustc >= 1.94; run the feature build on a current toolchain.)
//!
//! # Protocol
//!
//! 1. A deterministic synthetic checkpoint (Knuth-LCG f16 palette payloads: activations from the
//!    `moe.rs` test palette, weights from a `±2^-13` palette so the routed FFN's per-layer gain
//!    stays inside the Q32.32 domain): `L` layers of `E` experts,
//!    top-`k`, `n_embd = 512`, `n_ff = 1024`, plus embedding and LM-head tables. About 3 MiB per
//!    expert, 384 MiB over the whole table by default.
//! 2. Layout `ram`: every expert resident, [`moe_ffn_fixed`](apeiron::engine::ops::moe::moe_ffn_fixed)
//!    per layer. Layout `tiered`: the same payloads published once to an iotadb blob store on the
//!    real filesystem, served by [`ExpertTier`](apeiron::engine::ExpertTier) with a staging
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
use apeiron::engine::tier::Predictor;
use apeiron::engine::ExpertTier;
use apeiron::engine::{matvec_fixed, moe_ffn_fixed, route_topk, ExpertWeights, ProjWeights};
use apeiron::format::packing::f16_bits_to_fixed;
use apeiron::format::quant::GGML_TYPE_F16;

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
    out: PathBuf,
}

fn parse_args() -> Args {
    let mut args = Args {
        tokens: 64,
        layers: 4,
        experts: 32,
        k: 2,
        budget_experts: 4,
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

/// Round-to-nearest-even `f32` → `f16` bits, the one quantization step of the seed: the fit's
/// `f64` weights are rounded once onto the f16 grid, and the engine's exact
/// [`f16_bits_to_fixed`] decode is what executes. Finite inputs only; magnitudes at or past the
/// f16 overflow threshold saturate to ±`∞` (the seed's weights are router-scale and never do).
fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) as u16) & 0x8000;
    let a = bits & 0x7fff_ffff;
    if a >= 0x7f80_0000 {
        // `Inf` and `NaN`: keep the class, zero the payload bias.
        return sign | 0x7c00 | u16::from(a > 0x7f80_0000) * 0x0200;
    }
    let exp = ((a >> 23) & 0xff) as i32 - 127 + 15;
    let mant = a & 0x007f_ffff;
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // underflows the subnormal range: rounds to zero
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - exp) as u32;
        let mut half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let half_bit = 1 << (shift - 1);
        if rem > half_bit || (rem == half_bit && (half & 1) == 1) {
            half += 1;
        }
        return sign | (half as u16);
    }
    let mut half = ((exp as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
        half += 1;
    }
    sign | (half as u16)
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

/// A Q32.32 word as a host-side real number, the fit's own unit.
#[allow(
    clippy::cast_precision_loss,
    reason = "the ridge fit and its quantization-error readout are host-side f64 arithmetic \
              over exact integer words; the executing path stays integer"
)]
fn fixed_to_real(word: i64) -> f64 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "ONE = 2^32 is exactly representable in f64; a u32::try_from of it fails"
    )]
    let scale = apeiron::engine::ONE as f64;
    word as f64 / scale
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
    let mut tiered = Timing { tps: Vec::new() };
    let mut prerouted = Timing { tps: Vec::new() };
    let mut last_ram_logits = Vec::new();
    let mut last_tier_logits = Vec::new();
    let mut last_ppl = 0.0_f64;
    let mut last_stats = tier.stats();
    let mut carried_stats = tier.stats();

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
        last_ppl = f64::exp(nll / tokens as f64);
        if pass == 0 {
            xs = xs_pass;
            logits_all = logits_pass;
        }
        println!(
            "ram pass {pass}: {:.3} s, {:.2} tok/s, ppl {last_ppl:.4}",
            dur.as_secs_f64(),
            ram.tps[pass]
        );
    }

    // The prerouter seed: one closed-form ridge head per adjacent-layer pair, trained on the
    // first TRAIN_STEPS steps of the capture set, quantized once onto the f16 grid, executed by
    // the proved matvec_fixed + route_topk kernels only. The margin threshold (the guardfold
    // admit/deopt shape) falls back to carried selection below the calibrated margin.
    let train_steps = tokens * 3 / 4;
    let mut heads: Vec<Option<F16Head>> = Vec::new();
    let mut thresholds: Vec<i64> = Vec::new();
    let mut quant_error = 0.0_f64;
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
    }
    let fit_ms = fit_t0.elapsed().as_millis();
    let fitted = heads.iter().filter(|h| h.is_some()).count();
    println!(
        "prerouter seed: {fitted} of {} pairs fitted (foldtrain face, one pass, {fit_ms} ms; {skipped_pairs} refused, carried there), max f16 quant error {quant_error:.3e}, f16-range clamps {clamped_total}, train steps {train_steps} of {tokens}",
        layers - 1
    );
    let heads_for_predictor: Vec<Option<Vec<u8>>> = heads
        .iter()
        .map(|h| h.as_ref().map(|h| h.raw.clone()))
        .collect();
    let thresholds_for_predictor = thresholds.clone();
    let predictor: Predictor = Arc::new(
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
            if pred[last] - best_unselected >= thresholds_for_predictor[layer] {
                sel
            } else {
                carried.to_vec()
            }
        },
    );

    // Arm 1: carried selection (the floor).
    for pass in 0..PASSES {
        drop(tier);
        tier = ExpertTier::open(&dir, geom, GGML_TYPE_F16, budget).expect("tier reopen");
        let (dur, logits, nll) = run_tiered(&tier, &fixture, layers, experts, k, tokens, first_id);
        tiered.tps.push(tokens as f64 / dur.as_secs_f64());
        last_tier_logits = logits;
        last_ppl = f64::exp(nll / tokens as f64);
        carried_stats = tier.stats();
        println!(
            "tiered carried pass {pass}: {:.3} s, {:.2} tok/s, ssd_reads {}, hits {}",
            dur.as_secs_f64(),
            tiered.tps[pass],
            carried_stats.ssd_reads,
            carried_stats.cache_hits
        );
    }

    // Arm 2: the trained prerouter feeding the same prefetch queue.
    for pass in 0..PASSES {
        drop(tier);
        tier = ExpertTier::open(&dir, geom, GGML_TYPE_F16, budget).expect("tier reopen");
        tier.set_predictor(Some(Arc::clone(&predictor)));
        let (dur, logits, nll) = run_tiered(&tier, &fixture, layers, experts, k, tokens, first_id);
        prerouted.tps.push(tokens as f64 / dur.as_secs_f64());
        last_tier_logits = logits;
        last_ppl = f64::exp(nll / tokens as f64);
        last_stats = tier.stats();
        println!(
            "tiered prerouter pass {pass}: {:.3} s, {:.2} tok/s, ssd_reads {}, hits {}",
            dur.as_secs_f64(),
            prerouted.tps[pass],
            last_stats.ssd_reads,
            last_stats.cache_hits
        );
    }

    assert_eq!(
        last_tier_logits, last_ram_logits,
        "the last tiered logits differ from the RAM logits"
    );
    let staged = last_stats.staged_bytes;
    let _removed = std::fs::remove_dir_all(&dir);

    std::fs::create_dir_all(&args.out).expect("out dir");
    let md_path = args.out.join("moe_tier_bench.md");
    let json_path = args.out.join("moe_tier_bench.json");
    let mut md = String::new();
    let _ = writeln!(md, "# MoE cold-tier micro-benchmark");
    let _ = writeln!(md);
    let _ = writeln!(md, "| | |");
    let _ = writeln!(md, "|---|---|");
    let _ = writeln!(md, "| checkpoint | synthetic, {layers} layers x {experts} experts, k = {k}, n_embd = {N_IN}, n_ff = {N_FF} (f16 palette payloads; weights at ±2^-13 so the residual stays in the Q32.32 domain) |");
    let _ = writeln!(md, "| cold bytes | {resident_bytes} expert payload bytes in the store; the RAM layout holds all of them, the tier {budget} |");
    let _ = writeln!(
        md,
        "| decode | {tokens} greedy steps x {PASSES} passes per arm, tier cold per pass |"
    );
    let _ = writeln!(md, "| CPU | {} |", cpu_model());
    let _ = writeln!(md, "| git HEAD | {} |", git_head());
    let _ = writeln!(
        md,
        "| publish | {} experts sealed in {publish_secs:.2} s |",
        layers * experts
    );
    let _ = writeln!(md, "| prerouter seed | foldtrain-face ridge (λ = 1e-3·tr/d), one pass, {train_steps} train steps of {tokens}, {fitted} of {} pairs fitted ({skipped_pairs} refused, carried there), fit {fit_ms} ms, max f16 quant error {quant_error:.3e}, f16-range clamps {clamped_total} |", layers - 1);
    let _ = writeln!(md);
    let _ = writeln!(md, "| layout | tok/s mean | min | max |");
    let _ = writeln!(md, "|---|---|---|---|");
    let _ = writeln!(
        md,
        "| static RAM (all experts resident) | {:.2} | {:.2} | {:.2} |",
        ram.mean(),
        ram.min(),
        ram.max()
    );
    let _ = writeln!(
        md,
        "| tiered SSD, carried selection | {:.2} | {:.2} | {:.2} |",
        tiered.mean(),
        tiered.min(),
        tiered.max()
    );
    let _ = writeln!(
        md,
        "| tiered SSD, trained prerouter | {:.2} | {:.2} | {:.2} |",
        prerouted.mean(),
        prerouted.min(),
        prerouted.max()
    );
    let _ = writeln!(md);
    let _ = writeln!(md, "Perplexity over the fixed pseudo-data targets (synthetic checkpoint, last pass): {last_ppl:.4}. Every tiered layout's logits are asserted bit-identical to the RAM layout's, so the number is one number: it witnesses that the tier and the predictor change no bits, not model quality. The predictor is a cache hint only; the executed routing stays route_topk on the true logits.");
    let _ = writeln!(md);
    let mut hit_rate = |label: &str, s: &apeiron::engine::tier::TierStatsSnapshot| {
        let enqueued = s.prefetch_enqueued;
        let rate_pct = if enqueued == 0 {
            0.0
        } else {
            100.0 * f64::from(u32::try_from(s.cache_hits).unwrap_or(u32::MAX))
                / f64::from(u32::try_from(enqueued).unwrap_or(1))
        };
        writeln!(md, "{label}: {} SSD record reads, {}/{} prefetches converted to cache hits ({rate_pct:.1}%), {} evictions, {staged} staged bytes.",
            s.ssd_reads, s.cache_hits, enqueued, s.evictions)
    };
    let _ = hit_rate("Carried selection (floor)", &carried_stats);
    let _ = hit_rate("Trained prerouter", &last_stats);
    std::fs::write(&md_path, md).expect("write md");

    let json = format!(
        "{{\"cpu\": {:?}, \"head\": {:?}, \"layers\": {layers}, \"experts\": {experts}, \"k\": {k}, \"tokens\": {tokens}, \"passes\": {PASSES}, \"per_expert_bytes\": {per_expert_bytes}, \"resident_bytes\": {resident_bytes}, \"budget_bytes\": {budget}, \"publish_secs\": {publish_secs:.3}, \"train_steps\": {train_steps}, \"fit_ms\": {fit_ms}, \"quant_error\": {quant_error:.3e}, \"ram_tps\": [{}], \"tiered_tps\": [{}], \"prerouted_tps\": [{}], \"ppl\": {last_ppl:.6}, \"carried\": {{\"ssd_reads\": {}, \"cache_hits\": {}, \"enqueued\": {}}}, \"prerouted\": {{\"ssd_reads\": {}, \"cache_hits\": {}, \"enqueued\": {}, \"evictions\": {}, \"staged_bytes\": {staged}}}}}\n",
        cpu_model(),
        git_head(),
        ram.list(),
        tiered.list(),
        prerouted.list(),
        carried_stats.ssd_reads,
        carried_stats.cache_hits,
        carried_stats.prefetch_enqueued,
        last_stats.ssd_reads,
        last_stats.cache_hits,
        last_stats.prefetch_enqueued,
        last_stats.evictions,
    );
    std::fs::write(&json_path, json).expect("write json");
    println!("wrote {} and {}", md_path.display(), json_path.display());
    ExitCode::SUCCESS
}
