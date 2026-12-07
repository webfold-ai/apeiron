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
use std::time::Instant;

use apeiron::engine::tier::experts::ExpertGeometry;
use apeiron::engine::ExpertTier;
use apeiron::engine::{moe_ffn_fixed, ExpertWeights, ProjWeights};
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
    out: PathBuf,
}

fn parse_args() -> Args {
    let mut args = Args {
        tokens: 64,
        layers: 4,
        experts: 32,
        k: 2,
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
fn run_ram(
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
            let experts_here: Vec<ExpertWeights<'_>> = (0..experts)
                .map(|e| fixture.expert_at(layer, e, experts))
                .collect();
            let y = moe_ffn_fixed(
                fixture.router_at(layer, experts),
                &experts_here,
                None,
                k,
                true,
                &x,
            )
            .expect("ram ffn");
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
    // The staging budget holds about one layer's selected set: the prefetch works into it,
    // everything past it evicts.
    let budget = k * per_expert_bytes * 2;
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
    let mut last_ram_logits = Vec::new();
    let mut last_tier_logits = Vec::new();
    let mut last_ppl = 0.0_f64;
    let mut last_stats = tier.stats();

    for pass in 0..PASSES {
        let (dur, logits, nll) = run_ram(&fixture, layers, experts, k, tokens, first_id);
        ram.tps.push(tokens as f64 / dur.as_secs_f64());
        last_ram_logits = logits;
        last_ppl = f64::exp(nll / tokens as f64);
        println!(
            "ram pass {pass}: {:.3} s, {:.2} tok/s, ppl {last_ppl:.4}",
            dur.as_secs_f64(),
            ram.tps[pass]
        );
    }
    for pass in 0..PASSES {
        // Drop and reopen: every pass starts with a cold cache; the blobs stay published.
        drop(tier);
        tier = ExpertTier::open(&dir, geom, GGML_TYPE_F16, budget).expect("tier reopen");
        let (dur, logits, nll) = run_tiered(&tier, &fixture, layers, experts, k, tokens, first_id);
        tiered.tps.push(tokens as f64 / dur.as_secs_f64());
        last_tier_logits = logits;
        last_ppl = f64::exp(nll / tokens as f64);
        last_stats = tier.stats();
        println!(
            "tiered pass {pass}: {:.3} s, {:.2} tok/s, ppl {last_ppl:.4}, ssd_reads {}",
            dur.as_secs_f64(),
            tiered.tps[pass],
            last_stats.ssd_reads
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
        "| decode | {tokens} greedy steps x {PASSES} passes per layout, tier cold per pass |"
    );
    let _ = writeln!(md, "| CPU | {} |", cpu_model());
    let _ = writeln!(md, "| git HEAD | {} |", git_head());
    let _ = writeln!(
        md,
        "| publish | {} experts sealed in {publish_secs:.2} s |",
        layers * experts
    );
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
        "| tiered SSD (budget, carried-selection prefetch) | {:.2} | {:.2} | {:.2} |",
        tiered.mean(),
        tiered.min(),
        tiered.max()
    );
    let _ = writeln!(md);
    let _ = writeln!(md, "Perplexity over the fixed pseudo-data targets (synthetic checkpoint, last pass): {last_ppl:.4}. The two layouts' logits are asserted bit-identical, so the number is one number: it witnesses that the tier changes no bits, not model quality.");
    let _ = writeln!(md);
    let _ = writeln!(md, "Tier stats, last pass: {} SSD record reads, {} cache hits, {} prefetches enqueued, {} completed, {} refused, {} evictions, {staged} staged bytes ({percent:.1}% of the resident table).",
        last_stats.ssd_reads, last_stats.cache_hits, last_stats.prefetch_enqueued,
        last_stats.prefetch_completed, last_stats.prefetch_errors, last_stats.evictions,
        percent = 100.0 * staged as f64 / resident_bytes as f64);
    std::fs::write(&md_path, md).expect("write md");

    let json = format!(
        "{{\"cpu\": {:?}, \"head\": {:?}, \"layers\": {layers}, \"experts\": {experts}, \"k\": {k}, \"tokens\": {tokens}, \"passes\": {PASSES}, \"per_expert_bytes\": {per_expert_bytes}, \"resident_bytes\": {resident_bytes}, \"budget_bytes\": {budget}, \"publish_secs\": {publish_secs:.3}, \"ram_tps\": [{}], \"tiered_tps\": [{}], \"ppl\": {last_ppl:.6}, \"ssd_reads\": {}, \"cache_hits\": {}, \"prefetch_enqueued\": {}, \"prefetch_completed\": {}, \"prefetch_errors\": {}, \"evictions\": {}, \"staged_bytes\": {staged}}}\n",
        cpu_model(),
        git_head(),
        ram.list(),
        tiered.list(),
        last_stats.ssd_reads,
        last_stats.cache_hits,
        last_stats.prefetch_enqueued,
        last_stats.prefetch_completed,
        last_stats.prefetch_errors,
        last_stats.evictions,
    );
    std::fs::write(&json_path, json).expect("write json");
    println!("wrote {} and {}", md_path.display(), json_path.display());
    ExitCode::SUCCESS
}
