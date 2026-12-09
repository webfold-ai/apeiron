//! The WhiteMatter cache-geometry probe's perplexity column, on a checkpoint the CPU engine can run.
//!
//! Registered experiment: item 327 report §1.4, run under item 328. The geometry column
//! (`bytes_per_position`, the cut ratio) is exact for Qwen4-35B-A3B in `src/engine/attn/pool.rs`;
//! this harness is the perplexity column, and it names its checkpoint because apeiron cannot today
//! run Qwen4-35B-A3B end to end: `src/gpu/decode/model.rs` refuses MoE and a per-layer dense/MoE
//! mix, and the CPU loader resolves a Qwen2 block stack, not Qwen4's DeltaNet + attention mixture.
//! The pool is a KV-cache geometry, so a smaller Qwen2 checkpoint exercises the same read path.
//!
//! Ignored by default (it needs a checkpoint). Run on the build box:
//!
//! ```sh
//! APEIRON_PPL_MODEL=/home/ctown-admin/models/q05b-q8_0.gguf \
//!   cargo test --release --test pool_perplexity -- --ignored --nocapture
//! ```

#![allow(
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    reason = "Q32 logits are read as f64 nats for a perplexity; model names are prose"
)]
use apeiron::engine::loader::Engine;
use apeiron::engine::KvState;
use std::time::Instant;

/// Cross-entropy of one target token under Q32.32 logits, in nats.
fn cross_entropy(logits: &[i64], target: usize) -> f64 {
    // 2³²: one Q32.32 unit.
    let scale = 4_294_967_296.0_f64;
    let max = logits
        .iter()
        .map(|&l| l as f64 / scale)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|&l| (l as f64 / scale - max).exp()).sum();
    let lse = max + sum.ln();
    lse - logits[target] as f64 / scale
}

/// One pass over `tokens`, returning the summed negative log-likelihood and the wall time.
/// With `frozen` set, the cache is frozen at each position before the step.
fn run(engine: &Engine, kv: &mut KvState, tokens: &[u32], frozen: bool) -> (f64, f64) {
    let start = Instant::now();
    let mut nll = 0.0f64;
    for t in 0..tokens.len() {
        if frozen {
            kv.set_frozen_position(t);
        }
        let logits = engine.step_logits(kv, tokens[t]).expect("step");
        if t + 1 < tokens.len() {
            let target = usize::try_from(tokens[t + 1]).expect("id fits usize");
            assert!(
                target < logits.len(),
                "target {target} outside the vocabulary"
            );
            nll += cross_entropy(&logits, target);
        }
    }
    let secs = start.elapsed().as_secs_f64();
    (nll, secs)
}

/// The pre-registered probe: baseline, the identity control and the static mixtures, one fixed
/// split, each row's perplexity and wall time. The decision is recorded by the caller against
/// the criterion; this harness only measures.
#[test]
#[ignore = "needs a GGUF checkpoint; run on the build box with APEIRON_PPL_MODEL"]
fn whitematter_pool_perplexity() {
    // The cache carrier is selected from the process environment at allocation.
    std::env::set_var("APEIRON_KV_CARRIER", "q32");
    let checkpoint = std::env::var("APEIRON_PPL_MODEL").expect("APEIRON_PPL_MODEL");
    let ids_path = std::env::var("APEIRON_PPL_IDS")
        .unwrap_or_else(|_| String::from("tests/fixtures/qwen05b-prompts.ids"));
    let want = std::env::var("APEIRON_PPL_TOKENS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(128);
    let text = std::fs::read_to_string(&ids_path).expect("ids file");
    let mut tokens: Vec<u32> = text
        .split_whitespace()
        .map(|s| s.parse().expect("token id"))
        .collect();
    tokens.truncate(want);
    assert!(tokens.len() >= 8, "need at least 8 tokens");
    let engine = Engine::open(&checkpoint).expect("open checkpoint");
    let cfg = &engine.config;
    let cap = tokens.len();
    println!(
        "split: {ids_path} truncated to {} tokens (the file's sha256 is recorded in the report)",
        tokens.len()
    );
    println!(
        "checkpoint: {checkpoint} n_layer={} n_head={} n_head_kv={} head_dim={}",
        cfg.n_layer, cfg.n_head, cfg.n_head_kv, cfg.head_dim
    );

    let mut base = KvState::new(cfg.n_layer, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cap)
        .expect("baseline cache");
    let (base_nll, base_secs) = run(&engine, &mut base, &tokens, false);
    let base_ppl = (base_nll / (tokens.len() - 1) as f64).exp();
    println!(
        "k=L(baseline, no pool) ppl={base_ppl:.6} nll={base_nll:.6} wall={base_secs:.3}s per1000tok={:.3}s",
        base_secs * 1000.0 / tokens.len() as f64
    );

    let l = cfg.n_layer;
    let mut rows = 0usize;
    for k in [l, 1usize, 2, 4, 8] {
        if k > l {
            continue;
        }
        let channel_of: Vec<usize> = (0..l).map(|i| i % k).collect();
        let mut weights = vec![0i64; k * l];
        for c in 0..k {
            let sources: Vec<usize> = (0..l).filter(|&i| i % k == c).collect();
            let share = (1i64 << 32) / i64::try_from(sources.len()).expect("sources fit");
            for i in sources {
                weights[c * l + i] = share;
            }
        }
        let mut pool = base
            .convert_to_pool(k, &channel_of, &weights)
            .expect("pool conversion");
        let (nll, secs) = run(&engine, &mut pool, &tokens, true);
        let ppl = (nll / (tokens.len() - 1) as f64).exp();
        let label = if k == l {
            format!("k={k}(identity control)")
        } else {
            format!("k={k}")
        };
        println!(
            "{label} bytes/pos={} cut={:.3}x ppl={ppl:.6} delta={:+.4}% wall={secs:.3}s per1000tok={:.3}s",
            pool.bytes_per_position(),
            base.bytes_per_position() as f64 / pool.bytes_per_position() as f64,
            (ppl / base_ppl - 1.0) * 100.0,
            secs * 1000.0 / tokens.len() as f64
        );
        if k == l {
            assert!(
                (nll - base_nll).abs() < 1e-9,
                "identity control must reproduce the baseline nll: {nll} vs {base_nll}"
            );
        }
        rows += 1;
    }
    assert_eq!(rows, 5, "the control and four mixtures");
}
