//! **The device KV state's perplexity column** (Orca item 673): the served decode's teacher-forced
//! perplexity over one id line of the fixture, at the process's `APEIRON_KV_BITS` (8: the int8 K
//! plane; 4: the int4 K plane with one scale per 32-code group), beside the CPU engine's at the
//! process's `APEIRON_KV_CARRIER` (`APEIRON_PPL_CPU=1` runs that side too; the CPU engine is the
//! slow side, about 1.5 s per token in a release build).
//!
//! One device per process: `APEIRON_PPL_WEIGHTS=q4|q8` selects the weight carrier. The id line is
//! `APEIRON_PPL_LINE` (1-based, default 6: the fixture's long prompt) of `APEIRON_PPL_IDS`
//! (default `tests/fixtures/qwen05b-prompts.ids`), truncated to `APEIRON_PPL_TOKENS` (default: the
//! whole line). Perplexity is the mean negative log-likelihood of tokens `1..n` under the logits
//! at positions `0..n-1`, in nats.
//!
//! ```text
//! APEIRON_KV_BITS=4 APEIRON_PPL_WEIGHTS=q4 cargo test --release --features gpu --test gpu_kv_ppl -- --ignored --nocapture
//! ```
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement harness; lint profile follows tests/gpu_decode_step.rs"
)]

use nous::engine::loader::Engine;
use nous::engine::testdata::model_path;
use nous::format::gguf::Gguf;
use nous::gpu::decode::{kv_bits, kv_hadamard, GpuDecode};
use nous::gpu::simt::Carrier;
use std::time::Instant;

const MODEL_LINE: &str = "models/gguf/qwen05b-Q4_K_M.gguf";

fn model_path_or_skip() -> Option<String> {
    model_path(MODEL_LINE)
}

/// The id line `line` (1-based) of `path`, truncated to `want` tokens.
fn ids(path: &str, line: usize, want: usize) -> Vec<u32> {
    let text = std::fs::read_to_string(path).expect("ids file");
    let l = text
        .lines()
        .nth(line - 1)
        .unwrap_or_else(|| panic!("no line {line}"));
    let mut v: Vec<u32> = l
        .split_whitespace()
        .map(|s| s.parse().expect("token id"))
        .collect();
    v.truncate(want);
    v
}

/// Cross-entropy of `target` under f32 logits, in nats.
fn cross_entropy(logits: &[f32], target: usize) -> f64 {
    let max = logits
        .iter()
        .map(|&l| f64::from(l))
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|&l| (f64::from(l) - max).exp()).sum();
    let lse = max + sum.ln();
    lse - f64::from(logits[target])
}

fn env(name: &str, dflt: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| dflt.to_string())
}

fn ppl(nll: f64, n: usize) -> f64 {
    (nll / n as f64).exp()
}

/// The resident bytes of one layer's device KV state per position: the K code plane, the K scale
/// plane and the f16 V plane at the `APEIRON_KV_BITS` width.
fn state_bytes_per_position(nkv: usize, hd: usize, bits: u32) -> usize {
    let v = nkv * hd * 2;
    match bits {
        4 => nkv * (hd / 2 + (hd / 32) * 4) + v,
        _ => nkv * (hd + 4) + v,
    }
}

#[test]
#[ignore = "whole-model perplexity with a checkpoint: run in release, `--test gpu_kv_ppl -- --ignored`"]
fn gpu_kv_state_perplexity() {
    // `APEIRON_PPL_CPU_REF=1`: the exact CPU engine's first token of fixture lines 1-5, printed
    // and returned - the agreement row's reference, run as a child process so the host carrier
    // is `q32` there while the parent's dial names the device's width (one width per process)
    if env("APEIRON_PPL_CPU_REF", "0") == "1" {
        let Some(model) = model_path_or_skip() else {
            println!("SKIP: model not found");
            return;
        };
        let ids_path = env("APEIRON_PPL_IDS", "tests/fixtures/qwen05b-prompts.ids");
        let engine = Engine::open(&model).expect("engine open");
        let mode = nous::engine::KernelMode::Exact;
        for line in 1..=5 {
            let ids = ids(&ids_path, line, usize::MAX);
            let mut st = engine.state(ids.len() + 1).expect("cpu state");
            let mut cl = Vec::new();
            for &tok in &ids {
                cl = engine
                    .step_logits_state(&mut st, tok, mode)
                    .expect("cpu step");
            }
            let c = (0..cl.len())
                .max_by(|&a, &b| cl[a].cmp(&cl[b]))
                .unwrap_or(0);
            println!(
                "cpu exact line {line}: first token {c} (carrier {})",
                env("APEIRON_KV_CARRIER", "q32")
            );
        }
        return;
    }
    if unsafe { nous::gpu::vulkan::Vk::load() }.is_err() {
        println!("SKIP: No Vulkan device present");
        return;
    }
    let Some(model) = model_path_or_skip() else {
        println!("SKIP: model not found");
        return;
    };
    let ids_path = env("APEIRON_PPL_IDS", "tests/fixtures/qwen05b-prompts.ids");
    let line: usize = env("APEIRON_PPL_LINE", "6")
        .parse()
        .expect("APEIRON_PPL_LINE");
    let toks = {
        let full = ids(&ids_path, line, usize::MAX);
        let want: usize = env("APEIRON_PPL_TOKENS", &full.len().to_string())
            .parse()
            .expect("APEIRON_PPL_TOKENS");
        ids(&ids_path, line, want)
    };
    let n = toks.len();
    assert!(n >= 8, "need at least 8 tokens, have {n}");
    let weights = match env("APEIRON_PPL_WEIGHTS", "q4").as_str() {
        "q4" => Carrier::Q4,
        "q8" => Carrier::Q8,
        other => panic!("APEIRON_PPL_WEIGHTS={other}: q4|q8"),
    };
    let gguf = Gguf::open(&model).expect("gguf open");
    let engine = Engine::open(&model).expect("engine open");
    // `APEIRON_PPL_LAYERS=k`: a k-layer truncation of the model (the first k layers), for
    // locating a defect by depth; the whole model by default
    let mut cfg = engine.config.clone();
    let layers_env: Option<usize> = env("APEIRON_PPL_LAYERS", "").parse().ok();
    if let Some(k) = layers_env {
        cfg.n_layer = k;
    }
    let ec = &cfg;
    let (nkv, hd) = (ec.n_head_kv, ec.head_dim);
    let bits = kv_bits();
    println!(
        "device: {}",
        unsafe { nous::gpu::vulkan::Vk::load() }
            .unwrap()
            .device_name
    );
    let rot = kv_hadamard();
    println!(
        "ids: {ids_path} line {line}, {n} tokens ({n} positions, {} predictions); weights {weights:?}; APEIRON_KV_BITS={bits} APEIRON_KV_HADAMARD={}",
        n - 1,
        u8::from(rot)
    );
    // ── the device ───────────────────────────────────────────────────────────────────────────
    let t0 = Instant::now();
    let mut d = GpuDecode::new(&gguf, ec, n as u32 + 8, weights).expect("GpuDecode::new");
    println!(
        "GpuDecode::new {:.2} s, {} dispatches per token; device KV state per position per layer: {} B ({} layers: {} B)",
        t0.elapsed().as_secs_f64(),
        d.n_disp,
        state_bytes_per_position(nkv, hd, bits),
        ec.n_layer,
        state_bytes_per_position(nkv, hd, bits) * ec.n_layer
    );
    let t = Instant::now();
    let mut nll = 0f64;
    let trace = env("APEIRON_PPL_TRACE", "0") == "1";
    let mut first_bad = None;
    for (pos, &tok) in toks.iter().enumerate() {
        d.step(pos, tok as usize);
        let lg = d.step_logits();
        if let Some(bad) = lg.iter().position(|l| !l.is_finite()) {
            if first_bad.is_none() {
                first_bad = Some((pos, bad));
                println!(
                    "  first non-finite logit at pos {pos} (logit {bad} = {}); {:?}",
                    lg[bad],
                    &lg[..8.min(lg.len())]
                );
            }
        }
        if trace && (pos % 8 == 0 || pos + 1 == n) {
            let mx = lg.iter().fold(0f32, |a, &l| a.max(l.abs()));
            println!("  pos {pos}: max |logit| {mx:.4e}");
        }
        if pos + 1 < n {
            nll += cross_entropy(lg, toks[pos + 1] as usize);
        }
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "gpu kv_bits={bits} hadamard={} weights={weights:?}: ppl {:.6} nll {:.6} over {} predictions ({:.3} s, {:.1} tok/s)",
        u8::from(rot),
        ppl(nll, n - 1),
        nll,
        n - 1,
        dt,
        n as f64 / dt
    );
    // ── the first-token agreement over the five harness prompts against the exact CPU engine ─
    //    (the item 673 acceptance row; `APEIRON_PPL_AGREE=1`): the served decode, one `GpuDecode`
    //    restarted at position 0 per prompt (self-attention reads `0..=pos`, never the stale tail).
    //    The prompts' ids are lines 1-5 of the fixture (the tokenizer is not on every host).
    if env("APEIRON_PPL_AGREE", "0") == "1" {
        let mode = nous::engine::KernelMode::Exact;
        // the exact reference: this executable as a child, host carrier q32 (the dial names one
        // width per process, so the parent's host carrier is the device's width, not exact)
        let exact: Vec<u64> = {
            let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
                .args([
                    "gpu_kv_state_perplexity",
                    "--exact",
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("APEIRON_PPL_CPU_REF", "1")
                .env("APEIRON_KV_CARRIER", "q32")
                .env_remove("APEIRON_KV_BITS")
                .env_remove("APEIRON_KV_HADAMARD")
                .output()
                .expect("the exact-reference child");
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .filter_map(|l| l.split("cpu exact line ").nth(1))
                .filter_map(|l| l.split("first token ").nth(1))
                .filter_map(|l| l.split_whitespace().next())
                .filter_map(|t| t.parse().ok())
                .collect()
        };
        let mut agree = 0usize;
        let mut agree_exact = 0usize;
        let mut tokens = Vec::new();
        for line in 1..=5 {
            let ids = ids(&ids_path, line, usize::MAX);
            for (pos, &tok) in ids.iter().enumerate() {
                d.step(pos, tok as usize);
            }
            let gl = d.step_logits();
            let g = (0..gl.len())
                .max_by(|&a, &b| gl[a].total_cmp(&gl[b]))
                .unwrap_or(0);
            let mut st = engine.state(ids.len() + 1).expect("cpu state");
            let mut cl = Vec::new();
            for &tok in &ids {
                cl = engine
                    .step_logits_state(&mut st, tok, mode)
                    .expect("cpu step");
            }
            let c = (0..cl.len())
                .max_by(|&a, &b| cl[a].cmp(&cl[b]))
                .unwrap_or(0);
            agree += usize::from(g == c);
            let e = exact.get(line - 1).copied();
            agree_exact += usize::from(e == Some(g as u64));
            tokens.push(g as u32);
            println!(
                "  prompt line {line}: first token gpu {g} host-carrier {c} exact {} | match host={} exact={}",
                e.map_or("?".to_string(), |v| v.to_string()),
                g == c,
                e == Some(g as u64)
            );
        }
        println!(
            "gpu kv_bits={bits} hadamard={} weights={weights:?}: first-token agreement vs the exact CPU engine {agree_exact}/5 (vs the same-width host carrier {agree}/5), gpu tokens {tokens:?}, exact {exact:?}",
            u8::from(rot)
        );
    }
    // ── the CPU engine at the process's carrier ─────────────────────────────────────────────
    if env("APEIRON_PPL_CPU", "0") == "1" {
        let carrier = std::env::var("APEIRON_KV_CARRIER").unwrap_or_else(|_| "q32".into());
        let mode = nous::engine::KernelMode::Exact;
        let mut st = engine.state(n + 1).expect("cpu state");
        let t = Instant::now();
        let mut nll = 0f64;
        for (pos, &tok) in toks.iter().enumerate() {
            let logits = engine
                .step_logits_state(&mut st, tok, mode)
                .expect("cpu step");
            if pos + 1 < n {
                let l: Vec<f32> = logits
                    .iter()
                    .map(|&v| (v as f64 / 4294967296.0) as f32)
                    .collect();
                nll += cross_entropy(&l, toks[pos + 1] as usize);
            }
        }
        let dt = t.elapsed().as_secs_f64();
        println!(
            "cpu carrier {carrier}: ppl {:.6} nll {:.6} over {} predictions ({:.3} s, {:.2} tok/s)",
            ppl(nll, n - 1),
            nll,
            n - 1,
            dt,
            n as f64 / dt
        );
    }
}
