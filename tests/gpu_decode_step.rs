//! Whole-model GPU greedy decode (`GpuDecode`, Qwen2.5-0.5B-Q4_K_M) against apeiron's CPU engine.
//!
//! Five fixed prompts, each fed token by token on the GPU and then greedy-decoded for 32 tokens.
//! Asserts (a) the GPU's first generated token equals the CPU engine's greedy first token for every
//! prompt — except a mismatch admitted by [`TIE_GAP`]/[`TIE_REL_L2`]/[`TIE_MAX`] (SEL-TIE-CONTRACT)
//! — and (b) the GPU text for "The capital of France is" contains "Paris". Reports (does not
//! assert) the per-prompt greedy agreement length with the CPU engine over 32 tokens, the GPU texts
//! and the decode speed (tokens/s over 128 greedy steps after warm-up, 3 runs).
//!
//! The CPU engine is the slow side (about 1.5 s per token in a release build, far more in the debug
//! profile `cargo test` uses), so the CPU reference decodes `APEIRON_GPU_CPU_TOKENS` tokens per
//! prompt (default 1: the first token, enough for assertion (a)). The agreement report covers that
//! many tokens; run with `APEIRON_GPU_CPU_TOKENS=32 cargo test --release ...` for the full 32.
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "faithful port of fold's modelfold::gpu Vulkan runtime; lint profile is fold's, not apeiron's"
)]

use apeiron::engine::testdata::model_path;
use apeiron::engine::{Engine, KernelMode};
use apeiron::format::gguf::Gguf;
use apeiron::gpu::decode::GpuDecode;
use apeiron::gpu::simt::Carrier;
use apeiron::gpu::vulkan::Vk;
use std::time::Instant;

#[path = "support/gguf_vocab.rs"]
mod gguf_vocab;

const MODEL: &str = "models/gguf/qwen05b-Q4_K_M.gguf";
const PROMPTS: [&str; 5] = [
    "The capital of France is",
    "The largest planet in the solar system is",
    "Water boils at a temperature of",
    "The author of Hamlet is",
    "Two plus two equals",
];
const N_GEN: usize = 32;
const TMAX: u32 = 256;
const BENCH_STEPS: usize = 128;
const BENCH_RUNS: usize = 3;

/// SEL-TIE-CONTRACT: with carrier selection on, a prompt whose GPU first token differs from the CPU
/// exact first token is admissible only when all hold — the CPU-exact logit gap
/// `cpu_logit[cpu_tok] - cpu_logit[gpu_tok] <= TIE_GAP` (logit units), the relative L2 error of the
/// GPU and CPU logit rows at that position `<= TIE_REL_L2` (norm against the CPU row), and at most
/// `TIE_MAX` prompt per run is admitted this way. A prompt that does not qualify keeps the exact
/// `assert_eq`. CPU logits are `Engine::step_logits_state(..., KernelMode::Exact)` over the prompt
/// ids, Q32 scaled by `1/4294967296.0` as `gpu_prefill_match` does.
const TIE_GAP: f64 = 0.5;
const TIE_REL_L2: f64 = 0.25;
const TIE_MAX: usize = 1;

/// Feed `ids` at positions `0..`, then greedy-decode `n` tokens. Returns the `n` generated ids and
/// the logit row of the last prompt step, captured before decoding overwrites it
/// (`GpuDecode::step_logits` holds the last step's logits, `src/gpu/decode/model.rs:262`).
fn gpu_generate(d: &mut GpuDecode, ids: &[u32], n: usize) -> (Vec<u32>, Vec<f32>) {
    for (pos, &t) in ids.iter().enumerate() {
        d.step(pos, t as usize);
    }
    let prompt_logits = d.step_logits().to_vec();
    let mut out = Vec::with_capacity(n);
    let mut next = d.last_argmax() as u32;
    let mut pos = ids.len();
    for i in 0..n {
        out.push(next);
        if i + 1 == n {
            break;
        }
        d.step(pos, next as usize);
        pos += 1;
        next = d.last_argmax() as u32;
    }
    (out, prompt_logits)
}

#[test]
#[ignore = "whole-model decode with a CPU reference: run in release, `cargo test --release --features gpu --test gpu_decode_step -- --ignored`"]
fn test_gpu_decode_step_q8() {
    run(Carrier::Q8);
}

/// `Carrier::Q4`: Q4_K projections stay Q4_K (lossless), every other projection is Q8.
#[test]
#[ignore = "whole-model decode with a CPU reference: run in release, `cargo test --release --features gpu --test gpu_decode_step -- --ignored`"]
fn test_gpu_decode_step_q4() {
    run(Carrier::Q4);
}

fn run(carrier: Carrier) {
    if unsafe { Vk::load() }.is_err() {
        println!("SKIP: No Vulkan device present");
        return;
    }
    let Some(model) = model_path(MODEL) else {
        println!("SKIP: model not found");
        return;
    };
    let gguf = Gguf::open(&model).expect("gguf open");
    let engine = Engine::open(&model).expect("engine open");
    let vocab = gguf_vocab::Vocab::of(&gguf).expect("the model carries its tokens");
    let prompts = gguf_vocab::prompt_ids();
    // The fixture carries one extra line for `gpu_prefill_match`'s long prompt
    // (`tests/support/gguf_vocab.rs:49-51`); the zip below reads the first five.
    assert!(prompts.len() >= PROMPTS.len(), "one id line per prompt");
    for (prompt, ids) in PROMPTS.iter().zip(&prompts) {
        assert_eq!(
            vocab.decode(ids),
            *prompt,
            "the id fixture must encode its prompt"
        );
    }

    let n_cpu: usize = std::env::var("APEIRON_GPU_CPU_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .clamp(1, N_GEN);
    let t0 = Instant::now();
    let mut gpu = GpuDecode::new(&gguf, &engine.config, TMAX, carrier).expect("GpuDecode::new");
    println!(
        "carrier {carrier:?}: GpuDecode::new {:.2} s, {} dispatches per token",
        t0.elapsed().as_secs_f64(),
        gpu.n_disp
    );

    let mode = KernelMode::Exact;
    let l2f = |a: &[f64], b: &[f64]| {
        let d = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        d / b.iter().map(|y| y * y).sum::<f64>().sqrt()
    };
    let mut tie = Vec::new();
    for (pi, prompt) in PROMPTS.into_iter().enumerate() {
        let ids = prompts[pi].clone();
        let (g, gpu_logits) = gpu_generate(&mut gpu, &ids, N_GEN);

        let mut st = engine.state(ids.len() + n_cpu).expect("cpu state");
        let mut next = engine
            .prefill_state(&mut st, &ids, mode)
            .expect("cpu prefill");
        let mut c = Vec::with_capacity(N_GEN);
        for i in 0..n_cpu {
            c.push(next);
            if i + 1 == n_cpu {
                break;
            }
            next = engine
                .next_token_state(&mut st, next, mode)
                .expect("cpu step");
        }
        // CPU logits at the last prompt position (token-serial exact engine, Q32), the accuracy
        // reference `gpu_prefill_match` uses.
        let mut st2 = engine.state(ids.len() + 1).expect("cpu state");
        let mut cl = Vec::new();
        for &t in &ids {
            cl = engine
                .step_logits_state(&mut st2, t, mode)
                .expect("cpu step");
        }
        let cpu_logits: Vec<f64> = cl.iter().map(|&v| v as f64 / 4294967296.0).collect();
        let gpu_l: Vec<f64> = gpu_logits.iter().map(|&v| v as f64).collect();
        let rel_l2 = l2f(&gpu_l, &cpu_logits);
        let gap = cpu_logits[c[0] as usize] - cpu_logits[g[0] as usize];
        let admit = g[0] != c[0] && gap <= TIE_GAP && rel_l2 <= TIE_REL_L2;

        let agree = g.iter().zip(&c).take_while(|(a, b)| a == b).count();
        let text = vocab.decode(&g);
        println!(
            "prompt {prompt:?} ids {ids:?}\n  first token gpu={} cpu={} match={}\n  agreement {agree}/{n_cpu} (cpu tokens decoded; gpu decoded {N_GEN})\n  gpu text {text:?}\n  gpu ids {g:?}\n  cpu ids {c:?}",
            g[0],
            c[0],
            g[0] == c[0]
        );
        println!(
            "  tie: gap {gap:.4} (cpu_tok {} - gpu_tok {}) rel L2 {rel_l2:.4e} admitted {}",
            c[0],
            g[0],
            if admit { "yes" } else { "no" }
        );
        tie.push((prompt, g[0], c[0], gap, rel_l2));
        if prompt == PROMPTS[0] {
            assert!(text.contains("Paris"), "GPU text lacks Paris: {text:?}");
        }
    }
    for (prompt, g, c, gap, rel_l2) in &tie {
        let admit = g != c && *gap <= TIE_GAP && *rel_l2 <= TIE_REL_L2;
        if !admit {
            assert_eq!(
                g, c,
                "first token mismatch for {prompt:?}: gpu {g} cpu {c} (gap {gap:.4}, rel L2 {rel_l2:.4e})"
            );
        }
    }
    let n_admit = tie
        .iter()
        .filter(|(_, g, c, gap, rel_l2)| g != c && *gap <= TIE_GAP && *rel_l2 <= TIE_REL_L2)
        .count();
    assert!(
        n_admit <= TIE_MAX,
        "{n_admit} prompts admitted by the tie contract, limit {TIE_MAX}"
    );
    println!("tie contract: {n_admit} prompt(s) admitted (limit {TIE_MAX})");

    // decode speed: BENCH_STEPS greedy steps after the prompt, warm-up discarded
    let ids = &prompts[0];
    let mut tps = Vec::new();
    for run in 0..=BENCH_RUNS {
        for (pos, &t) in ids.iter().enumerate() {
            gpu.step(pos, t as usize);
        }
        let mut next = gpu.last_argmax();
        let mut pos = ids.len();
        let steps = if run == 0 { 16 } else { BENCH_STEPS };
        let t = Instant::now();
        for _ in 0..steps {
            gpu.step(pos, next);
            pos += 1;
            next = gpu.last_argmax();
        }
        let r = steps as f64 / t.elapsed().as_secs_f64();
        if run > 0 {
            tps.push(r);
        }
    }
    let mean = tps.iter().sum::<f64>() / tps.len() as f64;
    let (lo, hi) = tps
        .iter()
        .fold((f64::MAX, 0f64), |(l, h), &v| (l.min(v), h.max(v)));
    println!("decode tok/s over {BENCH_STEPS} steps, {BENCH_RUNS} runs: mean {mean:.1} min {lo:.1} max {hi:.1} (shared box)");
}

/// Item 672 serving row: decode and prefill speed only, no CPU reference and no
/// correctness assertion. Run under the item GPU lease:
/// `APEIRON_MODELS=<root> <binary> --ignored --nocapture item672_decode_and_prefill_speed`.
#[test]
#[ignore = "item 672 serving row: speed only"]
fn item672_decode_and_prefill_speed() {
    if unsafe { Vk::load() }.is_err() {
        println!("SKIP: No Vulkan device present");
        return;
    }
    let Some(model) = model_path(MODEL) else {
        println!("SKIP: model not found");
        return;
    };
    let gguf = Gguf::open(&model).expect("gguf open");
    let engine = Engine::open(&model).expect("engine open");
    let ids = gguf_vocab::prompt_ids();
    let prompt = &ids[0];

    // tg128: 128 greedy steps after a 16-step warm-up, 3 runs.
    let mut d = GpuDecode::new(&gguf, &engine.config, 1024, Carrier::Q4).expect("GpuDecode::new");
    for (pos, &t) in prompt.iter().enumerate() {
        d.step(pos, t as usize);
    }
    let mut next = d.last_argmax();
    let mut pos = prompt.len();
    for _ in 0..16 {
        d.step(pos, next);
        pos += 1;
        next = d.last_argmax();
    }
    let mut tps = Vec::new();
    for run in 0..BENCH_RUNS {
        let t = Instant::now();
        for _ in 0..BENCH_STEPS {
            d.step(pos, next);
            pos += 1;
            next = d.last_argmax();
        }
        let r = BENCH_STEPS as f64 / t.elapsed().as_secs_f64();
        println!(
            "tg decode run {run}: {BENCH_STEPS} steps in {:.3} s = {r:.2} tok/s",
            t.elapsed().as_secs_f64()
        );
        tps.push(r);
    }
    let mean = tps.iter().sum::<f64>() / tps.len() as f64;

    // pp512: one whole-prompt prefill, 3 runs.
    let mut p = GpuDecode::new_with_prefill(&gguf, &engine.config, 1024, Carrier::Q4, 512)
        .expect("GpuDecode::new_with_prefill");
    let toks: Vec<usize> = prompt.iter().copied().cycle().take(512).map(|x| x as usize).collect();
    let mut pps = Vec::new();
    for run in 0..BENCH_RUNS {
        let t = Instant::now();
        p.prefill(&toks).expect("prefill");
        let r = 512.0 / t.elapsed().as_secs_f64();
        println!(
            "pp prefill run {run}: 512 tokens in {:.3} s = {r:.2} tok/s",
            t.elapsed().as_secs_f64()
        );
        pps.push(r);
    }
    let ppmean = pps.iter().sum::<f64>() / pps.len() as f64;

    // 32k: the bounded state at long context, one whole-prompt prefill.
    let mut l = GpuDecode::new_with_prefill(&gguf, &engine.config, 33_000, Carrier::Q4, 32_768)
        .expect("GpuDecode::new_with_prefill 32k");
    let long: Vec<usize> = prompt.iter().copied().cycle().take(32_768).map(|x| x as usize).collect();
    let t = Instant::now();
    l.prefill(&long).expect("prefill 32k");
    let s = t.elapsed().as_secs_f64();
    println!("pp 32k prefill: 32768 tokens in {s:.3} s = {:.2} tok/s", 32_768.0 / s);
    println!("item672 row: tg128 mean {mean:.2} tok/s, pp512 mean {ppmean:.2} tok/s (shared box, Q4 carrier)");
}
