//! The KV-pool mixer arms: can a closed-form linear map make the cross-layer KV pool usable
//! without training?
//!
//! Registered question (owner order 2026-12-12, dispatch `task_1ad129ff1579`): the pool of
//! `src/engine/attn/pool.rs` (PR #67) cuts KV bytes 10x at k=1 but the untrained identity mixture
//! is catastrophic (perplexity x32,228 on the proxy). The hypothesis under test: closed-form ridge
//! maps fitted on a few thousand token positions, plus the right choice of source layer, let each
//! attention layer read a pooled KV channel with little quality loss, held-out.
//!
//! **Where the pool pools.** `KvState::convert_to_pool` converts a *completed* per-layer cache:
//! its planes hold stored keys POST-`RoPE` (the step path appends the rotated key; values are
//! never rotated). The identity and mixture arms (0, 1, 2) are therefore exact post-`RoPE`
//! operations and need no map. A position-independent linear map family is only sound PRE-`RoPE`,
//! so the map arms (3, 4) invert the stored rotation to recover pre-`RoPE` rows, pool at the
//! pre-`RoPE` boundary, fit ridge maps from the pooled channel to each consumer's own pre-`RoPE`
//! state, and re-rotate the mapped keys with the engine's own [`RopeTable`] when the scored cache
//! is built. A round-trip check (stored -> inverted -> engine rotation -> stored) gates every run.
//!
//! Arms, each a teacher-forced pass scored as perplexity and max-abs Q32 logit difference against
//! the dense unshared baseline:
//!
//! 0. identity mixture at k=1 — reproduces the registered x32,228 result (factor-2 gate, on the
//!    registered 128-token fixture and on the traces);
//! 1. identity, per-consumer best single source (no map; is the frame already shared?);
//! 2. earliest-layer holdout: layer 0, then layers 0 and 1, unshared; the rest share one channel
//!    holding the uniform identity mixture (the BeNice! localisation test);
//! 3. ridge maps fitted in-sample (fit trace; lambda per map by an inner validation split, then a
//!    refit on the whole fit trace; scored on the fit trace);
//! 4. the same maps, untouched, scored on the other trace (the only arm that counts for a
//!    default), in both directions.
//!
//! Thresholds fixed before the run, as ratios of perplexity against the dense baseline: KILL if
//! the in-sample ratio (arm 3) stays above 10; KILL if in-sample is 5 or below but held-out is
//! above 2; PROCEED to k=2 and the real model only if in-sample is 1.5 or below and held-out is
//! 1.25 or below. Arm 1 is reported on its own: identity-with-best-source at 1.5 or below makes
//! the question one of source selection, not mixing.
//!
//! Every number is measured on the *proxy* checkpoint (`qwen05b-Q4_K_M`, head_dim 64), never on
//! the reference model. Ignored by default (needs a checkpoint and tokenised traces); run on the
//! build box:
//!
//! ```sh
//! APEIRON_PPL_MODEL=~/factory/peewee-models/models/gguf/qwen05b-Q4_K_M.gguf \
//!   APEIRON_KVPOOL_TMP=<box scratch dir> \
//!   cargo test --release --test kv_pool_maps -- --ignored --nocapture
//! ```

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "Q32 logits are read as f64 nats for a perplexity; index loops are the flat-plane \
              layout's own; the ridge algebra keeps its standard single-letter names; the arms \
              read as prose"
)]

use apeiron::engine::loader::EngineConfig;
use apeiron::engine::{Engine, KvState, RopeTable};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::time::Instant;

/// The Q32.32 unit as a real number: one word is `w / Q32`.
const Q32: f64 = 4_294_967_296.0;

/// Ridge shrinkage grid, relative to `tr(G)/d` of each fit's training rows.
const LAMBDA_GRID: [f64; 7] = [0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0];

/// Fraction of the fit trace used to fit; the tail is the inner validation split for lambda.
const TRAIN_FRACTION: f64 = 0.75;

/// Trace specs: `(name, tokenised ids file)`. Trace A is code, trace B is prose; the ids are
/// tokenised with the checkpoint's own tokenizer pieces (`tools/kvpool_tokenize.py`).
const TRACES: [(&str, &str); 2] = [
    ("A", "tests/fixtures/kvpool-code.ids"),
    ("B", "tests/fixtures/kvpool-prose.ids"),
];

/// Run stages, via `APEIRON_KVPOOL_STAGE`: `all` (default) runs everything; `0` runs the dense
/// baselines and arms 0-2 and leaves the cache, logits and meta files behind; `1` runs only the
/// map arms (3, 4), re-parsing the stage-0 files — a stage-1 rerun after a crash costs the fits
/// and the map passes, not the baselines.
fn stage() -> (&'static str, bool, bool) {
    match std::env::var("APEIRON_KVPOOL_STAGE").as_deref() {
        Ok("0") => ("0", true, false),
        Ok("1") => ("1", false, true),
        _ => ("all", true, true),
    }
}

fn w2f(w: i64) -> f64 {
    w as f64 / Q32
}

fn f2w(v: f64) -> i64 {
    let x = (v * Q32).round();
    if x >= i64::MAX as f64 {
        i64::MAX
    } else if x <= i64::MIN as f64 {
        i64::MIN
    } else {
        x as i64
    }
}

/// Cross-entropy of one target token under Q32.32 logits, in nats (the registered harness's own
/// read, `tests/pool_perplexity.rs`).
fn cross_entropy(logits: &[i64], target: usize) -> f64 {
    let max = logits
        .iter()
        .map(|&l| l as f64 / Q32)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|&l| (l as f64 / Q32 - max).exp()).sum();
    let lse = max + sum.ln();
    lse - logits[target] as f64 / Q32
}

fn read_ids(path: &str, want: usize) -> Vec<u32> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("ids {path}: {e}"));
    let mut tokens: Vec<u32> = text
        .split_whitespace()
        .map(|s| s.parse().expect("token id"))
        .collect();
    assert!(
        tokens.len() >= want,
        "trace {path} is shorter than {want} tokens"
    );
    tokens.truncate(want);
    tokens
}

/// The max-abs and mean-abs Q32 logit difference of one pass against a baseline logits file.
#[derive(Default)]
struct LogitDiff {
    max: i64,
    sum: f64,
    n: usize,
}

impl LogitDiff {
    fn accumulate(&mut self, logits: &[i64], base: &[i64]) {
        for (a, b) in logits.iter().zip(base.iter()) {
            let d = (a - b).abs();
            if d > self.max {
                self.max = d;
            }
            self.sum += d as f64;
        }
        self.n += logits.len();
    }
}

/// One teacher-forced pass. With `frozen`, the cache is pinned at each position before the step
/// (the registered read path for a converted pool). `out` records every position's logits as raw
/// LE i64, one position-major record; `base` compares against a baseline logits file.
fn run_pass(
    engine: &Engine,
    kv: &mut KvState,
    tokens: &[u32],
    frozen: bool,
    out: Option<&str>,
    base: Option<&str>,
) -> (f64, f64, LogitDiff) {
    let vocab = engine.config.vocab_size;
    let mut writer = out.map(|p| BufWriter::new(File::create(p).expect("logits out")));
    let mut reader = base.map(|p| BufReader::new(File::open(p).expect("baseline logits")));
    let mut record = vec![0i64; vocab];
    let mut bytes = vec![0u8; vocab * 8];
    let mut diff = LogitDiff::default();
    let start = Instant::now();
    let mut nll = 0.0f64;
    for t in 0..tokens.len() {
        if frozen {
            kv.set_frozen_position(t);
        }
        let logits = engine.step_logits(kv, tokens[t]).expect("step");
        if let Some(w) = writer.as_mut() {
            for l in &logits {
                w.write_all(&l.to_le_bytes()).expect("write logits");
            }
        }
        if let Some(r) = reader.as_mut() {
            r.seek(SeekFrom::Start(t as u64 * vocab as u64 * 8))
                .expect("seek logits");
            r.read_exact(&mut bytes).expect("read logits");
            for (i, chunk) in bytes.chunks_exact(8).enumerate() {
                record[i] = i64::from_le_bytes(chunk.try_into().expect("8 bytes"));
            }
            diff.accumulate(&logits, &record);
        }
        if t + 1 < tokens.len() {
            let target = usize::try_from(tokens[t + 1]).expect("id fits usize");
            assert!(target < vocab, "target {target} outside the vocabulary");
            nll += cross_entropy(&logits, target);
        }
    }
    let secs = start.elapsed().as_secs_f64();
    (nll, secs, diff)
}

fn ppl_of(nll: f64, tokens: usize) -> f64 {
    (nll / (tokens - 1) as f64).exp()
}

/// The stored planes of a completed file-backed Q32 cache, read straight from the cache file:
/// `2 * n_layer` position-major planes of `row * cap` LE i64 words, key plane of layer 0, its
/// value plane, layer 1, and so on (`KvState::with_file`'s documented layout).
fn parse_planes(
    path: &str,
    n_layer: usize,
    row: usize,
    cap: usize,
    n: usize,
) -> (Vec<Vec<i64>>, Vec<Vec<i64>>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cache {path}: {e}"));
    let plane = row * cap * 8;
    assert_eq!(
        bytes.len(),
        plane * n_layer * 2,
        "cache file {path} has the wrong extent"
    );
    let mut k = Vec::with_capacity(n_layer);
    let mut v = Vec::with_capacity(n_layer);
    for l in 0..n_layer {
        let mut kp = vec![0i64; n * row];
        let mut vp = vec![0i64; n * row];
        for p in 0..n {
            for w in 0..row {
                let mut at = plane * 2 * l + (p * row + w) * 8;
                kp[p * row + w] =
                    i64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
                at += plane;
                vp[p * row + w] =
                    i64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
            }
        }
        k.push(kp);
        v.push(vp);
    }
    (k, v)
}

/// Invert the engine's key rotation at position `pos` on one Q32 row, in f64 real units.
///
/// The engine's forward (`RopeTable::rotate_head`): pair `(i0, i1)` — adjacent `(2j, 2j+1)` for a
/// `llama` GGUF, split `(j, j+rot/2)` otherwise — maps `out0 = x0*cos - x1*sin`,
/// `out1 = x1*cos + x0*sin`, with `cos/sin` from the phase `(turns[j] * pos) mod 2^64`. The
/// inverse applies the transposed rotation: `x0 = out0*cos + out1*sin`, `x1 = out1*cos - out0*sin`.
/// Only the first `rot` components of every head rotate; the arms require `rot == head_dim`.
fn inverse_rope_row(
    stored: &[i64],
    pos: u32,
    out: &mut [f64],
    rot: usize,
    adjacent: bool,
    turns: &[u64],
) {
    let d2 = rot / 2;
    for (j, &turn) in turns.iter().enumerate().take(d2) {
        let phase = ((u128::from(turn) * u128::from(pos)) & u128::from(u64::MAX)) as u64;
        let theta = (phase as f64 / 18_446_744_073_709_551_616.0) * std::f64::consts::TAU;
        let (s, c) = theta.sin_cos();
        let (i0, i1) = if adjacent {
            (2 * j, 2 * j + 1)
        } else {
            (j, j + d2)
        };
        let o0 = w2f(stored[i0]);
        let o1 = w2f(stored[i1]);
        out[i0] = o0 * c + o1 * s;
        out[i1] = o1 * c - o0 * s;
    }
}

/// Every stored key row through the inverse rotation, then back through the engine's own table:
/// the round trip must reproduce the stored words, which certifies that the inverse matches the
/// engine's forward convention and rotation widths. Returns the worst relative deviation.
fn rope_roundtrip_check(
    k_planes: &[Vec<i64>],
    n: usize,
    row: usize,
    rot: usize,
    adjacent: bool,
    turns: &[u64],
    table: &RopeTable,
) -> f64 {
    let mut scratch = vec![0f64; row];
    let mut worst = 0.0f64;
    for plane in k_planes {
        for p in 0..n {
            let at = p * row;
            inverse_rope_row(
                &plane[at..at + row],
                p as u32,
                &mut scratch,
                rot,
                adjacent,
                turns,
            );
            let mut once: Vec<i64> = scratch.iter().map(|&v| f2w(v)).collect();
            table.rotate_one(&mut once, p as u32).expect("rotate");
            for w in 0..row {
                let d = (once[w] - plane[at + w]).abs();
                let rel = d as f64 / (plane[at + w].abs().max(1) as f64);
                if rel > worst {
                    worst = rel;
                }
            }
        }
    }
    worst
}

/// A fitted ridge map: `y = W x + b`, `W` stored out-major (`w[j * d + i]`).
struct RidgeMap {
    w: Vec<f64>,
    b: Vec<f64>,
    lambda_rel: f64,
}

impl RidgeMap {
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        let d = self.b.len();
        for j in 0..d {
            let mut s = self.b[j];
            let row = &self.w[j * d..(j + 1) * d];
            for (i, &wi) in row.iter().enumerate() {
                s += wi * x[i];
            }
            y[j] = s;
        }
    }
}

/// Cholesky-solve `A Z = Bᵀ` in place: `A` is `d x d` symmetric positive definite (row-major,
/// only the lower triangle read) and `B` is `d x d` row-major; the code reads `b[c * d + i]` as
/// component `i` of right-hand side `c`, which for a row-major `B` means it solves
/// `A X = Bᵀ` and leaves `X[i][j]` at `b[i * d + j]`. Callers feed the cross-Gram TRANSPOSED
/// (`h[j * d + i] = Σ xc_i yc_j`) so that `X = A⁻¹B` comes out at the transposed addresses and
/// `w[j * d + i] = X[i][j]` is the out-major ridge solution. Refuses a non-positive pivot (the
/// lambda-0 arm on a singular Gram), so the caller can skip that shrinkage.
fn chol_solve(a: &mut [f64], b: &mut [f64], d: usize, nrhs: usize) -> Option<()> {
    for i in 0..d {
        for j in 0..=i {
            let mut s = a[i * d + j];
            for k in 0..j {
                s -= a[i * d + k] * a[j * d + k];
            }
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                a[i * d + i] = s.sqrt();
            } else {
                a[i * d + j] = s / a[j * d + j];
            }
        }
    }
    for c in 0..nrhs {
        for i in 0..d {
            let mut s = b[c * d + i];
            for k in 0..i {
                s -= a[i * d + k] * b[c * d + k];
            }
            b[c * d + i] = s / a[i * d + i];
        }
        for i in (0..d).rev() {
            let mut s = b[c * d + i];
            for k in (i + 1)..d {
                s -= a[k * d + i] * b[c * d + k];
            }
            b[c * d + i] = s / a[i * d + i];
        }
    }
    Some(())
}

/// The source-side statistics one channel shares across its consumers: the source mean and the
/// centred Gram over the fitted rows.
struct Grams {
    xm: Vec<f64>,
    g: Vec<f64>,
    trace: f64,
}

fn build_grams(x: &[f64], d: usize, rows: usize) -> Grams {
    let mut xm = vec![0f64; d];
    for p in 0..rows {
        for i in 0..d {
            xm[i] += x[p * d + i];
        }
    }
    for v in &mut xm {
        *v /= rows as f64;
    }
    let mut g = vec![0f64; d * d];
    for p in 0..rows {
        for i in 0..d {
            let xc = x[p * d + i] - xm[i];
            for j in 0..d {
                g[i * d + j] += xc * (x[p * d + j] - xm[j]);
            }
        }
    }
    let trace: f64 = (0..d).map(|i| g[i * d + i]).sum();
    Grams { xm, g, trace }
}

/// Fit one ridge map from a channel (rows `0..rows` of `x`, centred by `gm`) to target rows
/// `0..rows` of `y`, with shrinkage `lambda_rel * tr(G)/d`. Returns `None` when the shifted Gram
/// has no Cholesky (the lambda-0 arm on a singular Gram).
fn fit_with_grams(
    gm: &Grams,
    x: &[f64],
    y: &[f64],
    d: usize,
    rows: usize,
    lambda_rel: f64,
) -> Option<RidgeMap> {
    let mut ym = vec![0f64; d];
    for p in 0..rows {
        for j in 0..d {
            ym[j] += y[p * d + j];
        }
    }
    for v in &mut ym {
        *v /= rows as f64;
    }
    let mut h = vec![0f64; d * d];
    for p in 0..rows {
        for i in 0..d {
            let xc = x[p * d + i] - gm.xm[i];
            for j in 0..d {
                // Transposed cross-Gram: h[j * d + i] = Σ xc_i yc_j. `chol_solve` reads rhs `c`
                // as row `c` of its input, so feeding Hᵀ makes its X = A⁻¹H land transposed and
                // `w[j * d + i] = h[i * d + j]` below is the out-major ridge solution W[j][i].
                h[j * d + i] += xc * (y[p * d + j] - ym[j]);
            }
        }
    }
    let mut a = gm.g.clone();
    let shrink = lambda_rel * gm.trace / d as f64;
    for i in 0..d {
        a[i * d + i] += shrink;
    }
    chol_solve(&mut a, &mut h, d, d)?;
    // `h` now holds Z with `y_j ~ sum_i Z[i][j] * x_i`; store out-major.
    let mut w = vec![0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            w[j * d + i] = h[i * d + j];
        }
    }
    let mut b = vec![0f64; d];
    for j in 0..d {
        let mut s = 0.0;
        for i in 0..d {
            s += w[j * d + i] * gm.xm[i];
        }
        b[j] = ym[j] - s;
    }
    Some(RidgeMap { w, b, lambda_rel })
}

/// The relative mean-squared error of a map on rows `from..to` of `x`/`y`: per-dimension MSEs
/// summed, divided by the summed per-dimension variances of the same rows of `y`.
fn val_relmse(m: &RidgeMap, x: &[f64], y: &[f64], d: usize, from: usize, to: usize) -> f64 {
    let n = (to - from) as f64;
    let mut ym = vec![0f64; d];
    for p in from..to {
        for j in 0..d {
            ym[j] += y[p * d + j];
        }
    }
    for v in &mut ym {
        *v /= n;
    }
    let mut mse = 0.0f64;
    let mut var = 0.0f64;
    let mut out = vec![0f64; d];
    for p in from..to {
        m.apply(&x[p * d..(p + 1) * d], &mut out);
        for j in 0..d {
            let e = out[j] - y[p * d + j];
            mse += e * e;
            var += (y[p * d + j] - ym[j]).powi(2);
        }
    }
    if var > 0.0 { mse / var } else { f64::INFINITY }
}

/// Pick lambda on the inner validation split for one (channel, target) pair; the map is fitted on
/// rows `0..train_n` and scored on rows `train_n..n`.
fn choose_lambda(
    gm: &Grams,
    x: &[f64],
    y: &[f64],
    d: usize,
    train_n: usize,
    n: usize,
) -> Option<(RidgeMap, f64)> {
    let mut best: Option<(RidgeMap, f64)> = None;
    for &lam in &LAMBDA_GRID {
        let Some(m) = fit_with_grams(gm, x, y, d, train_n, lam) else {
            continue;
        };
        let rel = val_relmse(&m, x, y, d, train_n, n);
        if best.as_ref().is_none_or(|(_, b)| rel < *b) {
            best = Some((m, rel));
        }
    }
    best
}

/// Per-trace artefacts the arms need: the token ids, the dense baseline's perplexity, the stored
/// post-`RoPE` key planes, and the pre-`RoPE` key and value rows in f64 real units.
struct TraceData {
    name: &'static str,
    tokens: Vec<u32>,
    base_ppl: f64,
    row: usize,
    /// Stored post-`RoPE` keys, per layer, flat `n * row` Q32 words.
    stored_k: Vec<Vec<i64>>,
    /// Pre-`RoPE` keys in f64 real units, per layer, flat `n * row`.
    pre_k: Vec<Vec<f64>>,
    /// Stored values (never rotated) in f64 real units, per layer, flat `n * row`.
    pre_v: Vec<Vec<f64>>,
}

/// The uniform-share weight of one source in a `sources`-way channel: the registered harness's
/// floor convention (`tests/pool_perplexity.rs`).
fn share(sources: usize) -> i64 {
    (1i64 << 32) / i64::try_from(sources).expect("sources fit")
}

/// Arm 0: the k=1 identity mixture, straight from the registered harness.
fn arm0(base: &KvState, l: usize) -> KvState {
    let channel_of = vec![0usize; l];
    let s = share(l);
    let weights = vec![s; l];
    base.convert_to_pool(1, &channel_of, &weights)
        .expect("k=1 pool")
}

/// Arm 1: `k = L` channels, channel `c` holding source `sources[c]`'s rows exactly (weight `2^32`
/// on one column, no rounding), so consumer `c` reads its best single source's identity KV.
fn arm1(base: &KvState, sources: &[usize]) -> KvState {
    let l = sources.len();
    let channel_of: Vec<usize> = (0..l).collect();
    let mut weights = vec![0i64; l * l];
    for (c, &s) in sources.iter().enumerate() {
        weights[c * l + s] = 1i64 << 32;
    }
    base.convert_to_pool(l, &channel_of, &weights)
        .expect("best-source pool")
}

/// Arm 2: the first `holdout` layers keep their own rows; the rest share one channel holding the
/// uniform identity mixture of layers `holdout..L`.
fn arm2(base: &KvState, l: usize, holdout: usize) -> KvState {
    let channels = holdout + 1;
    let channel_of: Vec<usize> = (0..l).map(|i| i.min(holdout)).collect();
    let mut weights = vec![0i64; channels * l];
    for c in 0..holdout {
        weights[c * l + c] = 1i64 << 32;
    }
    let s = share(l - holdout);
    for i in holdout..l {
        weights[holdout * l + i] = s;
    }
    base.convert_to_pool(channels, &channel_of, &weights)
        .expect("holdout pool")
}

/// Relative identity-KV error of source `s` against consumer `c` on the stored rows: summed
/// squared difference over K and V, divided by the consumer's summed squared magnitude.
fn identity_relerr(t: &TraceData, s: usize, c: usize) -> f64 {
    let n = t.tokens.len();
    let row = t.row;
    let mut num = 0f64;
    let mut den = 0f64;
    for p in 0..n {
        let at = p * row;
        for w in 0..row {
            let k_s = t.stored_k[s][at + w] as f64;
            let k_c = t.stored_k[c][at + w] as f64;
            let v_s = t.pre_v[s][at + w];
            let v_c = t.pre_v[c][at + w];
            num += (k_s - k_c) * (k_s - k_c) + (v_s - v_c) * (v_s - v_c);
            den += k_c * k_c + v_c * v_c;
        }
    }
    if den > 0.0 { num / den } else { f64::INFINITY }
}

/// Arm 1's per-consumer best source (self excluded: the trivial zero-error answer).
fn best_sources(t: &TraceData) -> Vec<usize> {
    let l = t.stored_k.len();
    (0..l)
        .map(|c| {
            let mut best = (f64::INFINITY, usize::MAX);
            for s in 0..l {
                if s == c {
                    continue;
                }
                let e = identity_relerr(t, s, c);
                if e < best.0 {
                    best = (e, s);
                }
            }
            assert!(best.1 != usize::MAX, "no source candidate for layer {c}");
            best.1
        })
        .collect()
}

/// The channel rows for one branch at the pre-`RoPE` boundary: a single source layer's rows, or
/// the exact uniform mean over all layers (the pool's own integer mixture differs from the exact
/// mean by less than one Q32 unit; the map arms build the channel in f64).
fn channel_rows(t: &TraceData, source: Option<usize>, k_branch: bool) -> Vec<f64> {
    let n = t.tokens.len();
    let row = t.row;
    if let Some(s) = source {
        if k_branch {
            t.pre_k[s].clone()
        } else {
            t.pre_v[s].clone()
        }
    } else {
        let layers = t.pre_k.len();
        let mut out = vec![0f64; n * row];
        for l in 0..layers {
            let src: &[f64] = if k_branch { &t.pre_k[l] } else { &t.pre_v[l] };
            let share = 1.0 / layers as f64;
            for i in 0..n * row {
                out[i] += src[i] * share;
            }
        }
        out
    }
}

/// Fit the consumer maps for one direction: sweep candidate single sources (one source shared
/// across the K and V branches, as the pool's one weight table mixes both), compare against the
/// uniform-mean channel on the inner validation split, then refit the winner's maps on the whole
/// fit trace with each map's chosen lambda.
#[allow(
    clippy::type_complexity,
    reason = "the (variant, source, scores, maps) tuple is the arm's own result row"
)]
fn fit_maps(fit: &TraceData) -> (usize, &'static str, f64, f64, Vec<RidgeMap>, Vec<RidgeMap>) {
    let l = fit.pre_k.len();
    let n = fit.tokens.len();
    let d = fit.row;
    let train_n = ((n as f64) * TRAIN_FRACTION) as usize;

    // The uniform-mean channel: one Gram per branch, shared across consumers.
    let chan_k_u = channel_rows(fit, None, true);
    let chan_v_u = channel_rows(fit, None, false);
    let gm_k_u = build_grams(&chan_k_u, d, train_n);
    let gm_v_u = build_grams(&chan_v_u, d, train_n);
    let mut uniform_score = 0f64;
    let mut uniform_lams: Vec<f64> = Vec::new();
    for c in 0..l {
        for (gm, x, y) in [
            (&gm_k_u, &chan_k_u, &fit.pre_k[c]),
            (&gm_v_u, &chan_v_u, &fit.pre_v[c]),
        ] {
            let Some((m, rel)) = choose_lambda(gm, x, y, d, train_n, n) else {
                panic!("uniform-channel fit refused at layer {c}");
            };
            uniform_score += rel;
            uniform_lams.push(m.lambda_rel);
        }
    }

    // The candidate single-source sweep: one Gram per candidate per branch.
    let mut best = (f64::INFINITY, usize::MAX, Vec::<f64>::new());
    for s in 0..l {
        let src_k = channel_rows(fit, Some(s), true);
        let src_v = channel_rows(fit, Some(s), false);
        let gm_k = build_grams(&src_k, d, train_n);
        let gm_v = build_grams(&src_v, d, train_n);
        let mut score = 0f64;
        let mut lams: Vec<f64> = Vec::new();
        for c in 0..l {
            for (gm, x, y) in [
                (&gm_k, &src_k, &fit.pre_k[c]),
                (&gm_v, &src_v, &fit.pre_v[c]),
            ] {
                let Some((m, rel)) = choose_lambda(gm, x, y, d, train_n, n) else {
                    panic!("source-{s} fit refused at layer {c}");
                };
                score += rel;
                lams.push(m.lambda_rel);
            }
        }
        if score < best.0 {
            best = (score, s, lams);
        }
    }
    let (single_score, s_star, single_lams) = best;
    let variant = if single_score <= uniform_score {
        "single-source"
    } else {
        "uniform-mean"
    };
    let lams = if variant == "single-source" {
        single_lams
    } else {
        uniform_lams
    };

    // Refit the winner's maps on the whole fit trace, lambda per map as chosen on the split.
    let (chan_k, chan_v) = if variant == "single-source" {
        (
            channel_rows(fit, Some(s_star), true),
            channel_rows(fit, Some(s_star), false),
        )
    } else {
        (chan_k_u, chan_v_u)
    };
    let gm_k_f = build_grams(&chan_k, d, n);
    let gm_v_f = build_grams(&chan_v, d, n);
    let mut k_maps = Vec::with_capacity(l);
    let mut v_maps = Vec::with_capacity(l);
    for c in 0..l {
        let mk = fit_with_grams(&gm_k_f, &chan_k, &fit.pre_k[c], d, n, lams[c * 2])
            .expect("refit k map");
        let mv = fit_with_grams(&gm_v_f, &chan_v, &fit.pre_v[c], d, n, lams[c * 2 + 1])
            .expect("refit v map");
        k_maps.push(mk);
        v_maps.push(mv);
    }
    (s_star, variant, single_score, uniform_score, k_maps, v_maps)
}

/// Build the scored cache for one map arm: the channel comes from the scored trace's own
/// pre-`RoPE` rows (the pool is built per context), the maps are the fit trace's, keys are
/// re-rotated with the engine's own table, values are stored unrotated.
fn mapped_cache(
    scored: &TraceData,
    source: Option<usize>,
    k_maps: &[RidgeMap],
    v_maps: &[RidgeMap],
    table: &RopeTable,
    cfg: &EngineConfig,
) -> KvState {
    let l = cfg.n_layer;
    let n = scored.tokens.len();
    let row = scored.row;
    let chan_k = channel_rows(scored, source, true);
    let chan_v = channel_rows(scored, source, false);
    let mut kv = KvState::new(l, cfg.n_head, cfg.n_head_kv, cfg.head_dim, n).expect("mapped cache");
    let mut kout = vec![0f64; row];
    let mut vout = vec![0f64; row];
    for p in 0..n {
        for c in 0..l {
            k_maps[c].apply(&chan_k[p * row..(p + 1) * row], &mut kout);
            v_maps[c].apply(&chan_v[p * row..(p + 1) * row], &mut vout);
            let mut kw: Vec<i64> = kout.iter().map(|&v| f2w(v)).collect();
            table
                .rotate_one(&mut kw, p as u32)
                .expect("rotate mapped key");
            let vw: Vec<i64> = vout.iter().map(|&v| f2w(v)).collect();
            kv.append(c, &kw, &vw).expect("append mapped row");
        }
    }
    kv
}

#[test]
#[ignore = "needs a GGUF checkpoint; run on the build box with APEIRON_PPL_MODEL"]
fn arm0_registered_fixture_reproduction() {
    std::env::set_var("APEIRON_KV_CARRIER", "q32");
    let checkpoint = std::env::var("APEIRON_PPL_MODEL").expect("APEIRON_PPL_MODEL");
    let ids = "tests/fixtures/qwen05b-prompts.ids";
    let tokens = read_ids(ids, 128);
    let engine = Engine::open(&checkpoint).expect("open checkpoint");
    let cfg = &engine.config;
    println!(
        "checkpoint: {checkpoint} arch={} n_layer={} n_head={} n_head_kv={} head_dim={}",
        cfg.architecture, cfg.n_layer, cfg.n_head, cfg.n_head_kv, cfg.head_dim
    );
    let mut base = KvState::new(
        cfg.n_layer,
        cfg.n_head,
        cfg.n_head_kv,
        cfg.head_dim,
        tokens.len(),
    )
    .expect("baseline cache");
    let (base_nll, _, _) = run_pass(&engine, &mut base, &tokens, false, None, None);
    let base_ppl = ppl_of(base_nll, tokens.len());
    let mut pool = arm0(&base, cfg.n_layer);
    let (pool_nll, _, _) = run_pass(&engine, &mut pool, &tokens, true, None, None);
    let pool_ppl = ppl_of(pool_nll, tokens.len());
    let ratio = pool_ppl / base_ppl;
    println!(
        "ARM0 fixture tokens={} base_ppl={base_ppl:.6} pool_ppl={pool_ppl:.6} ratio={ratio:.1} registered_ratio=32228",
        tokens.len()
    );
    assert!(
        (16_114.0..=64_456.0).contains(&ratio),
        "arm 0 did not reproduce the registered ratio within a factor of 2: {ratio:.1}"
    );
}

#[test]
#[ignore = "needs a checkpoint, two tokenised traces and scratch space; run on the build box"]
fn kvpool_arms() {
    std::env::set_var("APEIRON_KV_CARRIER", "q32");
    let checkpoint = std::env::var("APEIRON_PPL_MODEL").expect("APEIRON_PPL_MODEL");
    let tmp = std::env::var("APEIRON_KVPOOL_TMP").unwrap_or_else(|_| String::from("/tmp"));
    let want: usize = std::env::var("APEIRON_KVPOOL_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048);
    let engine = Engine::open(&checkpoint).expect("open checkpoint");
    let table = engine.rope_table().expect("rope table");
    let cfg = &engine.config;
    let adjacent = cfg.architecture == "llama";
    let turns: Vec<u64> = table.turns().to_vec();
    println!(
        "checkpoint: {checkpoint} arch={} n_layer={} n_head={} n_head_kv={} head_dim={} rot_dims={} rope_theta={} vocab={} adjacent_pairs={}",
        cfg.architecture,
        cfg.n_layer,
        cfg.n_head,
        cfg.n_head_kv,
        cfg.head_dim,
        cfg.rot_dims,
        cfg.rope_theta.to_f64(),
        cfg.vocab_size,
        adjacent
    );
    assert_eq!(
        cfg.rot_dims, cfg.head_dim,
        "the map arms need full-head rope"
    );
    assert_eq!(turns.len(), cfg.rot_dims / 2, "turn table width");

    // Each trace: dense baseline on a file-backed cache (stage 0; stage 1 re-reads the stage-0
    // meta file), parse the planes, gate on the rope round trip, then (stage 0) arms 0-2 against
    // that trace's own baseline.
    let (stage_name, do_baselines, do_maps) = stage();
    println!("STAGE {stage_name}");
    let mut traces: Vec<TraceData> = Vec::new();
    let mut logits_paths: Vec<String> = Vec::new();
    for (name, ids) in TRACES {
        let tokens = read_ids(ids, want);
        let n = tokens.len();
        let row = cfg.n_head_kv * cfg.head_dim;
        let cache_path = format!("{tmp}/base-{name}.kvcache");
        let logits_path = format!("{tmp}/base-{name}.logits");
        let meta_path = format!("{tmp}/base-{name}.meta");
        let mut kv = if do_baselines
            && !std::path::Path::new(&meta_path).exists()
        {
            Some(
                KvState::with_file(
                    &cache_path,
                    cfg.n_layer,
                    cfg.n_head,
                    cfg.n_head_kv,
                    cfg.head_dim,
                    n,
                )
                .expect("baseline cache file"),
            )
        } else {
            None
        };
        let base_ppl = if let Some(k) = kv.as_mut() {
            let (nll, secs, _) = run_pass(&engine, k, &tokens, false, Some(&logits_path), None);
            k.sync_file().expect("sync cache file");
            let ppl = ppl_of(nll, n);
            println!(
                "BASE trace={name} ids={ids} tokens={n} ppl={ppl:.6} nll={nll:.6} wall={secs:.3} per1000tok={:.3}",
                secs * 1000.0 / n as f64
            );
            std::fs::write(
                &meta_path,
                format!("ppl={ppl:.9} nll={nll:.9} tokens={n}\n"),
            )
            .expect("write meta");
            ppl
        } else {
            let meta = std::fs::read_to_string(&meta_path)
                .expect("stage-0 meta file (rerun stage 0 after deleting the tmp dir)");
            let ppl: f64 = meta
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .trim_start_matches("ppl=")
                .parse()
                .expect("meta ppl");
            println!("REUSE trace={name} stage-0 meta: {meta}");
            ppl
        };
        let (stored_k, stored_v) = parse_planes(&cache_path, cfg.n_layer, row, n, n);
        let mut pre_k = Vec::with_capacity(cfg.n_layer);
        let mut pre_v = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let mut pk = vec![0f64; n * row];
            for p in 0..n {
                let at = p * row;
                inverse_rope_row(
                    &stored_k[l][at..at + row],
                    p as u32,
                    &mut pk[at..at + row],
                    cfg.rot_dims,
                    adjacent,
                    &turns,
                );
            }
            pre_k.push(pk);
            pre_v.push(stored_v[l].iter().map(|&w| w2f(w)).collect());
        }
        let worst = rope_roundtrip_check(&stored_k, n, row, cfg.rot_dims, adjacent, &turns, &table);
        println!("ROPE-ROUNDTRIP trace={name} worst_rel={worst:.3e}");
        assert!(
            worst < 1e-6,
            "rope inverse does not match the engine's forward: {worst:.3e}"
        );
        let t = TraceData {
            name,
            tokens,
            base_ppl,
            row,
            stored_k,
            pre_k,
            pre_v,
        };

        if let Some(k) = kv.as_ref() {
            let mut pool = arm0(k, cfg.n_layer);
            let (nll, secs, diff) = run_pass(
                &engine,
                &mut pool,
                &t.tokens,
                true,
                None,
                Some(&logits_path),
            );
            println!(
                "ARM 0 k=1-identity trace={name} fit={name} score={name} ppl={:.6} ratio={:.3} maxd={} meand={:.1} wall={secs:.3}",
                ppl_of(nll, n),
                ppl_of(nll, n) / base_ppl,
                diff.max,
                diff.sum / diff.n as f64,
            );

            let sources = best_sources(&t);
            println!("SRC arm1 trace={name} sources={sources:?}");
            let mut pool = arm1(k, &sources);
            let (nll, secs, diff) = run_pass(
                &engine,
                &mut pool,
                &t.tokens,
                true,
                None,
                Some(&logits_path),
            );
            println!(
                "ARM 1 best-single-source trace={name} fit={name} score={name} ppl={:.6} ratio={:.3} maxd={} meand={:.1} wall={secs:.3}",
                ppl_of(nll, n),
                ppl_of(nll, n) / base_ppl,
                diff.max,
                diff.sum / diff.n as f64,
            );

            for holdout in [1usize, 2] {
                let mut pool = arm2(k, cfg.n_layer, holdout);
                let (nll, secs, diff) = run_pass(
                    &engine,
                    &mut pool,
                    &t.tokens,
                    true,
                    None,
                    Some(&logits_path),
                );
                println!(
                    "ARM 2 holdout={holdout} trace={name} fit={name} score={name} ppl={:.6} ratio={:.3} maxd={} meand={:.1} wall={secs:.3}",
                    ppl_of(nll, n),
                    ppl_of(nll, n) / base_ppl,
                    diff.max,
                    diff.sum / diff.n as f64,
                );
            }
        }

        traces.push(t);
        logits_paths.push(logits_path);
        drop(kv);
    }

    // Arms 3 and 4, both directions: fit on one trace, score on it (arm 3, in-sample) and on the
    // other trace (arm 4, held-out; the only arm that counts for a default).
    if do_maps {
        for fi in 0..2 {
            let (s_star, variant, single_score, uniform_score, k_maps, v_maps) =
                fit_maps(&traces[fi]);
            println!(
                "MAP fit={} source={} variant={} val_single={single_score:.4} val_uniform={uniform_score:.4} n={} train={}",
                traces[fi].name,
                s_star,
                variant,
                traces[fi].tokens.len(),
                ((traces[fi].tokens.len() as f64) * TRAIN_FRACTION) as usize
            );
            let source = if variant == "single-source" {
                Some(s_star)
            } else {
                None
            };
            for si in [fi, 1 - fi] {
                let scored = &traces[si];
                let mut kv = mapped_cache(scored, source, &k_maps, &v_maps, &table, cfg);
                let (nll, secs, diff) = run_pass(
                    &engine,
                    &mut kv,
                    &scored.tokens,
                    true,
                    None,
                    Some(&logits_paths[si]),
                );
                let arm = if si == fi { "3" } else { "4" };
                println!(
                    "ARM {arm} maps fit={} score={} variant={variant} source={s_star} ppl={:.6} ratio={:.3} maxd={} meand={:.1} wall={secs:.3}",
                    traces[fi].name,
                    scored.name,
                    ppl_of(nll, scored.tokens.len()),
                    ppl_of(nll, scored.tokens.len()) / scored.base_ppl,
                    diff.max,
                    diff.sum / diff.n as f64,
                );
            }
        }
    }
}
