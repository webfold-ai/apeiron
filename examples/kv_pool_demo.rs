//! The KV-pool demonstration of Orca item 357: greedy generation on the per-layer cache and on
//! the cross-layer pool, measured from the run itself.
//!
//! Run (the static mixture converts in the Q32.32 carrier only, so the dial is required):
//!
//! ```sh
//! APEIRON_KV_CARRIER=q32 cargo run --release --locked --example kv_pool_demo -- \
//!   --gguf <file.gguf> --prompt-ids tests/fixtures/qwen05b-book-prompt.ids \
//!   --context 16384 --n 128 --checkpoints 128,256,512,1024,2048,4096,8192,16384 --out <dir>
//! ```
//!
//! Five greedy decodes of the same prompt, `--n` tokens each, every choice `argmax_fixed` over the
//! step's Q32.32 logits, every step read through `step_logits_state` so the logit vectors compare
//! word for word:
//!
//! - `baseline`: the per-layer cache (`k = n_layer`). Each step appends its row and attends over
//!   the whole prefix including that row.
//! - `identity`: the cross-layer pool at `k = n_layer`, the identity router of
//!   `KvState::convert_to_pool`. The pool on main is read-only, so a decode that feeds its own
//!   tokens back takes their per-layer rows from a *shadow* cache (the baseline forward pass over
//!   the pooled decode's prefix), converted again before every read. The control reproduces the
//!   baseline's logits and tokens word for word or the step that diverges is named.
//! - `k1`: the same read at `k = 1`, uniform static weights over the `n_layer` source layers. The
//!   weights are untrained; the output is expected to degrade.
//! - `identity-alone`, `k1-alone`: only the pool converted from the prompt is kept. Every decode
//!   step re-reads it at the frozen last prompt position and writes nothing (the pool refuses
//!   appends), so the position does not advance and the decode rows are absent.
//!
//! The shadow and the per-step conversion stand in for the online write item 327 leaves unproved.
//! They cost a baseline-sized cache and one conversion per token, so `identity` and `k1`
//! demonstrate the read, not a memory win; the `-alone` decodes hold the pool's bytes alone.
//!
//! Measured, per decode: the tokens, the seconds per step, and the largest logit difference
//! against the baseline. Measured, per cache: `bytes_per_position × capacity` beside the `RssAnon`
//! rise of the allocation, read from `/proc/self/status` (the Q32 planes are written at
//! construction, so a cache is resident at full capacity from allocation). `--checkpoints`
//! allocates a baseline cache, its identity pool and its `k = 1` pool at each listed capacity and
//! records the same two numbers; the list must be strictly ascending, and doubling keeps every
//! plane above the allocator's mmap threshold so each probe's rise is its own.
//!
//! Domain: `APEIRON_KV_CARRIER=q32`; a checkpoint whose layers are all softmax attention (the
//! shadow carries no affine state); `context + n` at most the checkpoint's `context_length`;
//! prompt ids below the vocabulary; at least two prompt ids. Refusals are returned as errors,
//! never clamped.
//!
//! Cost: one prefill of `context - 1` tokens; `5 · n` engine steps over about `context` rows; the
//! shadow-fed decodes add `n` engine steps and `n` pool conversions each. A conversion is
//! `O(k · n_layer · rows · n_head_kv · head_dim)`.

#![allow(
    clippy::cast_precision_loss,
    reason = "byte and token counts and seconds are read as f64 for the displayed ratios"
)]

use apeiron::engine::loader::Engine;
use apeiron::engine::{argmax_fixed, DecodeState, KernelMode, KvState, MixerKind};
use apeiron::format::gguf::{GVal, Gguf, GgufHeader};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fmt::Write as _;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

type BoxResult<T> = Result<T, Box<dyn Error>>;

const PROMPT_TAIL_CHARS: usize = 600;
const BASELINE: &str = "baseline";

struct Args {
    gguf: String,
    prompt_ids: PathBuf,
    context: usize,
    n: usize,
    kernel: KernelMode,
    checkpoints: Vec<usize>,
    out: PathBuf,
    tag: String,
}

fn parse_args() -> BoxResult<Args> {
    let mut a = Args {
        gguf: String::new(),
        prompt_ids: PathBuf::new(),
        context: 16_384,
        n: 128,
        kernel: KernelMode::Q8Act,
        checkpoints: Vec::new(),
        out: PathBuf::new(),
        tag: String::from("run"),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--gguf" => a.gguf = val()?,
            "--prompt-ids" => a.prompt_ids = PathBuf::from(val()?),
            "--context" => a.context = val()?.parse()?,
            "--n" => a.n = val()?.parse()?,
            "--checkpoints" => {
                a.checkpoints = val()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()?;
            }
            "--kernel" => {
                a.kernel = match val()?.as_str() {
                    "exact" => KernelMode::Exact,
                    "q8act" => KernelMode::Q8Act,
                    other => return Err(format!("--kernel is q8act|exact, got {other:?}").into()),
                }
            }
            "--out" => a.out = PathBuf::from(val()?),
            "--tag" => a.tag = val()?,
            other => return Err(format!("unknown argument {other:?}").into()),
        }
    }
    if a.gguf.is_empty() {
        return Err("--gguf is required".into());
    }
    if a.prompt_ids.as_os_str().is_empty() {
        return Err("--prompt-ids is required".into());
    }
    if a.out.as_os_str().is_empty() {
        return Err("--out is required".into());
    }
    if a.checkpoints.is_empty() {
        a.checkpoints = vec![128, 256, 512, 1024, 2048, 4096, 8192, 16_384];
    }
    if a.checkpoints.contains(&0) || a.checkpoints.windows(2).any(|w| w[0] >= w[1]) {
        return Err(
            "--checkpoints must be positive and strictly ascending; doubling keeps every probe's planes above the allocator's mmap threshold"
                .into(),
        );
    }
    if a.context < 2 || a.n == 0 {
        return Err("--context must be at least 2 and --n at least 1".into());
    }
    Ok(a)
}

/// One `demo.<key> <value>` line on stdout; the report script reads these and nothing else.
fn out(key: &str, value: impl std::fmt::Display) {
    println!("demo.{key} {value}");
}

/// `path` with the home directory replaced by `~`, so a log carries no home path.
fn tilde(path: &str) -> String {
    std::env::var("HOME")
        .ok()
        .and_then(|home| path.strip_prefix(&home).map(|rest| format!("~{rest}")))
        .unwrap_or_else(|| path.to_owned())
}

/// The SHA-256 of `path`'s bytes, lower-case hex, and the byte count.
///
/// # Complexity
///
/// `O(file bytes)` time, `O(1)` space beyond the 1 MiB read buffer.
fn sha256_file(path: &Path) -> BoxResult<(String, u64)> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut len = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        len += u64::try_from(n)?;
    }
    Ok((hex(&h.finalize()), len))
}

/// Lower-case hex of `bytes`.
fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(2 * bytes.len());
    for &b in bytes {
        write!(s, "{b:02x}").expect("a String takes its own fmt");
    }
    s
}

/// Return the allocator's free pages to the kernel before a sample (glibc `malloc_trim`), so the
/// rise between two samples is what was allocated and is still held between them, not a block the
/// allocator kept from an earlier, freed cache. A no-op off Linux.
fn trim() {
    #[cfg(target_os = "linux")]
    // SAFETY: `malloc_trim` reads its argument and the allocator's own state, nothing of ours.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// This process's resident set from `/proc/self/status`, in KiB; zeros where the file is absent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Rss {
    vm: u64,
    anon: u64,
    file: u64,
}

fn rss() -> Rss {
    trim();
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    Rss {
        vm: kib(&status, "VmRSS:"),
        anon: kib(&status, "RssAnon:"),
        file: kib(&status, "RssFile:"),
    }
}

/// The KiB figure of the line that starts with `key`, or `0`.
fn kib(status: &str, key: &str) -> u64 {
    status
        .lines()
        .find_map(|l| l.strip_prefix(key))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|first| first.parse().ok())
        .unwrap_or(0)
}

fn kib_delta(a: u64, b: u64) -> i64 {
    i64::try_from(a).unwrap_or(i64::MAX) - i64::try_from(b).unwrap_or(i64::MAX)
}

/// One `demo.bytes` line: `bytes_per_position × capacity` beside the `RssAnon` rise, in bytes,
/// that the allocation between the two samples caused.
fn log_bytes(label: &str, capacity: usize, bpp: usize, before: Rss, after: Rss) {
    out(
        "bytes",
        format!(
            "label={label} capacity={capacity} accounting={} rss_anon_delta={} vm_rss_delta={} rss_anon_kib={} rss_file_kib={}",
            bpp.saturating_mul(capacity),
            kib_delta(after.anon, before.anon) * 1024,
            kib_delta(after.vm, before.vm) * 1024,
            after.anon,
            after.file
        ),
    );
}

/// The inverse of the byte-level BPE byte-to-unicode map of GPT-2 (Radford et al. 2019): entry
/// `c` is the byte a piece's character with code point `c` stands for. The printable Latin-1
/// bytes stand for themselves; the other 68 bytes are written as the code points `256..=323`.
fn gpt2_byte_map() -> [Option<u8>; 324] {
    let mut map = [None; 324];
    let direct: Vec<u8> = (33u8..=126).chain(161..=172).chain(174..=255).collect();
    for &b in &direct {
        map[usize::from(b)] = Some(b);
    }
    let mut n = 0usize;
    for b in 0u8..=255 {
        if !direct.contains(&b) {
            map[256 + n] = Some(b);
            n += 1;
        }
    }
    map
}

/// The `tokenizer.ggml.tokens` string array of a GGUF header, the pieces in id order.
fn pieces(h: &GgufHeader) -> Option<Vec<String>> {
    let GVal::Arr(_, vals) = h.meta("tokenizer.ggml.tokens")? else {
        return None;
    };
    Some(
        vals.iter()
            .map(|v| String::from_utf8_lossy(v.as_bytes().unwrap_or(&[])).into_owned())
            .collect(),
    )
}

/// The text of `ids` over the GGUF's own pieces: each character is mapped back to its byte and
/// the bytes are decoded as UTF-8, lossy.
///
/// # Complexity
///
/// `O(total piece characters)` time, `O(result)` space.
fn detokenize(pieces: &[String], map: &[Option<u8>; 324], ids: &[u32]) -> BoxResult<String> {
    let mut bytes = Vec::new();
    for &id in ids {
        let at = usize::try_from(id).map_err(|_| "a token id outside usize")?;
        let piece = pieces.get(at).ok_or("a token id outside the vocabulary")?;
        for c in piece.chars() {
            let b = map
                .get(c as usize)
                .and_then(|m| *m)
                .ok_or("a piece character outside the byte-level BPE map")?;
            bytes.push(b);
        }
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// A static pool's channel count, layer→channel map and Q32.32 weights.
struct PoolSpec {
    k: usize,
    channel_of: Vec<usize>,
    weights: Vec<i64>,
}

impl PoolSpec {
    fn convert(&self, kv: &KvState) -> BoxResult<KvState> {
        kv.convert_to_pool(self.k, &self.channel_of, &self.weights)
            .map_err(|e| format!("pool conversion (k = {}): {e:?}", self.k).into())
    }
}

/// The static pool of `k` channels over `l` layers: layer `ℓ` reads channel `ℓ mod k`, and a
/// channel's row is the mean of its source layers' rows, the Q32.32 weight `2³² ÷ |sources|`
/// floored. `k == l` is the identity router.
fn uniform_pool(l: usize, k: usize) -> PoolSpec {
    let channel_of: Vec<usize> = (0..l).map(|i| i % k).collect();
    let mut weights = vec![0i64; k * l];
    for c in 0..k {
        let sources: Vec<usize> = (0..l).filter(|&i| i % k == c).collect();
        let share =
            (1i64 << 32) / i64::try_from(sources.len()).expect("layer c is a source of channel c");
        for i in sources {
            weights[c * l + i] = share;
        }
    }
    PoolSpec {
        k,
        channel_of,
        weights,
    }
}

/// Two logit vectors' agreement over a decode: the largest absolute word difference seen and the
/// first step that differs.
#[derive(Debug, Default)]
struct Agree {
    max: Option<i64>,
    first: Option<usize>,
}

impl Agree {
    fn note(&mut self, t: usize, got: &[i64], want: &[i64]) {
        let diff = logit_diff(got, want);
        if self.max.is_none_or(|m| m < diff) {
            self.max = Some(diff);
        }
        if diff != 0 && self.first.is_none() {
            self.first = Some(t);
        }
    }
}

/// The largest absolute word difference of two logit vectors; `i64::MAX` when their lengths
/// differ.
///
/// # Complexity
///
/// `O(len)` time, `O(1)` space.
fn logit_diff(a: &[i64], b: &[i64]) -> i64 {
    if a.len() != b.len() {
        return i64::MAX;
    }
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (i128::from(x) - i128::from(y)).abs())
        .max()
        .and_then(|m| i64::try_from(m).ok())
        .unwrap_or(i64::MAX)
}

/// One decode's record: the tokens it chose, the seconds per step (`aux` the part of a step that
/// is not the pooled read: the shadow step and the conversion), and its agreement with the
/// baseline's logits. The baseline keeps its logits for the others to compare against.
#[derive(Debug, Default)]
struct Decode {
    name: String,
    tokens: Vec<u32>,
    step_secs: Vec<f64>,
    aux_secs: Vec<f64>,
    agree: Agree,
    logits: Vec<Vec<i64>>,
}

impl Decode {
    fn ms_per_token(&self, with_aux: bool) -> f64 {
        let read: f64 = self.step_secs.iter().sum();
        let aux: f64 = self.aux_secs.iter().sum();
        1000.0 * (if with_aux { read + aux } else { read }) / self.tokens.len() as f64
    }

    /// The first step whose token differs from `base`'s.
    fn first_divergent_token(&self, base: &Decode) -> Option<usize> {
        self.tokens
            .iter()
            .zip(&base.tokens)
            .position(|(a, b)| a != b)
    }
}

/// Greedy decode of `n` tokens: step `t` calls `step(t, prev)` for the step's logits and the
/// seconds to book as auxiliary, chooses `argmax_fixed`, and feeds the token back. `last` is the
/// token step `0` reads. With `base`, every step's logits are compared with `base[t]`; without,
/// the logits are kept.
///
/// # Complexity
///
/// `n` calls of `step`; `O(n · vocab)` kept logits without `base`.
fn decode_with(
    name: &str,
    n: usize,
    last: u32,
    base: Option<&[Vec<i64>]>,
    mut step: impl FnMut(usize, u32) -> BoxResult<(Vec<i64>, f64)>,
) -> BoxResult<Decode> {
    let mut d = Decode {
        name: name.to_owned(),
        tokens: Vec::with_capacity(n),
        step_secs: Vec::with_capacity(n),
        aux_secs: Vec::with_capacity(n),
        agree: Agree::default(),
        logits: Vec::with_capacity(if base.is_none() { n } else { 0 }),
    };
    let mut prev = last;
    for t in 0..n {
        let t0 = Instant::now();
        let (logits, aux) = step(t, prev)?;
        let secs = t0.elapsed().as_secs_f64();
        let tok = argmax_fixed(&logits).map_err(|e| format!("sampler: {e:?}"))?;
        if let Some(want) = base.and_then(|b| b.get(t)) {
            d.agree.note(t, &logits, want);
        } else if base.is_none() {
            d.logits.push(logits);
        }
        d.tokens.push(tok);
        d.step_secs.push((secs - aux).max(0.0));
        d.aux_secs.push(aux);
        prev = tok;
    }
    Ok(d)
}

/// The run's fixed inputs.
struct Setup<'a> {
    engine: &'a Engine,
    mode: KernelMode,
    ids: &'a [u32],
    /// The prompt's last token: its row is written by decode step `0`, not by the prefill.
    last: usize,
    n: usize,
    /// `k = n_layer`, the identity router.
    whole: PoolSpec,
    /// `k = 1`, the uniform mixture.
    one: PoolSpec,
}

/// Two decodes over a small prefix of the prompt: `next_token_state` (the greedy path of the
/// `generate` example) against `step_logits_state` and `argmax_fixed` (this demo's read), and the
/// block prefill's last column against the single step that writes it. A disagreement names the
/// step. The decodes also touch every weight page and both heads before the first RSS sample.
///
/// # Complexity
///
/// `O(context + 2 · n)` engine steps.
fn head_check(s: &Setup, context: usize, n: usize) -> BoxResult<()> {
    let context = context.min(s.ids.len());
    let n = n.min(s.n);
    let mut sa = s.engine.state(context + n)?;
    let mut a = vec![s.engine.prefill_state(&mut sa, &s.ids[..context], s.mode)?];
    for _ in 1..n {
        let prev = *a.last().ok_or("no token")?;
        a.push(s.engine.next_token_state(&mut sa, prev, s.mode)?);
    }
    let mut sb = s.engine.state(context + n)?;
    let _ = s
        .engine
        .prefill_state(&mut sb, &s.ids[..context - 1], s.mode)?;
    let mut b = Vec::with_capacity(n);
    let mut prev = s.ids[context - 1];
    for _ in 0..n {
        let logits = s.engine.step_logits_state(&mut sb, prev, s.mode)?;
        prev = argmax_fixed(&logits).map_err(|e| format!("sampler: {e:?}"))?;
        b.push(prev);
    }
    let first = a.iter().zip(&b).position(|(x, y)| x != y);
    out(
        "headcheck",
        format!(
            "context={context} tokens={n} identical={} first_divergence={first:?}",
            a == b
        ),
    );
    Ok(())
}

/// The bytes sweep: at each capacity, a baseline cache with every position written, its identity
/// pool and its `k = 1` pool are allocated in turn and their accounting and `RssAnon` rise
/// recorded. The rows are zeros: the sweep measures bytes, not attention.
///
/// # Complexity
///
/// `O(Σ c · n_layer · n_head_kv · head_dim)` allocated and touched, one capacity at a time.
fn bytes_sweep(s: &Setup, checkpoints: &[usize]) -> BoxResult<()> {
    let (layers, kv, hd) = (
        s.engine.config.n_layer,
        s.engine.config.n_head_kv,
        s.engine.config.head_dim,
    );
    let row = vec![0i64; kv * hd];
    for &c in checkpoints {
        let b0 = rss();
        let mut probe = s.engine.decode_state(c)?;
        let b1 = rss();
        log_bytes("sweep-baseline", c, probe.bytes_per_position(), b0, b1);
        for _ in 0..c {
            for layer in 0..layers {
                probe
                    .append(layer, &row, &row)
                    .map_err(|e| format!("filling the probe: {e:?}"))?;
            }
        }
        let i0 = rss();
        let identity = s.whole.convert(&probe)?;
        let i1 = rss();
        log_bytes("sweep-identity", c, identity.bytes_per_position(), i0, i1);
        let k0 = rss();
        let one = s.one.convert(&probe)?;
        let k1 = rss();
        log_bytes("sweep-k1", c, one.bytes_per_position(), k0, k1);
    }
    Ok(())
}

/// Prefill `ids[..last]` into `master`, one `prefill_state` per `[from, to)` of `bounds`, logging
/// each chunk's seconds and returning the total.
///
/// # Complexity
///
/// `last` engine positions; the attention over them is `O(n_layer · n_head · last² · head_dim)`.
fn prefill(s: &Setup, master: &mut DecodeState, bounds: &[usize]) -> BoxResult<f64> {
    let t0 = Instant::now();
    let mut from = 0usize;
    for &to in bounds {
        let tc = Instant::now();
        let _ = s.engine.prefill_state(master, &s.ids[from..to], s.mode)?;
        out(
            "prefill",
            format!(
                "from={from} to={to} seconds={:.3}",
                tc.elapsed().as_secs_f64()
            ),
        );
        from = to;
    }
    Ok(t0.elapsed().as_secs_f64())
}

/// The pool-alone decode `name`: the shadow (a copy of the prompt state) absorbs the prompt's
/// last token, the pool is converted once, and every step is read from it frozen at `last`. The
/// position does not advance and no decode row is written, because the pool refuses appends.
/// Step `0` is the baseline's step `0`.
///
/// Returns the decode and the pool's accounting at full capacity.
///
/// # Complexity
///
/// One shadow step, one conversion, `n` pooled steps over `last + 1` rows; `O(k · cap · row)`
/// space for the pool.
fn decode_alone(
    s: &Setup,
    master: &DecodeState,
    spec: &PoolSpec,
    name: &str,
    base: &Decode,
    cap: usize,
) -> BoxResult<(Decode, usize)> {
    let mut shadow = master.clone();
    let _ = s
        .engine
        .step_logits_state(&mut shadow, s.ids[s.last], s.mode)?;
    let r0 = rss();
    let pool = spec.convert(&shadow.kv)?;
    let r1 = rss();
    log_bytes(
        &format!("pool-{name}"),
        cap,
        pool.bytes_per_position(),
        r0,
        r1,
    );
    let bpp = pool.bytes_per_position();
    let mut st = s.engine.state_with_kv(pool);
    st.kv.set_frozen_position(s.last);
    let d = decode_with(name, s.n, s.ids[s.last], Some(&base.logits), |_, prev| {
        Ok((s.engine.step_logits_state(&mut st, prev, s.mode)?, 0.0))
    })?;
    Ok((d, bpp * cap))
}

/// The shadow-fed pooled decode `name`: at every step `t` the shadow first absorbs the step's
/// token (the baseline forward pass over the pooled decode's prefix; its logits are kept for the
/// second comparison), the shadow is converted, and the step is read again from the pool frozen
/// at `last + t`, so it attends over `0..=last + t` including its own converted row, at its own
/// position.
///
/// Returns the decode, the pool's accounting at full capacity, and the pooled logits' agreement
/// with the shadow's (the identity control's second comparison).
///
/// # Complexity
///
/// `n` shadow steps, `n` conversions of `O(k · n_layer · (last + t) · n_head_kv · head_dim)`,
/// `n` pooled steps; the pool is `O(k · cap · row)` in space, allocated per step.
fn decode_pooled(
    s: &Setup,
    master: &DecodeState,
    spec: &PoolSpec,
    name: &str,
    base: &Decode,
    cap: usize,
) -> BoxResult<(Decode, usize, Agree)> {
    let mut shadow = master.clone();
    let mut vs_shadow = Agree::default();
    let mut pool_bpp = 0usize;
    let d = decode_with(name, s.n, s.ids[s.last], Some(&base.logits), |t, prev| {
        let t0 = Instant::now();
        let shadow_logits = s.engine.step_logits_state(&mut shadow, prev, s.mode)?;
        let r0 = rss();
        let pool = spec.convert(&shadow.kv)?;
        let r1 = rss();
        if t == 0 {
            pool_bpp = pool.bytes_per_position();
            log_bytes(&format!("pool-{name}"), cap, pool_bpp, r0, r1);
        }
        let aux = t0.elapsed().as_secs_f64();
        let mut st = s.engine.state_with_kv(pool);
        st.kv.set_frozen_position(s.last + t);
        let logits = s.engine.step_logits_state(&mut st, prev, s.mode)?;
        vs_shadow.note(t, &logits, &shadow_logits);
        Ok((logits, aux))
    })?;
    Ok((d, pool_bpp * cap, vs_shadow))
}

/// One `demo.decode` line: the tokens, the seconds per step and per token, the cache's
/// accounting, and the agreement with the baseline.
fn log_decode(d: &Decode, base: &Decode, kv_bytes: usize) {
    out(
        "decode",
        format!(
            "name={} tokens={} step_seconds={:.3} aux_seconds={:.3} ms_per_token={:.3} ms_per_token_with_aux={:.3} logit_max_abs_diff={:?} first_divergent_logit_step={:?} first_divergent_token_step={:?} kv_bytes_accounting={kv_bytes}",
            d.name,
            d.tokens.len(),
            d.step_secs.iter().sum::<f64>(),
            d.aux_secs.iter().sum::<f64>(),
            d.ms_per_token(false),
            d.ms_per_token(true),
            d.agree.max,
            d.agree.first,
            d.first_divergent_token(base)
        ),
    );
}

/// The transcript, the ids and the per-step seconds of every decode, under `dir`, and the
/// generated text on stdout between `demo.text` markers.
fn write_outputs(
    dir: &Path,
    s: &Setup,
    rows: &[(&Decode, String, &str, usize)],
    prompt_tail: &str,
    gguf_hex: &str,
) -> BoxResult<()> {
    std::fs::create_dir_all(dir)?;
    let base = rows[0].0;
    for (d, text, what, kv_bytes) in rows {
        let transcript = format!(
            "# kv_pool_demo decode `{}`: {what}\n\
             # GGUF sha256 {gguf_hex}; prompt context {}; tokens {}; ms per token {:.3} (with the shadow step and conversion: {:.3})\n\
             # logits against the baseline: largest word difference {:?}, first differing step {:?}; the tokens equal the baseline's: {}\n\
             # KV bytes accounted for the cache this decode read: {kv_bytes}\n\
             # --- the prompt, its last {PROMPT_TAIL_CHARS} characters ---\n{prompt_tail}\n\
             # --- generated ---\n{text}\n",
            d.name,
            s.last + 1,
            d.tokens.len(),
            d.ms_per_token(false),
            d.ms_per_token(true),
            d.agree.max,
            d.agree.first,
            d.tokens == base.tokens,
        );
        std::fs::write(dir.join(format!("transcript-{}.txt", d.name)), transcript)?;
        let mut ids = String::with_capacity(8 * d.tokens.len());
        for &t in &d.tokens {
            writeln!(&mut ids, "{t}").expect("a String takes its own fmt");
        }
        std::fs::write(dir.join(format!("tokens-{}.txt", d.name)), ids)?;
        let mut steps = String::from("step,read_seconds,aux_seconds\n");
        for (t, (read, aux)) in d.step_secs.iter().zip(&d.aux_secs).enumerate() {
            writeln!(&mut steps, "{t},{read:.6},{aux:.6}").expect("a String takes its own fmt");
        }
        std::fs::write(dir.join(format!("steps-{}.csv", d.name)), steps)?;
        out("text.begin", format!("name={}", d.name));
        println!("{}", text.trim_end_matches('\n'));
        out("text.end", format!("name={}", d.name));
    }
    Ok(())
}

/// The opened checkpoint and the prompt, with the log lines that name them.
struct Loaded {
    engine: Engine,
    pieces: Vec<String>,
    ids: Vec<u32>,
    gguf_hex: String,
    context: usize,
}

fn load(a: &Args) -> BoxResult<Loaded> {
    let carrier = std::env::var("APEIRON_KV_CARRIER").unwrap_or_default();
    if !carrier.eq_ignore_ascii_case("q32") {
        return Err("run with APEIRON_KV_CARRIER=q32: a static mixture converts in the Q32.32 carrier only, and the decodes must share one carrier".into());
    }
    let (gguf_hex, gguf_len) = sha256_file(Path::new(&a.gguf))?;
    out("begin", format!("tag={} kernel={:?}", a.tag, a.kernel));
    out(
        "gguf",
        format!("path={} sha256={gguf_hex} bytes={gguf_len}", tilde(&a.gguf)),
    );
    let pieces = {
        let gguf = Gguf::open(&a.gguf)?;
        pieces(&gguf.header).ok_or("the checkpoint carries no tokenizer.ggml.tokens")?
    };
    let engine = Engine::open(&a.gguf)?;
    let cfg = &engine.config;
    if cfg.mixers.iter().any(|m| *m != MixerKind::Softmax) {
        return Err(
            "the demo reads softmax-attention layers only: the shadow carries no affine state"
                .into(),
        );
    }
    out(
        "geometry",
        format!(
            "architecture={} n_layer={} n_head={} n_head_kv={} head_dim={} n_embd={} vocab_size={} context_length={}",
            cfg.architecture,
            cfg.n_layer,
            cfg.n_head,
            cfg.n_head_kv,
            cfg.head_dim,
            cfg.n_embd,
            cfg.vocab_size,
            cfg.context_length
        ),
    );
    let ids_text = std::fs::read_to_string(&a.prompt_ids)?;
    let mut ids: Vec<u32> = ids_text
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    if ids
        .iter()
        .any(|&id| usize::try_from(id).map_or(true, |at| at >= cfg.vocab_size))
    {
        return Err("a prompt id is outside the vocabulary".into());
    }
    let context = a.context.min(ids.len());
    if context < 2 {
        return Err("the prompt needs at least two token ids".into());
    }
    if cfg.context_length != 0 && context + a.n > cfg.context_length {
        return Err(format!(
            "context + n = {} exceeds the checkpoint's context_length {}",
            context + a.n,
            cfg.context_length
        )
        .into());
    }
    if cfg.context_length != 0 && a.checkpoints.iter().any(|&c| c > cfg.context_length) {
        return Err("a checkpoint exceeds the checkpoint's context_length".into());
    }
    ids.truncate(context);
    out(
        "prompt",
        format!(
            "path={} sha256={} file_ids={} context={context} n={}",
            tilde(&a.prompt_ids.display().to_string()),
            hex(&Sha256::digest(ids_text.as_bytes())),
            ids_text.split_whitespace().count(),
            a.n
        ),
    );
    Ok(Loaded {
        engine,
        pieces,
        ids,
        gguf_hex,
        context,
    })
}

/// One decode with the accounting of the cache it read.
struct Decoded {
    d: Decode,
    kv_bytes: usize,
}

/// The measured run: the bytes sweep, the run's own cache, its prefill and the five decodes.
struct Measured {
    base: Decoded,
    id_alone: Decoded,
    k1_alone: Decoded,
    identity: Decoded,
    k1: Decoded,
}

/// The bytes sweep, the run's own cache with its prefill, and the five decodes over it, each
/// logged as it completes.
///
/// # Complexity
///
/// One prefill of `last` tokens; `5 · n` engine steps over about `last` rows; `2 · n` shadow
/// steps and `2 · n` pool conversions.
fn measure(s: &Setup, checkpoints: &[usize], cap: usize) -> BoxResult<Measured> {
    bytes_sweep(s, checkpoints)?;
    let b0 = rss();
    let mut master = s.engine.state(cap)?;
    let b1 = rss();
    log_bytes("run-baseline", cap, master.kv.bytes_per_position(), b0, b1);
    let mut bounds: Vec<usize> = checkpoints
        .iter()
        .copied()
        .filter(|&c| c < s.last)
        .collect();
    bounds.push(s.last);
    let prefill_secs = prefill(s, &mut master, &bounds)?;
    out(
        "prefill",
        format!("tokens={} seconds={prefill_secs:.3}", s.last),
    );
    let run_bytes = master.kv.bytes_per_position() * cap;

    let base = {
        let mut st = master.clone();
        decode_with(BASELINE, s.n, s.ids[s.last], None, |_, prev| {
            Ok((s.engine.step_logits_state(&mut st, prev, s.mode)?, 0.0))
        })?
    };
    log_decode(&base, &base, run_bytes);
    let base = Decoded {
        d: base,
        kv_bytes: run_bytes,
    };

    let (id_alone, id_alone_bytes) =
        decode_alone(s, &master, &s.whole, "identity-alone", &base.d, cap)?;
    log_decode(&id_alone, &base.d, id_alone_bytes);
    let (k1_alone, k1_alone_bytes) = decode_alone(s, &master, &s.one, "k1-alone", &base.d, cap)?;
    log_decode(&k1_alone, &base.d, k1_alone_bytes);

    let (identity, identity_bytes, id_vs_shadow) =
        decode_pooled(s, &master, &s.whole, "identity", &base.d, cap)?;
    out(
        "poolread",
        format!(
            "name=identity pool_vs_shadow_logit_max_abs_diff={:?} pool_vs_shadow_first_divergent={:?}",
            id_vs_shadow.max, id_vs_shadow.first
        ),
    );
    log_decode(&identity, &base.d, identity_bytes);
    let (k1, k1_bytes, k1_vs_shadow) = decode_pooled(s, &master, &s.one, "k1", &base.d, cap)?;
    out(
        "poolread",
        format!(
            "name=k1 pool_vs_shadow_logit_max_abs_diff={:?} pool_vs_shadow_first_divergent={:?}",
            k1_vs_shadow.max, k1_vs_shadow.first
        ),
    );
    log_decode(&k1, &base.d, k1_bytes);
    drop(master);

    Ok(Measured {
        base,
        id_alone: Decoded {
            d: id_alone,
            kv_bytes: id_alone_bytes,
        },
        k1_alone: Decoded {
            d: k1_alone,
            kv_bytes: k1_alone_bytes,
        },
        identity: Decoded {
            d: identity,
            kv_bytes: identity_bytes,
        },
        k1: Decoded {
            d: k1,
            kv_bytes: k1_bytes,
        },
    })
}

fn run(a: &Args) -> BoxResult<()> {
    let start = Instant::now();
    let loaded = load(a)?;
    let cap = loaded.context + a.n;
    let layers = loaded.engine.config.n_layer;
    let s = Setup {
        engine: &loaded.engine,
        mode: a.kernel,
        ids: &loaded.ids,
        last: loaded.context - 1,
        n: a.n,
        whole: uniform_pool(layers, layers),
        one: uniform_pool(layers, 1),
    };
    let byte_map = gpt2_byte_map();
    let prompt = detokenize(&loaded.pieces, &byte_map, s.ids)?;
    let prompt_tail: String = prompt
        .chars()
        .rev()
        .take(PROMPT_TAIL_CHARS)
        .collect::<String>()
        .chars()
        .rev()
        .collect();

    head_check(&s, 64, 32)?;
    let warm = rss();
    out(
        "rss",
        format!(
            "label=after-headcheck anon_kib={} vm_kib={} file_kib={}",
            warm.anon, warm.vm, warm.file
        ),
    );
    let m = measure(&s, &a.checkpoints, cap)?;

    let text = |d: &Decoded| detokenize(&loaded.pieces, &byte_map, &d.d.tokens);
    let k1_alone_what = format!(
        "the pool alone at k = 1, a uniform untrained mixture of the {layers} source layers; every step re-reads it at the frozen last prompt position and writes nothing; degradation expected"
    );
    let k1_what = format!(
        "the static mixture (k = 1), shadow-fed: the prefix's per-layer rows are converted before every read; the {layers} weights are untrained, so the output degrades"
    );
    let rows = [
        (
            &m.base.d,
            text(&m.base)?,
            "the per-layer cache, k = n_layer; each step appends its row and attends over the whole prefix",
            m.base.kv_bytes,
        ),
        (
            &m.id_alone.d,
            text(&m.id_alone)?,
            "the pool alone at k = n_layer (the identity router), converted from the prompt; every step re-reads it at the frozen last prompt position and writes nothing",
            m.id_alone.kv_bytes,
        ),
        (
            &m.k1_alone.d,
            text(&m.k1_alone)?,
            k1_alone_what.as_str(),
            m.k1_alone.kv_bytes,
        ),
        (
            &m.identity.d,
            text(&m.identity)?,
            "the identity router (k = n_layer), shadow-fed: the prefix's per-layer rows are converted before every read; the control, equal to the baseline word for word or the step is named",
            m.identity.kv_bytes,
        ),
        (
            &m.k1.d,
            text(&m.k1)?,
            k1_what.as_str(),
            m.k1.kv_bytes,
        ),
    ];
    write_outputs(Path::new(&a.out), &s, &rows, &prompt_tail, &loaded.gguf_hex)?;
    out(
        "end",
        format!("seconds={:.3}", start.elapsed().as_secs_f64()),
    );
    Ok(())
}

fn main() -> ExitCode {
    match parse_args().and_then(|a| run(&a)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("kv_pool_demo: {e}");
            ExitCode::FAILURE
        }
    }
}
