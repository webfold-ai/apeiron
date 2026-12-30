//! The token bank at small scale: candidate recall, effective head rank, and the count gate in
//! bits per byte.
//!
//! The submodules are a physical split of what was one file, so each reads the same crate-wide
//! prelude. Explicit imports per module would restate the whole cross-module surface and drift
//! when an item moves.
#![allow(clippy::wildcard_imports)]
//!
//! ```sh
//! cargo run --release --example token_bank -- pretok \
//!   --file ~/data/climbmix/train.bin --tokenizer ~/data/tok/qwen3.json \
//!   --bytes 200000000 --cap 32768 --out /tmp/fit.tok
//! cargo run --release --example token_bank -- run \
//!   --fit /tmp/fit.tok --val /tmp/val.tok --tokenizer ~/data/tok/qwen3.json \
//!   --heads 24 --bits 21
//! ```
//!
//! `pretok` writes little-endian `u32` ids with `u32::MAX` after every NUL-delimited document.
//! `run` fits the bank on `--fit`, splits `--val` in half by document, fits the gate on the first
//! half, and reports on the second.
//!
//! The base is the add-one unigram `p0`. Each head turns its retained counts into a conditional
//! over the candidate set `C` it returns:
//!
//! ```text
//! p_h(c) = (cnt_h(c) + alpha * p0(c)) / (S_h + alpha),   S_h = sum_{c in C} cnt_h(c)
//! g_h(c) = ln(p_h(c) / p0(c))
//! ```
//!
//! A non-candidate keeps the base. The read is the log-linear count gate
//!
//! ```text
//! p(c) ∝ p0(c) * exp(sum_h lambda_h * g_h(c))   (c in C)
//! p(c) ∝ p0(c)                                  (c not in C)
//! ```
//!
//! with every `lambda_h` fit by a diagonal Newton step on the tune half, starting from
//! `lambda = 0` (the unigram). The normalization is
//! `z = 1 + sum_{c in C} p0(c) (exp(lift(c)) - 1)`, so the read is normalized over the full
//! alphabet and a successor the bank did not retain keeps the base probability instead of an
//! overconfident head tail. The head's unretained mass is left to `p0`.
//!
//! This is a probe, not a claim: the tokenizer is 32,768 Qwen3 merges plus the 256 byte tokens
//! (33,024 ids), the count fit splits the heads across `--threads` workers, and the 26 GB pass is
//! a separate run.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "the probe reports f64 bits over counts below 2^53, indexes parallel candidate \
              arrays, and is one linear pass; the casts are exact and the loops name the index"
)]

pub(crate) use nous::class_read::ClassRead;
pub(crate) use nous::doc_cache::{DecayCache, DocCache, DocOrders};
pub(crate) use nous::format::bpe::Bpe;
pub(crate) use nous::match_head::{Match, MatchHead};
pub(crate) use nous::phase::{PhaseCells, PhaseFold, PhaseTable};
pub(crate) use nous::session::SessionStore;
pub(crate) use nous::token_bank::{
    doc_hash, Context, HeadSpec, Hit, KeyMode, TokenBank, TokenMeta, MAX_HEADS,
};
pub(crate) use nous::token_kn::{KnContext, KnView, TokenKn, MAX_ORDER};
pub(crate) use plan::PlanRead;
pub(crate) use std::collections::{HashMap, HashSet};
pub(crate) use std::error::Error;
pub(crate) use std::fs::File;
pub(crate) use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
pub(crate) use std::ops::Range;
#[cfg(unix)]
pub(crate) use std::os::unix::io::AsRawFd;
pub(crate) use std::time::Instant;
pub(crate) use story::{StoryRead, StoryView};
pub(crate) use suffix::SuffixIndex;
pub(crate) use tape::TapeRead;

/// The add-`alpha` smoothing of every head's conditional, in count units.
pub(crate) const ALPHA: f64 = 1.0;

/// A lift above this overflows the exponential and is clamped; no observed lift is near it.
pub(crate) const EXP_CLAMP: f64 = 50.0;

/// The gate fits on every `FIT_STRIDE`-th tune token; the full tune half evaluates it.
pub(crate) const FIT_STRIDE: u64 = 8;

/// The line-search iterations of the gate fit.
pub(crate) const FIT_ITERS: usize = 8;

/// Candidate caps the recall is reported at.
pub(crate) const RECALL_AT: [usize; 4] = [8, 16, 32, 64];

/// How many recent tokens of a document a cache head offers as candidates.
pub(crate) const CACHE_WINDOW: usize = 1024;

/// The most match heads one run may add to the gate.
pub(crate) const MAX_MATCH: usize = 4;

/// The window `run --cache-window` selects; scoring and tuning read the same value.
pub(crate) static CACHE_WIDTH: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(CACHE_WINDOW);

/// The window count below which a cache-only candidate is not offered; one offers everything.
pub(crate) static CACHE_MIN_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(1);

/// The 26 heads: lags, view, side features, and a per-head salt.
pub(crate) static SPECS: [HeadSpec; 26] = [
    spec("t1", &[1], KeyMode::Token, false, false, false, 0x1001),
    spec("t1t2", &[1, 2], KeyMode::Token, false, false, false, 0x1002),
    spec(
        "t1t2t3",
        &[1, 2, 3],
        KeyMode::Token,
        false,
        false,
        false,
        0x1003,
    ),
    spec(
        "t1t2t3t4",
        &[1, 2, 3, 4],
        KeyMode::Token,
        false,
        false,
        false,
        0x1004,
    ),
    spec(
        "t1..t5",
        &[1, 2, 3, 4, 5],
        KeyMode::Token,
        false,
        false,
        false,
        0x1005,
    ),
    spec("t1t3", &[1, 3], KeyMode::Token, false, false, false, 0x1006),
    spec("t1t4", &[1, 4], KeyMode::Token, false, false, false, 0x1007),
    spec("t1t5", &[1, 5], KeyMode::Token, false, false, false, 0x1008),
    spec("t2t4", &[2, 4], KeyMode::Token, false, false, false, 0x1009),
    spec("t2t5", &[2, 5], KeyMode::Token, false, false, false, 0x100A),
    spec("t3t5", &[3, 5], KeyMode::Token, false, false, false, 0x100B),
    spec(
        "t1t2t4",
        &[1, 2, 4],
        KeyMode::Token,
        false,
        false,
        false,
        0x100C,
    ),
    spec(
        "t1t3t5",
        &[1, 3, 5],
        KeyMode::Token,
        false,
        false,
        false,
        0x100D,
    ),
    spec(
        "t2t3t5",
        &[2, 3, 5],
        KeyMode::Token,
        false,
        false,
        false,
        0x100E,
    ),
    spec(
        "t1t2t3t5",
        &[1, 2, 3, 5],
        KeyMode::Token,
        false,
        false,
        false,
        0x100F,
    ),
    spec(
        "t1t2t4t5",
        &[1, 2, 4, 5],
        KeyMode::Token,
        false,
        false,
        false,
        0x1010,
    ),
    spec("shape1", &[1], KeyMode::Shape, false, false, false, 0x1011),
    spec(
        "shape12",
        &[1, 2],
        KeyMode::Shape,
        false,
        false,
        false,
        0x1012,
    ),
    spec("shape2", &[2], KeyMode::Shape, false, false, false, 0x1013),
    spec("first1", &[1], KeyMode::First, false, false, false, 0x1014),
    spec(
        "first12",
        &[1, 2],
        KeyMode::First,
        false,
        false,
        false,
        0x1015,
    ),
    spec("cell+t1", &[1], KeyMode::Token, true, false, false, 0x1016),
    spec(
        "cell+t1t2",
        &[1, 2],
        KeyMode::Token,
        true,
        false,
        false,
        0x1017,
    ),
    spec("pos+t1", &[1], KeyMode::Token, false, true, false, 0x1018),
    spec("doc+t1", &[1], KeyMode::Token, false, false, true, 0x1019),
    spec(
        "doc+t1t2",
        &[1, 2],
        KeyMode::Token,
        false,
        false,
        true,
        0x101A,
    ),
];

/// A `const`-constructible `HeadSpec`.
pub(crate) const fn spec(
    name: &'static str,
    lags: &'static [u8],
    mode: KeyMode,
    cell: bool,
    pos: bool,
    doc: bool,
    seed: u64,
) -> HeadSpec {
    HeadSpec {
        name,
        lags,
        mode,
        cell,
        pos,
        doc,
        seed,
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("pretok") => pretok(&args),
        Some("repeat") => repeat(&args),
        Some("mix") => mix(&args),
        Some("convex") => convex(&args),
        Some("eval-turns") => eval_turns(&args),
        Some("eval-relation") => eval_relation(&args),
        Some("dump-relations") => dump_relations(&args),
        Some("deepcuts") => deepcuts(&args),
        Some("run") => run(&args),
        _ => {
            eprintln!(
                "usage: token_bank pretok --file F --tokenizer T --bytes N --cap V --out O\n\
                 \x20      token_bank repeat --fit F --val V [--tokenizer T]\n\
                 \x20      token_bank mix --fit F --val V --tokenizer T [--kn 3] [--sample 8]\n\
                 \x20      token_bank convex --fit F --val V --tokenizer T [--kn 4] [--decay 64,512]\n\
                 \x20                     [--orders 2,3] [--patterns 0+1;0+2] [--pos-buckets N]\n\
                 \x20                     [--alpha 1] [--sample 4] [--threads N] [--mmap]\n\
                 \x20                     [--turn-table] [--corpus-span] [--corpus-relation] \
                 [--session P] [--ttt] [--selector]\n\
                 \x20                     [--rerank-probe N] [--pool-probe N] [--pool-tune N] \
                 [--pool-ridge R] [--pool-interact] [--smooth]\n\
                 \x20      token_bank eval-turns --fit F --val V --tokenizer T\n\
                 \x20      token_bank eval-relation --fit F --val V --tokenizer T [--show N]\n\
                 \x20      token_bank dump-relations --fit F --val V --tokenizer T --out O [--limit N]\n\
                 \x20      token_bank deepcuts --fit F [--kn 4] [--threads N] [--cuts 2,3,4]
\
                 \x20      token_bank run --fit F --val V --tokenizer T [--heads 24] [--bits 21] \n\
                 \x20                      [--threads N] [--kn 3] [--cache] [--cache-window N] \n\
                 \x20                      [--cache-min-count K] [--audit] [--ladder] [--sweep 8,24]"
            );
            Ok(())
        }
    }
}

// Submodules of the token bank probe.
mod attn;
pub(crate) use attn::*;
mod cli;
pub(crate) use cli::*;
mod convex;
pub(crate) use convex::*;
mod count_softmax;
pub(crate) use count_softmax::*;
mod kn_residual;
pub(crate) use kn_residual::*;
mod factor;
pub(crate) use factor::*;
mod gate;
pub(crate) use gate::*;
mod gate_score;
pub(crate) use gate_score::*;
mod ledger;
pub(crate) use ledger::*;
mod long_head;
pub(crate) use long_head::*;
mod low_rank;
mod plan;
mod story;
mod suffix;
mod tape;
pub(crate) use low_rank::*;
mod gate_tune;
pub(crate) use gate_tune::*;
mod mixture;
pub(crate) use mixture::*;
mod pool;
pub(crate) use pool::*;
mod smooth;
pub(crate) use smooth::*;
mod relation;
pub(crate) use relation::*;
mod rerank;
pub(crate) use rerank::*;
mod stream;
pub(crate) use stream::*;
mod token_gate;
pub(crate) use token_gate::*;
mod turns;
pub(crate) use turns::*;
#[cfg(test)]
mod tests;
