//! The count-stream language probe: fit on the first 81 %, stream the next 9 %, score the last 10 %.
//!
//! The scored byte is predicted before it is pushed, so the read sees only the prefix. Bits/byte is
//! the negative log2 of the read; the novel-trigram rate is the fraction of scored positions whose
//! trigram was absent from the stream at prediction time.
//!
//! ```sh
//! cargo run --release --example count_stream -- proof/ApeironWord.lean
//! ```

use apeiron::count_stream::CountStream;
use std::time::Instant;

/// A count as `f64` for the ratios. The corpus is read into memory, so it fits in `u32`.
fn count(value: usize) -> f64 {
    f64::from(u32::try_from(value).expect("the corpus fits in u32"))
}

/// Map the observed bytes onto a dense alphabet. All 256 bytes use the identity map.
fn encode(bytes: &[u8]) -> (Vec<u8>, usize) {
    let mut seen = [false; 256];
    for &byte in bytes {
        seen[usize::from(byte)] = true;
    }
    let vocab = seen.iter().filter(|&&present| present).count();
    let mut map = [0u8; 256];
    if vocab == 256 {
        for (index, slot) in map.iter_mut().enumerate() {
            *slot = u8::try_from(index).expect("table index is below 256");
        }
    } else {
        let mut next = 0u8;
        for (index, &present) in seen.iter().enumerate() {
            if present {
                map[index] = next;
                next += 1;
            }
        }
    }
    let ids = bytes.iter().map(|&byte| map[usize::from(byte)]).collect();
    (ids, vocab)
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: count_stream FILE");
    let bytes = std::fs::read(&path).expect("read the corpus");
    let len = bytes.len();
    assert!(len > 10, "the corpus needs at least ten bytes");
    let (ids, vocab) = encode(&bytes);
    let fit_end = len * 81 / 100;
    let cal_end = len * 90 / 100;

    let mut stream = CountStream::new(u32::try_from(vocab).expect("alphabet fits in u32"));
    let fit_start = Instant::now();
    for i in 2..fit_end {
        stream
            .push(ids[i - 2], ids[i - 1], ids[i])
            .expect("in vocabulary");
    }
    for i in fit_end..cal_end {
        stream
            .push(ids[i - 2], ids[i - 1], ids[i])
            .expect("in vocabulary");
    }
    let discounts = stream.derive_discounts();
    let fit_wall = fit_start.elapsed();

    let score_start = Instant::now();
    let mut bits = 0.0f64;
    let mut scored = 0usize;
    let mut novel = 0usize;
    let mut novel_bits = 0.0f64;
    let mut seen_bits = 0.0f64;
    let mut unseen_ctx = 0usize;
    let mut unseen_ctx_bits = 0.0f64;
    for i in cal_end..len {
        let (prev2, prev, symbol) = (ids[i - 2], ids[i - 1], ids[i]);
        let is_novel = stream
            .trigram_count(prev2, prev, symbol)
            .expect("in vocabulary")
            == 0;
        let context_seen = stream.trigram_types(prev2, prev).expect("in vocabulary") > 0;
        let probability = stream.read(prev2, prev, symbol).expect("in vocabulary");
        let cost = -probability.log2();
        bits += cost;
        scored += 1;
        if is_novel {
            novel += 1;
            novel_bits += cost;
        } else {
            seen_bits += cost;
        }
        if !context_seen {
            unseen_ctx += 1;
            unseen_ctx_bits += cost;
        }
        stream
            .push(prev2, prev, symbol)
            .expect("the test byte is in vocabulary");
    }
    let score_wall = score_start.elapsed();
    let (u, b2, t3) = stream.table_len();
    let total = stream.count();

    println!("file {path}: {len} B, vocab {vocab}, fit+calib {cal_end}, test {scored}");
    println!(
        "derived discounts: bigram {:.4}, trigram {:.4}",
        discounts.0, discounts.1
    );
    println!(
        "bits/byte {:.4} all | {:.4} seen-trigram ({}) | {:.4} novel-trigram ({}, {:.1} %)",
        bits / count(scored),
        seen_bits / count(scored - novel),
        scored - novel,
        novel_bits / count(novel.max(1)),
        novel,
        100.0 * count(novel) / count(scored),
    );
    println!(
        "unseen-context bits/byte {:.4} ({} positions)",
        unseen_ctx_bits / count(unseen_ctx.max(1)),
        unseen_ctx
    );
    println!("state: {total} observations, tables {u} + {b2} + {t3} entries");
    println!(
        "wall: fit+calib {:.3} s, score+fold {:.3} s ({:.2} MB/s)",
        fit_wall.as_secs_f64(),
        score_wall.as_secs_f64(),
        count(scored) / score_wall.as_secs_f64() / 1.0e6,
    );
}
