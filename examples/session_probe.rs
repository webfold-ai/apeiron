//! The session-store probe: M2 recall, restart and load, and the M3 correction rollback.
//!
//! This is a measurement harness, not a model path. It introduces 100 facts once, reads them in
//! the same session and after a serialized restart, reads 100 negatives, and times a 100,000-cell
//! load. The three-turn correction is the M3 behaviour test: state Postgres, correct to `SQLite`,
//! roll back, read Postgres again.
//!
//! ```sh
//! cargo run --release --example session_probe
//! ```

use apeiron::session::SessionStore;
use std::error::Error;
use std::fs;
use std::time::Instant;

#[allow(
    clippy::too_many_lines,
    reason = "the probe is one linear M2/M3 sequence: declare, read, restart, negatives, the \
              big load and the correction rollback"
)]
fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::temp_dir().join(format!("apeiron-session-m2-{}.bin", std::process::id()));
    let big_path =
        std::env::temp_dir().join(format!("apeiron-session-m2-big-{}.bin", std::process::id()));

    let mut store = SessionStore::new();
    for i in 0..100 {
        if !store.declare_sentence(&format!("The service{i} is value{i}")) {
            return Err(format!("declaration {i} did not parse").into());
        }
    }
    let mut same = 0u32;
    for i in 0..100 {
        let expected = format!("value{i}");
        if store.read(&format!("what is the service{i}?")) == Some(expected.as_str()) {
            same += 1;
        }
    }

    store.save(&path)?;
    let started = Instant::now();
    let loaded = SessionStore::load(&path)?;
    let load_ms = started.elapsed().as_secs_f64() * 1e3;
    let mut restart = 0u32;
    for i in 0..100 {
        let expected = format!("value{i}");
        if loaded.read(&format!("service{i}")) == Some(expected.as_str()) {
            restart += 1;
        }
    }
    let mut false_reads = 0u32;
    for i in 100..200 {
        if loaded.read(&format!("service{i}")).is_some() {
            false_reads += 1;
        }
    }
    let slots_after_negatives = loaded.slot_count();

    // The implicit-count gate: a partial key seen once writes only a pending byte, not a cell.
    // A whole question seen once is the one-shot pointer and does write; the abstain gate is what
    // keeps an unanswerable whole question from reaching `observe` at all.
    let mut partial = SessionStore::new();
    for i in 0..100 {
        partial.observe(&format!("negative{i}"), 7, false);
    }
    let partial_cells = partial.cell_count();
    let partial_pending = partial.pending_count();
    let mut whole = SessionStore::new();
    for i in 0..100 {
        whole.observe(&format!("negative{i}"), 7, true);
    }
    let whole_cells = whole.cell_count();

    // M3 exactness: write 100, snapshot 50, rollback 50, replay 50, compare serialized bytes.
    let events: Vec<(String, u32, bool)> = (0..100u32)
        .map(|i| (format!("key{}", i % 7), i % 5, i % 3 == 0))
        .collect();
    let replay = |store: &mut SessionStore, events: &[(String, u32, bool)]| {
        for (key, first, whole) in events {
            store.observe(key, *first, *whole);
        }
    };
    let mut exact = SessionStore::new();
    replay(&mut exact, &events[..50]);
    let exact_snapshot = exact.snapshot(50);
    replay(&mut exact, &events[50..]);
    let before = exact.to_bytes()?;
    let exact_rollback = exact.rollback(exact_snapshot);
    replay(&mut exact, &events[50..]);
    let exact_bytes = before == exact.to_bytes()?;

    let mut big = SessionStore::new();
    for i in 0..100_000u32 {
        big.observe(&format!("cell{i}"), 0, true);
    }
    big.save(&big_path)?;
    let file_bytes = fs::metadata(&big_path)?.len();
    let mut samples_ms = Vec::with_capacity(3);
    let mut loaded_big = SessionStore::new();
    for _ in 0..3 {
        let started = Instant::now();
        loaded_big = SessionStore::load(&big_path)?;
        samples_ms.push(started.elapsed().as_secs_f64() * 1e3);
    }
    let mean_ms = samples_ms.iter().sum::<f64>() / 3.0;
    let min_ms = samples_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = samples_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let mut correction = SessionStore::new();
    correction.declare("database", "Postgres");
    let snapshot = correction.snapshot(1);
    correction.declare("database", "SQLite");
    let corrected = correction.read("database") == Some("SQLite");
    let rolled_back = correction.rollback(snapshot);
    let restored = correction.read("database") == Some("Postgres");

    println!(
        "m2: same-session recall {same}/100, restart {restart}/100, \
         negative false reads {false_reads}/100"
    );
    println!("m2: slots after negatives {slots_after_negatives} (no negative write)");
    println!("m2: live load {load_ms:.1} ms for 100 slots");
    println!(
        "m2: load {mean_ms:.1} ms mean (min {min_ms:.1}, max {max_ms:.1}) for {} cells, \
         {file_bytes} bytes (gate < 1000 ms)",
        loaded_big.cell_count()
    );
    println!(
        "m3: negative partial keys {partial_cells}/100 cells, {partial_pending}/100 pending; \
         negative whole questions {whole_cells}/100 cells (one-shot pointer)"
    );
    println!(
        "m3: rollback 100->50->replay byte-identical {exact_bytes}, accepted {exact_rollback}"
    );
    println!(
        "m3: correction -> SQLite {corrected}, rollback accepted {rolled_back}, \
         rollback -> Postgres {restored}"
    );

    fs::remove_file(path)?;
    fs::remove_file(big_path)?;
    Ok(())
}
