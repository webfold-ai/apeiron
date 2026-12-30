//! `hashjoin-bench` -- the hash-JOIN benchmark, reproduced against this crate's map faces.
//!
//! # What this reproduces
//!
//! The hash-JOIN benchmark of the iotaDB analytical bench crate (`webfold-ai/iotadb`,
//! `bench/crates/iotadb-bench-analytical/examples/join_hash.rs`): build a hash map over
//! `build_n` distinct keys, then probe it with `probe_n` keys drawn from `[0, 2*build_n)` so
//! that about half of them hit, and report nanoseconds per key for the build phase and for the
//! probe phase.
//!
//! # The arms
//!
//! * `count` -- `apeiron::map::freq::FreqMap`, the NB count face. This is the face the original
//!   iotaDB benchmark measured, through Apeiron 0.2.0.
//! * `table` -- `apeiron::map::table::Table`, the flat/spill certified-coordinate table.
//! * `hb` -- `hashbrown::HashMap` with `foldhash::fast::FixedState`, the structural baseline.
//!
//! # The protocol
//!
//! One process runs `--reps` repetitions over one (arm, size, seed, order) cell and prints one
//! JSON object per repetition on stdout. The key sets depend only on the seed and the size, so
//! two arms measured with the same seed in two processes measure the same work: the arms are
//! paired. Repetition 0 of a process is the cold one -- a fresh process with cold caches -- and
//! the later ones are warm.
//!
//! Every repetition checks its own result: the number of probe hits must equal the number the
//! key sets imply, and with `--verify` every probed key's value is compared against a
//! `std::collections::HashMap` reference built from the same keys.
//!
//! # Usage
//!
//! ```text
//! hashjoin-bench --impl count|table|hb --build-n N [--probe-n N] [--seed S]
//!                [--reps R] [--order sequential|shuffled] [--verify] [--tag TEXT]
//! hashjoin-bench --arms count,table,hb --build-n N ...   (the arms in turn, in one process)
//! ```

use std::hint::black_box;
use std::time::{Duration, Instant};

#[cfg(feature = "alloc-count")]
mod alloc_count;

#[cfg(feature = "alloc-count")]
#[global_allocator]
static GLOBAL: alloc_count::Counting = alloc_count::Counting;

use apeiron::map::freq::FreqMap;
use apeiron::map::table::{Table, WordHome, WordMerge};
use hashbrown::HashMap as HbMap;

/// The map under test.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arm {
    /// The NB count face: `FreqMap`.
    Count,
    /// The flat/spill certified-coordinate table.
    Table,
    /// `hashbrown` with `foldhash`'s fixed state.
    Hb,
}

impl Arm {
    /// The name the row carries.
    fn name(self) -> &'static str {
        match self {
            Arm::Count => "count",
            Arm::Table => "table",
            Arm::Hb => "hb",
        }
    }
}

/// The key order the build side sees.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Order {
    /// `0..n` in order -- the order the original iotaDB benchmark built in.
    Sequential,
    /// A seeded permutation of `0..n` -- the randomized order.
    Shuffled,
}

impl Order {
    /// The name the row carries.
    fn name(self) -> &'static str {
        match self {
            Order::Sequential => "sequential",
            Order::Shuffled => "shuffled",
        }
    }
}

/// The command line.
struct Args {
    /// The arms under test, in the order they are measured.
    arms: Vec<Arm>,
    /// The number of distinct build keys.
    build_n: usize,
    /// The number of probe keys; the build size when the caller does not say.
    probe_n: usize,
    /// The seed the key sets derive from.
    seed: u64,
    /// The repetitions in this process.
    reps: usize,
    /// The build-side key order.
    order: Order,
    /// Whether every probed key is compared against a reference map.
    verify: bool,
    /// A free-form label the caller attaches to every row (the run harness names the mode).
    tag: String,
}

/// One measured repetition.
struct Measurement {
    /// The wall time of the build phase.
    build_ns: f64,
    /// The wall time of the probe phase.
    probe_ns: f64,
    /// The wall time of the map's own allocation, where the arm's API separates it.
    alloc_ns: f64,
    /// The probe hits.
    hits: usize,
    /// The map's own entry count.
    map_len: usize,
    /// Whether every probed key agreed with the reference map.
    verified: bool,
    /// The resident set size after the build.
    rss_after_build_kb: u64,
    /// The high-water mark of the resident set size.
    rss_hwm_kb: u64,
    /// The allocation calls the build made.
    alloc_calls: u64,
    /// The bytes the build's allocation calls asked for.
    alloc_bytes: u64,
    /// The bytes held after the build.
    alloc_live_bytes: u64,
    /// The minor page faults the build took.
    minor_faults: u64,
    /// The major page faults the build took.
    major_faults: u64,
    /// The read-path probe steps (the `read-stats` build only).
    #[cfg(feature = "read-stats")]
    sweep_steps: u64,
    /// The read-path cache-line crossings (the `read-stats` build only).
    #[cfg(feature = "read-stats")]
    sweep_lines: u64,
    /// The read-path tag matches (the `read-stats` build only).
    #[cfg(feature = "read-stats")]
    tag_matches: u64,
    /// The read-path full compares (the `read-stats` build only).
    #[cfg(feature = "read-stats")]
    full_compares: u64,
}

/// The measurement's reading of the process's resident set size, in kibibytes.
fn rss_kb() -> u64 {
    status_kb("VmRSS:")
}

/// The measurement's reading of the process's resident-set high-water mark, in kibibytes.
fn rss_hwm_kb() -> u64 {
    status_kb("VmHWM:")
}

/// One field of `/proc/self/status`, in kibibytes.
fn status_kb(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find(|line| line.starts_with(field))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|value| value.parse().ok())
        })
        .unwrap_or(0)
}

/// The process's minor and major page faults.
///
/// The `comm` field of `/proc/self/stat` may contain spaces, so the fields after it are counted
/// from the closing parenthesis: the tail starts at `state` (field 3 of the line), which puts
/// `minflt` at tail position 8 and `majflt` at tail position 10.
fn faults() -> (u64, u64) {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let tail = match stat.rsplit_once(')') {
        Some((_, tail)) => tail,
        None => return (0, 0),
    };
    let mut index = 0usize;
    let mut minor = 0u64;
    let mut major = 0u64;
    for field in tail.split_whitespace() {
        index += 1;
        if index == 8 {
            minor = field.parse().unwrap_or(0);
        }
        if index == 10 {
            major = field.parse().unwrap_or(0);
        }
    }
    (minor, major)
}

/// The machine's one-minute load average, so that every row carries the machine's state.
fn loadavg() -> f64 {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|loadavg| {
            loadavg
                .split_whitespace()
                .next()
                .and_then(|value| value.parse().ok())
        })
        .unwrap_or(0.0)
}

/// A duration in nanoseconds.
fn nanos(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e9
}

/// SplitMix64: the generator the iotaDB benchmark draws its probe stream from.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The build side: `build_n` distinct keys.
fn build_keys(n: usize, seed: u64, order: Order) -> Vec<u64> {
    let mut keys: Vec<u64> = (0..n as u64).collect();
    if order == Order::Shuffled {
        let mut state = seed ^ 0x5bf0_3635_9e37_79b9;
        for i in (1..n).rev() {
            let j = (splitmix64(&mut state) % (i as u64 + 1)) as usize;
            keys.swap(i, j);
        }
    }
    keys
}

/// The probe side: `probe_n` keys drawn from `[0, 2*build_n)`, so about half of them hit.
fn probe_keys(n: usize, build_n: usize, seed: u64) -> Vec<u64> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let span = 2 * build_n as u64;
    (0..n).map(|_| splitmix64(&mut state) % span).collect()
}

/// The reference map every verified repetition is compared against.
fn reference_map(build: &[u64]) -> std::collections::HashMap<u64, i64> {
    let mut reference = std::collections::HashMap::with_capacity(build.len());
    for &key in build {
        reference.insert(key, 1);
    }
    reference
}

/// The count face arm.
fn run_count(build: &[u64], probe: &[u64], verify: bool) -> Measurement {
    let before = alloc_snapshot();
    let faults_before = faults();
    let start = Instant::now();
    let mut map: FreqMap<u64, i64> = FreqMap::with_capacity(build.len());
    let alloc_ns = nanos(start.elapsed());
    let start = Instant::now();
    for &key in build {
        map.add(&key, 1);
    }
    let build_ns = nanos(start.elapsed());
    let after = alloc_snapshot();
    let faults_after = faults();
    let rss_after_build_kb = rss_kb();

    let start = Instant::now();
    let mut hits = 0usize;
    for &key in probe {
        if map.get(&key).is_some() {
            hits += 1;
        }
    }
    let probe_ns = nanos(start.elapsed());

    let mut verified = true;
    if verify {
        let reference = reference_map(build);
        for &key in probe {
            let got = map.get(&key).copied().unwrap_or(0);
            let want = reference.get(&key).copied().unwrap_or(0);
            if got != want {
                verified = false;
                break;
            }
        }
    }
    black_box(&map);

    Measurement {
        build_ns,
        probe_ns,
        alloc_ns,
        hits,
        map_len: build.len(),
        verified,
        rss_after_build_kb,
        rss_hwm_kb: rss_hwm_kb(),
        alloc_calls: after.0.saturating_sub(before.0),
        alloc_bytes: after.1.saturating_sub(before.1),
        alloc_live_bytes: after.2,
        minor_faults: faults_after.0.saturating_sub(faults_before.0),
        major_faults: faults_after.1.saturating_sub(faults_before.1),
        #[cfg(feature = "read-stats")]
        sweep_steps: 0,
        #[cfg(feature = "read-stats")]
        sweep_lines: 0,
        #[cfg(feature = "read-stats")]
        tag_matches: 0,
        #[cfg(feature = "read-stats")]
        full_compares: 0,
    }
}

/// The flat/spill table arm.
fn run_table(build: &[u64], probe: &[u64], verify: bool) -> Measurement {
    let entries: Vec<(i64, i64)> = build.iter().map(|&key| (key as i64, 1i64)).collect();
    let before = alloc_snapshot();
    let faults_before = faults();
    let start = Instant::now();
    let table = Table::<i64, i64, WordHome, 16>::build(&WordMerge, 0, &entries, WordHome)
        .expect("the table build must not refuse a plain word population");
    let build_ns = nanos(start.elapsed());
    let after = alloc_snapshot();
    let faults_after = faults();
    let rss_after_build_kb = rss_kb();

    #[cfg(feature = "read-stats")]
    apeiron::map::table::read_stats::clear();
    let start = Instant::now();
    let mut hits = 0usize;
    for &key in probe {
        if *table.get(&(key as i64)) != 0 {
            hits += 1;
        }
    }
    let probe_ns = nanos(start.elapsed());
    #[cfg(feature = "read-stats")]
    let stats = apeiron::map::table::read_stats::snapshot();

    let mut verified = true;
    if verify {
        let reference = reference_map(build);
        for &key in probe {
            let got = *table.get(&(key as i64));
            let want = reference.get(&key).copied().unwrap_or(0);
            if got != want {
                verified = false;
                break;
            }
        }
    }
    black_box(&table);

    Measurement {
        build_ns,
        probe_ns,
        // The table's batch entry point allocates inside the build, so there is no separate
        // allocation phase to report; the whole cost is in `build_ns`.
        alloc_ns: 0.0,
        hits,
        map_len: table.len(),
        verified,
        rss_after_build_kb,
        rss_hwm_kb: rss_hwm_kb(),
        alloc_calls: after.0.saturating_sub(before.0),
        alloc_bytes: after.1.saturating_sub(before.1),
        alloc_live_bytes: after.2,
        minor_faults: faults_after.0.saturating_sub(faults_before.0),
        major_faults: faults_after.1.saturating_sub(faults_before.1),
        #[cfg(feature = "read-stats")]
        sweep_steps: stats.sweep_steps,
        #[cfg(feature = "read-stats")]
        sweep_lines: stats.sweep_lines,
        #[cfg(feature = "read-stats")]
        tag_matches: stats.tag_matches,
        #[cfg(feature = "read-stats")]
        full_compares: stats.full_compares,
    }
}

/// The `hashbrown` arm.
fn run_hb(build: &[u64], probe: &[u64], verify: bool) -> Measurement {
    let before = alloc_snapshot();
    let faults_before = faults();
    let start = Instant::now();
    let mut map: HbMap<u64, i64, foldhash::fast::FixedState> =
        HbMap::with_capacity_and_hasher(build.len(), foldhash::fast::FixedState::default());
    let alloc_ns = nanos(start.elapsed());
    let start = Instant::now();
    for &key in build {
        map.insert(key, 1);
    }
    let build_ns = nanos(start.elapsed());
    let after = alloc_snapshot();
    let faults_after = faults();
    let rss_after_build_kb = rss_kb();

    let start = Instant::now();
    let mut hits = 0usize;
    for &key in probe {
        if map.contains_key(&key) {
            hits += 1;
        }
    }
    let probe_ns = nanos(start.elapsed());

    let mut verified = true;
    if verify {
        let reference = reference_map(build);
        for &key in probe {
            let got = map.get(&key).copied().unwrap_or(0);
            let want = reference.get(&key).copied().unwrap_or(0);
            if got != want {
                verified = false;
                break;
            }
        }
    }
    black_box(&map);

    Measurement {
        build_ns,
        probe_ns,
        alloc_ns,
        hits,
        map_len: build.len(),
        verified,
        rss_after_build_kb,
        rss_hwm_kb: rss_hwm_kb(),
        alloc_calls: after.0.saturating_sub(before.0),
        alloc_bytes: after.1.saturating_sub(before.1),
        alloc_live_bytes: after.2,
        minor_faults: faults_after.0.saturating_sub(faults_before.0),
        major_faults: faults_after.1.saturating_sub(faults_before.1),
        #[cfg(feature = "read-stats")]
        sweep_steps: 0,
        #[cfg(feature = "read-stats")]
        sweep_lines: 0,
        #[cfg(feature = "read-stats")]
        tag_matches: 0,
        #[cfg(feature = "read-stats")]
        full_compares: 0,
    }
}

/// The allocation counters as they stand.
#[allow(dead_code)]
fn alloc_snapshot() -> (u64, u64, u64) {
    #[cfg(feature = "alloc-count")]
    {
        alloc_count::snapshot()
    }
    #[cfg(not(feature = "alloc-count"))]
    {
        (0, 0, 0)
    }
}

/// One row on stdout: the measurement as a JSON object.
fn print_row(args: &Args, arm: Arm, rep: usize, m: &Measurement) {
    let build = args.build_n as f64;
    let probe = args.probe_n as f64;
    let mut row = String::new();
    row.push_str(&format!(
        "{{\"impl\":\"{}\",\"build_n\":{},\"probe_n\":{},\"seed\":{},\"rep\":{},\"order\":\"{}\",\"tag\":\"{}\"",
        arm.name(),
        args.build_n,
        args.probe_n,
        args.seed,
        rep,
        args.order.name(),
        args.tag
    ));
    row.push_str(&format!(",\"build_ns_per_key\":{:.3}", m.build_ns / build));
    row.push_str(&format!(",\"probe_ns_per_key\":{:.3}", m.probe_ns / probe));
    row.push_str(&format!(",\"alloc_ns_per_key\":{:.3}", m.alloc_ns / build));
    row.push_str(&format!(
        ",\"total_ns_per_key\":{:.3}",
        (m.build_ns + m.alloc_ns) / build
    ));
    row.push_str(&format!(",\"hits\":{}", m.hits));
    row.push_str(&format!(",\"map_len\":{}", m.map_len));
    row.push_str(&format!(",\"verified\":{}", m.verified));
    row.push_str(&format!(",\"rss_hwm_kb\":{}", m.rss_hwm_kb));
    row.push_str(&format!(",\"rss_after_build_kb\":{}", m.rss_after_build_kb));
    row.push_str(&format!(",\"alloc_calls\":{}", m.alloc_calls));
    row.push_str(&format!(",\"alloc_bytes\":{}", m.alloc_bytes));
    row.push_str(&format!(",\"alloc_live_bytes\":{}", m.alloc_live_bytes));
    row.push_str(&format!(",\"minor_faults\":{}", m.minor_faults));
    row.push_str(&format!(",\"major_faults\":{}", m.major_faults));
    row.push_str(&format!(",\"loadavg\":{:.2}", loadavg()));
    #[cfg(feature = "read-stats")]
    {
        row.push_str(&format!(",\"sweep_steps\":{}", m.sweep_steps));
        row.push_str(&format!(",\"sweep_lines\":{}", m.sweep_lines));
        row.push_str(&format!(",\"tag_matches\":{}", m.tag_matches));
        row.push_str(&format!(",\"full_compares\":{}", m.full_compares));
    }
    row.push('}');
    println!("{row}");
}

/// The next argument value, or the end of the command line.
fn next_value<I: Iterator<Item = String>>(args: &mut I, flag: &str) -> String {
    match args.next() {
        Some(value) => value,
        None => {
            eprintln!("hashjoin-bench: {flag} needs a value");
            std::process::exit(2);
        }
    }
}

/// The next argument value, parsed as a count.
fn next_count<I: Iterator<Item = String>>(args: &mut I, flag: &str) -> usize {
    let value = next_value(args, flag);
    match value.parse() {
        Ok(count) => count,
        Err(_) => {
            eprintln!("hashjoin-bench: {flag} wants a count");
            std::process::exit(2);
        }
    }
}

/// The command line.
fn parse_args() -> Args {
    let mut arms: Vec<Arm> = vec![Arm::Count];
    let mut arm = Arm::Count;
    let mut build_n = 200_000usize;
    let mut probe_n = 0usize;
    let mut seed = 1u64;
    let mut reps = 1usize;
    let mut order = Order::Sequential;
    let mut verify = false;
    let mut tag = String::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--impl" => {
                arm = match next_value(&mut args, "--impl").as_str() {
                    "count" => Arm::Count,
                    "table" => Arm::Table,
                    "hb" => Arm::Hb,
                    other => {
                        eprintln!("hashjoin-bench: unknown arm {other}");
                        std::process::exit(2);
                    }
                };
            }
            "--arms" => {
                let list = next_value(&mut args, "--arms");
                let mut parsed = Vec::new();
                for name in list.split(',') {
                    parsed.push(match name.trim() {
                        "count" => Arm::Count,
                        "table" => Arm::Table,
                        "hb" => Arm::Hb,
                        other => {
                            eprintln!("hashjoin-bench: unknown arm {other}");
                            std::process::exit(2);
                        }
                    });
                }
                if parsed.is_empty() {
                    eprintln!("hashjoin-bench: --arms wants at least one arm");
                    std::process::exit(2);
                }
                arms = parsed;
            }
            "--build-n" => build_n = next_count(&mut args, "--build-n"),
            "--probe-n" => probe_n = next_count(&mut args, "--probe-n"),
            "--seed" => {
                let value = next_value(&mut args, "--seed");
                match value.parse() {
                    Ok(parsed) => seed = parsed,
                    Err(_) => {
                        eprintln!("hashjoin-bench: --seed wants an integer");
                        std::process::exit(2);
                    }
                }
            }
            "--reps" => reps = next_count(&mut args, "--reps"),
            "--order" => {
                order = match next_value(&mut args, "--order").as_str() {
                    "sequential" => Order::Sequential,
                    "shuffled" => Order::Shuffled,
                    other => {
                        eprintln!("hashjoin-bench: unknown order {other}");
                        std::process::exit(2);
                    }
                };
            }
            "--verify" => verify = true,
            "--tag" => tag = next_value(&mut args, "--tag"),
            other => {
                eprintln!("hashjoin-bench: unknown argument {other}");
                std::process::exit(2);
            }
        }
    }
    if probe_n == 0 {
        probe_n = build_n;
    }
    Args {
        arms,
        build_n,
        probe_n,
        seed,
        reps,
        order,
        verify,
        tag,
    }
}

fn main() {
    let args = parse_args();
    let build = build_keys(args.build_n, args.seed, args.order);
    let probe = probe_keys(args.probe_n, args.build_n, args.seed);
    let expected_hits = probe
        .iter()
        .filter(|&&key| key < args.build_n as u64)
        .count();
    for rep in 0..args.reps {
        for arm in &args.arms {
            let m = match arm {
                Arm::Count => run_count(&build, &probe, args.verify),
                Arm::Table => run_table(&build, &probe, args.verify),
                Arm::Hb => run_hb(&build, &probe, args.verify),
            };
            assert_eq!(
                m.hits, expected_hits,
                "the probe hit count must equal the number the key sets imply"
            );
            assert!(m.verified, "the map must agree with the reference map");
            print_row(&args, *arm, rep, &m);
        }
    }
}
