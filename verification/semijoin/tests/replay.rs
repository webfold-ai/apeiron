//! The deterministic replay: a committed trace of driver inputs and their
//! expected hit counts.
//!
//! The driver runs as a separate process, so the trace pins the line protocol
//! and the results across processes: the same input must produce the same
//! output on every machine and every run. The expected counts come from a
//! Python set (`make_replay.py`), not from the driver's own output.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

const TRACE: &str = include_str!("../replay.tsv");

#[test]
fn the_committed_trace_replays() {
    let mut driver = Command::new(env!("CARGO_BIN_EXE_apeiron-join-check"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("the driver must start");
    let mut stdin = driver.stdin.take().expect("the driver takes stdin");
    let mut stdout = BufReader::new(driver.stdout.take().expect("the driver writes stdout"));
    let mut checked = 0usize;
    for line in TRACE
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
    {
        let mut columns = line.split('\t');
        let build = columns.next().expect("a build column");
        let probes = columns.next().expect("a probes column");
        let expected: usize = columns
            .next()
            .expect("an expected column")
            .parse()
            .expect("a count");
        writeln!(stdin, "{build} | {probes}").expect("the driver takes a line");
        stdin.flush().expect("the driver reads a line");
        let mut out = String::new();
        stdout
            .read_line(&mut out)
            .expect("the driver answers a line");
        assert_eq!(
            out.trim(),
            expected.to_string(),
            "the trace line {line} did not replay"
        );
        checked += 1;
    }
    drop(stdin);
    let status = driver.wait().expect("the driver must finish");
    assert!(status.success(), "the driver must exit successfully");
    assert!(checked > 0, "the trace must carry cases");
}
