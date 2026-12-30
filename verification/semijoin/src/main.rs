//! One oracle for generated inputs, line replay, and terminal exploration.
use apeiron::map::hashtrinity::{FreqMap, SemiJoinIndex};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, BufRead, Write},
};

#[cfg(test)]
mod differential;

/// The multiset of the build keys: the count map's oracle.
fn truth_counts(build: &[u64]) -> BTreeMap<u64, i64> {
    let mut truth = BTreeMap::new();
    for &k in build {
        *truth.entry(k).or_insert(0_i64) += 1;
    }
    truth
}

/// The set of the build keys: the index's oracle.
fn truth_members(build: &[u64]) -> BTreeSet<u64> {
    truth_counts(build).into_keys().collect()
}

/// The count map read back from the map, sorted by key, with the map's own length.
fn map_counts(build: &[u64]) -> (usize, Vec<(u64, i64)>) {
    let mut m = FreqMap::with_capacity(0);
    for &k in build {
        m.add(&k, 1);
    }
    let rows = truth_members(build)
        .into_iter()
        .map(|k| (k, *m.get(&k).expect("a build key must be in the count map")))
        .collect();
    (m.len(), rows)
}

fn check(build: &[u64], probes: &[u64]) -> usize {
    let truth = truth_counts(build);
    let mut m = FreqMap::with_capacity(0);
    for &k in build {
        m.add(&k, 1);
    }
    let idx = SemiJoinIndex::build(build);
    assert_eq!(m.len(), truth.len());
    for (k, v) in &truth {
        assert_eq!(m.get(k), Some(v));
        assert!(idx.contains(*k));
    }
    let mut seen = 0;
    let mut hits = 0;
    m.get_each(probes, |k, v| {
        assert_eq!(*k, probes[seen]);
        seen += 1;
        assert_eq!(v, truth.get(k));
        let present = truth.contains_key(k);
        assert_eq!(idx.contains(*k), present);
        hits += usize::from(present);
    });
    assert_eq!(seen, probes.len());
    assert_eq!(idx.count_matches(probes), hits);
    hits
}

fn parse(s: &str) -> Vec<u64> {
    s.split_whitespace()
        .map(|s| s.parse().expect("u64"))
        .collect()
}

fn main() {
    let arg = std::env::args().nth(1);
    let mode = arg.as_deref();
    let tty = mode == Some("--terminal");
    let counts = mode == Some("--counts");
    let mut build: Vec<u64> = vec![];
    let mut probes = vec![];
    if tty {
        std::panic::set_hook(Box::new(|info| {
            eprintln!("\x1b[2J\x1b[HFAIL {info}");
        }));
        println!("READY");
    }
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line.unwrap();
        if tty {
            for b in line.bytes() {
                match b {
                    b'r' => {
                        build.clear();
                        probes.clear();
                    }
                    b'd' => {
                        build.pop();
                    }
                    b's' => build.reverse(),
                    b'c' => {
                        if let Some(&last) = build.last() {
                            build.push(last);
                        }
                    }
                    b'x' => probes.clear(),
                    b'a' => build.push(build.last().copied().unwrap_or(0).wrapping_add(1)),
                    b'0'..=b'7' => build.push(
                        [0, 1, 63, 64, 127, 128, u64::MAX - 1, u64::MAX][(b - b'0') as usize],
                    ),
                    b'p' => probes.extend([0, 1, 63, 64, u64::MAX, 0]),
                    _ => continue,
                }
                if build.len() > 256 {
                    build.drain(..128);
                }
                if probes.len() > 256 {
                    probes.drain(..128);
                }
                check(&build, &probes);
            }
            let n = check(&build, &probes);
            print!(
                "\x1b[2J\x1b[HOK step={} keys={} probes={} hits={} members={}\r\n",
                i + 1,
                build.len(),
                probes.len(),
                n,
                truth_members(&build).len()
            );
        } else {
            let (a, b) = line.split_once('|').expect("build | probes");
            let build = parse(a);
            let probes = parse(b);
            if counts {
                let (len, rows) = map_counts(&build);
                let mut line = format!("len={len}");
                for (k, v) in rows {
                    line.push_str(&format!(" {k}:{v}"));
                }
                println!("{line}");
            } else {
                println!("{}", check(&build, &probes));
            }
        }
        io::stdout().flush().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    fn key() -> impl Strategy<Value = u64> {
        prop_oneof![
            any::<u64>(),
            0u64..130,
            (0u64..130).prop_map(|x| u64::MAX - x)
        ]
    }
    #[test]
    fn sparse_reservation_boundaries() {
        for distinct in [2u64, 128, 511, 512, 513, 1024] {
            let mut build: Vec<_> = (0..1024).map(|i| (i % distinct) << 40).collect();
            let probes = [0, 0, 1, (distinct - 1) << 40, distinct << 40, u64::MAX];
            assert_eq!(check(&build, &probes), 3);
            build.push(u64::MAX);
            assert_eq!(check(&build, &probes), 4);
            // Exercise growth after a low-cardinality prefix, then move all
            // the distinct keys to the front and check order independence.
            build.extend((1u64..4097).map(|i| i * 1009));
            let hits = check(&build, &build);
            build.reverse();
            assert_eq!(check(&build, &build), hits);
        }
    }

    proptest! {
        #[test]
        fn membership(keys in prop::collection::vec(key(),0..150), probes in prop::collection::vec(key(),0..100)) {
            let mut all=probes;
            all.extend_from_slice(&keys);
            let expected=check(&keys,&all);
            let mut changed=keys.clone();
            changed.reverse();
            changed.extend_from_slice(&keys);
            prop_assert_eq!(check(&changed,&all),expected);
        }

        #[test]
        fn consecutive(first in key(), n in 0usize..512, hole in any::<usize>()){
            let mut keys:Vec<_>=(0..n).map(|i|first.wrapping_add(i as u64)).collect();
            let mut probes=keys.clone();
            probes.extend([first.wrapping_sub(1),first.wrapping_add(n as u64)]);
            check(&keys,&probes);
            if n>0 {keys.remove(hole%n);check(&keys,&probes);}
        }
    }

    #[test]
    fn parallel_read_and_prefetch() {
        let keys: Vec<_> = (0..50000_u64)
            .map(|i| i.wrapping_mul(0x9e3779b97f4a7c15))
            .collect();
        let mut probes = keys.clone();
        probes.extend(keys.iter().map(|x| !x));
        let mut m = FreqMap::with_capacity(keys.len());
        for k in &keys {
            m.add(k, 1);
        }
        let truth: std::collections::BTreeSet<_> = keys.iter().copied().collect();
        let got = m.get_all(&probes);
        assert_eq!(got.len(), probes.len());
        for (k, v) in probes.iter().zip(got) {
            assert_eq!(v.copied(), truth.contains(k).then_some(1));
        }
        check(&keys, &probes);
    }
}
