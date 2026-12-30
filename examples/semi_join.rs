//! `cargo run --release --example semi_join`
//! O(n) input storage. Each repetition builds one index and probes 4n keys.
use apeiron::map::hashtrinity::{FreqMap, SemiJoinIndex};
use std::{hint::black_box, time::Instant};

fn main() {
    for size in [200_000_u32, 1_000_000] {
        let n = size as usize;
        let keys: Vec<_> = (0..n as u64).collect();
        let mut state = 0x101a_u64;
        // SplitMix64, matching the analytical semi-join input stream.
        let probes: Vec<_> = (0..4 * n)
            .map(|_| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                (z ^ (z >> 31)) % (2 * n as u64)
            })
            .collect();
        let expected = probes.iter().filter(|&&k| k < n as u64).count();
        for rep in 0..=5 {
            for arm in 0..2 {
                let indexed = (rep + arm) % 2 == 0;
                let start = Instant::now();
                let (build, probe, hits) = if indexed {
                    let index = SemiJoinIndex::build(black_box(&keys));
                    let built = Instant::now();
                    let hits = black_box(&index).count_matches(black_box(&probes));
                    (built - start, built.elapsed(), hits)
                } else {
                    let mut map = FreqMap::with_capacity(n);
                    for k in black_box(&keys) {
                        map.add(k, 1);
                    }
                    let built = Instant::now();
                    let map = black_box(&map);
                    let hits = black_box(&probes)
                        .iter()
                        .filter(|&k| map.get(k).is_some())
                        .count();
                    (built - start, built.elapsed(), hits)
                };
                assert_eq!(hits, expected);
                if rep != 0 {
                    let build_ns = build.as_secs_f64() * 1e9 / f64::from(size);
                    let probe_ns = probe.as_secs_f64() * 1e9 / f64::from(4 * size);
                    println!("n={n} rep={rep} indexed={indexed} build_ns={build_ns:.3} probe_ns={probe_ns:.3} hits={hits}");
                }
            }
        }
    }
}
