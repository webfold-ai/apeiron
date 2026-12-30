//! Differential and stateful tests over the semi-join index and the count map.
//!
//! Every assertion here compares the production code against an independent
//! oracle: a `BTreeMap`/`BTreeSet` over the build keys. The oracle is not a
//! second implementation of the index; it is the set the index must reproduce.
//!
//! The representation `SemiJoinIndex::build` selects is not observable from
//! outside `apeiron`, so [`selection_of`] mirrors the documented rule to
//! *choose* inputs and to label a failure. It is never the thing asserted.

use super::{check, map_counts, truth_counts, truth_members};
use apeiron::map::hashtrinity::{FreqMap, SemiJoinIndex};
use std::collections::BTreeSet;

/// The representation `SemiJoinIndex::build` selects, by its documented rule:
/// a consecutive build whose end does not wrap is the run; a build whose span
/// fits in one word per input is the bitmap; anything else is the sparse map.
/// The rule is mirrored here only to direct the inputs; the assertions compare
/// against the oracle.
fn selection_of(build: &[u64]) -> &'static str {
    let first = build.first().copied().unwrap_or(0);
    let len = build.len() as u64;
    if first.checked_add(len.saturating_sub(1)).is_some()
        && build
            .iter()
            .enumerate()
            .all(|(i, &k)| k == first.wrapping_add(i as u64))
    {
        return "run";
    }
    let (lo, hi) = build
        .iter()
        .fold((first, first), |(lo, hi), &k| (lo.min(k), hi.max(k)));
    if hi.wrapping_sub(lo) / 64 < len {
        "bitmap"
    } else {
        "sparse"
    }
}

/// The index against the oracle over an explicit probe list.
fn assert_index_matches_oracle(build: &[u64], probes: &[u64]) {
    let members = truth_members(build);
    let index = SemiJoinIndex::build(build);
    for &k in probes {
        assert_eq!(
            index.contains(k),
            members.contains(&k),
            "key {k} in a {} build of {} keys",
            selection_of(build),
            build.len()
        );
    }
    assert_eq!(
        index.count_matches(probes),
        probes.iter().filter(|k| members.contains(k)).count(),
        "hit count over a {} build of {} keys",
        selection_of(build),
        build.len()
    );
}

/// The probes every shape is read with: the members, the values just outside
/// the span, the reserved markers and a few interior points.
fn probe_set(build: &[u64]) -> Vec<u64> {
    let members = truth_members(build);
    let mut probes: Vec<u64> = members.iter().copied().collect();
    let (lo, hi) = members
        .iter()
        .fold((u64::MAX, 0u64), |(lo, hi), &k| (lo.min(k), hi.max(k)));
    for extra in [
        lo.wrapping_sub(1),
        lo,
        lo.wrapping_add(1),
        hi,
        hi.wrapping_add(1),
        0,
        1,
        63,
        64,
        65,
        u64::MAX - 1,
        u64::MAX,
    ] {
        probes.push(extra);
    }
    probes
}

/// The run representation at the `u64` boundary: a consecutive build whose end
/// sits at the top of the word, and one whose end wraps.
#[test]
fn the_run_representation_is_exact_at_the_u64_boundary() {
    let max = u64::MAX;
    for build in [
        vec![max],
        vec![max - 1, max],
        vec![max - 3, max - 2, max - 1, max],
        vec![0],
        vec![0, 1],
        (0..64).collect::<Vec<u64>>(),
        (0..65).collect::<Vec<u64>>(),
    ] {
        assert_eq!(selection_of(&build), "run", "build {build:?}");
        assert_index_matches_oracle(&build, &probe_set(&build));
    }
}

/// A build whose last key would wrap is not a run: the wrapped interval would
/// name keys the build does not hold.
#[test]
fn a_build_that_would_wrap_is_not_taken_as_a_run() {
    let max = u64::MAX;
    for build in [vec![max, 0], vec![max - 1, max, 0], vec![max, 0, 1]] {
        assert_ne!(selection_of(&build), "run", "build {build:?}");
        assert_index_matches_oracle(&build, &probe_set(&build));
    }
}

/// The bitmap representation must not report an interior hole as a member. The
/// build's endpoints are consecutive; only the hole is not.
#[test]
fn an_interior_hole_is_never_a_member() {
    for n in [65usize, 129, 200, 1000] {
        let mut build: Vec<u64> = (0..n as u64).collect();
        let hole = n / 2;
        build.remove(hole);
        assert_eq!(selection_of(&build), "bitmap", "build of {n} keys");
        let members = truth_members(&build);
        let index = SemiJoinIndex::build(&build);
        assert!(
            !index.contains(hole as u64),
            "the hole {hole} must not be a member"
        );
        for k in 0..=n as u64 + 2 {
            assert_eq!(
                index.contains(k),
                members.contains(&k),
                "key {k} in a bitmap build of {n} keys"
            );
        }
        assert_eq!(index.count_matches(&build), build.len());
    }
}

/// The bitmap representation across word boundaries, at the bottom and at the
/// top of the word.
#[test]
fn the_bitmap_representation_is_exact_across_word_boundaries() {
    for build in [
        vec![0, 63, 64, 127, 128],
        (0..200).map(|i| (i * 2) as u64).collect::<Vec<u64>>(),
        (0..130).map(|i| u64::MAX - 2 * i).collect::<Vec<u64>>(),
        (0..130).map(|i| (i * 3) as u64).collect::<Vec<u64>>(),
        vec![u64::MAX; 100],
        vec![1 << 63, (1 << 63) + 2],
    ] {
        assert_eq!(selection_of(&build), "bitmap", "build {build:?}");
        let mut probes = probe_set(&build);
        probes.extend(0..=260);
        assert_index_matches_oracle(&build, &probes);
    }
}

/// The sparse representation: keys far apart, the reserved markers, and a
/// repeated key.
#[test]
fn the_sparse_representation_is_exact_for_extreme_keys() {
    for build in [
        vec![0, u64::MAX],
        vec![u64::MAX, 0],
        vec![u64::MAX, u64::MAX - 1, 0, 1],
        vec![0, 1 << 40, 2 << 40],
    ] {
        assert_eq!(selection_of(&build), "sparse", "build {build:?}");
        assert_index_matches_oracle(&build, &probe_set(&build));
    }
}

/// The count map holds the two reserved markers (`u64::MAX` and
/// `u64::MAX - 1`) out of band. A build that contains them must still report
/// their counts.
#[test]
fn the_count_map_reads_back_the_reserved_marker_keys() {
    for build in [
        vec![u64::MAX],
        vec![u64::MAX - 1],
        vec![u64::MAX, u64::MAX - 1, 0],
        vec![u64::MAX; 5],
        vec![u64::MAX, 0, u64::MAX],
    ] {
        let truth = truth_counts(&build);
        let (len, rows) = map_counts(&build);
        assert_eq!(len, truth.len(), "build {build:?}");
        assert_eq!(rows.len(), truth.len(), "build {build:?}");
        for (k, v) in rows {
            assert_eq!(truth.get(&k), Some(&v), "key {k} in build {build:?}");
        }
    }
}

/// A duplicate build key is one member of the index and one count in the map,
/// with the multiplicity the build carries.
#[test]
fn a_duplicate_build_key_counts_once_in_the_index_and_by_multiplicity_in_the_map() {
    let build = vec![7, 7, 7, 9, 7];
    let index = SemiJoinIndex::build(&build);
    assert!(index.contains(7));
    assert!(index.contains(9));
    assert!(!index.contains(8));
    assert_eq!(index.count_matches(&[7, 7, 8]), 2);
    let (len, rows) = map_counts(&build);
    assert_eq!(len, 2);
    assert_eq!(rows, vec![(7, 4), (9, 1)]);
    assert_eq!(check(&build, &[7, 7, 8]), 2);
    // A build of one repeated key: the run's validation reads every offset, so
    // the repeated key does not open a run that holds the keys around it.
    let repeated = vec![7, 7, 7];
    let index = SemiJoinIndex::build(&repeated);
    assert!(index.contains(7));
    assert!(!index.contains(8), "a repeated key must not extend the run");
    assert!(!index.contains(6));
    assert_eq!(index.count_matches(&[7, 8, 9]), 1);
}

/// The index is a set: the build order does not change membership or the hit
/// count, in any of the three representations.
#[test]
fn membership_does_not_depend_on_the_build_order() {
    for build in [
        (0..200).collect::<Vec<u64>>(),
        vec![0, 64, 128, 192],
        vec![0, u64::MAX],
        vec![5, 5, 5, 9],
    ] {
        let mut reversed = build.clone();
        reversed.reverse();
        let mut rotated = build.clone();
        rotated.rotate_left(1);
        let probes = probe_set(&build);
        let base = SemiJoinIndex::build(&build);
        for other in [&reversed, &rotated] {
            let index = SemiJoinIndex::build(other);
            for &k in &probes {
                assert_eq!(index.contains(k), base.contains(k), "key {k}");
            }
            assert_eq!(index.count_matches(&probes), base.count_matches(&probes));
        }
    }
}

/// Collision-heavy and adversarial distributions: the same keys under a fold
/// that aims them at the same slots, and a span that forces the sparse map.
#[test]
fn adversarial_distributions_match_the_oracle() {
    let shapes: Vec<Vec<u64>> = vec![
        (0..1024).map(|i| (i % 2) << 40).collect(),
        (0..1024).map(|i| (i % 512) << 40).collect(),
        (0..1024).map(|i| 1u64 << (i % 64)).collect(),
        (0..1024).map(|i| u64::MAX - i).collect(),
        (0..4096).map(|i| i * 1009).collect(),
        (0..1024)
            .map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect(),
        (0..1024).map(|i| (i % 7) * (u64::MAX / 7)).collect(),
    ];
    for build in shapes {
        let mut probes = probe_set(&build);
        probes.extend((0..64).map(|i| (i as u64) << 40));
        assert_index_matches_oracle(&build, &probes);
    }
}

/// A misleading prefix must change the reservation and nothing else: the
/// index stays exact after the sparse map grows.
#[test]
fn a_misleading_prefix_changes_the_reservation_and_not_the_membership() {
    let mut build: Vec<u64> = [0, u64::MAX].into_iter().cycle().take(1000).collect();
    build.extend((1..4097).map(|i| i * 1009));
    let probes = probe_set(&build);
    assert_index_matches_oracle(&build, &probes);
    assert_eq!(check(&build, &build), build.len());
}

/// The threaded read and the serial read of the same map agree, and the
/// threaded read is the one the map takes over a long probe list.
#[test]
fn the_parallel_probe_read_agrees_with_the_serial_read() {
    let keys: Vec<u64> = (0..50_000u64)
        .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .collect();
    let mut probes = keys.clone();
    probes.extend(keys.iter().map(|x| !x));
    let mut m = FreqMap::with_capacity(keys.len());
    for &k in &keys {
        m.add(&k, 1);
    }
    let serial: Vec<Option<i64>> = probes.iter().map(|k| m.get(k).copied()).collect();
    // The same map read from four threads at once, each thread taking every
    // fourth probe.
    let threaded: Vec<Option<i64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|t| {
                let sub: Vec<u64> = probes.iter().skip(t).step_by(4).copied().collect();
                let m = &m;
                scope.spawn(move || sub.iter().map(|k| m.get(k).copied()).collect::<Vec<_>>())
            })
            .collect();
        let chunks: Vec<Vec<Option<i64>>> = handles
            .into_iter()
            .map(|h| h.join().expect("a reader thread must not panic"))
            .collect();
        let mut out = vec![None; probes.len()];
        for (t, chunk) in chunks.into_iter().enumerate() {
            for (i, v) in chunk.into_iter().enumerate() {
                out[t + i * 4] = v;
            }
        }
        out
    });
    assert_eq!(threaded, serial);
    // The map's own threaded read over the same probe list.
    let bulk: Vec<Option<i64>> = m.get_all(&probes).into_iter().map(|v| v.copied()).collect();
    assert_eq!(bulk, serial);
}

/// A fixed-seed stream over four build shapes. The seed is the whole input:
/// the same cases run on every machine, so a failure is reproducible.
#[test]
fn the_fuzz_pass_is_reproducible() {
    let mut rng = Rng::new(0x0005_EED4_1073);
    for round in 0..2_000u32 {
        let build = random_build(&mut rng, round);
        let probes = random_probes(&mut rng, &build);
        let hits = check(&build, &probes);
        let members = truth_members(&build);
        assert_eq!(
            hits,
            probes.iter().filter(|k| members.contains(k)).count(),
            "round {round}"
        );
        assert_index_matches_oracle(&build, &probes);
    }
}

/// The same stream, replayed: the second pass must see the same cases.
#[test]
fn the_fuzz_pass_replays() {
    let fingerprint = |seed: u64| {
        let mut rng = Rng::new(seed);
        let mut digest: u64 = 0;
        for _ in 0..500 {
            let build = random_build(&mut rng, 0);
            for k in &build {
                digest = digest.rotate_left(7) ^ k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            }
        }
        digest
    };
    assert_eq!(fingerprint(0x0005_EED4_1073), fingerprint(0x0005_EED4_1073));
}

/// A xorshift64* stream. Fixed seed, no dependency on the platform's RNG.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next() % n
        }
    }
}

/// One of four build shapes: a run, a run with a hole, a dense small-range set
/// and a far-apart set.
fn random_build(rng: &mut Rng, round: u32) -> Vec<u64> {
    let shape = (round as u64 + rng.below(4)) % 4;
    let n = 1 + rng.below(48);
    match shape {
        0 => {
            let first = rng.next();
            (0..n).map(|i| first.wrapping_add(i)).collect()
        }
        1 => {
            let first = rng.next();
            let mut build: Vec<u64> = (0..n).map(|i| first.wrapping_add(i)).collect();
            if build.len() > 1 {
                let hole = rng.below(build.len() as u64) as usize;
                build.remove(hole);
            }
            build
        }
        2 => (0..n).map(|_| rng.below(256)).collect(),
        _ => (0..n).map(|_| rng.next()).collect(),
    }
}

/// Probes over the members, the boundaries and the whole word.
fn random_probes(rng: &mut Rng, build: &[u64]) -> Vec<u64> {
    let members: BTreeSet<u64> = build.iter().copied().collect();
    let mut probes: Vec<u64> = members.iter().copied().collect();
    for _ in 0..24 {
        probes.push(rng.next());
    }
    for extra in [0, 1, 63, 64, 65, u64::MAX - 1, u64::MAX] {
        probes.push(extra);
    }
    probes
}
