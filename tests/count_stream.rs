#![cfg(feature = "count")]
//! The count stream's public contract: the exact fold, the interpolated read, its normalization,
//! the derived discount and the vocabulary refusal.
//!
//! Grade `tested`; nothing here is `proved`. The Lean normalization statement is
//! `Substrate.Algebra.Neural.KneserNey.kn_normalizes`, an `anchor` on this host.

use apeiron::count_stream::CountStream;

/// The fold is order-free: the same multiset of observations gives the same counts and the same
/// read, whatever order it is pushed in.
#[test]
fn the_fold_is_order_free() {
    let observations = [
        (0u8, 1u8, 2u8),
        (2, 3, 4),
        (1, 2, 3),
        (0, 1, 2),
        (3, 4, 0),
        (2, 3, 4),
        (4, 0, 1),
    ];
    let mut forward = CountStream::new(5);
    for &(a, b, c) in &observations {
        assert_eq!(forward.push(a, b, c), Some(()));
    }
    let mut backward = CountStream::new(5);
    for &(a, b, c) in observations.iter().rev() {
        assert_eq!(backward.push(a, b, c), Some(()));
    }
    assert_eq!(forward.count(), backward.count());
    for a in 0..5 {
        for b in 0..5 {
            for c in 0..5 {
                assert_eq!(
                    forward.trigram_count(a, b, c),
                    backward.trigram_count(a, b, c),
                    "({a},{b},{c})"
                );
                assert_eq!(
                    forward.read(a, b, c),
                    backward.read(a, b, c),
                    "({a},{b},{c})"
                );
            }
        }
    }
}

/// Every conditional distribution is proper, including an unseen context that falls all the way to
/// the unigram.
#[test]
fn every_distribution_normalizes() {
    let mut s = CountStream::new(6);
    for &(a, b, c) in &[
        (0u8, 1u8, 2u8),
        (0, 1, 2),
        (0, 1, 3),
        (1, 2, 3),
        (2, 3, 4),
        (3, 4, 5),
        (4, 5, 0),
        (5, 0, 1),
    ] {
        assert_eq!(s.push(a, b, c), Some(()));
    }
    for &(a, b) in &[(0u8, 1u8), (1, 2), (3, 4), (4, 5), (2, 2), (5, 5)] {
        let sum: f64 = s.distribution(a, b).expect("in range").iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "({a},{b}) sums to {sum}");
    }
}

/// One observation of a two-symbol context shaves exactly the discount and hands it to the lower
/// order; the seen and unseen symbols sum to one.
#[test]
fn one_observation_splits_the_mass_by_the_discount() {
    let mut s = CountStream::with_parameters(2, 0.5, 0.25, 0.25).expect("in range");
    assert_eq!(s.push(0, 0, 0), Some(()));
    let p1_seen = 1.5 / 2.0;
    let p1_unseen = 0.5 / 2.0;
    let p2_seen = 0.75 + 0.25 * p1_seen;
    let p2_unseen = 0.25 * p1_unseen;
    let p3_seen = 0.75 + 0.25 * p2_seen;
    let p3_unseen = 0.25 * p2_unseen;
    assert!((s.read(0, 0, 0).expect("in range") - p3_seen).abs() < 1e-15);
    assert!((s.read(0, 0, 1).expect("in range") - p3_unseen).abs() < 1e-15);
    assert!((p3_seen + p3_unseen - 1.0).abs() < 1e-15);
}

/// The discount is estimated from the count-of-counts, not supplied by the caller.
#[test]
fn the_discount_is_derived() {
    let mut s = CountStream::new(4);
    // The bigram table gets counts 2, 1 and 1: n1 = 2, n2 = 1, so D = 2/(2 + 2) = 0.5.
    for &(a, b, c) in &[(0u8, 0u8, 0u8), (0, 0, 0), (0, 0, 1), (0, 0, 2)] {
        assert_eq!(s.push(a, b, c), Some(()));
    }
    let (d2, d3) = s.derive_discounts();
    assert!((d2 - 0.5).abs() < 1e-15, "bigram discount {d2}");
    assert!((0.1..=0.9).contains(&d3), "trigram discount {d3}");
}

/// A symbol outside the alphabet refuses before any lane changes.
#[test]
fn an_out_of_vocabulary_symbol_refuses() {
    let mut s = CountStream::new(3);
    assert_eq!(s.push(0, 1, 3), None);
    assert_eq!(s.count(), 0);
    assert_eq!(s.unigram_count(0), Some(0));
    assert_eq!(s.bigram_count(1, 0), Some(0));
    assert_eq!(s.trigram_count(0, 1, 0), Some(0));
    assert_eq!(s.read(0, 1, 3), None);
    assert_eq!(s.distribution(3, 1), None);
}

/// The read sees only the observations already pushed: the same context changes after the fold.
#[test]
fn the_read_learns_at_test_time() {
    let mut s = CountStream::new(4);
    let before = s.read(0, 1, 2).expect("in range");
    assert_eq!(s.push(0, 1, 2), Some(()));
    let after = s.read(0, 1, 2).expect("in range");
    assert!(
        after > before,
        "the folded symbol is more likely: {before} -> {after}"
    );
    assert_eq!(s.count(), 1);
}
