#![cfg(feature = "count")]
//! The Gram stream's public contract: the exact normal-equation read, its failure arms, and the
//! i64/i128 push twins.
//!
//! The module's own tests cover the private lane layout and the i64 twin. This file drives only the
//! public API: an exact line, a noisy sample whose two normal equations are checked by
//! cross-multiplication, additivity over a split, the singular and empty refusals, the diagonal
//! accessor, and the `push`/`push_wide` agreement on the i64 carrier.
//!
//! Grade `tested`; nothing here is `proved`.

#![allow(
    clippy::similar_names,
    reason = "`sk`/`sv` and `skk`/`skv`/`svv` are the moment names of the normal equations; \
              renaming them would hide the cross-multiplication the test checks"
)]

use apeiron::stream::{Gram, GramWeights};

/// The six lanes are a monoid: pushing the two halves and adding the fields equals pushing the
/// whole sequence.
#[test]
fn the_lanes_are_additive_over_a_split() {
    let pairs = [
        (2i64, 3i64),
        (-1, 4),
        (5, -2),
        (0, 7),
        (-3, -6),
        (11, 5),
        (-7, -8),
    ];
    let mut whole = Gram::ZERO;
    for &(k, v) in &pairs {
        assert_eq!(whole.push(k, v), Some(()));
    }
    let mut left = Gram::ZERO;
    for &(k, v) in &pairs[..3] {
        assert_eq!(left.push(k, v), Some(()));
    }
    let mut right = Gram::ZERO;
    for &(k, v) in &pairs[3..] {
        assert_eq!(right.push(k, v), Some(()));
    }
    let sum = Gram {
        n: left.n + right.n,
        sk: left.sk + right.sk,
        sv: left.sv + right.sv,
        skk: left.skk + right.skk,
        skv: left.skv + right.skv,
        svv: left.svv + right.svv,
    };
    assert_eq!(sum, whole);
    assert_eq!(sum.read(), whole.read());
}

/// A line with integer slope and intercept is recovered exactly, not approximately.
#[test]
fn the_read_recovers_an_exact_line() {
    let mut g = Gram::ZERO;
    for k in -100i64..=100 {
        let v = 7 * k - 3;
        assert_eq!(g.push(k, v), Some(()));
    }
    let w = g.read().expect("201 distinct keys");
    assert_eq!(w.a_num, 7 * w.det, "the slope is 7");
    assert_eq!(w.b_num, -3 * w.det, "the intercept is -3");
    for k in [-100i64, -1, 0, 1, 100] {
        assert_eq!(
            w.predict_numerator(k),
            Some((7 * i128::from(k) - 3) * w.det),
            "k {k}"
        );
    }
}

/// The returned weights satisfy both normal equations exactly, by cross-multiplication with the
/// common denominator.
#[test]
fn the_read_satisfies_both_normal_equations() {
    let mut g = Gram::ZERO;
    for (k, v) in [(2i64, 3i64), (-1, 4), (5, -2), (0, 7), (-3, -6)] {
        assert_eq!(g.push(k, v), Some(()));
    }
    let w = g.read().expect("the normal matrix is invertible");
    assert!(w.det > 0);
    assert_eq!(
        g.skk * w.a_num + g.sk * w.b_num,
        g.skv * w.det,
        "Σk²·a + Σk·b = Σkv"
    );
    assert_eq!(
        g.sk * w.a_num + g.n * w.b_num,
        g.sv * w.det,
        "Σk·a + n·b = Σv"
    );
}

/// The diagonal is the sum of squares and the count is the number of pushes.
#[test]
fn the_diagonal_is_the_sum_of_squares() {
    let pairs = [(2i64, 3i64), (-1, 4), (5, -2)];
    let mut g = Gram::ZERO;
    let mut want = 0i128;
    for &(k, v) in &pairs {
        assert_eq!(g.push(k, v), Some(()));
        want += i128::from(k) * i128::from(k);
    }
    assert_eq!(g.diagonal(), want);
    assert_eq!(g.count(), 3);
}

/// The i64 carrier and the i128 body are the same arithmetic on the shared domain.
#[test]
fn push_and_push_wide_agree_on_the_i64_carrier() {
    let pairs = [(2i64, 3i64), (-1, 4), (5, -2), (0, 7), (-3, -6)];
    let mut narrow = Gram::ZERO;
    let mut wide = Gram::ZERO;
    for &(k, v) in &pairs {
        assert_eq!(narrow.push(k, v), Some(()));
        assert_eq!(wide.push_wide(i128::from(k), i128::from(v)), Some(()));
    }
    assert_eq!(narrow, wide);
    assert_eq!(narrow.read(), wide.read());
}

/// An empty or rank-deficient design refuses the read; it does not invent a slope.
#[test]
fn singular_designs_refuse() {
    assert_eq!(Gram::ZERO.read(), None);
    let mut one = Gram::ZERO;
    assert_eq!(one.push(3, 9), Some(()));
    assert_eq!(one.read(), None, "one point has no slope");
    let mut same_key = Gram::ZERO;
    assert_eq!(same_key.push(1, 2), Some(()));
    assert_eq!(same_key.push(1, 4), Some(()));
    assert_eq!(same_key.read(), None, "two values at one key have no slope");
}

/// A directly constructed accumulator with a negative determinant is normalised to a positive
/// denominator. Exact pushes cannot produce `det < 0` (the normal matrix is a Gram matrix); the
/// public fields allow it, so the defensive branch is driven here.
#[test]
fn a_negative_determinant_is_normalised() {
    let g = Gram {
        n: 1,
        sk: 2,
        sv: 3,
        skk: 0,
        skv: 4,
        svv: 5,
    };
    let w = g.read().expect("det = -4 is invertible");
    assert_eq!(
        w,
        GramWeights {
            a_num: 2,
            b_num: 8,
            det: 4,
        }
    );
}

/// The i128 lanes accept the full i64 square; the read refuses when its determinant leaves i128.
#[test]
fn the_extreme_i64_products_are_accepted_and_the_read_refuses() {
    let mut g = Gram::ZERO;
    assert_eq!(g.push(i64::MAX, i64::MAX), Some(()));
    let max = i128::from(i64::MAX);
    assert_eq!(g.skk, max * max);
    assert_eq!(g.read(), None, "one point has no slope");
    assert_eq!(g.push(i64::MIN, i64::MIN), Some(()));
    let min = i128::from(i64::MIN);
    assert_eq!(g.skk, max * max + min * min);
    assert_eq!(g.read(), None, "n·Σk² leaves i128");
}

/// The read refuses when `a_num`, `b_num` or the sign normalisation leaves `i128`, even though
/// `det` fits. The fields are public, so these arms are driven directly.
#[test]
fn the_read_refuses_each_numerator_overflow() {
    let a_overflow = Gram {
        n: 2,
        sk: 0,
        sv: 0,
        skk: 1,
        skv: i128::MAX,
        svv: 0,
    };
    assert_eq!(a_overflow.read(), None, "2·Σkv leaves i128");
    let b_overflow = Gram {
        n: 1,
        sk: 0,
        sv: i128::MAX,
        skk: 2,
        skv: 0,
        svv: 0,
    };
    assert_eq!(b_overflow.read(), None, "Σk²·Σv leaves i128");
    let neg_overflow = Gram {
        n: 1,
        sk: 0,
        sv: 0,
        skk: i128::MIN,
        skv: 0,
        svv: 0,
    };
    assert_eq!(neg_overflow.read(), None, "−i128::MIN leaves i128");
}

/// A value outside the sufficient domain may still read: the bound is sufficient, not necessary.
#[test]
fn a_value_outside_the_sufficient_domain_can_still_read() {
    let mut g = Gram::ZERO;
    assert_eq!(g.push(0, 0), Some(()));
    assert_eq!(g.push(1 << 31, 1), Some(()));
    let w = g.read().expect("det = 2^62");
    assert_eq!(
        w,
        GramWeights {
            a_num: 1 << 31,
            b_num: 0,
            det: 1 << 62,
        }
    );
}

/// `predict_numerator` refuses a product or sum that leaves `i128`.
#[test]
fn predict_numerator_refuses_overflow() {
    let steep = GramWeights {
        a_num: i128::MAX,
        b_num: 0,
        det: 1,
    };
    assert_eq!(steep.predict_numerator(2), None);
    let biased = GramWeights {
        a_num: 1,
        b_num: i128::MAX,
        det: 1,
    };
    assert_eq!(biased.predict_numerator(1), None);
    let exact = GramWeights {
        a_num: 2,
        b_num: 3,
        det: 1,
    };
    assert_eq!(exact.predict_numerator(4), Some(11));
}

/// A refused push leaves the public lanes unchanged.
#[test]
fn a_refused_push_leaves_the_state_unchanged() {
    let cases = [
        (
            Gram {
                n: i128::MAX,
                ..Gram::ZERO
            },
            0i64,
            0i64,
        ),
        (
            Gram {
                sk: i128::MAX,
                ..Gram::ZERO
            },
            1,
            0,
        ),
        (
            Gram {
                sv: i128::MAX,
                ..Gram::ZERO
            },
            0,
            1,
        ),
        (
            Gram {
                skk: i128::MAX,
                ..Gram::ZERO
            },
            2,
            0,
        ),
        (
            Gram {
                skv: i128::MAX,
                ..Gram::ZERO
            },
            1,
            2,
        ),
        (
            Gram {
                svv: i128::MAX,
                ..Gram::ZERO
            },
            0,
            2,
        ),
    ];
    for (mut g, k, v) in cases {
        let before = g;
        assert_eq!(g.push(k, v), None, "k {k}, v {v}");
        assert_eq!(g, before, "the state changed on a refused push");
    }
}
