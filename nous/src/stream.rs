//! The parabolic (`sigma = 0`) streaming state: the `A = I` face of the trichotomy, exact in `i64`.
//!
//! Two cells hold four lanes. Each token adds `(k·v, v)` to `num` and `(k, 1)` to `den`; a query
//! multiplies `(1, q)` by each cell at [`Sigma::Parabolic`] and reads the second slot, which is the
//! numerator and denominator of `(V + q·S) / (N + q·z)`. The caller divides; the read does not
//! round.
//!
//! The Lean specification is `Nous.Model.ParabolicAttention`
//! (`proof/corpus/Nous/Model/ParabolicAttention.lean`): [`Parabolic::push`] is `stateStep`,
//! [`Parabolic::read`] is the cell form of `stateNum`/`stateDen` (`ringMul_query_num`,
//! `ringMul_query_den`), and `parabolic_streaming_exact` states that the streaming read equals the
//! pairwise sums. The module depends on [`apeiron::cell`] only.
//!
//! The same four lanes carry the hyperbolic face. At `sigma = 1` the roots are `r = ±1`, and
//! [`Parabolic::channel`] reads each cell there: [`Channel::Upper`] is `ringUpper 1`, giving
//! `(S + V, z + N)`; [`Channel::Lower`] is `ringUpper (-1)`, equivalently `ringLower 1`, giving
//! `(S - V, z - N)`. The two channel reads multiply to the norm form,
//! `ringNormForm_eq_upper_mul_lower`.
//!
//! [`Gram`] is the sibling training statistic: the same `(k, v)` pushes complete the Gram of the
//! design row `[k, 1]` (`Σ k²`, `Σ k·v`, `Σ v²`, `Σ k`, `Σ v`, `Σ 1`), and [`Gram::read`] solves
//! the scalar linear readout once from the normal equations. It is not a projection path and it
//! does not change the four-lane state.

use apeiron::cell::{Cell, Sigma};

/// A root of `sigma = 1`: the upper channel at `r = +1` or the lower at `r = -1`.
///
/// `Channel::root` is the `r` that [`Parabolic::channel`] uses, so the enum names which of
/// `ringUpper` and `ringLower` a read is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Channel {
    /// The root `r = +1`, the upper channel `a + b` (`ringUpper`).
    Upper,
    /// The root `r = -1`, the lower channel `a - b` (`ringUpper (-1)`, equivalently `ringLower 1`).
    Lower,
}

impl Channel {
    /// The root this channel reads at: `+1` or `-1`. Its square is `sigma = 1`.
    #[must_use]
    pub const fn root(self) -> i64 {
        match self {
            Self::Upper => 1,
            Self::Lower => -1,
        }
    }
}

/// The four-lane parabolic stream state: `num = (S, V)` and `den = (z, N)`.
///
/// `S = Σ k_i·v_i`, `V = Σ v_i`, `z = Σ k_i` and `N = Σ 1`. The fields are the two cells the Lean
/// state calls `(S, V)` and `(z, N)`; the readout is [`Parabolic::read`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Parabolic {
    /// The numerator cell `(S, V)`: the accumulated `(k·v, v)` token cells.
    pub num: Cell<i64>,
    /// The denominator cell `(z, N)`: the accumulated `(k, 1)` token cells.
    pub den: Cell<i64>,
}

impl Parabolic {
    /// The empty state: `num = (0, 0)` and `den = (0, 0)`.
    pub const ZERO: Self = Self {
        num: Cell { a: 0, b: 0 },
        den: Cell { a: 0, b: 0 },
    };

    /// Add one `(k, v)` token: `num += (k·v, v)` and `den += (k, 1)`.
    ///
    /// Every lane product and sum is checked `i64` arithmetic. `None` is returned on overflow and
    /// the state is left unchanged: all four candidate lanes are computed before any is stored.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space: one checked multiply and four checked adds.
    #[allow(
        clippy::similar_names,
        reason = "`num_a`/`num_b` and `den_a`/`den_b` name the two lanes of each cell"
    )]
    pub fn push(&mut self, k: i64, v: i64) -> Option<()> {
        let kv = k.checked_mul(v)?;
        let num_a = self.num.a.checked_add(kv)?;
        let num_b = self.num.b.checked_add(v)?;
        let den_a = self.den.a.checked_add(k)?;
        let den_b = self.den.b.checked_add(1)?;
        self.num = Cell::new(num_a, num_b);
        self.den = Cell::new(den_a, den_b);
        Some(())
    }

    /// Read the state against `q`: `(V + q·S, N + q·z)`, the numerator and denominator of the
    /// parabolic attention ratio.
    ///
    /// One [`Cell::checked_mul`] at [`Sigma::Parabolic`] per cell, then the second slot of each
    /// product. The caller divides; the read does not round. `None` on overflow of a lane.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space: two checked cell multiplies, each a fixed count of scalar steps.
    #[must_use]
    pub fn read(&self, q: i64) -> Option<(i64, i64)> {
        let query = Cell::new(1, q);
        let num = query.checked_mul(Sigma::Parabolic, self.num)?;
        let den = query.checked_mul(Sigma::Parabolic, self.den)?;
        Some((num.b, den.b))
    }

    /// Read both cells at a root of `sigma = 1`: `(S + r·V, z + r·N)`.
    ///
    /// `Upper` gives `ringUpper 1` of each cell; `Lower` gives `ringUpper (-1)`, equivalently
    /// `ringLower 1`. The first lane is the numerator, the second the denominator. On the pushed
    /// pairs the lane is `Σ v_i·(k_i + r)` over `Σ (k_i + r)`; the caller divides. `None` when a
    /// channel leaves `i64` — `Lower` refuses a lane of `i64::MIN`, where `Upper` succeeds.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space: two checked adds or subtracts.
    #[must_use]
    pub fn channel(&self, channel: Channel) -> Option<(i64, i64)> {
        let (num, den) = match channel {
            Channel::Upper => (
                self.num.a.checked_add(self.num.b)?,
                self.den.a.checked_add(self.den.b)?,
            ),
            Channel::Lower => (
                self.num.a.checked_sub(self.num.b)?,
                self.den.a.checked_sub(self.den.b)?,
            ),
        };
        Some((num, den))
    }
}

/// The six checked `i128` sufficient statistics of the scalar linear readout `v ≈ a·k + b`.
///
/// The lanes are `n = Σ 1`, `sk = Σ k`, `sv = Σ v`, `skk = Σ k²`, `skv = Σ k·v` and
/// `svv = Σ v²`. They are the Gram of the design row `[k, 1]` and its cross terms with `v`;
/// [`Gram::read`] solves the normal equations once. The accumulator is a sibling of
/// [`Parabolic`], not a field of it, so the four-lane stream state and its container measurement
/// stand.
///
/// The Lean specification is `Nous.Model.GramReadout` (`gramScan_eq`, `solveA_normal`,
/// `solveB_normal`), written before this body. It is an unbuilt `anchor`: the Rust body is not
/// extracted, so no theorem refines it yet.
///
/// Every lane is checked `i128`; a refused push leaves the accumulator unchanged. The sufficient
/// domain for the read is `|k|, |v| < 2²⁵` and `n < 2²⁵`: then `skk`, `skv` and `svv` are below
/// `2⁷⁵`, `sk` and `sv` below `2⁵⁰`, `|det|` and `|a_num|` below `2¹⁰¹`, and `|b_num|` below
/// `2¹²⁶`, inside `i128`. The binding term is `b_num`: its products are `2^{2b+3a}` for `n < 2^b` and
/// `|k|, |v| < 2^a`, and `2·25 + 3·25 = 125`. A value outside that domain may still accumulate
/// and read; the checked operations are the authority, not the bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[allow(
    clippy::similar_names,
    reason = "`sk`/`sv` and `skk`/`skv`/`svv` are the standard moment names (sum k, sum v, sum k², \
              sum k·v, sum v²); renaming them would hide the normal equations"
)]
pub struct Gram {
    /// The token count `Σ 1`.
    pub n: i128,
    /// The first moment `Σ k`.
    pub sk: i128,
    /// The target moment `Σ v`.
    pub sv: i128,
    /// The Gram diagonal `Σ k²`.
    pub skk: i128,
    /// The Gram cross term `Σ k·v`.
    pub skv: i128,
    /// The target square `Σ v²`.
    pub svv: i128,
}

impl Gram {
    /// The empty accumulator.
    pub const ZERO: Self = Self {
        n: 0,
        sk: 0,
        sv: 0,
        skk: 0,
        skv: 0,
        svv: 0,
    };

    /// Add one `(k, v)` token, widening the stream's `i64` carrier to the `i128` lanes.
    ///
    /// This is the production entry: it delegates to the checked [`Gram::push_wide`] body, so the
    /// i64 and i128 lanes are the same arithmetic. `None` on overflow, with the state unchanged.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space: one widening and the six checked lanes of [`Gram::push_wide`].
    pub fn push(&mut self, k: i64, v: i64) -> Option<()> {
        self.push_wide(i128::from(k), i128::from(v))
    }

    /// Add one `(k, v)` token to the six `i128` lanes: the body [`Gram::push`] delegates to.
    ///
    /// Every product and sum is checked. All six candidate lanes are computed before any is
    /// stored, so a refusal leaves the accumulator unchanged.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space: three checked products and six checked adds.
    pub fn push_wide(&mut self, k: i128, v: i128) -> Option<()> {
        let kk = k.checked_mul(k)?;
        let kv = k.checked_mul(v)?;
        let vv = v.checked_mul(v)?;
        let n = self.n.checked_add(1)?;
        let sk = self.sk.checked_add(k)?;
        let sv = self.sv.checked_add(v)?;
        let skk = self.skk.checked_add(kk)?;
        let skv = self.skv.checked_add(kv)?;
        let svv = self.svv.checked_add(vv)?;
        self.n = n;
        self.sk = sk;
        self.sv = sv;
        self.skk = skk;
        self.skv = skv;
        self.svv = svv;
        Some(())
    }

    /// Solve the normal equations once and return the exact weights as a common denominator.
    ///
    /// `a = a_num / det` and `b = b_num / det`, with `det > 0` after normalisation. `None` when
    /// the design is singular (`det = 0`, including an empty accumulator) or when a product leaves
    /// `i128`; no rounding is performed.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space: six checked products, three checked sums and a sign normalisation.
    #[must_use]
    pub fn read(&self) -> Option<GramWeights> {
        let det = self
            .n
            .checked_mul(self.skk)?
            .checked_sub(self.sk.checked_mul(self.sk)?)?;
        if det == 0 {
            return None;
        }
        let a_num = self
            .n
            .checked_mul(self.skv)?
            .checked_sub(self.sk.checked_mul(self.sv)?)?;
        let b_num = self
            .skk
            .checked_mul(self.sv)?
            .checked_sub(self.sk.checked_mul(self.skv)?)?;
        if det < 0 {
            return Some(GramWeights {
                a_num: a_num.checked_neg()?,
                b_num: b_num.checked_neg()?,
                det: det.checked_neg()?,
            });
        }
        Some(GramWeights { a_num, b_num, det })
    }

    /// The token count `Σ 1`.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    #[must_use]
    pub const fn count(&self) -> i128 {
        self.n
    }

    /// The Gram diagonal `Σ k²`, the stream's contribution to a calibration diagonal.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    #[must_use]
    pub const fn diagonal(&self) -> i128 {
        self.skk
    }
}

/// The exact solution of the normal equations, as a common denominator: `a = a_num / det` and
/// `b = b_num / det`. [`Gram::read`] normalises `det` positive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GramWeights {
    /// The slope numerator.
    pub a_num: i128,
    /// The intercept numerator.
    pub b_num: i128,
    /// The common denominator, positive.
    pub det: i128,
}

impl GramWeights {
    /// The slope `a` as `f64`: a display and scoring aid, not the exact read.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        reason = "the f64 form is a scoring aid; the exact read is `a_num` over `det`"
    )]
    pub fn a(self) -> f64 {
        self.a_num as f64 / self.det as f64
    }

    /// The intercept `b` as `f64`: a display and scoring aid, not the exact read.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        reason = "the f64 form is a scoring aid; the exact read is `b_num` over `det`"
    )]
    pub fn b(self) -> f64 {
        self.b_num as f64 / self.det as f64
    }

    /// The numerator of `a·k + b` over `det`, or `None` when the product leaves `i128`.
    ///
    /// # Complexity
    ///
    /// `O(1)` time and space: one checked multiply and one checked add.
    #[must_use]
    pub fn predict_numerator(self, k: i64) -> Option<i128> {
        self.a_num
            .checked_mul(i128::from(k))?
            .checked_add(self.b_num)
    }
}

#[cfg(test)]
#[allow(
    clippy::similar_names,
    reason = "`num`/`den` and `want_num`/`want_den` are the two readout lanes"
)]
mod tests {
    use super::*;

    /// The pairwise numerator and denominator in `i128`: `Σ (1 + q·k_i)·v_i` and `Σ (1 + q·k_i)`.
    fn pairwise(pairs: &[(i64, i64)], q: i64) -> (i128, i128) {
        let mut num = 0i128;
        let mut den = 0i128;
        for &(k, v) in pairs {
            let score = i128::from(1i64) + i128::from(q) * i128::from(k);
            num += score * i128::from(v);
            den += score;
        }
        (num, den)
    }

    /// The state after pushing every pair in order.
    fn pushed(pairs: &[(i64, i64)]) -> Parabolic {
        let mut st = Parabolic::ZERO;
        for &(k, v) in pairs {
            assert_eq!(st.push(k, v), Some(()));
        }
        st
    }

    /// The pairwise channel lanes in `i128`: `Σ (k_i + r)·v_i` and `Σ (k_i + r)`.
    fn pairwise_channel(pairs: &[(i64, i64)], r: i64) -> (i128, i128) {
        let mut num = 0i128;
        let mut den = 0i128;
        for &(k, v) in pairs {
            let w = i128::from(k) + i128::from(r);
            num += w * i128::from(v);
            den += w;
        }
        (num, den)
    }

    /// Every ordering of `0..n`, generated by Heap's algorithm.
    fn permutations(n: usize) -> Vec<Vec<usize>> {
        fn generate(k: usize, order: &mut [usize], out: &mut Vec<Vec<usize>>) {
            if k <= 1 {
                out.push(order.to_vec());
                return;
            }
            generate(k - 1, order, out);
            let mut i = 0usize;
            while i < k - 1 {
                if k.is_multiple_of(2) {
                    order.swap(i, k - 1);
                } else {
                    order.swap(0, k - 1);
                }
                generate(k - 1, order, out);
                i += 1;
            }
        }
        let mut order: Vec<usize> = (0..n).collect();
        let mut out = Vec::new();
        generate(n, &mut order, &mut out);
        out
    }

    #[test]
    fn empty_state_reads_zero() {
        for q in [0i64, 1, -1, i64::MAX, i64::MIN] {
            assert_eq!(Parabolic::ZERO.read(q), Some((0, 0)), "q {q}");
            assert_eq!(Parabolic::default().read(q), Some((0, 0)), "q {q}");
        }
    }

    #[test]
    fn read_matches_the_pairwise_sums() {
        let pairs = [(2i64, 3i64), (-1, 4), (5, -2), (0, 7), (-3, -6)];
        let st = pushed(&pairs);
        for q in [0i64, 1, -2, 7, 11, -1_000_000] {
            let (want_num, want_den) = pairwise(&pairs, q);
            let (num, den) = st.read(q).expect("no lane leaves i64");
            // Exact pair equality, not ratio equality: a scaled `(c·num, c·den)` must fail.
            assert_eq!(
                (i128::from(num), i128::from(den)),
                (want_num, want_den),
                "q {q}"
            );
        }
    }

    #[test]
    fn read_does_not_divide_by_a_zero_normalizer() {
        let mut st = Parabolic::ZERO;
        assert_eq!(st.push(-1, 5), Some(()));
        assert_eq!(st.read(1), Some((0, 0)), "the normaliser is zero");
    }

    #[test]
    fn channel_roots_square_to_the_hyperbolic_sigma() {
        for channel in [Channel::Upper, Channel::Lower] {
            let r = channel.root();
            assert_eq!(r * r, Sigma::Hyperbolic.value(), "{channel:?}");
        }
        assert_eq!(Channel::Upper.root(), 1);
        assert_eq!(Channel::Lower.root(), -1);
    }

    #[test]
    fn empty_state_reads_zero_on_both_channels() {
        for channel in [Channel::Upper, Channel::Lower] {
            assert_eq!(Parabolic::ZERO.channel(channel), Some((0, 0)));
            assert_eq!(Parabolic::default().channel(channel), Some((0, 0)));
        }
    }

    #[test]
    fn channel_reads_match_the_pairwise_channel_sums() {
        let pairs = [(2i64, 3i64), (-1, 4), (5, -2), (0, 7), (-3, -6)];
        let st = pushed(&pairs);
        for channel in [Channel::Upper, Channel::Lower] {
            let (want_num, want_den) = pairwise_channel(&pairs, channel.root());
            let (num, den) = st.channel(channel).expect("no lane leaves i64");
            // Exact pair equality, as for `read`: a scaled pair must fail.
            assert_eq!(
                (i128::from(num), i128::from(den)),
                (want_num, want_den),
                "{channel:?}"
            );
        }
    }

    #[test]
    fn channel_agrees_with_the_cell_accessors() {
        let st = pushed(&[(2i64, 3i64), (-1, 4), (5, -2)]);
        let (upper_num, upper_den) = st.channel(Channel::Upper).expect("in range");
        assert_eq!(Some(upper_num), st.num.upper(Sigma::Hyperbolic));
        assert_eq!(Some(upper_den), st.den.upper(Sigma::Hyperbolic));
        let (lower_num, lower_den) = st.channel(Channel::Lower).expect("in range");
        assert_eq!(Some(lower_num), st.num.lower(Sigma::Hyperbolic));
        assert_eq!(Some(lower_den), st.den.lower(Sigma::Hyperbolic));
    }

    #[test]
    fn channel_product_is_the_norm_form() {
        let st = pushed(&[(2i64, 3i64), (-1, 4), (5, -2)]);
        let (upper_num, upper_den) = st.channel(Channel::Upper).expect("in range");
        let (lower_num, lower_den) = st.channel(Channel::Lower).expect("in range");
        assert_eq!(
            i128::from(upper_num) * i128::from(lower_num),
            i128::from(st.num.norm_form(Sigma::Hyperbolic))
        );
        assert_eq!(
            i128::from(upper_den) * i128::from(lower_den),
            i128::from(st.den.norm_form(Sigma::Hyperbolic))
        );
    }

    #[test]
    fn channel_refuses_each_overflowing_lane() {
        // `Lower` overflows at a lane of `i64::MIN`; `Upper` reads the same lane.
        let cases = [
            (Cell::new(0, i64::MIN), Cell::new(0, 0), false),
            (Cell::new(0, 0), Cell::new(0, i64::MIN), false),
            (Cell::new(i64::MAX, 1), Cell::new(0, 0), true),
            (Cell::new(0, 0), Cell::new(i64::MAX, 1), true),
        ];
        for (num, den, upper_overflows) in cases {
            let st = Parabolic { num, den };
            if upper_overflows {
                assert_eq!(st.channel(Channel::Upper), None);
                assert!(st.channel(Channel::Lower).is_some());
            } else {
                assert_eq!(st.channel(Channel::Lower), None);
                assert!(st.channel(Channel::Upper).is_some());
            }
        }
    }

    #[test]
    fn permutation_leaves_the_read_bit_identical() {
        let pairs = [(2i64, 3i64), (-1, 4), (5, -2), (0, 7), (-3, -6)];
        let base = pushed(&pairs);
        let perms = permutations(pairs.len());
        assert_eq!(perms.len(), 120);
        let mut perm = 0usize;
        while perm < perms.len() {
            let mut st = Parabolic::ZERO;
            let mut at = 0usize;
            while at < perms[perm].len() {
                let (k, v) = pairs[perms[perm][at]];
                assert_eq!(st.push(k, v), Some(()));
                at += 1;
            }
            for q in [0i64, 1, -2, 11] {
                assert_eq!(
                    st.read(q),
                    base.read(q),
                    "permutation {:?} q {q}",
                    perms[perm]
                );
            }
            perm += 1;
        }
    }

    #[test]
    fn push_refuses_each_overflowing_lane() {
        let cases = [
            (Cell::new(i64::MAX, 0), Cell::new(0, 0), 1i64, 1i64),
            (Cell::new(0, i64::MAX), Cell::new(0, 0), 0, 1),
            (Cell::new(0, 0), Cell::new(i64::MAX, 0), 1, 0),
            (Cell::new(0, 0), Cell::new(0, i64::MAX), 0, 0),
        ];
        for (num, den, k, v) in cases {
            let mut st = Parabolic { num, den };
            let before = st;
            assert_eq!(st.push(k, v), None, "k {k}, v {v}");
            assert_eq!(st, before, "the state changed on a refused push");
        }
    }

    #[test]
    fn read_refuses_each_overflowing_cell() {
        let half = i64::MAX / 2;
        let cases = [
            (Cell::new(half, 2), Cell::new(0, 0)),
            (Cell::new(0, 0), Cell::new(half, 2)),
        ];
        for (num, den) in cases {
            let st = Parabolic { num, den };
            // `1·V + q·S = 2 + 2·(MAX/2) = MAX + 1` leaves `i64` in the overflowing cell.
            assert_eq!(st.read(2), None);
        }
    }

    #[test]
    fn overflowing_read_refuses() {
        let mut st = Parabolic::ZERO;
        assert_eq!(st.push(i64::MAX, 1), Some(()));
        assert_eq!(st.read(0), Some((1, 1)));
        // `(1, 2)·(MAX, 1)` has second slot `1 + 2·MAX`, which leaves `i64` on both cells.
        assert_eq!(st.read(2), None);
    }

    #[test]
    fn overflowing_push_refuses_and_leaves_the_state_unchanged() {
        let mut st = pushed(&[(2i64, 3i64), (-1, 4)]);
        let before = st;
        assert_eq!(st.push(i64::MAX, 2), None);
        assert_eq!(st, before, "the k·v product overflowed");
        assert_eq!(st.push(i64::MIN, -1), None);
        assert_eq!(st, before, "the k·v product overflowed below zero");

        let mut lanes = Parabolic::ZERO;
        assert_eq!(lanes.push(i64::MAX, 1), Some(()));
        let before_lanes = lanes;
        assert_eq!(lanes.push(1, 0), None);
        assert_eq!(lanes, before_lanes, "the den lane sum overflowed");
    }

    /// The pairwise Gram in `i128`, the oracle for [`Gram::push`].
    fn gram_pairwise(pairs: &[(i64, i64)]) -> Gram {
        let mut g = Gram::ZERO;
        for &(k, v) in pairs {
            let k = i128::from(k);
            let v = i128::from(v);
            g.n += 1;
            g.sk += k;
            g.sv += v;
            g.skk += k * k;
            g.skv += k * v;
            g.svv += v * v;
        }
        g
    }

    /// The state after pushing every pair in order.
    fn gram_pushed(pairs: &[(i64, i64)]) -> Gram {
        let mut g = Gram::ZERO;
        for &(k, v) in pairs {
            assert_eq!(g.push(k, v), Some(()));
        }
        g
    }

    #[test]
    fn gram_empty_refuses_the_read() {
        assert_eq!(Gram::ZERO.read(), None);
        assert_eq!(Gram::default().read(), None);
        assert_eq!(Gram::ZERO.count(), 0);
        assert_eq!(Gram::ZERO.diagonal(), 0);
    }

    #[test]
    fn gram_accumulates_the_pairwise_sums() {
        let pairs = [(2i64, 3i64), (-1, 4), (5, -2), (0, 7), (-3, -6)];
        let g = gram_pushed(&pairs);
        assert_eq!(g, gram_pairwise(&pairs));
        assert_eq!(g.count(), 5);
        assert_eq!(g.diagonal(), 39);
    }

    #[test]
    fn gram_read_satisfies_the_normal_equations() {
        let g = gram_pushed(&[(2i64, 3i64), (-1, 4), (5, -2), (0, 7), (-3, -6)]);
        let w = g.read().expect("the normal matrix is invertible");
        let lhs_a = g
            .skk
            .checked_mul(w.a_num)
            .expect("small values")
            .checked_add(g.sk.checked_mul(w.b_num).expect("small values"))
            .expect("small values");
        assert_eq!(lhs_a, g.skv.checked_mul(w.det).expect("small values"));
        let lhs_b =
            g.sk.checked_mul(w.a_num)
                .expect("small values")
                .checked_add(g.n.checked_mul(w.b_num).expect("small values"))
                .expect("small values");
        assert_eq!(lhs_b, g.sv.checked_mul(w.det).expect("small values"));
        assert!(w.det > 0, "the read normalises the determinant positive");
    }

    #[test]
    fn gram_read_is_exact_on_a_known_line() {
        let mut g = Gram::ZERO;
        for (k, v) in [(0i64, 5i64), (1, 8), (2, 11), (3, 14)] {
            assert_eq!(g.push(k, v), Some(()));
        }
        let w = g.read().expect("distinct keys");
        assert_eq!(w.a_num, 3 * w.det, "the slope is 3");
        assert_eq!(w.b_num, 5 * w.det, "the intercept is 5");
        assert_eq!(w.predict_numerator(7), Some(26 * w.det));
    }

    #[test]
    fn gram_singular_design_refuses() {
        let mut g = Gram::ZERO;
        assert_eq!(g.push(1, 2), Some(()));
        assert_eq!(g.push(1, 4), Some(()));
        assert_eq!(g.read(), None, "two identical keys have no slope");
    }

    #[test]
    fn gram_read_is_permutation_invariant() {
        let pairs = [(2i64, 3i64), (-1, 4), (5, -2), (0, 7), (-3, -6)];
        let base = gram_pushed(&pairs);
        let want = base.read().expect("distinct keys");
        let perms = permutations(pairs.len());
        assert_eq!(perms.len(), 120);
        for order in perms {
            let mut g = Gram::ZERO;
            for &at in &order {
                let (k, v) = pairs[at];
                assert_eq!(g.push(k, v), Some(()));
            }
            assert_eq!(g, base, "the lanes depend on the order");
            assert_eq!(g.read(), Some(want), "the read depends on the order");
        }
    }

    #[test]
    fn gram_push_refuses_each_overflowing_lane() {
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

    #[test]
    fn gram_wide_refuses_a_product_that_leaves_i128() {
        let mut g = Gram::ZERO;
        assert_eq!(g.push_wide(i128::MAX, 0), None, "k² leaves i128");
        assert_eq!(g, Gram::ZERO);
        assert_eq!(g.push_wide(0, i128::MAX), None, "v² leaves i128");
        assert_eq!(g, Gram::ZERO);
    }

    #[test]
    fn gram_read_refuses_when_the_determinant_leaves_i128() {
        let mut g = Gram::ZERO;
        assert_eq!(g.push(i64::MAX, 0), Some(()));
        assert_eq!(g.push(i64::MIN, 0), Some(()));
        // `n·Σk² = 2·(MAX² + MIN²)` is above `i128::MAX`; the lanes themselves fit.
        assert_eq!(g.read(), None);
    }

    #[test]
    fn gram_boundary_products_fit() {
        let mut g = Gram::ZERO;
        assert_eq!(g.push(i64::MAX, i64::MAX), Some(()));
        let max = i128::from(i64::MAX);
        assert_eq!(g.skk, max * max);
        assert_eq!(g.skv, max * max);
        assert_eq!(g.svv, max * max);
        assert_eq!(g.read(), None, "one token has no slope");
        assert_eq!(g.push(i64::MIN, i64::MIN), Some(()));
        let min = i128::from(i64::MIN);
        assert_eq!(g.skk, max * max + min * min);
        assert_eq!(g.skv, max * max + min * min);
        assert_eq!(g.svv, max * max + min * min);
    }

    /// The narrow `i64` twin: the same six lanes at the width the old state would have used.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    struct Gram64 {
        n: i64,
        sk: i64,
        sv: i64,
        skk: i64,
        skv: i64,
        svv: i64,
    }

    impl Gram64 {
        fn push(&mut self, k: i64, v: i64) -> Option<()> {
            let kk = k.checked_mul(k)?;
            let kv = k.checked_mul(v)?;
            let vv = v.checked_mul(v)?;
            let n = self.n.checked_add(1)?;
            let sk = self.sk.checked_add(k)?;
            let sv = self.sv.checked_add(v)?;
            let skk = self.skk.checked_add(kk)?;
            let skv = self.skv.checked_add(kv)?;
            let svv = self.svv.checked_add(vv)?;
            self.n = n;
            self.sk = sk;
            self.sv = sv;
            self.skk = skk;
            self.skv = skv;
            self.svv = svv;
            Some(())
        }
    }

    #[test]
    fn gram_i64_twin_agrees_on_the_shared_domain() {
        let pairs = [(2i64, 3i64), (-1, 4), (5, -2), (0, 7), (-3, -6)];
        let mut wide = Gram::ZERO;
        let mut narrow = Gram64::default();
        for &(k, v) in &pairs {
            assert_eq!(wide.push(k, v), Some(()));
            assert_eq!(narrow.push(k, v), Some(()));
        }
        assert_eq!(
            (wide.n, wide.sk, wide.sv, wide.skk, wide.skv, wide.svv),
            (
                i128::from(narrow.n),
                i128::from(narrow.sk),
                i128::from(narrow.sv),
                i128::from(narrow.skk),
                i128::from(narrow.skv),
                i128::from(narrow.svv),
            )
        );
        // The widening is the point: `MAX²` leaves the i64 twin and fits the i128 lanes.
        let mut wide = Gram::ZERO;
        let mut narrow = Gram64::default();
        assert_eq!(narrow.push(i64::MAX, 0), None);
        assert_eq!(wide.push(i64::MAX, 0), Some(()));
    }
}
