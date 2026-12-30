//! Lloyd (k-means) scalar codebook and the ternary code, in Q32.32 `i64` words.
//!
//! A codebook `cb` is a list of words. A value is encoded by the index of its nearest entry
//! ([`nearest_index`]); one Lloyd iteration moves every code to the mean of the values assigned to
//! it ([`lloyd_step`]); [`lloyd_fit`] iterates that step from an evenly spaced codebook of `2^bits`
//! codes, `bits` in `2..=8`; [`sse`] is the squared error a fit leaves. [`ternary_fit`] is the fixed
//! three-level codebook `-s, 0, +s` at the rounded mean absolute value.
//!
//! Integer arithmetic only: no float on the kernel path, no thread, no I/O. Every loop that can
//! refuse carries a `bool ok` flag (with an `Option<LloydError>` where more than one refusal
//! reaches it) and refuses after the loop, so no loop body holds a `?` or an early `return`. The
//! module's one dependency is [`crate::numeric::fixed_ln::div_rne`], so it is pulled in by
//! `#[path]` into the extraction next to `e8`.
//!
//! # The laws it shares
//!
//! - **Nearest (L1)** is `crate::learn::code::e8::nearest_scaled` at `scale = ONE`, which
//!   `crate::learn::fold::fit::icm::nearest_index` wraps for its fixed codebook: an ascending
//!   exhaustive scan with a strict comparison, so the first index wins ties, over exact `i128`
//!   squared distances whose overflow is a refusal. L1 is that rule in one dimension over the
//!   caller's codebook.
//! - **The centroid (L2, L3)** is the round-half-to-even quotient
//!   `crate::numeric::fixed_ln::div_rne` (re-exported as `crate::learn::solve::q32::div_rne`), the
//!   one rounded quotient of the Q32.32 path. It is not `icm::div_round`, which rounds ties away
//!   from zero.
//!
//! # Canonical law
//!
//! Over the integers; a Q32.32 word is the integer it holds. `x = (x_0, …, x_{n−1})` are the values,
//! `cb` the old codebook and `cb'` the codebook after a step. The round-half-to-even quotient of
//! `S / n` (`n > 0`) is the integer `q` with `2·|S − n·q| ≤ n`, even when `2·|S − n·q| = n`; it is
//! `div_rne`.
//!
//! 1. **L1 (nearest).** `nearest_index(x, cb) = m` is the index with `|x − cb_m| ≤ |x − cb_j|` for
//!    every `j < cb.len()` and `|x − cb_j| > |x − cb_m|` for every `j < m`: the nearest code, the
//!    lowest index on an equal distance. Refused with [`LloydError::EmptyCodebook`] when `cb` is
//!    empty and [`LloydError::Overflow`] when a squared distance leaves `i128`.
//! 2. **L2 (centroid witness).** `lloyd_step(x, cb)` assigns every value to
//!    `a_i = nearest_index(x_i, cb)` under the old codebook and returns, per code `j`, the cluster
//!    `n_j = #{i : a_i = j}`, `S_j = Σ_{a_i = j} x_i`. When `n_j > 0` the new code `cb'_j` is the
//!    round-half-to-even quotient of `S_j / n_j`: `2·|S_j − n_j·cb'_j| ≤ n_j`, and `cb'_j` is even
//!    when equality holds. A code with `n_j = 0` keeps `cb_j`.
//! 3. **L3 (exact centroid).** When `n_j` divides `S_j`, `cb'_j = S_j / n_j`, the integer `c` that
//!    minimises `Σ_{a_i = j} (x_i − c)²`.
//! 4. **L4 (descent).** When `n_j` divides `S_j` for every `j`,
//!    `Σ_i (x_i − cb'_{a_i})² ≤ Σ_i (x_i − cb_{a_i})²`.
//! 5. **Error.** `sse(x, cb, codes) = Σ_i (x_i − cb_{codes_i})²`, exact in `i128` and `0` for an
//!    empty `x`. Refused with [`LloydError::Length`] when `codes.len() ≠ n`, with
//!    [`LloydError::CodeOutOfRange`] for a code at or past `cb.len()`, and with
//!    [`LloydError::Overflow`] when a square or the sum leaves `i128`.
//! 6. **Fit.** `lloyd_fit(x, bits, iters)`, with `k = 2^bits`, `lo = min x` and `hi = max x`: the
//!    initial codebook is `cb⁰_i = lo + (hi − lo)·i / (k − 1)` for `i < k` in truncating integer
//!    division (the floor: the numerator is `≥ 0`), so `cb⁰_0 = lo` and `cb⁰_{k−1} = hi`; `cb^{t+1}`
//!    is `cb^t` after one [`lloyd_step`]. With `a^t` the assignment under `cb^t`, the iteration
//!    runs at most `iters` steps and stops when a step leaves the assignment unchanged (`a^{t+1} = a^t`).
//!    `converged` says whether it stopped that way and is `false` when `iters = 0`. It returns the
//!    final `cb^t`, the codes `a^t_i` and their clusters `(n_j, S_j)`.
//! 7. **Ternary.** `ternary_fit(x)`: `s` is the round-half-to-even quotient of `Σ_i |x_i| / n`, and
//!    the code of `x_i` is `(−1, 0, 1)[m_i]` with `m_i = nearest_index(x_i, (−s, 0, s))`.

use crate::numeric::fixed_ln::div_rne;

/// A refusal of a Lloyd kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LloydError {
    /// `cb` is empty where a value has to be assigned to a code ([`nearest_index`], [`lloyd_step`]).
    EmptyCodebook,
    /// `x` is empty where its range seeds the codebook ([`lloyd_fit`]) or its mean absolute value
    /// is the scale ([`ternary_fit`]).
    EmptyData,
    /// `bits` is outside `2..=8` ([`lloyd_fit`]).
    Bits {
        /// The width passed.
        bits: u32,
    },
    /// `x` and `codes` have different lengths ([`sse`]).
    Length {
        /// `x.len()`.
        n: usize,
        /// `codes.len()`.
        n_codes: usize,
    },
    /// A code is at or past the codebook ([`sse`]).
    CodeOutOfRange {
        /// The code.
        code: u8,
        /// `cb.len()`.
        n_codes: usize,
    },
    /// A checked `i128` product or sum, or a narrowing left its range.
    Overflow,
}

/// One code's cluster after an assignment: the values assigned to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cluster {
    /// The number of values assigned to the code; `0` for an empty cluster.
    pub n: u64,
    /// Their sum.
    pub sum: i128,
}

/// The result of [`lloyd_fit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LloydFit {
    /// The final codebook, `2^bits` entries.
    pub codebook: Vec<i64>,
    /// The code of each value: the index of its nearest [`LloydFit::codebook`] entry (L1).
    pub codes: Vec<u8>,
    /// The cluster of each code under [`LloydFit::codes`] (L2's `n_j`, `S_j`).
    pub clusters: Vec<Cluster>,
    /// The last executed step left the assignment unchanged; `false` when no step ran.
    pub converged: bool,
}

/// `q` as an `i64` word: the module's one `i128 → i64` narrowing.
///
/// # Errors
///
/// [`LloydError::Overflow`] if `q` is outside `[i64::MIN, i64::MAX]`.
///
/// # Complexity
///
/// `O(1)`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "`q` is range-checked against `i64::MIN` and `i64::MAX` on the line before the cast; \
              `i64::try_from` emits an unmodeled external the fail-closed extraction audit rejects"
)]
fn narrow(q: i128) -> Result<i64, LloydError> {
    if q > i128::from(i64::MAX) || q < i128::from(i64::MIN) {
        return Err(LloydError::Overflow);
    }
    Ok(q as i64)
}

/// The round-half-to-even quotient of `sum / n` for `n > 0` as an `i64` word: [`div_rne`], then
/// [`narrow`]. The centroid of laws L2 and L3 and the scale of law L7.
///
/// # Errors
///
/// [`LloydError::Overflow`] if `div_rne` refuses or the quotient leaves `i64`.
///
/// # Complexity
///
/// `O(1)`.
fn centroid_word(sum: i128, n: i128) -> Result<i64, LloydError> {
    match div_rne(sum, n) {
        None => Err(LloydError::Overflow),
        Some(q) => narrow(q),
    }
}

/// `(x − c)²` in `i128` with its overflow flag; loop-free so that [`nearest_index`] carries values,
/// not borrows, across its loop. The difference of two `i64` lies in `(−2^64, 2^64)`, so the
/// subtraction cannot overflow; the square can.
///
/// # Complexity
///
/// `O(1)`.
fn dist2(x: i64, c: i64) -> (i128, bool) {
    let e = i128::from(x) - i128::from(c);
    match e.checked_mul(e) {
        Some(d) => (d, true),
        None => (0, false),
    }
}

/// The index `m` of the code nearest to `x` (law L1): `|x − cb_m| ≤ |x − cb_j|` for every `j`, and
/// `|x − cb_j| > |x − cb_m|` for every `j < m`, so the lowest index wins an equal distance. The
/// squared distances are exact `i128`.
///
/// # Errors
///
/// [`LloydError::EmptyCodebook`] if `cb` is empty. [`LloydError::Overflow`] if a squared distance
/// leaves `i128`, which needs `|x − cb_j|` beyond `√(2^127 − 1)`: `i64::MIN` against `i64::MAX`.
///
/// # Complexity
///
/// `O(k)` time in checked `i128` operations and `O(1)` space, `k = cb.len()`: one exhaustive
/// ascending scan `j = 1..k`, each step one subtraction, one checked square and one comparison. The
/// loop carries a `bool` failure flag and stops on the first refusal, so no `?` and no early
/// `return` appears inside its body.
pub fn nearest_index(x: i64, cb: &[i64]) -> Result<usize, LloydError> {
    if cb.is_empty() {
        return Err(LloydError::EmptyCodebook);
    }
    let (mut best_d, mut ok) = dist2(x, cb[0]);
    let mut best: usize = 0;
    let mut j: usize = 1;
    while j < cb.len() && ok {
        let (d, good) = dist2(x, cb[j]);
        if good {
            if d < best_d {
                best = j;
                best_d = d;
            }
        } else {
            ok = false;
        }
        j += 1;
    }
    if ok {
        Ok(best)
    } else {
        Err(LloydError::Overflow)
    }
}

/// The total squared reconstruction error `Σ_i (x_i − cb[codes_i])²` of the values against their
/// codes' entries, exact in `i128` (law L5). An empty `x` has error `0`.
///
/// # Errors
///
/// [`LloydError::Length`] if `codes.len() != x.len()`; [`LloydError::CodeOutOfRange`] for a code at
/// or past `cb.len()`; [`LloydError::Overflow`] if a square or the sum leaves `i128` (two values at
/// `i64::MIN` against the code `0` reach `2^127`).
///
/// # Complexity
///
/// `O(n)` time in checked `i128` operations and `O(1)` space, `n = x.len()`: one pass `i = 0..n`,
/// each step one lookup, one subtraction, one checked square and one checked add. The loop carries
/// a `bool` failure flag and stops on the first refusal.
pub fn sse(x: &[i64], cb: &[i64], codes: &[u8]) -> Result<i128, LloydError> {
    if x.len() != codes.len() {
        return Err(LloydError::Length {
            n: x.len(),
            n_codes: codes.len(),
        });
    }
    let mut total: i128 = 0;
    let mut i: usize = 0;
    let mut ok = true;
    let mut err: Option<LloydError> = None;
    while i < x.len() && ok {
        let code = usize::from(codes[i]);
        if code < cb.len() {
            let (sq, good) = dist2(x[i], cb[code]);
            if good {
                match total.checked_add(sq) {
                    None => {
                        err = Some(LloydError::Overflow);
                        ok = false;
                    }
                    Some(t) => total = t,
                }
            } else {
                err = Some(LloydError::Overflow);
                ok = false;
            }
        } else {
            err = Some(LloydError::CodeOutOfRange {
                code: codes[i],
                n_codes: cb.len(),
            });
            ok = false;
        }
        i += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    Ok(total)
}

/// The code of every value under `cb`: `codes[i] = nearest_index(x[i], cb)`, narrowed to `u8`.
///
/// # Errors
///
/// As [`nearest_index`]; [`LloydError::Overflow`] also when `cb` has more than `256` entries, so a
/// code is not a `u8`.
///
/// # Complexity
///
/// `O(n·k)` time and `O(n)` space for the codes, `n = x.len()` and `k = cb.len()`: one pass
/// `i = 0..n`, each step one [`nearest_index`] scan. The loop carries a `bool` failure flag and
/// stops on the first refusal.
#[allow(
    clippy::cast_possible_truncation,
    clippy::checked_conversions,
    reason = "`nearest` is range-checked against `u8::MAX` on the line before the cast, the form \
              the pinned extraction fragment accepts; `u8::try_from` emits an unmodeled external \
              the fail-closed extraction audit rejects"
)]
fn encode(x: &[i64], cb: &[i64]) -> Result<Vec<u8>, LloydError> {
    let mut codes: Vec<u8> = Vec::with_capacity(x.len());
    let mut i: usize = 0;
    let mut ok = true;
    let mut err: Option<LloydError> = None;
    while i < x.len() && ok {
        match nearest_index(x[i], cb) {
            Ok(nearest) => {
                if nearest <= usize::from(u8::MAX) {
                    codes.push(nearest as u8);
                } else {
                    err = Some(LloydError::Overflow);
                    ok = false;
                }
            }
            Err(e) => {
                err = Some(e);
                ok = false;
            }
        }
        i += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    Ok(codes)
}

/// The clusters of an assignment: per code `j < n_codes`, the count and the `i128` sum of the
/// values whose code is `j`. Every `codes[i]` is `< n_codes`; the callers pass the codes of
/// [`encode`], which index the codebook.
///
/// # Errors
///
/// [`LloydError::Overflow`] if a sum leaves `i128`.
///
/// # Complexity
///
/// `O(n + n_codes)` time and `O(n_codes)` space (the counters and sums), `n = x.len()`: one pass
/// `i = 0..n`, each step one checked add. The loop carries a `bool` failure flag and stops on the
/// first refusal.
fn tally(x: &[i64], codes: &[u8], n_codes: usize) -> Result<Vec<Cluster>, LloydError> {
    let mut clusters: Vec<Cluster> = vec![Cluster { n: 0, sum: 0 }; n_codes];
    let mut i: usize = 0;
    let mut ok = true;
    let mut err: Option<LloydError> = None;
    while i < x.len() && ok {
        let code = usize::from(codes[i]);
        let cur = clusters[code];
        // `cur.n < x.len() <= isize::MAX`, so the count cannot leave `u64`.
        match cur.sum.checked_add(i128::from(x[i])) {
            None => {
                err = Some(LloydError::Overflow);
                ok = false;
            }
            Some(sum) => clusters[code] = Cluster { n: cur.n + 1, sum },
        }
        i += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    Ok(clusters)
}

/// Move every non-empty cluster's code to its centroid, the round-half-to-even quotient
/// `sum / n` (laws L2 and L3); an empty cluster keeps its code. `clusters.len() == cb.len()`.
///
/// # Errors
///
/// [`LloydError::Overflow`] if [`centroid_word`] refuses.
///
/// # Complexity
///
/// `O(k)` time and `O(1)` space, `k = cb.len()`: one pass `j = 0..k`, each step at most one rounded
/// division and one range check. The loop carries a `bool` failure flag and stops on the first
/// refusal.
fn recenter(cb: &mut [i64], clusters: &[Cluster]) -> Result<(), LloydError> {
    let mut j: usize = 0;
    let mut ok = true;
    let mut err: Option<LloydError> = None;
    while j < cb.len() && ok {
        let cl = clusters[j];
        if cl.n > 0 {
            match centroid_word(cl.sum, i128::from(cl.n)) {
                Ok(word) => cb[j] = word,
                Err(e) => {
                    err = Some(e);
                    ok = false;
                }
            }
        }
        j += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    Ok(())
}

/// One Lloyd iteration (laws L2, L3 and L4): assign every value to its nearest old code
/// ([`nearest_index`]), tally the clusters, then move each non-empty cluster's code to the
/// round-half-to-even quotient `sum / n`. A code with `n = 0` keeps its value. `cb` is the old
/// codebook on entry and the new one on exit.
///
/// # Errors
///
/// [`LloydError::EmptyCodebook`] if `cb` is empty; [`LloydError::Overflow`] as [`encode`], [`tally`]
/// and [`recenter`] refuse.
///
/// # Complexity
///
/// `O(n·k + n + k)` time and `O(n + k)` space, `n = x.len()` and `k = cb.len()`: the `n` nearest
/// scans of [`encode`] (`k` steps each), the `n`-step [`tally`] and the `k`-step [`recenter`].
pub fn lloyd_step(x: &[i64], cb: &mut [i64]) -> Result<Vec<Cluster>, LloydError> {
    let k = cb.len();
    if k == 0 {
        return Err(LloydError::EmptyCodebook);
    }
    let codes = encode(x, cb)?;
    let clusters = tally(x, &codes, k)?;
    recenter(cb, &clusters)?;
    Ok(clusters)
}

/// The `n_codes` evenly spaced codes `lo + (hi − lo)·i / (n_codes − 1)`, `i = 0..n_codes`, over the
/// values' range `[lo, hi] = [min x, max x]`, in truncating integer division (law L6). `x` is
/// non-empty and `n_codes >= 1`; the single code of `n_codes = 1` is `lo`.
///
/// # Errors
///
/// [`LloydError::Overflow`] if a code leaves `i64`.
///
/// # Complexity
///
/// `O(n + n_codes)` time and `O(n_codes)` space, `n = x.len()`: the min/max scan `i = 1..n`, then
/// the code pass `j = 0..n_codes`, each step one checked product, one division, one addition and
/// one range check. The code loop carries a `bool` failure flag and stops on the first refusal.
fn initial_codebook(x: &[i64], n_codes: usize) -> Result<Vec<i64>, LloydError> {
    let mut lo = x[0];
    let mut hi = x[0];
    let mut i: usize = 1;
    while i < x.len() {
        if x[i] < lo {
            lo = x[i];
        }
        if x[i] > hi {
            hi = x[i];
        }
        i += 1;
    }
    let span = i128::from(hi) - i128::from(lo);
    let step = if n_codes > 1 {
        (n_codes - 1) as i128
    } else {
        1
    };
    let mut cb: Vec<i64> = Vec::with_capacity(n_codes);
    let mut j: usize = 0;
    let mut ok = true;
    let mut err: Option<LloydError> = None;
    while j < n_codes && ok {
        match span.checked_mul(j as i128) {
            None => {
                err = Some(LloydError::Overflow);
                ok = false;
            }
            Some(prod) => {
                // `prod / step` lies in `[0, hi − lo]`, so the sum lies in `[lo, hi]`.
                match narrow(i128::from(lo) + prod / step) {
                    Ok(word) => cb.push(word),
                    Err(e) => {
                        err = Some(e);
                        ok = false;
                    }
                }
            }
        }
        j += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    Ok(cb)
}

/// The Lloyd fit of `2^bits` codes, `bits` in `2..=8` (law L6): the evenly spaced initial codebook
/// over the values' range, then up to `iters` [`lloyd_step`]s, stopping when a step leaves the
/// assignment unchanged.
///
/// # Errors
///
/// [`LloydError::Bits`] if `bits` is outside `2..=8`; [`LloydError::EmptyData`] if `x` is empty, so
/// there is no range to seed the codebook; [`LloydError::Overflow`] as [`initial_codebook`],
/// [`encode`], [`lloyd_step`] and [`tally`] refuse.
///
/// # Complexity
///
/// `O(t·n·k + n + k)` time and `O(n + k)` space, `n = x.len()`, `k = 2^bits` and `t <= iters` the
/// steps run: one [`encode`] before the loop, then per step `i = 0..t` one [`lloyd_step`] and one
/// [`encode`] (`n` nearest scans of `k` steps each), then one [`tally`]. The loop carries a `bool`
/// failure flag and stops on the first refusal.
#[allow(
    clippy::manual_range_contains,
    reason = "the range test is written out because `RangeInclusive::contains` is an unmodeled \
              external of the pinned extraction, as in `learn::gguf`"
)]
pub fn lloyd_fit(x: &[i64], bits: u32, iters: u32) -> Result<LloydFit, LloydError> {
    if bits < 2 || bits > 8 {
        return Err(LloydError::Bits { bits });
    }
    if x.is_empty() {
        return Err(LloydError::EmptyData);
    }
    let k = 1_usize << bits;
    let mut cb = initial_codebook(x, k)?;
    let mut codes = encode(x, &cb)?;
    let mut converged = false;
    let mut t: u32 = 0;
    let mut ok = true;
    let mut err: Option<LloydError> = None;
    while t < iters && ok && !converged {
        match lloyd_step(x, &mut cb) {
            Ok(_) => match encode(x, &cb) {
                Ok(new_codes) => {
                    converged = new_codes == codes;
                    codes = new_codes;
                }
                Err(e) => {
                    err = Some(e);
                    ok = false;
                }
            },
            Err(e) => {
                err = Some(e);
                ok = false;
            }
        }
        t += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    let clusters = tally(x, &codes, k)?;
    Ok(LloydFit {
        codebook: cb,
        codes,
        clusters,
        converged,
    })
}

/// The ternary codebook `-s, 0, +s` (law L7): `s` is the round-half-to-even quotient of the mean
/// absolute value `Σ_i |x_i| / n`, and the code of every value is `-1`, `0` or `1` for its nearest of
/// the three levels, the lower index on an equal distance (L1). When `s = 0` the three levels
/// coincide at `0` and every code is `-1`, which decodes to `0`.
///
/// # Errors
///
/// [`LloydError::EmptyData`] if `x` is empty, so no mean is defined;
/// [`LloydError::Overflow`] if `s` leaves `i64` (the single value `i64::MIN` reaches `2^63`) or a
/// squared distance leaves `i128` ([`nearest_index`]).
///
/// # Complexity
///
/// `O(n)` time and space, `n = x.len()`: the magnitude pass `i = 0..n` (one negation and one checked
/// add each), one rounded division, then the code pass `i = 0..n` (one three-entry [`nearest_index`]
/// scan each). Both loops carry a `bool` failure flag and stop on the first refusal.
pub fn ternary_fit(x: &[i64]) -> Result<(i64, Vec<i8>), LloydError> {
    const CODE: [i8; 3] = [-1, 0, 1];
    let n = x.len();
    if n == 0 {
        return Err(LloydError::EmptyData);
    }
    let mut total: i128 = 0;
    let mut i: usize = 0;
    let mut ok = true;
    let mut err: Option<LloydError> = None;
    while i < n && ok {
        let val = i128::from(x[i]);
        let magnitude = if val < 0 { -val } else { val };
        match total.checked_add(magnitude) {
            None => {
                err = Some(LloydError::Overflow);
                ok = false;
            }
            Some(sum) => total = sum,
        }
        i += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    let scale = centroid_word(total, n as i128)?;
    // `total >= 0` rounds to `scale >= 0`, so `-scale` cannot overflow.
    let cb = [-scale, 0, scale];
    let mut codes: Vec<i8> = Vec::with_capacity(n);
    i = 0;
    ok = true;
    while i < n && ok {
        match nearest_index(x[i], &cb) {
            Ok(nearest) => codes.push(CODE[nearest]),
            Err(e) => {
                err = Some(e);
                ok = false;
            }
        }
        i += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    Ok((scale, codes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::ONE;

    /// Fixed xorshift64 seed; the same seed reproduces every stream below.
    const SEED: u64 = 0x5DEE_CE66_D1CE_4F1B;

    /// One xorshift64 word.
    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// A pseudo-random integer in `[-peak, peak]`.
    fn draw(state: &mut u64, peak: i64) -> i64 {
        let span = u64::try_from(peak).expect("non-negative peak") * 2 + 1;
        i64::try_from(xorshift(state) % span).expect("span fits i64") - peak
    }

    /// `n` pseudo-random integers in `[-peak, peak]`.
    fn data(state: &mut u64, n: usize, peak: i64) -> Vec<i64> {
        (0..n).map(|_| draw(state, peak)).collect()
    }

    /// A pseudo-random codebook of `k` unsorted entries in `[-peak, peak]`, duplicates included.
    fn codebook(state: &mut u64, k: usize, peak: i64) -> Vec<i64> {
        (0..k).map(|_| draw(state, peak)).collect()
    }

    /// Exhaustive reference for L1: the first index of the least `|x − cb_j|`, by magnitude and
    /// index order, without a squared distance.
    fn brute_nearest(x: i64, cb: &[i64]) -> usize {
        let mut best = 0;
        let mut best_d = i128::MAX;
        for (j, &c) in cb.iter().enumerate() {
            let d = (i128::from(x) - i128::from(c)).abs();
            if d < best_d {
                best_d = d;
                best = j;
            }
        }
        best
    }

    /// The clusters of an assignment, counted independently of the kernel.
    fn brute_clusters(x: &[i64], codes: &[usize], k: usize) -> Vec<Cluster> {
        let mut out = vec![Cluster { n: 0, sum: 0 }; k];
        for (&v, &c) in x.iter().zip(codes) {
            out[c].n += 1;
            out[c].sum += i128::from(v);
        }
        out
    }

    /// `Σ_i (x_i − cb[codes_i])²` in `i128`.
    fn brute_sse(x: &[i64], cb: &[i64], codes: &[usize]) -> i128 {
        x.iter()
            .zip(codes)
            .map(|(&v, &c)| {
                let e = i128::from(v) - i128::from(cb[c]);
                e * e
            })
            .sum()
    }

    /// The nearest integer to `sum / n` by search over a window: the least `2·|sum − n·c|`, ties
    /// to even.
    fn brute_centroid(sum: i128, n: u64) -> i128 {
        let n = i128::from(n);
        let around = sum / n;
        let mut best = around;
        let mut best_key = (i128::MAX, false);
        for c in around - 2..=around + 2 {
            let key = (2 * (sum - n * c).abs(), c % 2 != 0);
            if key < best_key {
                best_key = key;
                best = c;
            }
        }
        best
    }

    /// One [`lloyd_step`] against L2 to L4, counted independently of the kernel; returns whether
    /// every cluster divided exactly. The failure message names every law the step violates.
    fn check_step(x: &[i64], cb_old: &[i64]) -> bool {
        let mut cb = cb_old.to_vec();
        let clusters = lloyd_step(x, &mut cb).expect("step within range");
        let codes: Vec<usize> = x.iter().map(|&v| brute_nearest(v, cb_old)).collect();
        let k = cb_old.len();
        assert_eq!(clusters.len(), k);
        assert_eq!(
            clusters,
            brute_clusters(x, &codes, k),
            "clusters are those of the L1 assignment under the old codebook"
        );
        let mut broken: Vec<String> = Vec::new();
        let mut all_exact = true;
        for (j, cl) in clusters.iter().enumerate() {
            let c = i128::from(cb[j]);
            if cl.n == 0 {
                if cb[j] != cb_old[j] {
                    broken.push(format!("L2: empty code {j} moved"));
                }
                continue;
            }
            let n = i128::from(cl.n);
            let off = 2 * (cl.sum - n * c).abs();
            if off > n {
                broken.push(format!("L2: code {j} has 2·|sum − n·c| = {off} > n = {n}"));
            } else if off == n && c % 2 != 0 {
                broken.push(format!("L2: the tie at code {j} is odd"));
            }
            if c != brute_centroid(cl.sum, cl.n) {
                broken.push(format!("L2: code {j} is not the searched nearest integer"));
            }
            if cl.sum % n == 0 {
                if n * c != cl.sum {
                    broken.push(format!("L3: code {j} is {c} with n·c = {}", n * c));
                }
                let members: Vec<i128> = codes
                    .iter()
                    .zip(x)
                    .filter(|(&a, _)| a == j)
                    .map(|(_, &v)| i128::from(v))
                    .collect();
                let cost = |q: i128| members.iter().map(|&v| (v - q) * (v - q)).sum::<i128>();
                if cost(c) > cost(c - 1) || cost(c) > cost(c + 1) {
                    broken.push(format!(
                        "L3: code {j} does not minimise its cluster's squared error"
                    ));
                }
            } else {
                all_exact = false;
            }
        }
        let before = brute_sse(x, cb_old, &codes);
        let after = brute_sse(x, &cb, &codes);
        if after > before {
            broken.push(format!("descent: {after} > {before}"));
            if all_exact {
                broken.push(format!("L4: {after} > {before}"));
            }
        }
        assert!(
            broken.is_empty(),
            "x {x:?} cb {cb_old:?}: {}",
            broken.join("; ")
        );
        all_exact
    }

    /// A fit's codes are the brute-force nearest entries of its codebook and its clusters are those
    /// codes' clusters.
    fn check_fit_invariants(x: &[i64], fit: &LloydFit) {
        let codes: Vec<usize> = x.iter().map(|&v| brute_nearest(v, &fit.codebook)).collect();
        let narrow: Vec<u8> = codes
            .iter()
            .map(|&c| u8::try_from(c).expect("code is a u8"))
            .collect();
        assert_eq!(fit.codes, narrow);
        assert_eq!(fit.clusters, brute_clusters(x, &codes, fit.codebook.len()));
    }

    #[test]
    fn learn_code_lloyd_nearest_index_matches_oracle_and_l1() {
        let mut state = SEED;
        let mut checked = 0;
        while checked < 600 {
            let x = draw(&mut state, 50);
            let k = 1 + usize::try_from(xorshift(&mut state) % 12).expect("small");
            let cb = codebook(&mut state, k, 50);
            let m = nearest_index(x, &cb).expect("small distances");
            assert_eq!(m, brute_nearest(x, &cb), "x {x} cb {cb:?}");
            for (j, &c) in cb.iter().enumerate() {
                let (dm, dj) = ((x - cb[m]).abs(), (x - c).abs());
                assert!(dm <= dj, "L1: code {j} nearer than {m} to {x}");
                if j < m {
                    assert!(dj > dm, "L1: tie at {j} and {m} for {x} cb {cb:?}");
                }
            }
            // the same words in Q32.32
            let scaled: Vec<i64> = cb.iter().map(|&c| c * ONE).collect();
            assert_eq!(nearest_index(x * ONE, &scaled), Ok(m));
            checked += 1;
        }
        // ties go to the lowest index, whether or not the codebook is sorted
        assert_eq!(nearest_index(6, &[7, 5]), Ok(0));
        assert_eq!(nearest_index(6, &[5, 7]), Ok(0));
        assert_eq!(nearest_index(-6, &[-7, -5]), Ok(0));
        assert_eq!(nearest_index(5, &[7, 5, 5, 9]), Ok(1));
        assert_eq!(nearest_index(5, &[5, 5, 7]), Ok(0));
        assert_eq!(nearest_index(0, &[-1, -1, 1, 1]), Ok(0));
        assert_eq!(nearest_index(0, &[i64::MAX, i64::MIN]), Ok(0));
        assert_eq!(nearest_index(i64::MAX, &[i64::MAX]), Ok(0));
    }

    #[test]
    fn learn_code_lloyd_l2_l3_l4_hold_on_pseudo_random_data() {
        let mut state = SEED;
        let mut exact_steps = 0;
        let mut inexact_steps = 0;
        // (values, codes, peak), as raw small integers and as Q32.32 words.
        let families: [(usize, usize, i64); 7] = [
            (17, 1, 50),
            (24, 3, 9),
            (40, 4, 20),
            (60, 5, 3),
            (33, 7, 30),
            (48, 4, 1),
            (25, 6, 100),
        ];
        for &(n, k, peak) in &families {
            for &scale in &[1_i64, ONE] {
                let x: Vec<i64> = (0..n).map(|_| draw(&mut state, peak) * scale).collect();
                // Six steps from the evenly spaced codebook, as `lloyd_fit` starts.
                let mut cb = initial_codebook(&x, k).expect("codes in range");
                for _ in 0..6 {
                    if check_step(&x, &cb) {
                        exact_steps += 1;
                    } else {
                        inexact_steps += 1;
                    }
                    lloyd_step(&x, &mut cb).expect("step within range");
                }
                // One step from an unsorted codebook with duplicate codes.
                let cb = codebook(&mut state, k, peak * scale);
                if check_step(&x, &cb) {
                    exact_steps += 1;
                } else {
                    inexact_steps += 1;
                }
                // One step from a single code: every value in one cluster.
                let cb = vec![0];
                if check_step(&x, &cb) {
                    exact_steps += 1;
                } else {
                    inexact_steps += 1;
                }
            }
        }
        assert!(
            exact_steps > 0 && inexact_steps > 0,
            "both exact ({exact_steps}) and inexact ({inexact_steps}) divisions must occur"
        );
        // Exact by construction: every cluster holds one repeated value.
        assert!(check_step(&[4, 4, 4, 10, 10, -3, -3, -3], &[4, 10, -3]));
        // Inexact by construction: sum 3 over 2 values.
        assert!(!check_step(&[1, 2], &[0, 100]));
        // Order independence: a permuted input gives the same codebook and clusters.
        let x = data(&mut state, 30, 9);
        let mut cb = initial_codebook(&x, 4).expect("codes in range");
        let forward = lloyd_step(&x, &mut cb).expect("step");
        let mut reversed = x.clone();
        reversed.reverse();
        let mut cb_rev = initial_codebook(&reversed, 4).expect("codes in range");
        let backward = lloyd_step(&reversed, &mut cb_rev).expect("step");
        assert_eq!((cb.as_slice(), forward), (cb_rev.as_slice(), backward));
    }

    #[test]
    fn learn_code_lloyd_centroid_rounds_half_to_even() {
        // Every value is nearest to code 0; the centroid of code 0 is the rounded mean.
        let cases: [(&[i64], i64); 20] = [
            (&[1, 2], 2),
            (&[-1, -2], -2),
            (&[2, 3], 2),
            (&[-2, -3], -2),
            (&[3, 4], 4),
            (&[-3, -4], -4),
            (&[5, 6], 6),
            (&[1, 1, 0], 1),
            (&[-1, -1, 0], -1),
            (&[1, 1, 1, 0], 1),
            (&[-1, -1, -1, 0], -1),
            (&[1, 1, 1, 1, 1, 1, 1, 0], 1),
            (&[1, 0], 0),
            (&[-1, 0], 0),
            (&[3, 0], 2),
            (&[-3, 0], -2),
            (&[5, 0], 2),
            (&[-5, 0], -2),
            (&[7, 0], 4),
            (&[-7, 0], -4),
        ];
        for (x, want) in cases {
            let mut cb = [0, 1000];
            let clusters = lloyd_step(x, &mut cb).expect("in range");
            assert_eq!(cb, [want, 1000], "x {x:?}");
            assert_eq!(
                clusters[0],
                Cluster {
                    n: u64::try_from(x.len()).expect("small"),
                    sum: x.iter().map(|&v| i128::from(v)).sum(),
                }
            );
            assert_eq!(clusters[1], Cluster { n: 0, sum: 0 });
        }
        // Duplicate codes: every value takes the lowest index, the other keeps its value.
        let mut cb = [0, 0];
        let clusters = lloyd_step(&[1, 2], &mut cb).expect("in range");
        assert_eq!(
            (cb, clusters),
            (
                [2, 0],
                vec![Cluster { n: 2, sum: 3 }, Cluster { n: 0, sum: 0 }]
            )
        );
        // The Q32.32 scale: three units over two values is the exact word `3·ONE / 2`.
        let mut cb = [0, 1000 * ONE];
        lloyd_step(&[ONE, 2 * ONE], &mut cb).expect("in range");
        assert_eq!(cb[0], 3 * ONE / 2);
    }

    #[test]
    fn learn_code_lloyd_second_step_on_a_converged_codebook_changes_nothing() {
        let mut state = SEED;
        for &(bits, n, peak) in &[
            (2_u32, 40_usize, 9_i64),
            (4, 120, 40),
            (8, 300, 60),
            (3, 61, 5),
        ] {
            let x = data(&mut state, n, peak);
            let fit = lloyd_fit(&x, bits, 200).expect("fit within range");
            assert!(fit.converged, "bits {bits}: not converged in 200 steps");
            let mut cb = fit.codebook.clone();
            let clusters = lloyd_step(&x, &mut cb).expect("second step");
            assert_eq!(
                cb, fit.codebook,
                "bits {bits}: the second step moved the codebook"
            );
            assert_eq!(clusters, fit.clusters, "bits {bits}");
            let again = lloyd_step(&x, &mut cb).expect("third step");
            assert_eq!(
                (cb.as_slice(), again),
                (fit.codebook.as_slice(), fit.clusters)
            );
        }
    }

    #[test]
    fn learn_code_lloyd_fit_code_counts_initial_codebook_and_iteration() {
        let mut state = SEED;
        let x = data(&mut state, 90, 40);
        let lo = x.iter().copied().min().expect("non-empty");
        let hi = x.iter().copied().max().expect("non-empty");
        let counts: [(u32, usize); 7] = [
            (2, 4),
            (3, 8),
            (4, 16),
            (5, 32),
            (6, 64),
            (7, 128),
            (8, 256),
        ];
        for &(bits, k) in &counts {
            let fit = lloyd_fit(&x, bits, 0).expect("fit within range");
            assert_eq!(fit.codebook.len(), k, "bits {bits}");
            assert_eq!(fit.codes.len(), x.len());
            assert_eq!(fit.clusters.len(), k);
            assert!(!fit.converged, "bits {bits}: no step ran");
            // L6: evenly spaced over [lo, hi] in truncating integer division.
            let want: Vec<i64> = (0..k)
                .map(|i| {
                    let c = i128::from(lo)
                        + (i128::from(hi) - i128::from(lo)) * i as i128 / (k - 1) as i128;
                    i64::try_from(c).expect("code in range")
                })
                .collect();
            assert_eq!(fit.codebook, want, "bits {bits}");
            assert_eq!((fit.codebook[0], fit.codebook[k - 1]), (lo, hi));
            check_fit_invariants(&x, &fit);

            // Three iterations are three steps from the initial codebook.
            let fit3 = lloyd_fit(&x, bits, 3).expect("fit within range");
            let mut cb = initial_codebook(&x, k).expect("codes in range");
            for _ in 0..3 {
                lloyd_step(&x, &mut cb).expect("step within range");
            }
            assert_eq!(fit3.codebook, cb, "bits {bits}");
            check_fit_invariants(&x, &fit3);

            // Converged: the fit at 200 and at 201 steps agree.
            let fit = lloyd_fit(&x, bits, 200).expect("fit within range");
            assert!(fit.converged, "bits {bits}");
            check_fit_invariants(&x, &fit);
            assert_eq!(lloyd_fit(&x, bits, 201).expect("fit within range"), fit);
        }
        // A constant input: every initial code is the value and the assignment never moves.
        let fit = lloyd_fit(&[7; 10], 2, 5).expect("fit within range");
        assert_eq!(fit.codebook, vec![7; 4]);
        assert_eq!(fit.codes, vec![0; 10]);
        assert_eq!(fit.clusters[0], Cluster { n: 10, sum: 70 });
        assert!(fit.converged);
    }

    #[test]
    fn learn_code_lloyd_ternary_scale_and_codes_on_ternary_data() {
        // Data on the three levels: the scale is the level, the codes are the signs.
        assert_eq!(
            ternary_fit(&[7, -7, 7, 7, -7]),
            Ok((7, vec![1, -1, 1, 1, -1]))
        );
        assert_eq!(ternary_fit(&[3, 3, 3]), Ok((3, vec![1, 1, 1])));
        assert_eq!(ternary_fit(&[ONE, -ONE]), Ok((ONE, vec![1, -1])));
        // Zeros pull the scale below the data's level; the codes are still the signs.
        assert_eq!(
            ternary_fit(&[9, -9, 0, 0, 0, 0]),
            Ok((3, vec![1, -1, 0, 0, 0, 0]))
        );
        // The mean absolute value rounds half to even: 3.5 to 4, 2.5 to 2.
        assert_eq!(ternary_fit(&[7, -7, 0, 0]), Ok((4, vec![1, -1, 0, 0])));
        assert_eq!(ternary_fit(&[5, -5, 0, 0]), Ok((2, vec![1, -1, 0, 0])));
        // A tie between two levels goes to the lower index (L1): 2 is as near 0 as 4 and -2 as
        // near -4 as 0.
        assert_eq!(
            ternary_fit(&[6, 2, 2, 6, -2, -6]),
            Ok((4, vec![1, 0, 0, 1, -1, -1]))
        );
        // s = 0: the levels coincide at 0 and every value takes the lowest index, code -1.
        assert_eq!(ternary_fit(&[0, 0, 1]), Ok((0, vec![-1, -1, -1])));
        assert_eq!(ternary_fit(&[0]), Ok((0, vec![-1])));
    }

    #[test]
    fn learn_code_lloyd_refusals() {
        // Empty codebook and empty data.
        assert_eq!(nearest_index(0, &[]), Err(LloydError::EmptyCodebook));
        assert_eq!(lloyd_step(&[], &mut []), Err(LloydError::EmptyCodebook));
        assert_eq!(lloyd_step(&[1], &mut []), Err(LloydError::EmptyCodebook));
        assert_eq!(lloyd_fit(&[], 4, 3), Err(LloydError::EmptyData));
        assert_eq!(ternary_fit(&[]), Err(LloydError::EmptyData));
        // No values: no assignment, every cluster empty, the codebook unchanged, error 0.
        let mut cb = [3, -7];
        assert_eq!(
            lloyd_step(&[], &mut cb),
            Ok(vec![Cluster { n: 0, sum: 0 }, Cluster { n: 0, sum: 0 }])
        );
        assert_eq!(cb, [3, -7]);
        assert_eq!(sse(&[], &[], &[]), Ok(0));
        assert_eq!(sse(&[], &[5], &[]), Ok(0));
        // Widths outside 2..=8.
        for bits in [0, 1, 9, 32, u32::MAX] {
            assert_eq!(lloyd_fit(&[1, 2], bits, 3), Err(LloydError::Bits { bits }));
        }
        // Lengths and codes.
        assert_eq!(
            sse(&[1, 2], &[0], &[0]),
            Err(LloydError::Length { n: 2, n_codes: 1 })
        );
        assert_eq!(
            sse(&[1], &[5], &[1]),
            Err(LloydError::CodeOutOfRange {
                code: 1,
                n_codes: 1
            })
        );
        assert_eq!(
            sse(&[1], &[], &[0]),
            Err(LloydError::CodeOutOfRange {
                code: 0,
                n_codes: 0
            })
        );
        assert_eq!(sse(&[3, 5], &[4], &[0, 0]), Ok(2));
    }

    #[test]
    fn learn_code_lloyd_refusals_overflow() {
        // The i128 overflow in `sse`: one square fits, the sum of two does not.
        assert_eq!(sse(&[i64::MIN], &[0], &[0]), Ok(1_i128 << 126));
        assert_eq!(
            sse(&[i64::MIN, i64::MAX], &[0], &[0, 0]),
            Ok(i128::MAX - (1_i128 << 64) + 2)
        );
        assert_eq!(
            sse(&[i64::MIN, i64::MAX], &[1], &[0, 0]),
            Ok(i128::MAX - (1_i128 << 64) + 6)
        );
        // Two values near `i64::MIN` and `i64::MAX` against one code: each square fits, the sum
        // does not.
        let c = 1_i64 << 61;
        let (u, v) = (
            i128::from(i64::MIN) - i128::from(c),
            i128::from(i64::MAX) - i128::from(c),
        );
        let (u2, v2) = (
            u.checked_mul(u).expect("square fits"),
            v.checked_mul(v).expect("square fits"),
        );
        assert!(u2.checked_add(v2).is_none());
        assert_eq!(
            sse(&[i64::MIN, i64::MAX], &[c], &[0, 0]),
            Err(LloydError::Overflow)
        );
        assert_eq!(
            sse(&[i64::MIN, i64::MIN], &[0], &[0, 0]),
            Err(LloydError::Overflow)
        );
        assert_eq!(
            sse(&[i64::MIN], &[i64::MAX], &[0]),
            Err(LloydError::Overflow)
        );
        // The i128 overflow in `nearest_index`, and through the callers.
        assert_eq!(
            nearest_index(i64::MIN, &[i64::MAX]),
            Err(LloydError::Overflow)
        );
        assert_eq!(
            nearest_index(i64::MAX, &[0, i64::MIN]),
            Err(LloydError::Overflow)
        );
        assert_eq!(nearest_index(i64::MIN, &[i64::MIN]), Ok(0));
        // Through `lloyd_step`: a value at one extreme and a code at the other is refused, while
        // `i64::MIN` and `i64::MAX` against the codes 0 and 1 stay within `i128` and are their own
        // centroids.
        assert_eq!(
            lloyd_step(&[i64::MIN], &mut [0, i64::MAX]),
            Err(LloydError::Overflow)
        );
        let mut cb = [0, 1];
        assert_eq!(
            lloyd_step(&[i64::MIN, i64::MAX], &mut cb),
            Ok(vec![
                Cluster {
                    n: 1,
                    sum: i128::from(i64::MIN)
                },
                Cluster {
                    n: 1,
                    sum: i128::from(i64::MAX)
                }
            ])
        );
        assert_eq!(cb, [i64::MIN, i64::MAX]);
        assert_eq!(
            lloyd_fit(&[i64::MIN, i64::MAX], 2, 1),
            Err(LloydError::Overflow)
        );
        // The scale 2^63 of the single value `i64::MIN` leaves `i64`. The single value `i64::MAX`
        // is its own scale, and its distance to `-s` leaves `i128` in the nearest search.
        assert_eq!(ternary_fit(&[i64::MIN]), Err(LloydError::Overflow));
        let span = 2 * i128::from(i64::MAX);
        assert!(span.checked_mul(span).is_none());
        assert_eq!(ternary_fit(&[i64::MAX]), Err(LloydError::Overflow));
    }
}
