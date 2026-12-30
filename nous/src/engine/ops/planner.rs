//! The `MoE` planner: the quantization format an expert takes, the storage tier that holds it, and
//! the routed traffic the placement is ordered by. Integer throughout: no float, thread, I/O or
//! environment read is on the path, and every sum, product and narrowing that can leave its range
//! is checked. Tiers are numbered hottest first; the caller names the devices behind them. Three
//! kernels, each total on its domain and refusing otherwise through [`PlannerError`].
//!
//! [`tally_routes`] is a second tally to the extracted `FreqMap::count_histogram`
//! (`src/map/hashtrinity/freq.rs`) and not a reuse: that histogram counts `u64` keys into fixed
//! hash home buckets, this one counts `u32` expert indices into `0..n_experts` and refuses an
//! index outside that range.
//!
//! # Canonical law C: [`choose_format`]
//!
//! Over the integers, for a table of `n >= 1` formats with reconstruction errors `err[0..n)` and
//! byte sizes `bytes[0..n)` of the same length, and a bound `bound`: the result `Ok(m)` names the
//! index `m` with
//!
//! 1. **C1 (admissible).** `err[m] <= bound`.
//! 2. **C2 (least bytes).** For every `j < n` with `err[j] <= bound`, `bytes[m] <= bytes[j]`; and
//!    for every `j < m` with `err[j] <= bound`, `bytes[j] > bytes[m]`, so equal bytes go to the
//!    lower index.
//! 3. **C3 (exact refusal).** The result is `Err(NoAdmissibleFormat)` exactly when `err[j] >
//!    bound` for every `j < n`.
//!
//! No division and no rounding enters. The caller orders the table as it names the formats and
//! the kernel returns only an index. An empty table refuses with `EmptyTable` and unequal lengths
//! with `LengthMismatch`, before C1 to C3 apply.
//!
//! # Canonical law P: [`plan_tiers`]
//!
//! Over the integers, for `E` experts with routed traffic `traffic[0..E)` and byte sizes
//! `bytes[0..E)` of the same length, and `T` tiers of free capacity `caps[0..T)`, tier `0` the
//! hottest. The density of expert `e` is the rational `traffic[e] / bytes[e]`, and `+∞` when
//! `bytes[e] = 0`. The **storage order** sorts the experts by `(density descending, bytes
//! ascending, index ascending)`. Densities are only compared, by cross product, so no division
//! and no rounding enters. The plan is the left fold over that order, from `used[t] = 0` in
//! every tier: expert `e` takes the lowest-index tier `t` with `used[t] + bytes[e] <= caps[t]`
//! and sets `used[t] = used[t] + bytes[e]`; its plan entry is `t`. A `u64` sum that would leave
//! its range exceeds every capacity, so it takes no tier.
//!
//! For a returned plan `plan[0..E)` and the capacity left free at the end,
//! `free[t] = caps[t] - used[t]`:
//!
//! 1. **P1 (fits).** For every tier `t`, the sum of `bytes[e]` over the experts `e` with
//!    `plan[e] = t` is at most `caps[t]`.
//! 2. **P2 (one home).** `plan` has one entry per expert, and each entry is a tier index below `T`.
//! 3. **P3 (maximal).** For every expert `e` and every tier `t < plan[e]`, `bytes[e] > free[t]`:
//!    no colder expert could be promoted into a hotter tier without an eviction.
//! 4. **P4 (storage order).** The fold reads a byte size at each step, not an identity, and
//!    the index only orders experts whose `(traffic, bytes)` pair is identical. Two inputs
//!    that differ only by a permutation of the experts therefore give plans that agree on
//!    every expert whose `(traffic, bytes)` pair appears once, or refuse at the same such
//!    expert. The residue: among experts with an identical pair, which one takes a slot
//!    follows storage order, the lower index first.
//!
//! The kernel returns `Err(Unplaceable { expert: e })` for the first expert `e` in storage order
//! that takes no tier, and returns no plan then. **Optimality is not claimed**: with
//! `traffic = [1, 1, 1, 1]` and `bytes = [4, 4, 6, 6]` under `caps = [10, 10]` the first two
//! experts take tier `0`, then `6` fits nowhere and the fold refuses, although `4 + 6` fills
//! each tier.
//!
//! # Canonical law T: [`tally_routes`]
//!
//! Over the natural numbers, for a window `sel[0..n)` of `u32` expert indices and an expert count
//! `n_experts`: the result is `Ok(counts)` with `counts.len() == n_experts`, or a refusal.
//!
//! 1. **T1 (count).** For every `e < n_experts`, `counts[e]` is the number of indices `i < n`
//!    with `sel[i] = e`. Nothing is rounded.
//! 2. **T2 (exact refusal).** When some `sel[i] >= n_experts`, the result is
//!    `Err(IndexOutOfRange { index: sel[i], n_experts })` for the least such `i`; otherwise it is
//!    `Ok(counts)` unless T3 refuses.
//! 3. **T3 (count range).** A count that would leave `u64` refuses with `Overflow`. It needs
//!    `2^64` selections of one expert, beyond any window that fits in memory; the kernel keeps the
//!    checked addition.

/// A refused `MoE` planner step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannerError {
    /// [`choose_format`] was given no format.
    EmptyTable,
    /// Two parallel slices of one call differ in length: `left` is `err.len()` for
    /// [`choose_format`] and `traffic.len()` for [`plan_tiers`], `right` is `bytes.len()`.
    LengthMismatch {
        /// The length of `err` or of `traffic`.
        left: usize,
        /// The length of `bytes`.
        right: usize,
    },
    /// Every format's reconstruction error is above the bound (law C3).
    NoAdmissibleFormat,
    /// No tier has room for `expert` at its turn in the storage order (law P).
    Unplaceable {
        /// The expert, by index, that takes no tier.
        expert: usize,
    },
    /// A routed expert index is at or past the expert count (law T2).
    IndexOutOfRange {
        /// The routed index.
        index: u32,
        /// The expert count supplied.
        n_experts: usize,
    },
    /// A `u128` density cross product, a `u64` route count or a `u32` tier-index narrowing left
    /// its range.
    Overflow,
}

/// The format of least bytes whose reconstruction error is at most `bound` (law C).
///
/// One pass over the table keeps the first index that is admissible and smaller than every
/// admissible index before it. The comparison is `<=` on `err`, so the bound itself is admitted,
/// and a negative `err` and `bound` order as integers. The result is an index into the table as
/// the caller ordered it.
///
/// # Errors
///
/// Returns [`PlannerError::EmptyTable`] for `err.len() == 0`,
/// [`PlannerError::LengthMismatch`] when `bytes.len() != err.len()` (checked after the empty
/// table), and [`PlannerError::NoAdmissibleFormat`] when every `err[j] > bound` (law C3). Nothing
/// is clamped.
///
/// # Complexity
///
/// `O(n)` time in integer comparisons and `O(1)` space, where `n = err.len()`: one pass over the
/// table. Nothing in the loop can refuse, so no `?` and no early `return` appears inside it — the
/// extractable form the pinned Charon/Aeneas fragment admits.
pub fn choose_format(err: &[i64], bytes: &[u64], bound: i64) -> Result<usize, PlannerError> {
    let n = err.len();
    if n == 0 {
        return Err(PlannerError::EmptyTable);
    }
    if bytes.len() != n {
        return Err(PlannerError::LengthMismatch {
            left: n,
            right: bytes.len(),
        });
    }
    let mut best = n;
    let mut best_bytes: u64 = 0;
    let mut j = 0usize;
    while j < n {
        if err[j] <= bound && (best == n || bytes[j] < best_bytes) {
            best = j;
            best_bytes = bytes[j];
        }
        j += 1;
    }
    if best == n {
        return Err(PlannerError::NoAdmissibleFormat);
    }
    Ok(best)
}

/// Whether expert `a` comes before expert `b` in the storage order of law P.
///
/// A zero-byte expert comes before a positive-byte one; otherwise the densities are compared by
/// the cross product `traffic[a]·bytes[b]` against `traffic[b]·bytes[a]` in `u128`, where equal
/// rationals give equal products, so no rounding enters. On equal density the smaller `bytes`
/// comes first, on equal bytes the lower index. O(1) time and space.
///
/// # Errors
///
/// Returns [`PlannerError::Overflow`] when a cross product leaves `u128`. Two `u64` operands
/// cannot reach it, since `(2^64 - 1)^2 = 2^128 - 2^65 + 1`; the refusal is retained for the
/// extraction and is unreachable here.
fn precedes(traffic: &[u64], bytes: &[u64], a: usize, b: usize) -> Result<bool, PlannerError> {
    if bytes[a] == 0 || bytes[b] == 0 {
        return Ok(bytes[a] == 0 && (bytes[b] != 0 || a < b));
    }
    let ab = u128::from(traffic[a])
        .checked_mul(u128::from(bytes[b]))
        .ok_or(PlannerError::Overflow)?;
    let ba = u128::from(traffic[b])
        .checked_mul(u128::from(bytes[a]))
        .ok_or(PlannerError::Overflow)?;
    Ok(ab > ba || (ab == ba && (bytes[a] < bytes[b] || (bytes[a] == bytes[b] && a < b))))
}

/// The number of experts that come before expert `e` in the storage order of law P, which is the
/// position of `e` in it: the order is total on distinct experts.
///
/// # Errors
///
/// Returns [`PlannerError::Overflow`] from [`precedes`], unreachable for `u64` inputs.
///
/// # Complexity
///
/// `O(E)` time in `u128` products and integer comparisons and `O(1)` space, where
/// `E = traffic.len()`: one pass over the experts, each costing one [`precedes`]. The loop carries
/// a `bool` failure flag and stops at the first refusal, so no `?` and no early `return` appears
/// inside it.
fn rank_of(traffic: &[u64], bytes: &[u64], e: usize) -> Result<usize, PlannerError> {
    let n = traffic.len();
    let mut rank = 0usize;
    let mut other = 0usize;
    let mut ok = true;
    let mut err: Option<PlannerError> = None;
    while other < n && ok {
        if other != e {
            match precedes(traffic, bytes, other, e) {
                Ok(true) => rank += 1,
                Ok(false) => {}
                Err(er) => {
                    err = Some(er);
                    ok = false;
                }
            }
        }
        other += 1;
    }
    if let Some(er) = err {
        return Err(er);
    }
    Ok(rank)
}

/// The `used` of a tier of capacity `cap` after `need` is added, or `None` when the sum exceeds
/// `cap` or leaves `u64`: a sum that leaves `u64` exceeds every capacity. The fit test of law P
/// and its addition in one checked step. O(1) time and space. The addition is matched on
/// explicitly rather than through `?`, so the extraction of this helper and of everyone calling
/// it depends on no `Option`-`?` trait axiom.
fn admitted(cap: u64, used: u64, need: u64) -> Option<u64> {
    match used.checked_add(need) {
        Some(sum) if sum <= cap => Some(sum),
        _ => None,
    }
}

/// The hottest tier `need` fits in under `used`, the `used` it leaves there, and whether one
/// exists: `(0, 0, false)` when no tier fits. `used` is indexed like `caps`.
///
/// # Complexity
///
/// `O(T)` time in checked `u64` additions and integer comparisons and `O(1)` space, where
/// `T = caps.len()`: one pass over the tiers that stops at the first fit.
///
/// The loop condition reads the tier index alone: the [`admitted`] result is bound first, a fit
/// `break`s, and the fit flag is derived from the index after the loop. With the flag itself in
/// the condition, assigned inside the match, Aeneas cannot compute a fixed point for the loop
/// body's type.
fn first_fit(caps: &[u64], used: &[u64], need: u64) -> (usize, u64, bool) {
    let tiers = caps.len();
    let mut home = 0usize;
    let mut after: u64 = 0;
    let mut tier = 0usize;
    while tier < tiers {
        let candidate = admitted(caps[tier], used[tier], need);
        if let Some(sum) = candidate {
            home = tier;
            after = sum;
            break;
        }
        tier += 1;
    }
    (home, after, tier < tiers)
}

/// Places the experts over the tiers hottest first by routed traffic per byte (law P).
///
/// Three passes: the position of every expert in the storage order ([`rank_of`]), its inverse
/// (`at_rank[rank[e]] = e`, the expert at each position), and the first-fit fold over the
/// positions in order ([`first_fit`]). `traffic[e]` is the routed hit count of expert `e` in a
/// window, which [`tally_routes`] returns from `route_topk` selections; `caps[t]` is the free
/// bytes of tier `t`.
///
/// # Errors
///
/// Returns [`PlannerError::LengthMismatch`] when `bytes.len() != traffic.len()`,
/// [`PlannerError::Overflow`] when `caps.len() > u32::MAX`, so a tier index cannot be represented
/// (unreachable for a real tier table), or when a density cross product leaves `u128`
/// (unreachable for `u64` inputs), and [`PlannerError::Unplaceable`] for the first expert in
/// storage order that takes no tier. Nothing is clamped.
///
/// # Complexity
///
/// `O(E^2 + E·T)` time in `u128` products and checked `u64` additions, and `O(E + T)` space for
/// the rank, its inverse, the plan and the used capacities, where `E = traffic.len()` and
/// `T = caps.len()`: the first pass is `E` calls of [`rank_of`], each one scan over `E` experts;
/// the second is one scan over `E`; the third is one scan over `E` experts, each one [`first_fit`]
/// scan over `T` tiers. Each loop that can refuse carries a `bool` failure flag, so no `?` and no
/// early `return` appears inside a loop.
#[allow(
    clippy::cast_possible_truncation,
    reason = "`home < caps.len() <= 0xFFFF_FFFF` is established by the up-front tier-count guard, \
              so the `as u32` narrows exactly; `u32::try_from` emits an unmodeled external the \
              fail-closed extraction audit rejects"
)]
pub fn plan_tiers(traffic: &[u64], bytes: &[u64], caps: &[u64]) -> Result<Vec<u32>, PlannerError> {
    let n = traffic.len();
    if bytes.len() != n {
        return Err(PlannerError::LengthMismatch {
            left: n,
            right: bytes.len(),
        });
    }
    if caps.len() > 0xFFFF_FFFFusize {
        return Err(PlannerError::Overflow);
    }

    // The storage-order position of every expert.
    let mut rank: Vec<usize> = vec![0usize; n];
    let mut expert = 0usize;
    let mut ok = true;
    let mut err: Option<PlannerError> = None;
    while expert < n && ok {
        match rank_of(traffic, bytes, expert) {
            Ok(position) => rank[expert] = position,
            Err(er) => {
                err = Some(er);
                ok = false;
            }
        }
        expert += 1;
    }
    if let Some(er) = err {
        return Err(er);
    }

    // The inverse permutation: the expert at each storage-order position. The storage order is
    // total, so every position is written exactly once.
    let mut at_rank: Vec<usize> = vec![0usize; n];
    let mut expert = 0usize;
    while expert < n {
        at_rank[rank[expert]] = expert;
        expert += 1;
    }

    // The first-fit fold over the positions in order.
    let mut plan: Vec<u32> = vec![0u32; n];
    let mut used: Vec<u64> = vec![0u64; caps.len()];
    let mut position = 0usize;
    let mut ok = true;
    let mut err: Option<PlannerError> = None;
    while position < n && ok {
        let current = at_rank[position];
        let (home, after, fits) = first_fit(caps, &used, bytes[current]);
        if fits {
            used[home] = after;
            plan[current] = home as u32;
        } else {
            err = Some(PlannerError::Unplaceable { expert: current });
            ok = false;
        }
        position += 1;
    }
    if let Some(er) = err {
        return Err(er);
    }
    Ok(plan)
}

/// The traffic vector of a window of [`crate::engine::route_topk`] selections (law T):
/// `counts[e]` is the number of selections routed to expert `e`.
///
/// # Errors
///
/// Returns [`PlannerError::IndexOutOfRange`] for a selected index at or past `n_experts`, the
/// first one in the window, and [`PlannerError::Overflow`] when a count would leave `u64`
/// (unreachable: it needs `2^64` selections of one expert).
///
/// # Complexity
///
/// `O(n + n_experts)` time in checked `u64` additions and `O(n_experts)` space for the counts,
/// where `n = sel.len()`: the zeroed count vector and one pass over the window. The loop carries a
/// `bool` failure flag and stops at the first refusal, so no `?` and no early `return` appears
/// inside it.
pub fn tally_routes(sel: &[u32], n_experts: usize) -> Result<Vec<u64>, PlannerError> {
    let mut counts: Vec<u64> = vec![0u64; n_experts];
    let n = sel.len();
    let mut at = 0usize;
    let mut ok = true;
    let mut err: Option<PlannerError> = None;
    while at < n && ok {
        let expert = sel[at] as usize;
        if expert >= n_experts {
            err = Some(PlannerError::IndexOutOfRange {
                index: sel[at],
                n_experts,
            });
            ok = false;
        } else if let Some(count) = counts[expert].checked_add(1) {
            counts[expert] = count;
        } else {
            err = Some(PlannerError::Overflow);
            ok = false;
        }
        at += 1;
    }
    if let Some(er) = err {
        return Err(er);
    }
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// `route_topk` at its engine path, the producer of the windows [`tally_routes`] counts.
    use crate::engine::route_topk;

    /// A deterministic pseudo-random `u64` (Knuth's LCG), test-only.
    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    /// One `usize` in `0..n` from the LCG's high bits: its low bits cycle in short periods.
    fn draw(state: &mut u64, n: usize) -> usize {
        usize::try_from((lcg(state) >> 11) % u64::try_from(n).expect("length fits"))
            .expect("fits a usize")
    }

    /// One `i64` in `0..n` from the LCG's high bits.
    fn signed(state: &mut u64, n: i64) -> i64 {
        i64::try_from((lcg(state) >> 11) % u64::try_from(n).expect("positive"))
            .expect("fits an i64")
    }

    /// A small `u64` from the LCG.
    fn small(state: &mut u64, n: usize) -> u64 {
        u64::try_from(draw(state, n)).expect("small")
    }

    // ── choose_format ───────────────────────────────────────────────────────────────────────

    /// C1 to C3 by brute force: every admissible index, the least bytes among them, the first on
    /// equal bytes; `NoAdmissibleFormat` when there is none.
    fn choose_ref(err: &[i64], bytes: &[u64], bound: i64) -> Result<usize, PlannerError> {
        (0..err.len())
            .filter(|&j| err[j] <= bound)
            .min_by_key(|&j| (bytes[j], j))
            .ok_or(PlannerError::NoAdmissibleFormat)
    }

    #[test]
    fn planner_choose_format_matches_brute_force_over_random_tables() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut refused = 0usize;
        let mut tied = 0usize;
        for _ in 0..400 {
            let formats = 1 + draw(&mut state, 8);
            let err: Vec<i64> = (0..formats).map(|_| signed(&mut state, 21) - 10).collect();
            let bytes: Vec<u64> = (0..formats).map(|_| small(&mut state, 4)).collect();
            let bound = signed(&mut state, 25) - 12;
            let got = choose_format(&err, &bytes, bound);
            assert_eq!(
                got,
                choose_ref(&err, &bytes, bound),
                "err={err:?} bytes={bytes:?} bound={bound}"
            );
            // The ties the lower-index rule decides: two admissible indices of equal least bytes.
            let admissible: Vec<usize> = (0..formats).filter(|&j| err[j] <= bound).collect();
            match admissible.iter().map(|&j| bytes[j]).min() {
                Some(least) => {
                    if admissible.iter().filter(|&&j| bytes[j] == least).count() >= 2 {
                        tied += 1;
                    }
                }
                None => refused += 1,
            }
        }
        assert!(refused >= 60, "refusals exercised: {refused}");
        assert!(tied >= 50, "ties exercised: {tied}");
    }

    #[test]
    fn planner_choose_format_takes_least_bytes_and_the_lower_index_on_equal_bytes() {
        // The least bytes among the admissible, not the least error: both are under the bound.
        assert_eq!(choose_format(&[1, 5], &[9, 2], 5), Ok(1));
        // Equal bytes: the lower index, although its error is the larger.
        assert_eq!(choose_format(&[3, 0], &[7, 7], 3), Ok(0));
        // The lower index loses when it is inadmissible or larger.
        assert_eq!(choose_format(&[9, 0], &[7, 7], 3), Ok(1));
        assert_eq!(choose_format(&[0, 1], &[u64::MAX, u64::MAX - 1], 1), Ok(1));
        // One format.
        assert_eq!(choose_format(&[0], &[u64::MAX], 0), Ok(0));
        // Negative errors and a negative bound order as integers.
        assert_eq!(choose_format(&[-3, -1, -2], &[5, 5, 6], -2), Ok(0));
    }

    #[test]
    fn planner_choose_format_admits_an_error_equal_to_the_bound() {
        assert_eq!(choose_format(&[5], &[1], 5), Ok(0));
        assert_eq!(
            choose_format(&[5], &[1], 4),
            Err(PlannerError::NoAdmissibleFormat)
        );
        assert_eq!(choose_format(&[i64::MAX], &[1], i64::MAX), Ok(0));
        assert_eq!(choose_format(&[i64::MIN], &[1], i64::MIN), Ok(0));
    }

    #[test]
    fn planner_choose_format_refuses_an_empty_table_and_unequal_lengths() {
        // An empty table is `EmptyTable`, not the vacuous "no admissible format".
        assert_eq!(choose_format(&[], &[], 0), Err(PlannerError::EmptyTable));
        assert_eq!(choose_format(&[], &[1], 0), Err(PlannerError::EmptyTable));
        assert_eq!(
            choose_format(&[1], &[1, 2], 0),
            Err(PlannerError::LengthMismatch { left: 1, right: 2 })
        );
        assert_eq!(
            choose_format(&[1, 2], &[], 0),
            Err(PlannerError::LengthMismatch { left: 2, right: 0 })
        );
    }

    // ── plan_tiers ──────────────────────────────────────────────────────────────────────────

    /// The storage-order fold in a second formulation, the test oracle: the densities as `f64`
    /// quotients (`+∞` for `bytes = 0`), a stable sort, then the first fit over the free capacity.
    /// Two different quotients of integers below `2^13` differ by at least `2^-26`, and an `f64`
    /// quotient of such integers is off by at most `2^-41`, so the order is exact on the
    /// instances drawn here.
    #[allow(
        clippy::cast_precision_loss,
        reason = "the `u64` traffic and byte counts are read as `f64` only in this test oracle; \
                  they stay below `2^13`, where the quotient is exact to the order"
    )]
    fn plan_ref(traffic: &[u64], bytes: &[u64], caps: &[u64]) -> Result<Vec<u32>, PlannerError> {
        let density = |expert: usize| {
            if bytes[expert] == 0 {
                f64::INFINITY
            } else {
                traffic[expert] as f64 / bytes[expert] as f64
            }
        };
        let mut order: Vec<usize> = (0..traffic.len()).collect();
        order.sort_by(|&left, &right| {
            density(right)
                .total_cmp(&density(left))
                .then(bytes[left].cmp(&bytes[right]))
                .then(left.cmp(&right))
        });
        let mut free = caps.to_vec();
        let mut plan = vec![0u32; traffic.len()];
        for expert in order {
            match (0..caps.len()).find(|&tier| bytes[expert] <= free[tier]) {
                Some(tier) => {
                    free[tier] -= bytes[expert];
                    plan[expert] = u32::try_from(tier).expect("few tiers");
                }
                None => return Err(PlannerError::Unplaceable { expert }),
            }
        }
        Ok(plan)
    }

    /// P2: one entry per expert, each a tier index below `tiers`.
    fn p2_holds(experts: usize, tiers: usize, plan: &[u32]) -> bool {
        plan.len() == experts
            && plan
                .iter()
                .all(|&tier| usize::try_from(tier).expect("few tiers") < tiers)
    }

    /// The bytes each tier holds under `plan`, summed over `u128`; `None` when a tier is over its
    /// capacity, so P1 fails.
    fn tier_load(bytes: &[u64], caps: &[u64], plan: &[u32]) -> Option<Vec<u128>> {
        let mut used = vec![0u128; caps.len()];
        for (expert, &tier) in plan.iter().enumerate() {
            let home = usize::try_from(tier).expect("few tiers");
            let load = used[home] + u128::from(bytes[expert]);
            if load > u128::from(caps[home]) {
                return None;
            }
            used[home] = load;
        }
        Some(used)
    }

    /// P3 on a plan whose tiers are within their capacities: every expert outweighs the capacity
    /// left free in every tier hotter than its own.
    fn p3_holds(bytes: &[u64], caps: &[u64], plan: &[u32], used: &[u128]) -> bool {
        plan.iter().enumerate().all(|(expert, &tier)| {
            let home = usize::try_from(tier).expect("few tiers");
            (0..home)
                .all(|hotter| u128::from(bytes[expert]) > u128::from(caps[hotter]) - used[hotter])
        })
    }

    /// Every placement of `experts` experts over `tiers` tiers: the base-`tiers` digits of the
    /// codes `0..tiers^experts`.
    fn all_placements(experts: usize, tiers: usize) -> Vec<Vec<u32>> {
        let width = u32::try_from(experts).expect("few experts");
        let mut out = Vec::new();
        for mut code in 0..tiers.pow(width) {
            let mut plan = vec![0u32; experts];
            for slot in plan.iter_mut().rev() {
                *slot = u32::try_from(code % tiers).expect("few tiers");
                code /= tiers;
            }
            out.push(plan);
        }
        out
    }

    #[test]
    fn planner_plan_tiers_agrees_with_the_brute_force_oracle() {
        let mut state = 0x0bad_f00d_1234_5678u64;
        let mut placed = 0usize;
        let mut refused = 0usize;
        let mut no_valid_plan = 0usize;
        for _ in 0..300 {
            let experts = 1 + draw(&mut state, 7);
            let tiers = draw(&mut state, 4);
            let traffic: Vec<u64> = (0..experts).map(|_| small(&mut state, 9)).collect();
            let bytes: Vec<u64> = (0..experts).map(|_| small(&mut state, 7)).collect();
            let caps: Vec<u64> = (0..tiers).map(|_| small(&mut state, 13)).collect();
            let got = plan_tiers(&traffic, &bytes, &caps);
            assert_eq!(
                got,
                plan_ref(&traffic, &bytes, &caps),
                "traffic={traffic:?} bytes={bytes:?} caps={caps:?}"
            );
            // Every placement that satisfies P1 and P3.
            let every = all_placements(experts, tiers);
            let valid: Vec<&Vec<u32>> = every
                .iter()
                .filter(|plan| {
                    tier_load(&bytes, &caps, plan)
                        .is_some_and(|used| p3_holds(&bytes, &caps, plan, &used))
                })
                .collect();
            match &got {
                Ok(plan) => {
                    assert!(p2_holds(experts, tiers, plan), "P2: {plan:?}");
                    assert!(
                        valid.contains(&plan),
                        "P1 or P3 fails: {plan:?} traffic={traffic:?} bytes={bytes:?} caps={caps:?}"
                    );
                    placed += 1;
                }
                Err(PlannerError::Unplaceable { .. }) => {
                    // The fold does not backtrack, so a valid plan can exist here; it never
                    // returns one outside the valid set, so an empty set always refuses.
                    if valid.is_empty() {
                        no_valid_plan += 1;
                    }
                    refused += 1;
                }
                Err(other) => panic!("unexpected refusal {other:?}"),
            }
            if valid.is_empty() {
                assert!(got.is_err(), "no valid plan but {got:?}");
            }
        }
        assert!(placed >= 100, "placements exercised: {placed}");
        assert!(refused >= 100, "refusals exercised: {refused}");
        assert!(
            no_valid_plan >= 100,
            "refusals without a valid plan: {no_valid_plan}"
        );
    }

    #[test]
    fn planner_plan_tiers_satisfies_p1_to_p3_on_wider_instances() {
        let mut state = 0x0f1e_2d3c_4b5a_6978u64;
        let mut placed = 0usize;
        for _ in 0..150 {
            let experts = 8 + draw(&mut state, 33);
            let tiers = 1 + draw(&mut state, 5);
            let traffic: Vec<u64> = (0..experts).map(|_| small(&mut state, 512)).collect();
            let bytes: Vec<u64> = (0..experts).map(|_| small(&mut state, 65)).collect();
            let caps: Vec<u64> = (0..tiers).map(|_| small(&mut state, 8192)).collect();
            let got = plan_tiers(&traffic, &bytes, &caps);
            assert_eq!(
                got,
                plan_ref(&traffic, &bytes, &caps),
                "traffic={traffic:?} bytes={bytes:?} caps={caps:?}"
            );
            if let Ok(plan) = &got {
                assert!(p2_holds(experts, tiers, plan), "P2: {plan:?}");
                let used = tier_load(&bytes, &caps, plan).expect("P1: a tier is over capacity");
                assert!(p3_holds(&bytes, &caps, plan, &used), "P3: {plan:?}");
                placed += 1;
            }
        }
        assert!(placed >= 80, "placements exercised: {placed}");
    }

    #[test]
    fn planner_plan_tiers_refuses_no_tier_zero_capacities_and_no_room() {
        // No tiers: every expert is unplaceable, a zero-byte one too; no experts is an empty plan.
        assert_eq!(
            plan_tiers(&[5], &[1], &[]),
            Err(PlannerError::Unplaceable { expert: 0 })
        );
        assert_eq!(
            plan_tiers(&[5], &[0], &[]),
            Err(PlannerError::Unplaceable { expert: 0 })
        );
        assert_eq!(plan_tiers(&[], &[], &[]), Ok(vec![]));
        assert_eq!(plan_tiers(&[], &[], &[7]), Ok(vec![]));
        // All capacities zero: the zero-byte expert is placed in tier 0, the other is named.
        assert_eq!(
            plan_tiers(&[1, 9], &[1, 0], &[0, 0]),
            Err(PlannerError::Unplaceable { expert: 0 })
        );
        assert_eq!(plan_tiers(&[0, 0], &[0, 0], &[0, 0]), Ok(vec![0, 0]));
        // The first expert in storage order that fits nowhere is named, and the fold does not
        // backtrack: `4 + 6` would fill each tier here.
        assert_eq!(
            plan_tiers(&[1, 1, 1, 1], &[4, 4, 6, 6], &[10, 10]),
            Err(PlannerError::Unplaceable { expert: 3 })
        );
    }

    #[test]
    fn planner_plan_tiers_fills_a_tier_exactly() {
        // Densities 20, 5/3, 10: storage order 0, 1, 2.
        let traffic = [100, 50, 10];
        let bytes = [5, 3, 1];
        // Each expert fills its tier to the last byte.
        assert_eq!(plan_tiers(&traffic, &bytes, &[5, 3, 1]), Ok(vec![0, 1, 2]));
        // The third byte has no tier.
        assert_eq!(
            plan_tiers(&traffic, &bytes, &[5, 3]),
            Err(PlannerError::Unplaceable { expert: 2 })
        );
        // The second expert fits the first tier exactly (`5 + 3 = 8`) and takes it.
        assert_eq!(plan_tiers(&traffic, &bytes, &[8, 3, 1]), Ok(vec![0, 0, 1]));
        // One byte over the capacity is no fit.
        assert_eq!(
            plan_tiers(&[1], &[6], &[5]),
            Err(PlannerError::Unplaceable { expert: 0 })
        );
    }

    #[test]
    fn planner_plan_tiers_handles_u64_max_traffic_and_bytes() {
        let max = u64::MAX;
        // Two experts of `u64::MAX` bytes in one tier of `u64::MAX` bytes: the second sum leaves
        // `u64`, so it exceeds the capacity and takes no tier instead of wrapping into one. The
        // densities tie and the lower index is placed first.
        assert_eq!(
            plan_tiers(&[1, 1], &[max, max], &[max]),
            Err(PlannerError::Unplaceable { expert: 1 })
        );
        assert_eq!(
            plan_tiers(&[1, 1], &[max, max], &[max, max]),
            Ok(vec![0, 1])
        );
        // Densities `u64::MAX / 1`, `u64::MAX / 2` and `1`: the cross product reaches
        // `(u64::MAX)^2`, inside `u128`, and gives the order 1, 2, 0.
        assert_eq!(
            plan_tiers(&[max, max, max], &[max, 1, 2], &[1, 2, max]),
            Ok(vec![2, 0, 1])
        );
        // The largest two densities that differ.
        assert_eq!(
            plan_tiers(&[max - 1, max], &[1, 1], &[1, 1]),
            Ok(vec![1, 0])
        );
    }

    #[test]
    fn planner_plan_tiers_compares_densities_by_products_beyond_u64() {
        // Densities `2^33 / 1` and `2^32 / 2^33`: the first cross product is `2^66`, beyond `u64`.
        // The order is 0, 1 and expert 1 misses the first tier by one byte. The product taken in
        // `u64` wraps to `0`, reverses the order and gives `[1, 0]`.
        assert_eq!(
            plan_tiers(
                &[1 << 33, 1 << 32],
                &[1, 1 << 33],
                &[1 << 33, (1 << 33) + 1]
            ),
            Ok(vec![0, 1])
        );
    }

    #[test]
    fn planner_plan_tiers_places_one_expert() {
        assert_eq!(plan_tiers(&[7], &[3], &[10, 10]), Ok(vec![0]));
        // The hottest tier that fits.
        assert_eq!(plan_tiers(&[7], &[3], &[2, 3]), Ok(vec![1]));
        assert_eq!(plan_tiers(&[7], &[3], &[3]), Ok(vec![0]));
        assert_eq!(
            plan_tiers(&[7], &[3], &[]),
            Err(PlannerError::Unplaceable { expert: 0 })
        );
        assert_eq!(
            plan_tiers(&[7], &[3], &[2]),
            Err(PlannerError::Unplaceable { expert: 0 })
        );
        // Zero traffic and zero bytes are placed; a zero-capacity tier suffices.
        assert_eq!(plan_tiers(&[0], &[0], &[0]), Ok(vec![0]));
    }

    #[test]
    fn planner_plan_tiers_refuses_unequal_lengths() {
        assert_eq!(
            plan_tiers(&[1, 2], &[1], &[5]),
            Err(PlannerError::LengthMismatch { left: 2, right: 1 })
        );
        assert_eq!(
            plan_tiers(&[], &[1], &[]),
            Err(PlannerError::LengthMismatch { left: 0, right: 1 })
        );
    }

    /// Every permutation of `0..n`, by inserting `n - 1` into every permutation of `0..n - 1`.
    fn permutations(n: usize) -> Vec<Vec<usize>> {
        if n == 0 {
            return vec![vec![]];
        }
        let mut out = Vec::new();
        for base in permutations(n - 1) {
            for slot in 0..n {
                let mut perm = base.clone();
                perm.insert(slot, n - 1);
                out.push(perm);
            }
        }
        out
    }

    /// The result `base` on the original input, renamed to the input whose expert `i` is the
    /// original expert `perm[i]`.
    fn renamed(
        base: &Result<Vec<u32>, PlannerError>,
        perm: &[usize],
    ) -> Result<Vec<u32>, PlannerError> {
        match base {
            Ok(plan) => Ok(perm.iter().map(|&src| plan[src]).collect()),
            Err(PlannerError::Unplaceable { expert }) => {
                let at = perm
                    .iter()
                    .position(|&src| src == *expert)
                    .expect("the permutation covers every expert");
                Err(PlannerError::Unplaceable { expert: at })
            }
            Err(other) => Err(other.clone()),
        }
    }

    /// P4 on one instance: every permutation of the experts gives the plan of the unpermuted
    /// call, expert for expert, or its refusal renamed. Returns whether that call placed every
    /// expert.
    fn all_permutations_agree(traffic: &[u64], bytes: &[u64], caps: &[u64]) -> bool {
        let base = plan_tiers(traffic, bytes, caps);
        for perm in permutations(traffic.len()) {
            let moved: Vec<(u64, u64)> =
                perm.iter().map(|&src| (traffic[src], bytes[src])).collect();
            let moved_traffic: Vec<u64> = moved.iter().map(|pair| pair.0).collect();
            let moved_bytes: Vec<u64> = moved.iter().map(|pair| pair.1).collect();
            assert_eq!(
                plan_tiers(&moved_traffic, &moved_bytes, caps),
                renamed(&base, &perm),
                "perm={perm:?} traffic={traffic:?} bytes={bytes:?} caps={caps:?}"
            );
        }
        base.is_ok()
    }

    /// A shuffled `1..=32`: the distinct traffic of the storage-order tests.
    fn shuffled_pool(state: &mut u64) -> Vec<u64> {
        let mut pool: Vec<u64> = (1..=32).collect();
        for cut in (1..pool.len()).rev() {
            let pick = draw(state, cut + 1);
            pool.swap(cut, pick);
        }
        pool
    }

    #[test]
    fn planner_plan_tiers_is_independent_of_storage_order_without_ties() {
        let mut state = 0x1357_2468_abcd_ef01u64;
        let mut refused = 0usize;
        let mut placed = 0usize;
        for _ in 0..20 {
            let experts = 2 + draw(&mut state, 6);
            let tiers = 1 + draw(&mut state, 3);
            // Distinct traffic over one byte size: every density is unique.
            let traffic: Vec<u64> = shuffled_pool(&mut state)
                .into_iter()
                .take(experts)
                .collect();
            let bytes = vec![small(&mut state, 4) + 1; experts];
            let caps: Vec<u64> = (0..tiers).map(|_| small(&mut state, 13)).collect();
            if all_permutations_agree(&traffic, &bytes, &caps) {
                placed += 1;
            } else {
                refused += 1;
            }
        }
        assert!(refused >= 5, "refusals exercised: {refused}");
        assert!(placed >= 5, "placements exercised: {placed}");
    }

    #[test]
    fn planner_plan_tiers_is_independent_of_storage_order_across_a_density_tie() {
        let mut state = 0x2468_1357_abcd_ef01u64;
        let mut refused = 0usize;
        let mut placed = 0usize;
        for _ in 0..20 {
            let experts = 3 + draw(&mut state, 5);
            let tiers = 1 + draw(&mut state, 3);
            // Distinct traffic over one byte size, then an equal-density pair of different
            // sizes: expert 1 takes expert 0's traffic and expert 0 is scaled by `scale`. Every
            // `(traffic, bytes)` pair is unique.
            let mut traffic: Vec<u64> = shuffled_pool(&mut state)
                .into_iter()
                .take(experts)
                .collect();
            let mut bytes = vec![1 + small(&mut state, 3); experts];
            let scale = 2 + small(&mut state, 2);
            traffic[1] = traffic[0];
            traffic[0] *= scale;
            bytes[0] *= scale;
            let caps: Vec<u64> = (0..tiers).map(|_| small(&mut state, 13)).collect();
            if all_permutations_agree(&traffic, &bytes, &caps) {
                placed += 1;
            } else {
                refused += 1;
            }
        }
        assert!(refused >= 5, "refusals exercised: {refused}");
        assert!(placed >= 5, "placements exercised: {placed}");
    }

    #[test]
    fn planner_plan_tiers_breaks_a_density_tie_on_smaller_bytes_then_the_lower_index() {
        // Experts 0 (`4/2`) and 1 (`2/1`) have density 2: the smaller byte size comes first and
        // takes tier 0, and the larger then fits nowhere.
        assert_eq!(
            plan_tiers(&[4, 2], &[2, 1], &[2, 1]),
            Err(PlannerError::Unplaceable { expert: 0 })
        );
        // Experts 0 and 2 are the same pair `(2, 1)`: interchangeable, so the lower index takes
        // the hotter tier. The higher index winning would give `[1, 2, 0]`.
        assert_eq!(
            plan_tiers(&[2, 5, 2], &[1, 5, 1], &[1, 1, 5]),
            Ok(vec![0, 2, 1])
        );
        // P4 across a density tie. Experts 0 (`4/4`) and 1 (`3/3`) tie at density 1 and expert
        // 2 (`1/3`) is colder: the `(3,3)` and `(1,3)` experts take tier 0 and `(4,4)` tier 1.
        // Swapping the tied pair in storage moves nothing.
        assert_eq!(
            plan_tiers(&[4, 3, 1], &[4, 3, 3], &[6, 5, 5]),
            Ok(vec![1, 0, 0])
        );
        assert_eq!(
            plan_tiers(&[3, 4, 1], &[3, 4, 3], &[6, 5, 5]),
            Ok(vec![0, 1, 0])
        );
        // A zero-byte expert takes the hottest tier and no capacity: the others are placed as if
        // it were absent.
        assert_eq!(
            plan_tiers(&[0, 0, 5], &[0, 3, 4], &[4, 4]),
            Ok(vec![0, 1, 0])
        );
    }

    // ── tally_routes ────────────────────────────────────────────────────────────────────────

    #[test]
    fn planner_tally_routes_matches_brute_force_over_random_windows() {
        let mut state = 0x2468_1357_ef01_abcd_u64;
        let mut empty = 0usize;
        for _ in 0..300 {
            let n_experts = 1 + draw(&mut state, 9);
            let window = draw(&mut state, 40);
            let sel: Vec<u32> = (0..window)
                .map(|_| u32::try_from(draw(&mut state, n_experts)).expect("few experts"))
                .collect();
            let want: Vec<u64> = (0..n_experts)
                .map(|expert| {
                    u64::try_from(
                        sel.iter()
                            .filter(|&&routed| usize::try_from(routed).expect("index") == expert)
                            .count(),
                    )
                    .expect("count fits")
                })
                .collect();
            let got = tally_routes(&sel, n_experts);
            assert_eq!(got, Ok(want.clone()), "sel={sel:?} n_experts={n_experts}");
            assert_eq!(
                got.expect("in range").iter().sum::<u64>(),
                u64::try_from(window).expect("window fits")
            );
            if window == 0 {
                empty += 1;
            }
        }
        assert!(empty >= 1, "empty windows exercised: {empty}");
    }

    #[test]
    fn planner_tally_routes_refuses_an_index_at_or_past_the_expert_count() {
        assert_eq!(
            tally_routes(&[0, 3], 3),
            Err(PlannerError::IndexOutOfRange {
                index: 3,
                n_experts: 3
            })
        );
        // The first bad index is named, not a later one.
        assert_eq!(
            tally_routes(&[2, 1, 9, 6], 5),
            Err(PlannerError::IndexOutOfRange {
                index: 9,
                n_experts: 5
            })
        );
        // No experts: every index is out of range.
        assert_eq!(
            tally_routes(&[7], 0),
            Err(PlannerError::IndexOutOfRange {
                index: 7,
                n_experts: 0
            })
        );
        assert_eq!(
            tally_routes(&[u32::MAX], 1),
            Err(PlannerError::IndexOutOfRange {
                index: u32::MAX,
                n_experts: 1
            })
        );
        // An empty window counts nothing and refuses nothing.
        assert_eq!(tally_routes(&[], 3), Ok(vec![0, 0, 0]));
        assert_eq!(tally_routes(&[], 0), Ok(vec![]));
        // The last expert in range is admitted.
        assert_eq!(tally_routes(&[2, 2], 3), Ok(vec![0, 0, 2]));
    }

    #[test]
    fn planner_tally_routes_counts_a_window_of_route_topk_selections() {
        // Four tokens over five experts, two routed each.
        let logits: [[i64; 5]; 4] = [
            [3, 1, 4, 1, 5], // 4 (5), then 2 (4)
            [9, 9, 2, 6, 5], // the tie 0/1 at 9 goes to 0, then 1
            [0, 0, 7, 0, 0], // 2 (7), then the tie at 0 goes to 0
            [1, 2, 3, 4, 3], // 3 (4), then the tie 2/4 at 3 goes to 2
        ];
        let mut sel: Vec<u32> = Vec::new();
        for token in &logits {
            sel.extend(route_topk(token, 2).expect("k within the expert count"));
        }
        assert_eq!(sel, vec![4, 2, 0, 1, 2, 0, 3, 2]);
        assert_eq!(tally_routes(&sel, 5), Ok(vec![2, 1, 3, 1, 1]));
    }

    #[test]
    fn planner_tally_routes_is_independent_of_window_order() {
        let mut state = 0x0fdc_ba98_7654_3210u64;
        for _ in 0..100 {
            let n_experts = 1 + draw(&mut state, 6);
            let window = draw(&mut state, 30);
            let mut sel: Vec<u32> = (0..window)
                .map(|_| u32::try_from(draw(&mut state, n_experts)).expect("few experts"))
                .collect();
            let base = tally_routes(&sel, n_experts).expect("every index in range");
            assert_eq!(
                base.iter().sum::<u64>(),
                u64::try_from(window).expect("window fits"),
                "sel={sel:?}"
            );
            for cut in (1..sel.len()).rev() {
                let pick = draw(&mut state, cut + 1);
                sel.swap(cut, pick);
            }
            assert_eq!(tally_routes(&sel, n_experts), Ok(base), "sel={sel:?}");
        }
    }
}
