//! Compressed sparse links: one parent id per link, an anchor cut, a half-open time window.
//!
//! `Links` is the compressed sparse row (CSR) form of the graph face's per-key adjacency
//! (`algebra.rs`'s `push`/`link`/`neighbors`, which hold a `Vec` per key): parents dense in
//! `0..n_parents`, each parent's links one contiguous run, the rows built by
//! [`links_build`](build), cut at an anchor time by [`Links::visible`] and sliced by
//! [`Links::window`]. The parent count is `offsets.len() - 1` of a built [`Links`]; the reads are
//! total, so a parent id at or above it names an empty row (`len` 0, `visible` 0, `window`
//! `0..0`) instead of a panic.
//!
//! # Row order
//!
//! A row is ordered by time **ascending** (oldest first); links with equal times keep the lower
//! child index first. Ascending is what the laws below require: `visible` defines the
//! at-or-before-anchor cut as a prefix (`L1`, `L3`), and only time-ascending rows make that cut
//! one binary search over a prefix — a newest-first row holds the at-or-before-anchor links in a
//! suffix instead. The tie rule is the stability of the table partition's counting sort
//! (`src/map/table/partition.rs`): among equal times, the input order — here the lower child
//! index — stays first.
//!
//! # Laws (the Lean refinement targets; named and tested here, not yet proved)
//!
//! - `L1` the visible prefix lies at or before the anchor and the entry after it is later: every
//!   `time[offsets[p] + i] <= anchor` for `i < visible(p, anchor)`, and the entry at
//!   `visible(p, anchor)` (when the row is longer) has a time greater than the anchor.
//! - `L2` `visible` is monotone in the anchor: `anchor_1 <= anchor_2` implies
//!   `visible(p, anchor_1) <= visible(p, anchor_2)`.
//! - `L3` `window(p, None, a)` equals `0..visible(p, a)`.
//! - `L4` for `lo < anchor < hi`, an entry with time exactly `anchor` is inside
//!   `window(p, lo, anchor)` and outside `window(p, anchor, hi)`.
//! - `L5` `build` keeps every link — the `(parent, time)` pairs read back through `offsets`,
//!   `child` and `time` are exactly the input's — and each parent's row is ordered as above.
//!
//! The tests check each law against a naive scan on seeded pseudo-random inputs and on the
//! boundary rows (empty, no links, all past the anchor, tied at the anchor, one row holding
//! everything, extreme times).
//!
//! # The count fold
//!
//! `offsets` are the count fold's object — the exclusive prefix sums of per-parent counts,
//! [`FreqMap::count_offsets`]'s `bstart` — and the scatter advances [`FreqMap::count_slot`]'s
//! cursors. The fold's own steps are mirrored here at parent width, not called: each is welded to
//! the PHI fold's 256-bucket grid (`count_histogram` writes a `hist` of `COUNT_BUCKETS` entries,
//! `count_offsets` a `bstart` of `COUNT_BUCKETS + 1` and homes as `u8`, `count_home` hashes the
//! parent id into one of those buckets — a fold bucket is a hash of the id, not the parent), and
//! [`FreqMap::count_aggregate`] folds a range into a `FreqMap`, not into a slice of row
//! positions. `build` keeps their shape: the checked `u32` histogram entry, the checked exclusive
//! scan with `offsets[n_parents] = total`, the two-line cursor advance, and fail-closed refusal
//! in place of every overflow.
//!
//! # Extraction
//!
//! The bodies stay in the extractable fragment (`src/map/hashtrinity/freq.rs`, the count face's
//! sequential steps): plain loops with carried values and a single exit, no early `return`
//! inside a loop, no iterator adapter, closure, raw pointer or `unsafe`. The extraction roots are
//! the `word_links_*` wrappers in `proof/extract/links_port.rs`.

use std::ops::Range;

/// The compressed sparse rows of one `(parent, time)` link list.
///
/// `offsets` has `n_parents + 1` entries; parent `p`'s links are `offsets[p]..offsets[p+1]` in
/// `child` and the parallel `time`. `child[i]` is the link's row position in `build`'s input
/// (`0..len`), `time[i]` its time; `offsets[n_parents]` is the total.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Links {
    /// The exclusive prefix sums of the per-parent link counts.
    pub offsets: Vec<u32>,
    /// The row positions, grouped by parent, time-ascending within a parent.
    pub child: Vec<u32>,
    /// The link times, parallel to `child`.
    pub time: Vec<i64>,
}

/// Why [`links_build`](build) refused. Refusal replaces every overflow, the count face's
/// fail-closed convention (`freq.rs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinksError {
    /// `parent.len() != time.len()`.
    LengthMismatch,
    /// A parent id at or above `n_parents`.
    ParentOutOfRange,
    /// More than `u32::MAX` links: an `offsets` or `child` entry cannot hold the total, or
    /// `n_parents + 1` overflows `usize`.
    Overflow,
}

impl Links {
    /// The run of parent `p` in `self.child`/`self.time`, or `0..0` when `p` names no row (a
    /// parent at or above `offsets.len() - 1`, or an empty `offsets` on a hand-built `Links`).
    /// The reads are total: no parent id panics. O(1): two `u32` reads.
    fn row(&self, parent: u32) -> Range<usize> {
        let p = parent as usize;
        let n = self.offsets.len();
        if n == 0 || p >= n - 1 {
            return 0..0;
        }
        self.offsets[p] as usize..self.offsets[p + 1] as usize
    }

    /// Parent `p`'s row length (`offsets[p+1] - offsets[p]`); `0` for a parent at or above
    /// `n_parents`. O(1): two `u32` reads.
    #[must_use]
    pub fn len(&self, parent: u32) -> usize {
        let r = self.row(parent);
        r.end - r.start
    }

    /// The length of the prefix of parent `p`'s row whose time is at or before `anchor`
    /// (`time <= anchor`; an entry exactly at the anchor is visible). `0` for a parent at or
    /// above `n_parents`.
    ///
    /// # Complexity
    /// Time `O(log k_p)` `i64` comparisons, `k_p` the row length: the bisection halves
    /// `hi - lo` every step. Space `O(1)` words.
    #[must_use]
    pub fn visible(&self, parent: u32, anchor: i64) -> usize {
        let r = self.row(parent);
        let mut lo = r.start;
        let mut hi = r.end;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.time[mid] <= anchor {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo - r.start
    }

    /// The positions, relative to the row's start, of parent `p`'s links with `lo < time <= hi`;
    /// `lo` of `None` is all history. An entry exactly at `hi` is inside the window and an entry
    /// exactly at `lo` is outside. `window(p, None, a)` is `0..visible(p, a)` (`L3`). `0..0` for
    /// a parent at or above `n_parents`.
    ///
    /// # Complexity
    /// Time `O(log k_p)` `i64` comparisons — two bisections, the right end via
    /// [`Links::visible`]; space `O(1)` words.
    #[must_use]
    pub fn window(&self, parent: u32, lo: Option<i64>, hi: i64) -> Range<usize> {
        let start = match lo {
            None => 0,
            Some(l) => self.visible(parent, l),
        };
        start..self.visible(parent, hi)
    }
}

/// Builds the compressed sparse rows over `parent[i]`/`time[i]` pairs; child ids are the row
/// positions `0..len`. The offsets are the count fold's object — the exclusive prefix sums of the
/// per-parent counts, `count_offsets`'s `bstart` — computed at parent width; the module doc gives
/// the seam decision (why the fold's bucket-welded steps are mirrored, not called).
///
/// # Errors
/// [`LinksError::LengthMismatch`] when the slices' lengths differ,
/// [`LinksError::ParentOutOfRange`] when a parent id is at or above `n_parents`,
/// [`LinksError::Overflow`] when the admission below fails; refusal changes nothing and never
/// panics.
///
/// # Complexity
/// Time `Θ(n + n_parents)` `u32` adds, compares and writes for the four scan phases (one pass
/// each: the zero fill, the histogram, the exclusive scan, the scatter), plus
/// `Θ(Σ_p k_p²)` `i64` comparisons worst case for the per-row insertion sort — one parent
/// holding every link is `Θ(n²)`; each sort step walks one element left past the strictly-later
/// entries before it. Space `12·n` bytes of output (`child` + `time`), `4·(n_parents + 1)` of
/// `offsets` and `4·n_parents` of scatter cursors; no recursion, no per-link allocation.
pub fn build(parent: &[u32], time: &[i64], n_parents: usize) -> Result<Links, LinksError> {
    if parent.len() != time.len() {
        return Err(LinksError::LengthMismatch);
    }
    // Admission: `offsets` and `child` are `u32`, so the total and every row position must fit
    // `u32::MAX`; below it no later `u32` add can overflow, and `n_parents + 1` entries of
    // `offsets` must index without wrapping.
    if parent.len() > u32::MAX as usize || n_parents == usize::MAX {
        return Err(LinksError::Overflow);
    }
    let n = parent.len();
    // Phase 1 — the per-parent histogram (`count_histogram`'s shape at parent width): zeros
    // first, then `counts[p] += 1` per link with the id bound checked in the same pass. The
    // refusal is carried, not returned from inside the loop (the fragment bars an early exit).
    let mut offsets: Vec<u32> = Vec::with_capacity(n_parents);
    let mut at = 0usize;
    while at < n_parents {
        offsets.push(0u32);
        at += 1;
    }
    let mut ok = true;
    let mut refused: Option<LinksError> = None;
    let mut i = 0usize;
    while ok && i < n {
        let p = parent[i] as usize;
        if p >= n_parents {
            ok = false;
            refused = Some(LinksError::ParentOutOfRange);
        } else {
            match offsets[p].checked_add(1) {
                Some(v) => offsets[p] = v,
                None => {
                    ok = false;
                    refused = Some(LinksError::Overflow);
                }
            }
        }
        i += 1;
    }
    match refused {
        Some(e) => return Err(e),
        None => {}
    }
    // Phase 2 — the checked exclusive prefix sums (`count_offsets`'s shape): `offsets[j]` becomes
    // parent `j`'s first slot and the final push the total. At the admission above no checked add
    // can fail; the checked form keeps the fold's fail-closed shape.
    let mut acc: u32 = 0;
    let mut j = 0usize;
    let mut refused: Option<LinksError> = None;
    while refused.is_none() && j < n_parents {
        let c = offsets[j];
        offsets[j] = acc;
        match acc.checked_add(c) {
            Some(v) => acc = v,
            None => refused = Some(LinksError::Overflow),
        }
        j += 1;
    }
    match refused {
        Some(e) => return Err(e),
        None => {}
    }
    offsets.push(acc);
    // Phase 3 — the scatter (`count_route` phase 2 / `count_slot`'s two-line advance): the row
    // positions go to their parent's slot in input order, so each row starts child-ascending.
    let mut cursor: Vec<u32> = Vec::with_capacity(n_parents);
    let mut j = 0usize;
    while j < n_parents {
        cursor.push(offsets[j]);
        j += 1;
    }
    let mut child: Vec<u32> = Vec::with_capacity(n);
    let mut ordered: Vec<i64> = Vec::with_capacity(n);
    let mut at = 0usize;
    while at < n {
        child.push(0u32);
        ordered.push(0i64);
        at += 1;
    }
    let mut i = 0usize;
    while i < n {
        let p = parent[i] as usize;
        let s = cursor[p] as usize;
        // `i < n <= u32::MAX` (admitted), so the narrowing is exact.
        child[s] = i as u32;
        ordered[s] = time[i];
        // The admission above bounds every cursor by the checked totals, so this add cannot
        // overflow; wrapping is the translatable spelling of the same value (the pinned Aeneas
        // refuses the plain OPanic u32 add here, regen-p1).
        cursor[p] = cursor[p].wrapping_add(1);
        i += 1;
    }
    // Phase 4 — the per-row stable insertion sort: time-ascending rows, and because the
    // comparison is strict, equal times keep the lower child index first (the counting sort's
    // stability, `src/map/table/partition.rs`).
    let mut p = 0usize;
    while p < n_parents {
        let lo = offsets[p] as usize;
        let hi = offsets[p + 1] as usize;
        let mut at = lo + 1;
        while at < hi {
            let tc = ordered[at];
            let cc = child[at];
            let mut j = at;
            while j > lo && ordered[j - 1] > tc {
                ordered[j] = ordered[j - 1];
                child[j] = child[j - 1];
                j -= 1;
            }
            ordered[j] = tc;
            child[j] = cc;
            at += 1;
        }
        p += 1;
    }
    Ok(Links {
        offsets,
        child,
        time: ordered,
    })
}

#[cfg(test)]
mod tests {
    use super::{build, Links, LinksError};

    /// xorshift64*, seeded deterministically; no dependency. The seed is scattered by the golden
    /// multiplier and made odd, so small seeds give distinct nonzero states.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        /// A value in `0..bound`; `bound` of 0 pins to 0.
        fn below(&mut self, bound: u64) -> u64 {
            if bound == 0 {
                0
            } else {
                self.next() % bound
            }
        }
    }

    /// One row read back straight off the built links, or empty for a parent past `n_parents`.
    fn row_of(links: &Links, p: usize, n_parents: usize) -> Vec<(u32, i64)> {
        if p >= n_parents {
            return Vec::new();
        }
        let lo = links.offsets[p] as usize;
        let hi = links.offsets[p + 1] as usize;
        links.child[lo..hi]
            .iter()
            .copied()
            .zip(links.time[lo..hi].iter().copied())
            .collect()
    }

    /// L1–L5 against a naive scan of the same rows, over every anchor given.
    fn check_laws(
        links: &Links,
        parents: &[u32],
        times: &[i64],
        n_parents: usize,
        anchors: &[i64],
    ) {
        // L5: the layout, every link kept, each row ordered, child the row positions.
        assert_eq!(
            links.offsets.len(),
            n_parents + 1,
            "offsets is n_parents + 1 entries"
        );
        assert_eq!(links.child.len(), times.len(), "child holds every position");
        assert_eq!(links.time.len(), times.len(), "time holds every link");
        let mut input: Vec<(u32, i64)> =
            parents.iter().copied().zip(times.iter().copied()).collect();
        input.sort_unstable();
        let mut built: Vec<(u32, i64)> = Vec::new();
        let mut positions: Vec<u32> = Vec::new();
        for p in 0..n_parents {
            let row = row_of(links, p, n_parents);
            let mut prev_time: Option<i64> = None;
            for (child, t) in &row {
                match prev_time {
                    Some(prev) => {
                        assert!(prev <= *t, "L5: parent {p}'s row not time-ascending");
                    }
                    None => {}
                }
                prev_time = Some(*t);
                positions.push(*child);
            }
            for pair in row.windows(2) {
                if pair[0].1 == pair[1].1 {
                    assert!(
                        pair[0].0 < pair[1].0,
                        "L5: equal times out of child order in parent {p}'s row"
                    );
                }
            }
            for (_, t) in &row {
                built.push((p as u32, *t));
            }
        }
        built.sort_unstable();
        assert_eq!(built, input, "L5: links lost, duplicated or re-timed");
        positions.sort_unstable();
        assert_eq!(
            positions,
            (0..times.len() as u32).collect::<Vec<u32>>(),
            "L5: child is the row positions 0..len"
        );

        // L1/L2/L3/L4 per anchor, against a naive scan.
        let mut prev_visible = vec![0usize; n_parents];
        for (ai, &a) in anchors.iter().enumerate() {
            for p in 0..n_parents {
                let row = row_of(links, p, n_parents);
                let naive_v = row.iter().take_while(|(_, t)| *t <= a).count();
                let v = links.visible(p as u32, a);
                assert_eq!(v, naive_v, "L1: visible(p, {a}) off the naive scan");
                for i in 0..v {
                    assert!(row[i].1 <= a, "L1: visible entry {i} past anchor {a}");
                }
                if v < row.len() {
                    assert!(
                        row[v].1 > a,
                        "L1: the entry after the visible prefix is not later"
                    );
                }
                assert!(v >= prev_visible[p], "L2: visible regressed at anchor {a}");
                prev_visible[p] = v;
                assert_eq!(
                    links.window(p as u32, None, a),
                    0..v,
                    "L3: window(p, None, {a}) is not 0..visible"
                );
                if ai > 0 {
                    let prev = anchors[ai - 1];
                    let naive: Vec<usize> = row
                        .iter()
                        .enumerate()
                        .filter(|(_, (_, t))| *t > prev && *t <= a)
                        .map(|(i, _)| i)
                        .collect();
                    assert_eq!(
                        links
                            .window(p as u32, Some(prev), a)
                            .collect::<Vec<usize>>(),
                        naive,
                        "L3/L4: window(p, {prev}, {a}) off the naive scan"
                    );
                }
                for (pos, (_, t)) in row.iter().enumerate() {
                    if *t == a {
                        if let Some(below) = a.checked_sub(1) {
                            assert!(
                                links.window(p as u32, Some(below), a).contains(&pos),
                                "L4: {a} outside window(p, below, {a})"
                            );
                        }
                        if let Some(above) = a.checked_add(1) {
                            assert!(
                                !links.window(p as u32, Some(a), above).contains(&pos),
                                "L4: {a} inside window(p, {a}, above)"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The anchors a law sweep needs: every distinct time, one below the least, one above the
    /// greatest, both extremes.
    fn anchors_of(times: &[i64]) -> Vec<i64> {
        let mut anchors: Vec<i64> = times.iter().copied().collect();
        match anchors.iter().copied().min() {
            Some(m) => {
                if let Some(below) = m.checked_sub(1) {
                    anchors.push(below);
                }
            }
            None => {}
        }
        match anchors.iter().copied().max() {
            Some(m) => {
                if let Some(above) = m.checked_add(1) {
                    anchors.push(above);
                }
            }
            None => {}
        }
        anchors.push(i64::MIN);
        anchors.push(i64::MAX);
        anchors.sort_unstable();
        anchors.dedup();
        anchors
    }

    #[test]
    fn laws_hold_on_seeded_inputs() {
        for seed in 0..32u64 {
            let mut rng = Rng::new(seed);
            let n = rng.below(48) as usize;
            let n_parents = 1usize + rng.below(7) as usize;
            let mut parents: Vec<u32> = Vec::with_capacity(n);
            let mut times: Vec<i64> = Vec::with_capacity(n);
            for _ in 0..n {
                parents.push(rng.below(n_parents as u64) as u32);
                times.push(rng.below(8) as i64 - 3);
            }
            let links = build(&parents, &times, n_parents).expect("seeded input in range");
            check_laws(&links, &parents, &times, n_parents, &anchors_of(&times));
        }
    }

    #[test]
    fn empty_input_builds_empty_rows() {
        let links = build(&[], &[], 0).expect("empty input");
        assert_eq!(links.offsets, vec![0]);
        let links = build(&[], &[], 3).expect("empty input");
        assert_eq!(links.offsets, vec![0, 0, 0, 0]);
        for p in [0u32, 1, 7] {
            assert_eq!(links.len(p), 0);
            assert_eq!(links.visible(p, 5), 0);
            assert_eq!(links.window(p, None, 5), 0..0);
            assert_eq!(links.window(p, Some(5), 9), 0..0);
        }
    }

    #[test]
    fn a_parent_with_no_links_reads_empty() {
        let links = build(&[0, 2, 0], &[10, 11, 9], 3).expect("in range");
        assert_eq!(links.offsets, vec![0, 2, 2, 3]);
        assert_eq!(links.len(1), 0);
        assert_eq!(links.visible(1, 100), 0);
        assert_eq!(links.window(1, None, 100), 0..0);
        // Parent 0's row is time-ascending: 9 (child 2) before 10 (child 0).
        assert_eq!(&links.time[0..2], &[9, 10]);
        assert_eq!(&links.child[0..2], &[2, 0]);
        assert_eq!(links.len(0), 2);
    }

    #[test]
    fn every_link_after_the_anchor_is_invisible() {
        let links = build(&[0, 0, 0], &[5, 6, 7], 1).expect("in range");
        assert_eq!(links.visible(0, 4), 0);
        assert_eq!(links.window(0, None, 4), 0..0);
        // The entry after the empty visible prefix is the row's first, later than the anchor.
        assert_eq!(links.visible(0, 5), 1);
        // Row-relative positions: the t=6 entry is row position 1, so window(5, 6] is 1..2.
        assert_eq!(links.window(0, Some(5), 6), 1..2);
    }

    #[test]
    fn links_tied_at_the_anchor_are_all_visible_in_child_order() {
        let parents: Vec<u32> = (0..16u32).map(|i| i % 4).collect();
        let times: Vec<i64> = vec![100; 16];
        let links = build(&parents, &times, 4).expect("in range");
        for p in 0..4u32 {
            assert_eq!(links.visible(p, 100), 4);
            assert_eq!(links.window(p, None, 100), 0..4);
            assert_eq!(links.window(p, Some(99), 100), 0..4);
            // Both windows are empty at the row's end: every link has t=100, so the prefix
            // past `lo` starts at 4 and nothing satisfies 100 < t.
            assert_eq!(links.window(p, Some(100), 100), 4..4);
            assert_eq!(links.window(p, Some(100), 1_000), 4..4);
            let lo = links.offsets[p as usize] as usize;
            let row: Vec<u32> = links.child[lo..lo + 4].to_vec();
            let want: Vec<u32> = (p..16).step_by(4).collect();
            assert_eq!(row, want, "the tie keeps the lower child index first");
        }
    }

    #[test]
    fn one_parent_holds_every_link() {
        let mut rng = Rng::new(7);
        let n = 50usize;
        let mut times: Vec<i64> = Vec::with_capacity(n);
        for _ in 0..n {
            times.push(rng.below(9) as i64 - 4);
        }
        let parents = vec![0u32; n];
        let links = build(&parents, &times, 1).expect("in range");
        assert_eq!(links.offsets, vec![0, n as u32]);
        check_laws(&links, &parents, &times, 1, &anchors_of(&times));
    }

    #[test]
    fn n_parents_past_the_greatest_id_read_empty() {
        let links = build(&[1, 1, 0], &[3, 2, 1], 10).expect("in range");
        assert_eq!(links.offsets.len(), 11);
        assert_eq!(links.offsets[10], 3);
        for p in [2u32, 9] {
            assert_eq!(links.len(p), 0);
            assert_eq!(links.visible(p, i64::MAX), 0);
            assert_eq!(links.window(p, None, i64::MAX), 0..0);
        }
    }

    #[test]
    fn mismatched_lengths_refuse() {
        assert_eq!(build(&[0], &[], 1), Err(LinksError::LengthMismatch));
        assert_eq!(build(&[0, 1], &[1], 2), Err(LinksError::LengthMismatch));
    }

    #[test]
    fn an_out_of_range_parent_id_refuses() {
        assert_eq!(build(&[1], &[5], 1), Err(LinksError::ParentOutOfRange));
        assert_eq!(
            build(&[0, 2, 1], &[1, 2, 3], 2),
            Err(LinksError::ParentOutOfRange)
        );
        assert_eq!(build(&[0], &[1], 0), Err(LinksError::ParentOutOfRange));
    }

    #[test]
    fn extreme_times_sort_and_cut() {
        let links = build(
            &[0, 0, 0, 0, 0],
            &[i64::MIN, i64::MAX, 0, i64::MIN, i64::MAX],
            1,
        )
        .expect("in range");
        assert_eq!(
            &links.time[0..5],
            &[i64::MIN, i64::MIN, 0, i64::MAX, i64::MAX]
        );
        assert_eq!(links.visible(0, i64::MIN), 2);
        assert_eq!(links.visible(0, i64::MAX), 5);
        assert_eq!(links.window(0, None, i64::MIN), 0..2);
        assert_eq!(links.window(0, Some(i64::MIN), i64::MAX), 2..5);
        assert_eq!(links.window(0, Some(i64::MIN), i64::MIN), 2..2);
        assert_eq!(links.window(0, Some(0), i64::MAX - 1), 3..3);
    }
}
