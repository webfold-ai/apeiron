//! Dense floating-point symmetric rank-k updates for streaming regression.
//! Each coefficient sees rows in input order, without reassociation or FMA.
//! This is independent of Nous's bounded Q32.32 weighted solve.

const LANES: usize = 8;
type Block = [f64; LANES];
type Tile = [Block; LANES];

#[inline]
fn update(a: &[Block], b: &[Block], tile: &mut Tile) {
    for (x, y) in a.iter().zip(b) {
        for (row, xi) in tile.iter_mut().zip(x) {
            for (sum, yj) in row.iter_mut().zip(y) {
                *sum += xi * yj;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn wide(a: &[Block], b: &[Block], tile: &mut Tile) {
    use std::arch::x86_64::{__m512d, _mm512_add_pd, _mm512_mul_pd, _mm512_set1_pd};
    // SAFETY: equal-sized arrays of eight binary64 lanes, copied by value.
    let mut acc: [__m512d; LANES] = unsafe { std::mem::transmute(*tile) };
    for (x, y) in a.iter().zip(b) {
        // SAFETY: Block has exactly eight f64 lanes. No alignment assumption.
        let v: __m512d = unsafe { std::mem::transmute(*y) };
        for (row, &xi) in acc.iter_mut().zip(x) {
            *row = _mm512_add_pd(*row, _mm512_mul_pd(_mm512_set1_pd(xi), v));
        }
    }
    // SAFETY: inverse of the initial by-value conversion.
    *tile = unsafe { std::mem::transmute::<[__m512d; LANES], Tile>(acc) };
}

/// Add `XᵀX` to the upper triangle of a row-major square matrix, retaining its lower half.
/// Returns false without mutation on bad shapes, non-finite input or zero workers.
/// A caller combining several batches can reuse the output. Workers own disjoint
/// groups of output rows. At most 64 workers and 512 packed input rows per panel.
#[must_use]
#[allow(
    clippy::many_single_char_names,
    reason = "row and column subscripts follow the SYRK formula"
)]
pub fn add_upper(x: &[f64], d: usize, out: &mut [f64], workers: usize) -> bool {
    if d == 0
        || workers == 0
        || d.checked_mul(d) != Some(out.len())
        || !x.len().is_multiple_of(d)
        || !x.iter().all(|v| v.is_finite())
    {
        return false;
    }
    if x.is_empty() {
        return true;
    }
    let blocks = d.div_ceil(LANES);
    let threads = workers.min(64).min(blocks);
    let mut packed = vec![[0.; LANES]; blocks * (x.len() / d).min(512)];
    for panel in x.chunks(512 * d) {
        let n = panel.len() / d;
        for (r, row) in panel.chunks_exact(d).enumerate() {
            for (i, chunk) in row.chunks(LANES).enumerate() {
                packed[i * n + r][..chunk.len()].copy_from_slice(chunk);
            }
        }
        let process = |start: usize, part: &mut [f64]| {
            for (offset, rows) in part.chunks_mut(LANES * d).enumerate() {
                let i = start + offset;
                let a = &packed[i * n..(i + 1) * n];
                for j in i..blocks {
                    let b = &packed[j * n..(j + 1) * n];
                    let lo = j * LANES;
                    let hi = (lo + LANES).min(d);
                    let mut tile = [[0.; LANES]; LANES];
                    for (dst, row) in tile.iter_mut().zip(rows.chunks_exact(d)) {
                        dst[..hi - lo].copy_from_slice(&row[lo..hi]);
                    }
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx512f") {
                        // SAFETY: runtime feature check dominates this call.
                        unsafe { wide(a, b, &mut tile) }
                    } else {
                        update(a, b, &mut tile);
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    update(a, b, &mut tile);
                    for (k, (src, row)) in tile.iter().zip(rows.chunks_exact_mut(d)).enumerate() {
                        let skip = if i == j { k } else { 0 };
                        row[lo + skip..hi].copy_from_slice(&src[skip..hi - lo]);
                    }
                }
            }
        };
        if threads == 1 {
            process(0, out);
        } else {
            std::thread::scope(|scope| {
                let mut rest = &mut *out;
                let mut start = 0;
                for slot in 1..threads {
                    let mut end = start;
                    while end < blocks
                        && end * (2 * blocks + 1 - end) * threads < slot * blocks * (blocks + 1)
                    {
                        end += 1;
                    }
                    if end == start {
                        continue;
                    }
                    let (part, next) =
                        rest.split_at_mut((end * LANES).min(d) * d - start * LANES * d);
                    scope.spawn(move || process(start, part));
                    start = end;
                    rest = next;
                }
                process(start, rest);
            });
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn upper_matches_row_order() {
        for d in [1, 7, 8, 9, 17, 35, 64, 79] {
            let x: Vec<_> = (0..517 * d)
                .map(|i| ((i * 17 % 67) as f64 - 31.) / 29.)
                .collect();
            let mut expected = vec![0.3; d * d];
            for row in x.chunks_exact(d) {
                for i in 0..d {
                    for j in i..d {
                        expected[i * d + j] += row[i] * row[j];
                    }
                }
            }
            for threads in [1, 3, 11] {
                let mut out = vec![0.3; d * d];
                assert!(add_upper(&x, d, &mut out, threads));
                assert_eq!(out, expected);
            }
        }
    }
    #[test]
    fn atomic_refusal() {
        for (x, d, t) in [
            (&[f64::NAN, 1.][..], 2, 1),
            (&[1.], 2, 1),
            (&[], 0, 1),
            (&[], 2, 0),
            (&[], usize::MAX, 1),
        ] {
            let mut out = [3.; 4];
            assert!(!add_upper(x, d, &mut out, t));
            assert_eq!(out, [3.; 4]);
        }
    }
}
