//! Row-major speech projections. A tile reuses each loaded weight across eight frames.
/// Number of input frames per full tile.
pub const LANES: usize = 8;

/// Compute unsigned weight by signed activation dot products, with a 128 weight zero point.
/// Output is frame-major. No padding is required. Invalid dimensions return false before writes.
pub fn project(w: &[u8], k: usize, x: &[&[i8]], out: &mut [i32]) -> bool {
    if k == 0
        || k > 65536
        || w.len() % k != 0
        || x.len() > LANES
        || x.iter().any(|a| a.len() != k)
        || (w.len() / k).checked_mul(x.len()) != Some(out.len())
    {
        return false;
    }
    let n = w.len() / k;
    if n == 0 || x.is_empty() {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if x.len() == LANES
        && k % 64 == 0
        && std::is_x86_feature_detected!("avx512vnni")
        && std::is_x86_feature_detected!("avx512f")
    {
        // SAFETY: runtime feature checks above. Every weight and activation row contains k bytes, a multiple of 64.
        unsafe { tile(w, k, x, out) };
        return true;
    }
    for (a, y) in x.iter().zip(out.chunks_exact_mut(n)) {
        for (b, o) in w.chunks_exact(k).zip(y) {
            *o = b
                .iter()
                .zip(a.iter())
                .map(|(&u, &v)| (i32::from(u) - 128) * i32::from(v))
                .sum()
        }
    }
    true
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512f")]
unsafe fn tile(w: &[u8], k: usize, x: &[&[i8]], out: &mut [i32]) {
    use std::arch::x86_64::*;
    let n = w.len() / k;
    let correction: [i32; LANES] =
        std::array::from_fn(|j| 128 * x[j].iter().map(|&v| i32::from(v)).sum::<i32>());
    for (o, b) in w.chunks_exact(k).enumerate() {
        let mut sums = [_mm512_setzero_si512(); LANES];
        for p in (0..k).step_by(64) {
            // SAFETY: p + 64 <= k for every unaligned load, including the last iteration.
            unsafe {
                let weights = _mm512_loadu_si512(b.as_ptr().add(p).cast());
                for j in 0..LANES {
                    sums[j] = _mm512_dpbusd_epi32(
                        sums[j],
                        weights,
                        _mm512_loadu_si512(x[j].as_ptr().add(p).cast()),
                    );
                }
            }
        }
        for j in 0..LANES {
            out[j * n + o] = _mm512_reduce_add_epi32(sums[j]) - correction[j];
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parity() {
        for k in [1, 63, 64, 65, 256, 512, 2048, 65536] {
            let w: Vec<_> = (0..k * 5).map(|i| (i * 71 + 3) as u8).collect();
            let a: Vec<_> = (0..k * 8).map(|i| (i * 13 + i / k) as i8).collect();
            for m in 0..=8 {
                let x: Vec<_> = a.chunks(k).take(m).collect();
                let mut y = vec![0; m * 5];
                assert!(project(&w, k, &x, &mut y));
                for (i, act) in x.iter().enumerate() {
                    for (j, row) in w.chunks(k).enumerate() {
                        let sum: i64 = row
                            .iter()
                            .zip(act.iter())
                            .map(|(&u, &v)| (i64::from(u) - 128) * i64::from(v))
                            .sum();
                        assert_eq!(i64::from(y[i * 5 + j]), sum);
                    }
                }
            }
        }
    }
    #[test]
    fn rejects() {
        let mut y = [42];
        assert!(!project(&[1], 0, &[], &mut y));
        assert!(!project(&[1], 1, &[&[]], &mut y));
        assert_eq!(y, [42]);
    }
}
