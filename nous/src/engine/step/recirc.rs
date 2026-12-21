//! The opt-in Recirculation dial: the residual-stream mixture of one source layer into an earlier
//! destination layer, and the L2 renormalisation the source takes first.
//!
//! The dial is **off by default** (`EngineConfig::recirculation == None`) and is activation-only:
//! it reads the residual stream after layer `s`, rescales it to the L2 norm of the destination
//! residual at layer `d`, mixes it with coefficient `alpha`, and re-runs layers `d..n_layer`. No
//! weight is changed and no new tensor is read: the second pass calls the same layer function on
//! the same resident weights.
//!
//! The law is arXiv 2608.17981v3 Eqs. 1-2 (p. 4) with `beta = 1`:
//! `z' = alpha * f(z_s | z_d) + z_d`, `f(z | d) = (‖z_d‖ / ‖z‖) z`.

use super::StepError;
use crate::numeric::fixed_rsqrt::isqrt;

/// The Q32.32 unit.
const ONE: i64 = 1 << 32;

/// The Recirculation dial's settings: the mixture coefficient and the source/destination layers.
///
/// `alpha` is Q32.32 (`0.09` is `0.09 * 2^32`). `source` must be greater than `dest`; both are
/// trunk layer indices. The dial runs one additional iteration (the paper's only measured form,
/// p. 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Recirculation {
    /// The mixture coefficient in Q32.32. `0` runs the two-pass path with no mixture (the
    /// identity test); `1.0` is the full source.
    pub alpha: i64,
    /// The source layer `s`: the residual after this block is the one that recirculates.
    pub source: usize,
    /// The destination layer `d`: the residual before this block receives the mixture and the
    /// stack from here is re-run.
    pub dest: usize,
    /// The blockwise width `K` for prefill/scoring: the number of consecutive tokens whose first
    /// pass runs in one batched pass before their recirculated second pass runs. `1` is the exact
    /// reference form (one token per pass, bit-identical to the paper's Eq. 1-2); `K > 1` is the
    /// paper's blockwise form (limitations, p. 17), which processes a set of `K` tokens in
    /// parallel and then recirculates them. Within a block a token's first pass reads an earlier
    /// same-block token's first-pass rows at layers `dest..=source` rather than its final rows, so
    /// `K > 1` is an approximation and its divergence from `K = 1` is measured, not assumed.
    pub block: usize,
}

impl Recirculation {
    /// Validate and build the dial.
    ///
    /// # Errors
    ///
    /// Returns a message when `dest >= source` or `alpha` is outside `[0, ONE]`.
    pub fn new(alpha: i64, source: usize, dest: usize) -> Result<Self, String> {
        if dest >= source {
            return Err(format!(
                "recirculation: dest {dest} must be below source {source}"
            ));
        }
        if !(0..=ONE).contains(&alpha) {
            return Err(format!(
                "recirculation: alpha {alpha} is outside [0, 1] Q32.32"
            ));
        }
        Ok(Self {
            alpha,
            source,
            dest,
            block: 1,
        })
    }

    /// Set the blockwise width `K` (see [`Recirculation::block`]); `new` starts at `K = 1`, the
    /// exact reference form.
    ///
    /// # Errors
    ///
    /// Returns a message when `block` is zero.
    pub fn with_block(mut self, block: usize) -> Result<Self, String> {
        if block == 0 {
            return Err(String::from("recirculation: block 0 is not a width"));
        }
        self.block = block;
        Ok(self)
    }

    /// Parse `alpha,source,dest[,block]`, e.g. `0.09,15,8` or `0.09,15,8,32`.
    ///
    /// `alpha` is a decimal with at most nine fractional digits, rounded once to Q32.32. A missing
    /// `block` is `1`, the exact reference form.
    ///
    /// # Errors
    ///
    /// Returns a message for a missing or malformed field, an extra field, or a pair
    /// [`Recirculation::new`] refuses.
    pub fn from_spec(spec: &str) -> Result<Self, String> {
        let mut it = spec.split(',');
        let a = it
            .next()
            .ok_or_else(|| String::from("recirculation: empty spec"))?;
        let s = it
            .next()
            .ok_or_else(|| String::from("recirculation: spec is alpha,source,dest"))?;
        let d = it
            .next()
            .ok_or_else(|| String::from("recirculation: spec is alpha,source,dest"))?;
        let block = it.next();
        if it.next().is_some() {
            return Err(String::from(
                "recirculation: spec is alpha,source,dest[,block]",
            ));
        }
        let alpha = parse_alpha(a)?;
        let source = s
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("recirculation: source {s:?} is not a layer index"))?;
        let dest = d
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("recirculation: dest {d:?} is not a layer index"))?;
        let dial = Self::new(alpha, source, dest)?;
        match block {
            Some(b) => {
                let b = b
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("recirculation: block {b:?} is not a width"))?;
                dial.with_block(b)
            }
            None => Ok(dial),
        }
    }

    /// The dial is on: a caller asked for it, whatever the coefficient.
    #[must_use]
    pub fn is_on(&self) -> bool {
        true
    }
}

/// Parse a non-negative decimal (`0.09`) into the Q32.32 `alpha`, rounded to nearest, at most
/// nine fractional digits.
///
/// # Errors
///
/// Returns a message for a malformed decimal or one that leaves Q32.32.
pub fn alpha_from_decimal(text: &str) -> Result<i64, String> {
    parse_alpha(text)
}

/// Parse a non-negative decimal into Q32.32, rounded to nearest, at most nine fractional digits.
fn parse_alpha(text: &str) -> Result<i64, String> {
    let t = text.trim();
    let (whole, frac) = match t.split_once('.') {
        Some((w, f)) => (w, f),
        None => (t, ""),
    };
    if whole.is_empty() && frac.is_empty() {
        return Err(format!("recirculation: alpha {text:?} is empty"));
    }
    if !whole.chars().all(|c| c.is_ascii_digit()) || !frac.chars().all(|c| c.is_ascii_digit()) {
        return Err(format!("recirculation: alpha {text:?} is not a decimal"));
    }
    if frac.len() > 9 {
        return Err(format!(
            "recirculation: alpha {text:?} has more than nine fractional digits"
        ));
    }
    let w: i128 = if whole.is_empty() {
        0
    } else {
        whole
            .parse()
            .map_err(|_| format!("recirculation: alpha {text:?} is out of range"))?
    };
    let f: i128 = if frac.is_empty() {
        0
    } else {
        frac.parse()
            .map_err(|_| format!("recirculation: alpha {text:?} is out of range"))?
    };
    let den: i128 = 10_i128
        .checked_pow(u32::try_from(frac.len()).map_err(|_| String::from("too long"))?)
        .ok_or_else(|| String::from("recirculation: alpha scale overflows"))?;
    // round-to-nearest of (w + f/den) * ONE, ties upward.
    let num = w
        .checked_mul(den)
        .and_then(|x| x.checked_add(f))
        .and_then(|x| x.checked_mul(i128::from(ONE)))
        .ok_or_else(|| String::from("recirculation: alpha overflows"))?;
    let q = (num + den / 2) / den;
    i64::try_from(q).map_err(|_| String::from("recirculation: alpha overflows Q32.32"))
}

/// `round(a * b / 2^32)` in i128, `None` when the rounded value leaves `i64`.
fn mul_q32(a: i64, b: i64) -> Option<i64> {
    let v = i128::from(a) * i128::from(b);
    let r = (v + (1_i128 << 31)) >> 32;
    i64::try_from(r).ok()
}

/// The checked sum of squares of a Q32.32 vector, as an `i128` Q64.32 value.
fn norm_sq(x: &[i64]) -> Result<i128, StepError> {
    let mut acc: i128 = 0;
    let mut i = 0usize;
    while i < x.len() {
        let v = i128::from(x[i]);
        let sq = v.checked_mul(v).ok_or(StepError::Overflow)?;
        acc = acc.checked_add(sq).ok_or(StepError::Overflow)?;
        i += 1;
    }
    Ok(acc)
}

/// The paper's Eq. 1-2 with `beta = 1`: `dest + alpha * (‖dest‖ / ‖source‖) * source`, every
/// product and sum checked, each Q32.32 product rounded once (ties upward).
///
/// `f` is evaluated as an integer ratio: `ratio = isqrt((‖dest‖² >> 32) << 32 / (‖source‖² >> 32))`,
/// the Q32.32 square root of the squared-norm ratio. The floor of `isqrt` is the only rounding
/// besides the two Q32.32 products. A zero source (or a source norm below one Q32.32 unit) makes
/// `f = 0`, returning the destination; a zero destination returns the destination.
///
/// # Errors
///
/// [`StepError::BadConfig`] for unequal lengths, and [`StepError::Overflow`] when a norm, ratio or
/// mixed component leaves its range.
pub(crate) fn mix_l2(dest: &[i64], source: &[i64], alpha: i64) -> Result<Vec<i64>, StepError> {
    if dest.len() != source.len() {
        return Err(StepError::BadConfig(format!(
            "recirculation: destination width {} and source width {}",
            dest.len(),
            source.len()
        )));
    }
    if alpha == 0 {
        return Ok(dest.to_vec());
    }
    let norm_dest_sq = norm_sq(dest)?;
    let norm_source_sq = norm_sq(source)?;
    // The Q32.32 view of each squared norm; below one unit is treated as zero.
    let dest_sq_q32 = norm_dest_sq >> 32;
    let source_sq_q32 = norm_source_sq >> 32;
    if dest_sq_q32 <= 0 || source_sq_q32 <= 0 {
        return Ok(dest.to_vec());
    }
    if dest_sq_q32 > i128::from(i64::MAX) || source_sq_q32 > i128::from(i64::MAX) {
        return Err(StepError::Overflow);
    }
    let ratio_sq_q32 = dest_sq_q32
        .checked_shl(32)
        .ok_or(StepError::Overflow)?
        .checked_div(source_sq_q32)
        .ok_or(StepError::Overflow)?;
    if ratio_sq_q32 <= 0 {
        return Ok(dest.to_vec());
    }
    // `ratio_sq_q32` is `ratio^2 * 2^32`; the Q32.32 root needs `(ratio * 2^32)^2 = q * 2^32`.
    if ratio_sq_q32 > (i128::MAX >> 32) {
        return Err(StepError::Overflow);
    }
    let scaled = ratio_sq_q32 << 32;
    let root = isqrt(scaled);
    let ratio = i64::try_from(root).map_err(|_| StepError::Overflow)?;
    let gain = mul_q32(alpha, ratio).ok_or(StepError::Overflow)?;
    let mut out = Vec::with_capacity(dest.len());
    let mut at = 0usize;
    while at < dest.len() {
        let mixed = mul_q32(gain, source[at]).ok_or(StepError::Overflow)?;
        let sum = dest[at].checked_add(mixed).ok_or(StepError::Overflow)?;
        out.push(sum);
        at += 1;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{mix_l2, parse_alpha, Recirculation, ONE};
    use crate::engine::StepError;

    #[test]
    fn alpha_parses_to_q32() {
        assert_eq!(parse_alpha("0.09"), Ok(386_547_057));
        assert_eq!(parse_alpha("0"), Ok(0));
        assert_eq!(parse_alpha("1"), Ok(ONE));
        assert_eq!(parse_alpha(".5"), Ok(ONE / 2));
        assert_eq!(parse_alpha("0.000000001"), Ok(4)); // 2^-32 rounded to 4 units? 4.29 -> 4
        assert_eq!(parse_alpha("2"), Ok(2 * ONE));
        assert!(Recirculation::from_spec("2,1,0").is_err());
        assert!(parse_alpha("x").is_err());
        assert!(parse_alpha("0.1234567890").is_err());
    }

    #[test]
    fn the_spec_is_alpha_source_dest() {
        assert_eq!(
            Recirculation::from_spec("0.09,15,8"),
            Ok(Recirculation {
                alpha: 386_547_057,
                source: 15,
                dest: 8,
                block: 1,
            })
        );
        assert!(Recirculation::from_spec("0.09,8,15").is_err());
        assert!(Recirculation::from_spec("0.09,15").is_err());
        // The optional blockwise width: a fourth field, and only a fourth.
        assert_eq!(
            Recirculation::from_spec("0.09,15,8,32"),
            Ok(Recirculation {
                alpha: 386_547_057,
                source: 15,
                dest: 8,
                block: 32,
            })
        );
        assert!(Recirculation::from_spec("0.09,15,8,0").is_err());
        assert!(Recirculation::from_spec("0.09,15,8,x").is_err());
        assert!(Recirculation::from_spec("0.09,15,8,1,1").is_err());
    }

    #[test]
    fn the_mixture_renormalises_the_source_to_the_destination_norm() {
        // dest = (3, 4), norm 5; source = (0, 10), norm 10 -> f = (0, 5); alpha = 0.5
        // -> (3, 4) + (0, 2.5) = (3, 6.5).
        let dest = [3 * ONE, 4 * ONE];
        let source = [0, 10 * ONE];
        let out = mix_l2(&dest, &source, ONE / 2).expect("mix");
        assert_eq!(out, vec![3 * ONE, 13 * ONE / 2]);
    }

    #[test]
    fn alpha_zero_is_the_destination() {
        let dest = [7 * ONE, -2 * ONE, ONE / 3];
        let source = [ONE, 2 * ONE, -5 * ONE];
        assert_eq!(mix_l2(&dest, &source, 0), Ok(dest.to_vec()));
    }

    #[test]
    fn a_zero_source_leaves_the_destination() {
        let dest = [7 * ONE, -2 * ONE];
        let source = [0, 0];
        assert_eq!(mix_l2(&dest, &source, ONE), Ok(dest.to_vec()));
    }

    #[test]
    fn the_ratio_is_scale_invariant_in_the_source_up_to_one_rounding() {
        // The ratio is formed from the truncated Q32.32 squared norms, so a doubled source
        // differs by at most a few Q32.32 units (2^-32 relative), not bit for bit.
        let dest = [3 * ONE, 4 * ONE];
        let source = [ONE, 2 * ONE];
        let doubled = [2 * ONE, 4 * ONE];
        let a = mix_l2(&dest, &source, ONE / 4).expect("mix");
        let b = mix_l2(&dest, &doubled, ONE / 4).expect("mix doubled");
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 4, "{x} vs {y}");
        }
    }

    #[test]
    fn the_mixture_refuses_a_width_mismatch() {
        assert!(matches!(
            mix_l2(&[ONE], &[ONE, ONE], ONE),
            Err(StepError::BadConfig(_))
        ));
    }
}
