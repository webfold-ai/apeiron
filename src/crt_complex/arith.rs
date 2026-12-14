//! Exact modular projection, branchless `Z[i]` split/recombination, IEEE-754 truncation-modulo,
//! and grouped multi-limb CRT reconstruction.

use super::moduli::{CrtPlan, Modulus2M, U192};

/// Symmetric remainder of `x` modulo `p` (`2 <= p <= 256`), returning a value in
/// `[-(p/2), (p-1)/2]` for odd `p`, or `[-128, 127]` for `p = 256`.
///
/// # Complexity
///
/// `O(1)` integer operations.
#[inline]
#[must_use]
pub fn sym_mod_i32(x: i32, p: i32) -> i8 {
    let mut r = x % p;
    let half = p >> 1;
    if r > half {
        r -= p;
    } else if r < -half || (p % 2 == 0 && r == half) {
        if p % 2 == 0 && r == half {
            r -= p;
        } else if r < -half {
            r += p;
        }
    }
    r as i8
}

/// Symmetric remainder of `x` modulo odd `p` (`3 <= p <= 255`), returning a value in
/// `[-(p-1)/2, (p-1)/2]`.
///
/// # Complexity
///
/// `O(1)` integer operations.
#[inline]
#[must_use]
pub fn sym_mod_odd_i32(x: i32, p: i32) -> i8 {
    let mut r = x % p;
    let half = p >> 1;
    if r > half {
        r -= p;
    } else if r < -half {
        r += p;
    }
    r as i8
}

/// Symmetric remainder of `x` modulo `p` (`2 <= p <= 256`) from `i64`.
///
/// # Complexity
///
/// `O(1)` integer operations.
#[inline]
#[must_use]
pub fn sym_mod_i64(x: i64, p: i32) -> i8 {
    let p64 = i64::from(p);
    let mut r = x % p64;
    let half = p64 >> 1;
    if r > half || (p % 2 == 0 && r == half) {
        r -= p64;
    } else if r < -half {
        r += p64;
    }
    r as i8
}

/// Positive remainder of `2^exp mod p` via binary exponentiation.
///
/// # Preconditions
///
/// Requires `1 <= p <= 65_536` (`p <= 2^16`) so the intermediate products `acc * base` and
/// `base * base` (each at most `(p - 1)^2`) cannot overflow `u32`.
///
/// # Complexity
///
/// `O(log(exp))` multiplications (at most ~11 steps for any IEEE-754 exponent).
#[inline]
#[must_use]
pub fn pow2_mod_u32(mut exp: u32, p: u32) -> u32 {
    let mut base = 2u32 % p;
    let mut acc = 1u32 % p;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = (acc * base) % p;
        }
        base = (base * base) % p;
        exp >>= 1;
    }
    acc
}

/// Computes `sym_mod(trunc(x * 2^sft), p)` exactly across the entire finite IEEE-754 `f64` domain
/// without intermediate overflow, underflow, or `i64` saturation.
///
/// Extracts `(sign, mantissa_53, exp)` from `x.to_bits()`, forms `k = exp - 52 + sft`, and
/// evaluates `(mantissa >> (-k)) mod p` for `k <= 0` or `(mantissa * 2^k) mod p` for `k > 0`.
/// Returns `0` for `x == 0.0` or any non-finite input (`NaN`, `±∞`) in all builds (callers
/// validate finiteness at API entry).
///
/// # Complexity
///
/// `O(1)` bit manipulation + `O(log(|sft|))` modular squaring.
#[inline]
#[must_use]
pub fn trunc_scale_f64_mod(x: f64, sft: i32, p: u16) -> i8 {
    if x == 0.0 || !x.is_finite() {
        return 0;
    }
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mant, exp) = if exp_bits == 0 {
        // Subnormal: value = (-1)^s * frac * 2^-1074
        (frac, -1074 + 52)
    } else {
        ((1u64 << 52) | frac, exp_bits - 1023)
    };
    let k = exp - 52 + sft;
    let p32 = u32::from(p);
    let mag_mod: u32 = if k < 0 {
        let rshift = (-k) as u32;
        if rshift >= 54 {
            return 0;
        }
        ((mant >> rshift) % u64::from(p32)) as u32
    } else if k == 0 {
        (mant % u64::from(p32)) as u32
    } else {
        let m_mod = (mant % u64::from(p32)) as u32;
        let pow = pow2_mod_u32(k as u32, p32);
        (m_mod * pow) % p32
    };
    let signed = if neg {
        -(mag_mod as i32)
    } else {
        mag_mod as i32
    };
    sym_mod_i32(signed, p32 as i32)
}

/// Applies `x * 2^exp` in safe power-of-two chunks of `±512` so large combined shifts never
/// spuriously overflow or underflow intermediate scales.
///
/// # Complexity
///
/// `O(|exp| / 512 + 1)` multiplications (at most ~5 for any valid `f64` input/output).
#[inline]
#[must_use]
pub fn ldexp_f64(mut x: f64, mut exp: i32) -> f64 {
    if x == 0.0 || exp == 0 {
        return x;
    }
    while exp > 512 {
        x *= f64::from_bits((1023u64 + 512) << 52);
        exp -= 512;
    }
    while exp < -512 {
        x *= f64::from_bits((1023u64 - 512) << 52);
        exp += 512;
    }
    let scale = f64::from_bits(((1023 + exp) as u64) << 52);
    x * scale
}

/// Forward `Z[i]` split modulo `m.p`: maps `(a_re mod p, a_im mod p)` to
/// `(plus = a_re + r*a_im mod p, minus = a_re - r*a_im mod p)` in `[-(p-1)/2, (p-1)/2]`.
///
/// # Complexity
///
/// `O(1)` integer operations.
#[inline]
#[must_use]
pub fn project_2m(re_mod: i32, im_mod: i32, m: Modulus2M) -> (i8, i8) {
    let p = i32::from(m.p);
    let si = i32::from(m.root) * im_mod;
    (
        sym_mod_odd_i32(re_mod + si, p),
        sym_mod_odd_i32(re_mod - si, p),
    )
}

/// Inverse `Z[i]` recombination modulo `m.p`: given `(plus, minus)` reduced to symmetric residues
/// modulo `m.p`, returns `(c_re, c_im)` in `[-(p-1)/2, (p-1)/2]`.
///
/// When `conj_b` is `false`, reconstructs `(plus + minus)/2` and `half_root * (minus - plus)`.
/// Real part uses zero multiplies or divisions via parity correction.
///
/// # Complexity
///
/// `O(1)` integer operations.
#[inline]
#[must_use]
pub fn reconstruct_2m_both(plus: i32, minus: i32, m: Modulus2M) -> (i8, i8) {
    let p = i32::from(m.p);
    let u = i32::from(sym_mod_odd_i32(plus, p));
    let v = i32::from(sym_mod_odd_i32(minus, p));
    let sum = u + v;
    let adj = if sum < 0 { p } else { -p };
    let re = ((sum + (sum & 1) * adj) >> 1) as i8;
    let diff = v - u;
    let im = sym_mod_odd_i32(i32::from(m.half_root) * diff, p);
    (re, im)
}

/// Real-part-only inverse `Z[i]` recombination modulo `m.p`: skips the imaginary multiply and
/// reduction completely (for `Re(A * B^H)` and RoPE attention scores).
///
/// # Complexity
///
/// `O(1)` integer operations.
#[inline]
#[must_use]
pub fn reconstruct_2m_real_only(plus: i32, minus: i32, m: Modulus2M) -> i8 {
    let p = i32::from(m.p);
    let u = i32::from(sym_mod_odd_i32(plus, p));
    let v = i32::from(sym_mod_odd_i32(minus, p));
    let sum = u + v;
    let adj = if sum < 0 { p } else { -p };
    ((sum + (sum & 1) * adj) >> 1) as i8
}

impl CrtPlan {
    /// Exact grouped Garner CRT reconstruction from symmetric residues `r[0..N]` into
    /// `(magnitude: U192, is_negative: bool)` representing the unique centered integer in
    /// `[-P/2, P/2]`.
    ///
    /// # Panics
    ///
    /// Panics if `residues.len() != self.len()`.
    ///
    /// # Complexity
    ///
    /// `O(N)` (`N <= 24`) 64/128-bit integer ops and at most 2 group Garner steps; zero heap
    /// allocation.
    #[must_use]
    pub fn reconstruct_centered(&self, residues: &[i8]) -> (U192, bool) {
        assert_eq!(residues.len(), self.moduli.len());
        let mut group_rems = [0u64; 3];
        let mut offset = 0usize;
        for (gi, g) in self.groups.iter().enumerate() {
            let mut sum = 0u128;
            let gp = u128::from(g.g_prod);
            for (li, &p) in g.moduli.iter().enumerate() {
                let p32 = i32::from(p);
                let mut r = i32::from(residues[offset + li]) % p32;
                if r < 0 {
                    r += p32;
                }
                let q = u64::from(g.invs[li]);
                let term = (u64::from(r as u32) * q) % u64::from(p);
                sum += u128::from(g.weights[li]) * u128::from(term);
            }
            {
                group_rems[gi] = (sum % gp) as u64;
            }
            offset += g.moduli.len();
        }

        let x: U192 = match self.groups.len() {
            1 => U192::from_u64(group_rems[0]),
            2 => {
                let g0 = u128::from(self.groups[0].g_prod);
                let g1 = u128::from(self.groups[1].g_prod);
                let x0 = u128::from(group_rems[0]);
                let rem1 = u128::from(group_rems[1]);
                let x0_mod_g1 = x0 % g1;
                let diff = if rem1 >= x0_mod_g1 {
                    rem1 - x0_mod_g1
                } else {
                    g1 - (x0_mod_g1 - rem1)
                };
                let k1 = (diff * u128::from(self.inv_g0_mod_g1)) % g1;
                U192::from_u128(x0 + k1 * g0)
            }
            3 => {
                let g0 = u128::from(self.groups[0].g_prod);
                let g1 = u128::from(self.groups[1].g_prod);
                let g2 = u128::from(self.groups[2].g_prod);
                let x0 = u128::from(group_rems[0]);
                let rem1 = u128::from(group_rems[1]);
                let x0_mod_g1 = x0 % g1;
                let diff1 = if rem1 >= x0_mod_g1 {
                    rem1 - x0_mod_g1
                } else {
                    g1 - (x0_mod_g1 - rem1)
                };
                let k1 = (diff1 * u128::from(self.inv_g0_mod_g1)) % g1;
                let x01 = x0 + k1 * g0;
                let x01_mod_g2 = x01 % g2;
                let rem2 = u128::from(group_rems[2]);
                let diff2 = if rem2 >= x01_mod_g2 {
                    rem2 - x01_mod_g2
                } else {
                    g2 - (x01_mod_g2 - rem2)
                };
                let k2 = ((diff2 * u128::from(self.inv_g01_mod_g2)) % g2) as u64;
                let term = U192::mul_u128_u64(self.g01, k2).expect("g01 * k2 < P < 2^192");
                U192::from_u128(x01)
                    .checked_add(term)
                    .expect("Garner sum < P < 2^192")
            }
            _ => unreachable!("CrtPlan guarantees 1..=3 groups"),
        };

        if matches!(x.cmp_val(self.p_half), core::cmp::Ordering::Greater) {
            let neg_mag = self.p_total.checked_sub(x).expect("x < p_total");
            (neg_mag, true)
        } else {
            (x, false)
        }
    }

    /// Reconstructs the centered integer modulo `P` as an `f64` with full 53-bit significand
    /// accuracy (no catastrophic cancellation).
    ///
    /// # Complexity
    ///
    /// `O(N)` integer ops (`N <= 24`).
    #[inline]
    #[must_use]
    pub fn reconstruct_f64(&self, residues: &[i8]) -> f64 {
        let (mag, neg) = self.reconstruct_centered(residues);
        let f = mag.to_f64();
        if neg {
            -f
        } else {
            f
        }
    }

    /// Reconstructs the centered integer modulo `P` as an exact `i128`, returning `None` if it
    /// exceeds the `i128` range.
    ///
    /// # Complexity
    ///
    /// `O(N)` integer ops (`N <= 24`).
    #[inline]
    #[must_use]
    pub fn reconstruct_i128(&self, residues: &[i8]) -> Option<i128> {
        let (mag, neg) = self.reconstruct_centered(residues);
        let mag128 = mag.to_u128()?;
        if neg {
            if mag128 == (1u128 << 127) {
                Some(i128::MIN)
            } else if mag128 < (1u128 << 127) {
                Some(-(mag128 as i128))
            } else {
                None
            }
        } else if mag128 <= i128::MAX as u128 {
            Some(mag128 as i128)
        } else {
            None
        }
    }
}
