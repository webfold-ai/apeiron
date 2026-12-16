//! Moduli tables, 192-bit exact integer arithmetic, and grouped CRT plans for Ozaki-II complex GEMM.
//!
//! Two complex-split families over `Z[i] = Z[x]/(x^2 + 1)` (`Sigma::Elliptic`) are provided:
//! - [`ModulusSet::Primes1Mod4`]: all 24 primes `p <= 256` with `p ≡ 1 (mod 4)` (`log2(P) = 152.08` bits).
//! - [`ModulusSet::Coprime1Mod4`]: 22 pairwise-coprime odd moduli `<= 256` whose prime factors are
//!   all `1 (mod 4)` (matching RIKEN-RCCS `GEMMul8`'s `moduli_int8_complex`, including `221 = 13*17`
//!   and `205 = 5*41`, `log2(P) = 152.08` bits in 22 moduli instead of 24).
//!
//! For comparison with the Karatsuba 3M formulation in `arXiv:2512.08321v3`, [`PAPER_3M_MODULI`]
//! provides the 20 pairwise-coprime real moduli `{256, 255, 253, 251, ...}` (`log2(P) = 155.37` bits).

/// An odd modulus `p <= 256` together with a square root of `-1` modulo `p` for the `Z[i]` split.
///
/// Because every prime factor of `p` satisfies `q ≡ 1 (mod 4)`, there exists `r in 1..=(p-1)/2`
/// such that `r^2 ≡ -1 (mod p)`. Mapping `a + b*i` to `(a + r*b mod p, a - r*b mod p)` yields a ring
/// isomorphism `Z[i] / p*Z[i] ≅ (Z/pZ) × (Z/pZ)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Modulus2M {
    /// Modulus `p` (odd, `5 <= p <= 241`).
    pub p: u16,
    /// Principal square root of `-1` modulo `p`, chosen in `1..=(p-1)/2`.
    pub root: i16,
    /// Symmetric residue of `root * ((p + 1) / 2) mod p`, so `2 * half_root ≡ root (mod p)`.
    pub half_root: i16,
}

/// Selection of `1 (mod 4)` complex-split moduli sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModulusSet {
    /// All 24 primes `p ≡ 1 (mod 4)` up to 256 (`241, 233, ..., 5`), `log2(P_max) ≈ 152.08` bits.
    #[default]
    Primes1Mod4,
    /// 22 pairwise-coprime `1 (mod 4)`-factored moduli up to 256 (`241, 233, 229, 221, 205, ...`,
    /// matching RIKEN-RCCS `GEMMul8`), `log2(P_max) ≈ 152.08` bits.
    Coprime1Mod4,
}

/// Scaling strategy for Ozaki-II diagonal exponent selection (`mu_i = 2^s_A[i]`, `nu_j = 2^s_B[j]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScalingMode {
    /// Analytical Cauchy-Schwarz bound (`arXiv:2512.08321v3` Eqs. 11-12): minimal preprocessing
    /// cost (`O(m*k + n*k)`), slightly conservative exponents.
    #[default]
    Fast,
    /// Auxiliary INT8 upper-bound matrix product (`arXiv:2512.08321v3` Eqs. 13-14): 3 INT8 GEMMs of
    /// 6-bit ceiling-scaled magnitudes yield a tight bound that needs fewer moduli on wide dynamic ranges.
    Accurate,
}

/// All 24 primes `p <= 256` satisfying `p ≡ 1 (mod 4)`, ordered descending.
pub const PRIMES_1_MOD_4: [Modulus2M; 24] = [
    Modulus2M {
        p: 241,
        root: 64,
        half_root: 32,
    },
    Modulus2M {
        p: 233,
        root: 89,
        half_root: -72,
    },
    Modulus2M {
        p: 229,
        root: 107,
        half_root: -61,
    },
    Modulus2M {
        p: 197,
        root: 14,
        half_root: 7,
    },
    Modulus2M {
        p: 193,
        root: 81,
        half_root: -56,
    },
    Modulus2M {
        p: 181,
        root: 19,
        half_root: -81,
    },
    Modulus2M {
        p: 173,
        root: 80,
        half_root: 40,
    },
    Modulus2M {
        p: 157,
        root: 28,
        half_root: 14,
    },
    Modulus2M {
        p: 149,
        root: 44,
        half_root: 22,
    },
    Modulus2M {
        p: 137,
        root: 37,
        half_root: -50,
    },
    Modulus2M {
        p: 113,
        root: 15,
        half_root: -49,
    },
    Modulus2M {
        p: 109,
        root: 33,
        half_root: -38,
    },
    Modulus2M {
        p: 101,
        root: 10,
        half_root: 5,
    },
    Modulus2M {
        p: 97,
        root: 22,
        half_root: 11,
    },
    Modulus2M {
        p: 89,
        root: 34,
        half_root: 17,
    },
    Modulus2M {
        p: 73,
        root: 27,
        half_root: -23,
    },
    Modulus2M {
        p: 61,
        root: 11,
        half_root: -25,
    },
    Modulus2M {
        p: 53,
        root: 23,
        half_root: -15,
    },
    Modulus2M {
        p: 41,
        root: 9,
        half_root: -16,
    },
    Modulus2M {
        p: 37,
        root: 6,
        half_root: 3,
    },
    Modulus2M {
        p: 29,
        root: 12,
        half_root: 6,
    },
    Modulus2M {
        p: 17,
        root: 4,
        half_root: 2,
    },
    Modulus2M {
        p: 13,
        root: 5,
        half_root: -4,
    },
    Modulus2M {
        p: 5,
        root: 2,
        half_root: 1,
    },
];

/// 22 pairwise-coprime odd moduli `<= 256` with all prime factors `1 (mod 4)` (`GEMMul8` order).
pub const COPRIME_1_MOD_4: [Modulus2M; 22] = [
    Modulus2M {
        p: 241,
        root: 64,
        half_root: 32,
    },
    Modulus2M {
        p: 233,
        root: 89,
        half_root: -72,
    },
    Modulus2M {
        p: 229,
        root: 107,
        half_root: -61,
    },
    Modulus2M {
        p: 221,
        root: 21,
        half_root: -100,
    },
    Modulus2M {
        p: 205,
        root: 32,
        half_root: 16,
    },
    Modulus2M {
        p: 197,
        root: 14,
        half_root: 7,
    },
    Modulus2M {
        p: 193,
        root: 81,
        half_root: -56,
    },
    Modulus2M {
        p: 181,
        root: 19,
        half_root: -81,
    },
    Modulus2M {
        p: 173,
        root: 80,
        half_root: 40,
    },
    Modulus2M {
        p: 157,
        root: 28,
        half_root: 14,
    },
    Modulus2M {
        p: 149,
        root: 44,
        half_root: 22,
    },
    Modulus2M {
        p: 137,
        root: 37,
        half_root: -50,
    },
    Modulus2M {
        p: 113,
        root: 15,
        half_root: -49,
    },
    Modulus2M {
        p: 109,
        root: 33,
        half_root: -38,
    },
    Modulus2M {
        p: 101,
        root: 10,
        half_root: 5,
    },
    Modulus2M {
        p: 97,
        root: 22,
        half_root: 11,
    },
    Modulus2M {
        p: 89,
        root: 34,
        half_root: 17,
    },
    Modulus2M {
        p: 73,
        root: 27,
        half_root: -23,
    },
    Modulus2M {
        p: 61,
        root: 11,
        half_root: -25,
    },
    Modulus2M {
        p: 53,
        root: 23,
        half_root: -15,
    },
    Modulus2M {
        p: 37,
        root: 6,
        half_root: 3,
    },
    Modulus2M {
        p: 29,
        root: 12,
        half_root: 6,
    },
];

/// Pairwise-coprime real INT8 moduli `<= 256` from `arXiv:2512.08321v3` / `GEMMul8` (for 3M Karatsuba).
pub const PAPER_3M_MODULI: [u16; 20] = [
    256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179,
    173,
];

/// Returns the recommended modulus count for `f32` CGEMM emulation.
///
/// # Complexity
///
/// `O(1)` time and space.
#[must_use]
pub const fn recommended_moduli_f32(mode: ScalingMode, set: ModulusSet) -> usize {
    match (mode, set) {
        (ScalingMode::Fast, ModulusSet::Primes1Mod4 | ModulusSet::Coprime1Mod4) => 8,
        (ScalingMode::Accurate, ModulusSet::Primes1Mod4 | ModulusSet::Coprime1Mod4) => 7,
    }
}

/// Returns the recommended modulus count for `f64` ZGEMM emulation.
///
/// # Complexity
///
/// `O(1)` time and space.
#[must_use]
pub const fn recommended_moduli_f64(mode: ScalingMode, set: ModulusSet) -> usize {
    match (mode, set) {
        (ScalingMode::Fast, ModulusSet::Primes1Mod4) => 17,
        (ScalingMode::Fast, ModulusSet::Coprime1Mod4) => 16,
        (ScalingMode::Accurate, ModulusSet::Primes1Mod4) => 16,
        (ScalingMode::Accurate, ModulusSet::Coprime1Mod4) => 15,
    }
}

/// Returns the active slice of `Modulus2M` descriptors for `count` and `set`, or `None` if `count`
/// is zero or exceeds the table length.
///
/// # Complexity
///
/// `O(1)` time and space.
#[must_use]
pub fn select_moduli_2m(count: usize, set: ModulusSet) -> Option<&'static [Modulus2M]> {
    let table: &[Modulus2M] = match set {
        ModulusSet::Primes1Mod4 => &PRIMES_1_MOD_4,
        ModulusSet::Coprime1Mod4 => &COPRIME_1_MOD_4,
    };
    if count == 0 || count > table.len() {
        None
    } else {
        Some(&table[..count])
    }
}

/// Fixed-width 192-bit little-endian unsigned integer (`limbs[0]` is least significant).
///
/// Holds products up to `2^192 - 1`, covering all 24 `1 (mod 4)` primes (`≈ 152.08` bits), all 22
/// coprime `1 (mod 4)` moduli (`≈ 152.08` bits), and all 20 Paper-3M moduli (`≈ 155.37` bits)
/// without heap allocation or floating-point rounding during CRT summation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct U192(pub [u64; 3]);

impl U192 {
    /// Zero.
    pub const ZERO: Self = Self([0, 0, 0]);
    /// One.
    pub const ONE: Self = Self([1, 0, 0]);

    /// Construct from a `u64`.
    #[must_use]
    pub const fn from_u64(v: u64) -> Self {
        Self([v, 0, 0])
    }

    /// Construct from a `u128`.
    #[must_use]
    pub const fn from_u128(v: u128) -> Self {
        Self([v as u64, (v >> 64) as u64, 0])
    }

    /// Checked addition `self + rhs`, returning `None` on 192-bit overflow.
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        let (l0, c0) = self.0[0].overflowing_add(rhs.0[0]);
        let (t1, c1a) = self.0[1].overflowing_add(rhs.0[1]);
        let (l1, c1b) = t1.overflowing_add(c0 as u64);
        let c1 = c1a || c1b;
        let (t2, c2a) = self.0[2].overflowing_add(rhs.0[2]);
        let (l2, c2b) = t2.overflowing_add(c1 as u64);
        if c2a || c2b {
            None
        } else {
            Some(Self([l0, l1, l2]))
        }
    }

    /// Subtraction `self - rhs`, returning `None` if `self < rhs`.
    #[must_use]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        let (l0, b0) = self.0[0].overflowing_sub(rhs.0[0]);
        let (t1, b1a) = self.0[1].overflowing_sub(rhs.0[1]);
        let (l1, b1b) = t1.overflowing_sub(b0 as u64);
        let b1 = b1a || b1b;
        let (t2, b2a) = self.0[2].overflowing_sub(rhs.0[2]);
        let (l2, b2b) = t2.overflowing_sub(b1 as u64);
        if b2a || b2b {
            None
        } else {
            Some(Self([l0, l1, l2]))
        }
    }

    /// Compare two `U192` values (`Ordering`).
    #[must_use]
    pub const fn cmp_val(self, rhs: Self) -> core::cmp::Ordering {
        if self.0[2] != rhs.0[2] {
            if self.0[2] < rhs.0[2] {
                core::cmp::Ordering::Less
            } else {
                core::cmp::Ordering::Greater
            }
        } else if self.0[1] != rhs.0[1] {
            if self.0[1] < rhs.0[1] {
                core::cmp::Ordering::Less
            } else {
                core::cmp::Ordering::Greater
            }
        } else if self.0[0] < rhs.0[0] {
            core::cmp::Ordering::Less
        } else if self.0[0] > rhs.0[0] {
            core::cmp::Ordering::Greater
        } else {
            core::cmp::Ordering::Equal
        }
    }

    /// Multiply a `u128` by a `u64`, returning `None` only if the result exceeds `2^192 - 1`.
    #[must_use]
    pub const fn mul_u128_u64(a: u128, b: u64) -> Option<Self> {
        let a_lo = a as u64 as u128;
        let a_hi = (a >> 64) as u64 as u128;
        let b128 = b as u128;
        let p0 = a_lo * b128;
        let p1 = a_hi * b128;
        let l0 = p0 as u64;
        let (l1, c1) = (p1 as u64).overflowing_add((p0 >> 64) as u64);
        let (l2, c2) = ((p1 >> 64) as u64).overflowing_add(c1 as u64);
        if c2 {
            None
        } else {
            Some(Self([l0, l1, l2]))
        }
    }

    /// Multiply two `u128` values, returning `None` if the 256-bit product exceeds `2^192 - 1`.
    #[must_use]
    pub const fn mul_u128(a: u128, b: u128) -> Option<Self> {
        let a0 = a as u64 as u128;
        let a1 = (a >> 64) as u64 as u128;
        let b0 = b as u64 as u128;
        let b1 = (b >> 64) as u64 as u128;
        let p00 = a0 * b0;
        let p01 = a0 * b1;
        let p10 = a1 * b0;
        let p11 = a1 * b1;
        if p11 != 0 {
            return None;
        }
        let l0 = p00 as u64;
        let mid1 = (p00 >> 64) + (p01 as u64 as u128) + (p10 as u64 as u128);
        let l1 = mid1 as u64;
        let hi2 = (mid1 >> 64) + (p01 >> 64) + (p10 >> 64);
        if (hi2 >> 64) != 0 {
            return None;
        }
        Some(Self([l0, l1, hi2 as u64]))
    }

    /// Multiply `self` by a `u64`, returning `None` on 192-bit overflow.
    #[must_use]
    pub const fn checked_mul_u64(self, rhs: u64) -> Option<Self> {
        let r = rhs as u128;
        let p0 = (self.0[0] as u128) * r;
        let p1 = (self.0[1] as u128) * r + (p0 >> 64);
        let p2 = (self.0[2] as u128) * r + (p1 >> 64);
        if (p2 >> 64) != 0 {
            return None;
        }
        Some(Self([p0 as u64, p1 as u64, p2 as u64]))
    }

    /// Right-shift by 1 bit (`self / 2`).
    #[must_use]
    pub const fn shr1(self) -> Self {
        Self([
            (self.0[0] >> 1) | (self.0[1] << 63),
            (self.0[1] >> 1) | (self.0[2] << 63),
            self.0[2] >> 1,
        ])
    }

    /// Total bit length (`0` for `U192::ZERO`).
    #[must_use]
    pub const fn bit_len(self) -> u32 {
        if self.0[2] != 0 {
            192 - self.0[2].leading_zeros()
        } else if self.0[1] != 0 {
            128 - self.0[1].leading_zeros()
        } else {
            64 - self.0[0].leading_zeros()
        }
    }

    /// Exact conversion to `f64` (round-to-nearest-ties-to-even for up to 192-bit integers).
    #[must_use]
    pub fn to_f64(self) -> f64 {
        const TWO_64: f64 = 18_446_744_073_709_551_616.0;
        const TWO_128: f64 = TWO_64 * TWO_64;
        if self.0[2] == 0 {
            if self.0[1] == 0 {
                return self.0[0] as f64;
            }
            return (self.0[1] as f64) * TWO_64 + (self.0[0] as f64);
        }
        // Extract top 64 significant bits + sticky bit into `f64` so rounding is exact to 53 bits.
        let bits = self.bit_len();
        if bits <= 64 {
            return self.0[0] as f64;
        }
        let shift = bits - 64;
        let (top, sticky) = if shift < 64 {
            let lo = (self.0[0] >> shift) | (self.0[1] << (64 - shift));
            let mask = (1u64 << shift) - 1;
            let rem = (self.0[0] & mask) != 0;
            (lo, rem)
        } else if shift == 64 {
            (self.0[1], self.0[0] != 0)
        } else if shift < 128 {
            let s = shift - 64;
            let hi = (self.0[1] >> s) | (self.0[2] << (64 - s));
            let mask = (1u64 << s) - 1;
            let rem = self.0[0] != 0 || (self.0[1] & mask) != 0;
            (hi, rem)
        } else {
            // `shift == 128` (`bit_len == 192`, `self >= 2^191`): top 64 bits are `self.0[2]`.
            (self.0[2], self.0[0] != 0 || self.0[1] != 0)
        };
        let top_sticky = top | u64::from(sticky && (top & 1 == 0));
        let scale = if shift >= 128 {
            TWO_128 * f64::from(1u32 << (shift - 128))
        } else if shift >= 64 {
            TWO_64 * ((1u64 << (shift - 64)) as f64)
        } else {
            (1u64 << shift) as f64
        };
        (top_sticky as f64) * scale
    }

    /// Exact conversion to `u128`, returning `None` if `self >= 2^128`.
    #[must_use]
    pub const fn to_u128(self) -> Option<u128> {
        if self.0[2] != 0 {
            None
        } else {
            Some((self.0[0] as u128) | ((self.0[1] as u128) << 64))
        }
    }

    /// `self mod d` for `d > 0`, or `None` when `d == 0`: one `u128` division per limb, from the
    /// most significant (the running remainder is below `d`, so `rem << 64 | limb` fits `u128`).
    ///
    /// # Complexity
    ///
    /// `O(1)`: three `u128` divisions, no allocation.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the running remainder is below d <= u64::MAX, so the narrowing loses nothing"
    )]
    #[must_use]
    pub const fn rem_u64(self, d: u64) -> Option<u64> {
        if d == 0 {
            return None;
        }
        let d128 = d as u128;
        let mut r: u128 = 0;
        let mut i = 3usize;
        while i > 0 {
            i -= 1;
            r = ((r << 64) | self.0[i] as u128) % d128;
        }
        Some(r as u64)
    }
}

/// Extended Euclidean algorithm returning `(g, x, y)` with `a*x + b*y = g`.
const fn egcd(a: i128, b: i128) -> (i128, i128, i128) {
    if b == 0 {
        (a, 1, 0)
    } else {
        let (g, x, y) = egcd(b, a % b);
        (g, y, x - (a / b) * y)
    }
}

/// Modular inverse `a^-1 mod m` for `a > 0, m > 1`, returning `None` if `gcd(a, m) != 1`.
#[must_use]
pub const fn mod_inverse_u128(a: u128, m: u128) -> Option<u128> {
    if m <= 1 {
        return None;
    }
    let a_i = (a % m) as i128;
    let m_i = m as i128;
    let (g, x, _) = egcd(a_i, m_i);
    if g != 1 {
        return None;
    }
    let res = ((x % m_i) + m_i) % m_i;
    Some(res as u128)
}

/// One bucket of up to 8 coprime moduli whose product `g_prod < 2^60`.
#[derive(Debug, Clone)]
pub struct CrtGroup {
    /// Moduli in this group (`<= 8`).
    pub moduli: Vec<u16>,
    /// Product `G_g = prod(moduli) < 2^60`.
    pub g_prod: u64,
    /// Precomputed Garner/CRT weights `w_l = G_g / p_l`.
    pub weights: Vec<u64>,
    /// Precomputed modular inverses `q_l = (w_l mod p_l)^-1 mod p_l`.
    pub invs: Vec<u16>,
}

/// Precomputed 1-to-3 group exact Garner CRT reconstruction plan for up to 24 moduli `<= 256`.
#[derive(Debug, Clone)]
pub struct CrtPlan {
    /// Original ordered moduli.
    pub moduli: Vec<u16>,
    /// 1 to 3 groups partitioning `moduli`.
    pub groups: Vec<CrtGroup>,
    /// Exact total modulus `P = prod(moduli)`.
    pub p_total: U192,
    /// Floor `(P - 1) / 2` for centered CRT reduction `[-P/2, P/2]`.
    pub p_half: U192,
    /// Strict lower bound on `(log2(P - 1) - 1.0) / 2.0` for diagonal exponent selection.
    pub log2_p_half: f64,
    /// `G_0^-1 mod G_1` (valid when `groups.len() >= 2`).
    pub inv_g0_mod_g1: u64,
    /// `(G_0 * G_1) mod 2^128` (valid when `groups.len() >= 2`).
    pub g01: u128,
    /// `(G_0 * G_1)^-1 mod G_2` (valid when `groups.len() == 3`).
    pub inv_g01_mod_g2: u64,
}

impl CrtPlan {
    /// Builds a grouped CRT reconstruction plan for pairwise-coprime moduli `<= 256`.
    ///
    /// Returns `None` if `moduli` is empty, contains a modulus `< 2` or `> 256`, if any pair is not
    /// coprime, or if the product requires more than 3 groups of `< 2^60` bits (`> 180` bits).
    ///
    /// # Complexity
    ///
    /// `O(N^2)` coprimality checks and `O(N * log(p))` extended-GCD setup; negligible (`N <= 24`).
    #[must_use]
    pub fn new(moduli: &[u16]) -> Option<Self> {
        if moduli.is_empty() {
            return None;
        }
        for &p in moduli {
            if p < 2 || p > 256 {
                return None;
            }
        }
        // Check pairwise coprimality.
        for (i, &a) in moduli.iter().enumerate() {
            for &b in &moduli[i + 1..] {
                let (g, _, _) = egcd(i128::from(a), i128::from(b));
                if g != 1 {
                    return None;
                }
            }
        }

        const GROUP_LIMIT: u64 = 1u64 << 60;
        let mut raw_groups: Vec<(Vec<u16>, u64)> = Vec::new();
        let mut cur = Vec::new();
        let mut cur_prod = 1u64;
        for &p in moduli {
            let p64 = u64::from(p);
            if !cur.is_empty() && cur_prod.checked_mul(p64).is_none_or(|v| v >= GROUP_LIMIT) {
                raw_groups.push((cur, cur_prod));
                cur = vec![p];
                cur_prod = p64;
            } else {
                cur.push(p);
                cur_prod *= p64;
            }
        }
        if !cur.is_empty() {
            raw_groups.push((cur, cur_prod));
        }
        if raw_groups.len() > 3 {
            return None;
        }

        let mut groups = Vec::with_capacity(raw_groups.len());
        let mut p_total = U192::ONE;
        for (ms, g_prod) in raw_groups {
            p_total = p_total.checked_mul_u64(g_prod)?;
            let mut weights = Vec::with_capacity(ms.len());
            let mut invs = Vec::with_capacity(ms.len());
            for &p in &ms {
                let p64 = u64::from(p);
                let w = g_prod / p64;
                let inv = mod_inverse_u128(u128::from(w % p64), u128::from(p64))?;
                invs.push(inv as u16);
                weights.push(w);
            }
            groups.push(CrtGroup {
                moduli: ms,
                g_prod,
                weights,
                invs,
            });
        }

        let p_minus_1 = p_total.checked_sub(U192::ONE)?;
        let p_half = p_minus_1.shr1();

        // Exact lower bound on (log2(P - 1) - 1.0) / 2.0:
        // Compute log2(P - 1) from top 64 bits so it cannot overflow or lose precision.
        let bits = p_minus_1.bit_len();
        let log2_pm1 = if bits == 0 {
            0.0
        } else {
            let f = p_minus_1.to_f64();
            // Since p_minus_1 <= 2^192, f64 represents it cleanly with exponent <= 192.
            // Subtract 2^-45 to guarantee round-down relative to exact real log2(P - 1).
            f.log2() - 1e-13
        };
        let log2_p_half = (log2_pm1 - 1.0) * 0.5 - 1e-13;

        let mut inv_g0_mod_g1 = 0u64;
        let mut g01 = 0u128;
        let mut inv_g01_mod_g2 = 0u64;

        if groups.len() >= 2 {
            let g0 = u128::from(groups[0].g_prod);
            let g1 = u128::from(groups[1].g_prod);
            let inv = mod_inverse_u128(g0 % g1, g1)?;
            {
                inv_g0_mod_g1 = inv as u64;
            }
            g01 = g0 * g1;
        }
        if groups.len() == 3 {
            let g2 = u128::from(groups[2].g_prod);
            let inv = mod_inverse_u128(g01 % g2, g2)?;
            {
                inv_g01_mod_g2 = inv as u64;
            }
        }

        Some(Self {
            moduli: moduli.to_vec(),
            groups,
            p_total,
            p_half,
            log2_p_half,
            inv_g0_mod_g1,
            g01,
            inv_g01_mod_g2,
        })
    }

    /// Number of moduli in this plan.
    #[must_use]
    pub fn len(&self) -> usize {
        self.moduli.len()
    }

    /// Returns `true` if the plan has no moduli (never true for constructed plans).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.moduli.is_empty()
    }
}
