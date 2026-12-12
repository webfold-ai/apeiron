//! The precision ladder's host-side encoders: real weights to ggml-type payloads.
//!
//! These are the seed-time quantizers the mixed-quantization receipt measured (`bench/moe-tier/
//! mixed-quant/`): each encoder mirrors the engine's own dequant for its type byte for byte
//! ([`crate::format::quant`] accessors and [`crate::engine::num::dequant`]), and the executing
//! decode stays on the proved [`matvec_fixed`](crate::engine::ops::matvec::matvec_fixed) path.
//! The encoders are deterministic host arithmetic — fixed block order, fixed rounding — so the
//! same weights seal to the same bytes on any machine, which is the tier's determinism receipt.

#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    reason = "the quantizers are host-side bit-level encoders: the f16/u32/i32 bit casts and \
              the f64 scale arithmetic are the module's subject, the same cast family the \
              engine's own dequant allows name; the executing decode path stays integer"
)]

use crate::engine::ONE;
use crate::format::packing::f16_bits_to_fixed;
use crate::format::quant::{GGML_TYPE_PQ2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0};

/// A Q32.32 word as a host-side real number — the quantizers' own unit.
#[allow(
    clippy::cast_precision_loss,
    reason = "the quantizers are host-side f64 arithmetic over exact integer words; the \
              executing path stays integer"
)]
#[must_use]
pub fn fixed_to_real(word: i64) -> f64 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "ONE = 2^32 is exactly representable in f64; a u32::try_from of it fails"
    )]
    let scale = ONE as f64;
    word as f64 / scale
}

/// Round-to-nearest-even `f32` → `f16` bits: the one quantization step the seed and the ladder
/// take. The engine's exact [`f16_bits_to_fixed`] decode is what executes.
///
/// Finite inputs only; magnitudes at or past the f16 overflow threshold saturate to ±`∞` (the
/// seed's weights are router-scale and never do).
#[must_use]
pub fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) as u16) & 0x8000;
    let a = bits & 0x7fff_ffff;
    if a >= 0x7f80_0000 {
        // `Inf` and `NaN`: keep the class, zero the payload bias.
        return sign | 0x7c00 | (u16::from(a > 0x7f80_0000) * 0x0200);
    }
    let exp = ((a >> 23) & 0xff) as i32 - 127 + 15;
    let mant = a & 0x007f_ffff;
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // underflows the subnormal range: rounds to zero
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - exp) as u32;
        let mut half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let half_bit = 1 << (shift - 1);
        if rem > half_bit || (rem == half_bit && (half & 1) == 1) {
            half += 1;
        }
        return sign | (half as u16);
    }
    let mut half = ((exp as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
        half += 1;
    }
    sign | (half as u16)
}

/// Round `v` onto the f16 grid, as a real number, exactly.
fn f16_grid(v: f64) -> f64 {
    fixed_to_real(f16_bits_to_fixed(f32_to_f16_rne(v as f32)).unwrap_or(0))
}

/// The source weights of one F16 payload as host-side reals.
#[must_use]
pub fn payload_to_real(raw: &[u8]) -> Vec<f64> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .map(|bits| fixed_to_real(f16_bits_to_fixed(bits).unwrap_or(0)))
        .collect()
}

/// Quantize `rows` of real weights into the row-major payload `matvec_fixed` consumes: each row
/// is encoded independently into `required_bytes(t, row.len())` bytes (super-block formats pad
/// the row to the block geometry with zero-decoding lanes), and the rows concatenate in order.
///
/// # Panics
///
/// Never: a degenerate row (all zeros) encodes through the same ladder with its scales floored.
#[must_use]
pub fn quantize_rows(t: u32, rows: &[&[f64]]) -> Vec<u8> {
    let mut out = Vec::new();
    for row in rows {
        match t {
            GGML_TYPE_Q8_0 => out.extend(q8_0_row(row)),
            GGML_TYPE_Q4_K => out.extend(q4_k_row(row)),
            GGML_TYPE_Q2_K => out.extend(q2_k_row(row)),
            GGML_TYPE_PQ2_0 => out.extend(pq2_0_row(row)),
            // F16 and anything else: element-wise f16, rows are contiguous.
            _ => {
                for v in *row {
                    out.extend_from_slice(&f32_to_f16_rne(*v as f32).to_le_bytes());
                }
            }
        }
    }
    out
}

/// One `Q8_0` row: 32-weight blocks, each an f16 scale `d` and 32 int8 codes; the weight decodes
/// to `d·q`. A partial tail block pads with zero codes (decodes to zero).
fn q8_0_row(row: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(row.len().div_ceil(32) * 34);
    for blk in row.chunks(32) {
        let mut padded = [0.0_f64; 32];
        padded[..blk.len()].copy_from_slice(blk);
        let max = padded.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let mut d = f16_grid(max / 127.0);
        if d <= 0.0 {
            d = f16_grid(1e-30);
        }
        let mut block = Vec::with_capacity(34);
        block.extend_from_slice(&f32_to_f16_rne(d as f32).to_le_bytes());
        for v in &padded {
            let q = (v / d).round().clamp(-127.0, 127.0) as i8;
            block.push(q.to_le_bytes()[0]);
        }
        out.extend_from_slice(&block);
    }
    out
}

/// One `Q4_K` row: 256-weight super-blocks, eight 32-weight groups; group `g` decodes to
/// `d·sc_g·q − dmin·m_g` with 6-bit fields and 4-bit codes. The encoder mirrors
/// `quant.rs::dequant_q4_k_block` byte for byte, including the 64-weight nibble windows and the
/// 12-byte scale shuffle. A partial tail super-block pads with zero-decoding groups
/// (`sc = 1, m = 0, codes = 0`).
fn q4_k_row(row: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(row.len().div_ceil(256) * 144);
    for sup in row.chunks(256) {
        let mut padded = [0.0_f64; 256];
        padded[..sup.len()].copy_from_slice(sup);
        let mut mins = [0.0_f64; 8];
        let mut maxs = [0.0_f64; 8];
        for g in 0..8 {
            let grp = &padded[g * 32..g * 32 + 32];
            mins[g] = grp.iter().copied().fold(f64::INFINITY, f64::min);
            maxs[g] = grp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        }
        let max_span = (0..8).map(|g| maxs[g] - mins[g]).fold(0.0_f64, f64::max);
        let max_neg = (0..8).map(|g| -mins[g]).fold(0.0_f64, f64::max);
        let mut d = f16_grid((max_span / (15.0 * 63.0)).max(1e-12));
        let mut dmin = f16_grid((max_neg / 63.0).max(1e-12));
        let mut sc = [0_u32; 8];
        let mut mg = [0_u32; 8];
        let mut codes = [0_u8; 256];
        for _ in 0..8 {
            let mut fits = true;
            for g in 0..8 {
                let span = maxs[g] - mins[g];
                let need_sc = (span / (15.0 * d)).ceil();
                let need_m = ((-mins[g]) / dmin).ceil();
                if !need_sc.is_finite() || need_sc > 63.0 || !need_m.is_finite() || need_m > 63.0 {
                    fits = false;
                    break;
                }
                sc[g] = (need_sc as u32).max(1);
                mg[g] = need_m as u32;
                let step = d * sc[g] as f64;
                let base = dmin * mg[g] as f64;
                for l in 0..32 {
                    let q = ((padded[g * 32 + l] + base) / step).round();
                    codes[g * 32 + l] = q.clamp(0.0, 15.0) as u8;
                }
            }
            if fits {
                break;
            }
            d = f16_grid(d * 1.5);
            dmin = f16_grid(dmin * 1.5);
        }
        let mut block = Vec::with_capacity(144);
        block.extend_from_slice(&f32_to_f16_rne(d as f32).to_le_bytes());
        block.extend_from_slice(&f32_to_f16_rne(dmin as f32).to_le_bytes());
        let mut scb = [0_u8; 12];
        for j in 0..4 {
            scb[j] = (sc[j] as u8 & 63) | (((sc[j + 4] as u8) >> 4) << 6);
            scb[j + 4] = (mg[j] as u8 & 63) | (((mg[j + 4] as u8) >> 4) << 6);
            scb[8 + j] = ((sc[j + 4] as u8) & 15) | (((mg[j + 4] as u8) & 15) << 4);
        }
        block.extend_from_slice(&scb);
        for b in 0..4 {
            for l in 0..32 {
                let lo = codes[64 * b + l] & 15;
                let hi = codes[64 * b + 32 + l] & 15;
                block.push(lo | (hi << 4));
            }
        }
        out.extend_from_slice(&block);
    }
    out
}

/// One `PQ2_0` row: 128-weight blocks, each an f16 scale `d` and packed two-bit codes; the weight
/// decodes to `d·(code − 1)` over the four levels `−d, 0, d, 2d`. A few Lloyd rounds per block,
/// then one final assignment against the exact f16 grid value the engine executes. A partial
/// tail block pads with zero-weight lanes at code 1 (decodes to zero).
fn pq2_0_row(row: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(row.len().div_ceil(128) * 34);
    for blk in row.chunks(128) {
        let mut padded = vec![0.0_f64; 128];
        padded[..blk.len()].copy_from_slice(blk);
        let max = padded.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let mut d = (max / 2.0).max(1e-30);
        let mut codes = [1_u8; 128];
        for round in 0..5 {
            let grid = if round < 4 { d } else { f16_grid(d) };
            for (i, v) in padded.iter().enumerate() {
                let mut best = 1_u8;
                let mut best_err = f64::INFINITY;
                for c in 0_u8..4 {
                    let level = grid * f64::from(c) - grid;
                    let err = (v - level).abs();
                    if err < best_err {
                        best_err = err;
                        best = c;
                    }
                }
                codes[i] = best;
            }
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (i, v) in padded.iter().enumerate() {
                let c = f64::from(codes[i]) - 1.0;
                num += v * c;
                den += c * c;
            }
            if den > 0.0 {
                d = (num / den).max(1e-30);
            }
        }
        let mut block = Vec::with_capacity(34);
        block.extend_from_slice(&f32_to_f16_rne(d as f32).to_le_bytes());
        let mut qs = [0_u8; 32];
        for (i, code) in codes.iter().enumerate() {
            qs[i / 4] |= code << (2 * (i % 4));
        }
        block.extend_from_slice(&qs);
        out.extend_from_slice(&block);
    }
    out
}

/// One `Q2_K` row: 256-weight super-blocks, sixteen 16-weight groups; group `g` decodes to
/// `d·scL_g·q − dmin·scH_g` with 4-bit fields and packed two-bit codes in the fan order
/// `quant.rs::q2_k_codes` spells out. A partial tail super-block pads with zero-decoding groups.
fn q2_k_row(row: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(row.len().div_ceil(256) * 84);
    for sup in row.chunks(256) {
        let mut padded = [0.0_f64; 256];
        padded[..sup.len()].copy_from_slice(sup);
        let mut mins = [0.0_f64; 16];
        let mut maxs = [0.0_f64; 16];
        for g in 0..16 {
            let grp = &padded[g * 16..g * 16 + 16];
            mins[g] = grp.iter().copied().fold(f64::INFINITY, f64::min);
            maxs[g] = grp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        }
        let max_pos = (0..16).map(|g| maxs[g]).fold(0.0_f64, f64::max);
        let max_neg = (0..16).map(|g| -mins[g]).fold(0.0_f64, f64::max);
        let mut d = f16_grid((max_pos / (3.0 * 15.0)).max(1e-12));
        let mut dmin = f16_grid((max_neg / 15.0).max(1e-12));
        let mut scl = [0_u32; 16];
        let mut sch = [0_u32; 16];
        let mut codes = [0_u8; 256];
        for _ in 0..8 {
            let mut fits = true;
            for g in 0..16 {
                let need_h = ((-mins[g]) / dmin).ceil();
                let need_l = ((maxs[g] + dmin * f64::from(sch[g] as u8)) / (3.0 * d)).ceil();
                if !need_h.is_finite() || need_h > 15.0 || !need_l.is_finite() || need_l > 15.0 {
                    fits = false;
                    break;
                }
                sch[g] = need_h as u32;
                scl[g] = (need_l as u32).clamp(1, 15);
                let step = d * scl[g] as f64;
                let base = dmin * sch[g] as f64;
                for l in 0..16 {
                    let q = ((padded[g * 16 + l] + base) / step).round();
                    codes[g * 16 + l] = q.clamp(0.0, 3.0) as u8;
                }
            }
            if fits {
                break;
            }
            d = f16_grid(d * 1.5);
            dmin = f16_grid(dmin * 1.5);
        }
        let mut block = Vec::with_capacity(84);
        let mut scales = [0_u8; 16];
        for g in 0..16 {
            scales[g] = ((scl[g] as u8) & 15) | (((sch[g] as u8) & 15) << 4);
        }
        block.extend_from_slice(&scales);
        let mut qs = [0_u8; 64];
        let mut y = 0usize;
        for half in 0..2 {
            let base = half * 32;
            for round in 0..4 {
                let shift = 2 * round;
                for plane in 0..2 {
                    let lo = plane * 16;
                    for l in 0..16 {
                        qs[base + l + lo] |= codes[y] << shift;
                        y += 1;
                    }
                }
            }
        }
        block.extend_from_slice(&qs);
        block.extend_from_slice(&f32_to_f16_rne(d as f32).to_le_bytes());
        block.extend_from_slice(&f32_to_f16_rne(dmin as f32).to_le_bytes());
        out.extend_from_slice(&block);
    }
    out
}
