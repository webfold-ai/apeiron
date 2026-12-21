//! Weight packing for DP4A GPU decode serving ported from fold `bedrock/src/serve/model/pack.rs`.
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "faithful port of fold's bedrock/src/serve/model/pack.rs; lint profile is fold's, not apeiron's"
)]

use crate::format::gguf::{Gguf, GgufError, TensorDesc};
use crate::format::quant::f16_to_f32;
use crate::gpu::simt::Carrier;

/// Convert `f32` to IEEE 754 half-precision `f16` bit pattern with round-to-nearest-even.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 255 {
        return s | 0x7c00 | u16::from(m != 0);
    }
    let e16 = e - 127 + 15;
    if e16 >= 31 {
        return s | 0x7c00;
    }
    let (mant, shift) = if e16 <= 0 {
        if e16 < -10 {
            return s;
        }
        (m | 0x80_0000, (13 + 1 - e16) as u32)
    } else {
        (m, 13u32)
    };
    let base = if e16 <= 0 { 0u32 } else { (e16 as u32) << 10 };
    let kept = mant >> shift;
    let rem = mant & ((1 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && kept & 1 == 1);
    s | ((base | (kept & 0x3ff)) + u32::from(round_up)) as u16
}

/// Decode f16-packed (d, lo) chart words to interleaved f32 pairs (`[d0, lo0, d1, lo1, …]`).
pub fn dmf_of(dm: &[u32]) -> Vec<f32> {
    let mut out = vec![0f32; dm.len() * 2];
    for (i, &w) in dm.iter().enumerate() {
        out[2 * i] = f16_to_f32((w & 0xffff) as u16);
        out[2 * i + 1] = f16_to_f32((w >> 16) as u16);
    }
    out
}

/// One projection prepared for GPU DP4A chart GEMV.
#[derive(Clone, Debug)]
pub struct Proj {
    pub words: Vec<u32>,
    pub dm: Vec<u32>,
    pub dmf: Vec<f32>,
    pub cpu: Vec<f32>,
    pub qsub: Vec<u8>,
    pub qsup: Vec<u16>,
    /// The two-level GPU buffer (`[sub][sup]`) the decode kernel binds when [`tl_face`] holds. Empty
    /// when the packer built no face. Decode reads this; prefill keeps reading `dm`, which stays the
    /// single-level face so a batch kernel that has no two-level decode is never fed one. `Q4_K`
    /// puts `(scale, min)` codes and f16 `(d, dmin)` here; `Q6_K` puts `(sc_a, sc_b)` and the f16
    /// `d` — the same layout, read by the carrier's branch in `dp4a_block_term`.
    pub tldm: Vec<u32>,
    pub m: usize,
    pub k: usize,
}

impl Proj {
    pub fn empty() -> Self {
        Self {
            words: Vec::new(),
            dm: Vec::new(),
            dmf: Vec::new(),
            cpu: Vec::new(),
            qsub: Vec::new(),
            qsup: Vec::new(),
            tldm: Vec::new(),
            m: 0,
            k: 0,
        }
    }

    /// Bytes this projection's decode reads per token: the code chart plus the scale face it binds
    /// (`tldm` when [`tl_face`] holds, else `dm`). `qsub`/`qsup` are the host-side row chart `tldm`
    /// was built from, and `dm` is still resident for prefill, so neither is added here.
    pub fn served_bytes(&self) -> usize {
        let scales = if tl_face(self) {
            self.tldm.len()
        } else {
            self.dm.len()
        };
        self.words.len() * 4 + scales * 4
    }
}

/// Whether this projection carries the two-level scale face.
pub fn tl_face(p: &Proj) -> bool {
    if p.k % 32 != 0 || p.tldm.is_empty() || p.qsub.is_empty() || p.qsup.is_empty() {
        return false;
    }
    let blocks = p.k / 32;
    let sblocks = blocks.div_ceil(8);
    !p.words.is_empty()
        && p.qsub.len() == p.m * blocks * 2
        && p.qsup.len() == p.m * sblocks * 2
        && p.tldm.len() == blocks * p.m.div_ceil(2) + sblocks * p.m
}

/// Pack an f32 row-major [m, k] tensor into the DP4A k-packed chart (Carrier::Q4).
pub fn pack_proj_f32(carrier: Carrier, rows: &[&[f32]], k: usize, mirror: bool) -> Proj {
    if carrier == Carrier::IQ4_XS {
        return pack_iq4_xs_f32(rows, k, mirror);
    }
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(rows.iter().map(|r| r.len() as u64).sum());
    assert!(k % 32 == 0, "chart carriers need k % 32 == 0");
    let m: usize = rows.iter().map(|r| r.len() / k).sum();
    let pack = carrier.pack() as usize;
    let width = (32 / pack) as u32;
    let levels = carrier.qmask() as f32;
    let blocks = k / 32;

    let mut words = vec![0u32; (k / pack) * m];
    let mut dm = vec![0u32; m * blocks];
    let mut cpu = vec![0f32; if mirror { m * k } else { 0 }];

    let mut rr = 0usize;
    for part in rows {
        for r in 0..part.len() / k {
            let row = &part[r * k..(r + 1) * k];
            for b in 0..blocks {
                let vals = &row[b * 32..b * 32 + 32];
                let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let d = if hi > lo { (hi - lo) / levels } else { 1.0 };
                let d16 = f16_to_f32(f32_to_f16(d));
                let d16 = if d16 == 0.0 { 1.0 } else { d16 };
                let lo16 = f16_to_f32(f32_to_f16(lo));
                let dm_idx = b * m + rr;
                dm[dm_idx] = (f32_to_f16(d16) as u32) | ((f32_to_f16(lo16) as u32) << 16);
                for (j, &v) in vals.iter().enumerate() {
                    let q = (((v - lo16) / d16).round() as i64).clamp(0, levels as i64) as u32;
                    let kk = b * 32 + j;
                    words[(kk / pack) * m + rr] |= q << ((kk % pack) as u32 * width);
                    if mirror {
                        cpu[rr * k + kk] = d16 * (q as f32) + lo16;
                    }
                }
            }
            rr += 1;
        }
    }

    Proj {
        dmf: dmf_of(&dm),
        qsub: Vec::new(),
        qsup: Vec::new(),
        tldm: Vec::new(),
        words,
        dm,
        cpu,
        m,
        k,
    }
}

/// Pack an f32 row-major `[m, k]` tensor into the [`Carrier::IQ4_XS`] chart: the Q4 nibble plane
/// (8 codes per word, k-packed) indexing the fixed `IQ4_NL` lattice, and `dm` holding one u32 per
/// (32-block, row) in the STORED layout `f16(d) | sub<<16 | sub<<24` ([`pack_iq4_xs_raw`]), so
/// every kernel derives its scale view from the same bits. `d` is chosen as a power of two so the
/// kernel's f32 `d·sub·lattice·x` products are exact, and `sub = 1`; a caller that wants a
/// different sub-scale can rescale `d` without changing the codes. The CPU mirror is
/// `d·sub·lattice[code]`. No f32 scale pair (`dmf`) is formed: it would be an expansion of the
/// scale face.
pub fn pack_iq4_xs_f32(rows: &[&[f32]], k: usize, mirror: bool) -> Proj {
    assert!(k % 32 == 0, "chart carriers need k % 32 == 0");
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(rows.iter().map(|r| r.len() as u64).sum());
    let m: usize = rows.iter().map(|r| r.len() / k).sum();
    let blocks = k / 32;
    let mut words = vec![0u32; (k / 8) * m];
    let mut dm = vec![0u32; m * blocks];
    let mut cpu = vec![0f32; if mirror { m * k } else { 0 }];
    let lattice = crate::format::quant::KVALUES_IQ4NL;
    let mut rr = 0usize;
    for part in rows {
        for r in 0..part.len() / k {
            let row = &part[r * k..(r + 1) * k];
            for b in 0..blocks {
                let vals = &row[b * 32..b * 32 + 32];
                let mut absmax = 0f32;
                for &v in vals {
                    absmax = absmax.max(v.abs());
                }
                // A power-of-two d keeps every f32 product exact; 0 weights get d = 1.
                let d = if absmax == 0.0 {
                    1.0
                } else {
                    let e = ((absmax / 127.0).log2().ceil() as i32).clamp(-120, 120);
                    f32::from_bits(((e + 127) as u32) << 23)
                };
                let d16 = f16_to_f32(f32_to_f16(d));
                let d16 = if d16 == 0.0 { 1.0 } else { d16 };
                let sub = 1u8;
                dm[b * m + rr] =
                    u32::from(f32_to_f16(d16)) | (u32::from(sub) << 16) | (u32::from(sub) << 24);
                for (j, &v) in vals.iter().enumerate() {
                    let want = v / d16;
                    let mut best = 0usize;
                    let mut bd = f32::INFINITY;
                    for (c, &lv) in lattice.iter().enumerate() {
                        let diff = (f32::from(lv) - want).abs();
                        if diff < bd {
                            bd = diff;
                            best = c;
                        }
                    }
                    let kk = b * 32 + j;
                    words[(kk / 8) * m + rr] |= (best as u32) << ((kk % 8) as u32 * 4);
                    if mirror {
                        cpu[rr * k + kk] = d16 * f32::from(lattice[best]);
                    }
                }
            }
            rr += 1;
        }
    }
    Proj {
        dmf: Vec::new(),
        qsub: Vec::new(),
        qsup: Vec::new(),
        tldm: Vec::new(),
        words,
        dm,
        cpu,
        m,
        k,
    }
}

/// Pack an f32 row-major `[m, k]` tensor into the [`Carrier::IQ4_NL`] chart: the Q4 nibble plane
/// (8 codes per word, k-packed) indexing the fixed `IQ4_NL` lattice, and `dm` holding one u32 per
/// (32-block, row) in the stored layout `f16(d) | 1<<16 | 1<<24` ([`pack_iq4_nl_raw`]: the derived
/// sub-scale is 1). `d` is a power of two so the kernel's f32 products are exact. No f32 scale pair
/// is formed.
pub fn pack_iq4_nl_f32(rows: &[&[f32]], k: usize, mirror: bool) -> Proj {
    assert!(k % 32 == 0, "chart carriers need k % 32 == 0");
    #[cfg(feature = "expand-count")]
    crate::format::expand_count::note(rows.iter().map(|r| r.len() as u64).sum());
    let m: usize = rows.iter().map(|r| r.len() / k).sum();
    let blocks = k / 32;
    let mut words = vec![0u32; (k / 8) * m];
    let mut dm = vec![0u32; m * blocks];
    let mut cpu = vec![0f32; if mirror { m * k } else { 0 }];
    let lattice = crate::format::quant::KVALUES_IQ4NL;
    let mut rr = 0usize;
    for part in rows {
        for r in 0..part.len() / k {
            let row = &part[r * k..(r + 1) * k];
            for b in 0..blocks {
                let vals = &row[b * 32..b * 32 + 32];
                let mut absmax = 0f32;
                for &v in vals {
                    absmax = absmax.max(v.abs());
                }
                let d = if absmax == 0.0 {
                    1.0
                } else {
                    let e = ((absmax / 127.0).log2().ceil() as i32).clamp(-120, 120);
                    f32::from_bits(((e + 127) as u32) << 23)
                };
                let d16 = f16_to_f32(f32_to_f16(d));
                let d16 = if d16 == 0.0 { 1.0 } else { d16 };
                dm[b * m + rr] = u32::from(f32_to_f16(d16)) | (1 << 16) | (1 << 24);
                for (j, &v) in vals.iter().enumerate() {
                    let want = v / d16;
                    let mut best = 0usize;
                    let mut bd = f32::INFINITY;
                    for (c, &lv) in lattice.iter().enumerate() {
                        let diff = (f32::from(lv) - want).abs();
                        if diff < bd {
                            bd = diff;
                            best = c;
                        }
                    }
                    let kk = b * 32 + j;
                    words[(kk / 8) * m + rr] |= (best as u32) << ((kk % 8) as u32 * 4);
                    if mirror {
                        cpu[rr * k + kk] = d16 * f32::from(lattice[best]);
                    }
                }
            }
            rr += 1;
        }
    }
    Proj {
        dmf: Vec::new(),
        qsub: Vec::new(),
        qsup: Vec::new(),
        tldm: Vec::new(),
        words,
        dm,
        cpu,
        m,
        k,
    }
}

/// Pack a row-concatenation of ALL-Q5_0 tensors from raw GGUF bytes into the [`Carrier::Q5`]
/// two-plane chart, 5.0 bits/weight — the Q4 nibble plane (`q & 0xF`, 8 codes/word, the identical
/// k-packed layout [`pack_proj_f32`] emits for `Carrier::Q4`) followed by one permuted 1-bit
/// high-plane word per (32-block, row), and `dm = f16(d) ‖ f16(−16·d)` so the chart reconstructs
/// `w = d·q + lo = d·(q−16)` exactly (the Q4/Q8 epilogue already reads `d·Σ(q·x) + lo·Σx`; the
/// reference [`crate::format::quant::q5_0_codes`] is that same code offset by −16).
///
/// The high plane is permuted so a DP4A phase's four codes are adjacent in the word: code `j` of a
/// block gets its bit at `pos(j) = (j>>3)·8 + (j&1)·4 + ((j>>1)&3)`. The kernel expands the 4-bit
/// field with `nib · 0x0204_0810 & 0x1010_1010` (llama.cpp CUDA `vecdotq.cuh:182-196`), putting
/// each code's fifth bit into bit 4 of its byte lane.
///
/// Temporal cost: O(m·k) — one plane-A nibble write and one plane-B bit set per element.
/// Spatial footprint: `Carrier::Q5.code_words_per_row(k)·m` u32 words (plane A plus the plane-B
/// plane, no constant restated here) plus `(k/32)·m` `dm` words.
pub fn pack_q5_0_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    use crate::format::quant::{q5_0_codes, q5_0_d, Q5_0_BLOCK_BYTES, Q5_0_QK};
    assert!(k % 32 == 0, "chart carriers need k % 32 == 0");
    let pack = Carrier::Q5.pack() as usize;
    let width = 4u32;
    let blocks = k / 32;
    let blocks_per_row = k.div_ceil(Q5_0_QK);
    let row_bytes = blocks_per_row * Q5_0_BLOCK_BYTES;
    let hi_off = Carrier::Q5.plane_b_off(m as u32, k as u32) as usize; // the high plane follows plane A
    let mut words = vec![0u32; Carrier::Q5.code_words_per_row(k as u32) as usize * m];
    let mut dm = vec![0u32; m * blocks];

    for r in 0..m {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..blocks {
            let blk = &row[b * Q5_0_BLOCK_BYTES..(b + 1) * Q5_0_BLOCK_BYTES];
            let d = f16_to_f32(q5_0_d(blk)?);
            let lo = -16.0f32 * d;
            // d is already f16; -16·d is exact in f16 for every finite block scale here.
            let dm_idx = b * m + r;
            dm[dm_idx] = (f32_to_f16(d) as u32) | ((f32_to_f16(lo) as u32) << 16);
            let codes = q5_0_codes(blk)?;
            for j in 0..32 {
                let q = (i32::from(codes[j]) + 16) as u32; // 0..31
                let kk = b * 32 + j;
                words[(kk / pack) * m + r] |= (q & 0xF) << ((kk % pack) as u32 * width);
                let pos = ((j >> 3) * 8 + (j & 1) * 4 + ((j >> 1) & 3)) as u32;
                words[hi_off + b * m + r] |= (q >> 4) << pos;
            }
        }
    }

    Ok(Proj {
        dmf: dmf_of(&dm),
        qsub: Vec::new(),
        qsup: Vec::new(),
        tldm: Vec::new(),
        words,
        dm,
        cpu: Vec::new(),
        m,
        k,
    })
}

/// Pack a row-concatenation of Q6_K tensors from raw GGUF bytes into the [`Carrier::Q6`] two-plane
/// chart, `(k/8 + k/16)·m` words plus `(k/32)·m` `dm` words = **0.875 B/w** (6-bit codes plus the
/// per-16 scale face), against the Q8 re-chart's 1.125. Plane A is the low 4 bits of the biased code
/// `u = code + 32` (`u & 0xF`, 8 codes/word, the identical k-packed layout [`pack_proj_f32`] emits
/// for `Carrier::Q4`); plane B is the high 2 bits, two permuted words per (32-block, row). Code `j`
/// of a block gets its 2-bit pair at `pos(j) = ((j>>1)&3)·8 + 2·(p&3)` of word `wi = p>>2`, with
/// `p = (j>>3)·2 + (j&1)`, so a DP4A phase reads four contiguous 2-bit lanes. `dm = f16(d) ‖ sc_a ‖
/// sc_b`: `d` is the super-block scale, `sc_a` the group scale of the block's first 16 codes and
/// `sc_b` that of its last 16 (32-block `t` of a 256-superblock covers groups `2t`, `2t+1`), so the
/// chart reconstructs `w = f16(d)·sc_h·(u−32)` — `u−32` is the signed `q6_k_codes` value the kernel
/// must recover with a subtract-32 and a SIGNED dot.
///
/// The **decode face** is built by default (`DEC_Q6SUP=0` restores the single-level word for both
/// worlds): the same `sc_a`/`sc_b` bytes and the same f16 `d` as [`q4_sub8_gpu_chart`]'s layout —
/// 2 B per (block, row) plus 4 B per (super-block, row), 2.5 B per 32-block against `dm`'s 4. `dm`
/// stays the single-level word for prefill; decode binds `tldm`. Nothing is rounded on this face
/// (the scale pair multiplies the integer dot and `d` is the stored f16), so it decodes to the
/// single-level word bit for bit.
///
/// Temporal cost: O(m·k) — one plane-A nibble write, one plane-B 2-bit write and one `dm` word per
/// element, plus a second O(m·k/32) pass when the decode face is built. Spatial footprint:
/// `Carrier::Q6.code_words_per_row(k)·m` u32 words (plane A plus the two-word plane B at
/// `Carrier::Q6.plane_b_off(m, k)`; no constant restated here) plus `(k/32)·m` `dm` words and, on
/// the decode face, `(k/32)·⌈m/2⌉ + (k/256)·m` words.
///
/// `k` must be a whole number of 256-weight `Q6_K` super-blocks; a ragged `k` is refused with the
/// crate's [`crate::format::quant::QuantError`], not truncated.
pub fn pack_q6_k_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    use crate::format::quant::{
        q6_k_codes, q6_k_d, q6_k_scales, QuantError, GGML_TYPE_Q6_K, Q6_K_BLOCK_BYTES, QK_K,
    };
    if k % QK_K != 0 {
        // No QuantError variant names a shape; `dequant_super_block` uses `UnknownType` for the same
        // super-block-alignment refusal (a non-256 geometry this module cannot serve).
        return Err(QuantError::UnknownType(GGML_TYPE_Q6_K));
    }
    let pack = Carrier::Q6.pack() as usize;
    let blocks = k / 32;
    let super_blocks = k / QK_K;
    let row_bytes = super_blocks * Q6_K_BLOCK_BYTES;
    let hi_off = Carrier::Q6.plane_b_off(m as u32, k as u32) as usize; // the high plane follows plane A
    let mut words = vec![0u32; Carrier::Q6.code_words_per_row(k as u32) as usize * m];
    let mut dm = vec![0u32; m * blocks];
    // The decode face: the same `(sc_a, sc_b)` bytes and the same f16 `d`, re-laid as the Q4_K
    // two-level chart — one code pair per (block, row) with two rows per word, one f16 `d` per
    // (super-block, row). Unlike Q4_K nothing is multiplied or rounded: `d` is the checkpoint's
    // f16 and the pair is folded into the integer dot, so decode reproduces `dm` bit for bit
    // while reading 2.5 B per 32-block instead of 4. `DEC_Q6SUP=0` is the control arm.
    let q6sup = !std::env::var_os("DEC_Q6SUP").is_some_and(|v| v == "0");
    let mut qsub = if q6sup {
        vec![0u8; m * blocks * 2]
    } else {
        Vec::new()
    };
    let mut qsup = if q6sup {
        vec![0u16; m * super_blocks * 2]
    } else {
        Vec::new()
    };

    for r in 0..m {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        for sb in 0..super_blocks {
            let blk = &row[sb * Q6_K_BLOCK_BYTES..(sb + 1) * Q6_K_BLOCK_BYTES];
            let d = q6_k_d(blk)?;
            let scales = q6_k_scales(blk)?;
            let codes = q6_k_codes(blk)?;
            if q6sup {
                qsup[(r * super_blocks + sb) * 2] = d;
            }
            for t in 0..8 {
                let b = sb * 8 + t;
                dm[b * m + r] = (d as u32)
                    | ((scales[2 * t] as u8 as u32) << 16)
                    | ((scales[2 * t + 1] as u8 as u32) << 24);
                if q6sup {
                    qsub[(r * blocks + b) * 2] = scales[2 * t] as u8;
                    qsub[(r * blocks + b) * 2 + 1] = scales[2 * t + 1] as u8;
                }
                for j in 0..32 {
                    let u = (i32::from(codes[t * 32 + j]) + 32) as u32; // 0..63
                    let kk = b * 32 + j;
                    words[(kk / pack) * m + r] |= (u & 0xF) << ((kk % pack) as u32 * 4);
                    let p = (j >> 3) * 2 + (j & 1);
                    let bit = (((j >> 1) & 3) * 8 + 2 * (p & 3)) as u32;
                    words[hi_off + (2 * b + (p >> 2)) * m + r] |= ((u >> 4) & 0x3) << bit;
                }
            }
        }
    }

    let tldm = if q6sup {
        let (sub, sup) = crate::gpu::simt::q4_sub8_gpu_chart(&qsub, &qsup, m, blocks);
        crate::gpu::nn::two_level_chart_buffer(&sub, &sup)
    } else {
        Vec::new()
    };

    Ok(Proj {
        dmf: dmf_of(&dm),
        qsub,
        qsup,
        tldm,
        words,
        dm,
        cpu: Vec::new(),
        m,
        k,
    })
}

/// Pack a Q4_K tensor directly from raw GGUF bytes into the DP4A k-packed chart (Carrier::Q4).
pub fn pack_q4_k_raw(
    raw: &[u8],
    m: usize,
    k: usize,
    mirror: bool,
) -> Result<Proj, crate::format::quant::QuantError> {
    pack_q4_k_raw_face(raw, m, k, mirror, false)
}

/// [`pack_q4_k_raw`] with the **two-level scale face** built as well: `qsub`/`qsup` and the GPU
/// buffer decode binds (`tldm`), against the same `words` and the same single-level `dm`.
///
/// The face stores one `(d_code, min_code)` byte pair per (block, row) — the 6-bit Q4_K sub-block
/// scale and min codes — plus one f16 `(d, dmin)` pair per super-block. Decode reconstructs
/// `d_block = f16(d) · code` and `lo_block = -(f16(dmin) · min_code)` in f32, which is exactly the
/// product llama.cpp's dequantiser forms: the face is a repack of the raw Q4_K scale stream, not a
/// requantisation, so no value changes. 2 bytes per 32-block plus 4 per 256 is **0.375
/// bits/weight** of scales against the single-level face's 1.0. `dm` stays the single-level face
/// for prefill and the CPU reference.
pub fn pack_q4_k_raw_two_level(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    pack_q4_k_raw_face(raw, m, k, false, true)
}

fn pack_q4_k_raw_face(
    raw: &[u8],
    m: usize,
    k: usize,
    mirror: bool,
    two_level: bool,
) -> Result<Proj, crate::format::quant::QuantError> {
    assert!(k % 32 == 0, "chart carriers need k % 32 == 0");
    let pack = 8usize; // Carrier::Q4.pack()
    let width = 4u32;
    let blocks = k / 32;
    let (qk, bb) = crate::format::quant::block_geom(crate::format::quant::GGML_TYPE_Q4_K)
        .expect("Q4_K block geom");
    let blocks_per_row = k.div_ceil(qk);
    let row_bytes = blocks_per_row * bb;

    let mut words = vec![0u32; (k / pack) * m];
    let mut dm = vec![0u32; m * blocks];
    let mut cpu = vec![0f32; if mirror { m * k } else { 0 }];
    // The two-level face keeps the raw 6-bit Q4_K codes and the super-block f16 (d, dmin), so it
    // is built here, where those values already are, rather than re-derived from the rounded `dm`.
    let mut qsub = if two_level {
        vec![0u8; m * blocks * 2]
    } else {
        Vec::new()
    };
    let mut qsup = if two_level {
        vec![0u16; m * blocks_per_row * 2]
    } else {
        Vec::new()
    };

    for r in 0..m {
        let row_slice = &raw[r * row_bytes..(r + 1) * row_bytes];
        for super_b in 0..blocks_per_row {
            let blk = &row_slice[super_b * bb..(super_b + 1) * bb];
            let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
            let dmin_bits = u16::from_le_bytes([blk[2], blk[3]]);
            let d = f16_to_f32(d_bits);
            let dmin = f16_to_f32(dmin_bits);
            let pairs = crate::format::quant::q4_k_scale_mins(blk)?;
            let codes = crate::format::quant::q4_k_codes(blk)?;
            if two_level {
                qsup[(r * blocks_per_row + super_b) * 2] = d_bits;
                qsup[(r * blocks_per_row + super_b) * 2 + 1] = dmin_bits;
            }

            for sub_b in 0..8 {
                let b_32 = super_b * 8 + sub_b;
                if b_32 >= blocks {
                    break;
                }
                let (sl, ml) = pairs[sub_b];
                let is_high = (sub_b % 2) == 1;
                let pair_b = sub_b / 2;
                let d_sub = d * f32::from(sl);
                let m_sub = dmin * f32::from(ml);
                let lo_sub = -m_sub;

                let d16 = f16_to_f32(f32_to_f16(d_sub));
                let lo16 = f16_to_f32(f32_to_f16(lo_sub));
                let dm_idx = b_32 * m + r;
                dm[dm_idx] = (f32_to_f16(d16) as u32) | ((f32_to_f16(lo16) as u32) << 16);
                if two_level {
                    qsub[(r * blocks + b_32) * 2] = sl;
                    qsub[(r * blocks + b_32) * 2 + 1] = ml;
                }

                let code_offset = 64 * pair_b + if is_high { 32 } else { 0 };
                for j in 0..32 {
                    let q = codes[code_offset + j] as u32;
                    let kk = b_32 * 32 + j;
                    words[(kk / pack) * m + r] |= q << ((kk % pack) as u32 * width);
                    if mirror {
                        cpu[r * k + kk] = d16 * (q as f32) + lo16;
                    }
                }
            }
        }
    }

    let tldm = if two_level {
        let (sub, sup) = crate::gpu::simt::q4_sub8_gpu_chart(&qsub, &qsup, m, blocks);
        crate::gpu::nn::two_level_chart_buffer(&sub, &sup)
    } else {
        Vec::new()
    };

    Ok(Proj {
        dmf: dmf_of(&dm),
        qsub,
        qsup,
        tldm,
        words,
        dm,
        cpu,
        m,
        k,
    })
}

/// Pack ONE projection from a GGUF file via apeiron's own loader (`nous/src/format/gguf.rs`).
pub fn pack_gguf_tensor(gguf: &Gguf, tensor_name: &str) -> Result<Proj, GgufError> {
    let t = gguf
        .header
        .tensor(tensor_name)
        .ok_or_else(|| GgufError::MissingTensor(tensor_name.to_string()))?;
    pack_tensor_desc(gguf, t)
}

/// Pack a projection described by [`TensorDesc`] via apeiron's own loader.
pub fn pack_tensor_desc(gguf: &Gguf, desc: &TensorDesc) -> Result<Proj, GgufError> {
    let k = desc.dims.first().copied().unwrap_or(0) as usize;
    let m = desc.dims.get(1).copied().unwrap_or(1) as usize;
    let raw = gguf.tensor_bytes(desc)?;
    if desc.ggml_type == crate::format::quant::GGML_TYPE_Q4_K {
        pack_q4_k_raw(&raw, m, k, false).map_err(GgufError::Quant)
    } else {
        let name_str = String::from_utf8_lossy(&desc.name);
        let weights = gguf.dequant(&name_str)?;
        Ok(pack_proj_f32(Carrier::Q4, &[&weights], k, false))
    }
}

#[cfg(test)]
mod tests {
    use crate::format::gguf::Gguf;
    use crate::format::quant::{
        f16_to_f32, q5_0_codes, q5_0_d, GGML_TYPE_Q5_0, Q5_0_BLOCK_BYTES, Q5_0_QK,
    };
    use crate::gpu::simt::Carrier;

    const QWEN05B_PATH: &str = "models/gguf/qwen05b-Q4_K_M.gguf";

    /// [`Carrier::Q5`]'s two-plane chart must reproduce the crate's own Q5_0 dequantizer
    /// bit-for-bit, over every element of a real Q5_0 tensor.
    #[test]
    fn q5_0_chart_is_exact() {
        let Some(path) = crate::engine::testdata::model_path(QWEN05B_PATH) else {
            eprintln!("skip q5_0_chart_is_exact: {QWEN05B_PATH} absent");
            return;
        };
        let gguf = Gguf::open(&path).expect("open qwen05b");
        let t = gguf
            .header
            .tensor("blk.0.ffn_gate.weight")
            .expect("blk.0.ffn_gate.weight")
            .clone();
        assert_eq!(t.ggml_type, GGML_TYPE_Q5_0, "gate tensor is Q5_0");
        let k = usize::try_from(t.dims[0]).expect("k fits usize");
        let m = usize::try_from(t.dims[1]).expect("m fits usize");
        let raw = gguf.tensor_bytes(&t).expect("gate tensor bytes");
        let p = super::pack_q5_0_raw(&raw, m, k).expect("pack_q5_0_raw");

        assert_eq!(
            p.words.len(),
            Carrier::Q5.code_words_per_row(k as u32) as usize * m,
            "word count is code_words_per_row(k)·m"
        );
        let pack = Carrier::Q5.pack() as usize;
        let hi_off = Carrier::Q5.plane_b_off(m as u32, k as u32) as usize;
        let row_bytes = k.div_ceil(Q5_0_QK) * Q5_0_BLOCK_BYTES;

        let mut checked = 0usize;
        for r in 0..m {
            let row = &raw[r * row_bytes..(r + 1) * row_bytes];
            for b in 0..k / 32 {
                let blk = &row[b * Q5_0_BLOCK_BYTES..(b + 1) * Q5_0_BLOCK_BYTES];
                let want_d = f16_to_f32(q5_0_d(blk).expect("q5_0_d"));
                let codes = q5_0_codes(blk).expect("q5_0_codes");
                let dmw = p.dm[b * m + r];
                let d = f16_to_f32((dmw & 0xffff) as u16);
                let lo = f16_to_f32((dmw >> 16) as u16);
                for j in 0..32 {
                    let kk = b * 32 + j;
                    let nib = (p.words[(kk / pack) * m + r] >> ((kk % pack) as u32 * 4)) & 0xF;
                    // The permuted plane-B bit for code j, stated independently of the packer.
                    let bit = (j >> 3) * 8 + (j & 1) * 4 + ((j >> 1) & 3);
                    let hi = (p.words[hi_off + b * m + r] >> bit) & 1;
                    let q = nib | (hi << 4);
                    let got = d * (q as f32) + lo;
                    let want = want_d * f32::from(codes[j]);
                    // The fold is exact: `d·q + lo` and `d·(q−16)` differ only in the SIGN OF ZERO
                    // (for `d < 0`, `q = 16` the fold gives `+0.0` and the product `−0.0`; IEEE `==`
                    // equates them and no other value differs). Compare bits, canonicalizing that
                    // one non-value difference.
                    assert!(
                        got.to_bits() == want.to_bits() || (got == 0.0 && want == 0.0),
                        "chart weight mismatch r={r} b={b} j={j}: got {got} ({:#010x}) want \
{want} ({:#010x})",
                        got.to_bits(),
                        want.to_bits()
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, m * k, "every element decoded");
    }

    /// [`Carrier::Q6`]'s two-plane chart must reproduce the crate's own Q6_K dequantizer bit-for-bit,
    /// over every element of a real Q6_K tensor.
    #[test]
    fn q6_k_chart_is_exact() {
        use crate::format::quant::{dequant_q6_k_block, GGML_TYPE_Q6_K, Q6_K_BLOCK_BYTES, QK_K};
        let Some(path) = crate::engine::testdata::model_path(QWEN05B_PATH) else {
            eprintln!("skip q6_k_chart_is_exact: {QWEN05B_PATH} absent");
            return;
        };
        let gguf = Gguf::open(&path).expect("open qwen05b");
        // The FIRST `blk.N.ffn_down.weight` stored as Q6_K (ggml_type 14).
        let (name, t) = (0..256)
            .find_map(|i| {
                let name = format!("blk.{i}.ffn_down.weight");
                gguf.header
                    .tensor(&name)
                    .filter(|t| t.ggml_type == GGML_TYPE_Q6_K)
                    .map(|t| (name, t.clone()))
            })
            .expect("a Q6_K ffn_down tensor");
        let k = usize::try_from(t.dims[0]).expect("k fits usize");
        let m = usize::try_from(t.dims[1]).expect("m fits usize");
        let raw = gguf.tensor_bytes(&t).expect("ffn_down tensor bytes");
        let p = super::pack_q6_k_raw(&raw, m, k).expect("pack_q6_k_raw");

        assert_eq!(
            p.words.len(),
            Carrier::Q6.code_words_per_row(k as u32) as usize * m,
            "word count is code_words_per_row(k)·m"
        );
        let pack = Carrier::Q6.pack() as usize;
        let hi_off = Carrier::Q6.plane_b_off(m as u32, k as u32) as usize;
        let row_bytes = (k / QK_K) * Q6_K_BLOCK_BYTES;

        let mut checked = 0usize;
        for r in 0..m {
            let row = &raw[r * row_bytes..(r + 1) * row_bytes];
            for sb in 0..k / QK_K {
                let blk = &row[sb * Q6_K_BLOCK_BYTES..(sb + 1) * Q6_K_BLOCK_BYTES];
                let mut want = [0f32; QK_K];
                dequant_q6_k_block(blk, &mut want).expect("dequant_q6_k_block");
                for t32 in 0..8 {
                    let b = sb * 8 + t32;
                    let dmw = p.dm[b * m + r];
                    let d = f16_to_f32((dmw & 0xffff) as u16);
                    let sc_a = ((dmw >> 16) & 0xff) as u8 as i8;
                    let sc_b = ((dmw >> 24) & 0xff) as u8 as i8;
                    // The decode face is a permutation of `dm`: the same f16 `d` per super-block
                    // and the same `(sc_a, sc_b)` byte pair per block, at the Q4_K face's offsets.
                    if !p.tldm.is_empty() {
                        let blocks = k / 32;
                        let mrow = m.div_ceil(2);
                        let sub = (p.tldm[b * mrow + r / 2] >> (16 * (r & 1))) & 0xffff;
                        assert_eq!(sub, (dmw >> 16) & 0xffff, "two-level sub pair r={r} b={b}");
                        assert_eq!(
                            p.tldm[blocks * mrow + sb * m + r] & 0xffff,
                            dmw & 0xffff,
                            "two-level d r={r} sb={sb}"
                        );
                    }
                    for j in 0..32 {
                        let kk = b * 32 + j;
                        let nib = (p.words[(kk / pack) * m + r] >> ((kk % pack) as u32 * 4)) & 0xF;
                        // The permuted plane-B pair for code j, stated independently of the packer.
                        let phase = (j >> 3) * 2 + (j & 1);
                        let bit = ((j >> 1) & 3) * 8 + 2 * (phase & 3);
                        let hi = (p.words[hi_off + (2 * b + (phase >> 2)) * m + r] >> bit) & 0x3;
                        let u = nib | (hi << 4);
                        let sc_h = if j < 16 { sc_a } else { sc_b };
                        let got = (d * f32::from(sc_h)) * ((u as i32 - 32) as f32);
                        let want_v = want[t32 * 32 + j];
                        assert!(
                            got.to_bits() == want_v.to_bits(),
                            "chart weight mismatch r={r} sb={sb} t={t32} j={j}: got {got} \
({:#010x}) want {want_v} ({:#010x})",
                            got.to_bits(),
                            want_v.to_bits()
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, m * k, "every element decoded");
        println!("q6_k_chart_is_exact: {name} m={m} k={k} elements={checked}");
    }

    /// **The two-level face decodes to the single-level `dm` WORD, not merely near it.** The kernel
    /// computes `f16(f16(sup)·code)` and `-f16(f16(sup_hi)·min_code)`, and `dm` stores exactly
    /// those f16 products. Equality is the requirement: a face that is one ulp off flips the 7B
    /// greedy text at step 2 under `DEC_TL=1`, which is how the first (lossy) face was rejected.
    #[test]
    fn two_level_face_reconstructs_llama_cpp_scales_exactly() {
        let Some(path) = crate::engine::testdata::model_path(QWEN05B_PATH) else {
            eprintln!(
                "skip two_level_face_reconstructs_llama_cpp_scales_exactly: {QWEN05B_PATH} absent"
            );
            return;
        };
        let gguf = Gguf::open(&path).expect("open qwen05b");
        // The pack mixes Q4_K with Q5_0/Q6_K, so take the first Q4_K tensor with a whole number of
        // 256-value super-blocks rather than naming one that a different pack may encode otherwise.
        let t = gguf
            .header
            .tensors
            .iter()
            .find(|t| {
                t.ggml_type == crate::format::quant::GGML_TYPE_Q4_K
                    && t.dims.len() == 2
                    && t.dims[0] % 256 == 0
            })
            .expect("a 2-D Q4_K tensor with k % 256 == 0")
            .clone();
        let k = usize::try_from(t.dims[0]).expect("k fits usize");
        let m = usize::try_from(t.dims[1]).expect("m fits usize");
        let raw = gguf.tensor_bytes(&t).expect("attn_q bytes");
        let p = super::pack_q4_k_raw_two_level(&raw, m, k).expect("pack_q4_k_raw_two_level");
        assert!(super::tl_face(&p), "the packed projection carries the face");

        let blocks = k / 32;
        let sblocks = blocks.div_ceil(8);
        let mrow = m.div_ceil(2);
        assert_eq!(
            p.qsub.len(),
            m * blocks * 2,
            "one code pair per (row, block)"
        );
        assert_eq!(
            p.qsup.len(),
            m * sblocks * 2,
            "one f16 pair per (row, super-block)"
        );
        assert_eq!(p.tldm.len(), blocks * mrow + sblocks * m, "sub then sup");
        let (qk, bb) = crate::format::quant::block_geom(crate::format::quant::GGML_TYPE_Q4_K)
            .expect("Q4_K block geom");
        let row_bytes = k.div_ceil(qk) * bb;

        for r in 0..m {
            let row = &raw[r * row_bytes..(r + 1) * row_bytes];
            for sb in 0..k.div_ceil(qk) {
                let blk = &row[sb * bb..(sb + 1) * bb];
                let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                let dmin_bits = u16::from_le_bytes([blk[2], blk[3]]);
                let pairs = crate::format::quant::q4_k_scale_mins(blk).expect("scale mins");
                let supw = p.tldm[blocks * mrow + sb * m + r];
                assert_eq!(supw & 0xffff, u32::from(d_bits), "d at r={r} sb={sb}");
                assert_eq!(supw >> 16, u32::from(dmin_bits), "dmin at r={r} sb={sb}");
                let d_sup = f16_to_f32((supw & 0xffff) as u16);
                let dmin_sup = f16_to_f32((supw >> 16) as u16);
                for sub_b in 0..8 {
                    let b = sb * 8 + sub_b;
                    if b >= blocks {
                        break;
                    }
                    let (sl, ml) = pairs[sub_b];
                    let word = p.tldm[b * mrow + r / 2];
                    let half = (word >> (16 * (r & 1))) & 0xffff;
                    assert_eq!(half & 0xff, u32::from(sl), "code at r={r} b={b}");
                    assert_eq!(half >> 8, u32::from(ml), "min code at r={r} b={b}");
                    // the kernel's decode: round each f32 product to f16, negate the min
                    let d16 = super::f32_to_f16(d_sup * f32::from(sl));
                    let m16 = super::f32_to_f16(-(dmin_sup * f32::from(ml)));
                    let got = u32::from(d16) | (u32::from(m16) << 16);
                    assert_eq!(
                        got,
                        p.dm[b * m + r],
                        "decoded word at r={r} b={b}: the compressed face must equal `dm`"
                    );
                }
            }
        }
    }
}

/// Pack a row-concatenation of ALL-`IQ4_XS` tensors from raw GGUF bytes, keeping the stored block
/// as the carrier: the Q4 nibble plane in `words`, and `dm = f16(d) | sub<<16 | sub<<24` (the
/// signed 6-bit sub-scale in both halves, so the coopmat integer-ring combine is the block's
/// 32-lane dot). No f32 weight is formed, and no f32 scale pair: the kernels read this word.
pub fn pack_iq4_xs_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    use crate::format::quant::{
        iq4_xs_codes, iq4_xs_d, iq4_xs_scales, QuantError, GGML_TYPE_IQ4_XS, IQ4_XS_BLOCK_BYTES,
        QK_K,
    };
    if k % QK_K != 0 {
        return Err(QuantError::UnknownType(GGML_TYPE_IQ4_XS));
    }
    let blocks = k / 32;
    let super_blocks = k / QK_K;
    let row_bytes = super_blocks * IQ4_XS_BLOCK_BYTES;
    // A short payload refuses with the crate's own error: `m·row_bytes` stored bytes are read.
    let need = m.checked_mul(row_bytes).ok_or(QuantError::LengthOverflow)?;
    if raw.len() < need {
        return Err(QuantError::Truncated {
            need,
            have: raw.len(),
        });
    }
    let mut words = vec![0u32; (k / 8) * m];
    let mut dm = vec![0u32; m * blocks];
    for r in 0..m {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        for sb in 0..super_blocks {
            let blk = &row[sb * IQ4_XS_BLOCK_BYTES..(sb + 1) * IQ4_XS_BLOCK_BYTES];
            let d = f16_to_f32(iq4_xs_d(blk)?);
            let scales = iq4_xs_scales(blk)?;
            let codes = iq4_xs_codes(blk)?;
            for ib in 0..8 {
                let b = sb * 8 + ib;
                let sub = scales[ib] as i8;
                dm[b * m + r] = (u32::from(f32_to_f16(d)) & 0xffff)
                    | (u32::from(sub as u8) << 16)
                    | (u32::from(sub as u8) << 24);
                for j in 0..32 {
                    let kk = b * 32 + j;
                    words[(kk / 8) * m + r] |=
                        u32::from(codes[ib * 32 + j]) << ((kk % 8) as u32 * 4);
                }
            }
        }
    }
    Ok(Proj {
        dmf: Vec::new(),
        qsub: Vec::new(),
        qsup: Vec::new(),
        tldm: Vec::new(),
        words,
        dm,
        cpu: Vec::new(),
        m,
        k,
    })
}

/// Pack a row-concatenation of ALL-`IQ4_NL` tensors from raw GGUF bytes: the same nibble plane and
/// `dm = f16(d) | 1<<16 | 1<<24` (unit sub-scale, so the integer-ring combine is the plain dot).
pub fn pack_iq4_nl_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    use crate::format::quant::{iq4_nl_codes, iq4_nl_d, QuantError, IQ4_NL_BLOCK_BYTES, IQ4_NL_QK};
    assert!(k % 32 == 0, "chart carriers need k % 32 == 0");
    let blocks = k / 32;
    let blocks_per_row = k.div_ceil(IQ4_NL_QK);
    let row_bytes = blocks_per_row * IQ4_NL_BLOCK_BYTES;
    // A short payload refuses with the crate's own error: `m·row_bytes` stored bytes are read.
    let need = m.checked_mul(row_bytes).ok_or(QuantError::LengthOverflow)?;
    if raw.len() < need {
        return Err(QuantError::Truncated {
            need,
            have: raw.len(),
        });
    }
    let mut words = vec![0u32; (k / 8) * m];
    let mut dm = vec![0u32; m * blocks];
    for r in 0..m {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..blocks {
            let blk = &row[b * IQ4_NL_BLOCK_BYTES..(b + 1) * IQ4_NL_BLOCK_BYTES];
            let d = f16_to_f32(iq4_nl_d(blk)?);
            let codes = iq4_nl_codes(blk)?;
            dm[b * m + r] = (u32::from(f32_to_f16(d)) & 0xffff) | (1u32 << 16) | (1u32 << 24);
            for j in 0..32 {
                let kk = b * 32 + j;
                words[(kk / 8) * m + r] |= u32::from(codes[j]) << ((kk % 8) as u32 * 4);
            }
        }
    }
    Ok(Proj {
        dmf: Vec::new(),
        qsub: Vec::new(),
        qsup: Vec::new(),
        tldm: Vec::new(),
        words,
        dm,
        cpu: Vec::new(),
        m,
        k,
    })
}

/// Pack a row-concatenation of ALL-`IQ2_XXS` tensors from raw GGUF bytes, keeping the stored
/// fields as the carrier: per 32-lane block `A = aux32[0]` (the four 8-bit lattice indices) at
/// chunk `2b`, `B = aux32[1]` (the four 7-bit sign indices, the 4-bit scale code in bits 28..31)
/// at chunk `2b+1`, and `dm = f16(d)` — the scale code is read in-kernel from `B`. No `f32`
/// weight is formed, and no `f32` scale pair: the kernels read these words.
pub fn pack_iq2_xxs_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    pack_iq_raw(crate::format::quant::GGML_TYPE_IQ2_XXS, raw, m, k)
}

/// Pack a row-concatenation of ALL-`IQ2_XS` tensors: per block `A = qs[4b+0] | qs[4b+1]<<16`,
/// `B = qs[4b+2] | qs[4b+3]<<16` (each `uint16` a 9-bit lattice index and a 7-bit sign index),
/// `dm = f16(d) | scales[b]<<16` (two 4-bit scale codes).
pub fn pack_iq2_xs_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    pack_iq_raw(crate::format::quant::GGML_TYPE_IQ2_XS, raw, m, k)
}

/// Pack a row-concatenation of ALL-`IQ2_S` tensors: per block `A` = the four low-8 index bytes,
/// `B` = the four raw sign bytes, `dm = f16(d) | scales[b]<<16 | qh[b]<<24` (the 2 high index
/// bits of every group ride `qh`).
pub fn pack_iq2_s_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    pack_iq_raw(crate::format::quant::GGML_TYPE_IQ2_S, raw, m, k)
}

/// Pack a row-concatenation of ALL-`IQ1_S` tensors: per block ONE word, the four low-8 index
/// bytes, and `dm = f16(d) | qh[b]<<16` (three 3-bit high-index fields, the 3-bit scale code in
/// bits 12..14 and the delta sign in bit 15 of `qh`).
pub fn pack_iq1_s_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    pack_iq_raw(crate::format::quant::GGML_TYPE_IQ1_S, raw, m, k)
}

/// Pack a row-concatenation of ALL-`IQ3_XXS` tensors: per block `A` = the four 8-lane groups'
/// FIRST 4-lane lattice entries (`qs[8b + 2l]`, byte `l`), `B` = their second entries
/// (`qs[8b + 2l + 1]`), `C` = the sign/scale word (four 7-bit sign indices, the 4-bit scale code in
/// bits 28..31), `dm = f16(d)`.
pub fn pack_iq3_xxs_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    pack_iq_raw(crate::format::quant::GGML_TYPE_IQ3_XXS, raw, m, k)
}

/// Pack a row-concatenation of ALL-`IQ3_S` tensors: per block `A` = the groups' first lattice
/// entries (`qs[8b + 2l]`), `B` = their second entries (`qs[8b + 2l + 1]`), `C` = the four raw
/// sign bytes, `dm = f16(d) | scale nibble<<16 | qh[b]<<24` (the ninth index bit of entry `e`
/// rides bit `e` of `qh`).
pub fn pack_iq3_s_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    pack_iq_raw(crate::format::quant::GGML_TYPE_IQ3_S, raw, m, k)
}

/// Pack a row-concatenation of ALL-`IQ1_M` tensors: per block `A` = the four low-8 index bytes,
/// `B = qh[b] | sc0<<16 | sc1<<19` (the two 3-bit scale codes of the sub-block beside its `qh`
/// word: three high-index fields and the two delta signs), `dm = f16(d)` as the format reader
/// assembles it from the `scales` nibbles (copied as bits).
pub fn pack_iq1_m_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    pack_iq_raw(crate::format::quant::GGML_TYPE_IQ1_M, raw, m, k)
}

/// The one packer behind the seven IQ raw packers: the stored fields of each 256-weight block
/// re-laid into `Carrier::words_per_block()` u32 per 32-lane block (`A`, then `B`, then `C`) in the
/// k-packed `(chunk·m + r)` order and one `dm` word per (block, row). Byte, 16-bit and nibble
/// shuffles only: the `f16 d` is copied as its bits, no scale is computed, and the lattice is
/// never consulted — the kernel derives its view in-kernel.
fn pack_iq_raw(
    t: u32,
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    use crate::format::quant::{
        block_geom, iq1_m_qh, iq1_m_qs, iq1_m_scale_codes, iq1_s_qh, iq1_s_qs, iq2_s_qh, iq2_s_qs,
        iq2_s_scales, iq2_xs_qs, iq2_xs_scales, iq2_xxs_aux, iq3_s_qh, iq3_s_qs, iq3_s_scales,
        iq3_s_signs, iq3_xxs_aux, iq3_xxs_qs, QuantError, IQ3_GROUPS,
    };
    let (qk, bb) = block_geom(t).ok_or(QuantError::UnknownType(t))?;
    if k % qk != 0 {
        return Err(QuantError::UnknownType(t));
    }
    let blocks = k / 32;
    let super_blocks = k / qk;
    let wpb = match t {
        crate::format::quant::GGML_TYPE_IQ1_S => 1usize,
        crate::format::quant::GGML_TYPE_IQ3_XXS | crate::format::quant::GGML_TYPE_IQ3_S => 3,
        _ => 2,
    };
    let row_bytes = super_blocks
        .checked_mul(bb)
        .ok_or(QuantError::LengthOverflow)?;
    // A short payload refuses with the crate's own error: `m·row_bytes` stored bytes are read.
    let need = m.checked_mul(row_bytes).ok_or(QuantError::LengthOverflow)?;
    if raw.len() < need {
        return Err(QuantError::Truncated {
            need,
            have: raw.len(),
        });
    }
    let mut words = vec![0u32; blocks * wpb * m];
    let mut dm = vec![0u32; m * blocks];
    for r in 0..m {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        for sb in 0..super_blocks {
            let blk = &row[sb * bb..(sb + 1) * bb];
            let d = u32::from(crate::format::quant::iq_d(t, blk)?);
            for ib in 0..IQ3_GROUPS {
                let b = sb * IQ3_GROUPS + ib;
                let (a, bword, cword, dmw) = match t {
                    crate::format::quant::GGML_TYPE_IQ2_XXS => {
                        let aux = iq2_xxs_aux(blk)?[ib];
                        (aux[0], aux[1], 0, d)
                    }
                    crate::format::quant::GGML_TYPE_IQ2_XS => {
                        let qs = iq2_xs_qs(blk)?;
                        let sc = iq2_xs_scales(blk)?[ib];
                        (
                            u32::from(qs[4 * ib]) | (u32::from(qs[4 * ib + 1]) << 16),
                            u32::from(qs[4 * ib + 2]) | (u32::from(qs[4 * ib + 3]) << 16),
                            0,
                            d | (u32::from(sc) << 16),
                        )
                    }
                    crate::format::quant::GGML_TYPE_IQ2_S => {
                        let qs = iq2_s_qs(blk)?;
                        let qh = iq2_s_qh(blk)?[ib];
                        let sc = iq2_s_scales(blk)?[ib];
                        (
                            u32::from_le_bytes([
                                qs[4 * ib],
                                qs[4 * ib + 1],
                                qs[4 * ib + 2],
                                qs[4 * ib + 3],
                            ]),
                            u32::from_le_bytes([
                                qs[32 + 4 * ib],
                                qs[32 + 4 * ib + 1],
                                qs[32 + 4 * ib + 2],
                                qs[32 + 4 * ib + 3],
                            ]),
                            0,
                            d | (u32::from(sc) << 16) | (u32::from(qh) << 24),
                        )
                    }
                    crate::format::quant::GGML_TYPE_IQ1_S => {
                        let qs = iq1_s_qs(blk)?;
                        let qh = iq1_s_qh(blk)?[ib];
                        (
                            u32::from_le_bytes([
                                qs[4 * ib],
                                qs[4 * ib + 1],
                                qs[4 * ib + 2],
                                qs[4 * ib + 3],
                            ]),
                            0,
                            0,
                            d | (u32::from(qh) << 16),
                        )
                    }
                    crate::format::quant::GGML_TYPE_IQ3_XXS => {
                        // group l's two 4-lane entries: the first (lanes 8l..8l+3) is byte l of
                        // A, the second (lanes 8l+4..8l+7) byte l of B; the sign/scale word in C
                        let qs = iq3_xxs_qs(blk)?;
                        let aux = iq3_xxs_aux(blk)?[ib];
                        (
                            u32::from_le_bytes([
                                qs[8 * ib],
                                qs[8 * ib + 2],
                                qs[8 * ib + 4],
                                qs[8 * ib + 6],
                            ]),
                            u32::from_le_bytes([
                                qs[8 * ib + 1],
                                qs[8 * ib + 3],
                                qs[8 * ib + 5],
                                qs[8 * ib + 7],
                            ]),
                            aux,
                            d,
                        )
                    }
                    crate::format::quant::GGML_TYPE_IQ3_S => {
                        // the groups' first entries in A, second in B, the four sign bytes in C,
                        // the scale nibble and the ninth index bits in dm
                        let qs = iq3_s_qs(blk)?;
                        let signs = iq3_s_signs(blk)?;
                        let qh = iq3_s_qh(blk)?[ib];
                        let sc = iq3_s_scales(blk)?[ib / 2];
                        let sc = if ib % 2 == 0 { sc & 0xf } else { sc >> 4 };
                        (
                            u32::from_le_bytes([
                                qs[8 * ib],
                                qs[8 * ib + 2],
                                qs[8 * ib + 4],
                                qs[8 * ib + 6],
                            ]),
                            u32::from_le_bytes([
                                qs[8 * ib + 1],
                                qs[8 * ib + 3],
                                qs[8 * ib + 5],
                                qs[8 * ib + 7],
                            ]),
                            u32::from_le_bytes([
                                signs[4 * ib],
                                signs[4 * ib + 1],
                                signs[4 * ib + 2],
                                signs[4 * ib + 3],
                            ]),
                            d | (u32::from(sc) << 16) | (u32::from(qh) << 24),
                        )
                    }
                    _ => {
                        // IQ1_M: the four index bytes in A; qh and the two scale codes in B
                        let qs = iq1_m_qs(blk)?;
                        let qh = iq1_m_qh(blk)?[ib];
                        let sc = iq1_m_scale_codes(blk, ib)?;
                        (
                            u32::from_le_bytes([
                                qs[4 * ib],
                                qs[4 * ib + 1],
                                qs[4 * ib + 2],
                                qs[4 * ib + 3],
                            ]),
                            u32::from(qh) | (u32::from(sc[0]) << 16) | (u32::from(sc[1]) << 19),
                            0,
                            d,
                        )
                    }
                };
                words[wpb * b * m + r] = a;
                if wpb >= 2 {
                    words[(wpb * b + 1) * m + r] = bword;
                }
                if wpb == 3 {
                    words[(wpb * b + 2) * m + r] = cword;
                }
                dm[b * m + r] = dmw;
            }
        }
    }
    Ok(Proj {
        dmf: Vec::new(),
        qsub: Vec::new(),
        qsup: Vec::new(),
        tldm: Vec::new(),
        words,
        dm,
        cpu: Vec::new(),
        m,
        k,
    })
}

/// Pack a row-concatenation of ALL-`Q5_K` tensors from raw GGUF bytes, keeping the stored block
/// as the carrier ([`Carrier::Q5K`], Orca item 728): per (32-lane block, row) SIX u32 in the
/// k-packed `(chunk·m + r)` order the IQ charts use —
///
/// * words `6b + 0 ..= 6b + 3`: the low four bits of the block's 32 codes, 8 per word, 4 bits a
///   lane (Q4's nibble plane, so the DP4A phase loop is Q4's);
/// * word `6b + 4`: the fifth bit of every code, bit `j` = code `j`'s — group `g = 2·pair + h`
///   carries stored `qh[l]` bit `2·pair + h` of weight `l` at bit `l`;
/// * word `6b + 5`: `sc | m << 8`, the block's six-bit `(scale, min)` pair as two bytes (the
///   `get_scale_min_k4` decode of the stored `scales[12]`);
///
/// * `dm[b·m + r] = f16(d) | f16(dmin) << 16`: the super-block's two scales, the K-quant pair.
///
/// Byte and bit shuffles only: the `f16` words are copied as their bits, no scale product is
/// formed and no `f32` weight, `f32` scale pair (`dmf`), CPU mirror or two-level face exists. The
/// chart's FACE — `d_b = f32(f16 d)·sc`, `lo_b = −(f32(f16 dmin)·m)`, `w = d_b·q + lo_b` — is
/// llama.cpp's `dequantize_row_q5_K` bit for bit (`d_b`, `lo_b` and `d_b·q` are exact `f32`: an
/// `f16` times a six-bit integer, times a five-bit code; `a − b` is `a + (−b)` in IEEE).
///
/// Temporal cost: O(m·k) — one nibble write, one bit write and one `dm`/scale word per block.
/// Spatial footprint: `(k/32)·6·m` u32 code words plus `(k/32)·m` `dm` words (28 B per 32-block:
/// 0.875 B/w against the stored 0.6875).
///
/// `k` must be a whole number of 256-weight super-blocks; a ragged `k` refuses with
/// `QuantError::UnknownType(GGML_TYPE_Q5_K)` (the super-block-alignment refusal
/// `pack_q6_k_raw` uses), a short payload with `Truncated`.
pub fn pack_q5_k_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    use crate::format::quant::{
        q5_k_d, q5_k_dmin, q5_k_qh, q5_k_qs, q5_k_scale_mins, QuantError, GGML_TYPE_Q5_K,
        Q5_K_BLOCK_BYTES, QK_K,
    };
    if k % QK_K != 0 {
        return Err(QuantError::UnknownType(GGML_TYPE_Q5_K));
    }
    let blocks = k / 32;
    let super_blocks = k / QK_K;
    let row_bytes = super_blocks
        .checked_mul(Q5_K_BLOCK_BYTES)
        .ok_or(QuantError::LengthOverflow)?;
    // A short payload refuses with the crate's own error: `m·row_bytes` stored bytes are read.
    let need = m.checked_mul(row_bytes).ok_or(QuantError::LengthOverflow)?;
    if raw.len() < need {
        return Err(QuantError::Truncated {
            need,
            have: raw.len(),
        });
    }
    let wpb = Carrier::Q5K.words_per_block() as usize;
    let mut words = vec![0u32; blocks * wpb * m];
    let mut dm = vec![0u32; m * blocks];
    for r in 0..m {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        for sb in 0..super_blocks {
            let blk = &row[sb * Q5_K_BLOCK_BYTES..(sb + 1) * Q5_K_BLOCK_BYTES];
            let d = u32::from(q5_k_d(blk)?);
            let dmin = u32::from(q5_k_dmin(blk)?);
            let pairs = q5_k_scale_mins(blk)?;
            let qh = q5_k_qh(blk)?;
            let qs = q5_k_qs(blk)?;
            for g in 0..8 {
                let b = sb * 8 + g;
                dm[b * m + r] = d | (dmin << 16);
                let (sc, mn) = pairs[g];
                words[(wpb * b + 5) * m + r] = u32::from(sc) | (u32::from(mn) << 8);
                let pair = g / 2;
                let h = g % 2;
                let mut hi = 0u32;
                for l in 0..32 {
                    // the stored code: the parity's nibble of `qs[32·pair + l]`, the `qh` bit `2·pair + h`
                    let nib = (qs[32 * pair + l] >> (4 * h)) & 0xF;
                    let bit = (qh[l] >> (2 * pair + h)) & 1;
                    let q = u32::from(nib | (bit << 4)); // 0..31
                    let cj = l / 8;
                    words[(wpb * b + cj) * m + r] |= (q & 0xF) << (4 * (l % 8) as u32);
                    hi |= (q >> 4) << l;
                }
                words[(wpb * b + 4) * m + r] = hi;
            }
        }
    }
    Ok(Proj {
        dmf: Vec::new(),
        qsub: Vec::new(),
        qsup: Vec::new(),
        tldm: Vec::new(),
        words,
        dm,
        cpu: Vec::new(),
        m,
        k,
    })
}

/// The `f16` bits of `−128·d` for a stored `Q8_0` scale `d` (its `f16` bits), or `None` when that
/// offset is not an `f16`. `−128·d` is a power-of-two multiple of `d`, so it is exact whenever it
/// stays in range: a normal `d`, a zero, or a subnormal `d` (the product lands on the subnormal
/// grid below `m < 8` and on a normal above). A `|d| > 511` overflows and a non-finite `d` is no
/// scale; each is `None`, and [`pack_q8_0_raw`] refuses the block rather than serving a rounded
/// offset.
fn q8_0_offset_bits(d_bits: u16) -> Option<u16> {
    let d = f16_to_f32(d_bits);
    let lo = -128.0f32 * d;
    let lo_bits = f32_to_f16(lo);
    (d.is_finite() && f16_to_f32(lo_bits) == lo).then_some(lo_bits)
}

/// Pack a row-concatenation of ALL-`Q8_0` tensors from raw GGUF bytes into the [`Carrier::Q8`]
/// chart, keeping the stored block as the carrier. The 32 signed int8 codes ARE the carrier's
/// unsigned bytes: `u = q + 128` is the stored byte with its sign bit inverted (two's complement
/// plus a bias of 128 is one XOR, `0x80`), four per word in the k-packed `(chunk·m + r)` order
/// [`pack_proj_f32`] emits for `Carrier::Q8`; `dm = f16(d) | f16(−128·d)<<16` with `d` the stored
/// `f16` scale copied as its bits. The chart reconstructs
/// `d·u + (−128·d) = d·q` — llama.cpp `af6528e`'s `dequantize_row_q8_0` (`w = q·d`) — exactly, so
/// the served face is the stored face. A block whose `−128·d` is not an `f16`
/// ([`q8_0_offset_bits`]) is refused with [`crate::format::quant::QuantError::UnknownType`] over
/// `GGML_TYPE_Q8_0`, as the ragged `Q6_K` row is; nothing is rounded. No `f32` weight is formed and
/// no `f32` scale pair: every kernel reads the one `dm` word.
///
/// Temporal cost: O(m·k) — one byte write per code, one `dm` word per block. Spatial footprint:
/// `(k/4)·m` code words plus `(k/32)·m` `dm` words (1 B/w of codes and 0.125 B/w of scale, against
/// the stored 34 B per 32 weights).
pub fn pack_q8_0_raw(
    raw: &[u8],
    m: usize,
    k: usize,
) -> Result<Proj, crate::format::quant::QuantError> {
    use crate::format::quant::{q8_0_codes, QuantError, GGML_TYPE_Q8_0, Q8_0_BLOCK_BYTES, Q8_0_QK};
    if k % Q8_0_QK != 0 {
        return Err(QuantError::UnknownType(GGML_TYPE_Q8_0));
    }
    let blocks = k / 32;
    let row_bytes = blocks
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or(QuantError::LengthOverflow)?;
    // A short payload refuses with the crate's own error: `m·row_bytes` stored bytes are read.
    let need = m.checked_mul(row_bytes).ok_or(QuantError::LengthOverflow)?;
    if raw.len() < need {
        return Err(QuantError::Truncated {
            need,
            have: raw.len(),
        });
    }
    let mut words = vec![0u32; (k / 4) * m];
    let mut dm = vec![0u32; m * blocks];
    for r in 0..m {
        let row = &raw[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..blocks {
            let blk = &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
            let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
            let lo_bits =
                q8_0_offset_bits(d_bits).ok_or(QuantError::UnknownType(GGML_TYPE_Q8_0))?;
            let codes = q8_0_codes(row, b)?;
            dm[b * m + r] = u32::from(d_bits) | (u32::from(lo_bits) << 16);
            for (j, &q) in codes.iter().enumerate() {
                let kk = b * 32 + j;
                words[(kk / 4) * m + r] |= u32::from((q as u8) ^ 0x80) << ((kk % 4) as u32 * 8);
            }
        }
    }
    Ok(Proj {
        dmf: Vec::new(),
        qsub: Vec::new(),
        qsup: Vec::new(),
        tldm: Vec::new(),
        words,
        dm,
        cpu: Vec::new(),
        m,
        k,
    })
}


/// The synthetic `Q5_K` stream of `tools/item726-q5k-synth.py` (the item 726 stream, byte for
/// byte): `blocks` (default 65,536; a multiple of 4,096) `block_q5_K` in which every sub-block
/// position sees every six-bit `(scale, min)` pair, `d`/`dmin` cycle nine finite `f16` values in
/// every pairing, and the `qh`/`qs` bytes come from one LCG (so every five-bit code appears at
/// every lane). Deterministic; the llama.cpp oracle's aggregates over it are pinned in
/// `nous/tests/q5_k_chain_pin.rs`.
pub fn q5_k_synthetic_stream() -> (Vec<u8>, usize) {
    use crate::format::quant::Q5_K_BLOCK_BYTES;
    const BLOCKS: usize = 65_536;
    // d / dmin as f16 bits: 0.5, the smallest subnormal, -1.0, the largest finite, 2^-14 (the
    // smallest normal), 0.33325, -14.0, 1024.0, 1.0
    const D_BITS: [u16; 9] = [
        0x3800, 0x0001, 0xbc00, 0x7bff, 0x0400, 0x3555, 0xcb00, 0x6800, 0x3c00,
    ];
    let mut raw = vec![0u8; BLOCKS * Q5_K_BLOCK_BYTES];
    for (b, blk) in raw.chunks_exact_mut(Q5_K_BLOCK_BYTES).enumerate() {
        blk[0..2].copy_from_slice(&D_BITS[b % 9].to_le_bytes());
        blk[2..4].copy_from_slice(&D_BITS[(b / 9) % 9].to_le_bytes());
        let c = (b & 4095) as u32;
        // `pack_scale_min`: the packing quantize_row_q5_K_impl writes into `scales[12]`
        for j in 0..8usize {
            let (sc, mn) = (((c + j as u32) & 63) as u8, ((c >> 6) & 63) as u8);
            if j < 4 {
                blk[4 + j] = sc;
                blk[4 + j + 4] = mn;
            } else {
                blk[4 + j + 4] = (sc & 0xF) | ((mn & 0xF) << 4);
                blk[4 + j - 4] |= (sc >> 4) << 6;
                blk[4 + j] |= (mn >> 4) << 6;
            }
        }
    }
    let mut s = 0x5ead_5eed_5a5b_1eafu64;
    let mut next = || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (s >> 33) as u8
    };
    for blk in raw.chunks_exact_mut(Q5_K_BLOCK_BYTES) {
        for byte in &mut blk[16..] {
            *byte = next();
        }
    }
    (raw, BLOCKS)
}

#[cfg(test)]
mod q5_k_pack_tests {
    use super::*;
    use crate::format::quant::{
        dequant_q5_k_block, f16_to_f32, q5_k_d, q5_k_dmin, q5_k_qh, q5_k_qs, q5_k_scale_mins,
        QuantError, GGML_TYPE_Q5_K, Q5_K_BLOCK_BYTES,
    };

    /// The chart's FACE of one block for row `r`: `(d·sc_g)·q_j + lo_g` with `d`, `dmin` from the
    /// `dm` word's f16 halves and `(sc_g, m_g)` from the scale word's bytes, `lo_g = −(dmin·m_g)`.
    /// The face is what the kernels reconstruct (the slope in the integer ring, the intercept from
    /// the pair), stated here independently of the packer's loop.
    fn face(p: &Proj, b: usize, r: usize, j: usize) -> f32 {
        let wpb = 6usize;
        let dmw = p.dm[b * p.m + r];
        let d = f16_to_f32(dmw as u16);
        let dmin = f16_to_f32((dmw >> 16) as u16);
        let sw = p.words[(wpb * b + 5) * p.m + r];
        let (sc, mn) = (sw & 0x3F, (sw >> 8) & 0x3F);
        let hi = p.words[(wpb * b + 4) * p.m + r];
        let l = j % 32;
        let nib = (p.words[(wpb * b + l / 8) * p.m + r] >> (4 * (l % 8) as u32)) & 0xF;
        let q = nib | (((hi >> l) & 1) << 4);
        let d_b = d * sc as f32;
        let lo_b = -(dmin * mn as f32);
        d_b * q as f32 + lo_b
    }

    fn sha256(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(bytes);
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// A deterministic stored-block stream: random bytes, `d`/`dmin` cycling four finite `f16`s.
    fn payload(blocks: usize) -> Vec<u8> {
        const D: [u16; 4] = [0x3800, 0x3c00, 0x3400, 0x2c00];
        let mut s = 0x0719u64;
        let mut raw: Vec<u8> = (0..blocks * Q5_K_BLOCK_BYTES)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (s >> 33) as u8
            })
            .collect();
        for b in 0..blocks {
            let o = b * Q5_K_BLOCK_BYTES;
            raw[o..o + 2].copy_from_slice(&D[b % 4].to_le_bytes());
            raw[o + 2..o + 4].copy_from_slice(&D[(b / 4) % 4].to_le_bytes());
        }
        raw
    }

    /// A payload shorter than `m` rows refuses with `Truncated { need, have }`, a width that is not
    /// a whole 256-weight block refuses with `UnknownType(13)`, and an overflowing row count with
    /// `LengthOverflow`.
    #[test]
    fn q5_k_raw_pack_refuses_short_payload_and_ragged_k() {
        let raw = payload(8);
        let need = 2 * 2 * Q5_K_BLOCK_BYTES; // 2 rows of k = 512 = 2 super-blocks each
        assert_eq!(
            pack_q5_k_raw(&raw[..need - 1], 2, 512).err(),
            Some(QuantError::Truncated {
                need,
                have: need - 1
            })
        );
        let p = pack_q5_k_raw(&raw[..need], 2, 512).expect("whole payload packs");
        assert_eq!(p.words.len(), 2 * (512 / 32) * 6);
        assert_eq!(p.dm.len(), 2 * (512 / 32));
        assert_eq!(
            pack_q5_k_raw(&raw[..need], 2, 256 + 32).err(),
            Some(QuantError::UnknownType(GGML_TYPE_Q5_K))
        );
        assert_eq!(
            pack_q5_k_raw(&raw[..need], usize::MAX, 512).err(),
            Some(QuantError::LengthOverflow)
        );
        assert_eq!(
            (p.words.len() / 2) as u32,
            Carrier::Q5K.code_words_per_row(512),
            "the chart is code_words_per_row wide"
        );
        assert_eq!(Carrier::Q5K.words_per_block(), 6);
        assert_eq!(Carrier::Q5K.pack(), 8);
        assert_eq!(Carrier::Q5K.qmask(), 31);
        assert_eq!(Carrier::Q5K.ggml_type(), GGML_TYPE_Q5_K);
        assert_eq!(
            Carrier::Q5K.plane_b_off(7, 512),
            0,
            "per-block words, no plane offset"
        );
        assert!(Carrier::Q5K.is_chart() && !Carrier::Q5K.is_lattice());
        assert_eq!(Carrier::lattice_of_ggml_type(GGML_TYPE_Q5_K), None);
        assert_eq!(Carrier::Q5K.name(), "q5_k");
    }

    /// THE PACK IS THE STORED BLOCK: for every row, super-block and sub-block, the chart's words
    /// and `dm` equal the stored fields re-read through the format accessors (the independent twin
    /// of the packer's shuffles), the pack forms no `f32` face, and the chart's FACE
    /// (`d_b·q + lo_b`, the slope and intercept the kernels reconstruct) is `dequant_q5_k_block` —
    /// llama.cpp's `dequantize_row_q5_K` order — bit for bit on every weight.
    #[test]
    fn q5_k_raw_pack_is_the_stored_block() {
        const M: usize = 3;
        const K: usize = 512;
        let blocks = M * (K / 256);
        let raw = payload(blocks);
        let p = pack_q5_k_raw(&raw, M, K).expect("pack");
        let wpb = 6usize;
        assert_eq!(p.words.len(), M * (K / 32) * wpb, "words_per_block");
        assert!(
            p.cpu.is_empty() && p.dmf.is_empty() && p.tldm.is_empty() && p.qsub.is_empty(),
            "no f32 face"
        );
        assert!(!super::tl_face(&p), "no two-level face");
        assert_eq!(p.served_bytes(), p.words.len() * 4 + p.dm.len() * 4);
        let mut y = [0f32; crate::format::quant::QK_K];
        for r in 0..M {
            let row =
                &raw[r * (K / 256) * Q5_K_BLOCK_BYTES..(r + 1) * (K / 256) * Q5_K_BLOCK_BYTES];
            for sb in 0..K / 256 {
                let blk = &row[sb * Q5_K_BLOCK_BYTES..(sb + 1) * Q5_K_BLOCK_BYTES];
                dequant_q5_k_block(blk, &mut y).expect("the oracle");
                let d = u32::from(q5_k_d(blk).unwrap());
                let dmin = u32::from(q5_k_dmin(blk).unwrap());
                let pairs = q5_k_scale_mins(blk).unwrap();
                let qh = q5_k_qh(blk).unwrap();
                let qs = q5_k_qs(blk).unwrap();
                for g in 0..8 {
                    let b = sb * 8 + g;
                    assert_eq!(p.dm[b * M + r], d | (dmin << 16), "dm r={r} b={b}");
                    assert_eq!(
                        p.words[(wpb * b + 5) * M + r],
                        u32::from(pairs[g].0) | (u32::from(pairs[g].1) << 8),
                        "scale word r={r} b={b}"
                    );
                    // the fifth-bit word, stated from the stored qh: group g = 2·pair + h
                    let (pair, h) = (g / 2, g % 2);
                    let mut hi = 0u32;
                    for l in 0..32 {
                        hi |= u32::from((qh[l] >> (2 * pair + h)) & 1) << l;
                    }
                    assert_eq!(p.words[(wpb * b + 4) * M + r], hi, "high word r={r} b={b}");
                    // the nibble words: the stored parity's nibble of qs
                    for l in 0..32 {
                        let nib = (qs[32 * pair + l] >> (4 * h)) & 0xF;
                        let got =
                            (p.words[(wpb * b + l / 8) * M + r] >> (4 * (l % 8) as u32)) & 0xF;
                        assert_eq!(got, u32::from(nib), "nibble r={r} b={b} l={l}");
                    }
                    // the FACE is the oracle, bit for bit
                    for l in 0..32 {
                        let j = 32 * g + l;
                        let f = face(&p, b, r, j);
                        assert_eq!(
                            f.to_bits(),
                            y[j].to_bits(),
                            "face r={r} b={b} j={j}: got {:e} want {:e}",
                            f,
                            y[j]
                        );
                    }
                }
            }
        }
    }

    /// The synthetic stream is the item 726 stream byte for byte (its sha256 is the oracle's
    /// input): every `(scale, min)` pair at every sub-block position, every five-bit code at every
    /// lane, the 81 `(d, dmin)` pairs; the pack's face is the oracle on every one of its blocks.
    #[test]
    fn q5_k_synthetic_stream_is_the_pinned_stream() {
        let (raw, blocks) = q5_k_synthetic_stream();
        assert_eq!(blocks, 65_536);
        assert_eq!(raw.len(), 65_536 * Q5_K_BLOCK_BYTES);
        assert_eq!(
            sha256(&raw),
            "6aa7f6a6f60b6b29406cf150783114d70051db2f81074b4bc7453f3d53b5bab1",
            "tools/item726-q5k-synth.py writes these bytes"
        );
        // coverage, as the python tool asserts it
        let mut pairs = vec![std::collections::HashSet::new(); 8];
        let mut lanes = vec![std::collections::HashSet::new(); 256];
        let mut dd = std::collections::HashSet::new();
        let codes_of = |blk: &[u8]| {
            let mut codes = [0u8; 256];
            let (qh, qs) = (&blk[16..48], &blk[48..176]);
            for pair in 0..4 {
                for l in 0..32 {
                    codes[64 * pair + l] =
                        (qs[32 * pair + l] & 0xF) | (((qh[l] >> (2 * pair)) & 1) << 4);
                    codes[64 * pair + 32 + l] =
                        (qs[32 * pair + l] >> 4) | (((qh[l] >> (2 * pair + 1)) & 1) << 4);
                }
            }
            codes
        };
        for (b, blk) in raw.chunks_exact(Q5_K_BLOCK_BYTES).enumerate() {
            dd.insert((
                u16::from_le_bytes([blk[0], blk[1]]),
                u16::from_le_bytes([blk[2], blk[3]]),
            ));
            let pairs_b = q5_k_scale_mins(blk).unwrap();
            for g in 0..8 {
                pairs[g].insert(pairs_b[g]);
            }
            for (j, &c) in codes_of(blk).iter().enumerate() {
                lanes[j].insert(c);
            }
            let _ = b;
        }
        assert!(
            pairs.iter().all(|s| s.len() == 4096),
            "every (scale, min) pair"
        );
        assert!(
            lanes.iter().all(|s| s.len() == 32),
            "every code at every lane"
        );
        assert_eq!(dd.len(), 81, "the (d, dmin) pairs");
        // the face over the first 2,048 blocks (8 rows of k = 2048)
        let (rows, k) = (8usize, 2048usize);
        let p = pack_q5_k_raw(&raw[..rows * (k / 256) * Q5_K_BLOCK_BYTES], rows, k).unwrap();
        let mut y = [0f32; 256];
        for r in 0..rows {
            for sb in 0..k / 256 {
                let blk = &raw[(r * (k / 256) + sb) * Q5_K_BLOCK_BYTES
                    ..(r * (k / 256) + sb + 1) * Q5_K_BLOCK_BYTES];
                dequant_q5_k_block(blk, &mut y).unwrap();
                for g in 0..8 {
                    for l in 0..32 {
                        let j = 32 * g + l;
                        assert_eq!(
                            face(&p, sb * 8 + g, r, j).to_bits(),
                            y[j].to_bits(),
                            "r={r} sb={sb} j={j}"
                        );
                    }
                }
            }
        }
    }
}


#[cfg(test)]
mod iq4_pack_tests {
    use super::*;
    use crate::format::quant::{
        dequant_iq4_nl_block, dequant_iq4_xs_block, f16_to_f32, iq4_nl_codes, iq4_xs_codes,
        iq4_xs_scales, QuantError, IQ4_NL_BLOCK_BYTES, IQ4_XS_BLOCK_BYTES, KVALUES_IQ4NL, QK_K,
    };

    /// A deterministic byte stream with each block's f16 scale set to `d_bits`.
    fn payload(blocks: usize, block_bytes: usize, d_bits: u16, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut raw: Vec<u8> = (0..blocks * block_bytes)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (s >> 33) as u8
            })
            .collect();
        for b in 0..blocks {
            raw[b * block_bytes..b * block_bytes + 2].copy_from_slice(&d_bits.to_le_bytes());
        }
        raw
    }

    /// A payload shorter than `m` rows refuses with `Truncated { need, have }` instead of
    /// panicking, and a row count whose byte count overflows refuses with `LengthOverflow`.
    #[test]
    fn iq4_raw_packs_refuse_a_short_payload() {
        let raw = payload(4, IQ4_XS_BLOCK_BYTES, 0x3800, 0x6764);
        // 2 rows of k = 256 need 2 blocks; one byte short refuses
        let need = 2 * IQ4_XS_BLOCK_BYTES;
        assert_eq!(
            pack_iq4_xs_raw(&raw[..need - 1], 2, 256).err(),
            Some(QuantError::Truncated {
                need,
                have: need - 1,
            })
        );
        assert!(pack_iq4_xs_raw(&raw[..need], 2, 256).is_ok());
        // the 18-byte form: 2 rows of k = 32 need 2 blocks
        let nl = payload(2, IQ4_NL_BLOCK_BYTES, 0x3800, 0x4e4c);
        let need = 2 * IQ4_NL_BLOCK_BYTES;
        assert_eq!(
            pack_iq4_nl_raw(&nl[..need - 1], 2, 32).err(),
            Some(QuantError::Truncated {
                need,
                have: need - 1,
            })
        );
        assert!(pack_iq4_nl_raw(&nl, 2, 32).is_ok());
        assert_eq!(
            pack_iq4_nl_raw(&nl, usize::MAX, 32).err(),
            Some(QuantError::LengthOverflow)
        );
    }

    #[test]
    fn iq4_xs_raw_pack_is_the_oracle() {
        const M: usize = 3;
        const K: usize = 512;
        let blocks = M * K / QK_K;
        let raw = payload(blocks, IQ4_XS_BLOCK_BYTES, 0x3800, 0x6764);
        let proj = pack_iq4_xs_raw(&raw, M, K).expect("pack");
        assert_eq!(proj.words.len(), M * K / 8);
        assert_eq!(proj.dm.len(), M * K / 32);
        assert!(
            proj.dmf.is_empty() && proj.cpu.is_empty(),
            "the stored block forms no f32 scale pair and no f32 mirror"
        );
        for r in 0..M {
            for sb in 0..K / QK_K {
                let o = (r * (K / QK_K) + sb) * IQ4_XS_BLOCK_BYTES;
                let blk = &raw[o..o + IQ4_XS_BLOCK_BYTES];
                let mut out = [0f32; QK_K];
                dequant_iq4_xs_block(blk, &mut out).expect("oracle");
                let scales = iq4_xs_scales(blk).expect("scales");
                let codes = iq4_xs_codes(blk).expect("codes");
                for ib in 0..8 {
                    let b = sb * 8 + ib;
                    let dmw = proj.dm[b * M + r];
                    let d = f16_to_f32((dmw & 0xffff) as u16);
                    let sub = f32::from(((dmw >> 16) & 0xff) as u8 as i8);
                    assert_eq!(sub, scales[ib] as f32, "sub-scale {r} {b}");
                    for j in 0..32 {
                        let kk = b * 32 + j;
                        let c = ((proj.words[(kk / 8) * M + r] >> ((kk % 8) as u32 * 4)) & 0xF)
                            as usize;
                        assert_eq!(c, usize::from(codes[ib * 32 + j]), "code {r} {kk}");
                        assert_eq!(
                            d * sub * f32::from(KVALUES_IQ4NL[c]),
                            out[ib * 32 + j],
                            "weight {r} {kk}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn iq4_nl_raw_pack_is_the_oracle() {
        const M: usize = 3;
        const K: usize = 256;
        let blocks = M * K / 32;
        let raw = payload(blocks, IQ4_NL_BLOCK_BYTES, 0x3800, 0x4e4c);
        let proj = pack_iq4_nl_raw(&raw, M, K).expect("pack");
        assert_eq!(proj.words.len(), M * K / 8);
        assert_eq!(proj.dm.len(), M * K / 32);
        assert!(
            proj.dmf.is_empty(),
            "the stored block forms no f32 scale pair"
        );
        for r in 0..M {
            for b in 0..K / 32 {
                let o = (r * (K / 32) + b) * IQ4_NL_BLOCK_BYTES;
                let blk = &raw[o..o + IQ4_NL_BLOCK_BYTES];
                let mut out = [0f32; 32];
                dequant_iq4_nl_block(blk, &mut out).expect("oracle");
                let codes = iq4_nl_codes(blk).expect("codes");
                let dmw = proj.dm[b * M + r];
                let d = f16_to_f32((dmw & 0xffff) as u16);
                assert_eq!((dmw >> 16) & 0xff, 1);
                assert_eq!(dmw >> 24, 1);
                for j in 0..32 {
                    let kk = b * 32 + j;
                    let c =
                        ((proj.words[(kk / 8) * M + r] >> ((kk % 8) as u32 * 4)) & 0xF) as usize;
                    assert_eq!(c, usize::from(codes[j]), "code {r} {kk}");
                    assert_eq!(d * f32::from(KVALUES_IQ4NL[c]), out[j], "weight {r} {kk}");
                }
            }
        }
    }
}

#[cfg(test)]
mod iq_pack_tests {
    use super::*;
    use crate::format::quant::{
        iq1_m_qh, iq1_m_qs, iq1_m_scale_codes, iq1_s_qh, iq1_s_qs, iq2_s_qh, iq2_s_qs,
        iq2_s_scales, iq2_xs_qs, iq2_xs_scales, iq2_xxs_aux, iq3_s_qh, iq3_s_qs, iq3_s_scales,
        iq3_s_signs, iq3_xxs_aux, iq3_xxs_qs, QuantError, GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_S,
        GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS,
        IQ1_M_BLOCK_BYTES, IQ1_S_BLOCK_BYTES, IQ2_S_BLOCK_BYTES, IQ2_XS_BLOCK_BYTES,
        IQ2_XXS_BLOCK_BYTES, IQ3_GROUPS, IQ3_S_BLOCK_BYTES, IQ3_XXS_BLOCK_BYTES,
    };
    use crate::gpu::simt::Carrier;

    /// `(type, block bytes, carrier, the public packer)` for the seven IQ carriers.
    const TYPES: [(
        u32,
        usize,
        Carrier,
        fn(&[u8], usize, usize) -> Result<Proj, QuantError>,
    ); 7] = [
        (
            GGML_TYPE_IQ2_XXS,
            IQ2_XXS_BLOCK_BYTES,
            Carrier::IQ2_XXS,
            pack_iq2_xxs_raw,
        ),
        (
            GGML_TYPE_IQ2_XS,
            IQ2_XS_BLOCK_BYTES,
            Carrier::IQ2_XS,
            pack_iq2_xs_raw,
        ),
        (
            GGML_TYPE_IQ2_S,
            IQ2_S_BLOCK_BYTES,
            Carrier::IQ2_S,
            pack_iq2_s_raw,
        ),
        (
            GGML_TYPE_IQ1_S,
            IQ1_S_BLOCK_BYTES,
            Carrier::IQ1_S,
            pack_iq1_s_raw,
        ),
        (
            GGML_TYPE_IQ3_XXS,
            IQ3_XXS_BLOCK_BYTES,
            Carrier::IQ3_XXS,
            pack_iq3_xxs_raw,
        ),
        (
            GGML_TYPE_IQ3_S,
            IQ3_S_BLOCK_BYTES,
            Carrier::IQ3_S,
            pack_iq3_s_raw,
        ),
        (
            GGML_TYPE_IQ1_M,
            IQ1_M_BLOCK_BYTES,
            Carrier::IQ1_M,
            pack_iq1_m_raw,
        ),
    ];

    fn payload(blocks: usize, block_bytes: usize, d_bits: u16, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut raw: Vec<u8> = (0..blocks * block_bytes)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (s >> 33) as u8
            })
            .collect();
        for b in 0..blocks {
            let o = b * block_bytes;
            if block_bytes == IQ1_M_BLOCK_BYTES {
                // no `d` field: the f16 scale rides the high nibbles of the odd `scales` bytes
                // (`qs[32]`, `qh[16]`, then `scales[8]`)
                let base = 32 + 16;
                for (i, nib) in [(1usize, 0u32), (3, 4), (5, 8), (7, 12)] {
                    raw[o + base + i] = (raw[o + base + i] & 0x0f)
                        | ((((u32::from(d_bits) >> nib) & 0xf) as u8) << 4);
                }
            } else {
                raw[o..o + 2].copy_from_slice(&d_bits.to_le_bytes());
            }
        }
        raw
    }

    /// A payload shorter than `m` rows refuses with `Truncated { need, have }` for every type, a
    /// width that is not a whole 256-weight block refuses with `UnknownType`, and an overflowing
    /// row count with `LengthOverflow`.
    #[test]
    fn iq_raw_packs_refuse_a_short_payload() {
        for (t, bb, carrier, _) in TYPES {
            let raw = payload(8, bb, 0x3800, 0x0719);
            let need = 2 * 2 * bb; // 2 rows of k = 512 = 2 blocks each
            assert_eq!(
                pack_iq_raw(t, &raw[..need - 1], 2, 512).err(),
                Some(QuantError::Truncated {
                    need,
                    have: need - 1
                }),
                "type {t}"
            );
            let p = pack_iq_raw(t, &raw[..need], 2, 512).expect("whole payload packs");
            let wpb = carrier.words_per_block() as usize;
            assert_eq!(p.words.len(), 2 * (512 / 32) * wpb, "type {t}");
            assert_eq!(
                (p.words.len() / 2) as u32,
                carrier.code_words_per_row(512),
                "type {t}: the chart is code_words_per_row wide"
            );
            assert_eq!(p.dm.len(), 2 * (512 / 32));
            assert_eq!(
                pack_iq_raw(t, &raw[..need], 2, 256 + 32).err(),
                Some(QuantError::UnknownType(t))
            );
            assert_eq!(
                pack_iq_raw(t, &raw[..need], usize::MAX, 512).err(),
                Some(QuantError::LengthOverflow)
            );
        }
    }

    /// The stored fields of sub-block `ib` of block `blk` of type `t` as `(A, B, C, dm)`, re-read
    /// from the raw block through the format accessors — the independent twin of the packer's
    /// shuffles.
    fn want_words(t: u32, blk: &[u8], ib: usize) -> (u32, u32, u32, u32) {
        let d = u32::from(crate::format::quant::iq_d(t, blk).unwrap());
        match t {
            GGML_TYPE_IQ2_XXS => {
                let aux = iq2_xxs_aux(blk).unwrap()[ib];
                (aux[0], aux[1], 0, d)
            }
            GGML_TYPE_IQ2_XS => {
                let qs = iq2_xs_qs(blk).unwrap();
                let sc = iq2_xs_scales(blk).unwrap()[ib];
                (
                    u32::from(qs[4 * ib]) | (u32::from(qs[4 * ib + 1]) << 16),
                    u32::from(qs[4 * ib + 2]) | (u32::from(qs[4 * ib + 3]) << 16),
                    0,
                    d | (u32::from(sc) << 16),
                )
            }
            GGML_TYPE_IQ2_S => {
                let qs = iq2_s_qs(blk).unwrap();
                (
                    u32::from_le_bytes([
                        qs[4 * ib],
                        qs[4 * ib + 1],
                        qs[4 * ib + 2],
                        qs[4 * ib + 3],
                    ]),
                    u32::from_le_bytes([
                        qs[32 + 4 * ib],
                        qs[32 + 4 * ib + 1],
                        qs[32 + 4 * ib + 2],
                        qs[32 + 4 * ib + 3],
                    ]),
                    0,
                    d | (u32::from(iq2_s_scales(blk).unwrap()[ib]) << 16)
                        | (u32::from(iq2_s_qh(blk).unwrap()[ib]) << 24),
                )
            }
            GGML_TYPE_IQ1_S => {
                let qs = iq1_s_qs(blk).unwrap();
                (
                    u32::from_le_bytes([
                        qs[4 * ib],
                        qs[4 * ib + 1],
                        qs[4 * ib + 2],
                        qs[4 * ib + 3],
                    ]),
                    0,
                    0,
                    d | (u32::from(iq1_s_qh(blk).unwrap()[ib]) << 16),
                )
            }
            GGML_TYPE_IQ3_XXS => {
                let qs = iq3_xxs_qs(blk).unwrap();
                let first = [qs[8 * ib], qs[8 * ib + 2], qs[8 * ib + 4], qs[8 * ib + 6]];
                let second = [
                    qs[8 * ib + 1],
                    qs[8 * ib + 3],
                    qs[8 * ib + 5],
                    qs[8 * ib + 7],
                ];
                (
                    u32::from_le_bytes(first),
                    u32::from_le_bytes(second),
                    iq3_xxs_aux(blk).unwrap()[ib],
                    d,
                )
            }
            GGML_TYPE_IQ3_S => {
                let qs = iq3_s_qs(blk).unwrap();
                let signs = iq3_s_signs(blk).unwrap();
                let sc = iq3_s_scales(blk).unwrap()[ib / 2];
                let sc = if ib % 2 == 0 { sc & 0xf } else { sc >> 4 };
                (
                    u32::from_le_bytes([
                        qs[8 * ib],
                        qs[8 * ib + 2],
                        qs[8 * ib + 4],
                        qs[8 * ib + 6],
                    ]),
                    u32::from_le_bytes([
                        qs[8 * ib + 1],
                        qs[8 * ib + 3],
                        qs[8 * ib + 5],
                        qs[8 * ib + 7],
                    ]),
                    u32::from_le_bytes([
                        signs[4 * ib],
                        signs[4 * ib + 1],
                        signs[4 * ib + 2],
                        signs[4 * ib + 3],
                    ]),
                    d | (u32::from(sc) << 16) | (u32::from(iq3_s_qh(blk).unwrap()[ib]) << 24),
                )
            }
            _ => {
                let qs = iq1_m_qs(blk).unwrap();
                let sc = iq1_m_scale_codes(blk, ib).unwrap();
                (
                    u32::from_le_bytes([
                        qs[4 * ib],
                        qs[4 * ib + 1],
                        qs[4 * ib + 2],
                        qs[4 * ib + 3],
                    ]),
                    u32::from(iq1_m_qh(blk).unwrap()[ib])
                        | (u32::from(sc[0]) << 16)
                        | (u32::from(sc[1]) << 19),
                    0,
                    d,
                )
            }
        }
    }

    /// THE PACK IS THE STORED BLOCK: for every row, block and sub-block, the chart's words and
    /// `dm` equal the stored fields re-read from the raw block (the format accessors), and the pack
    /// forms no `f32` (no `cpu` mirror, no `dmf` pairs, no two-level face). The seven public
    /// packers are the one packer behind them.
    #[test]
    fn iq_raw_packs_are_the_stored_fields() {
        const M: usize = 3;
        const K: usize = 512;
        for (t, bb, carrier, public) in TYPES {
            let blocks = M * (K / 256);
            let raw = payload(blocks, bb, 0x3c00, 0x0719_0000 + u64::from(t));
            let p = pack_iq_raw(t, &raw, M, K).expect("pack");
            let wpb = carrier.words_per_block() as usize;
            assert_eq!(
                p.words.len(),
                M * (K / 32) * wpb,
                "type {t}: words_per_block"
            );
            assert!(
                p.cpu.is_empty() && p.dmf.is_empty() && p.tldm.is_empty(),
                "type {t}: no f32 face"
            );
            for r in 0..M {
                let row = &raw[r * (K / 256) * bb..(r + 1) * (K / 256) * bb];
                for sb in 0..K / 256 {
                    let blk = &row[sb * bb..(sb + 1) * bb];
                    for ib in 0..IQ3_GROUPS {
                        let b = sb * IQ3_GROUPS + ib;
                        let (wa, wb, wc, wdm) = want_words(t, blk, ib);
                        assert_eq!(
                            p.words[wpb * b * M + r],
                            wa,
                            "type {t} A at row {r} block {b}"
                        );
                        if wpb >= 2 {
                            assert_eq!(
                                p.words[(wpb * b + 1) * M + r],
                                wb,
                                "type {t} B at row {r} block {b}"
                            );
                        }
                        if wpb == 3 {
                            assert_eq!(
                                p.words[(wpb * b + 2) * M + r],
                                wc,
                                "type {t} C at row {r} block {b}"
                            );
                        }
                        assert_eq!(p.dm[b * M + r], wdm, "type {t} dm at row {r} block {b}");
                    }
                }
            }
            // every dm word's low half is a finite f16 (the block scale, copied as bits)
            for w in &p.dm {
                let h = *w as u16;
                assert!(
                    h & 0x7c00 != 0x7c00,
                    "type {t}: dm carries a non-finite f16"
                );
            }
            // the public packer is the same packer
            let pub_p = public(&raw, M, K).unwrap();
            assert_eq!(pub_p.words, p.words);
            assert_eq!(pub_p.dm, p.dm);
        }
    }
}

#[cfg(test)]
mod q8_0_pack_tests {
    use super::*;
    use crate::format::quant::{
        f16_to_f32, q8_0_codes, QuantError, GGML_TYPE_Q8_0, Q8_0_BLOCK_BYTES, Q8_0_QK,
    };

    fn payload(blocks: usize, d_bits: u16, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut raw: Vec<u8> = (0..blocks * Q8_0_BLOCK_BYTES)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (s >> 33) as u8
            })
            .collect();
        for b in 0..blocks {
            raw[b * Q8_0_BLOCK_BYTES..b * Q8_0_BLOCK_BYTES + 2]
                .copy_from_slice(&d_bits.to_le_bytes());
        }
        raw
    }

    /// The chart's f32 face, read as the DP4A epilogue reads it: `d·u + lo`, both halves of the
    /// `dm` word, the code the byte lane.
    fn face(proj: &Proj, m: usize, r: usize, kk: usize, b: usize) -> f32 {
        let dmw = proj.dm[b * m + r];
        let u = (proj.words[(kk / 4) * m + r] >> ((kk % 4) as u32 * 8)) & 0xff;
        f16_to_f32(dmw as u16) * u as f32 + f16_to_f32((dmw >> 16) as u16)
    }

    /// THE PACK IS THE STORED BLOCK: every `dm` word is the stored `f16 d` beside the exact
    /// `f16(−128·d)`, every code byte is the stored int8 with its sign bit inverted, and the chart's
    /// face `d·u + lo` IS the stored face `d·q` bit for bit — over normal, zero, negative, subnormal
    /// and large scales. The pack forms no `f32`: no mirror, no scale pair, no two-level face.
    #[test]
    fn q8_0_raw_pack_is_the_stored_block() {
        const M: usize = 3;
        const K: usize = 512;
        for d_bits in [
            0x3c00u16, 0x0de4, 0x8001, 0x0000, 0x8000, 0x0001, 0x0007, 0x0008, 0x03ff, 0x5fff,
            0xdfff, 0x5f00,
        ] {
            let blocks = M * K / 32;
            let raw = payload(blocks, d_bits, 0x0727);
            let p = pack_q8_0_raw(&raw, M, K).unwrap_or_else(|e| panic!("d {d_bits:#06x}: {e}"));
            assert_eq!(
                p.words.len(),
                M * K / 4,
                "d {d_bits:#06x}: four codes a word"
            );
            assert_eq!(p.dm.len(), M * K / 32);
            assert!(
                p.dmf.is_empty()
                    && p.cpu.is_empty()
                    && p.qsub.is_empty()
                    && p.qsup.is_empty()
                    && p.tldm.is_empty(),
                "d {d_bits:#06x}: the stored block plus the kind, nothing else"
            );
            let d = f16_to_f32(d_bits);
            let lo_bits = q8_0_offset_bits(d_bits).expect("the offset is an f16");
            assert_eq!(
                f16_to_f32(lo_bits),
                -128.0 * d,
                "d {d_bits:#06x}: exact offset"
            );
            for r in 0..M {
                let row =
                    &raw[r * (K / 32) * Q8_0_BLOCK_BYTES..(r + 1) * (K / 32) * Q8_0_BLOCK_BYTES];
                for b in 0..K / 32 {
                    assert_eq!(
                        p.dm[b * M + r],
                        u32::from(d_bits) | (u32::from(lo_bits) << 16),
                        "d {d_bits:#06x} dm at row {r} block {b}"
                    );
                    let codes = q8_0_codes(row, b).expect("codes");
                    for (j, &q) in codes.iter().enumerate() {
                        let kk = b * 32 + j;
                        let u = (p.words[(kk / 4) * M + r] >> ((kk % 4) as u32 * 8)) & 0xff;
                        assert_eq!(u, u32::from((q as u8) ^ 0x80), "code at row {r} lane {kk}");
                        // a zero weight (a zero code, or a zero scale) is zero on both faces: the
                        // affine face's zero is +0 where `q·d` carries the sign of `d`; the sign of
                        // zero is not a value, so those compare numerically and the rest by bits
                        if d * f32::from(q) == 0.0 {
                            assert_eq!(
                                face(&p, M, r, kk, b),
                                d * f32::from(q),
                                "zero scale {r} {kk}"
                            );
                        } else {
                            assert_eq!(
                                face(&p, M, r, kk, b).to_bits(),
                                (d * f32::from(q)).to_bits(),
                                "d {d_bits:#06x}: the face at row {r} lane {kk} is the stored weight"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The offset table: `−128·d` is an `f16` for every finite `d` up to the largest exact one
    /// (511.75, the largest finite `f16` over 128) and is refused from 512 up, for the infinities
    /// and for every NaN; a subnormal `d` keeps its exact subnormal offset below 2^-14 / 128 and a
    /// normal one above.
    #[test]
    fn q8_0_offset_bits_table() {
        assert_eq!(q8_0_offset_bits(0x0001), Some(0x8080)); // 2^-24 -> -128·2^-24 = -2^-17
        assert_eq!(q8_0_offset_bits(0x0007), Some(0x8380));
        assert_eq!(q8_0_offset_bits(0x0008), Some(0x8400)); // 2^-14: the smallest normal d
        assert_eq!(q8_0_offset_bits(0x3c00), Some(0xd800)); // 1 -> -128
        assert_eq!(q8_0_offset_bits(0x0400), Some(0xa000)); // 2^-14 -> -2^-7
        assert_eq!(q8_0_offset_bits(0x5f00), Some(0xfb00)); // 448 -> -57344
        assert_eq!(q8_0_offset_bits(0x5fff), Some(0xfbff)); // 511.75 -> -65504: the largest finite
        assert_eq!(q8_0_offset_bits(0x6000), None); // 512 -> -65536: overflows f16
        assert_eq!(q8_0_offset_bits(0x0000), Some(0x8000)); // +0 -> -0
        assert_eq!(q8_0_offset_bits(0x7c00), None); // +inf
        assert_eq!(q8_0_offset_bits(0xfc00), None); // -inf
        assert_eq!(q8_0_offset_bits(0x7e00), None); // NaN
        for h in 0u16..=0xffff {
            let d = f16_to_f32(h);
            let got = q8_0_offset_bits(h);
            let exact = d.is_finite() && (-128.0f32 * d).abs() <= 65504.0;
            assert_eq!(got.is_some(), exact, "d {h:#06x}");
            if let Some(l) = got {
                assert_eq!(f16_to_f32(l), -128.0 * d, "d {h:#06x}");
            }
        }
    }

    /// A payload shorter than `m` rows refuses with `Truncated { need, have }`, a width that is
    /// not a whole 32-weight block with `UnknownType` over `GGML_TYPE_Q8_0`, an overflowing row
    /// count with `LengthOverflow`, and a block whose scale is not finite likewise with
    /// `UnknownType` — never a rounded offset.
    #[test]
    fn q8_0_raw_pack_refuses() {
        let raw = payload(4, 0x3c00, 0x0727);
        let need = 2 * 2 * Q8_0_BLOCK_BYTES; // 2 rows of k = 64 = 2 blocks each
        assert_eq!(
            pack_q8_0_raw(&raw[..need - 1], 2, 64).err(),
            Some(QuantError::Truncated {
                need,
                have: need - 1
            })
        );
        assert!(pack_q8_0_raw(&raw[..need], 2, 64).is_ok());
        assert_eq!(
            pack_q8_0_raw(&raw[..need], 2, 64 + 16).err(),
            Some(QuantError::UnknownType(GGML_TYPE_Q8_0))
        );
        assert_eq!(
            pack_q8_0_raw(&raw[..need], usize::MAX, 64).err(),
            Some(QuantError::LengthOverflow)
        );
        for bad in [0x7c00u16, 0x7e00, 0x6000] {
            let raw = payload(2, bad, 0x0727);
            assert_eq!(
                pack_q8_0_raw(&raw, 1, 64).err(),
                Some(QuantError::UnknownType(GGML_TYPE_Q8_0)),
                "d {bad:#06x}"
            );
        }
    }

    /// The synthetic stream `tools/item727-q8-synth.py` writes and `tools/item719-llama-oracle.c
    /// --stream` scores: 65,536 blocks, one per `f16` bit pattern with the scales above 511.75
    /// moved down by 8 exponent steps, the 32 codes sweeping so every `(lane, code)` pair is
    /// covered. The chart's face is the stored face bit for bit on every weight of the stream.
    #[test]
    fn q8_0_raw_pack_is_the_stored_block_on_the_synthetic_stream() {
        let (raw, blocks) = q8_0_synthetic_stream();
        let p = pack_q8_0_raw(&raw, 1, blocks * Q8_0_QK).expect("pack");
        for b in 0..blocks {
            let blk = &raw[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
            let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
            let d = f16_to_f32(d_bits);
            let lo_bits = q8_0_offset_bits(d_bits).expect("finite d");
            assert_eq!(p.dm[b], u32::from(d_bits) | (u32::from(lo_bits) << 16));
            let codes = q8_0_codes(&raw, b).expect("codes");
            for (j, &q) in codes.iter().enumerate() {
                let kk = b * 32 + j;
                if d * f32::from(q) == 0.0 {
                    assert_eq!(
                        face(&p, 1, 0, kk, b),
                        d * f32::from(q),
                        "block {b} lane {j}"
                    );
                } else {
                    assert_eq!(
                        face(&p, 1, 0, kk, b).to_bits(),
                        (d * f32::from(q)).to_bits(),
                        "block {b} lane {j}"
                    );
                }
            }
        }
    }
}

/// The synthetic Q8_0 stream of `tools/item727-q8-synth.py`: 65,536 blocks, block `i` carrying
/// the `f16` scale bits `i` with every exponent field from 24 up (the scales above 511.75, whose
/// `−128·d` is no `f16`, and the non-finite patterns) moved down by 8, and code `j` of lane `j` the
/// int8 of `(7·i + 17·j + (i >> 8)) mod 256`, so every finite `f16` scale the pack admits and
/// every `(lane, code)` pair appears. Deterministic; the python tool writes the same bytes
/// (`evidence/item727/provenance.txt` carries the sha256).
pub fn q8_0_synthetic_stream() -> (Vec<u8>, usize) {
    use crate::format::quant::{Q8_0_BLOCK_BYTES, Q8_0_QK};
    const BLOCKS: usize = 65_536;
    let mut raw = vec![0u8; BLOCKS * Q8_0_BLOCK_BYTES];
    for i in 0..BLOCKS {
        let h = i as u16;
        let e = (h >> 10) & 0x1f;
        let d_bits = if e >= 24 {
            (h & 0x83ff) | ((e - 8) << 10)
        } else {
            h
        };
        let o = i * Q8_0_BLOCK_BYTES;
        raw[o..o + 2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..Q8_0_QK {
            raw[o + 2 + j] = (7 * i + 17 * j + (i >> 8)) as u8;
        }
    }
    (raw, BLOCKS)
}
