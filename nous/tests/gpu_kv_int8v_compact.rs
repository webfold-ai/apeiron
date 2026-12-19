//! **The compact int8-V flash form is the non-compact one at another address** (Orca item 646).
//!
//! `pool_fill_v8_module` writes the compact pool's int8 V plane `pv8[(kvh·ppos + s)·(hd/4) + w]`
//! and its scale plane `psv[kvh·ppos + s]` beside the K planes, and `flash_partial_module` under
//! `knot && compact && v8` reads them (binding 11 is `psv`). This test builds an int8 K/V cache,
//! plans a per-head kept list over a per-group pool with a NON-IDENTITY slot map, runs the fill,
//! reads the four pool planes back and checks them against the source bytes, then dispatches the
//! flash pair in the non-compact form (the cache's planes) and the compact form (the pool's) and
//! compares every output bit for bit: partial o/m/l and the combined output.
//!
//! Then the numbers: the device output against the CPU fastrow (the kernel's own chart on the CPU:
//! the int8 DP4A score, the per-token scales, the exp and the V fold) and against the f32 core
//! (the same kept keys, K and V dequantized, in f64). The compact form's deviations are the
//! non-compact form's, because the outputs are the same bits; both are printed.
//!
//! Two controls prove the capability is live and not dead: a corrupted `psv` plane and a
//! corrupted `pv8` plane each move the compact output away from the non-compact one, and the
//! restored planes bring it back.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_kv_int8v_compact -- --nocapture
//! ```
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows the gpu_flash_partial_repeat test"
)]

use nous::gpu::decode::{make_step_named, rec_step, GpuCtx};
use nous::gpu::nn::{
    flash_combine_bytes, flash_partial_bytes, pool_fill_groups, pool_fill_v8_bytes,
};
use nous::gpu::vulkan::*;
use std::collections::BTreeSet;

/// One geometry: `nh` q heads over `nkv` kv heads of width `hd`, a store of `tmax` positions cut
/// into blocks of `blk`, `nsplit` flash slices, a pool of `pblocks` blocks per kv-head.
#[derive(Clone, Copy, Debug)]
struct Shape {
    nh: usize,
    nkv: usize,
    hd: usize,
    tmax: usize,
    blk: usize,
    nsplit: u32,
    pblocks: usize,
}

impl Shape {
    fn nb(&self) -> usize {
        self.tmax.div_ceil(self.blk)
    }
    fn ppos(&self) -> usize {
        self.pblocks * self.blk
    }
    fn group(&self) -> usize {
        self.nh / self.nkv
    }
}

/// The shapes. S1 is the qwen4exp chain's class (hd 256, blk 4 = kpool, 16 q heads over 2 kv
/// heads); S2 the module-walk shape at a coarse block; S3 odd sizes (a pool span that is not a
/// multiple of 64 lanes, three slices); S4 `blk = 1` with more slices than kept keys, so the
/// trailing slices are empty and write the neutral partial.
const SHAPES: [Shape; 4] = [
    Shape {
        nh: 16,
        nkv: 2,
        hd: 256,
        tmax: 1024,
        blk: 4,
        nsplit: 8,
        pblocks: 64,
    },
    Shape {
        nh: 14,
        nkv: 2,
        hd: 64,
        tmax: 2048,
        blk: 64,
        nsplit: 8,
        pblocks: 16,
    },
    Shape {
        nh: 4,
        nkv: 1,
        hd: 128,
        tmax: 304,
        blk: 8,
        nsplit: 3,
        pblocks: 37,
    },
    Shape {
        nh: 4,
        nkv: 2,
        hd: 32,
        tmax: 64,
        blk: 1,
        nsplit: 8,
        pblocks: 4,
    },
];

/// The attention scale `1/√hd` at each shape (the chain's hd 256 gives 0.0221); any value
/// exercises the chart.
fn scale_of(hd: usize) -> f32 {
    1.0 / (hd as f32 * 8.0).sqrt()
}

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        2.0 * u - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.unit() + 1.0) * 0.5 * n as f64) as usize % n
    }
}

/// The kernel's int8 code: `v/scale` rounded half away from zero, clamped to ±127.
fn int8_code(v: f32, scale: f32) -> i32 {
    let q = v / scale;
    let qa = if q > 0.0 { q + 0.5 } else { q - 0.5 };
    qa.clamp(-127.0, 127.0) as i32
}

struct Inputs {
    q: Vec<f32>,
    /// int8 K codes, word-i-major: `kc[((kvh·(hd/4) + w)·tmax + s)·4 + b]` = dim `4w + b`
    kc: Vec<i8>,
    sk: Vec<f32>,
    /// int8 V codes, position-major: `vq[(kvh·tmax + s)·hd + i]`
    vq: Vec<i8>,
    vsc: Vec<f32>,
    kept: Vec<u32>,
    nkept: Vec<u32>,
    /// the per-head list→slot table `flash_partial` reads on binding 10: `slot[h·nb + j]`
    slot: Vec<u32>,
    fills: Vec<u32>,
    nfill: Vec<u32>,
    pos: usize,
}

fn build_inputs(sh: &Shape, pos: usize, seed: u64) -> Inputs {
    let (nh, nkv, hd, tmax, blk, pblocks) = (sh.nh, sh.nkv, sh.hd, sh.tmax, sh.blk, sh.pblocks);
    assert!(
        hd % 4 == 0 && hd >= 4,
        "hd {hd}: the int8 planes pack 4 codes per word"
    );
    assert!(nh % nkv == 0, "nh {nh} over nkv {nkv}");
    assert!(tmax % blk == 0, "tmax {tmax} over blk {blk}");
    let nb = sh.nb();
    let n = pos + 1;
    let nba = n.div_ceil(blk);
    assert!(nba <= nb);
    let group = sh.group();
    let mut rng = Lcg(seed);
    let q: Vec<f32> = (0..nh * hd).map(|_| rng.unit() as f32).collect();
    let kc: Vec<i8> = (0..nkv * tmax * hd)
        .map(|_| (rng.unit() * 127.0) as i32 as i8)
        .collect();
    // the K scale is per 8-block group of the head: `hd/8` planes per kv-head
    let ns = hd / 8;
    let sk: Vec<f32> = (0..nkv * ns * tmax)
        .map(|_| (0.5 + 0.25 * (rng.unit() + 1.0)) as f32)
        .collect();
    let vq: Vec<i8> = (0..nkv * tmax * hd)
        .map(|_| (rng.unit() * 127.0) as i32 as i8)
        .collect();
    let vsc: Vec<f32> = (0..nkv * tmax)
        .map(|_| (0.5 + 0.25 * (rng.unit() + 1.0)) as f32)
        .collect();
    // the kept lists: per kv group, a content set G of at most pblocks−2 blocks out of
    // [1, nba−1); every head of the group keeps {0} ∪ (a non-empty subset of G) ∪ {nba−1}, so the
    // group's union fits the pool and the lists differ head to head
    let mut kept = vec![0u32; nh * nb];
    let mut nkept = vec![0u32; nh];
    let mut slot_of = vec![u32::MAX; nkv * nb];
    let mut slot = vec![0u32; nh * nb];
    let mut fills = vec![0u32; nkv * pblocks * 2];
    let mut nfill = vec![0u32; nkv];
    let cone = nba - 1;
    for kvh in 0..nkv {
        let content: Vec<usize> = (1..cone).collect();
        let glen = content.len().min(pblocks.saturating_sub(2));
        let mut pool = content;
        let mut g: Vec<usize> = Vec::with_capacity(glen);
        for _ in 0..glen {
            let i = rng.below(pool.len());
            g.push(pool.swap_remove(i));
        }
        g.sort_unstable();
        for hr in 0..group {
            let h = kvh * group + hr;
            let mut list = vec![0usize];
            if !g.is_empty() {
                let take = 1 + rng.below(g.len());
                let mut cand = g.clone();
                let mut mine: Vec<usize> = Vec::with_capacity(take);
                for _ in 0..take {
                    let i = rng.below(cand.len());
                    mine.push(cand.swap_remove(i));
                }
                mine.sort_unstable();
                list.extend(mine);
            }
            if cone > 0 {
                list.push(cone);
            }
            nkept[h] = list.len() as u32;
            for (j, b) in list.iter().enumerate() {
                kept[h * nb + j] = *b as u32;
            }
        }
        // the group's union (ascending) and a NON-IDENTITY slot map: union member r goes to
        // perm[r], a Fisher-Yates permutation of [0, pblocks)
        let mut union: Vec<usize> = Vec::new();
        for hr in 0..group {
            let h = kvh * group + hr;
            for j in 0..nkept[h] as usize {
                union.push(kept[h * nb + j] as usize);
            }
        }
        let union: Vec<usize> = union
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        assert!(
            union.len() <= pblocks,
            "the group's union {} exceeds the pool {pblocks}",
            union.len()
        );
        let mut perm: Vec<u32> = (0..pblocks as u32).collect();
        for i in (1..perm.len()).rev() {
            let j = rng.below(i + 1);
            perm.swap(i, j);
        }
        for (r, b) in union.iter().enumerate() {
            let s = perm[r];
            slot_of[kvh * nb + b] = s;
            fills[(kvh * pblocks + r) * 2] = *b as u32;
            fills[(kvh * pblocks + r) * 2 + 1] = s;
        }
        nfill[kvh] = union.len() as u32;
    }
    for h in 0..nh {
        let kvh = h / group;
        for j in 0..nkept[h] as usize {
            let b = kept[h * nb + j] as usize;
            slot[h * nb + j] = slot_of[kvh * nb + b];
        }
    }
    Inputs {
        q,
        kc,
        sk,
        vq,
        vsc,
        kept,
        nkept,
        slot,
        fills,
        nfill,
        pos,
    }
}

/// The K code of `(kvh, s, dim i)` in the word-i-major plane.
fn kc_at(inp: &Inputs, sh: &Shape, kvh: usize, s: usize, i: usize) -> i8 {
    let w = i / 4;
    inp.kc[((kvh * (sh.hd / 4) + w) * sh.tmax + s) * 4 + (i % 4)]
}

/// The CPU fastrow of one head over its kept keys: `(score_s, key_s, valid_s)` in the kernel's
/// chart — the integer DP4A dot × `scale·sq·sk[s]` — or, with `core = true`, the f32 core's score
/// `scale·⟨q, k̂_s⟩` with `k̂ = code·sk` dequantized. Scores in f64.
fn scores(inp: &Inputs, sh: &Shape, h: usize, core: bool) -> Vec<(f64, usize, bool)> {
    let (hd, blk, tmax) = (sh.hd, sh.blk, sh.tmax);
    let kvh = h / sh.group();
    let n = inp.pos + 1;
    let scale = f64::from(scale_of(hd));
    let qamax = (0..hd)
        .map(|i| f64::from(inp.q[h * hd + i].abs()))
        .fold(0.0, f64::max);
    let sq = qamax * (1.0 / 127.0);
    let qq: Vec<i32> = (0..hd)
        .map(|i| int8_code(inp.q[h * hd + i], sq as f32))
        .collect();
    let mut out = Vec::new();
    for j in 0..inp.nkept[h] as usize {
        let b = inp.kept[h * sh.nb() + j] as usize;
        for off in 0..blk {
            let s = b * blk + off;
            if s >= n {
                out.push((f64::NEG_INFINITY, s, false));
                continue;
            }
            let sc = if core {
                let ns = hd / 8;
                let mut dot = 0f64;
                for i in 0..hd {
                    dot += f64::from(inp.q[h * hd + i])
                        * f64::from(kc_at(inp, sh, kvh, s, i))
                        * f64::from(inp.sk[(kvh * ns + i / 8) * tmax + s]);
                }
                scale * dot
            } else {
                let ns = hd / 8;
                let mut fsum = 0f64;
                for g8 in 0..ns {
                    let mut part = 0i32;
                    for i in g8 * 8..(g8 + 1) * 8 {
                        part += qq[i] * i32::from(kc_at(inp, sh, kvh, s, i));
                    }
                    fsum += f64::from(inp.sk[(kvh * ns + g8) * tmax + s]) * f64::from(part);
                }
                scale * sq * fsum
            };
            out.push((sc, s, true));
        }
    }
    out
}

/// The attention row of one head: the softmax over the valid keys of `scores`, times V — the
/// int8 V codes with the scale folded into the weight (the kernel's `(p·λ)·v̂` chart) for the
/// fastrow, the dequantized f32 V for the core. Normalized; f64.
fn row(inp: &Inputs, sh: &Shape, h: usize, core: bool) -> Vec<f64> {
    let (hd, tmax) = (sh.hd, sh.tmax);
    let kvh = h / sh.group();
    let scs = scores(inp, sh, h, core);
    let m = scs
        .iter()
        .filter(|(_, _, v)| *v)
        .map(|&(s, _, _)| s)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut l = 0f64;
    let mut o = vec![0f64; hd];
    for &(s, key, valid) in &scs {
        if !valid {
            continue;
        }
        let lam = f64::from(inp.vsc[kvh * tmax + key]);
        let e = (s - m).exp();
        l += e;
        let p = if core { e } else { e * lam };
        for i in 0..hd {
            let v = f64::from(inp.vq[(kvh * tmax + key) * hd + i]);
            o[i] += p * if core { v * lam } else { v };
        }
    }
    for x in &mut o {
        *x /= l;
    }
    o
}

/// `(max |a−b|, max over heads of max_i |a_i−b_i| / max_i |b_i|)`: the absolute and the
/// row-scale-relative deviation of a device output against a reference.
fn deviation(dev: &[f32], reference: &[Vec<f64>]) -> (f64, f64) {
    let hd = reference[0].len();
    let mut max_abs = 0f64;
    let mut max_row = 0f64;
    for (h, r) in reference.iter().enumerate() {
        let rs = r.iter().fold(0f64, |a, &x| a.max(x.abs()));
        for i in 0..hd {
            let d = (f64::from(dev[h * hd + i]) - r[i]).abs();
            max_abs = max_abs.max(d);
            max_row = max_row.max(d / rs.max(1e-30));
        }
    }
    (max_abs, max_row)
}

/// int8 codes → u32 words, byte `b` of a word = code `4w + b` (the kernel's pack order).
fn pack_codes(codes: &[i8]) -> Vec<u32> {
    codes
        .chunks_exact(4)
        .map(|c| (0..4).fold(0u32, |acc, b| acc | (u32::from(c[b] as u8) << (8 * b))))
        .collect()
}

/// A host-visible readback buffer of `n` u32 words.
fn host_words(vk: &Vk, n: usize) -> (Handle, *mut u32) {
    unsafe {
        let (b, m) = vk
            .buffer(
                (n * 4) as u64,
                BUFFER_USAGE_TRANSFER_DST,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
            .expect("readback buffer");
        (b, vk.map(m).cast::<u32>())
    }
}

fn words_at(p: *const u32, n: usize) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
}

fn f32_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The four readbacks of one flash pair: the partials `o`, `m`, `l` and the combined `out`.
struct Readbacks {
    po: (Handle, *mut u32),
    pm: (Handle, *mut u32),
    pl: (Handle, *mut u32),
    out: (Handle, *mut u32),
}

impl Readbacks {
    fn new(vk: &Vk, n_out: usize, hd: usize, nh: usize) -> Self {
        Readbacks {
            po: host_words(vk, n_out * hd),
            pm: host_words(vk, n_out),
            pl: host_words(vk, n_out),
            out: host_words(vk, nh * hd),
        }
    }
}

/// One flash pair's `(po, pm, pl, out)` read back as raw words.
unsafe fn copy_back(vk: &Vk, cb: CommandBuffer, srcs: &[Handle], rb: &Readbacks, lens: &[usize]) {
    vk.barrier(
        cb,
        STAGE_COMPUTE,
        STAGE_TRANSFER,
        ACCESS_SHADER_WRITE,
        ACCESS_TRANSFER_READ,
    );
    for ((src, dst), n) in srcs
        .iter()
        .zip([&rb.po.0, &rb.pm.0, &rb.pl.0, &rb.out.0])
        .zip(lens)
    {
        let r = BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: (*n * 4) as u64,
        };
        (vk.copy_buffer)(cb, *src, *dst, 1, &r);
    }
    vk.barrier(
        cb,
        STAGE_TRANSFER,
        STAGE_HOST,
        ACCESS_TRANSFER_WRITE,
        ACCESS_HOST_READ,
    );
}

/// Record one flash pair — `flash_partial` at `(gx, 1)` then `flash_combine` at `(nh, 1)` — and
/// copy `(po, pm, pl, out)` back. `rec_step` closes each dispatch with a barrier, so the pair is
/// ordered inside one command buffer.
#[allow(clippy::too_many_arguments)]
unsafe fn run_flash(
    vk: &Vk,
    g: &GpuCtx,
    spv_partial: &[u8],
    bufs_partial: &[Handle],
    spv_combine: &[u8],
    bufs_combine: &[Handle],
    gx: u32,
    nh: u32,
    rb: &Readbacks,
    n_out: usize,
    hd: usize,
) {
    let step = make_step_named(g, spv_partial, bufs_partial, gx, 1, "flash_partial");
    let comb = make_step_named(g, spv_combine, bufs_combine, nh, 1, "flash_combine");
    let cb = vk.command_buffer();
    vk.begin(cb);
    rec_step(vk, cb, &step);
    rec_step(vk, cb, &comb);
    copy_back(
        vk,
        cb,
        &[
            bufs_partial[3],
            bufs_partial[4],
            bufs_partial[5],
            bufs_combine[3],
        ],
        rb,
        &[n_out * hd, n_out, n_out, nh as usize * hd],
    );
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
}

#[derive(Default, Clone, Copy)]
struct Totals {
    cases: usize,
    /// outputs compared bit for bit (po + pm + pl + out words)
    words: usize,
    differing: usize,
    pool_words: usize,
    pool_bad: usize,
    control_moves: usize,
    fastrow_row_dev: f64,
    core_row_dev: f64,
    core_abs_dev: f64,
}

fn run_case(vk: &Vk, sh: &Shape, pos: usize, seed: u64) -> Totals {
    let (nh, nkv, hd, tmax, blk) = (sh.nh, sh.nkv, sh.hd, sh.tmax, sh.blk);
    let nsplit = sh.nsplit;
    let n_out = nh * nsplit as usize;
    let inp = build_inputs(sh, pos, seed);
    let (g, _stage) = GpuCtx::new(vk).expect("GpuCtx::new");
    let kc_words = pack_codes(&inp.kc);
    let vq_words = pack_codes(&inp.vq);
    let q_buf = unsafe { g.up_f32(&inp.q) };
    let kc_buf = unsafe { g.up_u32(&kc_words) };
    let sk_buf = unsafe { g.up_f32(&inp.sk) };
    let vq_buf = unsafe { g.up_u32(&vq_words) };
    let vsc_buf = unsafe { g.up_f32(&inp.vsc) };
    let params = unsafe { g.up_u32(&[pos as u32, 0]) };
    let kept_buf = unsafe { g.up_u32(&inp.kept) };
    let nkept_buf = unsafe { g.up_u32(&inp.nkept) };
    let slot_buf = unsafe { g.up_u32(&inp.slot) };
    let fills_buf = unsafe { g.up_u32(&inp.fills) };
    let nfill_buf = unsafe { g.up_u32(&inp.nfill) };
    let ppos = sh.ppos();
    // the pool planes, ZEROED: an unfilled slot reads 0 codes and 0 scale, so the fill's own
    // footprint is visible in the readback
    let pk = unsafe { g.dev_zeroed(nkv * (hd / 4) * ppos * 4) };
    let pv8 = unsafe { g.dev_zeroed(nkv * ppos * (hd / 4) * 4) };
    let ns = hd / 8;
    let psk = unsafe { g.dev_zeroed(nkv * ns * ppos * 4) };
    let psv = unsafe { g.dev_zeroed(nkv * ppos * 4) };
    // ── the fill ─────────────────────────────────────────────────────────────────────────────
    let spv_fill = pool_fill_v8_bytes(
        nkv as u32,
        hd as u32,
        tmax as u32,
        blk as u32,
        sh.pblocks as u32,
        sh.pblocks as u32,
    );
    let step = unsafe {
        make_step_named(
            &g,
            &spv_fill,
            &[
                kc_buf, vq_buf, sk_buf, fills_buf, pk, pv8, psk, nfill_buf, vsc_buf, psv,
            ],
            pool_fill_groups(nkv as u32),
            1,
            "pool_fill_v8",
        )
    };
    let (rb_pk, p_pk) = host_words(vk, nkv * (hd / 4) * ppos);
    let (rb_pv, p_pv) = host_words(vk, nkv * ppos * (hd / 4));
    let (rb_psk, p_psk) = host_words(vk, nkv * ns * ppos);
    let (rb_psv, p_psv) = host_words(vk, nkv * ppos);
    unsafe {
        let cb = vk.command_buffer();
        vk.begin(cb);
        rec_step(vk, cb, &step);
        let planes = [
            (pk, rb_pk, nkv * (hd / 4) * ppos),
            (pv8, rb_pv, nkv * ppos * (hd / 4)),
            (psk, rb_psk, nkv * ns * ppos),
            (psv, rb_psv, nkv * ppos),
        ];
        vk.barrier(
            cb,
            STAGE_COMPUTE,
            STAGE_TRANSFER,
            ACCESS_SHADER_WRITE,
            ACCESS_TRANSFER_READ,
        );
        for (src, dst, n) in planes {
            let r = BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: (n * 4) as u64,
            };
            (vk.copy_buffer)(cb, src, dst, 1, &r);
        }
        vk.barrier(
            cb,
            STAGE_TRANSFER,
            STAGE_HOST,
            ACCESS_TRANSFER_WRITE,
            ACCESS_HOST_READ,
        );
        check((vk.end_cb)(cb), "vkEndCommandBuffer");
        vk.submit_wait(cb);
    }
    // the pool planes against the source bytes: every fill's `blk` positions, plane by plane
    let (got_pk, got_pv, got_psk, got_psv) = (
        words_at(p_pk, nkv * (hd / 4) * ppos),
        words_at(p_pv, nkv * ppos * (hd / 4)),
        words_at(p_psk, nkv * ns * ppos),
        words_at(p_psv, nkv * ppos),
    );
    let mut pool_words = 0usize;
    let mut pool_bad = 0usize;
    let mut bad_plane = [0usize; 4];
    let mut first_bad: [Option<(usize, usize, u32, u32)>; 4] = [None; 4];
    let sk_bits = f32_bits(&inp.sk);
    let vsc_bits = f32_bits(&inp.vsc);
    for kvh in 0..nkv {
        for f in 0..inp.nfill[kvh] as usize {
            let b = inp.fills[(kvh * sh.pblocks + f) * 2] as usize;
            let s = inp.fills[(kvh * sh.pblocks + f) * 2 + 1] as usize;
            for w in 0..hd / 4 {
                for off in 0..blk {
                    let src = (kvh * (hd / 4) + w) * tmax + b * blk + off;
                    let dst = (kvh * (hd / 4) + w) * ppos + s * blk + off;
                    pool_words += 1;
                    if kc_words[src] != got_pk[dst] {
                        pool_bad += 1;
                        bad_plane[0] += 1;
                        first_bad[0].get_or_insert((src, dst, kc_words[src], got_pk[dst]));
                    }
                }
            }
            for i in 0..blk * hd / 4 {
                let src = (kvh * tmax + b * blk) * (hd / 4) + i;
                let dst = (kvh * ppos + s * blk) * (hd / 4) + i;
                pool_words += 1;
                if vq_words[src] != got_pv[dst] {
                    pool_bad += 1;
                    bad_plane[1] += 1;
                    first_bad[1].get_or_insert((src, dst, vq_words[src], got_pv[dst]));
                }
            }
            for off in 0..blk {
                // the K scale is per 8-block group; the V scale is per token
                for g8 in 0..ns {
                    let src = (kvh * ns + g8) * tmax + b * blk + off;
                    let dst = (kvh * ns + g8) * ppos + s * blk + off;
                    pool_words += 1;
                    if sk_bits[src] != got_psk[dst] {
                        pool_bad += 1;
                        bad_plane[2] += 1;
                        first_bad[2].get_or_insert((src, dst, sk_bits[src], got_psk[dst]));
                    }
                }
                let src = kvh * tmax + b * blk + off;
                let dst = kvh * ppos + s * blk + off;
                pool_words += 1;
                if vsc_bits[src] != got_psv[dst] {
                    pool_bad += 1;
                    bad_plane[3] += 1;
                    first_bad[3].get_or_insert((src, dst, vsc_bits[src], got_psv[dst]));
                }
            }
        }
    }
    assert_eq!(
        pool_bad, 0,
        "pos {pos} seed {seed:#x}: {pool_bad} of {pool_words} pool words differ from the source; \
         per plane (K codes, V codes, K scales, V scales) {bad_plane:?}; first (src, dst, want, got) \
         {first_bad:?}"
    );
    // ── the flash pair, non-compact (the cache's planes) ────────────────────────────────────
    let scale = scale_of(hd);
    let spv_d = flash_partial_bytes(
        nh as u32,
        nkv as u32,
        hd as u32,
        tmax as u32,
        scale,
        nsplit,
        blk as u32,
        true,
        false,
        true,
        sh.nb() as u32,
    );
    let spv_c = flash_partial_bytes(
        nh as u32,
        nkv as u32,
        hd as u32,
        ppos as u32,
        scale,
        nsplit,
        blk as u32,
        true,
        true,
        true,
        sh.nb() as u32,
    );
    let spv_comb = flash_combine_bytes(nh as u32, hd as u32, nsplit);
    let (po_d, pm_d, pl_d, out_d) = unsafe {
        (
            g.dev(n_out * hd * 4),
            g.dev(n_out * 4),
            g.dev(n_out * 4),
            g.dev(nh * hd * 4),
        )
    };
    let (po_c, pm_c, pl_c, out_c) = unsafe {
        (
            g.dev(n_out * hd * 4),
            g.dev(n_out * 4),
            g.dev(n_out * 4),
            g.dev(nh * hd * 4),
        )
    };
    let rb = Readbacks::new(vk, n_out, hd, nh);
    let dense = unsafe {
        run_flash(
            vk,
            &g,
            &spv_d,
            &[
                q_buf, kc_buf, vq_buf, po_d, pm_d, pl_d, params, sk_buf, kept_buf, nkept_buf,
                vsc_buf,
            ],
            &spv_comb,
            &[po_d, pm_d, pl_d, out_d],
            (nh as u32) * nsplit,
            nh as u32,
            &rb,
            n_out,
            hd,
        );
        (
            words_at(rb.po.1, n_out * hd),
            words_at(rb.pm.1, n_out),
            words_at(rb.pl.1, n_out),
            words_at(rb.out.1, nh * hd),
        )
    };
    let compact = unsafe {
        run_flash(
            vk,
            &g,
            &spv_c,
            &[
                q_buf, pk, pv8, po_c, pm_c, pl_c, params, psk, kept_buf, nkept_buf, slot_buf, psv,
            ],
            &spv_comb,
            &[po_c, pm_c, pl_c, out_c],
            (nh as u32) * nsplit,
            nh as u32,
            &rb,
            n_out,
            hd,
        );
        (
            words_at(rb.po.1, n_out * hd),
            words_at(rb.pm.1, n_out),
            words_at(rb.pl.1, n_out),
            words_at(rb.out.1, nh * hd),
        )
    };
    let mut differing = 0usize;
    let mut words = 0usize;
    for (name, a, b) in [
        ("po", &dense.0, &compact.0),
        ("pm", &dense.1, &compact.1),
        ("pl", &dense.2, &compact.2),
        ("out", &dense.3, &compact.3),
    ] {
        let d = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
        if d != 0 {
            eprintln!(
                "pos {pos} seed {seed:#x}: {name}: {d} of {} words differ",
                a.len()
            );
        }
        differing += d;
        words += a.len();
    }
    assert_eq!(differing, 0, "pos {pos} seed {seed:#x}: the compact int8-V form is not the non-compact one ({differing} of {words} words differ)");
    // ── the controls: a corrupted psv, a corrupted pv8, then the restored planes ────────────
    let psv_bad_data: Vec<f32> = got_psv.iter().map(|w| f32::from_bits(*w) * 1.5).collect();
    let psv_bad = unsafe { g.up_f32(&psv_bad_data) };
    let pv8_bad_data: Vec<u32> = got_pv.iter().map(|w| w ^ 0x0101_0101).collect();
    let pv8_bad = unsafe { g.up_u32(&pv8_bad_data) };
    let run_c = |plane_v: Handle, plane_s: Handle| -> Vec<u32> {
        unsafe {
            run_flash(
                vk,
                &g,
                &spv_c,
                &[
                    q_buf, pk, plane_v, po_c, pm_c, pl_c, params, psk, kept_buf, nkept_buf,
                    slot_buf, plane_s,
                ],
                &spv_comb,
                &[po_c, pm_c, pl_c, out_c],
                (nh as u32) * nsplit,
                nh as u32,
                &rb,
                n_out,
                hd,
            );
            words_at(rb.out.1, nh * hd)
        }
    };
    let out_bad_s = run_c(pv8, psv_bad);
    let out_bad_v = run_c(pv8_bad, psv);
    let out_restored = run_c(pv8, psv);
    let moves = |a: &[u32]| a.iter().zip(&dense.3).filter(|(x, y)| x != y).count();
    let (ms, mv) = (moves(&out_bad_s), moves(&out_bad_v));
    let mr = moves(&out_restored);
    assert!(ms > 0, "pos {pos} seed {seed:#x}: a corrupted psv did not move the compact output — binding 11 is dead");
    assert!(mv > 0, "pos {pos} seed {seed:#x}: a corrupted pv8 did not move the compact output — the pool V plane is dead");
    assert_eq!(mr, 0, "pos {pos} seed {seed:#x}: the restored planes did not bring the compact output back ({mr} words)");
    // ── the numbers ─────────────────────────────────────────────────────────────────────────
    let f32s = |w: &[u32]| w.iter().map(|x| f32::from_bits(*x)).collect::<Vec<f32>>();
    let fastrow: Vec<Vec<f64>> = (0..nh).map(|h| row(&inp, sh, h, false)).collect();
    let core: Vec<Vec<f64>> = (0..nh).map(|h| row(&inp, sh, h, true)).collect();
    let (fr_abs, fr_row) = deviation(&f32s(&dense.3), &fastrow);
    let (co_abs, co_row) = deviation(&f32s(&dense.3), &core);
    let (fr_row_c, co_row_c) = (
        deviation(&f32s(&compact.3), &fastrow).1,
        deviation(&f32s(&compact.3), &core).1,
    );
    eprintln!(
        "pos {pos} seed {seed:#x}: {words} output words, {differing} differ (compact vs non-compact); pool {pool_words} words checked, {pool_bad} bad; controls: psv×1.5 moves {ms}/{}, pv8^0x01 moves {mv}/{}, restored {mr}; vs CPU fastrow: max abs {fr_abs:.3e}, row-rel {fr_row:.3e} (compact {fr_row_c:.3e}); vs f32 core: max abs {co_abs:.3e}, row-rel {co_row:.3e} (compact {co_row_c:.3e})",
        dense.3.len(),
        dense.3.len(),
    );
    assert!(
        fr_row <= 1e-4,
        "pos {pos}: the fastrow bound exceeded ({fr_row:.3e})"
    );
    assert!(
        co_row <= 0.1,
        "pos {pos}: the int8 tolerance exceeded ({co_row:.3e})"
    );
    Totals {
        cases: 1,
        words,
        differing,
        pool_words,
        pool_bad,
        control_moves: ms + mv,
        fastrow_row_dev: fr_row,
        core_row_dev: co_row,
        core_abs_dev: co_abs,
    }
}

fn add(t: &mut Totals, c: &Totals) {
    t.cases += c.cases;
    t.words += c.words;
    t.differing += c.differing;
    t.pool_words += c.pool_words;
    t.pool_bad += c.pool_bad;
    t.control_moves += c.control_moves;
    t.fastrow_row_dev = t.fastrow_row_dev.max(c.fastrow_row_dev);
    t.core_row_dev = t.core_row_dev.max(c.core_row_dev);
    t.core_abs_dev = t.core_abs_dev.max(c.core_abs_dev);
}

#[test]
fn compact_int8_v_flash_is_the_non_compact_form_bit_for_bit() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", vk.device_name);
    let mut total = Totals::default();
    for sh in &SHAPES {
        let mut t = Totals::default();
        // three positions — a short one (fewer blocks than pool slots), a partial cone block
        // past the pool's span, the full store — each at two seeds
        let positions = [
            2 * sh.blk + 1,
            (3 * sh.tmax / 4 + 1).max(4 * sh.blk),
            sh.tmax - 1,
        ];
        for pos in positions {
            for seed in [0x646_0000_u64, 0x646_ffff] {
                add(&mut t, &run_case(&vk, sh, pos, seed ^ (pos as u64) << 32));
            }
        }
        eprintln!(
            "shape {:?}: {} cases, {} output words, {} differ; pool {} words, {} bad; controls moved {} outputs; max row-rel dev vs fastrow {:.3e}, vs f32 core {:.3e} (max abs {:.3e})",
            sh, t.cases, t.words, t.differing, t.pool_words, t.pool_bad, t.control_moves, t.fastrow_row_dev, t.core_row_dev, t.core_abs_dev
        );
        add(&mut total, &t);
    }
    eprintln!(
        "TOTAL: {} cases, {} output words, {} differ; pool {} words, {} bad; controls moved {} outputs; max row-rel dev vs fastrow {:.3e}, vs f32 core {:.3e} (max abs {:.3e})",
        total.cases, total.words, total.differing, total.pool_words, total.pool_bad, total.control_moves, total.fastrow_row_dev, total.core_row_dev, total.core_abs_dev
    );
}
