//! **The split-K flash is bit-identical run to run at the serving chain's shape** (Orca item 633):
//! `flash_partial_module` in the knot form the qwen4exp chain dispatches (nh 16, nkv 2, hd 256,
//! tmax 4096, nsplit 32, blk 4, the kept list of every complete pool plus the tail), at the two
//! positions the chain's own two-run diff named — 1024 (the first slice length of 33 keys) and
//! 2016 (the residual form's onset at nsplit 64) — dispatched `REPEATS` times, each submit read
//! back and compared bit for bit with the first; then the first read against a CPU reference
//! (the int8 DP4A score chart, the f16 V, the per-token K scale, the slice's max / sum / output).
//!
//! MEASURED on the build box's RTX 3060 (driver 580.196.07) before the fix: with the slice's scores
//! staged in the workgroup's shared array, a few (head, split) workgroups per dispatch read back
//! values pass 1 had not written (the slice max exact, the slice sum impossible), so two dispatches
//! of the same inputs differed; with the scores staged in the workgroup's own `po` row they do not.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_flash_partial_repeat -- --nocapture
//! ```
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows the gpu_qsa_idx test"
)]

use apeiron::gpu::decode::{make_step_named, rec_step, GpuCtx};
use apeiron::gpu::nn::{flash_partial_bytes, flash_partial_recompute_bytes};
use apeiron::gpu::vulkan::*;

const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const TMAX: usize = 4096;
const NSPLIT: u32 = 32;
const BLK: usize = 4;
const KPOOL: usize = 4;
const NB: usize = TMAX / KPOOL;
const SCALE: f32 = 0.3125; // 1/(hd·8)^0.5 ≈ the chain's attention scale; any value exercises the chart
const REPEATS: usize = 48;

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
}

/// f32 → f16 bits, round-to-nearest-even (the test's V values are exact in f16, so any correct
/// conversion gives the same bits).
fn f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7f_ffff;
    if exp == 0 && mant == 0 {
        return sign;
    }
    let e = exp - 127 + 15;
    assert!(
        (0..31).contains(&e),
        "the test's V values are normal in f16: {v}"
    );
    let m = (mant >> 13) as u16;
    let round = ((mant >> 12) & 1) as u16;
    let sticky = (mant & 0xfff != 0) as u16;
    let mut bits = sign | ((e as u16) << 10) | m;
    if round == 1 && (sticky == 1 || m & 1 == 1) {
        bits += 1;
    }
    bits
}

/// The kernel's int8 code: `v/scale` rounded half away from zero, clamped to ±127.
fn int8_code(v: f32, scale: f32) -> i32 {
    let q = v / scale;
    let qa = if q > 0.0 { q + 0.5 } else { q - 0.5 };
    qa.clamp(-127.0, 127.0) as i32
}

struct Inputs {
    q: Vec<f32>,
    /// int8 K codes, `kc[(kvh·(hd/4) + w)·tmax + s]` holding the four codes of dims 4w..4w+3
    kc: Vec<i8>,
    sk: Vec<f32>,
    v: Vec<f32>,
    kept: Vec<u32>,
    nkept: Vec<u32>,
    pos: usize,
}

fn build_inputs(pos: usize, seed: u64) -> Inputs {
    let n = pos + 1;
    let n_pool = n / KPOOL;
    let tail = n_pool * KPOOL < n;
    assert!(n_pool + usize::from(tail) <= NB);
    let mut rng = Lcg(seed);
    // the query: k/127 for integer k, one |k| = 127 per head, so the int8 chart is exact
    let mut q = vec![0f32; NH * HD];
    for h in 0..NH {
        for i in 0..HD {
            let k = ((rng.unit() * 126.5) as i32).clamp(-126, 126);
            q[h * HD + i] = k as f32 / 127.0;
        }
        q[h * HD + h % HD] = 1.0;
    }
    let kc: Vec<i8> = (0..NKV * (HD / 4) * 4 * TMAX)
        .map(|_| (rng.unit() * 127.0) as i32 as i8)
        .collect();
    let sk: Vec<f32> = (0..NKV * TMAX)
        .map(|_| 0.5 + 0.5 * (rng.unit() + 1.0) as f32)
        .collect();
    // V: k/256 for integer k, exact in f16
    let v: Vec<f32> = (0..NKV * TMAX * HD)
        .map(|_| ((rng.unit() * 256.0) as i32) as f32 / 256.0)
        .collect();
    // every complete pool kept in order, plus the tail pool
    let mut kept = vec![0u32; NH * NB];
    let mut nkept = vec![0u32; NH];
    for h in 0..NH {
        for p in 0..n_pool {
            kept[h * NB + p] = p as u32;
        }
        if tail {
            kept[h * NB + n_pool] = n_pool as u32;
        }
        nkept[h] = (n_pool + usize::from(tail)) as u32;
    }
    Inputs {
        q,
        kc,
        sk,
        v,
        kept,
        nkept,
        pos,
    }
}

/// The CPU reference of one (head, slice): `(m, l, o)` — the slice's max over its valid keys, the
/// sum of `exp(s − m)` and the un-normalized `Σ exp(s − m)·V[s]`, in the kernel's chart.
fn reference(inp: &Inputs) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = inp.pos + 1;
    let nba = n.div_ceil(BLK);
    let group = NH / NKV;
    let mut pm = vec![0f32; NH * NSPLIT as usize];
    let mut pl = vec![0f32; NH * NSPLIT as usize];
    let mut po = vec![0f32; NH * NSPLIT as usize * HD];
    for h in 0..NH {
        let kvh = h / group;
        let qamax = (0..HD)
            .map(|i| inp.q[h * HD + i].abs())
            .fold(0f32, f32::max);
        let sq = qamax * (1.0 / 127.0);
        let qq: Vec<i32> = (0..HD).map(|i| int8_code(inp.q[h * HD + i], sq)).collect();
        let nk = inp.nkept[h] as usize;
        let lastb = inp.kept[h * NB + nk - 1];
        let pad = if lastb as usize >= nba - 1 {
            (nba * BLK - n) as u32
        } else {
            0
        };
        let vtot = (nk as u32 * BLK as u32 - pad) as usize;
        let vlen = vtot.div_ceil(NSPLIT as usize);
        for s in 0..NSPLIT as usize {
            let v0 = s * vlen;
            let v1 = (v0 + vlen).min(vtot);
            let hs = h * NSPLIT as usize + s;
            if v0 >= vtot {
                pm[hs] = -1.0e30;
                continue;
            }
            let mut scs = Vec::new();
            for v in v0..v1 {
                let j = v / BLK;
                let b = inp.kept[h * NB + j] as usize;
                let key = b * BLK + v % BLK;
                if key >= n {
                    scs.push((-1.0e30f32, key, false));
                    continue;
                }
                let mut fsum = 0i32;
                for w in 0..HD / 4 {
                    // the word at `kcq[(kvh·(hd/4) + w)·tmax + key]`: the codes of dims 4w..4w+3
                    let base = ((kvh * (HD / 4) + w) * TMAX + key) * 4;
                    for b4 in 0..4 {
                        fsum += qq[w * 4 + b4] * i32::from(inp.kc[base + b4]);
                    }
                }
                let skv = inp.sk[kvh * TMAX + key];
                let t0 = SCALE * sq;
                let t1 = t0 * skv;
                scs.push((t1 * fsum as f32, key, true));
            }
            let m = scs.iter().map(|&(s, _, _)| s).fold(-1.0e30f32, f32::max);
            let mut l = 0f32;
            let mut o = vec![0f32; HD];
            for &(s, key, valid) in &scs {
                let e = if valid { (s - m).exp() } else { 0.0 };
                l += e;
                if valid {
                    for i in 0..HD {
                        o[i] += e * inp.v[(kvh * TMAX + key) * HD + i];
                    }
                }
            }
            pm[hs] = m;
            pl[hs] = l;
            po[hs * HD..(hs + 1) * HD].copy_from_slice(&o);
        }
    }
    (pm, pl, po)
}

fn host_buf(vk: &Vk, n: usize) -> (Handle, *mut f32) {
    unsafe {
        let (b, m) = vk
            .buffer(
                (n * 4) as u64,
                BUFFER_USAGE_TRANSFER_DST,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
            .expect("readback buffer");
        (b, vk.map(m).cast::<f32>())
    }
}

fn run_case(vk: &Vk, pos: usize, seed: u64, recompute: bool) -> usize {
    let inp = build_inputs(pos, seed);
    let (g, _stage) = GpuCtx::new(vk).expect("GpuCtx::new");
    let n_out = NH * NSPLIT as usize;
    let q_buf = unsafe { g.up_f32(&inp.q) };
    let kc_words: Vec<u32> = (0..NKV * (HD / 4) * TMAX)
        .map(|idx| {
            (0..4).fold(0u32, |acc, b| {
                acc | ((inp.kc[idx * 4 + b] as u8 as u32) << (8 * b))
            })
        })
        .collect();
    let kc_buf = unsafe { g.up_u32(&kc_words) };
    let sk_buf = unsafe { g.up_f32(&inp.sk) };
    let v_words: Vec<u32> = (0..NKV * TMAX * HD / 2)
        .map(|idx| {
            let lo = f16_bits(inp.v[idx * 2]) as u32;
            let hi = f16_bits(inp.v[idx * 2 + 1]) as u32;
            lo | (hi << 16)
        })
        .collect();
    let v_buf = unsafe { g.up_u32(&v_words) };
    let params = unsafe { g.up_u32(&[pos as u32, 4754]) };
    let kept_buf = unsafe { g.up_u32(&inp.kept) };
    let nkept_buf = unsafe { g.up_u32(&inp.nkept) };
    let po = unsafe { g.dev(n_out * HD * 4) };
    let pm = unsafe { g.dev(n_out * 4) };
    let pl = unsafe { g.dev(n_out * 4) };
    let spv = if recompute {
        flash_partial_recompute_bytes(
            NH as u32,
            NKV as u32,
            HD as u32,
            TMAX as u32,
            SCALE,
            NSPLIT,
            BLK as u32,
            true,
            false,
            false,
            NB as u32,
        )
    } else {
        flash_partial_bytes(
            NH as u32,
            NKV as u32,
            HD as u32,
            TMAX as u32,
            SCALE,
            NSPLIT,
            BLK as u32,
            true,
            false,
            false,
            NB as u32,
        )
    };
    let step = unsafe {
        make_step_named(
            &g,
            &spv,
            &[
                q_buf, kc_buf, v_buf, po, pm, pl, params, sk_buf, kept_buf, nkept_buf,
            ],
            (NH as u32) * NSPLIT,
            1,
            "flash_partial",
        )
    };
    let (rb_o, p_o) = host_buf(vk, n_out * HD);
    let (rb_m, p_m) = host_buf(vk, n_out);
    let (rb_l, p_l) = host_buf(vk, n_out);
    let mut snaps: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
    for _ in 0..REPEATS {
        let cb = unsafe { vk.command_buffer() };
        unsafe {
            vk.begin(cb);
            rec_step(vk, cb, &step);
            vk.barrier(
                cb,
                STAGE_COMPUTE,
                STAGE_TRANSFER,
                ACCESS_SHADER_WRITE,
                ACCESS_TRANSFER_READ,
            );
            for (src, dst, n) in [(po, rb_o, n_out * HD), (pm, rb_m, n_out), (pl, rb_l, n_out)] {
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
        let read = |p: *mut f32, n: usize| unsafe { std::slice::from_raw_parts(p, n).to_vec() };
        snaps.push((read(p_o, n_out * HD), read(p_m, n_out), read(p_l, n_out)));
    }
    // 1. every repeat bit-identical to the first
    let first = &snaps[0];
    let mut bad = 0usize;
    for (r, s) in snaps.iter().enumerate().skip(1) {
        for (name, a, b) in [
            ("part_o", &first.0, &s.0),
            ("part_m", &first.1, &s.1),
            ("part_l", &first.2, &s.2),
        ] {
            let diffs = a
                .iter()
                .zip(b.iter())
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            if diffs != 0 && bad < 8 {
                let at = a
                    .iter()
                    .zip(b.iter())
                    .position(|(x, y)| x.to_bits() != y.to_bits())
                    .unwrap_or(0);
                eprintln!(
                    "pos {pos} repeat {r}: {name} differs in {diffs} values (first at index {at})"
                );
            }
            bad += usize::from(diffs != 0);
        }
    }
    // 2. the first read against the CPU reference (the exp and the sum orders differ: a bound)
    let (rm, rl, ro) = reference(&inp);
    let rel = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| {
                let d = (f64::from(*x) - f64::from(*y)).abs();
                let s = f64::from(*y).abs().max(1.0);
                d / s
            })
            .fold(0.0, f64::max)
    };
    let (dm, dl, do_) = (rel(&rm, &first.1), rel(&rl, &first.2), rel(&ro, &first.0));
    eprintln!(
        "pos {pos} ({}): {REPEATS} repeats, {bad} differing buffer reads; vs CPU reference: max rel m {dm:.3e} l {dl:.3e} o {do_:.3e}",
        if recompute { "recompute form" } else { "legacy shared-stage form" }
    );
    if recompute {
        assert_eq!(bad, 0, "pos {pos}: {bad} of {} buffer reads differ from the first across {REPEATS} dispatches of the same inputs", REPEATS * 3);
        assert!(
            dm <= 1e-6 && dl <= 1e-4 && do_ <= 1e-4,
            "pos {pos}: reference bound exceeded (m {dm:.3e}, l {dl:.3e}, o {do_:.3e})"
        );
    }
    bad
}

#[test]
fn flash_partial_is_bit_identical_across_dispatches_at_the_chain_shape() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", vk.device_name);
    for (pos, seed) in [(1024usize, 0x633_1024u64), (2016, 0x633_2016)] {
        // the control: the legacy shared-stage form's own count, printed, not asserted
        let legacy = run_case(&vk, pos, seed, false);
        run_case(&vk, pos, seed, true);
        println!("pos {pos}: legacy form {legacy} differing buffer reads (control, not asserted); recompute form 0");
    }
}
