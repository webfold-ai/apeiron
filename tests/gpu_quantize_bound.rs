//! **The one-pass quantize emitter stays inside its three output streams at `n/32 < wg`.**
//!
//! Orca item 631. PR 80 (Orca item 573) replaced the two lane-strided loops of
//! `Kb::emit_quantize_from_shared` (`b ∈ (tid..n/32).step_by(wg)`, `c ∈ (tid..n/4).step_by(wg)`)
//! with round-strided ones that put no bound on `b` or `c`. At dff 1024 (32 blocks in a 256-lane
//! group, the serving chain's shared pair) the lanes `b ∈ [32, 256)` then wrote `scales` and `xs`
//! past their 32 entries — into the next slots of a routed batch — and the shared scale array
//! past its end. This crate's own harness never saw it: every output buffer is its own
//! allocation, so the write landed in that allocation's padding, while the serving crate's pooled
//! layout put the next row's scales there.
//!
//! So each pin here gives the kernel an output buffer with room for a whole workgroup's worth of
//! indices and sets everything behind the kernel's own `n/32` scales, `n/32` sums and `n/4` words
//! to a sentinel before the dispatch; one workgroup writes, so there is no race and no
//! validation layer:
//!
//! * `quantize_vec` at `n = 1024` (the block stage past the end) and at `n = 512` (16 blocks and
//!   128 words: both stages past the end): the chart is bit-identical to
//!   [`apeiron::gpu::nn::quantize_chart_ref`] and every sentinel is intact;
//! * `silu_mul_q_slot` at `dff = 1024` and at `dff = 512`, one workgroup at `gid.y = 0` over
//!   buffers with room for eight slots: the slot's chart is bit-identical to `quantize_chart_ref`
//!   of `g·u` — the gate is at least 89, where `1 + exp(−g)` rounds to 1 in binary32 and the
//!   kernel's `silu(g)·u` is the CPU's `g·u` — and the seven slots behind it are intact.
//!
//! The sentinel is a finite bit pattern the emitter does not produce: its scale is
//! `fmax(|x|, 1e-12)/127` of whatever the lane read past the shared array, never that number.
//! At v0.4.0 the first lane past `n/32` overwrote a sentinel in each row: RED at the tag, GREEN
//! at the head.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_quantize_bound -- --nocapture
//! ```
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows the gpu_glue_moe_folds test"
)]

use apeiron::gpu::decode::{make_step_named, rec_step, GpuCtx};
use apeiron::gpu::nn::{quantize_chart_ref, quantize_vec_bytes, silu_mul_q_slot_bytes};
use apeiron::gpu::vulkan::*;

/// The lane count of every module here, and so the width of the sentinel region behind the
/// kernel's own outputs: at the shapes pinned, `b` and `c` never reach it.
const WG: usize = 256;
/// A finite bit pattern (about 1.4e16) that the emitter's scale and block sum do not produce.
const SENTINEL: u32 = 0x5a5a_5a5a;
/// The slots of room behind the one slot the slot kernel is dispatched for.
const SLOTS_ROOM: usize = 8;

fn load() -> Option<Vk> {
    match unsafe { Vk::load() } {
        Ok(vk) => {
            println!("device: {}", vk.device_name);
            Some(vk)
        }
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            None
        }
    }
}

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        (2.0 * u - 1.0) as f32
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn host_buf(vk: &Vk, n: usize) -> (Handle, *mut u32) {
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

/// Run one dispatch over `inputs` (uploaded fresh) and return every BINDING's content as raw
/// 32-bit lanes; `alias[b]` names the input buffer binding `b` is bound to (two bindings may name
/// one buffer — the fused gate/up form's shape).
fn run_step(
    vk: &Vk,
    spv: &[u8],
    inputs: &[Vec<u32>],
    alias: &[usize],
    gx: u32,
    gy: u32,
) -> Vec<Vec<u32>> {
    let (g, _stage) = GpuCtx::new(vk).expect("GpuCtx::new");
    let ups: Vec<Handle> = inputs.iter().map(|v| unsafe { g.up_u32(v) }).collect();
    let bufs: Vec<Handle> = alias.iter().map(|&a| ups[a]).collect();
    let step = unsafe { make_step_named(&g, spv, &bufs, gx, gy, "quantize_bound") };
    let backs: Vec<(Handle, *mut u32)> = alias
        .iter()
        .map(|&a| host_buf(vk, inputs[a].len()))
        .collect();
    let copies: Vec<(Handle, Handle, *mut u32, usize)> = bufs
        .iter()
        .zip(&backs)
        .zip(alias)
        .map(|((b, (hb, hp)), &a)| (*b, *hb, *hp, inputs[a].len()))
        .collect();
    // One-shot test work: one command buffer from the device pool, never freed (Orca item 662).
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
        for (src, dst, _, n) in &copies {
            let region = BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: (*n * 4) as u64,
            };
            (vk.copy_buffer)(cb, *src, *dst, 1, &region);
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
    copies
        .iter()
        .map(|(_, _, ptr, n)| unsafe { std::slice::from_raw_parts(*ptr, *n).to_vec() })
        .collect()
}

/// How many lanes of `buf[..]` no longer carry the sentinel.
fn overwritten(buf: &[u32]) -> usize {
    buf.iter().filter(|&&x| x != SENTINEL).count()
}

/// `quantize_vec` at `n`: bindings 0 = in (f32, n), 1 = xq (n/4 words), 2 = scales (n/32),
/// 3 = xs (n/32); dispatch `(1, 1)` (`tid` is the global id, so one workgroup is one `WG`-lane
/// range). The three outputs have room for `WG` lanes each, the room behind
/// the kernel's own `n/4` / `n/32` entries at the sentinel.
fn quantize_vec_row(vk: &Vk, n: usize, dpw: u32, x: &[f32]) {
    let mut xq = vec![SENTINEL; WG];
    let mut sc = vec![SENTINEL; WG];
    let mut xs = vec![SENTINEL; WG];
    for v in [&mut xq[..n / 4], &mut sc[..n / 32], &mut xs[..n / 32]] {
        v.fill(0);
    }
    let out = run_step(
        vk,
        &quantize_vec_bytes(n as u32, dpw),
        &[bits(x), xq, sc, xs],
        &[0, 1, 2, 3],
        1,
        1,
    );
    let reference = quantize_chart_ref(&bits(x), dpw);
    let xq_same = out[1][..n / 4] == reference.xq[..];
    let sc_same = out[2][..n / 32] == reference.scale[..];
    let xs_same = out[3][..n / 32] == reference.sum[..];
    let tail_xq = overwritten(&out[1][n / 4..]);
    let tail_sc = overwritten(&out[2][n / 32..]);
    let tail_xs = overwritten(&out[3][n / 32..]);
    let blocks = n / 32;
    let words = n / 4;
    println!(
        "quantize_vec n={n} dpw={dpw} ({blocks} blocks, {words} words, {WG} lanes): xq bit-identical to quantize_chart_ref: {xq_same}; scales: {sc_same}; xs: {xs_same}; sentinel lanes overwritten behind xq: {tail_xq} of {}, behind scales: {tail_sc} of {}, behind xs: {tail_xs} of {}",
        WG - words,
        WG - blocks,
        WG - blocks,
    );
    assert!(
        xq_same && sc_same && xs_same,
        "quantize_vec n={n}: the chart drifted from the reference"
    );
    assert_eq!(
        tail_xq + tail_sc + tail_xs,
        0,
        "quantize_vec n={n}: the emitter wrote past its own outputs"
    );
}

#[test]
fn quantize_vec_stays_inside_its_outputs_when_the_blocks_are_fewer_than_the_lanes() {
    let Some(vk) = load() else {
        return;
    };
    let mut rng = Lcg(0x0631_0000_0000_0001);
    for n in [1024usize, 512] {
        let x: Vec<f32> = (0..n)
            .map(|i| {
                let u = rng.unit();
                if i % 97 == 0 {
                    u * 64.0
                } else {
                    u
                }
            })
            .collect();
        quantize_vec_row(&vk, n, 1, &x);
        quantize_vec_row(&vk, n, 4, &x);
    }
}

/// `silu_mul_q_slot` at `dff`, one workgroup at `gid.y = 0`: bindings 0 = g, 1 = u (the same
/// buffer, `u` one `dff` past `g`), 2 = xq (`dff/4` words per slot), 3 = scales (`dff/32` per
/// slot), 4 = xs (`dff/32` per slot); dispatch `(1, 1)`. The outputs have room for `SLOTS_ROOM`
/// slots; everything
/// behind slot 0's own entries is at the sentinel.
fn silu_mul_q_slot_row(vk: &Vk, dff: usize, dpw: u32, rng: &mut Lcg) {
    // gate at [0, dff), up at [dff, 2·dff); the gate is ≥ 89 so silu(g) = g exactly in binary32
    let g: Vec<f32> = (0..dff)
        .map(|_| 89.0 + 16.0 * (0.5 + 0.5 * rng.unit()))
        .collect();
    let u: Vec<f32> = (0..dff)
        .map(|i| {
            let v = rng.unit();
            if i % 97 == 0 {
                v * 64.0
            } else {
                v
            }
        })
        .collect();
    let gu: Vec<u32> = bits(&g).into_iter().chain(bits(&u)).collect();
    let xq_n = SLOTS_ROOM * dff / 4;
    let blk_n = SLOTS_ROOM * dff / 32;
    let mut xq = vec![SENTINEL; xq_n];
    let mut sc = vec![SENTINEL; blk_n];
    let mut xs = vec![SENTINEL; blk_n];
    xq[..dff / 4].fill(0);
    sc[..dff / 32].fill(0);
    xs[..dff / 32].fill(0);
    let out = run_step(
        vk,
        &silu_mul_q_slot_bytes(dff as u32, dpw),
        &[gu.clone(), gu, xq, sc, xs],
        &[0, 0, 2, 3, 4],
        1,
        1,
    );
    let gu_f: Vec<f32> = (0..2 * dff).map(|i| f32::from_bits(out[0][i])).collect();
    let product: Vec<f32> = (0..dff).map(|i| gu_f[i] * gu_f[dff + i]).collect();
    let reference = quantize_chart_ref(&bits(&product), dpw);
    let xq_same = out[2][..dff / 4] == reference.xq[..];
    let sc_same = out[3][..dff / 32] == reference.scale[..];
    let xs_same = out[4][..dff / 32] == reference.sum[..];
    let tail_xq = overwritten(&out[2][dff / 4..]);
    let tail_sc = overwritten(&out[3][dff / 32..]);
    let tail_xs = overwritten(&out[4][dff / 32..]);
    println!(
        "silu_mul_q_slot dff={dff} dpw={dpw} ({} blocks, {} words per slot, {WG} lanes, room for {SLOTS_ROOM} slots): slot 0 xq bit-identical to quantize_chart_ref of g·u: {xq_same}; scales: {sc_same}; xs: {xs_same}; sentinel lanes overwritten behind xq: {tail_xq} of {}, behind scales: {tail_sc} of {}, behind xs: {tail_xs} of {}",
        dff / 32,
        dff / 4,
        xq_n - dff / 4,
        blk_n - dff / 32,
        blk_n - dff / 32,
    );
    assert!(
        xq_same && sc_same && xs_same,
        "silu_mul_q_slot dff={dff}: slot 0 drifted from the reference"
    );
    assert_eq!(
        tail_xq + tail_sc + tail_xs,
        0,
        "silu_mul_q_slot dff={dff}: the emitter wrote into the slots behind its own"
    );
}

#[test]
fn silu_mul_q_slot_stays_inside_its_slot_when_the_blocks_are_fewer_than_the_lanes() {
    let Some(vk) = load() else {
        return;
    };
    let mut rng = Lcg(0x0631_0000_0000_0002);
    for dff in [1024usize, 512] {
        silu_mul_q_slot_row(&vk, dff, 1, &mut rng);
        silu_mul_q_slot_row(&vk, dff, 8, &mut rng);
    }
}
