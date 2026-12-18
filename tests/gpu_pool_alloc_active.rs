//! **`pool_alloc` never serves a completed block's partial copy** (Orca item 649).
//!
//! `pool_alloc_module` is the compact pool's device allocator: pass 1 stamps the kept blocks that
//! are mapped (hits) and clears an unsealed kept block, pass 2 places the misses and emits the
//! `(block, slot)` fills `pool_fill` executes. The active block `pos / blk` is rewritten by
//! `fused_rope_kv` every step, so its copy is partial until the step it completes. At v0.4.1 the
//! unsealed test reached the active block only through a KEPT entry, and under the serving chain's
//! cut a pool that completes (`pos+1` a multiple of `blk`) has no tail entry — so a block could be
//! absent from the list on the step it completed, keep the copy its last fill wrote, and be served
//! as a sealed HIT by the first later step that selected it. The kernel now unmaps the active
//! block before it reads the kept list.
//!
//! This drives the real kernel over a 21-position walk (blk 4, the chain's kpool; 16 heads on
//! 2 kv-heads; 8 slots) with a host model of `pool_fill`: a fill copies the store's block, and a
//! position the walk has not reached reads as a sentinel. After every dispatch it checks what the
//! compact flash relies on — every kept block's pool copy holds the store's word at every written
//! position, `slot_of` and `block_at` are a bijection, no overflow is counted. Two walks:
//! `completed_block_dropped_then_kept_again` (blocks 2 and 4 complete unselected and return one
//! step later) and `completed_block_kept_every_step` (the same positions with every completing
//! block kept: block 2 is a hit at position 12, no fill).
//!
//! MEASURED on the build box's RTX 3060 (driver 580.196.07): the v0.4.1 kernel serves block 2
//! from the slot its position-10 fill wrote and reads the sentinel at its position 11 from
//! position 12 on, in both kv-heads (16 heads), and block 4's position 19 from position 20; the
//! kernel with the active-block clear reads the store's word at every written position of both
//! walks (`logs/04-red-*.log`, `logs/04-green-*.log` on the build box).
//!
//! ```text
//! cargo test --release --features gpu --test gpu_pool_alloc_active -- --nocapture
//! ```
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows the gpu_flash_partial_repeat test"
)]

use apeiron::gpu::decode::{make_step_named, rec_step, GpuCtx, Step};
use apeiron::gpu::nn::pool_alloc_bytes;
use apeiron::gpu::vulkan::*;

const NH: u32 = 16;
const NKV: u32 = 2;
const BLK: u32 = 4; // the chain's kpool
const NB: u32 = 16; // the kept list's width per head
const MAXBLK: u32 = 16; // slot_of's stride per kv-head
const P: u32 = 8; // pool slots per kv-head
const MAXFILL: u32 = 8;
const POSITIONS: usize = 21;
const EMPTY: u32 = 0xFFFF_FFFF;
/// A store position the walk has not reached: a sealed read of it is the stale read.
const UNWRITTEN: u32 = 0xDEAD_0000;
/// `VK_ACCESS_HOST_WRITE_BIT` (the runtime declares `ACCESS_HOST_READ` only).
const ACCESS_HOST_WRITE: u32 = 1 << 14;
/// The positions at which the `drop` walk leaves the completing block out.
const DROPPED_AT: [usize; 2] = [11, 19];

fn store(p: usize) -> u32 {
    0x1000_0000 + p as u32
}

/// The kept list at `pos`, every head: blocks `0..=pos/BLK`. With `drop`, the block that completes
/// at `DROPPED_AT` (`pos+1` a multiple of `BLK`) is left out, as the chain's cut leaves out a pool
/// it does not select.
fn kept_at(pos: usize, drop: bool) -> Vec<u32> {
    let tail = (pos / BLK as usize) as u32;
    if drop && DROPPED_AT.contains(&pos) {
        (0..tail).collect()
    } else {
        (0..=tail).collect()
    }
}

/// A host-visible, host-coherent u32 buffer the kernel reads and writes through its binding and
/// this test through the mapped pointer.
struct Buf {
    handle: Handle,
    ptr: *mut u32,
    n: usize,
}

impl Buf {
    unsafe fn new(vk: &Vk, n: usize) -> Buf {
        let (handle, mem) = vk
            .buffer(
                (n * 4) as u64,
                BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST,
                MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
            )
            .expect("host-visible buffer");
        Buf {
            handle,
            ptr: vk.map(mem).cast::<u32>(),
            n,
        }
    }

    fn write(&self, v: &[u32]) {
        assert_eq!(v.len(), self.n, "buffer length");
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.ptr, self.n) }
    }

    fn read(&self) -> Vec<u32> {
        unsafe { std::slice::from_raw_parts(self.ptr, self.n).to_vec() }
    }
}

/// One dispatch of `pool_alloc`: the host's writes are made visible, the kernel runs, its writes
/// are made visible to the host, and the submit completes.
fn dispatch(vk: &Vk, step: &Step) {
    unsafe {
        let cb = vk.command_buffer();
        vk.begin(cb);
        vk.barrier(
            cb,
            STAGE_HOST,
            STAGE_COMPUTE,
            ACCESS_HOST_WRITE,
            ACCESS_SHADER_READ,
        );
        rec_step(vk, cb, step);
        vk.barrier(
            cb,
            STAGE_COMPUTE,
            STAGE_HOST,
            ACCESS_SHADER_WRITE,
            ACCESS_HOST_READ,
        );
        check((vk.end_cb)(cb), "vkEndCommandBuffer");
        vk.submit_wait(cb);
    }
}

fn idx(kvh: u32, s: u32, off: u32) -> usize {
    ((kvh * P + s) * BLK + off) as usize
}

/// The walk. Returns the stale position reads (a kept block served from a slot whose copy does not
/// hold the store's word at a position the walk has written), the first eight of them described,
/// and the `(position, block)` fills.
fn walk(vk: &Vk, drop: bool) -> (usize, Vec<String>, Vec<(usize, u32)>) {
    let (g, _stage) = GpuCtx::new(vk).expect("GpuCtx::new");
    unsafe {
        let kept = Buf::new(vk, (NH * NB) as usize);
        let nkept = Buf::new(vk, NH as usize);
        let slot_of = Buf::new(vk, (NKV * MAXBLK) as usize);
        let block_at = Buf::new(vk, (NKV * P) as usize);
        let last_used = Buf::new(vk, (NKV * P) as usize);
        let slot = Buf::new(vk, (NH * NB) as usize);
        let fills = Buf::new(vk, (NKV * MAXFILL * 2) as usize);
        let nfill = Buf::new(vk, (NKV * 2) as usize);
        let params = Buf::new(vk, 1);
        let spv = pool_alloc_bytes(NH, NKV, NB, MAXBLK, P, MAXFILL, BLK);
        let step = make_step_named(
            &g,
            &spv,
            &[
                kept.handle,
                nkept.handle,
                slot_of.handle,
                block_at.handle,
                last_used.handle,
                slot.handle,
                fills.handle,
                nfill.handle,
                params.handle,
            ],
            NKV,
            1,
            "pool_alloc",
        );
        eprintln!(
            "pool_alloc: {} words, {} bytes; dispatch ({NKV}, 1, 1)",
            spv.len() / 4,
            spv.len()
        );
        let mut map = vec![EMPTY; (NKV * MAXBLK) as usize];
        let mut at = vec![EMPTY; (NKV * P) as usize];
        let mut used = vec![0u32; (NKV * P) as usize];
        // the pool planes pool_fill writes, and the position each slot was last filled at
        let mut pool = vec![UNWRITTEN; (NKV * P * BLK) as usize];
        let mut filled_at = vec![usize::MAX; (NKV * P) as usize];
        let group = NH / NKV;
        let mut stale = Vec::new();
        let mut total_stale = 0usize;
        let mut fills_at = Vec::new();
        for pos in 0..POSITIONS {
            let list = kept_at(pos, drop);
            let mut kept_v = vec![EMPTY; (NH * NB) as usize];
            let mut nkept_v = vec![0; NH as usize];
            for h in 0..NH as u32 {
                for (j, b) in list.iter().enumerate() {
                    kept_v[(h * NB) as usize + j] = *b;
                }
                nkept_v[h as usize] = list.len() as u32;
            }
            kept.write(&kept_v);
            nkept.write(&nkept_v);
            slot_of.write(&map);
            block_at.write(&at);
            last_used.write(&used);
            params.write(&[pos as u32]);
            slot.write(&vec![EMPTY; (NH * NB) as usize]);
            fills.write(&vec![EMPTY; (NKV * MAXFILL * 2) as usize]);
            nfill.write(&vec![0; (NKV * 2) as usize]);
            dispatch(vk, &step);
            let slot_v = slot.read();
            let fills_v = fills.read();
            let nfill_v = nfill.read();
            map = slot_of.read();
            at = block_at.read();
            used = last_used.read();
            // pool_fill: each (block, slot) pair copies the store's block; a position the walk
            // has not reached is not written in the store, and the copy carries that
            let mut misses = 0usize;
            for kvh in 0..NKV {
                let n = nfill_v[kvh as usize];
                assert!(
                    n <= MAXFILL,
                    "pos {pos}: nfill[{kvh}] = {n} exceeds maxfill"
                );
                assert_eq!(
                    nfill_v[(NKV + kvh) as usize],
                    0,
                    "pos {pos}: overflow counted for kv-head {kvh} (P < |kept|)"
                );
                for i in 0..n {
                    let b = fills_v[(kvh * MAXFILL * 2 + i * 2) as usize];
                    let s = fills_v[(kvh * MAXFILL * 2 + i * 2 + 1) as usize];
                    assert!(s < P, "pos {pos}: fill {i} of kv-head {kvh} names slot {s}");
                    for off in 0..BLK {
                        let p = b as usize * BLK as usize + off as usize;
                        pool[idx(kvh, s, off)] = if p <= pos { store(p) } else { UNWRITTEN };
                    }
                    filled_at[(kvh * P + s) as usize] = pos;
                    misses += 1;
                    fills_at.push((pos, b));
                }
            }
            // the bijection the kernel's own comment states: slot_of[b] = s <=> block_at[s] = b
            for kvh in 0..NKV {
                for b in 0..MAXBLK {
                    let s = map[(kvh * MAXBLK + b) as usize];
                    if s < P {
                        assert_eq!(
                            at[(kvh * P + s) as usize],
                            b,
                            "pos {pos}: slot_of[{b}] = {s} but block_at[{s}] differs (kv-head {kvh})"
                        );
                    }
                }
                for s in 0..P {
                    let b = at[(kvh * P + s) as usize];
                    if b < MAXBLK {
                        assert_eq!(
                            map[(kvh * MAXBLK + b) as usize],
                            s,
                            "pos {pos}: block_at[{s}] = {b} but slot_of[{b}] differs (kv-head {kvh})"
                        );
                    }
                }
            }
            // every kept block is served, and its copy holds the store at every written position
            let mut pos_stale = 0usize;
            for h in 0..NH as u32 {
                let kvh = h / group;
                for j in 0..list.len() {
                    let b = list[j];
                    let s = slot_v[(h * NB) as usize + j];
                    assert!(
                        s < P,
                        "pos {pos}: kept block {b} of head {h} has no slot ({s:#x})"
                    );
                    for off in 0..BLK {
                        let p = b as usize * BLK as usize + off as usize;
                        if p <= pos && pool[idx(kvh, s, off)] != store(p) {
                            pos_stale += 1;
                            if stale.len() < 8 {
                                stale.push(format!(
                                    "pos {pos}: head {h} (kv-head {kvh}) keeps block {b}, served from slot {s} filled at pos {}, position {p} reads {:#010x}, the store holds {:#010x}",
                                    filled_at[(kvh * P + s) as usize], pool[idx(kvh, s, off)], store(p)
                                ));
                            }
                        }
                    }
                }
            }
            total_stale += pos_stale;
            let served: Vec<u32> = (0..list.len()).map(|j| slot_v[j as usize]).collect();
            eprintln!(
                "pos {pos:>2}: kept {list:?} slots {served:?} misses {misses} fills {:?} -> stale position reads {pos_stale}",
                &fills_at.iter().filter(|(p, _)| *p == pos).map(|(_, b)| b).collect::<Vec<_>>()
            );
        }
        (total_stale, stale, fills_at)
    }
}

#[test]
fn completed_block_dropped_then_kept_again() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", vk.device_name);
    let (n, stale, _) = walk(&vk, true);
    for s in &stale {
        eprintln!("{s}");
    }
    eprintln!("drop walk: {POSITIONS} positions, {n} stale position reads (first 8 described)");
    assert!(
        n == 0,
        "{n} stale position reads over the walk: a completed block served from a partial copy"
    );
}

#[test]
fn completed_block_kept_every_step() {
    let vk = match unsafe { Vk::load() } {
        Ok(vk) => vk,
        Err(e) => {
            println!("SKIP: No Vulkan device present: {e}");
            return;
        }
    };
    println!("device: {}", vk.device_name);
    let (n, stale, fills) = walk(&vk, false);
    for s in &stale {
        eprintln!("{s}");
    }
    assert_eq!(n, 0, "{} stale position reads over the kept walk", n);
    // block 2 completes at 11, kept: refilled there (the active block is never cached) and a HIT
    // at 12 — no fill names it at 12
    assert!(
        fills.contains(&(11, 2)),
        "the active block is refilled at its last position: {fills:?}"
    );
    assert!(
        !fills.contains(&(12, 2)),
        "block 2 is sealed and mapped at 12: a hit, no fill: {fills:?}"
    );
}
