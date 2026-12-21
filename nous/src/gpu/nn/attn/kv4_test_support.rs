//! Shared fixture and readback helpers of the int4 K plane's device tests (Orca item 673):
//! [`kv4_pack_tests`] (the writers) and [`kv4_read_tests`] (the readers).

#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement-test support; lint profile follows tests/gpu_kv_int8v_compact.rs"
)]

use crate::engine::attn::i8::{quantise_row_i4, I4_GROUP};
use crate::gpu::decode::rec_step;
use crate::gpu::vulkan::*;
use std::sync::mpsc::{channel, Sender};
use std::sync::OnceLock;

/// One device test's body, as the device thread takes it.
type DeviceJob = Box<dyn FnOnce() + Send + 'static>;

/// The process's ONE device thread of the int4 K plane's device tests: [`on_device_thread`] runs
/// every body here, one at a time in call order.
///
/// Why the bodies leave their libtest threads (Orca item 720, the kv4 parallel stall). libtest
/// gives each test a thread of its own, and that thread exits when the test returns or panics.
/// The NVIDIA driver spawns its per-thread workers (`[vkcf]`, `[vkrt]`, `[vkps]`) under the
/// thread that creates the device, and at that thread's exit joins them under the driver's
/// process-wide lock. With the kv4 filter's seven device threads alive at once, that join
/// intermittently never completes: the device sits idle (0 %, 210 MHz) while one exiting thread
/// holds the lock and waits for its worker, and every other test thread then blocks on
/// `FUTEX_LOCK_PI` for the same lock until the run is killed. It is not the panicking
/// `kv_seed_k4` row's early exit alone (the filter without that test stalls too), and nothing of
/// it is in the kernels: each test alone passes in about a second, the pre-merge binary stalls
/// the same way, and `--test-threads=1`, which runs every test on the one main thread, never
/// stalled. So the tests serialize on the device: one long-lived thread owns every `Vk` these
/// tests create, and no libtest thread owns driver workers to be joined at its exit. The device
/// is one device; the parallel run gained nothing it keeps.
fn device_thread() -> &'static Sender<DeviceJob> {
    static TX: OnceLock<Sender<DeviceJob>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = channel::<DeviceJob>();
        std::thread::Builder::new()
            .name("kv4-device".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    // a job that panics is caught here; its test thread resumes the panic
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                }
            })
            .expect("spawn the kv4 device thread");
        tx
    })
}

/// Run one device test's body on the device thread and wait for it. A panic in the body is
/// resumed on the caller's thread once the device thread is idle again, so the failure is the
/// test's own: libtest reports it under the test's name, and the panic message's thread is
/// `kv4-device`, the one thread every body ran on.
pub fn on_device_thread<F>(body: F)
where
    F: FnOnce() + Send + 'static,
{
    let (tx, rx) = channel::<Result<(), Box<dyn std::any::Any + Send>>>();
    let job: DeviceJob = Box::new(move || {
        let _ = tx.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)));
    });
    device_thread()
        .send(job)
        .expect("the kv4 device thread is alive");
    match rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(payload)) => {
            // The panic hook ran on the device thread, whose output libtest does not capture;
            // print the message here so the resumed panic keeps its text.
            if let Some(s) = payload.downcast_ref::<&str>() {
                eprintln!("{s}");
            } else if let Some(s) = payload.downcast_ref::<String>() {
                eprintln!("{s}");
            }
            std::panic::resume_unwind(payload)
        }
        Err(_) => std::panic::resume_unwind(Box::new(
            "the kv4 device thread ended before the body returned",
        )),
    }
}

pub struct Lcg(pub u64);

impl Lcg {
    pub fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        2.0 * u - 1.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.unit() + 1.0) * 0.5 * n as f64) as usize % n
    }
}

/// One fixture row of `hd` dyadic values: per 32-code group a maximum of exactly `7·2^e` (so the
/// CPU scale `max/7 = 2^e` is a power of two and every other element, an odd multiple of
/// `2^(e−1)` below the maximum, sits ON a rounding tie), and one whole group zero (the unit
/// scale, every code 0). Exercised: the ties (`RoundEven`, not half-away), both clamps through
/// the maximum `7`, negative values, the unit scale.
pub fn fixture_row(hd: usize, rng: &mut Lcg, gain: i32) -> Vec<f32> {
    let groups = hd / I4_GROUP;
    let zero_group = rng.below(groups);
    let mut row = vec![0f32; hd];
    for g in 0..groups {
        if g == zero_group {
            continue;
        }
        let e = gain as f64 - (10.0 + rng.below(4) as f64);
        let scale = 2f64.powf(e);
        let at = g * I4_GROUP + rng.below(I4_GROUP);
        row[at] = (if rng.unit() < 0.0 { -7.0 } else { 7.0 } * scale) as f32;
        for i in g * I4_GROUP..(g + 1) * I4_GROUP {
            if i == at {
                continue;
            }
            // odd multiples of scale/2 below 7·scale: x/scale = odd/2 — a tie
            let odd = 1 + 2 * rng.below(7);
            let sign = if rng.unit() < 0.0 { -1.0 } else { 1.0 };
            row[i] = (sign * odd as f64 * scale * 0.5) as f32;
        }
    }
    row
}

/// The CPU pack of `row`: `quantise_row_i4` over the values as Q32.32 words (exact for the
/// dyadic fixture), returning the packed bytes and the group scales' bits.
pub fn cpu_pack(row: &[f32]) -> (Vec<u8>, Vec<u32>) {
    let hd = row.len();
    let words: Vec<i64> = row
        .iter()
        .map(|&x| {
            let w = x as f64 * 4294967296.0;
            assert!(
                w.fract() == 0.0 && w.abs() < 9.0e18,
                "fixture value {x} is not a Q32.32 word"
            );
            w as i64
        })
        .collect();
    let mut packed = vec![0u8; hd / 2];
    let mut scales = vec![crate::engine::num::fp::F32::default(); hd / I4_GROUP];
    assert_eq!(quantise_row_i4(&words, &mut packed, &mut scales), Ok(()));
    (packed, scales.iter().map(|s| s.to_bits()).collect())
}

/// The packed bytes `pb` (a row of `hd/2` bytes) as the plane's little-endian words.
pub fn words_of(pb: &[u8]) -> Vec<u32> {
    pb.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Compare the device plane against the CPU pack of `rows` (one per KV head) at every position
/// in `positions`; returns the number of values checked and the differing code words and scale words.
pub fn check_plane(
    kcq: &[u32],
    sk: &[u32],
    nkv: usize,
    hd: usize,
    tmax: usize,
    positions: &[usize],
    rows: &[Vec<f32>],
) -> (usize, usize, usize) {
    let groups = hd / I4_GROUP;
    let mut bad = 0usize;
    let mut skbad = 0usize;
    let mut n = 0usize;
    for kvh in 0..nkv {
        let (packed, scales) = cpu_pack(&rows[kvh]);
        let words = words_of(&packed);
        for &s in positions {
            // BYTE FOR BYTE: the device's words are the CPU pack's bytes, little-endian, four
            // per word — the one layout (`i4_nibble_slot`), no permutation left to undo
            for w in 0..hd / 8 {
                // the plane's address: `kcq[(kvh·(hd/8) + w)·tmax + s]`, word-major by position
                let at = (kvh * (hd / 8) + w) * tmax + s;
                n += 1;
                if kcq[at] != words[w] {
                    bad += 1;
                }
            }
            for g in 0..groups {
                n += 1;
                if sk[(kvh * tmax + s) * groups + g] != scales[g] {
                    skbad += 1;
                }
            }
        }
    }
    (n, bad, skbad)
}

/// A host-visible readback buffer of `n` u32 words.
pub fn host_words(vk: &Vk, n: usize) -> (Handle, *mut u32) {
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

pub fn words_at(p: *const u32, n: usize) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
}

pub fn f32_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Record `step`, then copy `(src, n)` pairs back and submit.
pub unsafe fn run_and_readback(
    vk: &Vk,
    step: &crate::gpu::decode::Step,
    copies: &[(Handle, Handle, usize)],
) {
    let cb = vk.command_buffer();
    vk.begin(cb);
    rec_step(vk, cb, step);
    vk.barrier(
        cb,
        STAGE_COMPUTE,
        STAGE_TRANSFER,
        ACCESS_SHADER_WRITE,
        ACCESS_TRANSFER_READ,
    );
    for (src, dst, n) in copies {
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
    check((vk.end_cb)(cb), "vkEndCommandBuffer");
    vk.submit_wait(cb);
}
