//! Offset-capable bindings for the PQ2 as-stored kernels (Orca item 714).
//!
//! The chain's chunked prefill binds rows `[r0, r0+n)` of the weight, chart-scale and activation
//! buffers it already holds. Before this, every binding was a whole buffer, so each chunk needed a
//! device copy in and out. The mechanism is Vulkan DYNAMIC storage-buffer descriptors: the same
//! SPIR-V, the same descriptor set, rebound per dispatch with a byte offset per binding
//! (`Gpu::pipeline_offset`, `Gpu::bind_ranges`, `Gpu::run_offsets`). The kernel's indices are
//! unchanged, so the arithmetic on a sub-range is exactly the arithmetic on the whole buffer.
//!
//! What this file proves, in the order the item asks:
//!
//! (i)   at zero offset the dynamic path is bit-identical to the static one, for every kernel
//!       family the chain binds (`gemv_dp4a_pq2`, `gemv_dp4a_batch`, `fwht_fixed`, `f32_to_q32`,
//!       `q32_to_f32`);
//! (ii)  a chunk of rows bound through offsets equals the same chunk physically copied into a
//!       compact buffer (bit for bit), and the batch module equals the as-stored per-row gemv
//!       under the DM32 chart (`lo = -d`);
//! (iii) the SPIR-V of every PQ2 kernel body is byte-identical to the recorded base-tree digest -
//!       this change touches no kernel body.
//!
//! The device tests are `#[ignore]`d and run through `tools/gpu-correctness-gate.sh` on a host
//! with a Vulkan device; `APEIRON_EXPECT_DEVICE` asserts which device a run is evidence for
//! (`NVIDIA GeForce RTX 3060` under the gapped lease, `llvmpipe` for the CPU ICD).

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "device test: the SPIR-V buffer layouts are constants the code mirrors, as in the other GPU tests; the lint profile is theirs, not apeiron's"
)]

use nous::gpu::nn::{f32_to_q32_bytes, q32_to_f32_bytes};
use nous::gpu::runtime::{Buffer, Dispatch, DispatchOffset, Gpu};
use nous::gpu::simt::hadamard::fwht_fixed_bytes;
use nous::gpu::simt::{gemv_dp4a_batch_bytes, gemv_dp4a_pq2_bytes, Carrier};
use sha2::{Digest, Sha256};

// ── the device ───────────────────────────────────────────────────────────────────────────────

/// The device, or a printed SKIP. The device name is asserted against `APEIRON_EXPECT_DEVICE`
/// when the run sets it, so a log says which device its rows are evidence for.
fn device() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => {
            println!("device: {}", g.device_name());
            println!(
                "minStorageBufferOffsetAlignment: {}",
                g.storage_offset_alignment()
            );
            if let Ok(want) = std::env::var("APEIRON_EXPECT_DEVICE") {
                assert!(
                    g.device_name().contains(&want),
                    "device '{}' does not match APEIRON_EXPECT_DEVICE='{want}'",
                    g.device_name()
                );
            }
            Some(g)
        }
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            None
        }
    }
}

/// The device's storage-buffer offset alignment as a `u32` (never 0 on a real device).
fn align(gpu: &Gpu) -> u32 {
    u32::try_from(gpu.storage_offset_alignment())
        .unwrap_or(u32::MAX)
        .max(1)
}

// ── small helpers ───────────────────────────────────────────────────────────────────────────

/// A deterministic word stream (nothing here depends on a system RNG).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

fn read_u32(ptr: *const u8, n: usize) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), n).to_vec() }
}

fn read_as<T: Copy>(ptr: *const u8, n: usize) -> Vec<T> {
    unsafe { std::slice::from_raw_parts(ptr.cast::<T>(), n).to_vec() }
}

fn fill<T: Copy>(ptr: *mut u8, data: &[T]) {
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<T>(), data.len()) }
}

/// Record one dispatch: the static path when `offsets` is `None`, the dynamic one when it is
/// `Some` (one byte offset per binding, in binding order). `buffers` carries each buffer's byte
/// range for the dynamic descriptor - the window the kernel's indices are checked against.
fn run_kernel(
    gpu: &Gpu,
    spv: &[u8],
    bindings: u32,
    buffers: &[(&Buffer, u64)],
    groups: (u32, u32),
    offsets: Option<&[u32]>,
) {
    match offsets {
        Some(off) => {
            let pipe = gpu.pipeline_offset(spv, bindings);
            let dset = gpu.bind_ranges(&pipe, buffers);
            gpu.run_offsets(&[DispatchOffset {
                pipe,
                dset,
                groups,
                offsets: off,
            }]);
        }
        None => {
            let pipe = gpu.pipeline(spv, bindings);
            let refs: Vec<&Buffer> = buffers.iter().map(|(b, _)| *b).collect();
            let dset = gpu.bind(&pipe, &refs);
            gpu.run(&[Dispatch { pipe, dset, groups }]);
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

// ── (iii) the SPIR-V identity: no kernel body changed ───────────────────────────────────────

/// The base-tree module digests (recorded at e8b6b161, before this change). A digest here moving
/// means a kernel body changed, which this item explicitly does not do: the offset mechanism is a
/// descriptor type and a bind-time argument, not SPIR-V.
#[test]
fn the_pq2_module_spirv_is_unchanged() {
    let cases: [(&str, Vec<u8>); 5] = [
        ("gemv_dp4a_pq2", gemv_dp4a_pq2_bytes(64, 256, 64)),
        (
            "gemv_dp4a_batch_q2",
            gemv_dp4a_batch_bytes(64, 256, 64, Carrier::Q2, 4),
        ),
        ("fwht_fixed", fwht_fixed_bytes(64, 32)),
        ("f32_to_q32", f32_to_q32_bytes(64, 32)),
        ("q32_to_f32", q32_to_f32_bytes(64, 32)),
    ];
    // The digests are the base tree's; a change to a kernel body fails this test by name.
    let want: [(&str, &str); 5] = [
        (
            "gemv_dp4a_pq2",
            "21acefb672dc35ec3d565e0a4686585a564eea3170e13b21a51458259fa91749",
        ),
        (
            "gemv_dp4a_batch_q2",
            "b2e0ac0faa62862b22c0e228054d3151ad3ddd044d5e9b4dd2e7f6f41f4d590b",
        ),
        (
            "fwht_fixed",
            "f815b9ecc8e65760e1a5f220e30aa190917ef7af5b0b743dc88d72b4328a889e",
        ),
        (
            "f32_to_q32",
            "9a7fb920dc23fb1297f8837825348e976487a8dc0eae132015231f5a2e986b9f",
        ),
        // q32_to_f32: the base tree's words plus `OpCapability Int64` (Orca item 909 defect 6:
        // the module's 64-bit type needs it and spirv-val rejects the module without it); the
        // kernel body is unchanged. The four other digests are the base tree's.
        (
            "q32_to_f32",
            "37a9f0fe76f27f3514130e8f8fa48b67af90db743df0f12fdfeeaa45c804b307",
        ),
    ];
    let got: Vec<(&str, String)> = cases
        .iter()
        .map(|(name, bytes)| (*name, hex(&Sha256::digest(bytes))))
        .collect();
    for (name, digest) in &got {
        println!("{name}: {digest}");
    }
    for ((name, digest), (_, want)) in got.iter().zip(want.iter()) {
        assert_eq!(digest, want, "{name}: the SPIR-V changed");
    }
}

// ── (i) zero offset: the dynamic path is the static path ────────────────────────────────────

/// The PQ2 GEMV at zero dynamic offsets is the static bind, bit for bit.
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn zero_offset_matches_static_gemv() {
    let Some(gpu) = device() else { return };
    let (m, k, local) = (64u32, 128u32, 32u32);
    let mut rng = Rng(11);
    let w: Vec<u32> = (0..(k / 16) * m).map(|_| rng.next()).collect();
    let xq: Vec<u32> = (0..k / 4).map(|_| rng.next()).collect();
    let dm: Vec<u32> = (0..(k / 128) * ((m + 1) / 2))
        .map(|_| 0x3C00u32 | (0x3800u32 << 16))
        .collect();
    let xs: Vec<f32> = (0..k / 32).map(|_| rng.next() as f32 / 1e6).collect();
    let sx: Vec<f32> = (0..k / 32).map(|_| 0.5 + (rng.next() % 8) as f32).collect();
    let wb = gpu.upload(&w);
    let xqb = gpu.upload(&xq);
    let dmb = gpu.upload(&dm);
    let xsb = gpu.upload(&xs);
    let sxb = gpu.upload(&sx);
    let (o1, p1) = gpu.host_read_buffer(m as usize * 4);
    let (o2, p2) = gpu.host_read_buffer(m as usize * 4);
    let spv = gemv_dp4a_pq2_bytes(m, k, local);
    let groups = (m.div_ceil(local), 1);
    let bufs = [
        (&wb, w.len() as u64 * 4),
        (&xqb, xq.len() as u64 * 4),
        (&o1, u64::from(m) * 4),
        (&dmb, dm.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
        (&sxb, sx.len() as u64 * 4),
    ];
    run_kernel(&gpu, &spv, 6, &bufs, groups, None);
    let bufs2 = [
        (&wb, w.len() as u64 * 4),
        (&xqb, xq.len() as u64 * 4),
        (&o2, u64::from(m) * 4),
        (&dmb, dm.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
        (&sxb, sx.len() as u64 * 4),
    ];
    run_kernel(&gpu, &spv, 6, &bufs2, groups, Some(&[0; 6]));
    assert_eq!(read_u32(p1, m as usize), read_u32(p2, m as usize));
}

/// The batch module over the same buffers at zero dynamic offsets is the static bind, bit for bit.
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn zero_offset_matches_static_batch() {
    let Some(gpu) = device() else { return };
    let (m, k, local, bt) = (64u32, 128u32, 32u32, 2u32);
    let mut rng = Rng(7);
    let w: Vec<u32> = (0..(k / 16) * m).map(|_| rng.next()).collect();
    let xq: Vec<u32> = (0..(k / 4) * bt).map(|_| rng.next()).collect();
    let dm: Vec<u32> = (0..(k / 32) * m)
        .map(|_| 0x3C00u32 | (0xBC00u32 << 16))
        .collect();
    let xs: Vec<f32> = (0..(k / 32) * bt)
        .map(|_| rng.next() as f32 / 1e6)
        .collect();
    let sx: Vec<f32> = (0..(k / 32) * bt)
        .map(|_| 0.5 + (rng.next() % 8) as f32)
        .collect();
    let wb = gpu.upload(&w);
    let xqb = gpu.upload(&xq);
    let dmb = gpu.upload(&dm);
    let xsb = gpu.upload(&xs);
    let sxb = gpu.upload(&sx);
    let n_out = (m * bt) as usize;
    let (o1, p1) = gpu.host_read_buffer(n_out * 4);
    let (o2, p2) = gpu.host_read_buffer(n_out * 4);
    let spv = gemv_dp4a_batch_bytes(m, k, local, Carrier::Q2, bt);
    let groups = (m.div_ceil(local), 1);
    let bufs = [
        (&wb, w.len() as u64 * 4),
        (&xqb, xq.len() as u64 * 4),
        (&o1, n_out as u64 * 4),
        (&dmb, dm.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
        (&sxb, sx.len() as u64 * 4),
    ];
    run_kernel(&gpu, &spv, 6, &bufs, groups, None);
    let bufs2 = [
        (&wb, w.len() as u64 * 4),
        (&xqb, xq.len() as u64 * 4),
        (&o2, n_out as u64 * 4),
        (&dmb, dm.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
        (&sxb, sx.len() as u64 * 4),
    ];
    run_kernel(&gpu, &spv, 6, &bufs2, groups, Some(&[0; 6]));
    assert_eq!(read_u32(p1, n_out), read_u32(p2, n_out));
}

/// The FWHT at zero offset is the static bind, bit for bit (and both stay in place).
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn zero_offset_matches_static_fwht() {
    let Some(gpu) = device() else { return };
    let (block, n) = (64usize, 256usize);
    let local = (block as u32).min(256);
    let x: Vec<i64> = (0..n).map(|i| ((i as i64) * 37 - 1000) << 8).collect();
    let signs = vec![0x0101_0101u32; n / 4];
    let (x1, p1) = gpu.host_buffer(n * 8);
    let (x2, p2) = gpu.host_buffer(n * 8);
    fill(p1, &x);
    fill(p2, &x);
    let sb = gpu.upload(&signs);
    let (st1, sp1) = gpu.host_buffer(4);
    let (st2, sp2) = gpu.host_buffer(4);
    let spv = fwht_fixed_bytes(block as u32, local);
    let groups = ((n / block) as u32, 1);
    let bufs = [(&x1, (n * 8) as u64), (&sb, (n * 4) as u64), (&st1, 4)];
    run_kernel(&gpu, &spv, 3, &bufs, groups, None);
    let bufs2 = [(&x2, (n * 8) as u64), (&sb, (n * 4) as u64), (&st2, 4)];
    run_kernel(&gpu, &spv, 3, &bufs2, groups, Some(&[0, 0, 0]));
    assert_eq!(read_as::<i64>(p1, n), read_as::<i64>(p2, n));
    assert_eq!(read_u32(sp1, 1), read_u32(sp2, 1));
}

/// The Q32 glue at zero offset is the static bind, bit for bit.
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn zero_offset_matches_static_glue() {
    let Some(gpu) = device() else { return };
    let n = 128usize;
    let local = 32u32;
    let x: Vec<f32> = (0..n).map(|i| (i as f32 - 64.0) * 0.125).collect();
    let xb = gpu.upload(&x);
    let (o1, p1) = gpu.host_read_buffer(2 * n * 4);
    let (o2, p2) = gpu.host_read_buffer(2 * n * 4);
    let (s1, sp1) = gpu.host_buffer(4);
    let (s2, sp2) = gpu.host_buffer(4);
    let spv = f32_to_q32_bytes(n as u32, local);
    let groups = ((n as u32).div_ceil(local), 1);
    let bufs = [(&xb, (n * 4) as u64), (&o1, (2 * n * 4) as u64), (&s1, 4)];
    run_kernel(&gpu, &spv, 3, &bufs, groups, None);
    let bufs2 = [(&xb, (n * 4) as u64), (&o2, (2 * n * 4) as u64), (&s2, 4)];
    run_kernel(&gpu, &spv, 3, &bufs2, groups, Some(&[0, 0, 0]));
    assert_eq!(read_u32(p1, 2 * n), read_u32(p2, 2 * n));
    assert_eq!(read_u32(sp1, 1), read_u32(sp2, 1));

    // q32 -> f32 over the words the first kernel produced.
    let q: Vec<u32> = read_u32(p1, 2 * n);
    let qb = gpu.upload(&q);
    let (f1, fp1) = gpu.host_read_buffer(n * 4);
    let (f2, fp2) = gpu.host_read_buffer(n * 4);
    let spv = q32_to_f32_bytes(n as u32, local);
    let bufs = [(&qb, (2 * n * 4) as u64), (&f1, (n * 4) as u64)];
    run_kernel(&gpu, &spv, 2, &bufs, groups, None);
    let bufs2 = [(&qb, (2 * n * 4) as u64), (&f2, (n * 4) as u64)];
    run_kernel(&gpu, &spv, 2, &bufs2, groups, Some(&[0, 0]));
    assert_eq!(read_u32(fp1, n), read_u32(fp2, n));
}

// ── the suffix tests: the offset is honoured, not ignored ───────────────────────────────────

/// A nonzero offset selects the suffix of the buffer: the FWHT over `x[prefix..]` equals the FWHT
/// of a compact copy of that suffix. A path that dropped the offsets would transform the prefix
/// instead and fail here (the zero-offset test alone cannot see that).
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn a_nonzero_offset_selects_the_fwht_suffix() {
    let Some(gpu) = device() else { return };
    let a = align(&gpu) as usize;
    let prefix_elems = (a / 8).max(1);
    let prefix_bytes = (prefix_elems * 8) as u32;
    assert_eq!(prefix_bytes as usize % a, 0);
    let (block, n) = (64usize, 256usize);
    let local = (block as u32).min(256);
    let suffix: Vec<i64> = (0..n).map(|i| ((i as i64) * 53 + 7) << 6).collect();
    let mut full = vec![0x1234_5678_9abc_def0i64; prefix_elems];
    full.extend_from_slice(&suffix);
    let signs = vec![0x0101_0101u32; n / 4];
    let sb = gpu.upload(&signs);
    let (xb, xp) = gpu.host_buffer(full.len() * 8);
    fill(xp, &full);
    let (st, sp) = gpu.host_buffer(4);
    let spv = fwht_fixed_bytes(block as u32, local);
    let groups = ((n / block) as u32, 1);
    let bufs = [
        (&xb, (full.len() * 8) as u64),
        (&sb, (n * 4) as u64),
        (&st, 4),
    ];
    run_kernel(&gpu, &spv, 3, &bufs, groups, Some(&[prefix_bytes, 0, 0]));
    assert_eq!(read_u32(sp, 1), vec![0]);

    let (xb2, xp2) = gpu.host_buffer(n * 8);
    fill(xp2, &suffix);
    let (st2, sp2) = gpu.host_buffer(4);
    let bufs2 = [(&xb2, (n * 8) as u64), (&sb, (n * 4) as u64), (&st2, 4)];
    run_kernel(&gpu, &spv, 3, &bufs2, groups, None);
    assert_eq!(read_u32(sp2, 1), vec![0]);
    assert_eq!(
        read_as::<i64>(unsafe { xp.add(prefix_elems * 8) }, n),
        read_as::<i64>(xp2, n),
        "the offset did not select the suffix"
    );
    // and the prefix is untouched
    assert_eq!(
        read_as::<i64>(xp, prefix_elems),
        vec![0x1234_5678_9abc_def0i64; prefix_elems]
    );
}

/// A nonzero offset on both the input and the output of `f32_to_q32` converts the suffix, word for
/// word equal to the static run on a compact copy.
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn a_nonzero_offset_selects_the_glue_suffix() {
    let Some(gpu) = device() else { return };
    let a = align(&gpu) as usize;
    let prefix = (a / 4).max(1); // x offset = prefix*4 bytes, a multiple of a
    let n = 128usize;
    let local = 32u32;
    let suffix: Vec<f32> = (0..n).map(|i| (i as f32 - 32.0) * 0.25).collect();
    let mut full = vec![f32::NAN; prefix];
    full.extend_from_slice(&suffix);
    let xb = gpu.upload(&full);
    let (ob, op) = gpu.host_read_buffer(2 * (prefix + n) * 4);
    let (sb, sp) = gpu.host_buffer(4);
    let spv = f32_to_q32_bytes(n as u32, local);
    let groups = ((n as u32).div_ceil(local), 1);
    let bufs = [
        (&xb, (full.len() * 4) as u64),
        (&ob, (2 * (prefix + n) * 4) as u64),
        (&sb, 4),
    ];
    run_kernel(
        &gpu,
        &spv,
        3,
        &bufs,
        groups,
        // x at prefix floats, out at prefix elements (2 words each), status at 0
        Some(&[4 * prefix as u32, 8 * prefix as u32, 0]),
    );
    assert_eq!(read_u32(sp, 1), vec![0]);

    let xb2 = gpu.upload(&suffix);
    let (ob2, op2) = gpu.host_read_buffer(2 * n * 4);
    let (sb2, _sp2) = gpu.host_buffer(4);
    let bufs2 = [
        (&xb2, (n * 4) as u64),
        (&ob2, (2 * n * 4) as u64),
        (&sb2, 4),
    ];
    run_kernel(&gpu, &spv, 3, &bufs2, groups, None);
    let got = read_u32(unsafe { op.add(8 * prefix) }, 2 * n);
    assert_eq!(
        got,
        read_u32(op2, 2 * n),
        "the offset did not select the suffix"
    );
}

// ── (ii) a chunk bound through offsets equals the same chunk copied ────────────────────────

/// The PQ2 GEMV over rows `[r0, r0+n)` through dynamic offsets equals a GEMV of the same rows
/// copied into compact buffers, bit for bit. The full buffers are bound at the chunk's first row;
/// the compact run is the copy-based reference the offsets replace.
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn a_row_chunk_through_offsets_equals_the_copied_chunk() {
    let Some(gpu) = device() else { return };
    let a = align(&gpu);
    let (m, k, local, n) = (256u32, 128u32, 32u32, 32u32);
    let r0 = (a / 2).max(2); // even: the DM row pair stays a pair; 2*r0 and 4*r0 are aligned
    assert_eq!(r0 % 2, 0);
    assert_eq!((r0 * 4) % a, 0);
    assert_eq!((2 * r0) % a, 0);
    assert!(r0 + n <= m);
    let mrow = (m + 1) / 2;
    let mut rng = Rng(23);
    let w: Vec<u32> = (0..(k / 16) * m).map(|_| rng.next()).collect();
    let xq: Vec<u32> = (0..k / 4).map(|_| rng.next()).collect();
    let dm: Vec<u32> = (0..(k / 128) * mrow).map(|_| rng.next()).collect();
    let xs: Vec<f32> = (0..k / 32).map(|_| rng.next() as f32 / 1e6).collect();
    let sx: Vec<f32> = (0..k / 32).map(|_| 0.5 + (rng.next() % 8) as f32).collect();
    let wb = gpu.upload(&w);
    let xqb = gpu.upload(&xq);
    let dmb = gpu.upload(&dm);
    let xsb = gpu.upload(&xs);
    let sxb = gpu.upload(&sx);
    let (of, opf) = gpu.host_read_buffer(m as usize * 4);
    let spv = gemv_dp4a_pq2_bytes(m, k, local);
    let bufs = [
        (&wb, w.len() as u64 * 4),
        (&xqb, xq.len() as u64 * 4),
        (&of, u64::from(m) * 4),
        (&dmb, dm.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
        (&sxb, sx.len() as u64 * 4),
    ];
    // the chunk runs r in [0, n) against the buffers based at row r0
    run_kernel(
        &gpu,
        &spv,
        6,
        &bufs,
        (n.div_ceil(local), 1),
        Some(&[r0 * 4, 0, r0 * 4, 2 * r0, 0, 0]),
    );

    // the copy-based reference: rows [r0, r0+n) of every buffer, a module of width n
    let mut wc = vec![0u32; (k / 16) as usize * n as usize];
    for cc in 0..(k / 16) as usize {
        for r in 0..n as usize {
            wc[cc * n as usize + r] = w[cc * m as usize + r0 as usize + r];
        }
    }
    let mrowc = (n + 1) / 2;
    let mut dmc = vec![0u32; (k / 128) as usize * mrowc as usize];
    for bb in 0..(k / 128) as usize {
        for r in 0..mrowc as usize {
            dmc[bb * mrowc as usize + r] = dm[bb * mrow as usize + (r0 as usize) / 2 + r];
        }
    }
    let wcb = gpu.upload(&wc);
    let dmcb = gpu.upload(&dmc);
    let (oc, opc) = gpu.host_read_buffer(n as usize * 4);
    let spvc = gemv_dp4a_pq2_bytes(n, k, local);
    let bufs = [
        (&wcb, wc.len() as u64 * 4),
        (&xqb, xq.len() as u64 * 4),
        (&oc, u64::from(n) * 4),
        (&dmcb, dmc.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
        (&sxb, sx.len() as u64 * 4),
    ];
    run_kernel(&gpu, &spvc, 6, &bufs, (n.div_ceil(local), 1), None);
    let full: Vec<u32> = read_u32(opf, m as usize);
    assert_eq!(
        full[r0 as usize..(r0 + n) as usize].to_vec(),
        read_u32(opc, n as usize),
        "the offset chunk differs from the copied chunk"
    );
}

/// The batch module over a chunk of rows `[r0, r0+n)` and batch columns `[i0, i0+bn)` through
/// dynamic offsets equals the same chunk copied into compact buffers, bit for bit.
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn a_batch_chunk_through_offsets_equals_the_copied_chunk() {
    let Some(gpu) = device() else { return };
    let a = align(&gpu);
    let (m, k, local, bt) = (256u32, 128u32, 32u32, 2u32);
    let n = 32u32;
    let bn = 2u32;
    let r0 = (a / 2).max(2);
    assert_eq!((r0 * 4) % a, 0);
    let blocks = k / 32;
    let i0 = (a / 4).max(1); // i0*blocks*4 = a*blocks and i0*k = a*k/4
    assert_eq!((i0 * blocks * 4) % a, 0);
    assert_eq!((i0 * k) % a, 0);
    assert!(r0 + n <= m);
    let batch = i0 + bn;
    let mut rng = Rng(29);
    let w: Vec<u32> = (0..(k / 16) * m).map(|_| rng.next()).collect();
    let xq: Vec<u32> = (0..(k / 4) * batch).map(|_| rng.next()).collect();
    let dm: Vec<u32> = (0..blocks * m)
        .map(|_| 0x3C00u32 | (0xBC00u32 << 16))
        .collect();
    let xs: Vec<f32> = (0..blocks * batch)
        .map(|_| rng.next() as f32 / 1e6)
        .collect();
    let sx: Vec<f32> = (0..blocks * batch)
        .map(|_| 0.5 + (rng.next() % 8) as f32)
        .collect();
    let wb = gpu.upload(&w);
    let xqb = gpu.upload(&xq);
    let dmb = gpu.upload(&dm);
    let xsb = gpu.upload(&xs);
    let sxb = gpu.upload(&sx);
    let (of, opf) = gpu.host_read_buffer(m as usize * batch as usize * 4);
    let spv = gemv_dp4a_batch_bytes(m, k, local, Carrier::Q2, bt);
    let bufs = [
        (&wb, w.len() as u64 * 4),
        (&xqb, xq.len() as u64 * 4),
        (&of, u64::from(m * batch) * 4),
        (&dmb, dm.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
        (&sxb, sx.len() as u64 * 4),
    ];
    run_kernel(
        &gpu,
        &spv,
        6,
        &bufs,
        (n.div_ceil(local), bn / bt),
        Some(&[
            r0 * 4,
            i0 * k,
            (i0 * m + r0) * 4,
            r0 * 4,
            i0 * blocks * 4,
            i0 * blocks * 4,
        ]),
    );

    // the copy-based reference
    let mut wc = vec![0u32; (k / 16) as usize * n as usize];
    for cc in 0..(k / 16) as usize {
        for r in 0..n as usize {
            wc[cc * n as usize + r] = w[cc * m as usize + r0 as usize + r];
        }
    }
    let mut dmc = vec![0u32; blocks as usize * n as usize];
    for bb in 0..blocks as usize {
        for r in 0..n as usize {
            dmc[bb * n as usize + r] = dm[bb * m as usize + r0 as usize + r];
        }
    }
    let mut xqc = Vec::with_capacity((k / 4) as usize * bn as usize);
    let mut xsc = Vec::with_capacity(blocks as usize * bn as usize);
    let mut sxc = Vec::with_capacity(blocks as usize * bn as usize);
    for i in 0..bn as usize {
        let ii = i0 as usize + i;
        xqc.extend_from_slice(&xq[ii * (k / 4) as usize..(ii + 1) * (k / 4) as usize]);
        xsc.extend_from_slice(&xs[ii * blocks as usize..(ii + 1) * blocks as usize]);
        sxc.extend_from_slice(&sx[ii * blocks as usize..(ii + 1) * blocks as usize]);
    }
    let wcb = gpu.upload(&wc);
    let dmcb = gpu.upload(&dmc);
    let xqcb = gpu.upload(&xqc);
    let xscb = gpu.upload(&xsc);
    let sxcb = gpu.upload(&sxc);
    let (oc, opc) = gpu.host_read_buffer(n as usize * bn as usize * 4);
    let spvc = gemv_dp4a_batch_bytes(n, k, local, Carrier::Q2, bt);
    let bufs = [
        (&wcb, wc.len() as u64 * 4),
        (&xqcb, xqc.len() as u64 * 4),
        (&oc, u64::from(n * bn) * 4),
        (&dmcb, dmc.len() as u64 * 4),
        (&xscb, xsc.len() as u64 * 4),
        (&sxcb, sxc.len() as u64 * 4),
    ];
    run_kernel(&gpu, &spvc, 6, &bufs, (n.div_ceil(local), bn / bt), None);
    let full = read_u32(opf, m as usize * batch as usize);
    let compact = read_u32(opc, n as usize * bn as usize);
    for j in 0..bn as usize {
        for r in 0..n as usize {
            let got = full[(i0 as usize + j) * m as usize + r0 as usize + r];
            let want = compact[j * n as usize + r];
            assert_eq!(got, want, "batch chunk row {j}/{r}");
        }
    }
}

/// The batch module and the as-stored per-row gemv agree under the DM32 chart: the batch DM word
/// is `(d, lo)` with `lo = -d`, and the PQ2 gemv reads `d` from the native half2 layout. That is
/// the `chart::dm32` pin the chain lane measures against, reproduced here from the two modules.
#[test]
#[ignore = "needs a Vulkan device; run through tools/gpu-correctness-gate.sh"]
fn the_batch_module_equals_the_as_stored_gemv_under_dm32() {
    let Some(gpu) = device() else { return };
    let (m, k, local, bt) = (128u32, 128u32, 32u32, 2u32);
    let blocks = k / 32;
    let mrow = (m + 1) / 2;
    let mut rng = Rng(31);
    let w: Vec<u32> = (0..(k / 16) * m).map(|_| rng.next()).collect();
    // the per-(128-weight group, row) f16 scale d, replicated over the four 32-blocks of the
    // group - the file stores one d per group per row, which is what the gemv reads; lo is its
    // negation, which is what the batch module reads.
    let dvals = [0x3C00u16, 0x3800, 0x3400, 0x3000]; // 1.0, 0.5, 0.25, 0.125
    let groups = k / 128;
    let d_group: Vec<u16> = (0..groups * m)
        .map(|_| dvals[(rng.next() % 4) as usize])
        .collect();
    let d: Vec<u16> = (0..blocks * m)
        .map(|i| d_group[((i / m) / 4) as usize * m as usize + (i % m) as usize])
        .collect();
    // the batch layout: one word per (block, row), low = d, high = -d
    let dm_batch: Vec<u32> = d
        .iter()
        .map(|&x| u32::from(x) | (u32::from(x ^ 0x8000) << 16))
        .collect();
    // the native PQ2 layout: one word per (block, row pair), low = d(row even), high = d(row odd)
    let mut dm_native = vec![0u32; (blocks * mrow) as usize];
    for bb in 0..blocks as usize {
        for r in 0..m as usize {
            let word = &mut dm_native[bb * mrow as usize + r / 2];
            if r % 2 == 0 {
                *word = (*word & 0xffff_0000) | u32::from(d[bb * m as usize + r]);
            } else {
                *word = (*word & 0x0000_ffff) | (u32::from(d[bb * m as usize + r]) << 16);
            }
        }
    }
    let xq: Vec<u32> = (0..(k / 4) * bt).map(|_| rng.next()).collect();
    let xs: Vec<f32> = (0..blocks * bt).map(|_| rng.next() as f32 / 1e7).collect();
    let sx: Vec<f32> = (0..blocks * bt)
        .map(|_| [1.0f32, 0.5, 2.0, 0.25][(rng.next() % 4) as usize])
        .collect();
    let wb = gpu.upload(&w);
    let dmb = gpu.upload(&dm_batch);
    let dmn = gpu.upload(&dm_native);
    let xqb = gpu.upload(&xq);
    let xsb = gpu.upload(&xs);
    let sxb = gpu.upload(&sx);
    let n_out = (m * bt) as usize;
    let (ob, op) = gpu.host_read_buffer(n_out * 4);
    let spv = gemv_dp4a_batch_bytes(m, k, local, Carrier::Q2, bt);
    let bufs = [
        (&wb, w.len() as u64 * 4),
        (&xqb, xq.len() as u64 * 4),
        (&ob, n_out as u64 * 4),
        (&dmb, dm_batch.len() as u64 * 4),
        (&xsb, xs.len() as u64 * 4),
        (&sxb, sx.len() as u64 * 4),
    ];
    run_kernel(&gpu, &spv, 6, &bufs, (m.div_ceil(local), 1), None);
    let got = read_u32(op, n_out);
    let got_f: Vec<f32> = got.iter().map(|&w| f32::from_bits(w)).collect();

    for j in 0..bt as usize {
        let xqj = &xq[j * (k / 4) as usize..(j + 1) * (k / 4) as usize];
        let xsj = &xs[j * blocks as usize..(j + 1) * blocks as usize];
        let sxj = &sx[j * blocks as usize..(j + 1) * blocks as usize];
        let xqjb = gpu.upload(xqj);
        let xsjb = gpu.upload(xsj);
        let sxjb = gpu.upload(sxj);
        let (og, ogp) = gpu.host_read_buffer(m as usize * 4);
        let spvg = gemv_dp4a_pq2_bytes(m, k, local);
        let bufs = [
            (&wb, w.len() as u64 * 4),
            (&xqjb, xqj.len() as u64 * 4),
            (&og, u64::from(m) * 4),
            (&dmn, dm_native.len() as u64 * 4),
            (&xsjb, xsj.len() as u64 * 4),
            (&sxjb, sxj.len() as u64 * 4),
        ];
        run_kernel(&gpu, &spvg, 6, &bufs, (m.div_ceil(local), 1), None);
        let want: Vec<f32> = read_u32(ogp, m as usize)
            .iter()
            .map(|&w| f32::from_bits(w))
            .collect();
        for r in 0..m as usize {
            let g = got_f[j * m as usize + r];
            let e = want[r];
            // The two modules are algebraically equal under DM32 but associate differently: the
            // batch applies d per 32-block and folds the XS term into each block, the gemv sums
            // the four sub-blocks and applies d once per 128-group. f32 reassociation over
            // 2·blocks terms, with cancellation, is the floor - 1e-4 relative is ~1000·eps.
            let tol = 1e-4 * e.abs().max(1.0);
            assert!(
                (g - e).abs() <= tol,
                "batch vs as-stored gemv at column {j} row {r}: {g} vs {e} (tol {tol})"
            );
        }
    }
}
