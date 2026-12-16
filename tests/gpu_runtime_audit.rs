//! The runtime's two audits (Orca item 578): the ALLOCATION HIGH-WATER MARK (`Vk::allocation_bytes`,
//! `Vk::allocation_peak_bytes`, `Vk::reset_allocation_peak`) counts device-local bytes this runtime
//! holds through `Vk::buffer` and peaks correctly, host-memory imports excluded; and
//! `Vk::ssbo_set_checked` refuses, at record time, a handle list that under-covers the module's
//! declared storage-buffer bindings (`Vk::storage_binding_count`), where `Vk::ssbo_set` would bind
//! four handles to a six-binding module and renumber every later binding at dispatch.
//!
//! ```text
//! cargo test --release --features gpu --test gpu_runtime_audit -- --nocapture
//! ```
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "measurement test; lint profile follows the gpu_swiglu test"
)]

use apeiron::gpu::decode::GpuCtx;
use apeiron::gpu::vulkan::*;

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

#[test]
fn allocation_high_water_mark_counts_device_local_bytes_and_peaks() {
    let Some(vk) = load() else {
        return;
    };
    let at_load = vk.allocation_bytes();
    assert_eq!(
        vk.allocation_peak_bytes(),
        at_load,
        "the peak starts at the level"
    );
    let (b1, _m1) = unsafe {
        vk.buffer(
            1 << 20,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
            MEMORY_DEVICE_LOCAL,
        )
        .expect("a 1 MiB device-local buffer")
    };
    let after_1 = vk.allocation_bytes();
    assert!(
        after_1 >= at_load + (1 << 20),
        "the 1 MiB buffer is counted ({} -> {after_1})",
        at_load
    );
    assert_eq!(
        vk.allocation_peak_bytes(),
        after_1,
        "the peak tracks the level while it rises"
    );
    let (b2, _m2) = unsafe {
        vk.buffer(
            4 << 20,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
            MEMORY_DEVICE_LOCAL,
        )
        .expect("a 4 MiB device-local buffer")
    };
    let after_5 = vk.allocation_bytes();
    assert!(
        after_5 >= after_1 + (4 << 20),
        "the 4 MiB buffer is counted"
    );
    assert_eq!(
        vk.allocation_peak_bytes(),
        after_5,
        "the peak is the high-water mark"
    );
    // a HOST_VISIBLE buffer may live in a non-device-local heap: it must not move the mark unless
    // its memory type is device-local (the counter reads the type's heap flags)
    let host_visible = unsafe {
        vk.buffer(
            2 << 20,
            BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST,
            MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT,
        )
    };
    let after_host = vk.allocation_bytes();
    println!(
        "allocation mark: {at_load} B at load, +1 MiB -> {after_1}, +4 MiB -> {after_5}, peak {}; a host-visible 2 MiB buffer -> {after_host}",
        vk.allocation_peak_bytes()
    );
    assert!(
        after_host >= after_5,
        "the level never falls (this runtime never frees)"
    );
    // the exclusion is ASSERTED, not just printed: a host-visible buffer must not move the
    // device-local mark (delete the `if !device_local { return; }` in `Vk::buffer` and this fails)
    assert_eq!(
        after_host, after_5,
        "a host-visible 2 MiB buffer moved the device-local allocation mark"
    );
    vk.reset_allocation_peak();
    assert_eq!(
        vk.allocation_peak_bytes(),
        vk.allocation_bytes(),
        "the reset re-arms the peak at the level"
    );
    let _ = (b1, b2);
    if let Some((_bh, _mh)) = host_visible {
        // buffers are never destroyed by this runtime; the handles simply stay valid
    }
}

#[test]
fn ssbo_set_checked_refuses_an_under_binding_handle_list() {
    let Some(vk) = load() else {
        return;
    };
    let (g, _stage) = GpuCtx::new(&vk).expect("GpuCtx::new");
    let module = apeiron::gpu::nn::idx_pair_fold_bytes(16, 64, 8, 4);
    let declared = Vk::storage_binding_count(&module);
    assert_eq!(declared, 6, "the fold declares six storage-buffer bindings");
    let a = unsafe { g.dev(64) };
    let b = unsafe { g.dev(64) };
    // four handles against six declared bindings: refused by name, at record time
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = unsafe { vk.ssbo_set_checked(&module, &[a, a, b, b], "idx_pair_fold") };
    }))
    .is_err();
    assert!(
        refused,
        "ssbo_set_checked accepted four handles for a six-binding module"
    );
    // the full list is accepted and equals what ssbo_set builds
    let (layout, dset) =
        unsafe { vk.ssbo_set_checked(&module, &[a, a, b, b, a, b], "idx_pair_fold") };
    assert!(layout != 0 && dset != 0, "the checked set is built");
    println!(
        "ssbo_set_checked: 4 handles for {declared} bindings refused at record time; 6 accepted"
    );
}
