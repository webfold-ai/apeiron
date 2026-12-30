//! The counting allocator: how many allocations a phase made and how many bytes it asked for.
//!
//! Enabled by the `alloc-count` feature. It is a separate build from the timed one because every
//! counted allocation costs a pair of atomic operations, and that cost would land inside the
//! measurement.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

/// The number of allocation calls.
static CALLS: AtomicU64 = AtomicU64::new(0);
/// The number of bytes the allocation calls asked for.
static REQUESTED: AtomicU64 = AtomicU64::new(0);
/// The bytes currently held.
static LIVE: AtomicU64 = AtomicU64::new(0);
/// The high-water mark of the bytes currently held.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// A `System` allocator that counts.
pub struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            CALLS.fetch_add(1, Ordering::Relaxed);
            REQUESTED.fetch_add(layout.size() as u64, Ordering::Relaxed);
            let live =
                LIVE.fetch_add(layout.size() as u64, Ordering::Relaxed) + layout.size() as u64;
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let moved = unsafe { System.realloc(ptr, layout, new_size) };
        if !moved.is_null() {
            CALLS.fetch_add(1, Ordering::Relaxed);
            REQUESTED.fetch_add(new_size as u64, Ordering::Relaxed);
            LIVE.fetch_sub(layout.size() as u64, Ordering::Relaxed);
            let live = LIVE.fetch_add(new_size as u64, Ordering::Relaxed) + new_size as u64;
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        moved
    }
}

/// The counters as they stand: the allocation calls, the bytes requested and the bytes held.
#[must_use]
pub fn snapshot() -> (u64, u64, u64) {
    (
        CALLS.load(Ordering::Relaxed),
        REQUESTED.load(Ordering::Relaxed),
        LIVE.load(Ordering::Relaxed),
    )
}

/// The high-water mark of the bytes held since the process started.
#[must_use]
pub fn peak_live() -> u64 {
    PEAK.load(Ordering::Relaxed)
}
