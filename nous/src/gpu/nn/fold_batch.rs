//! The fold's batch forms (Orca item 720): one dispatch of each of the three fold kernels over
//! `rows` activation rows of width `n`, where the chain's chunk graph (item 709) dispatches each
//! kernel once per row through the dynamic-offset entry (PR 123).
//!
//! The fold is `f32_to_q32` → `fwht_fixed` → `q32_to_f32` ([`super::glue_q32`],
//! [`crate::gpu::simt::hadamard`]); the chain runs it per row per site: for a chunk of `C` rows
//! that is `3·C` dispatches a site, each a few workgroups. The three kernels are already batched in
//! their arithmetic — the two conversions are elementwise, the rotation is one block per workgroup
//! with the block's tree in shared memory — so the batch form is the SAME module over the whole
//! `rows·n` window in ONE dispatch per kernel, and the per-row result is the per-row dispatch's
//! bit for bit (`nous/tests/gpu_fold_batch.rs`, on the real Bonsai rows):
//!
//! * [`f32_to_q32_batch_bytes`]`(rows, n, local)` is [`super::f32_to_q32_bytes`]`(rows·n, local)`:
//!   element `i` of the window is converted exactly as the per-row module converts it. The status
//!   word is the one refusal channel for the whole window (1 non-finite, 2 out of range).
//! * [`fwht_fixed_bytes`]`(block, local)` unchanged, dispatched `(rows·n / block, 1)`: workgroup `b`
//!   is block `b` of the window, and `n % block == 0` keeps every row's blocks inside the row. The
//!   one change is the sign vector: the kernel indexes it by the GLOBAL element, so the window's
//!   signs are the row's `n`-wide vector tiled `rows` times ([`pack_signs_rows`]).
//! * [`q32_to_f32_batch_bytes`]`(rows, n, local)` is [`super::q32_to_f32_bytes`]`(rows·n, local)`.
//!
//! **The geometry** ([`FoldBatch`]): the window is row-major, row `i` at byte `i·n·4` (f32) or
//! `i·n·8` (the Q32.32 words). Through `Gpu::pipeline_offset` / `bind_ranges` / `run_offsets` every
//! offset is 0 and the grid is the whole window; the real-row count of a tail chunk is the grid:
//! `ceil(rows·n / local)` groups cover exactly the rows present (the conversions), and
//! `rows·n / block` blocks the rotation. The chains's `CHUNK_ALLOC`-row window is bound once and
//! the module is built at that width; a narrower chunk dispatches fewer groups.
//!
//! What the batch form does not change: the quantizer that follows the fold is one workgroup per
//! row today (`quantize_vec_bytes` at `(1, 1)`), the chain's fourth dispatch a row; it stays a
//! dispatch per row until a row-batched quantizer lands.

use super::*;

/// The batch geometry of one fold site over a `rows`-row window of width `n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoldBatch {
    /// Rows of the window (the module is built for this many; a dispatch may carry fewer).
    pub rows: u32,
    /// The activation width `n`, a multiple of the fold's block.
    pub n: u32,
    /// The fold's block (`fwht_fixed_module`'s `block`).
    pub block: u32,
    /// The local size of the two conversions.
    pub local: u32,
}

impl FoldBatch {
    /// The geometry, refusing a width the rotation cannot tile (`n % block != 0`) or a `rows` of 0.
    ///
    /// # Panics
    ///
    /// On `rows == 0`, `n == 0`, `n % block != 0` or `local == 0`.
    pub fn new(rows: u32, n: u32, block: u32, local: u32) -> FoldBatch {
        assert!(
            rows > 0 && n > 0 && local > 0,
            "rows, n and local are positive"
        );
        assert!(
            n % block == 0,
            "the fold's block tiles the row: n = {n}, block = {block}"
        );
        FoldBatch {
            rows,
            n,
            block,
            local,
        }
    }
    /// The grid of the batched `f32_to_q32` / `q32_to_f32` over `rows_present` rows.
    pub fn conv_groups(&self, rows_present: u32) -> (u32, u32) {
        ((rows_present * self.n).div_ceil(self.local), 1)
    }
    /// The grid of the batched `fwht_fixed` over `rows_present` rows.
    pub fn fwht_groups(&self, rows_present: u32) -> (u32, u32) {
        (rows_present * self.n / self.block, 1)
    }
    /// The Q32.32 window's bytes: `rows·n` words of two `u32`.
    pub fn q32_bytes(&self) -> usize {
        self.rows as usize * self.n as usize * 8
    }
    /// The tiled sign buffer's bytes: `rows` copies of the `n`-wide sign vector.
    pub fn signs_bytes(&self) -> usize {
        self.rows as usize * self.n as usize
    }
}

/// `f32_to_q32` over the whole window: [`super::f32_to_q32_bytes`] at `rows·n` elements. Bindings
/// and status word as the per-row module's; dispatch `ceil(rows_present·n / local)`.
pub fn f32_to_q32_batch_bytes(rows: u32, n: u32, local: u32) -> Vec<u8> {
    assert!(rows > 0 && n > 0, "rows and n are positive");
    f32_to_q32_bytes(rows * n, local)
}

/// `q32_to_f32` over the whole window: [`super::q32_to_f32_bytes`] at `rows·n` elements. Dispatch
/// `ceil(rows_present·n / local)`.
pub fn q32_to_f32_batch_bytes(rows: u32, n: u32, local: u32) -> Vec<u8> {
    assert!(rows > 0 && n > 0, "rows and n are positive");
    q32_to_f32_bytes(rows * n, local)
}

/// The row's sign vector tiled `rows` times, in [`crate::gpu::simt::hadamard::pack_signs`]'s
/// layout: byte `j` of the window's element index `i·n + j` holds sign `j` of the row, so the
/// rotation's GLOBAL sign read (`s[(base + i) / 4]`, byte `(base + i) % 4`) lands on the row's own
/// vector for every row of the window (`n % 4 == 0` for every width the rotation tiles with
/// `block ≥ 4`). The last word is zero-padded.
///
/// Temporal: O(`rows·signs.len()`) byte steps. Spatial: O(`rows·signs.len()`).
pub fn pack_signs_rows(signs: &[i8], rows: usize) -> Vec<u32> {
    assert!(rows > 0, "at least one row");
    assert!(
        signs.len().is_multiple_of(4),
        "the sign vector tiles whole words: len = {}",
        signs.len()
    );
    let one = crate::gpu::simt::hadamard::pack_signs(signs);
    let mut out = Vec::with_capacity(rows * one.len());
    let mut r = 0usize;
    while r < rows {
        let mut i = 0usize;
        while i < one.len() {
            out.push(one[i]);
            i += 1;
        }
        r += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The batch modules are the per-row modules at the window's length: identical bytes.
    #[test]
    fn batch_modules_are_the_row_modules_at_the_window_length() {
        let (rows, n, local) = (32u32, 5120u32, 256u32);
        assert_eq!(
            f32_to_q32_batch_bytes(rows, n, local),
            f32_to_q32_bytes(rows * n, local)
        );
        assert_eq!(
            q32_to_f32_batch_bytes(rows, n, local),
            q32_to_f32_bytes(rows * n, local)
        );
        // the rotation's module is the per-row module's, byte for byte (no batch variant exists)
        assert_eq!(
            crate::gpu::simt::hadamard::fwht_fixed_bytes(1024, 256),
            crate::gpu::simt::hadamard::fwht_fixed_bytes(1024, 256)
        );
    }

    /// The geometry: the conversion grids cover exactly the rows present, the rotation's blocks
    /// never straddle a row, the sign tiling repeats the row's vector.
    #[test]
    fn batch_geometry_and_sign_tiling() {
        let g = FoldBatch::new(64, 5120, 1024, 256);
        assert_eq!(g.conv_groups(32), (640, 1));
        assert_eq!(g.fwht_groups(32), (160, 1));
        assert_eq!(g.fwht_groups(7), (35, 1));
        assert_eq!(g.q32_bytes(), 64 * 5120 * 8);
        let signs: Vec<i8> = (0..5120).map(|i| if i % 3 == 0 { -1 } else { 1 }).collect();
        let tiled = pack_signs_rows(&signs, 3);
        assert_eq!(tiled.len(), 3 * 1280);
        let one = crate::gpu::simt::hadamard::pack_signs(&signs);
        assert_eq!(&tiled[..1280], &one[..]);
        assert_eq!(&tiled[1280..2560], &one[..]);
        assert_eq!(&tiled[2560..], &one[..]);
    }

    #[test]
    #[should_panic(expected = "tiles the row")]
    fn batch_refuses_a_width_the_block_does_not_tile() {
        let _ = FoldBatch::new(64, 5121, 1024, 256);
    }
}
