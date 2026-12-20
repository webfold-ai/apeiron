//! The Bonsai activation capture as the item 720 tests read it, and the chain's own laws on the
//! host, transcribed from omniguous PR 113 at `0c16b3b7` (`serving/peregrine/src/serve/model/
//! bonsai/gpu.rs`) so the rows the device kernels are fed are the rows the chain would feed them.
//!
//! Included by `#[path]` from the gpu test files; not every including test uses every item here.

#![allow(
    clippy::all,
    clippy::pedantic,
    dead_code,
    unused_variables,
    reason = "the chain's laws are transcribed with their names (omniguous PR 113), and not every including test uses every item here"
)]

use sha2::{Digest, Sha256};
use std::path::Path;

/// The Bonsai PQ2_0 artifact's sha256 (the chain's `ededc9fc0a8a…`): the capture records it and
/// every test refuses a capture of another file by name.
pub const BONSAI_SHA: &str = "ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23";

/// The tap's stage slots, in `nous::engine::step::tap`'s order.
pub const STAGE_HIDDEN_IN: usize = 0;
pub const STAGE_LN1_OUT: usize = 1;
pub const STAGE_ATTN_OUT: usize = 2;
pub const STAGE_LN2_OUT: usize = 3;
pub const STAGE_M: usize = 4;
pub const STAGE_Q: usize = 5;
pub const STAGE_K: usize = 6;
pub const STAGE_V: usize = 7;
pub const STAGE_GATE: usize = 8;
pub const STAGE_UP: usize = 9;
pub const STAGE_H2: usize = 10;
pub const STAGE_OUT: usize = 11;
pub const STAGE_COUNT: usize = 12;

/// One tapped stage: `rows[column][width]` as f32.
pub struct StageRows {
    pub width: usize,
    pub rows: Vec<f32>,
}

impl StageRows {
    pub fn row(&self, column: usize) -> &[f32] {
        &self.rows[column * self.width..(column + 1) * self.width]
    }
}

/// One recorded layer: its index, whether it is a GDN (affine) layer, and its stages.
pub struct LayerCap {
    pub index: usize,
    pub gdn: bool,
    pub stages: Vec<Option<StageRows>>,
}

/// The capture (`bonsai_capture`'s file).
pub struct Capture {
    pub sha: String,
    pub ids: Vec<u32>,
    pub n_layer: usize,
    pub hidden: usize,
    pub dff: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub n_v_heads: usize,
    pub n_k_heads: usize,
    /// The GDN head width (the attention's `hd` differs: Bonsai's attention heads are 256 wide,
    /// its GDN heads 128).
    pub gdn_hd: usize,
    pub d_conv: usize,
    pub fold_block: usize,
    pub rot_dims: usize,
    pub eps: f32,
    pub theta: f32,
    pub attn_gate: bool,
    /// The fold's sign table: `(width, signs)`.
    pub signs: Vec<(u32, Vec<i8>)>,
    pub layers: Vec<LayerCap>,
}

impl Capture {
    pub fn key_dim(&self) -> usize {
        self.gdn_hd * self.n_k_heads
    }
    pub fn value_dim(&self) -> usize {
        self.gdn_hd * self.n_v_heads
    }
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    /// The fold's sign vector for width `w` (the all-ones vector when the contract has none).
    pub fn signs_for(&self, w: usize) -> Vec<i8> {
        self.signs
            .iter()
            .find(|(x, _)| *x as usize == w)
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| vec![1; w])
    }
    /// The GDN layer `l`'s recorded stage, or `None`.
    pub fn gdn_layer(&self, l: usize) -> Option<&LayerCap> {
        self.layers.iter().find(|c| c.index == l && c.gdn)
    }
    pub fn attn_layer(&self, l: usize) -> Option<&LayerCap> {
        self.layers.iter().find(|c| c.index == l && !c.gdn)
    }
    /// The capture behind `ITEM720_CAPTURE`, or `None` (the test skips): the file's magic, its
    /// sha256 against `ITEM720_CAPTURE_SHA256` when set, and the artifact's sha against the
    /// chain's record are asserted before any row is returned.
    pub fn load() -> Option<Capture> {
        let path = std::env::var("ITEM720_CAPTURE").ok()?;
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("ITEM720_CAPTURE {path}: {e}"));
        let mut h = Sha256::new();
        h.update(&bytes);
        let file_sha: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if let Ok(want) = std::env::var("ITEM720_CAPTURE_SHA256") {
            assert_eq!(
                file_sha, want,
                "ITEM720_CAPTURE's sha256 is not the recorded one"
            );
        }
        println!("capture {path} ({} B): sha256 {file_sha}", bytes.len());
        let mut r = Reader { b: &bytes, at: 0 };
        let magic = r.bytes(23);
        assert_eq!(
            std::str::from_utf8(&magic).unwrap(),
            "APEIRON-BONSAI-CAPTURE\n",
            "not a Bonsai capture"
        );
        let version = r.u32();
        assert_eq!(version, 1, "capture version");
        let sha = String::from_utf8(r.bytes(64)).expect("sha hex");
        assert_eq!(
            sha, BONSAI_SHA,
            "the capture is not of the chain's artifact"
        );
        let n = r.u32() as usize;
        let ids: Vec<u32> = (0..n).map(|_| r.u32()).collect();
        let n_layer = r.u32() as usize;
        let hidden = r.u32() as usize;
        let dff = r.u32() as usize;
        let nh = r.u32() as usize;
        let nkv = r.u32() as usize;
        let hd = r.u32() as usize;
        let n_v_heads = r.u32() as usize;
        let n_k_heads = r.u32() as usize;
        let head_k = r.u32() as usize;
        let head_v = r.u32() as usize;
        assert_eq!(
            head_k, head_v,
            "the GDN key and value heads share one width"
        );
        let d_conv = r.u32() as usize;
        let fold_block = r.u32() as usize;
        let rot_dims = r.u32() as usize;
        let eps = r.f32();
        let theta = r.f32();
        let attn_gate = r.u32() != 0;
        let ns = r.u32() as usize;
        let mut signs = Vec::with_capacity(ns);
        for _ in 0..ns {
            let w = r.u32();
            let len = r.u32() as usize;
            signs.push((w, r.bytes(len).iter().map(|&b| b as i8).collect()));
        }
        let kinds: Vec<bool> = (0..n_layer).map(|_| r.u8() != 0).collect();
        let nl = r.u32() as usize;
        let mut layers = Vec::with_capacity(nl);
        for _ in 0..nl {
            let index = r.u32() as usize;
            let mut stages = Vec::with_capacity(STAGE_COUNT);
            for _ in 0..STAGE_COUNT {
                let cols = r.u32() as usize;
                if cols == 0 {
                    stages.push(None);
                    continue;
                }
                let width = r.u32() as usize;
                let mut rows = Vec::with_capacity(cols * width);
                for _ in 0..cols * width {
                    rows.push(r.f32());
                }
                stages.push(Some(StageRows { width, rows }));
            }
            layers.push(LayerCap {
                index,
                gdn: kinds[index],
                stages,
            });
        }
        assert_eq!(r.at, bytes.len(), "the capture reads to its end");
        println!(
            "capture: artifact {sha}; {} tokens, {n_layer} layers, hidden {hidden}, dff {dff}, {nh}/{nkv} x {hd}, GDN {n_v_heads}/{n_k_heads} d_conv {d_conv}; recorded layers {:?}",
            ids.len(),
            layers.iter().map(|l| l.index).collect::<Vec<_>>()
        );
        Some(Capture {
            sha,
            ids,
            n_layer,
            hidden,
            dff,
            nh,
            nkv,
            hd,
            n_v_heads,
            n_k_heads,
            gdn_hd: head_v,
            d_conv,
            fold_block,
            rot_dims,
            eps,
            theta,
            attn_gate,
            signs,
            layers,
        })
    }
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let v = self.b[self.at..self.at + n].to_vec();
        self.at += n;
        v
    }
    fn u8(&mut self) -> u8 {
        self.bytes(1)[0]
    }
    fn u32(&mut self) -> u32 {
        let v = self.bytes(4);
        u32::from_le_bytes([v[0], v[1], v[2], v[3]])
    }
    fn f32(&mut self) -> f32 {
        let v = self.bytes(4);
        f32::from_le_bytes([v[0], v[1], v[2], v[3]])
    }
}

// ── the chain's laws on the host (omniguous PR 113 at 0c16b3b7) ──────────────────────────────

/// The chain's host fold (`HadamardFold::fold_activation` for the ungrouped sites): `to_fixed →
/// fwht_fixed(signs, block) → from_fixed`, which the chain's device fold is bit-identical to.
pub fn host_fold(x: &[f32], signs: &[i8], block: usize) -> Vec<f32> {
    use nous::engine::{f32_to_fixed, fwht_fixed, F32};
    let mut q: Vec<i64> = x
        .iter()
        .map(|&v| f32_to_fixed(F32::from_bits(v.to_bits())).expect("the activation is in range"))
        .collect();
    fwht_fixed(&mut q, Some(signs), block).expect("the fold");
    q.iter()
        .map(|&w| F32::from_q32(w).to_bits())
        .map(f32::from_bits)
        .collect()
}

/// One stored PQ2_0 tensor's chart of its first `rows` rows, read from the artifact.
pub struct Pq2Tensor {
    pub words: Vec<u32>,
    pub dm: Vec<u32>,
    pub m: usize,
    pub k: usize,
}

impl Pq2Tensor {
    pub fn open(gguf: &nous::format::gguf::Gguf, name: &str) -> Pq2Tensor {
        use nous::engine::pq2_0_chart_layout;
        use nous::format::quant::{GGML_TYPE_PQ2_0, PQ2_0_BLOCK_BYTES, PQ2_0_QK};
        let t = gguf
            .header
            .tensor(name)
            .unwrap_or_else(|| panic!("{name} is in the artifact"));
        assert_eq!(t.ggml_type, GGML_TYPE_PQ2_0, "{name} is PQ2_0");
        let (k, m) = (t.dims[0] as usize, t.dims[1] as usize);
        assert!(k.is_multiple_of(PQ2_0_QK), "{name}: k = {k}");
        let groups = k / PQ2_0_QK;
        let raw = gguf
            .tensor_bytes_prefix(t, (m * groups * PQ2_0_BLOCK_BYTES) as u64)
            .expect("tensor bytes");
        let (words, dm) = pq2_0_chart_layout(&raw, m, groups).expect("the chart");
        Pq2Tensor { words, dm, m, k }
    }
    /// The file's `f16 d` of 128-group `g`, row `r`.
    pub fn d(&self, g: usize, r: usize) -> f32 {
        use nous::format::quant::f16_to_f32;
        let w = self.dm[g * self.m.div_ceil(2) + r / 2];
        f16_to_f32(((w >> (16 * (r as u32 & 1))) & 0xffff) as u16)
    }
    /// The raw 2-bit code the kernels pair with chart position `p` (the activation byte order),
    /// as `gpu_pq2_coopmat.rs` reads it.
    pub fn code(&self, r: usize, p: usize) -> i64 {
        let w = self.words[(p / 16) * self.m + r];
        let byte = (w >> (8 * (p % 4))) & 0xff;
        i64::from((byte >> (2 * ((p % 16) / 4))) & 3)
    }
    /// `gemv_dp4a_pq2_module`'s law over the int8 chart `act` in f32, the kernel's order:
    /// `acc += d·(Σ_b sx_b·Σ q·xq_b − Σ_b xs_b)` per 128-group.
    pub fn gemv_f32(&self, act: &nous::gpu::nn::ActChart) -> Vec<f32> {
        let blocks = self.k / 32;
        let mut out = vec![0f32; self.m];
        for r in 0..self.m {
            let mut acc = 0f32;
            for g in 0..self.k / 128 {
                let mut code_sum = 0f32;
                let mut true_sum = 0f32;
                for b in 4 * g..4 * g + 4 {
                    let mut q = 0i64;
                    for j in 0..32 {
                        let p = b * 32 + j;
                        let xw = act.xq[p / 4];
                        let xc = i64::from((xw >> (8 * (p % 4))) as u8 as i8);
                        q += self.code(r, p) * xc;
                    }
                    code_sum += f32::from_bits(act.scale[b]) * q as f32;
                    true_sum += f32::from_bits(act.sum[b]);
                }
                let d = self.d(g, r);
                acc += d * (code_sum - true_sum);
            }
            out[r] = acc;
        }
        out
    }
}

/// The chain's fold → int8 chart of one activation row (the ungrouped sites): `host_fold`, then
/// `quantize_vec`'s chart (`quantize_chart_ref` at `dpw = 4`, the chain's `DPW`).
pub fn fold_chart(x: &[f32], signs: &[i8], block: usize) -> (Vec<f32>, nous::gpu::nn::ActChart) {
    let folded = host_fold(x, signs, block);
    let bits: Vec<u32> = folded.iter().map(|v| v.to_bits()).collect();
    let chart = nous::gpu::nn::quantize_chart_ref(&bits, 4);
    (folded, chart)
}

/// The chain's two small F32 projections (`small_projections`): `beta[r] = Σ_c w[r + c·nv]·x[c]`
/// in f32, sequential in `c`, for `w` the file's `[n_embd, n_v_heads]` k-major tensor as f32.
pub fn small_projection(w: &[f32], x: &[f32], nv: usize) -> Vec<f32> {
    let k = x.len();
    (0..nv)
        .map(|r| {
            let mut s = 0f32;
            for c in 0..k {
                s += w[r + c * nv] * x[c];
            }
            s
        })
        .collect()
}

/// An F32 tensor of the artifact as f32 (`dequant_prefix` of its whole length).
pub fn f32_tensor(gguf: &nous::format::gguf::Gguf, name: &str) -> Vec<f32> {
    let t = gguf
        .header
        .tensor(name)
        .unwrap_or_else(|| panic!("{name} is in the artifact"));
    assert_eq!(t.ggml_type, 0, "{name} is F32");
    let n: usize = t.dims.iter().product::<u64>() as usize;
    gguf.dequant_prefix(name, n)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"))
}

/// The chain's attention read (`host_attention`), ADOPTING THE PIN (Orca item 723): scores in
/// f64 against the cached keys with fused products, a global max, `f64::from(exp_pinned((s −
/// mx) as f32))`, the global sum in f64, keys ascending, the output accumulated with fused products
/// in f32 — the CPU forward's reduction order; heads here sequential (the chain's rayon split is
/// over heads and does not change a head's arithmetic). This is `nous::gpu::nn::attn_read_host`,
/// the device read's safe twin; the chain's `host_attention` becomes it by the three lines the
/// module doc names (the fused score, the pinned exp, the fused output).
pub const NEG_BIG: f64 = -1.0e30;

pub fn host_attention(
    kv_k: &[f32],
    kv_v: &[f32],
    q: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    pos: usize,
) -> Vec<f32> {
    nous::gpu::nn::attn_read_host(kv_k, kv_v, q, nh, nkv, hd, pos)
}

/// The chain's `host_attention` as it stood at PR 113 `0c16b3b7` / PR 115 `bee8c5a8` — libm's
/// f64 `exp` — kept for the record: the item 720 refusal's host side, and the magnitude of the
/// pin's change to the host reference.
pub fn host_attention_libm(
    kv_k: &[f32],
    kv_v: &[f32],
    q: &[f32],
    nh: usize,
    nkv: usize,
    hd: usize,
    pos: usize,
) -> Vec<f32> {
    let scale = 1.0 / (hd as f64).sqrt();
    let group = nh / nkv;
    let n = pos + 1;
    let mut out = vec![0f32; nh * hd];
    for h in 0..nh {
        let kvh = h / group;
        let oh = &mut out[h * hd..(h + 1) * hd];
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = vec![0f64; n];
        let mut mx = NEG_BIG;
        for (pp, sc) in scores.iter_mut().enumerate() {
            let kp = &kv_k[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let s = (0..hd)
                .map(|i| f64::from(qh[i]) * f64::from(kp[i]))
                .sum::<f64>()
                * scale;
            *sc = s;
            mx = mx.max(s);
        }
        let ex: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
        let z: f64 = ex.iter().sum();
        for (pp, &ee) in ex.iter().enumerate() {
            let vp = &kv_v[(pp * nkv + kvh) * hd..(pp * nkv + kvh) * hd + hd];
            let a = (ee / z) as f32;
            for i in 0..hd {
                oh[i] += a * vp[i];
            }
        }
    }
    out
}

/// The artifact behind `PQ2_BONSAI` (the 717 tests' variable): its sha256 is computed over the
/// whole file and asserted equal to the chain's record before anything is read from it.
pub fn bonsai() -> Option<nous::format::gguf::Gguf> {
    let Ok(path) = std::env::var("PQ2_BONSAI") else {
        println!("SKIP: PQ2_BONSAI not staged");
        return None;
    };
    let mut f = std::fs::File::open(&path).unwrap_or_else(|e| panic!("PQ2_BONSAI {path}: {e}"));
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = std::io::Read::read(&mut f, &mut buf).expect("the artifact reads");
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, BONSAI_SHA, "PQ2_BONSAI is not the chain's artifact");
    println!("artifact {path}: sha256 computed over the file {hex} (= the chain's record)");
    let _ = Path::new(&path);
    Some(nous::format::gguf::Gguf::open(&path).expect("gguf open"))
}

/// A deterministic f32 in `[-1, 1)` from a seed (the synthetic rows when no capture is staged).
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
    pub fn unit(&mut self) -> f32 {
        (self.next() as f32 / 2_147_483_648.0) - 1.0
    }
}
