//! THE ORACLE for the GDN tail's row-batched forms (Orca item 720): a chunk's rows through the six
//! per-token kernels ONCE EACH (`deltanet_conv_silu_rows`, `deltanet_l2_heads_rows` × 2,
//! `deltanet_gk_rows`, `deltanet_rule_rows`, `deltanet_gate_norm_rows`) compute, per token, exactly
//! what the chain's per-row form computes (the six per-row kernels of `nous::gpu::nn::deltanet`,
//! dispatched once a row through the dynamic-offset entry with item 709's offsets) — the readout
//! after the gated norm, the recurrent state and the conv history bit for bit — on real Bonsai
//! rows: the GDN tail's inputs are formed from the capture's normed rows by the chain's own law
//! (the host fold, the int8 chart and the as-stored PQ2 gemv of `blk.{l}.attn_qkv` / `attn_gate`,
//! the two small F32 projections), and the layer's own conv weights, `dt_bias`, `a` and norm gain.
//! Chunks of 32, 25 and 7 rows: a tail, and the state carried across three chunks.
//!
//! And the ROWS: the per-row form (6·n dispatches in one `run_offsets`) against the batched form
//! (6 dispatches), interleaved, the mean of three 7-run sets with the spread, at chunk 32 and 64.
//! The sequential boundary is printed with them: the rule's one dispatch walks n tokens in order.
//!
//! The device tests are `#[ignore]`d and routed through `tools/gpu-correctness-gate.sh`.

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "device test: the chain's dispatch geometry is mirrored with short names, as the other gpu_* tests do"
)]

#[path = "support/bonsai_capture.rs"]
mod cap;

use cap::{bonsai, f32_tensor, fold_chart, small_projection, Capture, Pq2Tensor, STAGE_LN1_OUT};
use nous::format::gguf::Gguf;
use nous::gpu::nn::{
    deltanet_conv_silu_bytes, deltanet_conv_silu_rows_bytes, deltanet_gate_norm_bytes,
    deltanet_gate_norm_rows_bytes, deltanet_gk_bytes, deltanet_gk_rows_bytes,
    deltanet_l2_heads_bytes, deltanet_l2_heads_rows_bytes, deltanet_rule_bytes,
    deltanet_rule_rows_bytes,
};
use nous::gpu::runtime::{Buffer, DescriptorSet, DispatchOffset, Gpu, Pipeline};

const WINDOW: usize = 64;

/// One GDN tail's inputs for a window of rows: the qkv rows (`cd` wide), the z rows (`vd`), the
/// beta/alpha scalars, formed by the chain's law from the capture's normed rows.
struct TailInput {
    vd: usize,
    nv: usize,
    qkv: Vec<f32>,
    z: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
}

fn tail_input(gguf: &Gguf, c: &Capture, layer: usize, rows: usize) -> TailInput {
    let (cd, vd, nv, hidden) = (c.conv_dim(), c.value_dim(), c.n_v_heads, c.hidden);
    let kd = c.key_dim();
    assert_eq!(cd, 2 * kd + vd);
    let qkv_t = Pq2Tensor::open(gguf, &format!("blk.{layer}.attn_qkv.weight"));
    let z_t = Pq2Tensor::open(gguf, &format!("blk.{layer}.attn_gate.weight"));
    assert_eq!(qkv_t.m, cd, "attn_qkv is conv_dim rows");
    assert_eq!(z_t.m, vd, "attn_gate is value_dim rows");
    assert_eq!(qkv_t.k, hidden);
    let beta_w = f32_tensor(gguf, &format!("blk.{layer}.ssm_beta.weight"));
    let alpha_w = f32_tensor(gguf, &format!("blk.{layer}.ssm_alpha.weight"));
    assert_eq!(beta_w.len(), hidden * nv, "ssm_beta is [hidden, n_v_heads]");
    let signs = c.signs_for(hidden);
    // the normed rows of every recorded GDN layer, cycled to `rows`
    let normed: Vec<Vec<f32>> = c
        .layers
        .iter()
        .filter(|l| l.gdn)
        .filter_map(|l| l.stages[STAGE_LN1_OUT].as_ref())
        .flat_map(|s| (0..s.rows.len() / s.width).map(move |i| s.row(i).to_vec()))
        .collect();
    assert!(!normed.is_empty(), "the capture holds GDN normed rows");
    let mut inp = TailInput {
        vd,
        nv,
        qkv: vec![0f32; rows * cd],
        z: vec![0f32; rows * vd],
        beta: vec![0f32; rows * nv],
        alpha: vec![0f32; rows * nv],
    };
    for i in 0..rows {
        let x = &normed[i % normed.len()];
        let beta = small_projection(&beta_w, x, nv);
        let alpha = small_projection(&alpha_w, x, nv);
        inp.beta[i * nv..(i + 1) * nv].copy_from_slice(&beta);
        inp.alpha[i * nv..(i + 1) * nv].copy_from_slice(&alpha);
        let (_, chart) = fold_chart(x, &signs, c.fold_block);
        let q = qkv_t.gemv_f32(&chart);
        let z = z_t.gemv_f32(&chart);
        inp.qkv[i * cd..(i + 1) * cd].copy_from_slice(&q);
        inp.z[i * vd..(i + 1) * vd].copy_from_slice(&z);
    }
    println!(
        "GDN tail inputs: layer {layer}, {rows} rows: qkv {cd} wide (attn_qkv {}x{}), z {vd} wide, beta/alpha {nv} each; from {} captured normed rows",
        qkv_t.m,
        qkv_t.k,
        normed.len()
    );
    inp
}

/// One form's pipelines and dynamic sets over its own buffers (the chain's `ChunkLayer` for
/// one GDN layer): the per-row kernels at the chain's offsets, or the row-batched kernels.
struct Form {
    conv: Pipeline,
    /// the per-row form has one; the batched form two, its state buffers alternating per chunk
    s_conv: Vec<DescriptorSet>,
    l2q: Pipeline,
    s_l2q: DescriptorSet,
    l2k: Pipeline,
    s_l2k: DescriptorSet,
    gk: Pipeline,
    s_gk: DescriptorSet,
    rule: Pipeline,
    s_rule: DescriptorSet,
    gn: Pipeline,
    s_gn: DescriptorSet,
}

/// One form's buffers: the inputs (device) and the outputs it is read back from (host-visible).
struct Bufs {
    dny: Buffer,
    y: Option<Buffer>,
    dnz: Buffer,
    dnb: Buffer,
    dngv: Buffer,
    dno: Buffer,
    dno_p: *mut u8,
    recur: Buffer,
    recur_p: *mut u8,
    convst: Buffer,
    convst_p: *mut u8,
    /// the batched form's second state buffer (the conv's `state_out`), host-visible
    st2: Option<(Buffer, *mut u8)>,
}

fn dev(gpu: &Gpu, v: &[f32]) -> Buffer {
    gpu.upload(v)
}

fn host(gpu: &Gpu, v: &[f32]) -> (Buffer, *mut u8) {
    let (b, p) = gpu.host_read_buffer(v.len() * 4);
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p.cast::<f32>(), v.len()) };
    (b, p)
}

fn full(x: &Buffer) -> (&Buffer, u64) {
    (x, u64::MAX)
}

fn form(gpu: &Gpu, b: &Bufs, c: &Capture, sh: &Shared, batch: bool) -> Form {
    let (hd, nv, nk) = (c.gdn_hd, c.n_v_heads, c.n_k_heads);
    let (kd, vd, cd) = (c.key_dim(), c.value_dim(), c.conv_dim());
    let eps = c.eps;
    let set = |spv: &[u8], bufs: &[(&Buffer, u64)]| -> (Pipeline, DescriptorSet) {
        let p = gpu.pipeline_offset(spv, bufs.len() as u32);
        (p, gpu.bind_ranges(&p, bufs))
    };
    let (conv, s_conv) = if batch {
        let (p, s0) = set(
            &deltanet_conv_silu_rows_bytes(cd as u32, c.d_conv as u32, cd as u32),
            &[
                full(&b.dny),
                full(&sh.convw),
                full(&b.convst),
                full(b.y.as_ref().expect("the batched conv's output window")),
                full(&b.st2.as_ref().expect("state_out").0),
                (&sh.nr, 4),
            ],
        );
        let s1 = gpu.bind_ranges(
            &p,
            &[
                full(&b.dny),
                full(&sh.convw),
                full(&b.st2.as_ref().expect("state_out").0),
                full(b.y.as_ref().expect("the batched conv's output window")),
                full(&b.convst),
                (&sh.nr, 4),
            ],
        );
        (p, vec![s0, s1])
    } else {
        let (p, s) = set(
            &deltanet_conv_silu_bytes(cd as u32, c.d_conv as u32),
            &[full(&b.dny), full(&sh.convw), full(&b.convst), full(&b.dny)],
        );
        (p, vec![s])
    };
    // the batched form's l2 and rule read the conv's output window; the per-row form's its own
    // rows (the conv wrote them in place)
    let rows_buf = b.y.as_ref().unwrap_or(&b.dny);
    let (l2q, s_l2q) = if batch {
        set(
            &deltanet_l2_heads_rows_bytes(nk as u32, hd as u32, eps, 0, cd as u32),
            &[full(rows_buf)],
        )
    } else {
        set(
            &deltanet_l2_heads_bytes(nk as u32, hd as u32, eps, 0),
            &[full(rows_buf)],
        )
    };
    let (l2k, s_l2k) = if batch {
        set(
            &deltanet_l2_heads_rows_bytes(nk as u32, hd as u32, eps, kd as u32, cd as u32),
            &[full(rows_buf)],
        )
    } else {
        set(
            &deltanet_l2_heads_bytes(nk as u32, hd as u32, eps, kd as u32),
            &[full(rows_buf)],
        )
    };
    let (gk, s_gk) = if batch {
        set(
            &deltanet_gk_rows_bytes(nv as u32, nv as u32),
            &[full(&b.dnb), full(&b.dngv), full(&sh.dtb), full(&sh.av)],
        )
    } else {
        set(
            &deltanet_gk_bytes(nv as u32),
            &[full(&b.dnb), full(&b.dngv), full(&sh.dtb), full(&sh.av)],
        )
    };
    let (rule, s_rule) = if batch {
        set(
            &deltanet_rule_rows_bytes(
                hd as u32,
                nv as u32,
                nk as u32,
                (0, kd as u32, (2 * kd) as u32),
                cd as u32,
                nv as u32,
                vd as u32,
            ),
            &[
                full(&b.recur),
                full(rows_buf),
                full(rows_buf),
                full(rows_buf),
                full(&b.dngv),
                full(&b.dnb),
                full(&b.dno),
                (&sh.nr, 4),
            ],
        )
    } else {
        set(
            &deltanet_rule_bytes(
                hd as u32,
                nv as u32,
                nk as u32,
                (0, kd as u32, (2 * kd) as u32),
            ),
            &[
                full(&b.recur),
                full(rows_buf),
                full(rows_buf),
                full(rows_buf),
                full(&b.dngv),
                full(&b.dnb),
                full(&b.dno),
            ],
        )
    };
    let (gn, s_gn) = if batch {
        set(
            &deltanet_gate_norm_rows_bytes(hd as u32, nv as u32, eps, vd as u32, vd as u32),
            &[full(&b.dno), full(&b.dnz), full(&sh.ng)],
        )
    } else {
        set(
            &deltanet_gate_norm_bytes(hd as u32, nv as u32, eps),
            &[full(&b.dno), full(&b.dnz), full(&sh.ng)],
        )
    };
    Form {
        conv,
        s_conv,
        l2q,
        s_l2q,
        l2k,
        s_l2k,
        gk,
        s_gk,
        rule,
        s_rule,
        gn,
        s_gn,
    }
}

/// The layer's shared tensors and the row-count word.
struct Shared {
    convw: Buffer,
    dtb: Buffer,
    av: Buffer,
    ng: Buffer,
    nr: Buffer,
    nr_p: *mut u32,
}

impl Bufs {
    /// The form's buffers from the same inputs. `host` makes the readout, the state and the conv
    /// history host-visible for the oracle's readback; otherwise they are device-local — the
    /// chain's layout for its state and history (its `dno` is host-visible for the grouped fold;
    /// the rows here keep it device-local, the batched fold's future) — which the rows time.
    fn new(
        gpu: &Gpu,
        inp: &TailInput,
        batch: bool,
        zeros_state: &[f32],
        zeros_conv: &[f32],
        host: bool,
    ) -> Bufs {
        let vd = inp.vd;
        let (dno, dno_p) = if host {
            let (b, p) = self::host(gpu, &vec![0f32; inp.beta.len() / inp.nv * vd]);
            (b, p)
        } else {
            (
                dev(gpu, &vec![0f32; inp.beta.len() / inp.nv * vd]),
                std::ptr::null_mut(),
            )
        };
        let (recur, recur_p) = if host {
            self::host(gpu, zeros_state)
        } else {
            (dev(gpu, zeros_state), std::ptr::null_mut())
        };
        let (convst, convst_p) = if host {
            self::host(gpu, zeros_conv)
        } else {
            (dev(gpu, zeros_conv), std::ptr::null_mut())
        };
        Bufs {
            dny: dev(gpu, &inp.qkv),
            y: batch.then(|| dev(gpu, &vec![0f32; inp.qkv.len()])),
            dnz: dev(gpu, &inp.z),
            dnb: dev(gpu, &inp.beta),
            dngv: dev(gpu, &inp.alpha),
            dno,
            dno_p,
            recur,
            recur_p,
            convst,
            convst_p,
            st2: batch.then(|| {
                if host {
                    self::host(gpu, zeros_conv)
                } else {
                    (dev(gpu, zeros_conv), std::ptr::null_mut())
                }
            }),
        }
    }
}

/// The chain's per-row list for rows `[r0, r0 + n)` (its step D), the offsets as it records them.
fn row_list(
    f: &Form,
    r0: usize,
    n: usize,
    cd: usize,
    vd: usize,
    nv: usize,
    nk: usize,
) -> Vec<DispatchOffset<'static>> {
    let o = |v: Vec<u32>| -> &'static [u32] { Box::leak(v.into_boxed_slice()) };
    let mut l = Vec::with_capacity(6 * n);
    for i in r0..r0 + n {
        let dv = (i * cd * 4) as u32;
        let vv = (i * vd * 4) as u32;
        let nv4 = (i * nv * 4) as u32;
        l.push(DispatchOffset {
            pipe: f.conv,
            dset: f.s_conv[0],
            groups: (cd as u32 / 64, 1),
            offsets: o(vec![dv, 0, 0, dv]),
        });
        l.push(DispatchOffset {
            pipe: f.l2q,
            dset: f.s_l2q,
            groups: (nk as u32, 1),
            offsets: o(vec![dv]),
        });
        l.push(DispatchOffset {
            pipe: f.l2k,
            dset: f.s_l2k,
            groups: (nk as u32, 1),
            offsets: o(vec![dv]),
        });
        l.push(DispatchOffset {
            pipe: f.gk,
            dset: f.s_gk,
            groups: (nv as u32, 1),
            offsets: o(vec![nv4, nv4, 0, 0]),
        });
        l.push(DispatchOffset {
            pipe: f.rule,
            dset: f.s_rule,
            groups: (1, nv as u32),
            offsets: o(vec![0, dv, dv, dv, nv4, nv4, vv]),
        });
        l.push(DispatchOffset {
            pipe: f.gn,
            dset: f.s_gn,
            groups: (nv as u32, 1),
            offsets: o(vec![vv, vv, 0]),
        });
    }
    l
}

/// The batched list for `n` rows from row `r0` of the window: six dispatches, every window bound
/// at the chunk's first row (the chain refills one window per chunk instead; the offsets are the
/// same mechanism), the conv's state set alternating by `flip`.
fn batch_list(
    f: &Form,
    r0: usize,
    n: usize,
    flip: usize,
    cd: usize,
    vd: usize,
    nv: usize,
    nk: usize,
) -> Vec<DispatchOffset<'static>> {
    let o = |v: Vec<u32>| -> &'static [u32] { Box::leak(v.into_boxed_slice()) };
    let n32 = n as u32;
    let dv = (r0 * cd * 4) as u32;
    let vv = (r0 * vd * 4) as u32;
    let nv4 = (r0 * nv * 4) as u32;
    vec![
        DispatchOffset {
            pipe: f.conv,
            dset: f.s_conv[flip],
            groups: (cd as u32 / 64, n32),
            offsets: o(vec![dv, 0, 0, dv, 0, 0]),
        },
        DispatchOffset {
            pipe: f.l2q,
            dset: f.s_l2q,
            groups: (nk as u32, n32),
            offsets: o(vec![dv]),
        },
        DispatchOffset {
            pipe: f.l2k,
            dset: f.s_l2k,
            groups: (nk as u32, n32),
            offsets: o(vec![dv]),
        },
        DispatchOffset {
            pipe: f.gk,
            dset: f.s_gk,
            groups: (nv as u32, n32),
            offsets: o(vec![nv4, nv4, 0, 0]),
        },
        DispatchOffset {
            pipe: f.rule,
            dset: f.s_rule,
            groups: (1, nv as u32),
            offsets: o(vec![0, dv, dv, dv, nv4, nv4, vv, 0]),
        },
        DispatchOffset {
            pipe: f.gn,
            dset: f.s_gn,
            groups: (nv as u32, n32),
            offsets: o(vec![vv, vv, 0]),
        },
    ]
}

fn words(p: *mut u8, n: usize) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(p.cast::<u32>(), n) }.to_vec()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn spread(v: &[f64]) -> f64 {
    v.iter().fold(0f64, |a, &x| a.max(x)) - v.iter().fold(f64::MAX, |a, &x| a.min(x))
}

#[allow(clippy::too_many_lines)]
fn run(gpu: &Gpu, gguf: &Gguf, c: &Capture) {
    let (hd, nv, nk) = (c.gdn_hd, c.n_v_heads, c.n_k_heads);
    let (vd, cd, taps) = (c.value_dim(), c.conv_dim(), c.d_conv - 1);
    let layer = c
        .layers
        .iter()
        .find(|l| l.gdn)
        .map(|l| l.index)
        .expect("a recorded GDN layer");
    let inp = tail_input(gguf, c, layer, WINDOW);
    let zeros_state = vec![0f32; vd * hd];
    let zeros_conv = vec![0f32; cd * taps];
    let (nr_b, nr_p) = gpu.host_buffer(4);
    unsafe { std::ptr::write(nr_p.cast::<u32>(), 0) };
    let shared = Shared {
        convw: gpu.upload(&f32_tensor(gguf, &format!("blk.{layer}.ssm_conv1d.weight"))),
        dtb: gpu.upload(&f32_tensor(gguf, &format!("blk.{layer}.ssm_dt.bias"))),
        av: gpu.upload(&f32_tensor(gguf, &format!("blk.{layer}.ssm_a"))),
        ng: gpu.upload(&f32_tensor(gguf, &format!("blk.{layer}.ssm_norm.weight"))),
        nr: nr_b,
        nr_p: nr_p.cast::<u32>(),
    };
    let ba = Bufs::new(gpu, &inp, false, &zeros_state, &zeros_conv, true);
    let bb = Bufs::new(gpu, &inp, true, &zeros_state, &zeros_conv, true);
    let fa = form(gpu, &ba, c, &shared, false);
    let fb = form(gpu, &bb, c, &shared, true);

    // ── the oracle: chunks of 32, 32 and 7 rows; the state carries across them ────────────────
    // 64 rows: two chunks of the dial's width and a tail (the window holds 64 rows)
    let chunks = [32usize, 25, 7];
    let mut r0 = 0usize;
    let mut flip = 0usize;
    for (ci, &n) in chunks.iter().enumerate() {
        let pa = row_list(&fa, r0, n, cd, vd, nv, nk);
        unsafe { std::ptr::write(shared.nr_p, n as u32) };
        let pb = batch_list(&fb, r0, n, flip, cd, vd, nv, nk);
        gpu.run_offsets(&pa);
        gpu.run_offsets(&pb);
        // the readouts and the recurrent state: bit for bit
        let o_diff = words(ba.dno_p, n * vd)
            .iter()
            .zip(&words(bb.dno_p, n * vd))
            .filter(|(x, y)| x != y)
            .count();
        let r_diff = words(ba.recur_p, vd * hd)
            .iter()
            .zip(&words(bb.recur_p, vd * hd))
            .filter(|(x, y)| x != y)
            .count();
        // the conv history: the per-row form shifts `convst` in place; the batched form wrote its
        // new state to set 0's `st2` on even chunks and set 1's `convst` on odd chunks
        let s_new = if flip == 0 {
            words(bb.st2.expect("state_out").1, cd * taps)
        } else {
            words(bb.convst_p, cd * taps)
        };
        let s_diff = words(ba.convst_p, cd * taps)
            .iter()
            .zip(&s_new)
            .filter(|(x, y)| x != y)
            .count();
        println!(
            "chunk {ci}: {n} rows: readout {o_diff} of {} words differ, recurrent state {r_diff} of {}, conv history {s_diff} of {} (per-row form vs batched form)",
            n * vd,
            vd * hd,
            cd * taps
        );
        assert_eq!(o_diff, 0, "chunk {ci}: the readouts differ");
        assert_eq!(r_diff, 0, "chunk {ci}: the recurrent states differ");
        assert_eq!(s_diff, 0, "chunk {ci}: the conv histories differ");
        flip ^= 1;
        r0 += n;
    }

    // ── the rows: per-row (6n dispatches) against batched (6 dispatches), chunk 32 and 64 ─────
    // ── the rows: per-row (6n dispatches) against batched (6 dispatches), chunk 32 and 64, over
    // the chain's layout (the state and the history device-local) ─────────────────────────────
    let ba = Bufs::new(gpu, &inp, false, &zeros_state, &zeros_conv, false);
    let bb = Bufs::new(gpu, &inp, true, &zeros_state, &zeros_conv, false);
    let fa = form(gpu, &ba, c, &shared, false);
    let fb = form(gpu, &bb, c, &shared, true);
    // the clocks: an idle device runs its first dispatches at idle clocks (an order of magnitude
    // slow); three seconds of the batched list back-to-back bring them up before either arm is
    // timed, and the arms interleave so they see the same state
    {
        let pb = batch_list(&fb, 0, 32, 0, cd, vd, nv, nk);
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_secs_f64() < 3.0 {
            gpu.run_offsets(&pb);
        }
    }
    for n in [32usize, 64] {
        let pa = row_list(&fa, 0, n, cd, vd, nv, nk);
        unsafe { std::ptr::write(shared.nr_p, n as u32) };
        let pb = batch_list(&fb, 0, n, 0, cd, vd, nv, nk);
        gpu.run_offsets(&pa);
        gpu.run_offsets(&pb);
        let mut ta = Vec::new();
        let mut tb = Vec::new();
        for _ in 0..3 {
            let (mut ra, mut rb) = (Vec::new(), Vec::new());
            for _ in 0..2 {
                let t0 = std::time::Instant::now();
                for _ in 0..7 {
                    gpu.run_offsets(&pa);
                }
                ra.push(t0.elapsed().as_secs_f64() / 7.0);
                let t1 = std::time::Instant::now();
                for _ in 0..7 {
                    gpu.run_offsets(&pb);
                }
                rb.push(t1.elapsed().as_secs_f64() / 7.0);
            }
            ta.push(mean(&ra));
            tb.push(mean(&rb));
        }
        // the hybrid the numbers pick: the five token-parallel kernels batched, the rule per row
        let mut ph: Vec<DispatchOffset<'static>> = Vec::new();
        for d in pb.iter().take(4) {
            ph.push(DispatchOffset {
                pipe: d.pipe,
                dset: d.dset,
                groups: d.groups,
                offsets: d.offsets,
            });
        }
        for d in pa.iter().skip(4).step_by(6) {
            ph.push(DispatchOffset {
                pipe: d.pipe,
                dset: d.dset,
                groups: d.groups,
                offsets: d.offsets,
            });
        }
        let d5 = &pb[5];
        ph.push(DispatchOffset {
            pipe: d5.pipe,
            dset: d5.dset,
            groups: d5.groups,
            offsets: d5.offsets,
        });
        gpu.run_offsets(&ph);
        let mut th = Vec::new();
        for _ in 0..3 {
            let (mut ra, mut rh) = (Vec::new(), Vec::new());
            for _ in 0..2 {
                let t0 = std::time::Instant::now();
                for _ in 0..7 {
                    gpu.run_offsets(&pa);
                }
                ra.push(t0.elapsed().as_secs_f64() / 7.0);
                let t1 = std::time::Instant::now();
                for _ in 0..7 {
                    gpu.run_offsets(&ph);
                }
                rh.push(t1.elapsed().as_secs_f64() / 7.0);
            }
            th.push(mean(&rh));
        }
        println!(
            "ROW gdn tail n={n:2}: per-row {} dispatches {:.1} us (spread {:.1}%), batched 6 dispatches {:.1} us (spread {:.1}%), ratio {:.2}x; hybrid (five batched + the rule per row, {} dispatches) {:.1} us (spread {:.1}%), ratio {:.2}x; the rule's one dispatch walks {n} tokens in order (the sequential boundary)",
            6 * n,
            mean(&ta) * 1e6,
            100.0 * spread(&ta) / mean(&ta),
            mean(&tb) * 1e6,
            100.0 * spread(&tb) / mean(&tb),
            mean(&ta) / mean(&tb),
            ph.len(),
            mean(&th) * 1e6,
            100.0 * spread(&th) / mean(&th),
            mean(&ta) / mean(&th)
        );
    }
    // each batched kernel alone, 7 runs: where the time sits
    let names = ["conv", "l2q", "l2k", "gk", "rule", "gn"];
    let pb = batch_list(&fb, 0, 32, 0, cd, vd, nv, nk);
    for (i, d) in pb.iter().enumerate() {
        let one = [DispatchOffset {
            pipe: d.pipe,
            dset: d.dset,
            groups: d.groups,
            offsets: d.offsets,
        }];
        gpu.run_offsets(&one);
        let t0 = std::time::Instant::now();
        for _ in 0..7 {
            gpu.run_offsets(&one);
        }
        println!(
            "  batched kernel {:4} n=32: {:.1} us a dispatch",
            names[i],
            t0.elapsed().as_secs_f64() / 7.0 * 1e6
        );
    }
    // the input's effect: the same per-row dispatches over uniform random rows (denormals and
    // the like are a device pathology the real rows may carry)
    {
        let mut rng = cap::Rng(0x0720_5555);
        let syn = TailInput {
            vd,
            nv,
            qkv: (0..inp.qkv.len()).map(|_| rng.unit()).collect(),
            z: (0..inp.z.len()).map(|_| rng.unit()).collect(),
            beta: (0..inp.beta.len()).map(|_| rng.unit()).collect(),
            alpha: (0..inp.alpha.len()).map(|_| rng.unit()).collect(),
        };
        let bs = Bufs::new(gpu, &syn, false, &zeros_state, &zeros_conv, false);
        let fs = form(gpu, &bs, c, &shared, false);
        let pa = row_list(&fs, 0, 32, cd, vd, nv, nk);
        for (i, name) in names.iter().enumerate() {
            if *name != "conv" && *name != "rule" {
                continue;
            }
            let mut one: Vec<DispatchOffset> = Vec::new();
            for d in pa.iter().skip(i).step_by(6) {
                one.push(DispatchOffset {
                    pipe: d.pipe,
                    dset: d.dset,
                    groups: d.groups,
                    offsets: d.offsets,
                });
            }
            gpu.run_offsets(&one);
            let t0 = std::time::Instant::now();
            for _ in 0..7 {
                gpu.run_offsets(&one);
            }
            println!(
                "  per-row kernel {:4} n=32 over UNIFORM rows: {:.1} us each",
                name,
                t0.elapsed().as_secs_f64() / 7.0 * 1e6 / one.len() as f64
            );
        }
        let denorm = inp
            .qkv
            .iter()
            .filter(|&&v| v != 0.0 && v.abs() < 1e-38)
            .count();
        let nan = inp.qkv.iter().filter(|v| v.is_nan()).count();
        let mx = inp.qkv.iter().fold(0f32, |a, &v| a.max(v.abs()));
        println!(
            "  the real rows: max |qkv| {mx:e}, {denorm} denormal and {nan} NaN of {} values",
            inp.qkv.len()
        );
    }
    let pa = row_list(&fa, 0, 32, cd, vd, nv, nk);
    for (i, name) in names.iter().enumerate() {
        let mut one: Vec<DispatchOffset> = Vec::new();
        for d in pa.iter().skip(i).step_by(6) {
            one.push(DispatchOffset {
                pipe: d.pipe,
                dset: d.dset,
                groups: d.groups,
                offsets: d.offsets,
            });
        }
        gpu.run_offsets(&one);
        let t0 = std::time::Instant::now();
        for _ in 0..7 {
            gpu.run_offsets(&one);
        }
        let us = t0.elapsed().as_secs_f64() / 7.0 * 1e6;
        println!(
            "  per-row kernel {:4} n=32: {:.1} us for {} dispatches ({:.1} us each)",
            name,
            us,
            one.len(),
            us / one.len() as f64
        );
    }
}

#[test]
#[ignore = "needs a Vulkan device and the Bonsai artifact with the item 720 capture; run through tools/gpu-correctness-gate.sh"]
fn the_batched_gdn_tail_is_the_per_row_tail_bit_for_bit() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: no Vulkan device: {e}");
            return;
        }
    };
    println!("device: {}", gpu.device_name());
    let Some(cap) = Capture::load() else {
        println!("SKIP: ITEM720_CAPTURE not staged");
        return;
    };
    let Some(gguf) = bonsai() else {
        println!("SKIP: PQ2_BONSAI not staged");
        return;
    };
    run(&gpu, &gguf, &cap);
}
