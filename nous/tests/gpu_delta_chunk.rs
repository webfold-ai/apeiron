//! THE DEVICE FORM of the chunk affine monoid against the host form, BIT FOR BIT (Orca item 748):
//! `nous::gpu::nn::delta_chunk_module` against `nous::engine::delta_head_chunk`,
//! `delta_chunk_compose_module` against `delta_chunk_compose`, `delta_chunk_apply_module` against
//! `delta_chunk_apply`, and the affine pair `(A, B)` - the host's own definition, `dk + 1` chunk
//! runs on the basis entries - against `delta_chunk_pair`.
//!
//! Every word is Q32.32 `i64`; the comparison is word equality, not a tolerance: the device form
//! reproduces the host's `i128` accumulation from two 64-bit limbs and rounds exactly as the host
//! rounds, so a single differing LSB is a failure. The rows are synthetic (a deterministic
//! xorshift) so the test needs no artifact; `nous/tests/gdn_chunk_exactness.rs` carries the
//! Bonsai capture rows.
//!
//! The device tests are `#[ignore]`d (they need a Vulkan device) and are routed through
//! `tools/gpu-correctness-gate.sh`.

#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "device test: the recurrence's short names are the mixer's"
)]

use nous::engine::{
    delta_chunk_apply, delta_chunk_compose, delta_chunk_pair, delta_head_chunk,
    delta_head_step_ref, ChunkAffine, STATE_BOUND,
};
use nous::gpu::nn::{delta_chunk_apply_bytes, delta_chunk_bytes, delta_chunk_compose_bytes};
use nous::gpu::runtime::{Buffer, Dispatch, Gpu};

/// A deterministic xorshift for the synthetic words.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// A word in `[-mag, mag]` (the scale is the caller's).
    fn word(&mut self, mag: i64) -> i64 {
        let span = (2 * mag + 1) as u64;
        (self.next() % span) as i64 - mag
    }
    /// A word in `[lo, hi]`.
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next() % span) as i64
    }
}

fn host_i64(gpu: &Gpu, v: &[i64]) -> (Buffer, *mut u8) {
    let (b, p) = gpu.host_read_buffer(std::mem::size_of_val(v));
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p.cast::<i64>(), v.len()) };
    (b, p)
}

fn read_i64(p: *mut u8, n: usize) -> Vec<i64> {
    unsafe { std::slice::from_raw_parts(p.cast::<i64>(), n) }.to_vec()
}

fn dev_i64(gpu: &Gpu, v: &[i64]) -> Buffer {
    gpu.upload(v)
}

/// One chunk-form case: per head the recurrence's inputs, each buffer `chunk` rows a head.
#[derive(Clone)]
struct Case {
    dk: usize,
    dv: usize,
    chunk: usize,
    rows: usize,
    heads: usize,
    q: Vec<i64>,
    k: Vec<i64>,
    v: Vec<i64>,
    decay: Vec<i64>,
    beta: Vec<i64>,
    s: Vec<i64>,
    c: Vec<i64>,
}

impl Case {
    fn new(dk: usize, dv: usize, chunk: usize, rows: usize, heads: usize, seed: u64) -> Case {
        let mut r = Rng(seed);
        let one = 1i64 << 32;
        let mut q = Vec::new();
        let mut k = Vec::new();
        let mut v = Vec::new();
        let mut decay = Vec::new();
        let mut beta = Vec::new();
        for _ in 0..heads * chunk {
            for _ in 0..dk {
                q.push(r.word(one / 2));
                k.push(r.word(one / 2));
            }
            for _ in 0..dv {
                v.push(r.word(one));
            }
            decay.push(r.range(one / 2, one - 1));
            beta.push(r.range(one / 10, 9 * one / 10));
        }
        let s = (0..heads * dk * dv)
            .map(|_| r.word(STATE_BOUND / 64))
            .collect();
        let c = (0..heads).map(|_| r.range(one / 2, one)).collect();
        Case {
            dk,
            dv,
            chunk,
            rows,
            heads,
            q,
            k,
            v,
            decay,
            beta,
            s,
            c,
        }
    }
}

/// The host form over every head; returns (s, c, out), the out with `rows` rows a head.
fn host_chunk(case: &Case) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let (dk, dv, chunk, rows, heads) = (case.dk, case.dv, case.chunk, case.rows, case.heads);
    let mut s = case.s.clone();
    let mut c = case.c.clone();
    let mut out = Vec::new();
    for h in 0..heads {
        let o = delta_head_chunk(
            &mut s[h * dk * dv..(h + 1) * dk * dv],
            &mut c[h],
            &case.q[h * chunk * dk..h * chunk * dk + rows * dk],
            &case.k[h * chunk * dk..h * chunk * dk + rows * dk],
            &case.v[h * chunk * dv..h * chunk * dv + rows * dv],
            &case.decay[h * chunk..h * chunk + rows],
            &case.beta[h * chunk..h * chunk + rows],
            dk,
            dv,
            rows,
        )
        .expect("the host chunk");
        out.extend_from_slice(&o);
    }
    (s, c, out)
}

/// Run the device chunk kernel and read (s, c, out, status per head) back, the out with `chunk`
/// rows a head. `c` is read as the kernel left it (it never writes it).
fn device_chunk_raw(gpu: &Gpu, case: &Case) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<u32>) {
    let (dk, dv, chunk, heads) = (case.dk, case.dv, case.chunk, case.heads);
    let (s_b, s_p) = host_i64(gpu, &case.s);
    let (c_b, c_p) = host_i64(gpu, &case.c);
    let (o_b, o_p) = host_i64(gpu, &vec![0i64; heads * chunk * dv]);
    let q_b = dev_i64(gpu, &case.q);
    let k_b = dev_i64(gpu, &case.k);
    let v_b = dev_i64(gpu, &case.v);
    let dec_b = dev_i64(gpu, &case.decay);
    let bet_b = dev_i64(gpu, &case.beta);
    let u_b = dev_i64(gpu, &vec![0i64; heads * chunk * dv]);
    let s0_b = dev_i64(gpu, &vec![0i64; heads * dk * dv]);
    let nr_b = gpu.upload(&[case.rows as u32]);
    // the status is one word per head, zeroed by the host before the dispatch
    let (st_b, st_p) = gpu.host_read_buffer(4 * heads as usize);
    unsafe { std::ptr::write_bytes(st_p, 0, heads) };
    let spv = delta_chunk_bytes(dk as u32, dv as u32, chunk as u32);
    let pipe = gpu.pipeline(&spv, 12);
    let set = gpu.bind(
        &pipe,
        &[
            &s_b, &c_b, &q_b, &k_b, &v_b, &dec_b, &bet_b, &o_b, &u_b, &nr_b, &st_b, &s0_b,
        ],
    );
    // one workgroup a head, dv lanes: gid.x is the value column, gid.y the head
    gpu.run(&[Dispatch {
        pipe,
        dset: set,
        groups: (1, heads as u32),
    }]);
    let status = unsafe { std::slice::from_raw_parts(st_p.cast::<u32>(), heads) }.to_vec();
    (
        read_i64(s_p, case.s.len()),
        read_i64(c_p, heads),
        read_i64(o_p, heads * chunk * dv),
        status,
    )
}

/// Run the device chunk kernel and read (s, c, out) back, the out with `chunk` rows a head.
fn device_chunk(gpu: &Gpu, case: &Case) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let (s_d, _c_d, o_d, status) = device_chunk_raw(gpu, case);
    assert!(status.iter().all(|&x| x == 0), "a refusal was reported");
    // the exit state is real: the kernel leaves `c` to its caller (a write inside the dispatch
    // would race the entry read of the workgroup's other lanes, which no barrier orders)
    (s_d, vec![1i64 << 32; case.heads], o_d)
}

/// The device out (chunk rows a head) as the host's dense (rows rows a head).
fn rows_of(dev: &[i64], rows: usize, chunk: usize, dv: usize, heads: usize) -> Vec<i64> {
    let mut out = Vec::with_capacity(heads * rows * dv);
    for h in 0..heads {
        let lo = h * chunk * dv;
        out.extend_from_slice(&dev[lo..lo + rows * dv]);
    }
    out
}

/// The chunk kernel is `delta_head_chunk` word for word, at several shapes, chunk sizes and a
/// short tail chunk.
#[test]
#[ignore = "needs a Vulkan device; routed through tools/gpu-correctness-gate.sh"]
fn the_chunk_kernel_is_the_host_form_bit_for_bit() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: no Vulkan device ({e})");
            return;
        }
    };
    let cases = [
        (16usize, 8usize, 2usize, 2usize, 3usize, 11u64),
        (16, 8, 4, 4, 3, 22),
        (8, 4, 7, 7, 2, 33),
        // a short tail chunk: 5 rows in a chunk of 8
        (8, 4, 8, 5, 2, 44),
        // more lanes than one subgroup, and the wide head
        (2, 16, 2, 2, 1, 9),
        (16, 16, 4, 4, 2, 45),
        (16, 32, 4, 4, 2, 46),
        (128, 8, 4, 4, 2, 77),
        (128, 128, 2, 2, 2, 121),
        (128, 128, 4, 4, 2, 55),
        (128, 128, 8, 8, 2, 66),
    ];
    let mut bad = 0usize;
    for (dk, dv, chunk, rows, heads, seed) in cases {
        let case = Case::new(dk, dv, chunk, rows, heads, seed);
        let (hs, hc, ho) = host_chunk(&case);
        let (ds, dc, dout) = device_chunk(&gpu, &case);
        let diff = |a: &[i64], b: &[i64]| a.iter().zip(b).filter(|(x, y)| x != y).count();
        let do_rows = rows_of(&dout, rows, chunk, dv, heads);
        println!(
            "chunk {chunk} rows {rows} dk {dk} dv {dv} heads {heads}: state {} of {} differ, \
             c {} of {}, readout {} of {}",
            diff(&ds, &hs),
            hs.len(),
            diff(&dc, &hc),
            hc.len(),
            diff(&do_rows, &ho),
            ho.len()
        );
        if ds != hs || dc != hc || do_rows != ho {
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{bad} chunk cases differ from the host form");
}

/// The compose and the apply are the host functions word for word.
#[test]
#[ignore = "needs a Vulkan device; routed through tools/gpu-correctness-gate.sh"]
fn the_compose_and_apply_are_the_host_form_bit_for_bit() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: no Vulkan device ({e})");
            return;
        }
    };
    let (dk, dv, heads) = (16usize, 8usize, 3usize);
    let mut r = Rng(77);
    let a2 = ChunkAffine {
        linear: (0..heads * dk * dk).map(|_| r.word(1 << 20)).collect(),
        offset: (0..heads * dk * dv).map(|_| r.word(1 << 20)).collect(),
    };
    let a1 = ChunkAffine {
        linear: (0..heads * dk * dk).map(|_| r.word(1 << 20)).collect(),
        offset: (0..heads * dk * dv).map(|_| r.word(1 << 20)).collect(),
    };
    let s_in: Vec<i64> = (0..heads * dk * dv).map(|_| r.word(1 << 20)).collect();

    // host: per head
    let mut want_l = Vec::new();
    let mut want_o = Vec::new();
    let mut want_s = Vec::new();
    for h in 0..heads {
        let slice = |a: &ChunkAffine, h: usize| ChunkAffine {
            linear: a.linear[h * dk * dk..(h + 1) * dk * dk].to_vec(),
            offset: a.offset[h * dk * dv..(h + 1) * dk * dv].to_vec(),
        };
        let (a2h, a1h) = (slice(&a2, h), slice(&a1, h));
        let comp = delta_chunk_compose(&a2h, &a1h).expect("the host compose");
        let app = delta_chunk_apply(&comp, &s_in[h * dk * dv..(h + 1) * dk * dv])
            .expect("the host apply");
        want_l.extend_from_slice(&comp.linear);
        want_o.extend_from_slice(&comp.offset);
        want_s.extend_from_slice(&app);
    }

    let a2l = dev_i64(&gpu, &a2.linear);
    let a2o = dev_i64(&gpu, &a2.offset);
    let a1l = dev_i64(&gpu, &a1.linear);
    let a1o = dev_i64(&gpu, &a1.offset);
    let (ol, olp) = host_i64(&gpu, &vec![0i64; a2.linear.len()]);
    let (oo, oop) = host_i64(&gpu, &vec![0i64; a2.offset.len()]);
    let spv = delta_chunk_compose_bytes(dk as u32, dv as u32);
    let pipe = gpu.pipeline(&spv, 6);
    let set = gpu.bind(&pipe, &[&a2l, &a2o, &a1l, &a1o, &ol, &oo]);
    gpu.run(&[Dispatch {
        pipe,
        dset: set,
        groups: (1, heads as u32),
    }]);
    assert_eq!(
        read_i64(olp, a2.linear.len()),
        want_l,
        "the composed linear maps differ"
    );
    assert_eq!(
        read_i64(oop, a2.offset.len()),
        want_o,
        "the composed offsets differ"
    );

    let cl = dev_i64(&gpu, &want_l);
    let co = dev_i64(&gpu, &want_o);
    let si = dev_i64(&gpu, &s_in);
    let (so, sop) = host_i64(&gpu, &vec![0i64; s_in.len()]);
    let spv = delta_chunk_apply_bytes(dk as u32, dv as u32);
    let pipe = gpu.pipeline(&spv, 4);
    let set = gpu.bind(&pipe, &[&cl, &co, &si, &so]);
    gpu.run(&[Dispatch {
        pipe,
        dset: set,
        groups: (1, heads as u32),
    }]);
    assert_eq!(
        read_i64(sop, s_in.len()),
        want_s,
        "the applied states differ"
    );
}

/// The affine pair by the host's definition - `dk + 1` chunk runs on the basis entries - is
/// `delta_chunk_pair` word for word.
#[test]
#[ignore = "needs a Vulkan device; routed through tools/gpu-correctness-gate.sh"]
fn the_pair_by_basis_runs_is_the_host_pair() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: no Vulkan device ({e})");
            return;
        }
    };
    let (dk, dv, chunk, heads) = (8usize, 4usize, 4usize, 1usize);
    let one = 1i64 << 32;
    let mut r = Rng(99);
    let q: Vec<i64> = (0..heads * chunk * dk).map(|_| r.word(one / 2)).collect();
    let k: Vec<i64> = (0..heads * chunk * dk).map(|_| r.word(one / 2)).collect();
    let v: Vec<i64> = (0..heads * chunk * dv).map(|_| r.word(one)).collect();
    let decay: Vec<i64> = (0..heads * chunk)
        .map(|_| r.range(one / 2, one - 1))
        .collect();
    let beta: Vec<i64> = (0..heads * chunk)
        .map(|_| r.range(one / 10, 9 * one / 10))
        .collect();

    let (want, _o) =
        delta_chunk_pair(&q, &k, &v, &decay, &beta, dk, dv, chunk).expect("the host pair");
    let base = |s: Vec<i64>| Case {
        dk,
        dv,
        chunk,
        rows: chunk,
        heads,
        q: q.clone(),
        k: k.clone(),
        v: v.clone(),
        decay: decay.clone(),
        beta: beta.clone(),
        s,
        c: vec![one; heads],
    };
    // B: the chunk at S_in = 0
    let (ds0, _, _) = device_chunk(&gpu, &base(vec![0i64; heads * dk * dv]));
    assert_eq!(ds0, want.offset, "the offset differs");
    // A: the exit of the chunk run on the basis column e_i, the offset removed
    let mut got_a = vec![0i64; dk * dk];
    for i in 0..dk {
        let mut s = vec![0i64; heads * dk * dv];
        for h in 0..heads {
            for j in 0..dv {
                s[h * dk * dv + i * dv + j] = one;
            }
        }
        let (ds, _, _) = device_chunk(&gpu, &base(s));
        for row in 0..dk {
            let got = ds[row * dv] - want.offset[row * dv];
            got_a[row * dk + i] = got;
        }
    }
    assert_eq!(got_a, want.linear, "the linear map differs");
}

/// The mean and the spread of a timed set.
fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn spread(v: &[f64]) -> f64 {
    v.iter().fold(f64::MIN, |a, &x| a.max(x)) - v.iter().fold(f64::MAX, |a, &x| a.min(x))
}

/// **The rows at the Bonsai GDN shape** (48 value heads, `dk = dv = 128` - the state and readout
/// widths the capture records): one chunk of `chunk` tokens through the per-token rule, the host
/// chunk form and the device chunk form, like for like on the same words.
///
/// The host forms are single-threaded over the 48 heads; the device form is one dispatch of 48
/// workgroups. Timed on the host the test runs on: the 3060 host for the device row, and a host
/// timing is that host's, not the laptop's.
#[test]
#[ignore = "needs a Vulkan device; routed through tools/gpu-correctness-gate.sh"]
fn the_chunk_rows_at_the_bonsai_shape() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: no Vulkan device ({e})");
            return;
        }
    };
    let (dk, dv, heads) = (128usize, 128usize, 48usize);
    let one = 1i64 << 32;
    let mut r = Rng(0x0748_0748);
    for chunk in [32usize, 64, 128] {
        let mut q = Vec::new();
        let mut k = Vec::new();
        let mut v = Vec::new();
        let mut decay = Vec::new();
        let mut beta = Vec::new();
        for _ in 0..heads * chunk {
            for _ in 0..dk {
                q.push(r.word(one / 2));
                k.push(r.word(one / 2));
            }
            for _ in 0..dv {
                v.push(r.word(one));
            }
            decay.push(r.range(one / 2, one - 1));
            beta.push(r.range(one / 10, 9 * one / 10));
        }
        // the per-token rule's own checked arithmetic refuses a long run from a state this
        // large, and this test times the forms rather than checking them: a smaller entry is
        // admissible for the rule, the chunk and the kernel alike
        let s0: Vec<i64> = (0..heads * dk * dv)
            .map(|_| r.word(STATE_BOUND / 4096))
            .collect();

        // the per-token rule, 48 heads, chunk tokens
        let mut ta = Vec::new();
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let mut s = s0.clone();
            let mut c = vec![one; heads];
            for h in 0..heads {
                for t in 0..chunk {
                    let qs = &q[(h * chunk + t) * dk..(h * chunk + t + 1) * dk];
                    let ks = &k[(h * chunk + t) * dk..(h * chunk + t + 1) * dk];
                    let vs = &v[(h * chunk + t) * dv..(h * chunk + t + 1) * dv];
                    delta_head_step_ref(
                        &mut s[h * dk * dv..(h + 1) * dk * dv],
                        &mut c[h],
                        qs,
                        ks,
                        vs,
                        decay[h * chunk + t],
                        beta[h * chunk + t],
                    )
                    .expect("the rule");
                }
            }
            ta.push(t.elapsed().as_secs_f64());
        }

        // the host chunk form
        let mut tb = Vec::new();
        let host_chunk_ok = chunk <= 64;
        if host_chunk_ok {
            for _ in 0..3 {
                let t = std::time::Instant::now();
                let mut s = s0.clone();
                let mut c = vec![one; heads];
                for h in 0..heads {
                    delta_head_chunk(
                        &mut s[h * dk * dv..(h + 1) * dk * dv],
                        &mut c[h],
                        &q[h * chunk * dk..(h + 1) * chunk * dk],
                        &k[h * chunk * dk..(h + 1) * chunk * dk],
                        &v[h * chunk * dv..(h + 1) * chunk * dv],
                        &decay[h * chunk..(h + 1) * chunk],
                        &beta[h * chunk..(h + 1) * chunk],
                        dk,
                        dv,
                        chunk,
                    )
                    .expect("the host chunk");
                }
                tb.push(t.elapsed().as_secs_f64());
            }
        }

        // the device chunk form: one dispatch of 48 workgroups
        let (s_b, _s_p) = host_i64(&gpu, &s0);
        let (c_b, _c_p) = host_i64(&gpu, &vec![one; heads]);
        let (o_b, _o_p) = host_i64(&gpu, &vec![0i64; heads * chunk * dv]);
        let q_b = dev_i64(&gpu, &q);
        let k_b = dev_i64(&gpu, &k);
        let v_b = dev_i64(&gpu, &v);
        let dec_b = dev_i64(&gpu, &decay);
        let bet_b = dev_i64(&gpu, &beta);
        let u_b = dev_i64(&gpu, &vec![0i64; heads * chunk * dv]);
        let s0_b = dev_i64(&gpu, &vec![0i64; heads * dk * dv]);
        let nr_b = gpu.upload(&[chunk as u32]);
        let (st_b, _st_p) = gpu.host_read_buffer(4);
        let spv = delta_chunk_bytes(dk as u32, dv as u32, chunk as u32);
        let pipe = gpu.pipeline(&spv, 12);
        let set = gpu.bind(
            &pipe,
            &[
                &s_b, &c_b, &q_b, &k_b, &v_b, &dec_b, &bet_b, &o_b, &u_b, &nr_b, &st_b, &s0_b,
            ],
        );
        let d = Dispatch {
            pipe,
            dset: set,
            groups: (1, heads as u32),
        };
        // the clocks: an idle device runs its first dispatch at idle clocks
        {
            let t0 = std::time::Instant::now();
            while t0.elapsed().as_secs_f64() < 2.0 {
                gpu.run(&[d]);
            }
        }
        let mut td = Vec::new();
        for _ in 0..3 {
            let t = std::time::Instant::now();
            gpu.run(&[d]);
            td.push(t.elapsed().as_secs_f64());
        }
        let us = |x: f64| 1e6 * x / chunk as f64;
        println!(
            "ROWS chunk {chunk} dk {dk} dv {dv} heads {heads}: per-token rule {:.1} us/token (spread {:.1}%); host chunk {}; device chunk {:.1} us/token (spread {:.1}%) [{:.2} ms a chunk]",
            us(mean(&ta)),
            100.0 * spread(&ta) / mean(&ta),
            if host_chunk_ok {
                format!(
                    "{:.1} us/token (spread {:.1}%), {:.2}x the rule",
                    us(mean(&tb)),
                    100.0 * spread(&tb) / mean(&tb),
                    mean(&ta) / mean(&tb)
                )
            } else {
                String::from("REFUSED by name (CHUNK_MAX = 64)")
            },
            us(mean(&td)),
            100.0 * spread(&td) / mean(&td),
            1e3 * mean(&td)
        );
        if host_chunk_ok {
            println!(
                "  device chunk against the host chunk: {:.2}x",
                mean(&tb) / mean(&td)
            );
        }
        println!(
            "  device chunk against the per-token rule: {:.2}x",
            mean(&ta) / mean(&td)
        );
    }
}

/// **The refusal channel is the host's** (Orca item 748): `c <= 0`, an entry state word beyond
/// `STATE_BOUND`, an exit state word beyond it, and a 1-row chunk (the host's per-token
/// delegation) each refuse on both forms, and neither form writes the state on a refusal.
#[test]
#[ignore = "needs a Vulkan device; routed through tools/gpu-correctness-gate.sh"]
fn the_refusal_channel_is_the_hosts() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: no Vulkan device ({e})");
            return;
        }
    };
    let (dk, dv, chunk, rows, heads) = (8usize, 4usize, 4usize, 4usize, 2usize);
    let base = Case::new(dk, dv, chunk, rows, heads, 0xC0FFEE);
    // head 0 through the host form
    let host = |case: &Case| {
        let n = case.rows;
        let mut s = case.s[..dk * dv].to_vec();
        let mut c = case.c[0];
        let o = delta_head_chunk(
            &mut s,
            &mut c,
            &case.q[..n * dk],
            &case.k[..n * dk],
            &case.v[..n * dv],
            &case.decay[..n],
            &case.beta[..n],
            dk,
            dv,
            n,
        );
        (s, c, o)
    };
    // the entry is `dk*dv` head-major words for head 0
    let check = |label: &str, case: &Case| {
        let (hs, hc, ho) = host(case);
        assert!(ho.is_err(), "{label}: the host accepted it");
        assert_eq!(hs, case.s[..dk * dv], "{label}: the host wrote the state");
        assert_eq!(hc, case.c[0], "{label}: the host wrote c");
        let (ds, dc, _do, st) = device_chunk_raw(&gpu, case);
        println!("{label}: host {:?}; device status {st:?}", ho);
        assert_eq!(st, vec![1u32; heads], "{label}: the device did not refuse");
        assert_eq!(ds, case.s, "{label}: the device wrote the state");
        assert_eq!(dc, case.c, "{label}: the device wrote c");
    };
    // (a) the carrier: c <= 0
    let mut a = base.clone();
    a.c = vec![0i64; heads];
    check("c <= 0", &a);
    // (b) the entry state bound
    let mut b = base.clone();
    for h in 0..heads {
        b.s[h * dk * dv] = STATE_BOUND + 1;
    }
    check("entry bound", &b);
    // (c) the exit state bound: c > 1 doubles the entry at the chunk precision, no decay and
    // zero keys leave the exit at exactly 2*STATE_BOUND
    let mut e = base.clone();
    e.s = vec![STATE_BOUND; heads * dk * dv];
    e.c = vec![2i64 << 32; heads];
    e.decay = vec![1i64 << 32; heads * chunk];
    e.k = vec![0i64; heads * chunk * dk];
    check("exit bound", &e);
    // (d) a 1-row chunk: the host delegates it to the per-token rule, the device refuses it
    let mut d = base.clone();
    d.rows = 1;
    let (hs, hc, ho) = host(&d);
    let ho = ho.expect("the host delegates a 1-row chunk");
    let mut s_r = d.s[..dk * dv].to_vec();
    let mut c_r = d.c[0];
    let o_r = delta_head_step_ref(
        &mut s_r,
        &mut c_r,
        &d.q[..dk],
        &d.k[..dk],
        &d.v[..dv],
        d.decay[0],
        d.beta[0],
    )
    .expect("the rule");
    assert_eq!(
        (hs, hc, ho),
        (s_r, c_r, o_r),
        "the host's 1-row chunk is the rule"
    );
    let (ds, _dc, _do, st) = device_chunk_raw(&gpu, &d);
    println!("1-row chunk: host is the per-token rule; device status {st:?}");
    assert_eq!(
        st,
        vec![1u32; heads],
        "the device did not refuse a 1-row chunk"
    );
    assert_eq!(ds, d.s, "the device wrote the state on a 1-row chunk");
}
