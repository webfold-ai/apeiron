//! THE WHOLE-FILE FACT against BOTH served tables (Orca item 726): the GSQ-RCO shard's directory by
//! ggml type (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`, sha256 `d7d93422…`, 911 tensors,
//! 14 types) read against the two tables that decide "served as stored" in apeiron at this head:
//!
//! - **the chart_native table** the chain's `REFUSED_AS_STORED` derivation probes
//!   (`serving/peregrine` `qwen4_load_tests::refused_as_stored_is_derived_from_the_basis`: the
//!   type-id probes of `row_dot_native`, the exact face, and `row_dot_fast`, the bounded-error face
//!   the chain's native row dot calls): `Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`;
//! - **the DP4A pack table** the GPU decode chain's `pack_group` reads (`Carrier::lattice_of_ggml_type`
//!   and the affine `Q4_K` / `Q5_0` / `Q6_K` branches; `format::quant::block_geom` the geometry):
//!   the IQ4 and IQ lattice types and `Q4_K` / `Q6_K` — NOT `Q5_K`, which `pack_group` refuses
//!   (`block_geom(13)` is `None`: "unknown type"), so the GPU decode chain does not serve it as
//!   stored at this head.
//!
//! For every type the test prints: the tensors, blocks and stored bytes; the two chart_native
//! probes; the lattice carrier and the block geometry; and what `pack_group` does with the type's
//! first tensor at the shard's own `k` (the carrier it returns, the f32 weights it expanded — the
//! re-chart path — or its refusal). The served set is the union of the stored-float faces
//! (`F32`/`F16`/`BF16`, read as stored on the chain's float row faces), the chart_native faces and
//! the DP4A as-stored branches; the test names every type outside it and pins that `Q5_K` is not
//! one of them, in both chart_native faces and in neither DP4A form.
//!
//! Run: `GSQ_IQ_GGUF=<shard> cargo test --release -p nous --features gpu,expand-count --test
//! q5_k_whole_file_fact -- --include-ignored --nocapture` (SKIPs without the shard).
#![cfg(feature = "gpu")]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "the directory is the artifact: the printed table is the fact"
)]

use nous::engine::chart_native::{
    row_dot_fast, row_dot_native, ActPlan, ChartNativeError, GGML_TYPE_Q5_K,
};
use nous::format::gguf::Gguf;
use nous::format::quant::{block_geom, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32};
use nous::gpu::decode::state::{pack_group, LayerCfg};
use nous::gpu::simt::Carrier;

fn layer_cfg() -> LayerCfg {
    LayerCfg {
        hidden: 2048,
        dff: 512,
        nh: 16,
        nkv: 2,
        hd: 256,
        tmax: 16,
        eps: 1e-6,
        theta: 1e7,
        rope_dims: 64,
        carrier: Carrier::Q4,
        lm: Carrier::Q8,
    }
}

/// The chain's derivation probe: `true` when the entry knows the family (anything but
/// `UnsupportedType`).
fn chart_native_serves(t: u32, exact: bool) -> bool {
    let empty = ActPlan {
        codes: vec![],
        act_scales: vec![],
        xsums: vec![],
    };
    let r = if exact {
        row_dot_native(t, &[], 0, &[], &[], &[], false).map(|_| ())
    } else {
        row_dot_fast(t, &[], 0, &empty, false).map(|_| ())
    };
    !matches!(r, Err(ChartNativeError::UnsupportedType { .. }))
}

fn expansion_delta<T>(f: impl FnOnce() -> T) -> (T, u64) {
    #[cfg(feature = "expand-count")]
    let before = nous::format::expand_count::take();
    #[cfg(not(feature = "expand-count"))]
    let before = 0;
    let out = f();
    #[cfg(feature = "expand-count")]
    let delta = nous::format::expand_count::take();
    #[cfg(not(feature = "expand-count"))]
    let delta = 0;
    let _ = before;
    (out, delta)
}

/// The block geometry `(weights per block, bytes per block)` of the types the shard carries:
/// `format::quant::block_geom` where it has one, and for the four it lacks at this head the
/// values of `ggml-common.h` at `af6528e` (`block_q5_K` 2 + 2 + 12 + 32 + 128; `block_iq3_xxs`
/// 2 + 96; `block_iq3_s` 2 + 64 + 8 + 32 + 4; `block_iq1_m` 32 + 16 + 8).
fn geom_of(t: u32) -> (usize, usize) {
    block_geom(t).unwrap_or_else(|| match t {
        13 => (256, 176),
        18 => (256, 98),
        21 => (256, 110),
        29 => (256, 56),
        _ => unreachable!("every packed type of the shard has a geometry"),
    })
}

#[test]
#[ignore = "reads the GSQ-RCO shard: run with --ignored and GSQ_IQ_GGUF"]
fn the_directory_by_type_against_both_served_tables() {
    let Ok(shard) = std::env::var("GSQ_IQ_GGUF") else {
        println!("SKIP: GSQ_IQ_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&shard).expect("gguf open");
    let cfg = layer_cfg();
    let mut types: Vec<u32> = Vec::new();
    for t in &gguf.header.tensors {
        if !types.contains(&t.ggml_type) {
            types.push(t.ggml_type);
        }
    }
    types.sort_unstable();
    assert_eq!(gguf.header.tensors.len(), 911, "the shard's tensors");
    assert_eq!(types.len(), 14, "the shard's types");
    let mut unserved: Vec<String> = Vec::new();
    let mut recharted: Vec<String> = Vec::new();
    let mut q5 = None;
    println!(
        "{:<8} {:>7} {:>11} {:>13}  {:<9} {:<9}  {:<10} {:<14} {}",
        "type",
        "tensors",
        "blocks",
        "bytes",
        "native",
        "fast",
        "lattice",
        "block_geom",
        "pack_group(first tensor, k = dims[0], Q4 head)"
    );
    for &t in &types {
        let of_type: Vec<_> = gguf
            .header
            .tensors
            .iter()
            .filter(|d| d.ggml_type == t)
            .collect();
        let mut blocks = 0u64;
        let mut bytes = 0u64;
        let mut first: Option<(String, usize)> = None;
        for d in &of_type {
            let nel: u64 = d.dims.iter().product();
            if matches!(t, GGML_TYPE_F32 | GGML_TYPE_F16 | GGML_TYPE_BF16) {
                bytes += if t == GGML_TYPE_F32 { nel * 4 } else { nel * 2 };
            } else {
                let (qk, bb) = geom_of(t);
                assert_eq!(
                    nel % qk as u64,
                    0,
                    "{}: whole blocks",
                    String::from_utf8_lossy(&d.name)
                );
                blocks += nel / qk as u64;
                bytes += nel / qk as u64 * bb as u64;
            }
            if first.is_none() && d.dims.len() >= 2 {
                first = Some((
                    String::from_utf8_lossy(&d.name).into_owned(),
                    d.dims[0] as usize,
                ));
            }
        }
        let exact = chart_native_serves(t, true);
        let fast = chart_native_serves(t, false);
        let lattice = Carrier::lattice_of_ggml_type(t);
        let geom = block_geom(t);
        let is_float = matches!(t, GGML_TYPE_F32 | GGML_TYPE_F16 | GGML_TYPE_BF16);
        let mut dp4a = String::from("float row faces");
        let mut as_stored_dp4a = false;
        if !is_float {
            let (name, k) = first.clone().expect("a matrix tensor of the type");
            let (res, expanded) =
                expansion_delta(|| pack_group(&gguf, &[name.clone()], k, &cfg, true, true));
            match res {
                Ok((_, carrier)) => {
                    if expanded == 0 {
                        dp4a = format!("as stored: {}", carrier.name());
                        as_stored_dp4a = true;
                    } else {
                        dp4a = format!(
                            "RE-CHARTED to {} ({} f32 weights expanded)",
                            carrier.name(),
                            expanded
                        );
                        recharted.push(format!("{} ({})", ggml_type_name_or(t), expanded));
                    }
                }
                Err(e) => dp4a = format!("REFUSED: {}", e.lines().next().unwrap_or("")),
            }
        }
        let name = ggml_type_name_or(t).to_string();
        println!(
            "{:<8} {:>7} {:>11} {:>13}  {:<9} {:<9}  {:<10} {:<14} {}",
            name,
            of_type.len(),
            blocks,
            bytes,
            if exact { "exact" } else { "-" },
            if fast { "fast" } else { "-" },
            lattice.map(|c| c.name().to_string()).unwrap_or_default(),
            geom.map_or_else(
                || {
                    let (q, b) = geom_of(t);
                    format!("{q}/{b}*")
                },
                |(q, b)| format!("{q}/{b}"),
            ),
            dp4a
        );
        let served = is_float || exact || fast || as_stored_dp4a;
        if !served {
            unserved.push(name.clone());
        }
        if t == GGML_TYPE_Q5_K {
            q5 = Some((of_type.len(), blocks, bytes, exact, fast));
        }
    }
    println!(
        "block_geom with a * is ggml-common.h's: format::quant::block_geom does not carry the type at this head"
    );
    println!(
        "served as stored by neither table at this head: {}",
        if unserved.is_empty() {
            "none".to_string()
        } else {
            unserved.join(", ")
        }
    );
    println!(
        "re-charted through f32 by the DP4A loader (the expansion path, not as stored): {}",
        if recharted.is_empty() {
            "none".to_string()
        } else {
            recharted.join(", ")
        }
    );
    let (n, blocks, bytes, exact, fast) = q5.expect("the shard carries Q5_K");
    assert_eq!((n, blocks, bytes), (24, 3_264_512, 574_554_112));
    assert!(exact && fast, "Q5_K is served by both chart_native faces");
    assert!(
        !unserved.iter().any(|s| s == "Q5_K"),
        "Q5_K is served as stored: {unserved:?}"
    );
}

/// The ggml names of the types the shard carries (`ggml.h` at `af6528e`; `format::quant`'s table
/// does not carry `Q5_K` or the IQ3/IQ1_M ids at this head).
fn ggml_type_name_or(t: u32) -> &'static str {
    match t {
        GGML_TYPE_F32 => "F32",
        GGML_TYPE_F16 => "F16",
        GGML_TYPE_BF16 => "BF16",
        8 => "Q8_0",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        29 => "IQ1_M",
        _ => "UNKNOWN",
    }
}
