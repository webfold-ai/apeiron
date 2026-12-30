//! THE WHOLE-FILE FACT on the DP4A table (Orca item 728, the item 724 / 726 statement completed for
//! `Q5_K`): the directory of `$Q5_K_GGUF` (either chain file: the UD-Q4_K_M shard `d37d1909…` or
//! the GSQ-RCO shard `d7d93422…`) by ggml type, against BOTH served tables and what `pack_group`
//! does with each type's first tensor — the one-tensor group the chain loader forms.
//!
//! The two tables: the CPU face (`chart_native::row_dot_native` by type id, the table the chain's
//! `REFUSED_AS_STORED` derivation probes) and the DP4A pack table (`Carrier::lattice_of_ggml_type`
//! for the lattice types, `format::quant::block_geom` for the affine ones, and `pack_group`'s
//! verdict on the type's first tensor whose `k` is a whole super-block: the carrier it serves the
//! stored block at, or its refusal). A quantized type is SERVED AS STORED when either table serves
//! it without an `f32` expansion; a type `pack_group` re-charts through `f32` is served by the CPU
//! face only, and the row says so. The float row faces (`F32`, `BF16`, `F16`) are read as stored
//! by the chain's float row faces (an `f32` read of an `f32` tensor is its stored form), as in the
//! item 724 / 726 statement.
//!
//! At this head every type both chain files carry is served as stored: `Q5_K` by both tables (this
//! item's carrier on the DP4A side), `Q8_0` by the CPU face (its DP4A carrier is item 727's PR, a
//! sibling of this one; at this head `pack_group` still re-charts it, and the row says so).
//!
//! `Q5_K_GGUF=<gguf> cargo test --release -p nous --features gpu,expand-count --test
//! q5_k_whole_file_dp4a -- --ignored --nocapture`
#![cfg(all(feature = "gpu", feature = "expand-count"))]
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::allow_attributes_without_reason,
    missing_docs,
    reason = "the whole-file fact: the printed table is the artifact"
)]

use nous::engine::chart_native::{row_dot_native, ChartNativeError};
use nous::format::expand_count;
use nous::format::gguf::Gguf;
use nous::format::quant::{block_geom, ggml_type_name, GGML_TYPE_Q5_K};
use nous::gpu::decode::state::{pack_group, LayerCfg};
use nous::gpu::simt::Carrier;
use std::collections::BTreeMap;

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

#[test]
#[ignore = "reads a 35B shard: run in release with --ignored and Q5_K_GGUF"]
fn every_type_the_chain_file_carries_is_served_as_stored() {
    let Ok(path) = std::env::var("Q5_K_GGUF") else {
        println!("SKIP: Q5_K_GGUF not set");
        return;
    };
    let gguf = Gguf::open(&path).expect("gguf open");
    let cfg = layer_cfg();
    let mut by_type: BTreeMap<u32, Vec<String>> = BTreeMap::new();
    for t in &gguf.header.tensors {
        by_type
            .entry(t.ggml_type)
            .or_default()
            .push(String::from_utf8_lossy(&t.name).to_string());
    }
    println!(
        "the whole-file fact at this head: {} tensors, {} types, {}",
        gguf.header.tensors.len(),
        by_type.len(),
        path.rsplit('/').next().unwrap_or(&path)
    );
    println!(
        "{:>10} {:>4} {:>8}  {:<22} {:<34} {}",
        "type",
        "id",
        "tensors",
        "chart_native (CPU)",
        "DP4A table (pack_group)",
        "served as stored by"
    );
    let mut unserved = Vec::new();
    let mut q5_k_served = false;
    for (t, names) in &by_type {
        // the first tensor of the type whose k is a whole 256-weight super-block, so every packer
        // the table names admits the group (a ragged k is the packer's refusal, not the table's)
        let aligned =
            |n: &String, m: u64| gguf.header.tensor(n).is_some_and(|d| d.dims[0] % m == 0);
        let first = names
            .iter()
            .find(|n| aligned(n, 256))
            .or_else(|| names.iter().find(|n| aligned(n, 32)))
            .unwrap_or(&names[0]);
        let desc = gguf.header.tensor(first).expect("the first tensor");
        let k = desc.dims[0] as usize;
        // the CPU face: chart_native's four families by type id (F32/BF16/F16 are the float row
        // faces, read as stored by the chain, not a chart_native family)
        let float_face = matches!(
            *t,
            nous::format::quant::GGML_TYPE_F32
                | nous::format::quant::GGML_TYPE_BF16
                | nous::format::quant::GGML_TYPE_F16
        );
        let cpu = if float_face {
            "float row face"
        } else if matches!(
            row_dot_native(*t, &[], 0, &[], &[], &[], false),
            Err(ChartNativeError::UnsupportedType { .. })
        ) {
            "refused"
        } else {
            "exact"
        };
        let lattice = Carrier::lattice_of_ggml_type(*t).map(|c| format!("lattice {}", c.name()));
        let geom = block_geom(*t).map(|(qk, bb)| format!("geom {qk}/{bb}"));
        // the f32 branch ASSERTS on a k that is not a whole 32-weight block (a panic, not an
        // Err): the probe catches it and reports it as the refusal it is
        let packed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pack_group(&gguf, &[first.clone()], k, &cfg, true, true)
        }))
        .unwrap_or_else(|_| {
            Err(
                "pack_group panics: a k that is not a whole 32-weight block has no chart (the f32 branch's assert)"
                    .to_string(),
            )
        });
        let dp4a = match packed {
            Ok((p, carrier)) => {
                let expanded = expand_count::take();
                let shape = if float_face {
                    format!(
                        "float row face: read as f32 as stored, charted at {:?} ({} words, {} dm)",
                        carrier.name(),
                        p.words.len(),
                        p.dm.len()
                    )
                } else if expanded > 0 {
                    format!(
                        "RE-CHARTED at {:?} through {expanded} f32 weights",
                        carrier.name()
                    )
                } else {
                    format!(
                        "served at {:?} ({} words, {} dm)",
                        carrier.name(),
                        p.words.len(),
                        p.dm.len()
                    )
                };
                (shape, float_face || expanded == 0, Some(carrier))
            }
            Err(e) => {
                let _ = expand_count::take();
                let msg = format!("refused: {e}");
                let short = msg
                    .split_once("is served only as stored")
                    .map(|(a, _)| format!("{}is served only as stored …", a))
                    .unwrap_or_else(|| msg.chars().take(60).collect::<String>() + "…");
                (short, false, None)
            }
        };
        let by = if float_face {
            "the chain's float row faces"
        } else if cpu == "exact" && dp4a.1 {
            "both tables"
        } else if dp4a.1 {
            "the DP4A table (pack_group)"
        } else if cpu == "exact" {
            if *t == nous::format::quant::GGML_TYPE_Q8_0 {
                "chart_native only (the DP4A carrier is item 727's PR)"
            } else {
                "chart_native only"
            }
        } else {
            "NEITHER TABLE"
        };
        if *t == GGML_TYPE_Q5_K {
            q5_k_served = dp4a.2 == Some(Carrier::Q5K) && dp4a.1;
        }
        if by == "NEITHER TABLE" {
            unserved.push(*t);
        }
        println!(
            "{:>10} {:>4} {:>8}  {:<22} {:<60} {}  [lattice: {}, {}]",
            ggml_type_name(*t),
            t,
            names.len(),
            cpu,
            dp4a.0,
            by,
            lattice.unwrap_or_else(|| "-".into()),
            geom.unwrap_or_else(|| "no geometry".into()),
        );
    }

    assert!(
        q5_k_served,
        "Q5_K is served as stored on the DP4A table at this head"
    );
    assert_eq!(Carrier::lattice_of_ggml_type(GGML_TYPE_Q5_K), None);
    assert_eq!(Carrier::Q5K.ggml_type(), GGML_TYPE_Q5_K);
    assert!(
        unserved.is_empty(),
        "types served by neither table: {unserved:?}"
    );
    // the probe itself expands only what the re-chart it reports expands (the Q8_0 first tensor at
    // a head without item 727's carrier); every other verdict is the stored block
    println!(
        "f32 weights formed by the probe's own pack_group calls (a re-chart's, if any): {}",
        expand_count::take()
    );
}
