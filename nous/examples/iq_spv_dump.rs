//! Dump the IQ carriers' `SPIR-V` modules (the scalar GEMV and the row DP4A decode kernel, dense
//! and `MoE`) to a directory, for `spirv-val` on a host that has it:
//!
//! ```ignore
//! cargo run -p nous --features gpu --example iq_spv_dump -- <dir>
//! for f in <dir>/*.spv; do spirv-val --target-env vulkan1.1 "$f" || echo "REJECTED $f"; done
//! ```
#![allow(missing_docs, reason = "an example harness")]

use nous::gpu::simt::{gemv_bytes, gemv_dp4a_dyn_bytes_sc, gemv_dp4a_moe_bytes, Carrier};

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| ".".to_string());
    std::fs::create_dir_all(&dir).expect("mkdir");
    // item 728 adds `Q5_K` as stored: the scalar GEMV, the row DP4A decode kernel (dense and MoE)
    for carrier in [
        Carrier::IQ2_XXS,
        Carrier::IQ2_XS,
        Carrier::IQ2_S,
        Carrier::IQ1_S,
        Carrier::IQ3_XXS,
        Carrier::IQ3_S,
        Carrier::IQ1_M,
        Carrier::IQ4_XS,
        Carrier::IQ4_NL,
        Carrier::Q5K,
    ] {
        let scalar = gemv_bytes(512, 2048, 256, 1, carrier);
        std::fs::write(format!("{dir}/gemv_{}.spv", carrier.name()), &scalar).expect("write");
        if carrier.is_iq_lattice() || carrier == Carrier::Q5K {
            let dynn = gemv_dp4a_dyn_bytes_sc(512, 2048, 256, 1, carrier, false);
            std::fs::write(format!("{dir}/dp4a_dyn_{}.spv", carrier.name()), &dynn).expect("write");
            let moe = gemv_dp4a_moe_bytes(512, 2048, 256, carrier, 1, 1, false, false);
            std::fs::write(format!("{dir}/dp4a_moe_{}.spv", carrier.name()), &moe).expect("write");
        }
    }
    eprintln!("written to {dir}");
}
