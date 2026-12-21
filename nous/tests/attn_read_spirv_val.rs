//! The attention-read and pinned-exp modules through the Khronos validator (`spirv-val --target-env
//! vulkan1.1`): every carrier's read module, the exp oracle kernel and the exp and accumulation
//! probes, and (the item 720 batch forms) the fold batch's two modules and the five GDN tail row
//! modules. The committed cooperative-matrix GEMM (`coopmat_gemm.spv`, the `coopmat_gemm.comp`'s
//! output) is validated at `vulkan1.3`, the capability's floor. The contract probe is NOT
//! validated: it decorates INSTRUCTION RESULTS with `Invariant` (18) on purpose, the item 720
//! pattern, and the validator rightly refuses that (Invariant is a variable-only decoration). Its
//! invalidity is the measurement - what a driver does with a decoration the spec forbids on a
//! result - so a legal rewrite would change what it measures and there is no relaxed validation
//! rule for it. Honest skip when `spirv-val` is not on `PATH` (the `simt_spirv_val.rs` pattern: a
//! missing external runner is a skip, never a silent pass); the receipt of a run names whether it
//! ran. The modules are hand-assembled (`gpu::nn`'s `Kb`), so the validator is the structural check
//! the driver's acceptance does not replace.

#![cfg(feature = "gpu")]

use nous::gpu::nn::{
    accum_probe_bytes, attn_read_bytes, delta_chunk_apply_bytes, delta_chunk_bytes,
    delta_chunk_compose_bytes, deltanet_conv_silu_rows_bytes, deltanet_gate_norm_rows_bytes,
    deltanet_gk_rows_bytes, deltanet_l2_heads_rows_bytes, deltanet_rule_rows_bytes,
    exp_pinned_bytes, exp_probe_bytes, f32_to_q32_batch_bytes, q32_to_f32_batch_bytes, AttnRead,
    KeyCarrier, ValCarrier,
};
use std::io::Write;
use std::process::Command;

fn spirv_val(bytes: &[u8], label: &str) -> Option<bool> {
    spirv_val_env(bytes, label, "vulkan1.1")
}

fn spirv_val_env(bytes: &[u8], label: &str, target: &str) -> Option<bool> {
    if Command::new("spirv-val").arg("--version").output().is_err() {
        return None;
    }
    let path = std::env::temp_dir().join(format!("apeiron_item720_{label}.spv"));
    let mut f = std::fs::File::create(&path).expect("temp .spv");
    f.write_all(bytes).expect("write .spv");
    drop(f);
    let out = Command::new("spirv-val")
        .args(["--target-env", target])
        .arg(&path)
        .output()
        .expect("run spirv-val");
    if !out.status.success() {
        eprintln!(
            "spirv-val [{label}]: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Some(out.status.success())
}

#[test]
fn the_attention_read_modules_validate() {
    let mut checked = 0;
    let mut labels = Vec::new();
    for key in [KeyCarrier::F32, KeyCarrier::K8, KeyCarrier::K4] {
        for val in [ValCarrier::F32, ValCarrier::F16, ValCarrier::V8] {
            labels.push((
                format!("{key:?}_{val:?}"),
                attn_read_bytes(&AttnRead::with_carriers(256, 24, 4, 256, key, val)),
            ));
        }
    }
    labels.push((
        "bonsai48".into(),
        attn_read_bytes(&AttnRead::f32(128, 48, 16, 256)),
    ));
    labels.push(("exp_pinned".into(), exp_pinned_bytes(256)));
    labels.push(("exp_probe".into(), exp_probe_bytes(256)));
    labels.push(("accum_probe".into(), accum_probe_bytes()));
    labels.push((
        "fold_f32_to_q32".into(),
        f32_to_q32_batch_bytes(4, 256, 256),
    ));
    labels.push((
        "fold_q32_to_f32".into(),
        q32_to_f32_batch_bytes(4, 256, 256),
    ));
    labels.push((
        "deltanet_conv_silu".into(),
        deltanet_conv_silu_rows_bytes(512, 4, 512),
    ));
    labels.push((
        "deltanet_l2_heads".into(),
        deltanet_l2_heads_rows_bytes(8, 128, 1e-6, 0, 512),
    ));
    labels.push(("deltanet_gk".into(), deltanet_gk_rows_bytes(8, 8)));
    labels.push((
        "deltanet_gate_norm".into(),
        deltanet_gate_norm_rows_bytes(128, 8, 1e-6, 512, 512),
    ));
    labels.push((
        "deltanet_rule".into(),
        deltanet_rule_rows_bytes(128, 8, 8, (0, 0, 0), 512, 512, 512),
    ));
    // the chunk affine monoid (item 748): the chunk, the compose and the apply at the Bonsai GDN
    // shape and at a small one; the status writer is the access chain this test pins
    labels.push((
        "delta_chunk_128x128x32".into(),
        delta_chunk_bytes(128, 128, 32),
    ));
    labels.push(("delta_chunk_8x4x7".into(), delta_chunk_bytes(8, 4, 7)));
    labels.push((
        "delta_chunk_compose_128".into(),
        delta_chunk_compose_bytes(128, 128),
    ));
    labels.push((
        "delta_chunk_apply_128".into(),
        delta_chunk_apply_bytes(128, 128),
    ));
    for (label, bytes) in &labels {
        match spirv_val(bytes, label) {
            None => {
                eprintln!("SKIP: spirv-val not installed");
                return;
            }
            Some(ok) => assert!(ok, "{label}: module rejected by spirv-val"),
        }
        checked += 1;
    }
    assert_eq!(checked, labels.len());
    // the committed cooperative-matrix GEMM (the `coopmat_gemm.comp`'s output the chain loads): the
    // cooperative-matrix capability needs Vulkan 1.3
    let spv = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/spirv/coopmat_gemm.spv"),
    )
    .expect("the committed coopmat_gemm.spv");
    match spirv_val_env(&spv, "coopmat_gemm", "vulkan1.3") {
        None => {
            eprintln!("SKIP: spirv-val not installed");
            return;
        }
        Some(ok) => assert!(
            ok,
            "coopmat_gemm: the committed SPIR-V rejected by spirv-val"
        ),
    }
    eprintln!("spirv-val: {checked} modules accepted, and coopmat_gemm at vulkan1.3");
}
