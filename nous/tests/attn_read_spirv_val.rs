//! The attention-read and pinned-exp modules through the Khronos validator (`spirv-val --target-env
//! vulkan1.1`): every carrier's read module, the exp oracle kernel and the exp and accumulation
//! probes. The contract probe is NOT validated: it decorates INSTRUCTION RESULTS with `Invariant`
//! (18) on purpose, the item 720 pattern, and the validator rightly refuses that (Invariant is a
//! variable-only decoration). Its invalidity is the measurement - what a driver does with a
//! decoration the spec forbids on a result - so a legal rewrite would change what it measures and
//! there is no relaxed validation rule for it. Honest skip when `spirv-val` is not on `PATH` (the
//! `simt_spirv_val.rs` pattern: a missing external runner is a skip, never a silent pass); the
//! receipt of a run names whether it ran. The modules are hand-assembled (`gpu::nn`'s `Kb`), so the
//! validator is the structural check the driver's acceptance does not replace.

#![cfg(feature = "gpu")]

use nous::gpu::nn::{
    accum_probe_bytes, attn_read_bytes, exp_pinned_bytes, exp_probe_bytes, AttnRead, KeyCarrier,
    ValCarrier,
};
use std::io::Write;
use std::process::Command;

fn spirv_val(bytes: &[u8], label: &str) -> Option<bool> {
    if Command::new("spirv-val").arg("--version").output().is_err() {
        return None;
    }
    let path = std::env::temp_dir().join(format!("apeiron_item723_{label}.spv"));
    let mut f = std::fs::File::create(&path).expect("temp .spv");
    f.write_all(bytes).expect("write .spv");
    drop(f);
    let out = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1"])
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
    eprintln!("spirv-val: {checked} modules accepted");
}
