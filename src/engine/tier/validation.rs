//! Tier validation: sampled-state consistency against the all-resident reference, patterned on
//! hilbnet's `bundle_validation.py` (arXiv 2605.06395) — the sampled discrete bundle is checked
//! against the closed-form continuous reference at a stated tolerance, with the property stated
//! before the instrument runs. Here the reference is the all-resident
//! [`moe_ffn_fixed`](crate::engine::ops::moe::moe_ffn_fixed) over the fixture's exact payloads
//! and the sampled states are deterministic pseudo-random activations; the tiered path is the
//! same computation served from the cold store, one layout per ladder rung.
//!
//! Three checks, each with its tolerance stated up front:
//!
//! 1. **F16 convergence, tolerance zero.** The staged F16 layout is byte-identical to the
//!    resident payloads, so the sampled outputs must agree bit for bit — not approximately.
//! 2. **Quantized-ladder consistency, stated relative tolerance.** Each ladder rung changes
//!    numerics by design; the sampled outputs must stay within a stated norm-relative bound of
//!    the reference, the same trade-off the mixed-quant receipt measures end to end.
//! 3. **Provenance invariance.** The same expert served from a cold fetch and from the warm
//!    cache yields identical outputs: provenance is not an input to the numerics.

use std::path::PathBuf;

use super::experts::{ExpertGeometry, ExpertTier};
use super::quant::{fixed_to_real, payload_to_real, quantize_rows};
use super::test_util::{f16_payload, scratch, x_vector};
use crate::engine::ops::ffn::ProjWeights;
use crate::engine::ops::moe::{moe_ffn_fixed, ExpertWeights};
use crate::format::quant::{
    GGML_TYPE_F16, GGML_TYPE_PQ2_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0,
};

/// The validation geometry: two layers of eight experts, small enough for a fast deterministic
/// run, wide enough to exercise every ladder rung with distinct expert payloads.
const GEOM: ExpertGeometry = ExpertGeometry {
    layers: 2,
    experts: 8,
    n_ff: 32,
};
/// The sampled activation width.
const N_IN: usize = 64;
/// The routing width.
const K: usize = 2;
/// Sampled states per check.
const SAMPLES: usize = 12;

/// One expert's F16 payloads, their real weights, and one router payload — deterministic in
/// `seed`.
struct SourceExpert {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    gate_real: Vec<f64>,
    up_real: Vec<f64>,
    down_real: Vec<f64>,
    router: Vec<u8>,
}

impl SourceExpert {
    fn new(seed: u64) -> SourceExpert {
        let gate = f16_payload(GEOM.n_ff * N_IN, seed);
        let up = f16_payload(GEOM.n_ff * N_IN, seed ^ 0xa5a5);
        let down = f16_payload(N_IN * GEOM.n_ff, seed ^ 0x5a5a);
        let gate_real = payload_to_real(&gate);
        let up_real = payload_to_real(&up);
        let down_real = payload_to_real(&down);
        let router = f16_payload(GEOM.experts * N_IN, seed ^ 0x1ced);
        SourceExpert {
            gate,
            up,
            down,
            gate_real,
            up_real,
            down_real,
            router,
        }
    }

    /// The resident [`ExpertWeights`] view, the reference layout.
    fn weights(&self) -> ExpertWeights<'_> {
        ExpertWeights {
            gate: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: &self.gate,
            },
            up: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: &self.up,
            },
            down: ProjWeights {
                ggml_type: GGML_TYPE_F16,
                raw: &self.down,
            },
            n_ff: GEOM.n_ff,
        }
    }

    /// The layer's router rows as the tiered path's projection.
    fn router(&self) -> ProjWeights<'_> {
        ProjWeights {
            ggml_type: GGML_TYPE_F16,
            raw: &self.router,
        }
    }
}

/// The fixture: distinct experts per layer (`experts[layer][expert]`) and one router per layer.
struct Fixture {
    experts: Vec<Vec<SourceExpert>>,
    routers: Vec<SourceExpert>,
}

impl Fixture {
    fn new() -> Fixture {
        Fixture {
            experts: (0..GEOM.layers)
                .map(|l| {
                    (0..GEOM.experts)
                        .map(|e| {
                            SourceExpert::new(
                                0x7000
                                    + u64::try_from(l).unwrap_or(0) * 16
                                    + u64::try_from(e).unwrap_or(0),
                            )
                        })
                        .collect()
                })
                .collect(),
            routers: (0..GEOM.layers)
                .map(|l| SourceExpert::new(0x9000 + u64::try_from(l).unwrap_or(0)))
                .collect(),
        }
    }

    fn router(&self, layer: usize) -> ProjWeights<'_> {
        self.routers[layer].router()
    }
}

/// Norm-relative distance of two output vectors: `‖a − b‖₂ / ‖b‖₂` in reals.
#[allow(
    clippy::cast_precision_loss,
    reason = "the validation compares exact integer words in host f64"
)]
fn norm_relative(a: &[i64], b: &[i64]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| {
            let dx = fixed_to_real(*x) - fixed_to_real(*y);
            dx * dx
        })
        .sum();
    let den: f64 = b
        .iter()
        .map(|y| {
            let v = fixed_to_real(*y);
            v * v
        })
        .sum::<f64>()
        .max(1e-300);
    num.sqrt() / den.sqrt()
}

/// A tier over one scratch directory with every expert sealed in `types` — one precision per
/// expert, all three payloads in it.
fn open_published(dir: &PathBuf, types: [u32; 3], fixture: &Fixture) -> ExpertTier {
    let tier = ExpertTier::open(dir, GEOM, GGML_TYPE_F16, 8 * 1024 * 1024).expect("tier open");
    for layer in 0..GEOM.layers {
        for e in 0..GEOM.experts {
            let src = &fixture.experts[layer][e];
            fn rows_of(real: &[f64], row_len: usize) -> Vec<&[f64]> {
                real.chunks(N_IN).collect()
            }
            let payload = |t: u32, real: &[f64], raw: &[u8], row_len: usize| -> Vec<u8> {
                if t == GGML_TYPE_F16 {
                    raw.to_vec()
                } else {
                    let rows = rows_of(real, row_len);
                    quantize_rows(t, &rows)
                }
            };
            let gate_p = payload(types[0], &src.gate_real, &src.gate, N_IN);
            let up_p = payload(types[1], &src.up_real, &src.up, N_IN);
            let down_p = payload(types[2], &src.down_real, &src.down, GEOM.n_ff);
            eprintln!(
                "validation publish l{layer} e{e} type {} lens {}/{} (expect {}/{} rows x bytes) {}",
                types[0],
                gate_p.len(),
                down_p.len(),
                GEOM.n_ff,
                N_IN,
                up_p.len()
            );
            tier.publish_with_types(layer, e, &gate_p, &up_p, &down_p, types)
                .expect("publish");
        }
    }
    tier
}

/// The resident reference outputs for the sampled states: per layer, the closed form over the
/// all-resident F16 payloads with that layer's own router.
fn reference_outputs(fixture: &Fixture, states: &[Vec<i64>]) -> Vec<Vec<Vec<i64>>> {
    states
        .iter()
        .map(|x| {
            (0..GEOM.layers)
                .map(|layer| {
                    let experts: Vec<ExpertWeights<'_>> = (0..GEOM.experts)
                        .map(|e| fixture.experts[layer][e].weights())
                        .collect();
                    moe_ffn_fixed(fixture.routers[layer].router(), &experts, None, K, true, x)
                        .expect("resident reference")
                })
                .collect()
        })
        .collect()
}

/// Check 1 — F16 convergence at tolerance zero, and check 3 — provenance invariance: the same
/// sampled states through a cold-fetch tier and a pre-warmed tier agree bit for bit with the
/// all-resident reference. The blob store holds the directory's single-writer lock per open, so
/// the cold and warm phases run sequentially.
#[test]
fn f16_staged_path_matches_the_resident_reference_exactly() {
    let dir: PathBuf = scratch("validation-f16").0.clone();
    let fixture = Fixture::new();
    let states: Vec<Vec<i64>> = (0..SAMPLES)
        .map(|s| x_vector(N_IN, 0x5eed_0000 + u64::try_from(s).unwrap_or(0)))
        .collect();
    let reference = reference_outputs(&fixture, &states);

    let mut cold_outs: Vec<Vec<i64>> = Vec::new();
    {
        let cold = open_published(&dir, [GGML_TYPE_F16; 3], &fixture);
        for (sample, x) in states.iter().enumerate() {
            let layer = sample % GEOM.layers;
            cold_outs.push(
                cold.moe_ffn_fixed_tiered(layer, fixture.router(layer), None, K, true, x)
                    .expect("cold tiered"),
            );
        }
    }
    let mut warm_outs: Vec<Vec<i64>> = Vec::new();
    {
        let warm = open_published(&dir, [GGML_TYPE_F16; 3], &fixture);
        for layer in 0..GEOM.layers {
            for e in 0..GEOM.experts {
                warm.stage(layer, e).expect("warm stage");
            }
        }
        for (sample, x) in states.iter().enumerate() {
            let layer = sample % GEOM.layers;
            warm_outs.push(
                warm.moe_ffn_fixed_tiered(layer, fixture.router(layer), None, K, true, x)
                    .expect("warm tiered"),
            );
        }
    }

    for sample in 0..SAMPLES {
        assert_eq!(
            cold_outs[sample],
            reference[sample][sample % GEOM.layers],
            "sample {sample}: the staged F16 path must match the resident reference exactly"
        );
        assert_eq!(
            warm_outs[sample], cold_outs[sample],
            "sample {sample}: provenance changed the output (cache hit vs cold fetch)"
        );
    }
}

/// Check 2 — the quantized ladder and the mixed assignment stay within their stated
/// norm-relative tolerances of the resident reference on every sampled state. The bounds are
/// stated from each rung's own precision (q8_0 one part in 127, q4_k one part in 15, PQ2_0 four
/// levels over 128), not tuned to the observed values. Q2_K is the footprint rung of the
/// mixed-lean receipt, not a validated quality rung: at palette scale its four-level codes
/// measured a ~1.6 norm-relative output error in a prior desktop run, so its role is footprint
/// and the receipt says so.
#[test]
fn quantized_ladder_stays_within_the_stated_tolerance() {
    let fixture = Fixture::new();
    let states: Vec<Vec<i64>> = (0..SAMPLES)
        .map(|s| x_vector(N_IN, 0x5eed_0000 + u64::try_from(s).unwrap_or(0)))
        .collect();
    let reference = reference_outputs(&fixture, &states);

    let rungs: [(&str, [u32; 3], f64); 3] = [
        ("q8_0", [GGML_TYPE_Q8_0; 3], 0.08),
        ("q4_k", [GGML_TYPE_Q4_K; 3], 0.25),
        ("pq2_0", [GGML_TYPE_PQ2_0; 3], 0.90),
    ];
    for (name, types, bound) in rungs {
        let dir: PathBuf = scratch(&format!("validation-{name}")).0.clone();
        let tier = open_published(&dir, types, &fixture);
        let mut worst = 0.0_f64;
        for (sample, x) in states.iter().enumerate() {
            let layer = sample % GEOM.layers;
            let tiered = tier
                .moe_ffn_fixed_tiered(layer, fixture.router(layer), None, K, true, x)
                .expect("quantized tiered");
            let rel = norm_relative(&tiered, &reference[sample][layer]);
            worst = worst.max(rel);
            assert!(
                rel <= bound,
                "{name} sample {sample}: norm-relative error {rel:.4} exceeded the stated bound {bound}"
            );
        }
        println!("{name}: worst norm-relative error {worst:.4} against the stated bound {bound}");
    }

    // The mixed assignment itself: access-temperature ranking over a deterministic skewed count
    // (the tier's own access trace at stage time is the production input), the owner's ladder
    // [HOT q8_0 / WARM q4_k / COLD pq2_0] by rank. The bound is the loosest rung bound.
    let counts: Vec<u64> = (0..GEOM.layers * GEOM.experts)
        .map(|i| {
            let rank = u64::try_from(i).unwrap_or(0);
            // A deterministic skew: a fifth of the table takes most of the traffic.
            100_u64.saturating_sub((rank * 7) % 100)
        })
        .collect();
    let mut order: Vec<usize> = (0..counts.len()).collect();
    order.sort_unstable_by(|a, b| counts[*b].cmp(&counts[*a]).then(a.cmp(b)));
    let hot_cut = (counts.len() + 3) / 4;
    let warm_cut = hot_cut + counts.len() * 7 / 20;
    let mixed_ladder = [GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_PQ2_0];
    let dir: PathBuf = scratch("validation-mixed").0.clone();
    let tier = ExpertTier::open(&dir, GEOM, GGML_TYPE_F16, 8 * 1024 * 1024).expect("tier open");
    for layer in 0..GEOM.layers {
        for e in 0..GEOM.experts {
            let src = &fixture.experts[layer][e];
            let index = layer * GEOM.experts + e;
            let rank = order
                .iter()
                .position(|&i| i == index)
                .unwrap_or(counts.len());
            let class = if rank < hot_cut {
                0
            } else if rank < warm_cut {
                1
            } else {
                2
            };
            let t = mixed_ladder[class];
            let payload = |tt: u32, real: &[f64], raw: &[u8], row_len: usize| -> Vec<u8> {
                if tt == GGML_TYPE_F16 {
                    raw.to_vec()
                } else {
                    let rows: Vec<&[f64]> = real.chunks(row_len).collect();
                    quantize_rows(tt, &rows)
                }
            };
            tier.publish_with_types(
                layer,
                e,
                &payload(t, &src.gate_real, &src.gate, N_IN),
                &payload(t, &src.up_real, &src.up, N_IN),
                &payload(t, &src.down_real, &src.down, GEOM.n_ff),
                [t, t, t],
            )
            .expect("mixed publish");
        }
    }
    let mixed_bound = 0.90_f64;
    let mut worst = 0.0_f64;
    for (sample, x) in states.iter().enumerate() {
        let layer = sample % GEOM.layers;
        let tiered = tier
            .moe_ffn_fixed_tiered(layer, fixture.router(layer), None, K, true, x)
            .expect("mixed tiered");
        let rel = norm_relative(&tiered, &reference[sample][layer]);
        worst = worst.max(rel);
        assert!(
            rel <= mixed_bound,
            "mixed sample {sample}: norm-relative error {rel:.4} exceeded the stated bound {mixed_bound}"
        );
    }
    println!(
        "mixed ladder: worst norm-relative error {worst:.4} against the stated bound {mixed_bound}"
    );
}
