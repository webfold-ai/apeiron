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
/// run, wide enough to exercise every ladder rung.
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

/// One expert's F16 payloads and their real weights, deterministic in `seed`.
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
        // The layer's router rows: 8 x n_embd f16, the projections route_topk consumes.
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
}

/// The fixture: per layer, one router and one source expert table.
struct Fixture {
    layers: Vec<SourceExpert>,
    routers: Vec<SourceExpert>,
}

impl Fixture {
    fn new() -> Fixture {
        Fixture {
            layers: (0..GEOM.layers)
                .map(|l| SourceExpert::new(0x7000 + u64::try_from(l).unwrap_or(0) * 16))
                .collect(),
            routers: (0..GEOM.layers)
                .map(|l| SourceExpert::new(0x9000 + u64::try_from(l).unwrap_or(0)))
                .collect(),
        }
    }

    fn router(&self, layer: usize) -> ProjWeights<'_> {
        ProjWeights {
            ggml_type: GGML_TYPE_F16,
            raw: &self.routers[layer].gate, // the router rows, f16 as the layer's own quant
        }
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
        let src = &fixture.layers[layer];
        for e in 0..GEOM.experts {
            fn rows_of(real: &[f64], row_len: usize) -> Vec<&[f64]> {
                real.chunks(row_len).collect()
            }
            let payload = |t: u32, real: &[f64], raw: &[u8], row_len: usize| -> Vec<u8> {
                if t == GGML_TYPE_F16 {
                    raw.to_vec()
                } else {
                    let rows = rows_of(real, row_len);
                    quantize_rows(t, &rows)
                }
            };
            tier.publish_with_types(
                layer,
                e,
                &payload(types[0], &src.gate_real, &src.gate, N_IN),
                &payload(types[1], &src.up_real, &src.up, N_IN),
                &payload(types[2], &src.down_real, &src.down, GEOM.n_ff),
                types,
            )
            .expect("publish");
        }
    }
    tier
}

/// The resident reference outputs for the sampled states: the closed form the tier must
/// converge to, computed over all-resident F16 payloads with the layer's own router.
fn reference_outputs(fixture: &Fixture, states: &[Vec<i64>]) -> Vec<Vec<Vec<i64>>> {
    states
        .iter()
        .map(|x| {
            (0..GEOM.layers)
                .map(|layer| {
                    let experts: Vec<ExpertWeights<'_>> = (0..GEOM.experts)
                        .map(|_| fixture.layers[layer].weights())
                        .collect();
                    moe_ffn_fixed(fixture.router(layer), &experts, None, K, true, x)
                        .expect("resident reference")
                })
                .collect()
        })
        .collect()
}

/// Check 1 — F16 convergence at tolerance zero, and check 3 — provenance invariance: the same
/// sampled states through a cold-fetch tier and a pre-warmed tier agree bit for bit with the
/// all-resident reference (per layer, the layer whose routing the state drove).
#[test]
fn f16_staged_path_matches_the_resident_reference_exactly() {
    let dir: PathBuf = scratch("validation-f16").0.clone();
    let fixture = Fixture::new();
    let states: Vec<Vec<i64>> = (0..SAMPLES)
        .map(|s| x_vector(N_IN, 0x5eed_0000 + u64::try_from(s).unwrap_or(0)))
        .collect();
    let reference = reference_outputs(&fixture, &states);

    // Cold: a fresh tier whose every stage is an SSD fetch. Warm: the same directory
    // pre-staged, so every later stage is a cache hit.
    let cold = open_published(&dir, [GGML_TYPE_F16; 3], &fixture);
    let warm = open_published(&dir, [GGML_TYPE_F16; 3], &fixture);
    for layer in 0..GEOM.layers {
        for e in 0..GEOM.experts {
            warm.stage(layer, e).expect("warm stage");
        }
    }

    for (sample, x) in states.iter().enumerate() {
        let layer = sample % GEOM.layers;
        let cold_out = cold
            .moe_ffn_fixed_tiered(layer, fixture.router(layer), None, K, true, x)
            .expect("cold tiered");
        let warm_out = warm
            .moe_ffn_fixed_tiered(layer, fixture.router(layer), None, K, true, x)
            .expect("warm tiered");
        assert_eq!(
            cold_out, reference[sample][layer],
            "sample {sample}: the staged F16 path must match the resident reference exactly"
        );
        assert_eq!(
            warm_out, cold_out,
            "sample {sample}: provenance changed the output (cache hit vs cold fetch)"
        );
    }
}

/// Check 2 — the quantized ladder stays within its stated norm-relative tolerance of the
/// resident reference on every sampled state. The bounds are stated from the ladder's own
/// precision (q8_0 one part in 127, q4_k one part in 15, PQ2_0 four levels), not tuned to the
/// observed values.
#[test]
fn quantized_ladder_stays_within_the_stated_tolerance() {
    let fixture = Fixture::new();
    let states: Vec<Vec<i64>> = (0..SAMPLES)
        .map(|s| x_vector(N_IN, 0x5eed_0000 + u64::try_from(s).unwrap_or(0)))
        .collect();
    let reference = reference_outputs(&fixture, &states);

    let rungs: [(&str, [u32; 3], f64); 4] = [
        ("q8_0", [GGML_TYPE_Q8_0; 3], 0.08),
        ("q4_k", [GGML_TYPE_Q4_K; 3], 0.25),
        ("q2_k", [GGML_TYPE_Q2_K; 3], 0.60),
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
}
