//! Independent dense-matrix control for the new joint register (not the integer frozen fixture).
use nous::numeric::register::spinor::{
    amplitude, norm_sq, normalize, normalize_vjp, Circuit, State, ANGLES, DIM, WIRES,
};

#[derive(Clone, Copy, Default)]
struct C(f64, f64);
impl C {
    fn add(self, x: Self) -> Self {
        Self(self.0 + x.0, self.1 + x.1)
    }
    fn mul(self, x: Self) -> Self {
        Self(self.0 * x.0 - self.1 * x.1, self.0 * x.1 + self.1 * x.0)
    }
}
#[expect(
    clippy::cast_precision_loss,
    reason = "the index is below 2^53, so the conversion to f64 is exact"
)]
fn input() -> State {
    normalize(&std::array::from_fn(|i| {
        amplitude(((i * 17 + 3) as f64).sin(), ((i * 7 + 2) as f64).cos())
    }))
    .unwrap()
    .0
}
#[expect(
    clippy::cast_precision_loss,
    reason = "the index is below 2^53, so the conversion to f64 is exact"
)]
fn angles() -> [f64; ANGLES] {
    std::array::from_fn(|k| (k as f64 * 0.37).cos() * 0.9)
}
fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() < tolerance, "{a} != {b} (tol {tolerance})");
}

// Build each 32x32 matrix from tensor-product entries, then multiply it by a vector.
// This does not call any cell, span-pair or candidate-gate primitive.
fn dense(input: &State, theta: &[f64; ANGLES], reverse_cnot: bool) -> [C; DIM] {
    let mut v = input.map(|z| C(z.a.0, z.b.0));
    for block in 0..2 {
        for q in 0..WIRES {
            for mu in [2, 1, 0] {
                let (s, c) = (theta[block * 15 + q * 3 + mu] / 2.0).sin_cos();
                let matrix = if mu == 1 {
                    [[C(c, 0.0), C(-s, 0.0)], [C(s, 0.0), C(c, 0.0)]]
                } else {
                    [[C(c, -s), C::default()], [C::default(), C(c, s)]]
                };
                v = std::array::from_fn(|row| {
                    let mut sum = C::default();
                    for (col, &value) in v.iter().enumerate() {
                        let mut element = C(1.0, 0.0);
                        for wire in 0..WIRES {
                            let r = (row >> wire) & 1;
                            let c = (col >> wire) & 1;
                            element = element.mul(if wire == q {
                                matrix[r][c]
                            } else {
                                C(f64::from(r == c), 0.0)
                            });
                        }
                        sum = sum.add(element.mul(value));
                    }
                    sum
                });
            }
        }
        let mut controls: Vec<_> = (0..WIRES).collect();
        if reverse_cnot {
            controls.reverse();
        }
        for control in controls {
            let target = (control + block + 1) % WIRES;
            let mut out = [C::default(); DIM];
            for (column, &value) in v.iter().enumerate() {
                let row = if column & (1 << control) == 0 {
                    column
                } else {
                    column ^ (1 << target)
                };
                out[row] = value;
            }
            v = out;
        }
    }
    v
}
fn objective(x: &State, theta: &[f64; ANGLES], weights: &[f64; WIRES]) -> f64 {
    let y = dense(x, theta, false);
    y.iter()
        .enumerate()
        .map(|(i, z)| {
            weights
                .iter()
                .enumerate()
                .map(|(q, w)| w * if i & (1 << q) == 0 { 1.0 } else { -1.0 })
                .sum::<f64>()
                * (z.0 * z.0 + z.1 * z.1)
        })
        .sum()
}

#[test]
fn phase_entanglement_and_chronological_dense_parity() {
    let x = input();
    let theta = angles();
    let circuit = Circuit::new(theta).unwrap();
    let y = circuit.evolve(&x);
    let control = dense(&x, &theta, false);
    for i in 0..DIM {
        close(y[i].a.0, control[i].0, 2e-14);
        close(y[i].b.0, control[i].1, 2e-14);
    }
    close(y.iter().map(|&z| norm_sq(z)).sum(), 1.0, 2e-14);
    let reverse = dense(&x, &theta, true);
    assert!(
        reverse
            .iter()
            .zip(control)
            .map(|(a, b)| (a.0 - b.0).abs() + (a.1 - b.1).abs())
            .sum::<f64>()
            > 0.1
    );
    // One-wire reduced density matrix purity < 1 is an entanglement witness for a pure joint state.
    let mut rho = [[C::default(); 2]; 2];
    for env in (0..DIM).step_by(2) {
        for a in 0..2 {
            for b in 0..2 {
                rho[a][b] = rho[a][b]
                    .add(C(y[env + a].a.0, y[env + a].b.0).mul(C(y[env + b].a.0, -y[env + b].b.0)));
            }
        }
    }
    let purity: f64 = rho
        .into_iter()
        .flatten()
        .map(|z| z.0 * z.0 + z.1 * z.1)
        .sum();
    assert!((0.5 - 1e-13..0.99).contains(&purity), "purity {purity}");
    let phase = x.map(|z| amplitude(-z.b.0, z.a.0));
    let z = Circuit::read_z(&y);
    let phase_z = Circuit::read_z(&circuit.evolve(&phase));
    for q in 0..WIRES {
        close(z[q], phase_z[q], 2e-14);
    }
    let without_phase = x.map(|z| amplitude(norm_sq(z).sqrt(), 0.0));
    let no_phase_z = Circuit::read_z(&circuit.evolve(&without_phase));
    assert!(z.iter().zip(no_phase_z).any(|(a, b)| (a - b).abs() > 1e-3));
    // Dense objective checks the per-wire Z logits, not just final-state norm.
    for (q, &observed) in z.iter().enumerate() {
        let w = std::array::from_fn(|i| f64::from(i == q));
        close(observed, objective(&x, &theta, &w), 2e-14);
    }
}

#[test]
fn all_angle_gradients_against_independent_dense_finite_differences() {
    let x = input();
    let theta = angles();
    let w = [0.3, -0.7, 0.2, 0.4, -0.1];
    let (grad, _) = Circuit::new(theta).unwrap().vjp(&x, &w);
    let eps = 1e-6;
    assert!(grad.iter().map(|g| g.abs()).sum::<f64>() > 0.1);
    for k in 0..ANGLES {
        let mut plus = theta;
        let mut minus = theta;
        plus[k] += eps;
        minus[k] -= eps;
        close(
            grad[k],
            (objective(&x, &plus, &w) - objective(&x, &minus, &w)) / (2.0 * eps),
            2e-9,
        );
    }
}

#[test]
fn all_complex_input_gradients_against_independent_dense_finite_differences() {
    let x = input();
    let theta = angles();
    let w = [0.3, -0.7, 0.2, 0.4, -0.1];
    let (_, grad) = Circuit::new(theta).unwrap().vjp(&x, &w);
    let eps = 1e-6;
    for i in 0..DIM {
        for im in [false, true] {
            let mut plus = x;
            let mut minus = x;
            if im {
                plus[i].b.0 += eps;
                minus[i].b.0 -= eps;
            } else {
                plus[i].a.0 += eps;
                minus[i].a.0 -= eps;
            }
            let analytic = if im { grad[i].b.0 } else { grad[i].a.0 };
            close(
                analytic,
                (objective(&plus, &theta, &w) - objective(&minus, &theta, &w)) / (2.0 * eps),
                2e-9,
            );
        }
    }
}

#[test]
#[expect(
    clippy::many_single_char_names,
    reason = "the test names the circuit's own symbols: the state, the norm, the weights"
)]
fn amplitude_normalization_gradient_and_rejections() {
    let raw = input().map(|z| amplitude(z.a.0 * 3.0, z.b.0 * 3.0));
    let (x, n) = normalize(&raw).unwrap();
    let theta = angles();
    let w = [0.2, 0.1, -0.3, 0.6, 0.4];
    let (_, grad) = Circuit::new(theta).unwrap().vjp(&x, &w);
    let grad = normalize_vjp(&x, n, &grad).unwrap();
    let eps = 1e-6;
    for i in 0..DIM {
        for im in [false, true] {
            let mut plus = raw;
            let mut minus = raw;
            if im {
                plus[i].b.0 += eps;
                minus[i].b.0 -= eps;
            } else {
                plus[i].a.0 += eps;
                minus[i].a.0 -= eps;
            }
            let p = normalize(&plus).unwrap().0;
            let m = normalize(&minus).unwrap().0;
            close(
                if im { grad[i].b.0 } else { grad[i].a.0 },
                (objective(&p, &theta, &w) - objective(&m, &theta, &w)) / (2.0 * eps),
                2e-9,
            );
        }
    }
    assert!(normalize(&[amplitude(0.0, 0.0); DIM]).is_err());
    assert!(normalize(&[amplitude(f64::NAN, 0.0); DIM]).is_err());
    assert!(Circuit::new([f64::INFINITY; ANGLES]).is_err());
}

#[test]
fn entangles_initially_separable_state() {
    let mut x = [amplitude(0.0, 0.0); DIM];
    x[0] = amplitude(1.0, 0.0);
    let y = Circuit::new(angles()).unwrap().evolve(&x);
    let mut rho = [[C::default(); 2]; 2];
    for env in (0..DIM).step_by(2) {
        for a in 0..2 {
            for b in 0..2 {
                rho[a][b] = rho[a][b]
                    .add(C(y[env + a].a.0, y[env + a].b.0).mul(C(y[env + b].a.0, -y[env + b].b.0)));
            }
        }
    }
    let purity: f64 = rho
        .into_iter()
        .flatten()
        .map(|z| z.0 * z.0 + z.1 * z.1)
        .sum();
    assert!(purity < 0.99, "purity {purity}");
    close(y.iter().map(|&z| norm_sq(z)).sum(), 1.0, 2e-14);
}

#[test]
fn normalizes_small_finite_nonzero_components() {
    let mut raw = [amplitude(0.0, 0.0); DIM];
    raw[0] = amplitude(3e-200, 0.0);
    raw[1] = amplitude(0.0, 4e-200);
    let (unit, _) = normalize(&raw).expect("finite nonzero input has a direction");
    close(unit[0].a.0, 0.6, 2e-15);
    close(unit[1].b.0, 0.8, 2e-15);
}

#[test]
fn normalizes_large_finite_nonzero_components() {
    let mut raw = [amplitude(0.0, 0.0); DIM];
    raw[0] = amplitude(3e200, 0.0);
    raw[1] = amplitude(0.0, 4e200);
    let (unit, _) = normalize(&raw).expect("squared-norm overflow must not erase a direction");
    close(unit[0].a.0, 0.6, 2e-15);
    close(unit[1].b.0, 0.8, 2e-15);
}

#[test]
fn normalizes_when_euclidean_norm_is_not_representable() {
    let raw = [amplitude(f64::MAX, f64::MAX); DIM];
    let (unit, _) = normalize(&raw).expect("finite direction despite unrepresentable scalar norm");
    for z in unit {
        close(z.a.0, 0.125, 2e-15);
        close(z.b.0, 0.125, 2e-15);
    }
    let mut raw = [amplitude(0.0, 0.0); DIM];
    raw[7] = amplitude(f64::from_bits(1), 0.0);
    let (unit, _) = normalize(&raw).expect("the smallest subnormal is nonzero");
    assert_eq!(unit[7].a.0.to_bits(), 1.0f64.to_bits());
    assert_eq!(
        unit.iter().map(|&z| norm_sq(z)).sum::<f64>().to_bits(),
        1.0f64.to_bits()
    );
}

#[test]
fn normalization_vjp_extremes_have_an_explicit_float_domain() {
    let raw = [amplitude(f64::MAX, f64::MAX); DIM];
    let (unit, norm) = normalize(&raw).unwrap();
    let mut grad = [amplitude(0.0, 0.0); DIM];
    grad[0] = amplitude(f64::MAX, 0.0);
    let result = normalize_vjp(&unit, norm, &grad).unwrap();
    for (i, z) in result.iter().enumerate() {
        close(
            z.a.0,
            if i == 0 {
                0.123_046_875
            } else {
                -0.001_953_125
            },
            1e-15,
        );
        close(z.b.0, -0.001_953_125, 1e-15);
    }
    let mut raw = [amplitude(0.0, 0.0); DIM];
    raw[7] = amplitude(f64::from_bits(1), 0.0);
    let (unit, norm) = normalize(&raw).unwrap();
    let radial = normalize_vjp(&unit, norm, &unit).unwrap();
    assert!(radial.iter().all(|z| z.a.0 == 0.0 && z.b.0 == 0.0));
    let mut orthogonal = [amplitude(0.0, 0.0); DIM];
    orthogonal[0] = amplitude(1.0, 0.0);
    assert!(normalize_vjp(&unit, norm, &orthogonal).is_err());
}
