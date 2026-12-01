//! Joint five-wire complex register, not a tensor product of single-wire states.
//!
//! This is the floating-point extension of [`super::stage_mul`]'s span/bit convention.
//! Amplitudes are the actual [`Cell`] at [`Sigma::Elliptic`]. `Rounded` makes the
//! IEEE-754 boundary explicit: the canonical real/complex laws are not bit-exact laws of f64.
//! The mapping is in `proof/corpus/Numeric/Quantum/SpinorCircuit.lean`.

use crate::cell::{Cell, Sigma};
use crate::scalar::Ring;

pub const WIRES: usize = 5;
pub const DIM: usize = 1 << WIRES;
pub const BLOCKS: usize = 2;
pub const ANGLES: usize = BLOCKS * WIRES * 3;

/// Approximate scalar for the existing cell API; no exact ring-law claim.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Rounded(pub f64);

impl Ring for Rounded {
    const ZERO: Self = Self(0.0);
    const ONE: Self = Self(1.0);
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0)
    }
    fn mul(self, other: Self) -> Self {
        Self(self.0 * other.0)
    }
    #[allow(clippy::cast_precision_loss)]
    fn from_i64(value: i64) -> Self {
        Self(value as f64)
    }
}

pub type Amplitude = Cell<Rounded>;
pub type State = [Amplitude; DIM];

#[must_use]
pub const fn amplitude(re: f64, im: f64) -> Amplitude {
    Cell {
        a: Rounded(re),
        b: Rounded(im),
    }
}
#[must_use]
pub fn scale(z: Amplitude, s: f64) -> Amplitude {
    amplitude(z.a.0 * s, z.b.0 * s)
}
#[must_use]
pub fn norm_sq(z: Amplitude) -> f64 {
    z.norm_form(Sigma::Elliptic).0
}
fn product(z: Amplitude, w: Amplitude) -> Amplitude {
    z.mul(Sigma::Elliptic, w)
}
fn inner_re(z: Amplitude, w: Amplitude) -> f64 {
    z.a.0 * w.a.0 + z.b.0 * w.b.0
}

/// Reject zero, overflowed or nonfinite norm instead of silently choosing a basis state.
/// O(DIM) time, O(DIM) output, with DIM=32 complex amplitudes.
pub fn normalize(input: &State) -> Result<(State, f64), &'static str> {
    let norm = input.iter().map(|&z| norm_sq(z)).sum::<f64>().sqrt();
    if !norm.is_finite() || norm <= 1e-150 {
        return Err("nonfinite or zero spinor norm");
    }
    Ok((input.map(|z| scale(z, 1.0 / norm)), norm))
}

/// VJP of complex normalization under the real Euclidean inner product.
/// O(DIM) time and output space; `unit` is the output of `normalize`, `norm` its second return.
#[must_use]
pub fn normalize_vjp(unit: &State, norm: f64, grad: &State) -> State {
    let radial = unit
        .iter()
        .zip(grad)
        .map(|(&z, &g)| inner_re(z, g))
        .sum::<f64>();
    std::array::from_fn(|i| scale(grad[i].add(scale(unit[i], -radial)), 1.0 / norm))
}

#[derive(Debug, Clone, Copy)]
enum Gate {
    Z(usize, usize),
    Y(usize, usize),
    Cnot(usize, usize),
}

/// Fixed Fig.1-style circuit: two blocks, ranges [1,2], one execution, five Z outputs.
/// `angles[block*15+wire*3+mu]` names [mu1,mu2,mu3] in Rz(mu1) Ry(mu2) Rz(mu3).
/// Each wire therefore executes mu3, mu2, mu1; then chronological CNOT controls 0..4.
/// Wire 0 is the least significant bit (span 1), unlike some reference libraries' wire labels.
#[derive(Debug, Clone)]
pub struct Circuit {
    pub angles: [f64; ANGLES],
}

impl Circuit {
    pub fn new(angles: [f64; ANGLES]) -> Result<Self, &'static str> {
        if angles.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite circuit angle");
        }
        Ok(Self { angles })
    }

    fn gates() -> impl DoubleEndedIterator<Item = Gate> + ExactSizeIterator {
        let mut gates = Vec::with_capacity(BLOCKS * (3 * WIRES + WIRES));
        for block in 0..BLOCKS {
            for wire in 0..WIRES {
                let k = block * WIRES * 3 + wire * 3;
                gates.extend([Gate::Z(wire, k + 2), Gate::Y(wire, k + 1), Gate::Z(wire, k)]);
            }
            for control in 0..WIRES {
                gates.push(Gate::Cnot(control, (control + block + 1) % WIRES));
            }
        }
        gates.into_iter()
    }

    /// O(BLOCKS*WIRES*DIM) scalar work, O(DIM) output, no factorization of the state.
    #[must_use]
    pub fn evolve(&self, input: &State) -> State {
        let mut state = *input;
        for gate in Self::gates() {
            self.apply(&mut state, gate, false);
        }
        state
    }

    /// Z_q = sum_i (-1)^bit_q(i) |psi_i|^2, without renormalizing or dropping phase.
    /// O(WIRES*DIM) time, O(WIRES) output.
    #[must_use]
    pub fn read_z(state: &State) -> [f64; WIRES] {
        std::array::from_fn(|q| {
            state
                .iter()
                .enumerate()
                .map(|(i, &z)| {
                    if i & (1 << q) == 0 {
                        norm_sq(z)
                    } else {
                        -norm_sq(z)
                    }
                })
                .sum()
        })
    }

    /// Analytic adjoint VJP of all five Z logits. Input need not be a product or real state.
    /// O(BLOCKS*WIRES*DIM) time/space (one state per elementary gate in the tape).
    /// Returned complex input gradient is (dL/dRe, dL/dIm), not a Wirtinger derivative.
    #[must_use]
    pub fn vjp(&self, input: &State, cotangent: &[f64; WIRES]) -> ([f64; ANGLES], State) {
        let mut tape = Vec::with_capacity(BLOCKS * WIRES * 4 + 1);
        tape.push(*input);
        for gate in Self::gates() {
            let mut next = *tape.last().expect("input on tape");
            self.apply(&mut next, gate, false);
            tape.push(next);
        }
        let output = tape.last().expect("output on tape");
        let mut adjoint: State = std::array::from_fn(|i| {
            let weight: f64 = cotangent
                .iter()
                .enumerate()
                .map(|(q, &g)| if i & (1 << q) == 0 { g } else { -g })
                .sum();
            scale(output[i], weight)
        });
        let mut gradient = [0.0; ANGLES];
        for (step, gate) in Self::gates().enumerate().rev() {
            match gate {
                Gate::Z(q, k) => {
                    gradient[k] = (0..DIM)
                        .map(|i| {
                            let sign = if i & (1 << q) == 0 { -0.5 } else { 0.5 };
                            let derivative = product(tape[step + 1][i], amplitude(0.0, sign));
                            2.0 * inner_re(adjoint[i], derivative)
                        })
                        .sum();
                }
                Gate::Y(q, k) => {
                    let (s, c) = (self.angles[k] * 0.5).sin_cos();
                    let span = 1 << q;
                    for lo in 0..DIM {
                        if lo & span != 0 {
                            continue;
                        }
                        let hi = lo + span;
                        let a = tape[step][lo];
                        let b = tape[step][hi];
                        let da = scale(a, -0.5 * s).add(scale(b, -0.5 * c));
                        let db = scale(a, 0.5 * c).add(scale(b, -0.5 * s));
                        gradient[k] +=
                            2.0 * (inner_re(adjoint[lo], da) + inner_re(adjoint[hi], db));
                    }
                }
                Gate::Cnot(_, _) => {}
            }
            self.apply(&mut adjoint, gate, true);
        }
        (gradient, adjoint.map(|z| scale(z, 2.0)))
    }

    fn apply(&self, state: &mut State, gate: Gate, inverse: bool) {
        let direction = if inverse { -1.0 } else { 1.0 };
        match gate {
            Gate::Z(q, k) => {
                let (s, c) = (direction * self.angles[k] * 0.5).sin_cos();
                for (i, z) in state.iter_mut().enumerate() {
                    *z = product(*z, amplitude(c, if i & (1 << q) == 0 { -s } else { s }));
                }
            }
            Gate::Y(q, k) => {
                let (s, c) = (direction * self.angles[k] * 0.5).sin_cos();
                let span = 1 << q;
                for lo in 0..DIM {
                    if lo & span != 0 {
                        continue;
                    }
                    let hi = lo + span;
                    let a = state[lo];
                    let b = state[hi];
                    // The existing elliptic cell map, on real and imaginary coordinates separately.
                    let re =
                        Cell::new(Rounded(c), Rounded(s)).mul(Sigma::Elliptic, Cell::new(a.a, b.a));
                    let im =
                        Cell::new(Rounded(c), Rounded(s)).mul(Sigma::Elliptic, Cell::new(a.b, b.b));
                    state[lo] = Cell { a: re.a, b: im.a };
                    state[hi] = Cell { a: re.b, b: im.b };
                }
            }
            Gate::Cnot(control, target) => {
                for i in 0..DIM {
                    if i & (1 << control) != 0 && i & (1 << target) == 0 {
                        state.swap(i, i ^ (1 << target));
                    }
                }
            }
        }
    }
}
