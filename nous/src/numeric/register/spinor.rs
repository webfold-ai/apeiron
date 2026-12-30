//! Joint five-wire complex register, not a tensor product of single-wire states.
//!
//! This is the floating-point extension of [`super::stage_mul`]'s span/bit convention.
//! Amplitudes are the actual [`Cell`] at [`Sigma::Elliptic`]. `Rounded` makes the
//! IEEE-754 boundary explicit: the canonical real/complex laws are not bit-exact laws of f64.
//! The mapping is in `proof/corpus/Numeric/Quantum/SpinorCircuit.lean`.

use apeiron::cell::{Cell, Sigma};
use apeiron::scalar::Ring;

/// Number of wires in the register.
pub const WIRES: usize = 5;
/// Number of joint computational basis states.
pub const DIM: usize = 1 << WIRES;
/// Number of rotation and entanglement blocks.
pub const BLOCKS: usize = 2;
/// Three angles per wire per block.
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
    #[expect(
        clippy::cast_precision_loss,
        reason = "The trait's `i64` -> `Self` direction is the caller's declared intent; `Rounded` is an \
                  approximate scalar with no exact ring-law claim, so the precision above 2^53 is \
                  outside the claimed domain."
    )]
    fn from_i64(value: i64) -> Self {
        Self(value as f64)
    }
}

/// Real and imaginary components of one basis amplitude.
pub type Amplitude = Cell<Rounded>;
/// Joint amplitudes indexed by the little-endian wire bits.
pub type State = [Amplitude; DIM];

/// Create a complex amplitude from its real and imaginary components.
#[must_use]
pub const fn amplitude(re: f64, im: f64) -> Amplitude {
    Cell {
        a: Rounded(re),
        b: Rounded(im),
    }
}
/// Multiply both components by a real scalar.
#[must_use]
pub fn scale(z: Amplitude, s: f64) -> Amplitude {
    amplitude(z.a.0 * s, z.b.0 * s)
}
/// Squared magnitude in the elliptic algebra.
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

/// A factored norm: the product need not be representable as one f64.
/// Constructed only by `normalize`; use it with that call's unit state.
#[derive(Debug, Clone, Copy)]
pub struct Normalization {
    max_component: f64,
    scaled_norm: f64,
}

/// Scale before squaring. Every finite nonzero input has a representable direction,
/// even when its scalar norm overflows or its squared components underflow.
/// O(DIM) time/output space, with DIM=32 complex amplitudes. Only zero/nonfinite inputs fail.
///
/// # Errors
///
/// Returns `Err` when a component is not finite, and when every component is zero, so
/// the norm has no direction to scale by.
pub fn normalize(input: &State) -> Result<(State, Normalization), &'static str> {
    if input
        .iter()
        .any(|z| !z.a.0.is_finite() || !z.b.0.is_finite())
    {
        return Err("nonfinite spinor component");
    }
    let max_component = input
        .iter()
        .map(|z| z.a.0.abs().max(z.b.0.abs()))
        .fold(0.0, f64::max);
    if max_component == 0.0 {
        return Err("zero spinor norm");
    }
    let scaled = input.map(|z| amplitude(z.a.0 / max_component, z.b.0 / max_component));
    let scaled_norm = scaled.iter().map(|&z| norm_sq(z)).sum::<f64>().sqrt();
    Ok((
        scaled.map(|z| amplitude(z.a.0 / scaled_norm, z.b.0 / scaled_norm)),
        Normalization {
            max_component,
            scaled_norm,
        },
    ))
}

// O(1): exact power-of-two separation, including subnormals, without an overflowing reciprocal.
fn fraction_exponent(value: f64) -> (f64, i32) {
    let (value, correction) = if value.abs() < f64::MIN_POSITIVE {
        (value * 18_014_398_509_481_984.0, 54)
    } else {
        (value, 0)
    };
    let bits = value.to_bits();
    let exponent = i32::try_from((bits >> 52) & 0x7ff).expect("11-bit exponent");
    let fraction = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (1022_u64 << 52));
    (fraction, exponent - 1022 - correction)
}

fn power_of_two(exponent: i32) -> f64 {
    f64::from_bits(u64::try_from(exponent + 1023).expect("normal exponent") << 52)
}

// O(1): the mantissa here is bounded by two. Round into subnormals only at the final multiply.
fn compose_scaled(mantissa: f64, exponent: i32) -> f64 {
    if exponent > 1023 {
        if exponent > 2046 {
            return f64::INFINITY.copysign(mantissa);
        }
        (mantissa * power_of_two(exponent - 1023)) * power_of_two(1023)
    } else if exponent < -1022 {
        if exponent < -1076 {
            return 0.0_f64.copysign(mantissa);
        }
        (mantissa * power_of_two(exponent + 1074)) * f64::from_bits(1)
    } else {
        mantissa * power_of_two(exponent)
    }
}

/// Real-Euclidean VJP. `unit` and `norm` must come from the same `normalize` call.
/// O(DIM) time/output space. Finite cotangents are scaled before the radial dot product;
/// an unrepresentable f64 derivative is an explicit error, not NaN from 0*infinity.
///
/// # Errors
///
/// Returns `Err` when a component of `unit` or `grad` is not finite, and when the
/// gradient does not fit a finite `f64`.
pub fn normalize_vjp(
    unit: &State,
    norm: Normalization,
    grad: &State,
) -> Result<State, &'static str> {
    if unit
        .iter()
        .chain(grad)
        .any(|z| !z.a.0.is_finite() || !z.b.0.is_finite())
    {
        return Err("nonfinite normalization VJP input");
    }
    let grad_scale = grad
        .iter()
        .map(|z| z.a.0.abs().max(z.b.0.abs()))
        .fold(0.0, f64::max);
    if grad_scale == 0.0 {
        return Ok([amplitude(0.0, 0.0); DIM]);
    }
    let g = grad.map(|z| amplitude(z.a.0 / grad_scale, z.b.0 / grad_scale));
    let radial = unit
        .iter()
        .zip(&g)
        .map(|(&z, &g)| inner_re(z, g))
        .sum::<f64>();
    let (gm, ge) = fraction_exponent(grad_scale);
    let (nm, ne) = fraction_exponent(norm.max_component);
    let factor = gm / nm / norm.scaled_norm;
    let component = |value: f64| {
        if value == 0.0 {
            return value;
        }
        let (fraction, exponent) = fraction_exponent(value);
        compose_scaled(fraction * factor, exponent + ge - ne)
    };
    let output = std::array::from_fn(|i| {
        amplitude(
            component(g[i].a.0 - unit[i].a.0 * radial),
            component(g[i].b.0 - unit[i].b.0 * radial),
        )
    });
    if output
        .iter()
        .any(|z| !z.a.0.is_finite() || !z.b.0.is_finite())
    {
        return Err("normalization VJP exceeds finite f64");
    }
    Ok(output)
}

#[derive(Debug, Clone, Copy)]
enum Gate {
    Z(usize, usize),
    Y(usize, usize),
    Cnot(usize, usize),
}

/// Fixed Fig.1-style circuit: two blocks, ranges [1,2], one execution, five Z outputs.
/// `angles[block*15+wire*3+mu]` names `[mu1,mu2,mu3]` in Rz(mu1) Ry(mu2) Rz(mu3).
/// Each wire therefore executes mu3, mu2, mu1; then chronological CNOT controls 0..4.
/// Wire 0 is the least significant bit (span 1), unlike some reference libraries' wire labels.
#[derive(Debug, Clone)]
pub struct Circuit {
    /// Rotation angles in block, wire and Euler angle order.
    pub angles: [f64; ANGLES],
}

impl Circuit {
    /// Build a circuit from finite angles, rejecting infinities and NaNs.
    ///
    /// # Errors
    ///
    /// Returns `Err` when any angle is not finite.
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

    /// `Z_q` = `sum_i` `(-1)^bit_q(i)` `|psi_i|^2`, without renormalizing or dropping phase.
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
    ///
    /// # Panics
    ///
    /// Panics when the gate tape is empty. The tape holds the input before the first gate
    /// is applied, so it never is.
    #[must_use]
    #[expect(
        clippy::many_single_char_names,
        reason = "the wire and angle indices (`q`, `k`) and the amplitude letters are the circuit \
                  notation; a longer name would hide the index it names"
    )]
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

    #[expect(
        clippy::many_single_char_names,
        reason = "the wire and angle indices (`q`, `k`) and the amplitude letters are the circuit \
                  notation; a longer name would hide the index it names"
    )]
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
