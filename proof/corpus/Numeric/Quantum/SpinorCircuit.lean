import Apeiron.Trichotomy.AnyRing
import Numeric.Quantum.Qubit

/-!
# Native five-wire circuit law map (item 120, arXiv:2508.17630 Fig.1 / §3.2)

Source: `nous/src/numeric/register/spinor.rs`, using `Cell::mul(Sigma::Elliptic, ...)`.
This file checks the exact real/complex denotation of that multiplication, the two-coordinate
Ry pair kernel, the Rz signs, Z-Y-Z chronological order, and a reversible ordered CNOT action
on a JOINT five-bit register. It does not replace the register with five Bloch vectors.

This is a mathematical law map, NOT an extraction/refinement proof for f64, sin_cos, the Rust
loop, normalization, adjoint differentiation, optimizer, allocation or codegen. Those boundaries
have independent executable numerical tests. In particular `RegisterRefinement`'s i64 theorem
is not a theorem about this approximate scalar. Standard axiom cone only.

## The exact boundary of these laws

Proved here, over the exact reals and the exact complex numbers: the elliptic cell
multiplication and its norm form denote the complex product and the complex norm squared; the
two-coordinate Ry kernel, the Rz signs and the Z-Y-Z chronological order agree with the
canonical unitaries `Numeric.Quantum.Qubit.ryU` and `Numeric.Quantum.Qubit.rzU`; the
unnormalized pair norm is invariant under Ry, under Rz and under Z-Y-Z; the five-bit index
carries 32 joint amplitudes; the two native control/target lists are the ones the register
executes; the joint Z readout equals the Hilbert-space Z expectation; the CNOT action is an
involution of the joint state that preserves the total norm; and the chronological fold order
is the one the register applies.

Not proved here, and not claimed anywhere else in this tree:

* the floating-point path: the register computes in `f64` over the `Rounded` carrier, whose own
  documentation says the canonical real/complex laws are not bit-exact laws of `f64`, and each
  rotation angle comes from `sin_cos`. This file states the exact real functions, so nothing
  here bounds the floating-point error of the executed circuit.
* normalization: `nous/src/numeric/register/spinor.rs::normalize` returns the unit state and
  its `Normalization` record, scaling by the largest component before the norm. No statement
  here is about it.
* adjoint differentiation: the analytic VJP of the five Z logits and the real-Euclidean VJP
  of the normalization are Rust code with no Lean counterpart.
* the optimizer: no statement here constrains any update rule.
* the compiler: rustc and LLVM code generation are outside every claim in this file.

The floating-point, normalization and adjoint boundaries are covered by the numerical tests in
`nous/tests/spinor.rs` (the chronological dense parity, the angle and the complex-input
gradients against independent dense finite differences, the normalization gradient and its
rejections, and the normalization VJP's float domain), not by a proof; the optimizer and the
compiler have neither a statement nor a test in this tree.

The extracted register body is a different module: `nous/src/numeric/register.rs`, whose
`word_stage_mul` root the bridge refines over `ZMod (2^64)` in exact integer arithmetic. No
body of `nous/src/numeric/register/spinor.rs` is in the extraction, so no theorem in this file
is a refinement of that Rust code.
-/
set_option linter.apeiron.notation false
set_option linter.apeiron.citation false

namespace Numeric.SpinorCircuit
open Apeiron.Trichotomy.AnyRing
open Numeric.Qubit

noncomputable section

/-- The two real slots of the native elliptic cell denote one complex amplitude. -/
def decode (z : RingCell ℝ) : ℂ := ⟨z.1, z.2⟩

theorem elliptic_mul_complex (z w : RingCell ℝ) :
    decode (ringMul (-1) z w) = decode z * decode w := by
  apply Complex.ext
  · change z.1 * w.1 + (-1) * z.2 * w.2 = z.1 * w.1 - z.2 * w.2
    ring
  · rfl

theorem elliptic_norm_complex (z : RingCell ℝ) :
    ringNormForm (-1) z = Complex.normSq (decode z) := by
  change z.1 ^ 2 - (-1) * z.2 ^ 2 = z.1 * z.1 + z.2 * z.2
  ring

/-- Exactly the two real elliptic-cell products executed for each span pair by Ry. -/
def ryNative (θ : ℝ) (ψ : ℂ × ℂ) : ℂ × ℂ :=
  let w : RingCell ℝ := (Real.cos (θ / 2), Real.sin (θ / 2))
  let re := ringMul (-1) w (ψ.1.re, ψ.2.re)
  let im := ringMul (-1) w (ψ.1.im, ψ.2.im)
  (decode (re.1, im.1), decode (re.2, im.2))

theorem ryNative_eq (θ : ℝ) (ψ : ℂ × ℂ) : ryNative θ ψ = ryU θ ψ := by
  apply Prod.ext <;> apply Complex.ext <;>
    simp only [ryNative, decode, ryU, Complex.mul_re, Complex.mul_im,
      Complex.add_re, Complex.add_im, Complex.sub_re, Complex.sub_im,
      Complex.ofReal_re, Complex.ofReal_im] <;> ring

/-- The low-bit amplitude has negative half-angle phase, the high-bit amplitude positive. -/
def rzNative (θ : ℝ) (ψ : ℂ × ℂ) : ℂ × ℂ :=
  (decode (Real.cos (θ / 2), -Real.sin (θ / 2)) * ψ.1,
   decode (Real.cos (θ / 2), Real.sin (θ / 2)) * ψ.2)

theorem rzNative_eq (θ : ℝ) (ψ : ℂ × ℂ) : rzNative θ ψ = rzU θ ψ := by
  have hn : decode (Real.cos (θ / 2), -Real.sin (θ / 2)) = phase (-(θ / 2)) := by
    apply Complex.ext <;> simp [decode, phase_re, phase_im]
  have hp : decode (Real.cos (θ / 2), Real.sin (θ / 2)) = phase (θ / 2) := by
    apply Complex.ext <;> simp [decode, phase_re, phase_im]
  simp [rzNative, rzU, hn, hp]

/-- Matrix notation Rz(mu1) Ry(mu2) Rz(mu3) executes mu3 first. -/
def zyzNative (mu1 mu2 mu3 : ℝ) (ψ : ℂ × ℂ) : ℂ × ℂ :=
  rzNative mu1 (ryNative mu2 (rzNative mu3 ψ))

theorem zyz_order (mu1 mu2 mu3 : ℝ) (ψ : ℂ × ℂ) :
    zyzNative mu1 mu2 mu3 ψ = rzU mu1 (ryU mu2 (rzU mu3 ψ)) := by
  simp [zyzNative, rzNative_eq, ryNative_eq]

/-- Unnormalized pair norm, retaining both quadratures. -/
def pairNorm (ψ : ℂ × ℂ) : ℝ := Complex.normSq ψ.1 + Complex.normSq ψ.2

theorem ry_norm (θ : ℝ) (ψ : ℂ × ℂ) : pairNorm (ryNative θ ψ) = pairNorm ψ := by
  rw [ryNative_eq]
  simp only [pairNorm, ryU, Complex.normSq_apply, Complex.add_re, Complex.add_im,
    Complex.sub_re, Complex.sub_im, Complex.mul_re, Complex.mul_im,
    Complex.ofReal_re, Complex.ofReal_im]
  linear_combination (ψ.1.re ^ 2 + ψ.1.im ^ 2 + ψ.2.re ^ 2 + ψ.2.im ^ 2) *
    Real.sin_sq_add_cos_sq (θ / 2)

theorem rz_norm (θ : ℝ) (ψ : ℂ × ℂ) : pairNorm (rzNative θ ψ) = pairNorm ψ := by
  simp only [pairNorm, rzNative, decode, Complex.normSq_apply, Complex.mul_re, Complex.mul_im]
  linear_combination (ψ.1.re ^ 2 + ψ.1.im ^ 2 + ψ.2.re ^ 2 + ψ.2.im ^ 2) *
    Real.sin_sq_add_cos_sq (θ / 2)

theorem zyz_norm (mu1 mu2 mu3 : ℝ) (ψ : ℂ × ℂ) :
    pairNorm (zyzNative mu1 mu2 mu3 ψ) = pairNorm ψ := by
  simp only [zyzNative, rz_norm, ry_norm]

/-- Five bits index 32 JOINT complex amplitudes; bit 0 is the native span-1 wire. -/
abbrev Bits := Fin 5 → Bool
abbrev JointState := Bits → ℂ

theorem joint_dimension : Fintype.card Bits = 32 := by norm_num [Bits]

/-- The exact control/target lists executed by the two native blocks. -/
def rangePairs (r : ℕ) : List (Fin 5 × Fin 5) :=
  (List.finRange 5).map (fun c => (c, ⟨(c.val + r) % 5, Nat.mod_lt _ (by decide)⟩))

theorem native_range_one : rangePairs 1 = [(0,1), (1,2), (2,3), (3,4), (4,0)] := rfl

theorem native_range_two : rangePairs 2 = [(0,2), (1,3), (2,4), (3,0), (4,1)] := rfl

/-- Native `read_z` is a sum over the full joint register, not independent Bloch vectors. -/
def jointZ (q : Fin 5) (ψ : JointState) : ℝ :=
  ∑ i, if i q then -Complex.normSq (ψ i) else Complex.normSq (ψ i)

def pauliZState (q : Fin 5) (ψ : JointState) : JointState :=
  fun i => if i q then -ψ i else ψ i

theorem density_inner (z : ℂ) : (star z * z).re = Complex.normSq z := by
  simp only [Complex.mul_re, Complex.star_def, Complex.conj_re, Complex.conj_im,
    Complex.normSq_apply]
  ring

/-- Sum of signed squared amplitudes equals the real Hilbert-space Z expectation. -/
theorem joint_z_expectation (q : Fin 5) (ψ : JointState) :
    jointZ q ψ = ∑ i, (star (ψ i) * pauliZState q ψ i).re := by
  unfold jointZ
  apply Finset.sum_congr rfl
  intro i _
  cases hb : i q <;> simp [pauliZState, hb, Complex.normSq_apply]

/-- The wire function, not independent single-wire states. CNOT toggles t iff c is true. -/
def cnotIndex (c t : Fin 5) (i : Bits) : Bits :=
  fun q => if q = t then Bool.xor (i t) (i c) else i q

theorem cnot_involutive (c t : Fin 5) (h : c ≠ t) : Function.Involutive (cnotIndex c t) := by
  intro i
  funext q
  by_cases hq : q = t
  · subst q
    cases hc : i c <;> cases ht : i t <;> simp [cnotIndex, h, hc, ht]
  · simp [cnotIndex, hq]

def cnotEquiv (c t : Fin 5) (h : c ≠ t) : Bits ≃ Bits :=
  (cnot_involutive c t h).toPerm

/-- The full joint-state permutation. -/
def cnotState (c t : Fin 5) (ψ : JointState) : JointState := ψ ∘ cnotIndex c t

theorem cnot_state_involutive (c t : Fin 5) (h : c ≠ t) (ψ : JointState) :
    cnotState c t (cnotState c t ψ) = ψ := by
  funext i
  simp [cnotState, cnot_involutive c t h i]

theorem cnot_total_norm (c t : Fin 5) (h : c ≠ t) (ψ : JointState) :
    ∑ i, Complex.normSq (cnotState c t ψ i) = ∑ i, Complex.normSq (ψ i) := by
  exact Equiv.sum_comp (cnotEquiv c t h) (fun i => Complex.normSq (ψ i))

/-- foldl fixes chronological CNOT order; generally it must not be reversed. -/
def orderedEntanglers (pairs : List (Fin 5 × Fin 5)) (ψ : JointState) : JointState :=
  pairs.foldl (fun state pair => cnotState pair.1 pair.2 state) ψ

theorem orderedEntanglers_cons (pair : Fin 5 × Fin 5) (rest : List (Fin 5 × Fin 5))
    (ψ : JointState) : orderedEntanglers (pair :: rest) ψ =
      orderedEntanglers rest (cnotState pair.1 pair.2 ψ) := rfl

end

/-- The same closed cone as AxiomAudit.Core, without importing the entire extraction bridge. -/
def spinorClosedAxioms : Lean.NameSet :=
  ({} : Lean.NameSet) |>.insert `propext |>.insert `Classical.choice |>.insert `Quot.sound

open Lean Elab Command in
elab "#spinor_audit " id:ident : command => do
  let cs ← liftCoreM <| realizeGlobalConstWithInfos id
  for c in cs do
    let axioms ← liftTermElabM <| Lean.collectAxioms c
    let bad := axioms.filter (fun a => !spinorClosedAxioms.contains a)
    if bad.isEmpty then
      logInfo m!"'{c}' depends on axioms: {axioms.toList}"
    else
      throwError m!"'{c}' has axioms outside the standard closed cone: {bad.toList}"

#spinor_audit elliptic_mul_complex
#spinor_audit elliptic_norm_complex
#spinor_audit ryNative_eq
#spinor_audit rzNative_eq
#spinor_audit zyz_order
#spinor_audit ry_norm
#spinor_audit rz_norm
#spinor_audit zyz_norm
#spinor_audit joint_dimension
#spinor_audit native_range_one
#spinor_audit native_range_two
#spinor_audit density_inner
#spinor_audit joint_z_expectation
#spinor_audit cnot_involutive
#spinor_audit cnot_state_involutive
#spinor_audit cnot_total_norm
#spinor_audit orderedEntanglers_cons
end Numeric.SpinorCircuit
