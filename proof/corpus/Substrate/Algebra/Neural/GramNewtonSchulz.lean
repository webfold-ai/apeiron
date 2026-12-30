import Mathlib.Algebra.Group.Commute.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic.Ring

/-!
# Gram Newton-Schulz: the iterate is a multiplier times the input

@name Gram Newton-Schulz, Theorem 1
@child Tri Dao's Gram Newton-Schulz iterates on the Gram matrix `X Xᵀ` in place of the
  rectangular `X`. The scalar core is Theorem 1 of
  `https://tridao.me/blog/2026/gram-newton-schulz/`: writing each odd polynomial as
  `p_t(x) = x h_t(x²)`, the composition `p_T ∘ ⋯ ∘ p_1` is multiplication by a scalar `q_T`
  that follows the Gram iteration `r_0 = x²`, `z_t = h_t(r_{t-1})`, `r_t = r_{t-1} z_t²`,
  `q_t = q_{t-1} z_t`. This file proves the invariant the blog's induction establishes:
  the intermediate iterate `x_t = (p_t ∘ ⋯ ∘ p_1)(x)` satisfies `x_t = q_t x` and
  `r_t = x_t²`. The paper indexes its steps from one; this file indexes `h` from zero, so
  `gramQ (t + 1)` reads `h t`, the `t`-th step in the local numbering.
@scientist `gramX_eq_gramQ_mul` is Theorem 1 in invariant form. `gramR_eq_gramX_sq` is the
  squared invariant, which makes the Gram iterate a function of the iterate itself and turns
  `gramX_succ` into the statement that `gramX` composes `p t y = y * h t (y ^ 2)`. The
  elimination `gramQ_mul_eq_one_of_gramX_eq_one` and its square form
  `gramQ_sq_mul_sq_eq_one` are the algebraic content of the blog's convergence remark: at a
  fixed point of the iteration the multiplier is the inverse of the input, so `q_t` approaches
  `(x²)^{-1/2}`. `cubic_eq` identifies the quintic `a x + b x³ + c x⁵` with
  `x h(x²)` for `h(y) = a + b y + c y²`, which is the shape the paper's coefficients take.
  No analysis is done: the theorems are identities in a commutative semiring, and the
  convergence of a particular polynomial sequence is not proved.
@engineer The three sequences are structural recursions on `ℕ` over an arbitrary commutative
  semiring, so they apply to real scalars, to the eigenvalues of the Gram matrix, and to any
  commutative coefficient ring. The hypotheses of the invariant theorems are only the
  semiring laws; the fixed-point corollary takes `gramX h x t = 1` as an explicit hypothesis
  rather than deriving it from a convergence argument. The matrix lift is the same recursion
  over `Matrix n n R` and carries the commutation hypotheses the noncommutative product needs;
  it is the form Algorithm 2 runs.
@next The analytic half is absent: this file does not prove that a chosen coefficient sequence
  makes `gramX h x t` approach one, so the inverse-square-root limit `q_t → (x²)^{-1/2}` is
  not a theorem here. The paper's stability claims (spurious negative eigenvalues, eigenvector
  drift, the restart schedule) are numerical and are not formalised. On the matrix side the
  lift assumes `Z t` commutes with `X` and that the `Z t` commute with each other; the paper's
  `Z_t` are polynomials in `R_{t-1} = X_t X_tᵀ`, and deriving those commutations from the
  polynomial shape is a separate obligation.
-/

noncomputable section

namespace Sanguine
namespace GramNewtonSchulz

variable {K : Type*} [CommSemiring K]

/-- The Gram iterate `r_t`: `r_0 = x * x` and `r_{t+1} = r_t * (h_t r_t) ^ 2`. -/
def gramR (h : ℕ → K → K) (x : K) : ℕ → K
  | 0 => x * x
  | t + 1 => gramR h x t * (h t (gramR h x t)) ^ 2

/-- The multiplier iterate `q_t`: `q_0 = 1` and `q_{t+1} = q_t * h_t r_t`. -/
def gramQ (h : ℕ → K → K) (x : K) : ℕ → K
  | 0 => 1
  | t + 1 => gramQ h x t * h t (gramR h x t)

/-- The composed iterate `x_t`: `x_0 = x` and `x_{t+1} = x_t * h_t r_t`, i.e. the composition
    of `p t y = y * h t (y ^ 2)`. -/
def gramX (h : ℕ → K → K) (x : K) : ℕ → K
  | 0 => x
  | t + 1 => gramX h x t * h t (gramR h x t)

/-- **Theorem 1, invariant form.** The composed iterate is the multiplier times the input:
    `x_t = q_t x` for every `t`. This is the induction the blog's proof carries, and it is the
    step that lets the Gram recursion compute the composed polynomial without forming the
    intermediate matrices. -/
theorem gramX_eq_gramQ_mul (h : ℕ → K → K) (x : K) (t : ℕ) :
    gramX h x t = gramQ h x t * x := by
  induction t with
  | zero => simp [gramX, gramQ]
  | succ t ih =>
    simp only [gramX, gramQ]
    rw [ih]
    ring

/-- **The Gram iterate is the square of the iterate.** `r_t = x_t ^ 2` for every `t`. This is
    the second invariant of the blog's induction; it is what lets `gramX` read `r_t` as
    `(x_t) ^ 2` and therefore compose the scalar polynomials without a separate Gram sequence. -/
theorem gramR_eq_gramX_sq (h : ℕ → K → K) (x : K) (t : ℕ) :
    gramR h x t = (gramX h x t) ^ 2 := by
  induction t with
  | zero => simp [gramR, gramX, pow_two]
  | succ t ih =>
    simp only [gramR, gramX]
    rw [ih, mul_pow]

/-- **The iterate composes the scalar polynomials.** With `r_t = (x_t) ^ 2`, one step is
    `x_{t+1} = x_t * h_t ((x_t) ^ 2)`, which is exactly `p_t x_t` for
    `p_t y = y * h_t (y ^ 2)`. So `gramX` is the composition `p_T ∘ ⋯ ∘ p_1` applied to `x`,
    and the statement is the bridge between the paper's polynomial form and the Gram form. -/
theorem gramX_succ (h : ℕ → K → K) (x : K) (t : ℕ) :
    gramX h x (t + 1) = gramX h x t * h t ((gramX h x t) ^ 2) := by
  simp only [gramX]
  rw [gramR_eq_gramX_sq]

/-- **At a converged iterate the multiplier is the inverse.** If `x_t = 1`, then
    `q_t * x = 1`. The blog's Theorem 1 identifies `q_t` with `x_t / x`; at a fixed point of
    the polynomial iteration that ratio is the inverse of the input, so the identity is the
    algebraic content of the convergence claim `q_t → (x ^ 2) ^ (-1/2)`. -/
theorem gramQ_mul_eq_one_of_gramX_eq_one (h : ℕ → K → K) (x : K) (t : ℕ)
    (ht : gramX h x t = 1) : gramQ h x t * x = 1 := by
  rw [← gramX_eq_gramQ_mul h x t, ht]

/-- **The square form of the inverse identity.** At a converged iterate the multiplier and the
    input square to one: `q_t ^ 2 * x ^ 2 = 1`. This is `gramQ_mul_eq_one_of_gramX_eq_one`
    squared, written in the form the Gram matrix iteration reads, where `x ^ 2` is the initial
    Gram diagonal. -/
theorem gramQ_sq_mul_sq_eq_one (h : ℕ → K → K) (x : K) (t : ℕ)
    (ht : gramX h x t = 1) : (gramQ h x t) ^ 2 * x ^ 2 = 1 := by
  have h1 : gramQ h x t * x = 1 := gramQ_mul_eq_one_of_gramX_eq_one h x t ht
  calc
    (gramQ h x t) ^ 2 * x ^ 2 = (gramQ h x t * x) ^ 2 := by ring
    _ = 1 := by simp [h1]

/-- **The quintic is a scalar polynomial in `x ^ 2`.** `x * (a + b * x² + c * (x²)²)` is
    `a x + b x³ + c x⁵`. The paper's `p_t` is exactly this quintic, so `h_t(y) = a + b y + c y²`
    and the Gram iteration never needs the odd polynomial explicitly. -/
theorem cubic_eq (a b c y : K) :
    y * (a + b * (y * y) + c * (y * y) ^ 2) = a * y + b * y ^ 3 + c * y ^ 5 := by
  ring

-- ═══════════════════════════════════════════════════════════════════
-- §2. THE MATRIX LIFT — Algorithm 2 over a noncommutative matrix ring
-- ═══════════════════════════════════════════════════════════════════

variable {n : Type*} [Fintype n] [DecidableEq n] {R : Type*} [CommRing R]

/-- The matrix Gram iterate `R_t`: `R_0 = X * X` and `R_{t+1} = Z_t * R_t * Z_t`. This is the
    sequence Algorithm 2 tracks, and it is the lift of `gramR` when the `Z_t` commute with
    everything the product touches. -/
def gramRMat (Z : ℕ → Matrix n n R) (X : Matrix n n R) : ℕ → Matrix n n R
  | 0 => X * X
  | t + 1 => Z t * gramRMat Z X t * Z t

/-- The matrix multiplier iterate `Q_t`: `Q_0 = 1` and `Q_{t+1} = Q_t * Z_t`. -/
def gramQMat (Z : ℕ → Matrix n n R) : ℕ → Matrix n n R
  | 0 => 1
  | t + 1 => gramQMat Z t * Z t

/-- The matrix composed iterate `X_t`: `X_0 = X` and `X_{t+1} = X_t * Z_t`. -/
def gramXMat (Z : ℕ → Matrix n n R) (X : Matrix n n R) : ℕ → Matrix n n R
  | 0 => X
  | t + 1 => gramXMat Z X t * Z t

/-- **The matrix iterate is the matrix multiplier times the input.** If every `Z_t` commutes
    with `X`, then `X_t = Q_t X`. This is the matrix form of `gramX_eq_gramQ_mul`; it is where
    the noncommutative product needs the commutation hypothesis, which the scalar case gets
    from `CommSemiring` for free. -/
theorem gramXMat_eq_gramQMat_mul (Z : ℕ → Matrix n n R) (X : Matrix n n R)
    (hZX : ∀ t, Commute (Z t) X) (t : ℕ) :
    gramXMat Z X t = gramQMat Z t * X := by
  induction t with
  | zero => simp [gramXMat, gramQMat]
  | succ t ih =>
    simp only [gramXMat, gramQMat]
    rw [ih, mul_assoc, mul_assoc, ← (hZX t).eq]

omit [DecidableEq n] in
/-- **The matrix Gram iterate is the square of the matrix iterate.** If the `Z_t` commute with
    `X` and with each other, then `R_t = X_t * X_t` for every `t`. This is the matrix form of
    `gramR_eq_gramX_sq`; the extra hypothesis is exactly what lets `Z_t` pass the intermediate
    product, since matrix multiplication does not commute. -/
theorem gramRMat_eq_gramXMat_mul (Z : ℕ → Matrix n n R) (X : Matrix n n R)
    (hZX : ∀ t, Commute (Z t) X) (hZZ : ∀ t s, Commute (Z t) (Z s)) (t : ℕ) :
    gramRMat Z X t = gramXMat Z X t * gramXMat Z X t := by
  have hcomm : ∀ t s, Commute (Z t) (gramXMat Z X s) := by
    intro t s
    induction s with
    | zero => simpa [gramXMat] using hZX t
    | succ s ih => simpa [gramXMat] using ih.mul_right (hZZ t s)
  induction t with
  | zero => simp [gramRMat, gramXMat]
  | succ t ih =>
    simp only [gramRMat, gramXMat]
    rw [ih]
    calc
      Z t * (gramXMat Z X t * gramXMat Z X t) * Z t
          = (Z t * gramXMat Z X t) * (gramXMat Z X t * Z t) := by
            rw [← mul_assoc (Z t) (gramXMat Z X t) (gramXMat Z X t),
              mul_assoc (Z t * gramXMat Z X t) (gramXMat Z X t) (Z t)]
      _ = (gramXMat Z X t * Z t) * (gramXMat Z X t * Z t) := by
            rw [(hcomm t t).eq]

end GramNewtonSchulz
end Sanguine
