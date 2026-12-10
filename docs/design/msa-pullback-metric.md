# MSA: the pullback metric and the spectral ratio, in apeiron's terms

| | |
|---|---|
| Orca item | 358 |
| Operately task | `metric-similarity-arxiv-F1T3EefjlxAQD6cAEis32l` |
| Source | Cayco-Gajic, N. A. and Pellegrino, A. "Geometry-aware similarity metrics for neural representations on Riemannian and statistical manifolds." arXiv:2603.28764v2, 7 Nov 2026. https://arxiv.org/abs/2603.28764 |
| Status | **design note**. No code, no kernel, no benchmark was written or run for it. Every "exists" row names a file and line; every "NOT-IMPL" row is the house tag for a primitive that does not exist yet. |

This note does three things: it writes the paper's two objects in the vocabulary this repository
uses for its arithmetic, it states the paper's torus task as a candidate benchmark design, and it
names the primitives that exist and the ones that do not, with what a Jacobian Gram product on the
GPU path would take.

## 1. The object

The paper's pullback metric at a point `p` of an `m`-dimensional input manifold is the Gram matrix
of the Jacobian:

```
G(p) = J(p)ᵀ J(p) ∈ R^{m×m},   J(p) = ∂(φ ∘ ψ)/∂p
```

In this repository's terms: `J` is a matrix of Q32.32 words, and `G` is the **exact Gram** of its
columns, which is what `syrk` / `wsyrk` computes (`src/learn/solve/syrk.rs:317`). `G` is symmetric
and, on an immersion, positive definite: it has a Cholesky factor `G = LLᵀ` (`chol_factor`,
`src/learn/solve/chol.rs:469`) and an SPD solve (`chol_solve`, `src/learn/solve/chol.rs:878`). The
paper's `m` is the dimension of the input manifold, not the hidden width; for the torus `m = 2`,
and with time as a separate coordinate the input-time manifold is `m + 1 = 3`-dimensional with a
`3 × 3` pullback metric (App. A1.8 of the paper).

The distance between two such metrics is the **spectral ratio** of the pencil `(G, G′)`:

```
G v = λ G′ v,      λ₁ ≥ … ≥ λ_m > 0,
d_SR(G, G′) = sqrt(1 − λ_m/λ₁) ∈ [0, 1]
```

(Definition 2.1 of the paper). The pencil's eigenvalues are the ordinary eigenvalues of
`L⁻¹ G L⁻ᵀ` with `G′ = LLᵀ`, so the Cholesky factor is the reduction. What we do not have is the
solve of that pencil: `top_eigh` (`src/learn/solve/eig.rs:840`) returns the top `r` eigenpairs of one
symmetric PSD matrix, and the SR needs both ends of the spectrum. In the language of the book, the
**cone** diagnostic (`Σ_{i≤r} λ_i² / ‖G‖_F²`) is a one-matrix summary; the SR is a two-matrix ratio.

Two properties of the paper's object matter for this stack. First, `d_SR` is scale invariant
(`d_SR(sG, G′) = d_SR(G, G′)`, App. A1.2), so it depends on the *shape* of the pencil, not the carrier
width: a Q32.32 `G` and its f32 estimate are compared on equal terms if their normalised spectra
agree. Second, it is a **pseudodistance** (Remark A1): `d_SR = 0` does not imply `G = G′`. A zero is
not a certificate of equal geometry.

## 2. The torus task as a candidate benchmark design

The paper's §3.2 trains two models on the two-torus `T² = S¹ × S¹`:

- **Input** `u(t) = [cos θ(t), sin θ(t)]` in two input windows, plus a Go pulse; `θ₁, θ₂` are the two
  angles. The design's concrete form is
  `u(t) = (cos θ₁, sin θ₁, cos θ₂, sin θ₂, go)` with the two angles presented in sequence and the go
  cue at the end of a variable delay (paper App. A3.3).
- **Models**: a vanilla RNN `ẋ = −x + A tanh(x) + Bu`, and a two-block SSM
  `ẋ^(i) = A^(i)x^(i) + B^(i)u^(i)` with HiPPO initialisation and a nonlinearity plus residual
  between blocks (`Normal LegS`, paper App. A3.3).
- **Measures**: (i) over-time MSA **within** one model, `d_SR(G(p,t), G(p,t′))` at fixed `p`; (ii)
  MSA **between** models on the input-time manifold, where `G` is `3 × 3`; (iii) the same comparisons
  through RSA (geometry) and DSA (dynamics) as controls.

For this stack the task is attractive because the DeltaNet mixer is exactly the paper's model class
`S_t = A_t S_{t−1} + B_t`: the state after a chunk is affine in the entry state,
`S ↦ a·S + b`, with `a = ∏ α_t(I − β_t k_t k_tᵀ)` (`delta_chunk_pair`, `src/engine/mixer.rs:1981`,
documented at `:1900-1965`). At the served geometry, per head `dk = dv = 128` (`head_dim`, read
from `ssm.state_size`; `webfold-ai/omnigenous`
`serving/peregrine/src/serve/model/deltanet.rs:65`), a trained vs untrained comparison and an RNN
control is a direct reuse of the paper's design. What is
missing is the derivative of the state with respect to `θ`, not the state itself.

## 3. Primitives that exist

| primitive | where | what it gives MSA |
|---|---|---|
| exact Gram of a matrix | `syrk` / `wsyrk`, `src/learn/solve/syrk.rs:317` | `G = JᵀJ` once `J` exists, exactly in `i64` |
| SPD Cholesky factor and solve | `chol_factor`, `src/learn/solve/chol.rs:469`; `chol_solve`, `:878` | the reduction of the pencil to a symmetric eigenproblem |
| top-`r` symmetric eigenpairs (Q32.32) | `top_eigh`, `src/learn/solve/eig.rs:840` | `λ₁` (and the cone diagnostic) |
| DeltaNet chunk state, its linear part, composition and readout correction | `delta_head_chunk`, `src/engine/mixer.rs:1757`; `delta_chunk_pair`, `:1981`; `delta_chunk_compose`, `:2061`; `delta_readout_correct`, `:2166` | the forward state map `S_t(θ)` and its affine composition |
| served DeltaNet chunk | `webfold-ai/omnigenous` `serving/peregrine/src/serve/model/deltanet.rs:358`; the step at `:134` | the same object on the serving path |
| routed MoE FFN | `route_topk`, `src/engine/ops/moe.rs:234`; `moe_topk_module`, `src/gpu/nn/moe.rs:41` | nothing for MSA directly: routing is piecewise |
| whole-model backward for a scalar loss (attention schedule) | `backward`, `src/learn/grad/model.rs:651` | a VJP for one scalar, not a Jacobian; refuses affine layers at `src/learn/grad/load.rs:395` |

## 4. NOT-IMPL

| missing primitive | nearest existing thing | why it is not enough |
|---|---|---|
| **Jacobian of the hidden state w.r.t. the input coordinates**, `∂F/∂q` | the affine chunk pair `(a, b)` (`src/engine/mixer.rs:1981`) gives `∂S_out/∂S_in = a` | it is the derivative with respect to the *state*, not the input. `∂a/∂θ`, `∂b/∂θ`, `∂q/∂θ`, `∂k/∂θ`, `∂v/∂θ`, `∂α/∂θ`, `∂β/∂θ` are not computed anywhere |
| **generalised symmetric eigensolve** of `(G, G′)` | `chol_factor` (`:469`) + `top_eigh` (`src/learn/solve/eig.rs:840`) | `top_eigh` is top-`r` only; the SR needs `λ_m` as well as `λ_1`, and no pencil API exists |
| **input-manifold chart and integrator** (cubature / Monte Carlo) | none in this tree | the input is a token stream; the manifold `M` and its volume form are not represented |
| **Fisher information for a statistical manifold** | `ExactUncertainty.lean` / `cramer_rao` in the proof corpus (bibliography, Fisher 1922/1925) | a formal bound, not an estimator over a served model |

## 5. What a Jacobian Gram product on the GPU path would take

The honest statement is that this is a new surface, not a kernel swap.

1. **A derivative carrier.** The executing path is integer Q32.32 with roundings at named points
   (`delta_head_chunk`'s canonical law, `src/engine/mixer.rs:1641-1757`). The derivative of a map
   built from roundings is piecewise constant, and finite differences of Q32.32 outputs are
   quantised at the word grid. A usable Jacobian therefore needs a wider or floating intermediate
   alongside the exact oracle - the way `CHUNK_PREC` already runs the chunk body at a finer grid -
   plus a stated bound between the two, in the style of the existing `B(C)` discrepancy bound.
2. **A sensitivity recurrence.** For one head, `S_out = a·S_in + b` gives
   `dS_out = a·dS_in + (da)·S_in + db`. The `a·dS_in` term is `delta_chunk_compose`'s operator-vector
   cost (`O(dk²·dv)` per chunk); `da` and `db` need the derivative of the chunk body through the
   forward substitution, which is `O(chunk²·(dk + dv))` extra per chunk. At `dk = dv = 128` and
   `chunk ≤ 64` (`CHUNK_MAX`), that is the same order as the forward chunk itself, times `m`.
3. **A device implementation.** The decode path refuses recurrent and MoE layers
   (`src/gpu/decode/model.rs:9,13`), so the served stack cannot be differentiated today. The
   SPIR-V training path has backward kernels (`src/gpu/nn/train/`, `src/gpu/spirv/train/`), but they
   compute the backward of a loss, not a Jacobian; a Jacobian kernel would be `m` sweeps of that
   machinery, or one forward sweep per input coordinate.
4. **The pencil solve on device.** `top_eigh` is a CPU Q32.32 routine; a generalised eigenpair for
   `m = 3` is a `3 × 3` pencil and can be done on the host, so this part is cheap and does not need a
   GPU kernel.
5. **The cost.** With `m + 1 = 3` input-time coordinates (θ₁, θ₂, time), a torus grid and 20 time
   points, `m + 1` sweeps per point is about `6 × 10⁵` chunk evaluations of the served DeltaNet stack
   (at `101 × 101` points; the paper states no grid for the torus task, and its only `101 × 101`
   grid is App. A3.1's plane/Swiss-roll simulation). That is not a run; the design must cut the grid
   and the time points first (e.g. `11 × 11` and 5), which is the same kind of trade the paper makes
   with its `101 × 101` grid in App. A3.1.

Until (1) and (2) exist, MSA is `NOT-IMPL` in this stack, and the honest deliverable is this note
and the pre-registered experiment in the research repository's `docs/RESEARCH-MSA-2603.28764.md`.
