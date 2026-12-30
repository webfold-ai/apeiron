# Native joint spinor register (item 120)

The CPU package compiles `nous/src/numeric/register.rs` directly. It depends on
the workspace Apeiron crate with the algebra feature, so both paths use the
same Cell and scalar types. The full engine exposes `nous::numeric::register::spinor`.
The CPU package exposes `apeiron_spinor::numeric::register::spinor`.

Receipts under `docs/spinor-qgat-120` refer to the original layout and revision.
The original review hold remains in effect.

- 32 **joint complex** amplitudes, five little-endian wires (wire 0 = span 1).
- Existing elliptic cell product executes both complex multiplication and the real/imaginary Ry pairs.
- Two blocks. Each wire executes Rz(mu3), Ry(mu2), Rz(mu1); then CNOT controls 0,1,2,3,4,
  targets `(control + range) mod 5`. Block ranges are `[1,2]`. Thirty shared trainable angles.
- All five Z expectations; analytic reverse-mode VJP for angles and both input quadratures;
  differentiable amplitude normalization, explicit zero/nonfinite rejection.
- `Rounded` is IEEE-754 f64, **not an exact ring**. No bit-exact, extracted floating-point,
  normalization/AD/optimizer or hardware correctness theorem is claimed.

```sh
cargo test --locked -j1 -p apeiron-spinor --test spinor
```

One shared test source (`nous/tests/spinor.rs`) also runs in Nous with the engine feature. Its independent
32x32 tensor-product matrix control checks phases, final state, Z outputs, chronological CNOT order,
entanglement from a product input, all 30 angle derivatives, all 64 real/imaginary input derivatives
and normalization derivatives. The norm alone is not the parity criterion. Tolerances are 2e-14
for state/logit parity and 2e-9 absolute for central differences (step 1e-6).

`proof/corpus/Numeric/Quantum/SpinorCircuit.lean` is the real/complex native-law map, with its
floating-point/extraction exclusions stated at the top. The Webtrainer paired experiment consumes
this package at an immutable git revision; no Python bootstrap or foreign ML runtime is needed.
