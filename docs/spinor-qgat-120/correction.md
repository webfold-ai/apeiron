# Numerical-domain correction

Task `item-120-native-trainable-Bck9r0ZRBgDbya7THpCoKg`.

`normalize` previously squared unscaled components and rejected norms at or below `1e-150`.
The executing source rejected finite nonzero pairs `(3e-200,4e-200)` and
`(3e200,4e200)`: underflow/artificial floor and intermediate overflow, respectively.
A vector of 64 `f64::MAX` real coordinates also has a valid normalized direction although
its scalar Euclidean norm is not representable. The three new forward fixtures failed on
that source: [red receipt](receipts/normalize-red.log), exit 101.

The corrected [source](../../nous/src/numeric/register/spinor.rs) scales by the largest absolute
real coordinate before squaring, retains a factored `Normalization`, and never forms an
unrepresentable norm or reciprocal. The VJP scales cotangents before its radial dot product
and combines binary exponents before rounding; an unrepresentable derivative is `Err`,
not `0 * infinity`. Zero/nonfinite input states remain errors. IEEE-754 rounding, including
unrepresentable tiny output coordinates, is not an exact-real refinement.

[Test source](../../nous/tests/spinor.rs): the original five phase/entanglement/gradient tests and
four normalization-domain tests pass. The last includes finite extreme VJPs, a radial VJP
at the smallest subnormal, and explicit refusal of an overflowing orthogonal derivative.
[Scoped fmt/Clippy/tests receipt](receipts/normalize-green-01.log): exit 0, 9 tests,
1.44 s / 145,064 KiB for the enclosing native stage on the approved one-core host.
No causal effect on historical PubMed accuracy is established or claimed; no fit was repeated.
The historical run still pins `51ea4af041a5d3e4f7485219df3dd1bcc828bcc8`.

The existing Lean map still concerns exact real/complex gates and readout, not f64
normalization/AD/compiler refinement. Native gate chronology and joint-state arithmetic
are unchanged by this numerical-domain correction.
