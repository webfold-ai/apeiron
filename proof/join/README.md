# Focused semi-join arithmetic check

On Linux x86-64 with rustup and Lean 4.31.0 on PATH, run
`proof/join/check.sh --install` once, then `proof/join/check.sh`.
The installer checks the release archive against proof/patches/PINS,
extracts only Charon, charon-driver and Aeneas into target/join-tools,
and requests the minimal nightly toolchain identified by Charon.
Use JOIN_TOOLS and JOIN_SYSROOT for existing absolute installation paths.
JOIN_METER can name an executable wrapper that measures a command and
propagates its exit status.

Charon reads the production join_kernel.rs as a standalone crate with
the distributed sysroot. Aeneas emits Lean for two scalar definitions.
The check feeds those definitions into Lean alongside Count/SemiJoin.lean.
It changes the unsigned literal notation and interprets the scalar operations
with native UInt64. Result is interpreted as Id because these operations are
total (wrapping subtraction, comparison and division by constant 64).
The contract checks the half-open interval under the no-wrap hypothesis
and the exact quotient of the wrapped difference. A change to <= or a
divisor of 32 breaks the corresponding proof.

This interpretation is a trust boundary. It does not establish equivalence
to the Aeneas library, verify vector access, prove the builder establishes
its hypotheses, or verify sparse storage. Keep the patched whole-crate
regen and corpus checks for those broader obligations. The focused script
does not update the canonical extraction or use the array-repeat patches.

On a shared x86-64 host the sequential stages used about 114, 72 and
481 MiB peak RSS respectively (Linux child resource usage, excluding
installation). LLBC was 105,919 bytes and generated Lean was 1,120 bytes.
These numbers cover the two helpers only.
