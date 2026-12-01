# Item 120 — native complex register and checked law map

Operately: `item-120-native-trainable-Bck9r0ZRBgDbya7THpCoKg`.
Native implementation/test commit: `51ea4af041a5d3e4f7485219df3dd1bcc828bcc8`.
Webtrainer training commit: `bb64620c35b6bc6724eda38d1ac601ba8cbc860d`.
The subsequent Lean/evidence commit does not change the tested Rust arithmetic.

## Executing API, not a product-state surrogate

`apeiron::numeric::register::spinor` extends the existing span/bit register API using the actual
`Cell<Rounded>::mul(Sigma::Elliptic, ...)`. The source-sharing `apeiron-spinor` CPU package
compiles the identical cell/scalar/register files, without the unrelated engine/GPU stack.
Its cell/scalar modules are private; Webtrainer uses amplitude/state/circuit interfaces only.
The five-wire state has 32 complex amplitudes. Gate order, two ranges, Z readout, normalization
and analytic adjoint VJP are documented in `spinor/README.md`.

## Native evidence

`receipts/native-tests.log`: remote `cargo test --locked -j1 -p apeiron-spinor --test spinor`,
**5 passed / 0 failed**, exit 0, 0.81 s including compilation, maximum process RSS 141,448 KiB.
Independent tensor-product dense matrices, not candidate cell/pair primitives, check complex
phase/state/Z parity (2e-14 tolerance), entanglement from a separable input, chronological CNOT
order, all 30 angle and 64 complex-input derivatives, plus normalization derivatives (2e-9
absolute central-difference tolerance, step 1e-6). These are distinct from Item 119's integer fixture.

Latest `receipts/native-final.log`: scoped fmt, Clippy `-D warnings` and all five tests pass at
`985a4e9aeb077db76864b7390579c610cbba8ffd`, exit 0, 1.21 s / 143,700 KiB enclosing stage.
The private embedding makes the parent's public-API `Cell::mul` lint expectation inactive;
its annotation is scoped only to that private import, with no parent arithmetic change.
Two test-only style lints are corrected. `tools/spinor-native-stage.sh` reproduces the scoped gate.

`receipts/mutation-{red,restored-green}.log` and `mutation-provenance.txt` change the executing
Rz half-angle signs in an isolated owned copy: parity fails (exit 101), exact original source
hash is restored and the same test passes (exit 0). No change to a frozen fixture/control oracle.

`receipts/default-package-failure.log` preserves the first raw exit 101: 19 GPU Kb/() errors
prevented the default package gate from reaching these tests. This is a worker-observed failure
on the working tree based on `1bca457`, not an independently reproduced clean-base test. No GPU
repair or default-feature change is included here.

## Checked Lean law map

`proof/corpus/Numeric/Quantum/SpinorCircuit.lean`: **17 audited statements**, actual compiler exit 0.
- Exact real elliptic cell multiplication and norm denote complex multiplication and normSq.
- Native real/imaginary Ry pair arithmetic equals the existing `Numeric.Qubit.ryU` convention.
- Native Rz half-angle signs equal `Numeric.Qubit.rzU`; the Z-Y-Z order and pair norms match.
- Five bits index 32 joint amplitudes. Literal chronological range-1/range-2 control-target lists.
- Signed full-joint squared-amplitude readout equals the real Hilbert-space Pauli-Z expectation.
- Joint CNOT permutation is involutive, norm preserving and folded in chronological order.

The in-file audit fails closed outside `{propext, Classical.choice, Quot.sound}`, including on
an unfinished proof. It is not just `#print axioms`. No canonical construction was simplified,
replaced or copied to make this check pass.

Exact final command (project-resolved Lean executable/search path, after Lake exits):

```
lean -j1 -M 5500 -DwarningAsError=true -DautoImplicit=false \
  Numeric/Quantum/SpinorCircuit.lean \
  -o .lake/build/lib/lean/Numeric/Quantum/SpinorCircuit.olean
```

`receipts/lean-final.log` records the pinned Lean 4.31.0 executable, Mathlib-compatible import
source/object hashes and final bridge source/object hashes. Final source SHA256:
`d4b8f4f34da61d05c2d8b1c9f73db1eeaf419d2aa5fe82fe915cdd2c6e75d036`.
The canonical AnyRing and existing Qubit imports were checked once and reused unchanged.
Resource logs are separate: AnyRing 4.64 s / 3,615,296 KiB; Qubit 8.23 s / 3,369,756 KiB;
final bridge resource log gives the actual final elaboration's time/RSS. The enclosing final gate
was 4.27 s / 3,600,176 KiB, exit 0. All ran one CPU under both shared nonblocking locks, an approved
6 GiB aggregate RSS cap, 1.5 GiB disk increment cap, unchanged 6,000 MiB disk floor and finite 10-minute windows.
Earlier 3 GiB/-M1600 and -M3500 imports stopped on resource limits; later proof/linter errors were
fixed before the final successful check. Full raw history is retained with Webtrainer's receipts.

`tools/spinor-lean-gate.sh` reproduces scoped setup using a matching **prebuilt** Mathlib cache;
it must not start a cold whole-Mathlib build on this shared host. With normally built dependencies,
`cd proof/corpus && lake build Numeric.Quantum.SpinorCircuit` is the ordinary project target.
`Numeric` already discovers its submodules in `lakefile.lean`.

**Proof boundary:** an exact real/complex law map, not an extraction/refinement proof of f64,
`sin_cos`, the Rust bit-index loop, normalization, floating-point AD/optimizer, allocation or codegen.
The old integer `RegisterRefinement` proves none of those floating-point/training properties.

## Real graph experiment

The immutable native package is consumed by Webtrainer's `experiments/spinor-qgat` package.
Its own native tests check every projection/value/angle parameter, segment logits/weights,
end-to-end learning and bitwise checkpoint replay. One-CPU, same-budget single-seed PubMed fit:
QGAT 704/1000 test correct, GATv2 702/1000; three identical-seed timing repeats on one CPU give
mean training 4.787276 s [4.526701, 5.105752] versus 1.529542 s [1.513506, 1.541560]. These are
one accuracy seed, not three. QGAT has 38,801 vs 12,015 parameters and worse validation/test CE.
This is not evidence of an advantage or reproduction of the paper's tuned two-layer result.
Full split/source/checkpoint provenance, raw per-arm timings and commands are in
[Webtrainer's committed result](https://github.com/webfold-ai/webtrainer/blob/yokoszn/spinor-qgat-120/docs/research/spinor-qgat-120/README.md).

Whole-tree PR checks still fail outside this scoped gate: untouched formatting diffs, GPU type
errors, and proof bootstrap's translator-identity rejection before Lean. No workflow, unrelated
GPU code, bootstrap identity, compiler/ABI/driver/GPU or unsafe-container claim is changed.
