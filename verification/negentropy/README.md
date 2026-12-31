# Negentropy range arithmetic

This is the additive group of 256-bit words, independent of the table's key geometry.
The discovery fingerprint follows the [Negentropy protocol](https://github.com/hoytech/negentropy).
It does not authenticate membership or imply that an adversarial peer has no missing content.

- Tested: `reconcile::tests` exhausts 131,072 triples each for carry and borrow and checks 256-bit wrap/inverse.
- Proved: `addExact` and `subExact` concern the extracted real byte kernels in `src/reconcile_word.rs`.
  Lean 4.31.0, Charon b104e24fea7d721b71e6c39fd70f26ff20bc0980, Aeneas nightly-2026.09.09-505b6ca.
  Both theorems depend only on propext, Classical.choice, Quot.sound. The carry threshold 255 mutant fails.
- The loop lifting the byte kernels to a 256-bit word, SHA-256, the varint and inventory persistence
  are not covered by these two theorems.

Run `AENEAS_HOME=/path/to/aeneas LEAN_PATH=... python3 verification/negentropy/verify.py` with the
matching backend and toolchain already installed. The script compares regenerated Lean source and
checks the negative control. No new dependencies.
