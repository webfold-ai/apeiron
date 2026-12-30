# item 676 kernel receipts

Head: `2e7c1c14` (branch `item676-iq4xs-lean`, base `768fbfa7`), the tree this directory is committed on.
Every receipt names the head it ran at in its `.head` (or first line); `MANIFEST.sha256` carries each file's sha256.

The two staged streams are not committed (36 MB and 2.3 GB). Their sha256 is in each `.head`:

| stream | bytes | sha256 |
|---|---|---|
| IQ4_XS_RAW (the 35B layers 0-7 gate/up expert tensors) | 2,281,701,376 | `610b2b041e32c1c476838aca80de7ae47c540c07b2a45b91913ec1ceabe2a769` |
| IQ4_NL_RAW (2,000,000 blocks) | 36,000,000 | `e34faee73ce019d0583a0e5b51bdc84baa4c2db0b8bf802e0774bda88ff20574` |

The IQ4_NL stream is every 320th 18-byte block of shard 2's `per_layer_token_embd.weight`; the copy staged
during the previous seat was a different selection (`726ce817...`), so `format::quant::tests::iq4_nl_real_blocks_agree_with_llama_cpp`
failed against it and passes against this one (`tests/real-blocks.txt`). Receipts made before the replacement
record the old sha256 in their `.head`; their IQ4_NL rows are real-block comparisons against the CPU carrier,
which do not depend on the selection, and their IQ4_XS rows are unaffected.

## The claim -> file map

| PR-body claim | receipt |
|---|---|
| the IQ4_XS oracle matches llama.cpp over 16,777,216 blocks; the CPU carrier matches the contract on 64 real rows | `tests/real-blocks.txt`, `tests/iq4-lib.txt` |
| the IQ4 AVX2 decode steps equal their portable twins | `tests/fast-row-twins.txt` |
| 3060 scalar GEMV: real blocks m=8 k=8192 max abs 2.682209014892578e-6 / rel 4.2756608980671445e-7; 1.084 us/row at m=512 k=2048; exact-fold rows max abs 0 | `3060/iq4_xs_gemv.out` |
| 3060 DP4A vs CPU carrier: m=512 max abs 1.5832483768463135e-8, m=4096 2.2351741790771484e-8, IQ4_NL 1.708976924419403e-7; decode DP4A 0.478 vs 0.998 at m=512, 0.060 vs 0.204 at m=4096, IQ4_NL 0.488 vs 1.004 | `3060/iq4_dp4a_gemv.out` |
| the counting pin: carrier 2,684,354,560 B (0.625 B/w), stored 2,281,701,376 (0.53125 B/w), f32 expansions 0 | `cpu/pin.out` (no ICD), `lavapipe/lvp-pin.out`, `3060/chain-pin.out` |
| the five-prompt harness on the 3060: Q4 4/5 + the 0.0765 near-tie, 375.3 tok/s (373.5-376.2); Q8 3/5 + two near-ties (0.1132, 0.0765); device name NVIDIA GeForce RTX 3060 | `3060/harness.out`; the earlier hold, 352.2 (303.3-376.7): `3060/harness-earlier-hold.out` |
| the lavapipe harness does not reproduce the CPU while the GEMV family matches 4/4 | `lavapipe/lvp-harness.out`, `lavapipe/lvp-gemv-match.out` |
| the coopmat IQ4 batch rows pass on a cooperative-matrix device | `3060/coopmat-iq4.out` |
| lavapipe GEMV / DP4A rows (device llvmpipe (LLVM 20.1.2, 256 bits)) | `lavapipe/lvp2-iq4_xs_gemv.out`, `lavapipe/lvp2-iq4_dp4a_gemv.out` |
| the MoE dm stride for a lattice carrier is n words | `lavapipe/lvp-moe.out` |
| fmt / clippy / check-claims / book-check | `gate/contributor-gate.log` |

## Notes on the receipts

- `3060/coopmat-iq4.*` and `3060/iq4_xs_gemv.*` were produced by the previous seat under a lease hold
  recorded in the older one-line form (device named, hold timed, no inode/holder line). `3060/chain-pin.*`,
  `3060/harness.*` and `3060/iq4_dp4a_gemv.*` record the lease's current inode and the verified holder pid.
- `3060/harness.out` is a FAILED test result (exit 101) by design of the record: the Q4 carrier passes and
  the Q8 carrier fails only the tie-count limit, as the PR body says.
- The harness and DP4A `.out` files were appended to by more than one hold; each committed file is the
  section of the hold named in its `.lease`, split at the device line.
- The absolute paths and the host name in the `.head`/`.out` files are the run's own
  provenance; no network address or account credential of the owner's infrastructure is written here.
