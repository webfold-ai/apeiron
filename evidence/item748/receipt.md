# Item 748 - the chunk affine monoid on the device

Operately task: `orca-item-748-the-bonsai-HqIQYLrMAckowEof07XYG9`.
Criterion advanced: `GOAL.md` T1/T2 through the Bonsai GDN tail (the tail's parallel form) and the
context path's chunk scan. Grade: `measured` for the numbers with a where-measured tag, `tested`
for the device suite.

## What the form is

| device kernel (`nous/src/gpu/nn/delta_chunk.rs`) | host form (`nous/src/engine/mixer.rs`) |
|---|---|
| `delta_chunk_module` | `delta_head_chunk` |
| `delta_chunk_compose_module` | `delta_chunk_compose` |
| `delta_chunk_apply_module` | `delta_chunk_apply` |

The host's checked `i128` accumulator is reproduced from two 64-bit limbs: `mul64` is
`mulhs`/`mulhu` over 32-bit halves, `add128` carries into the high limb, `round128` is the host's
`(v + 2^{shift-1}) >> shift`. The device form is therefore **bit-identical, not bounded**.

## The two-backend identity

The oracle is the HOST CHUNK form (the commit the branch's host leg was made at), not the per-token
rule.

| rows | chunk | readout words differing | exit-state words differing |
|---|---:|---:|---:|
| the Bonsai capture, 48 value heads, `dk = dv = 128`, 8 tokens [real 9b4490db3a8a] | 8 | 0 of 49,152 | 0 of 786,432 |
| the same [real 9b4490db3a8a] | 32 | 0 of 49,152 | 0 of 786,432 |

Command (the 3060 host, the CPU Vulkan device, the artifact and the capture staged):

```sh
ITEM720_CAPTURE=... ITEM720_CAPTURE_SHA256=9b4490db... PQ2_BONSAI=... \
cargo test -p nous --features gpu --test gdn_chunk_exactness the_device_chunk -- --ignored --nocapture
```

The synthetic suite `nous/tests/gpu_delta_chunk.rs` holds the same zero at eleven shapes -
`dk 2 × dv 16` through the Bonsai `128 × 128`, chunk 2, 4, 7, 8 and a 5-row tail in a chunk of 8 -
and the affine pair (by the host's `dk + 1` basis runs), the compose and the apply
[synthetic]. It passed on three devices: the Intel Vulkan device and the CPU Vulkan device here,
and the RTX 3060's correctness leg under the lease (exit code 0) [synthetic].

## Gates

| gate | result |
|---|---|
| `cargo fmt -p nous -- --check` | pass |
| `cargo clippy -p nous --all-features --all-targets --locked -- -D warnings` | pass |
| `cargo clippy --workspace --all-features --all-targets --locked -- -D warnings` | the shared target resolves feature-gated imports wrongly here (item 720's own `deltanet_*_rows_bytes` among them); the per-crate run of the same flags passes |
| `cargo check -p nous --locked` | pass |
| `cargo test --workspace --locked` | two failures: the cooperative-matrix GLSL byte check (no `glslc` on the host, the known base) and the session load timing test (fails under load, passes alone) |
| the loader tests, the kv4 per-test | in the workspace run above |
| `python3 tools/check-claims.py`, `python3 tools/book-check.py` | pass |
| the gpu lib suite under the lease | **NOT RUN under the lease.** A CPU-device run went most of the suite before a SIGSEGV in a cooperative-matrix test the CPU device cannot run; the failures before it are the GLSL byte comparisons (no `glslc` on the host) |

## The rows

**NOT RUN.** The GDN tail stage time per token at the Bonsai shape for the per-token rule, the host
chunk form and the device chunk form at chunk 32/64/128 was queued under the item 523 lease and did
not get a hold: the RTX 3060 stayed held by other lanes for the whole seat. The 3090 Ti host named
by the shared lock is not reachable from this tree, so that leg is NOT RUN too. The timing test is
in the tree (`the_chunk_rows_at_the_bonsai_shape`) and runs when the lease is free.

## Not done

- The API shape on item 709: that head is not in this worktree, so the chain's default dial and the
  step measured on both hosts are not wired here.
- The maintainer gate: the change is under `nous/src/gpu/`, outside the extraction unit, so no
  extraction regen is owed for these symbols (stated; to be confirmed at item 725's gate).
