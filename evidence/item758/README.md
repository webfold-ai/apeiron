# item 758 receipts

Two non-gating findings of the PR 136 review, closed: the Q5_K MoE DP4A kernel's numerical test
and the lease script's gap regex. Base: `main` `d4057b4d` (PR 136 merged). Operately
`apeiron-the-q5-k-moe-dp4a-Gin0U5HNoz7jB1RrKJRoCo`.

## 1. The Q5_K MoE DP4A kernel numerical test

`nous/tests/q5_k_moe_gemv.rs`, routed in `tools/gpu-correctness-gate.sh` beside the Q5_K pins
(`TESTS`, `gpu`, and `PINS`, `gpu,expand-count`). REAL Q5_K expert rows: the UD-Q4_K_M shard 1
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` `d37d1909…`, its 33 `ffn_down_exps` tensors
`[k=512, 2048, 256]` (2048 rows an expert), the first 512 rows of experts 0 and 1. The routed chart
concatenates the two experts' charts and `SEL = [1, 0]` binds the slots out of order.

Per expert, per row:
- the MoE kernel (`gemv_dp4a_moe_bytes`, 7 bindings) against the exact `i128` fold of the stored
  block, within the DP4A epilogue rounding bound;
- the chart's fold is the stored block's fold, and `chart_native::row_dot_native` (the CPU
  carrier) returns it bit for bit;
- the MoE output word IS the dense Q5_K kernel's (`gemv_dp4a_dyn_bytes_sc`) on the same expert
  weight, bit for bit;
- the counting pin: 0 f32 expansions through both kernels (`expand-count`).

33,792 routed rows over 33 tensors. The MoE output's FNV-1a digest is pinned for the NVIDIA
devices: the RTX 3060 and the RTX 3090 Ti must print the same value (the same digits on both
cards); llvmpipe prints its own, not asserted.

| device | worst max abs | worst epilogue bound | MoE digest | receipt |
|---|---:|---:|---|---|
| RTX 3060 | 1.1423e-8 | 7.8593e-7 | `0xafda241ae4a7fec7` | `3060/run-before-pin.out` |
| RTX 3090 Ti | 1.1423e-8 | 7.8593e-7 | `0xafda241ae4a7fec7` | `3090ti/run.out` |
| llvmpipe (LLVM 20.1.2) | 1.3111e-8 | 7.8593e-7 | `0x5f8199b165f65c79` (not pinned) | `llvmpipe/llvmpipe-expand.out` |

The 3060 row is the run that measured the digest, taken just before the constant was set (every
row assertion passed; the digest assertion read `right: 0`). A second 3060 hold at the pinned
source was queued behind the item 523 lease's other lanes and ended NOT RUN: the gap was kept,
then `flock -w 900` timed out on another lane's holder (`3060/lease-second-attempt.log`,
`3060/run-second-attempt.out`, rc 75). The 3090 Ti row is the pinned source.
The 3060 hold is the item 523 lease (`tools/item728-lease-run.sh`); the 3090 Ti is the shared
`$HOME/gpu.lock` with the 12,000 MiB gate (13,525 MiB available at the hold), `GAP=0`.

## 2. The lease script's gap regex

`tools/item728-lease-run.sh` matched `^[0-9]{8}T[0-9:]{8}Z released`; no lease log writes that
(the item 523 script writes `== 2026-… lease released: <job> rc=…`, the item717/720 lanes
`lease release … end=2026-…`, this lane `2026-… released`). The regex never matched, so the 900 s
gap after a release was silently skipped. Now the release lines are selected by the words a log
writes for a release and the timestamp is the ISO-8601 stamp on them; the latest by time is the
gap's start. A release line with no readable timestamp refuses (`exit 75`, NOT RUN) instead of
holding early. `ITEM728_CHECK_ONLY=1` computes the reading without taking the lease.

The reading under the lease, from the real logs on the box:

```
2026-12-21T11:52:56Z gap: latest release 2026-12-21T11:52:33Z (23s ago, across
  ~/factory/*lease*.log ~/factory/item*/evidence/*/3060/lease.log); sleeping 877s of the 900s gap
```

and the self-check on an unparseable release line:

```
2026-12-21T12:01:13Z lease: a release line carries no timestamp, the gap cannot be established:
  lease released: no timestamp - NOT RUN
(exit 75)
```

## Gates

| gate | result | receipt |
|---|---|---|
| fmt | rc 0 | run on the box |
| clippy `--workspace --all-features --all-targets --locked -D warnings` | rc 0, rustc 1.96.0 | `gate/clippy.log` |
| check `-p nous --all-features` | rc 0, the `Checking nous` line | `gate/check.log` |
| the loader tests | 15 passed, 0 failed | `gate/loader2.log` |
| kv4 per-test | 7 passed, 1 failed (`kv_seed_k4_writes_the_cpu_pack`, the known item 723 failure) | `gate/kv4-2.log` |
| the unit tests (gpu feature) | 880 passed, 22 failed, 74 ignored; the 22 are the box's missing `glslc` byte comparisons and the item 717/723 device base failures, none in this item's modules | `gate/unit.log` |
| check-claims | rc 0 | `gate/claims.log` |
| book-check | rc 0, 0 findings | `gate/book.log` |
| exposure | 0 over the diff, the commits and the evidence | |
| DCO | every commit signed off by the author identity (the repo author) | |
