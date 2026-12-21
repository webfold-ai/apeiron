# Round 2: the merge at the head, the gates, the RTX 3090 Ti leg (Orca item 749) [receipt: the Orca item]

Operately `item-749-round-2-the-pq2-HZaL90mZho0zgaZeeB9h8f` (Sanguine) [receipt: the Operately task].
The round 1 record is `orca-item-749-the-pq2-on-BqIXg3NcDnUkeKuLtmhQ3u`.

## The head

| what | commit |
|---|---|
| the dials (round 1, PR 144) | `8e6b7a24` |
| origin/main merged | `dff97093` (the carrier train) |
| the merge commit | `ff93a5cb` |

A merge commit, no history rewrite, no force-push: `ff93a5cb` has the parents `8e6b7a24` and
`dff97093`. `dp4a.rs` and `mod.rs` auto-merged (the Q5_K / Q8_0 carrier arms beside the PQ2 dials);
`tools/gpu-correctness-gate.sh` was the one conflict and is the union of both sides, verified
programmatically: every `TESTS` and `PINS` line of `dff97093` and of `8e6b7a24`, no missing, no
extra, no duplicate (`TESTS` 17 = main 16 + branch 13 - 12 shared; `PINS` 7 = main 6 + branch 4 - 3
shared) [receipt: tools/gpu-correctness-gate.sh].

`origin/main` advanced to `b02aecfa` while this round ran (two unrelated commits). The merge is the
task's named head `dff97093`, and the gates below are at `ff93a5cb` [receipt: git log dff97093..b02aecfa].

The rebuild `yokoszn/item749-gemv-dials-v2` starts from `origin/main b02aecfa` and re-commits the
dials and this evidence with `Signed-off-by` equal to the author (`yokoszn
<clayatownsend@proton.me>`) and the Operately id; PR 144 is closed with a pointer. The gate rows
below were run at `ff93a5cb` / `ea4e69d0`, the reviewed head, and are not re-run on the rebuild
[receipt: evidence/item749/gates-merged/].

## The gates at the merged head (the 3060 box, CARGO_TARGET_DIR the shared target)

The shared target dir races, so the sources were touched, the build's own `Compiling nous` line is
in the log, and every device run used a COPIED binary, never the target's.

| gate | command | result | log |
|---|---|---|---|
| device suite | `gpu_pq2_gemv --include-ignored` | 4 passed, 0 failed: 24 dials on the synthetic chart and on Bonsai attn_qkv / ssm_out / ffn_down, **0 integer-face mismatches** vs the default kernel and the host i64 [split ededc9fc0a8a] | `3060/merged-device-3060.log` |
| counting pin | `gpu_pq2_gemv --features gpu,expand-count pq2_gemv_expands_nothing` | 1 passed: **f32 expansions 0** (24 dial modules, 5248 dispatch cells, readback) | `3060/merged-pin-3060.log` |
| fmt | `cargo fmt --all -- --check` | rc 0 | `gates-merged/fmt.log` |
| clippy | `cargo clippy --workspace --all-features --all-targets --locked -- -D warnings` (rustc 1.96.0) | rc 0 | `gates-merged/clippy.log` |
| check | `cargo check --workspace --all-features --locked` | rc 0 | `gates-merged/check.log` |
| claims | `python3 tools/check-claims.py` | rc 0, every graded claim names a resolvable artifact | `gates-merged/claims.log` |
| book | `python3 tools/book-check.py` | rc 0, 25 glossary entries, 0 findings | `gates-merged/book.log` |
| exposure | `evidence/item749/scrub.sh` | **0** hits (32 text files scanned, 0 binaries), `exposure.txt` | `exposure.txt` |

## The RTX 3090 Ti leg

The host is $TI_HOST, reached through the owner's GCR agent socket. The ONE shared lease
is `$HOME/gpu.lock`; the run took it with `flock -w 900`, checked the held fd's inode against
the path's current inode and the granted FLOCK in `/proc/locks`, kept the binary's fd 9 closed,
waited the gap after the previous release, and released it [receipt: evidence/item749/3090ti/lease.log].

| gate | reading |
|---|---|
| device | NVIDIA GeForce RTX 3090 Ti, 0 %, 30 MiB used of 24564 MiB [receipt: evidence/item749/3090ti/lease.log] |
| host memory | MemAvailable 13937172 kB, over the 12,000 MiB gate [receipt: evidence/item749/3090ti/lease.log] |
| the lease | inode 13274056, granted FLOCK, released at 18:41:20Z [receipt: evidence/item749/3090ti/lease.log] |
| the binary | the merged 3060 binary, sha256 `e9373f62b1b264ce3c1261d6fe75e7a3886f740cb46af6adabe19d6d30b0cea4`, COPIED (the host has no Rust toolchain in PATH) |
| device suite | 4 passed, 0 failed: 24 dials on the four charts, **0 integer-face mismatches** [split ededc9fc0a8a] (`3090ti/run-3090ti-r2.log`) |

The first hold's log line carried a parsing defect (the driver's `0 %, 30 MiB` was not split)
[receipt: evidence/item749/3090ti/lease.log]; the lease script was fixed and the leg re-ran after
the gap. The second line is the receipt, the first is kept in the log as the attempt it was.

## The rows, like-for-like on one run pair each

Same binary, same dials, same six shapes; the default kernel timed first and last in each run
pair, the device timer quoted, like-for-like on one split [split ededc9fc0a8a]. `default` is the
run pair's mean of the two readings, `best` the winning dial.

| shape | 3060 default | 3060 best | 3090 Ti default | 3090 Ti best |
|---|---|---|---|---|
| attn_qkv 10240x5120 | 82.0 us | 63.5 (`s2 U X`) | 74.7 us | 24.0 (`l64 s4 U X`) |
| ffn_down 5120x17408 | 341.2 us | 113.3 (`U X S`) | 230.3 us | 36.4 (`l64 s4 U X`) |
| ssm_out 5120x6144 | 102.8 us | 41.9 (`l64 s4 U X`) | 84.4 us | 17.7 (`l64 s4 U X`) |
| head 248320x5120 | 1985.9 us | 1448.8 (`r4 U X`) | 371.8 us | 351.6 (`r2 U X`) |

The device clock at the end of each run: RTX 3060 1912 MHz (the merged device hold) and RTX 3090 Ti
2070 MHz (the r2 hold) [receipt: evidence/item749/3090ti/lease.log]. A row compared against a run
at another clock (the review's slower mid-shape rows) is a clock difference, not a kernel
difference [receipt: the review].

The head is at the card's read band on both cards; the mid shapes are far under it and the split
dials close most of that [real ededc9fc0a8a]. The SM count is not reported on either card:
`VK_NV_shader_sm_builtins` returns zero, so no occupancy per SM is claimed
[receipt: evidence/item749/3060/merged-device-3060.log].

## The batch form, per token (tokens 8, `U X`, device time / 8)

| shape | 3060 | one token, best | 3090 Ti | one token, best |
|---|---|---|---|---|
| attn_qkv | 32.1 us | 63.5 | 23.4 us | 24.0 |
| ffn_gate | 37.0 | 105.2 | 24.7 | 34.1 |
| ffn_down | 122.9 | 113.3 | 72.1 | 36.4 |
| ssm_out | 42.0 | 41.9 | 26.2 | 17.7 |
| attn_gate | 56.0 | 40.9 | 22.4 | 16.7 |
| head | 405.9 | 1448.8 | 127.8 | 351.6 |

The batch amortizes the stored-block read: it beats the one-token dial where the kernel is
read-bound (attn_qkv, ffn_gate, the head) and loses where the K-split already fills the card
(ffn_down on both, ssm_out and attn_gate on the 3090 Ti) [real ededc9fc0a8a]: bind `tokens` for the
chunk and `split` for the small-`m`, long-`k` decode.

## What this does not cover

- The SM count and the occupancy per SM: the driver reports none on either card.
- The streaming-read ceiling on the 3090 Ti under-saturates at the small shapes; it is a probe of
  that grid, not of the card [real ededc9fc0a8a]. The best dials at the head are the measured band.
- The clock ramp: the first reading of a shape is at the idle clock, so the default's first and
  last readings differ; the run pair states both.
- The 3090 Ti's absolute times moved between the two holds as the clocks settled; the second hold
  is the receipt [real ededc9fc0a8a].
