# evidence/item720/dec42 — the Decoration-42 round (Orca item 720)

PR 128's attention read (`nous::gpu::nn::attn_read_exact`) decorated its six products and sums
`NoContraction` with SPIR-V Decoration **18**, which is `Invariant`; `NoContraction` is Decoration
**42**. (At the merged head the read has seven decorated results: the exp input's f64 difference
joined them with the pinned exp.) The NVIDIA driver reads an `Invariant` id as no constraint and contracted every product
feeding a sum into a fused multiply-add on both cards — the item 723 lane's probe (PR 132 at
`ab69de5d`): 4,096 of 4,096 inputs where the separately rounded and the fused forms differ, in
binary32 and in binary64 alike; under 42 both cards keep every rounding. So the first form's f64
score sum and its f32 output accumulation were never the host's bit for bit, and PR 128's refusal
of the read — which named the driver's `exp` — was hiding a second mechanism behind the f32
narrowing and the exp differences. The independent reviewer read every decoration site in the PR
128 diff: only this file carries one (`fold_batch.rs`, `glue_q32.rs`, `hadamard.rs`,
`deltanet_rows.rs`, `deltanet.rs` and `coopmat_gemm.rs` emit none), so the fold, the GDN tail and
the PQ2 tail oracles — two device forms against each other — stand as PR 128 measured them.

The item 720 lane's fix (`2b11e332`: 42 at the constant, the pin read off the words, the counts
re-measured) stated by construction that with 42 the output chain is the host's. This round
(`d5897060`, `5b2683f8`) measures it: the oracle re-run on both cards under the lease with the residual
**attributed** — the `fed` count — two controls against the kernel at 18 showing the test can fail
and what the contraction did on these rows, the SPIR-V read of the head's module against the
control's, the other three oracles at the head, and the contributor gate with its device steps
under the lease.

## The SPIR-V read (`spirv/decorations.txt`)

The attention module at the capture's shape (head_dim 256, 24 heads over 4 key heads, a workgroup
of 256) is written by the lib harness at Decoration 42 and at 18 (`attn_read_module_dump`,
`ITEM720_SPV_OUT`), and `spv_decorations.py` walks both as words. At the merged head
`ae942ece` (2,072 words, sha256 `565c3429…`): `OpDecorate … 42 NoContraction` on **29** results —
the attention kernel's own **7** (the score dot's f64 product and sum, the scale product, the exp
input's f64 difference, the z sum's add, the f32 output's product and add) and the pinned exp's
**22** (12 products, 8 sums, 2 differences, decorated by `exp_pinned::Kb::no_contract` with the
constant 42 whatever the builder's dial is) — and Decoration 18 on none; the other decorations are
the builder's own (Block, ArrayStride, BuiltIn, Binding, DescriptorSet; Offset as
`OpMemberDecorate`). The control's module (sha256 `dd3fbaa2…`) carries 18 on the attention
kernel's 7 and 42 on the pinned exp's 22. Word for word, **7 of 2,072 words differ**, each the
decoration operand of an `OpDecorate`, 42 → 18, no other word [receipt:
evidence/item720/dec42/spirv/decorations.txt] [split
565c34292c2aff8483c1aa601b8681235810079bc5f46a2d404308bc8c644631, like-for-like on one split: the
head's module against the control's, one source in one dial]. The pre-merge module (`5b2683f8`)
was 1,704 words with six attention sites and no pinned exp; its 6-of-1,704 read is history. The
lib pin `the_read_module_calls_no_library_but_fmax` asserts that every float operation is 42 and
18 appears nowhere on every run, and the integration pin
`the_read_pins_contraction_with_decoration_42` reads 29 of 42 and 0 of 18 on three geometries.

## The attention read under 42 (`3060/`, `3090ti/`)

The test (`nous/tests/gpu_attn_read_exact.rs`) keeps PR 128's three localizations — the f64
exponentials (the host's libm against the device's library), the f32 weights, the f32 output — and
adds the attribution: fed the device's exp values (read back as bits), the host's own arithmetic
(the key-order f64 sum from +0.0, the f64 → f32 cast, the key-order f32 accumulation with the
multiply and the add apart — rustc contracts nothing) must reproduce the device's weights and
output bit for bit; the `fed` count is asserted 0 on every length. That is what "every other
operation is the host's" means, measured; the score dot itself (phase A) is not observable from
the test — the kernel overwrites the scores with their exps — and rests on the construction (the
same separately rounded multiply and add in `i` order from +0.0), the probe (42 keeps every
rounding) and item 723's identity (PR 132's read, bit-identical to its host twin on both cards
under 42 with the pinned exp, which the score dot's contraction would break).

The device against the chain's host read on the capture's rows, on both cards [receipt:
evidence/item720/dec42/3060/gpu_attn_read_exact.txt] [receipt:
evidence/item720/dec42/3090ti/gpu_attn_read_exact-first-build.txt] [split
ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split]:

| card (driver) | n | f64 exps differing | f32 weights differing | output words differing | max \|dev − host\| | `fed`: weights, output |
|---|---|---|---|---|---|---|
| RTX 3090 Ti (550.163.01) | 8 | 168 of 192 | 69 of 192 | 1,678 of 6,144 | 4.77e-7 = 1.0 ulp of max \|out\| 7.218 | **0** of 192, **0** of 6,144 |
| RTX 3090 Ti | 128 | 2,688 of 3,072 | 1,104 of 3,072 | 1,152 of 6,144 | 1.67e-6 = 3.5 ulp | **0** of 3,072, **0** of 6,144 |
| RTX 3090 Ti | 2,062 | 43,302 of 49,488 | 17,273 of 49,488 | 378 of 6,144 | 1.17e-5 = 24.5 ulp | **0** of 49,488, **0** of 6,144 |
| RTX 3060 (580.196.07) | 8 | 168 of 192 | 69 of 192 | 1,678 of 6,144 | 4.77e-7 = 1.0 ulp | **0** of 192, **0** of 6,144 |
| RTX 3060 | 128 | 2,688 of 3,072 | 1,104 of 3,072 | 1,152 of 6,144 | 1.67e-6 = 3.5 ulp | **0** of 3,072, **0** of 6,144 |
| RTX 3060 | 2,062 | 43,302 of 49,488 | 17,273 of 49,488 | 378 of 6,144 | 1.17e-5 = 24.5 ulp | **0** of 49,488, **0** of 6,144 |

The two cards read the same digit for digit (the device `exp` is one driver library; the
arithmetic is IEEE on both). The 3060 rows are the head's binary under the lease (the hold granted at
05:29:23Z at `5b2683f8`; the same counts at `ba2e8c84`, the hold granted 23:24:09Z). The 3090 Ti rows are
this round's first build (the worktree before the commit: the same kernel and the same test; its
hold was granted 22:27:13Z under the item's then-lock, 900 s after the previous release on the
host); the same test code ran again under the hold granted 22:42:19Z with the same counts
(`3090ti/lease.log`), and the head's 3090 Ti run is NOT RUN — the host's memory is held by
another lane's job (`3090ti/not-run.txt`).

**What 42 changed, and what it did not.** The exp and the weight counts are PR 128's under-18
counts exactly (168 / 2,688 / 43,302 and 69 / 1,104 / 17,273; δ = 1.4622860436692146e-7 on both
cards): under 42 the device's scores are the host's, so the one difference in the exps is the
library, and the weights follow the exps. The output moved: PR 128 read 2,500 / 2,031 / 738
differing words at 2 / 4 / 100 ulp of max \|out\| at 8 / 128 / 2,062 positions on the 3090 Ti
(`evidence/item720/3090ti/gpu_attn_read_exact-decoration18.txt`, the same rows), and this round
reads 1,678 / 1,152 / 378 at 1 / 3.5 / 24.5 ulp — the contraction was in those rows behind the f32
narrowing and the exp differences, and what remains is the exp: fed the device's exps, 0 of every
weight and 0 of every output word differ, on every length, on both cards. The bound holds on every
cell (the worst cell 0.171 / 0.053 / 0.030 of it). The ROW beside the oracle on the 3090 Ti, not a
claim: the device read 84.3 µs at 128 positions and 946.9 µs at 2,062 against 74.2 / 778.1 µs
under 18 on the same host — the separate roundings cost the read about 10 µs and 170 µs there
(105.0 / 1,023.5 µs on the 3060, against 86.9 / 867.2 under 18).

**The control, committed and runnable** (`the_control_at_decoration_18_is_not_the_host_arithmetic`
in the test file, `5b2683f8`; the receipt `3060/gpu_attn_read_exact.txt`, the hold 05:29:23Z): the
same rows through the same builder with 18 on the attention sites
(`attn_read_module_decorated`). At the merged head `ae942ece` the pin asserts the RELATIVE truth,
derived from the module source: the attention kernel's 7 decoration operands differ (42 → 18), the
pinned exp's 22 stay 42, and no other word differs (`3060/gpu_attn_read_exact-merged.txt`, the
hold granted 12:04:50Z after the 900 s gap from the latest release 11:49:50Z, released 12:09:00Z,
rc 0: 7 passed in 249.87 s). The dispatched module reads 22 of 42 and 7 of 18 (the head 29 and
0); fed the device's exp values, the host's arithmetic against the device's: **the output differs
in 2,044 of 6,144 words and the weights in 0 of 192** at n = 8 — the output chain (products
feeding sums) is not the host's under 18, while the weights (a sum of exps and a cast: no
product) are — asserted non-zero and zero. The pre-merge read (the module 0 of 42 and 6 of 18,
the output 2,010 of 6,144) is the `5b2683f8` receipt. So
the test can fail, the mutation the `fed` count exists to catch is a run, and the first refusal's
"2 ulp" was the contraction and the exp together. Two scripted controls led to it, both on the
3060: the pin control (`3060/gpu_attn_read_exact-dec18.txt`, `control.sh`, the hold 23:54:23Z —
the head's test unmodified against the kernel at 18 stops at the device test's pin assertion
before any row, `left: 6, right: 0`: the pin alone turns the suite red under 18) and the fed
control (`3060/gpu_attn_read_exact-fed18.txt`, `control-fed18.sh`, the hold 05:14:22Z at
`d5897060` — the same with that one assertion's expected count set to 6 for the build: 2,010 of
6,144 output words, 0 of 192 weights, the output against the libm read 2,500 of 6,144 at 2 ulp,
the first commit's number digit for digit; the reviewer's note that a scripted control is not a
reproducible test is what made it one).

The merged head's gate at `ae942ece` (box `$BOX`, rustc 1.96.0): fmt 0,
`check --workspace --all-features` 0 (the `Checking nous` line from this tree),
`clippy --workspace --all-features --all-targets --locked -- -D warnings` 0, `check-claims.py` 0,
`book-check.py` 0 (25 glossary entries, 0 findings), the lib pin 1 passed and the attention
binary 7 passed on the RTX 3060. The gpu lib suite is not re-run in this round: the review ran it
at `88b8f432` (883 passed, 16 failed, 74 ignored; every failure a name of PR 125's base list) and
this change touches no kernel, only the dump test and the control's assertions. The validated set
(`attn_read_spirv_val`) is NOT RUN: `spirv-val` is on none of the hosts (the box: absent).

The int8 K carrier read's refusal stands unchanged (it is the host's own arithmetic over the
quantized keys: 6,144 of 6,144 output words differ, max |int8 − host| 0.342 = 0.047 relative to max |out|, on both cards, the first commit's number). The read stays refused (the exp alone) and unwired: `attn_read_exact`
is referenced by its module, the `gpu::nn` re-export, the test and the gate's test list only.

## The other oracles at the new head

Their kernels carry no decoration and the diff touches none of them (`git diff 34e0d388 5b2683f8
--stat`: `attn_read_exact.rs`, its test, this directory), so their SPIR-V is PR 128's word for
word; they were re-run at the new head on the 3060 as the normal gate run, not as a re-proof.
Each row is two device forms over one capture of one artifact [split
ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split]:

| oracle | 3060 at `ba2e8c84` (the kernels and tests `5b2683f8` does not touch: `git diff ba2e8c84 5b2683f8 --stat` is `attn_read_exact.rs` and its test) |
|---|---|
| (a) the fold, batch against per-row [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] | 1 passed in 9.8 s (the hold granted 02:25:28Z, after four refusals of a busy device): the batch form against the per-row list on the capture's rows — Q32.32 words 0 of 2,228,224 differ (ffn, n = 64; 0 at every width and n = 32 / 64 / 7), f32 out 0 of 1,114,112 / 557,056 / 121,856 at ffn n = 64 / 32 / 7, and the batch form against the chain's host fold 0 differ — PR 128's counts [receipt: evidence/item720/dec42/3060/gpu_fold_batch.txt] |
| (b) the GDN tail, batch against per-row [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] | 1 passed in 20.2 s (the hold granted 02:40:38Z): chunks of 32 / 25 / 7 rows with the state carried — readout 0 of 196,608 / 153,600 / 43,008 words differ, recurrent state 0 of 786,432 at each chunk, conv history 0 of 30,720 — PR 128's counts [receipt: evidence/item720/dec42/3060/gpu_gdn_tail_batch.txt] |
| (d) the PQ2 tail against the padded tile, and the counting pin [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] | 8 passed in 136 s (the hold granted 00:30:11Z): the tail against the padded tile 0 of 52,428,800 integer-face cells on `attn_qkv` at 32 tokens, 0 at 48 and 64, 0 on `ffn_gate` and `ffn_down`, 0 on the f32 face — 24 rows, every one 0 differ in bits; the counting pin over the real chart → tail module → dispatch → readback: 0 f32 expansions, the 32 real rows equal; the offset chunk 0 of 8,192 cells differ [receipt: evidence/item720/dec42/3060/gpu_pq2_coopmat.txt] |

## Gates at `5b2683f8`, the pushed head (`gates/`)

The CPU and documentation steps ran unleased with `VK_ICD_FILENAMES` on a file that does not exist
(no loader, no device); the steps that reach the device ran one copied binary each under the
lease (`hold.sh`). `gates/summary.txt` is the record (the two NOT RUN lines are the gpu lib suite's
refusals before its third hold).

| step | reading |
|---|---|
| check / fmt / clippy `-D warnings` (workspace, all features, all targets) | 0 / 0 / 0 (05:28Z; `ba2e8c84`: 0 / 0 / 0 at 22:59Z) — `check` and `clippy` log `Checking nous v0.1.0` from this clone (the shared target's dev-profile fingerprints name whichever clone checked last; a run that compiles nothing is re-run in a target directory this tree owns — here the shared dir did compile from this tree); clippy's one warning line is the manifest's pre-existing `invalid feature `gpu` in required-features of target gpu_decode_bench` |
| check-claims / book-check | OK / OK (25 glossary entries, 0 findings), at both heads |
| the pins: `coopmat_spirv_is_the_glsl` with the pinned glslc; the `attn_read_exact` module pins (6 × 42, 0 × 18) | 5 passed: `coopmat_spirv_is_the_glsl` (the committed `coopmat_gemm.spv` is the pinned glslc's, byte for byte) and the four `attn_read_exact` module pins — `carries_no_contraction_as_42` (6 × 42, 0 × 18, the five builder decorations, the control's module differing in exactly the six), `walks_with_float64`, `refuses_a_strange_workgroup`, `dump` [receipt: evidence/item720/dec42/gates/pins.log] |
| the loader tests (`gpu::vulkan`) | 5 passed (the `gpu::vulkan` filter of the head's harness, under the hold granted 05:55:47Z at `5b2683f8`; 5 passed at `ba2e8c84`, 02:55:58Z) [receipt: evidence/item720/dec42/gates/loader-kv4.log] |
| the kv4 suite, each test alone | 8 tests, each alone in its own process under the same hold: 7 passed, 1 failed — `kv_seed_k4_writes_the_cpu_pack` (3 code words differ from the CPU pack), the pre-existing name of PR 125's base list; no stall at the exit (each process returned in under a second); the same 7 / 1 at `ba2e8c84` |
| the gpu lib suite | 866 passed / 16 failed / 74 ignored at `5b2683f8` (the hold granted 06:59:16Z on the third try, 791 s under a load average of 30 from other lanes; `gates/gpulib.log`) and the same 866 / 16 / 74 at `ba2e8c84` (the hold 03:11:05Z, 115 s; `gates/gpulib-ba2e8c84.log`): every failure a name of PR 125's base list (`evidence/item717/gates/base/failing-at-head.txt`, 17 names) — 16 of the 17, the 17th (`engine::tests::qwen25_two_columns_equal_two_single_steps`) passing here — and nothing outside the list (`baselist.py`'s reading: failed 16, in the list 16, outside none, at both heads) |

## The lease (`3060/lease.log`)

`hold.sh`, both cards: `exec 9>>` the bench lock; the 900 s gap from the latest release by time
across every lease log, slept once outside the lock; `flock -w 900 9 || NOT RUN` with the reading
(the holders on the lock, the latest release, the device); the granted FLOCK verified on the
current inode (the fd's inode == the path's, a `FLOCK … WRITE` entry in `/proc/locks`, a second
process's non-blocking flock refused); the gap re-checked under the lock; the device asserted
idle (over 10 % or over 2,048 MiB used refuses); the binary run with fd 9 closed; the release
logged; `flock -u 9`. On the box thirteen holds were refused and re-queued by name — eleven between 00:28Z
and 02:10Z, two at 06:25Z and 06:41Z — `GPU busy` (another lane's 7 GB job on the device) and `flock -w 900 timed out` —
each with its reading in the log; the holds that ran: the attention read 23:24:09Z, the pin
control 23:54:23Z, the PQ2 suite 00:30:11Z, a first fed-control build 02:10:28Z (its test edit had
not applied — the `sed`'s delimiter — so it read like the pin control; rebuilt and run at
05:14:22Z at `d5897060`), the fold 02:25:28Z, the GDN tail 02:40:38Z, the loader and kv4
02:55:58Z, the gpu lib suite 03:11:05Z — each granted at least 900 s after the previous release
on the box. At `5b2683f8`: the fed control 05:14:22Z (at `d5897060`), the attention suite with its
committed control 05:29:23Z, the loader and kv4 05:55:47Z, the gpu lib suite 06:59:16Z (two refusals first: the flock not granted in 900 s while another lane's 7 GB job held the device, 06:25:54Z and 06:41:54Z, both with readings in the log). The 3090 Ti host: `3090ti/lease.log` — the attention
read's holds 22:27:13Z (the first build, the receipt) and 22:42:19Z (the same code), two
refusals with readings
(the per-item lock then in force on that host, contended by twelve lanes); the head's run NOT RUN
(`3090ti/not-run.txt`), the host's memory held by another lane's job. `hold-3090.sh` at this head
takes the host's one shared lease (`~/gpu.lock`, the owner's rule) with a memory gate.

The fold, the GDN tail, the PQ2 suite and the two scripted controls name `ba2e8c84` or `d5897060`,
this round's test commits before and after the rebase onto `34e0d388` (an evidence-only commit:
`git diff 7e074a29 34e0d388 -- nous src tools` is empty; `git diff ba2e8c84 d5897060 -- nous src
tools` is empty too). The attention read with its committed control and the gate name `5b2683f8`,
the pushed head; `git diff d5897060 5b2683f8 --stat` touches `attn_read_exact.rs` and its test
only — the builder's decoration parameter and the control test — and at those pre-merge heads
the module's words are the same (the SPIR-V read at both: sha256 `1b550198…`, six words from the
control's). The merged head's read is above (`565c3429…`, 7 of 2,072).

Exposure: `evidence/item720/exposure.txt` (the scan of this directory, the diff and the commits:
0 hits); DCO: the commits signed off by their author.
