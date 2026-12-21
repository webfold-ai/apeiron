# evidence/item720 — the Bonsai per-row kernels as batch forms and the 32-row PQ2_0 tile (Orca item 720)

Every file is the output of one command, read as it was produced. Home paths are `$HOME`, the
owner desktop host reads `$HOST`, and the box's artifact mount is `$CHECKPOINT`: placeholders for
what is each host's own, not this repository's [receipt: evidence/item720/commands.txt]. The tests
are `nous/tests/gpu_fold_batch.rs`, `gpu_gdn_tail_batch.rs`, `gpu_attn_read_exact.rs` and
`gpu_pq2_coopmat.rs` (the tail and the counting pin over it); the binaries are `gpu_*-<hash>`
built `--release --locked -p nous --features gpu` (the counting pin: `--features
gpu,expand-count`) [receipt: evidence/item720/commands.txt]. The capture is
`$HOME/item720-data/bonsai-capture-v1.bin` on both hosts, sha256
`9b4490db3a8ac106f7185c70a5c5caa7a7d4266d635675c404092f45d8d646a8`, produced by `bonsai_capture`
over the chain's artifact [real ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23]
and asserted by every test before any row is read (the test recomputes the file's sha256 and
compares it with `ITEM720_CAPTURE_SHA256`; the capture carries the artifact's sha256, which the
test compares with the chain's record) [receipt: evidence/item720/3090ti/gpu_fold_batch.txt].

Every comparison below is like-for-like on one split, the chain's artifact and its capture
[split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split].

## The capture

`bonsai_capture` (an apeiron example, `nous/examples/bonsai_capture.rs`): the chain's laws in f32
through the real artifact's first five layers — the embedding row un-rotated as the chain's
`inverse_lookup_stored` does it (the signed fold of the PQ2_0 latent row, never a weight value),
then per block the RMS norm, the fold (`fwht_fixed` with the contract's signs), the int8 chart, the
as-stored PQ2 gemv of every projection, the GDN tail or the attention block (the QK norms and the
rope in f64, `host_attention`, the gate), the residual adds and the SwiGLU — over eight real
tokens (the words of a sentence looked up in the file's vocabulary) [receipt:
evidence/item720/capture-box.sh]. Why this and not the chain or the engine: the chain has no
capture route at PR `0c16b3b7`'s head (no activation dump in the diff) and its working tree is not
reproducible from the PR (the item 710 migration and the apeiron override are uncommitted there);
apeiron's exact engine refuses this artifact by name — `UnsupportedEmbeddingQuant { ggml_type: 0 }`
at the GDN blocks' F32 `ssm_beta`/`ssm_alpha` projections and the un-executed
`prism.hadamard.version = 2` tied embedding (the first `bonsai_capture` ran the engine's tap and
recorded those refusals) [receipt: evidence/item720/capture-box.sh]. So the rows are a real f32
forward of the real weights through the chain's laws, not the chain's device run; the oracles
compare two device forms over the same rows, which is what they need.

## The oracles (identical on both cards on the capture's rows)

| form | oracle | result |
|---|---|---|
| (a) the fold, batch vs per-row | the Q32.32 words and the f32 out of one dispatch a kernel over n rows vs the chain's 3n dispatches, at n = 32 / 64 / 7, on hidden 5120 / value 6144 / ffn 17408 | 0 of 2,228,224 words differ (ffn, n = 64); both forms equal the chain's host fold [receipt: evidence/item720/3090ti/gpu_fold_batch.txt] [receipt: evidence/item720/3060/gpu_fold_batch.txt] [real ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23] [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] |
| (d) the tail of the PQ2_0 coopmat GEMM | the real rows of the tail (tokens 32 / 48 / 64) vs the untailed kernel on the same padded chart, both faces, on the synthetic 256×1024 tensor and the Bonsai qkv / gate / down tensors | 0 of 52,428,800 integer-face cells differ (qkv, tokens 32); 0 on the f32 face [receipt: evidence/item720/3090ti/gpu_pq2_coopmat.txt] [synthetic 256x1024] [real ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23] [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] |
| (d) the counting pin | the control reads the counter non-zero, then chart → tail module → dispatch → readback | 0 f32 expansions, the tail's 32 real rows equal the untailed kernel's [receipt: evidence/item720/3090ti/gpu_pq2_coopmat.txt] [real ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23] |
| (b) the GDN tail, batch vs per-row | the readout after the gated norm, the recurrent state and the conv history across chunks of 32 / 25 / 7 rows with the state carried | 0 of 786,432 state words differ; 0 readout words; 0 history words [receipt: evidence/item720/3090ti/gpu_gdn_tail_batch.txt] [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] |
| (c) the attention read | the chain's `host_attention` vs the kernel at 8 / 128 / 2,062 positions | BOUNDED, not bit-identical: 1 / 4 / 24 ulp of max \|out\| at `Decoration` 42 (2 / 4 / 100 under the first commit's 18), within the stated bound; the driver's f64 exp is binary32-class (max 1.46e-7 relative against libm's) — refused by name [receipt: evidence/item720/3090ti/gpu_attn_read_exact.txt] [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] |
| (c) the int8 K carrier read | the exact int8 dot scaled, vs the host's f64 read over f32 keys | 0.047 relative deviation — refused by name [receipt: evidence/item720/3090ti/gpu_attn_read_exact.txt] [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split] |

## The rows

Wall time of one `run_offsets` (the chain's unit: the whole list in one submit), the mean of three
7-run sets with the arms interleaved, the spread printed; three seconds of the batched list
back-to-back before either arm (an idle device runs short bursts at idle clocks: the first GDN rows
read 290 ms per chunk before the warm-up and 4.9 ms after [receipt:
evidence/item720/3090ti/gpu_gdn_tail_batch.txt]). The buffer layout is the chain's: the Q32.32
words, the recurrent state and the conv history device-local; the f32 activation rows
host-visible (the first GDN rows with a host-visible state read 60× slow and are not the chain's)
[receipt: evidence/item720/3090ti/gpu_gdn_tail_batch.txt].

**The owner desktop host (RTX 3090 Ti)**, its own lease, the device idle (`3090ti/`), every row
like-for-like on one split [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split]:

| form | n | per-row | batch | ratio |
|---|---:|---:|---:|---:|
| fold, hidden 5120 | 32 | 96 dispatches, 622 µs | 3 dispatches, 91 µs | 6.9× |
| fold, value 6144 | 32 | 96 dispatches, 637 µs | 3 dispatches, 102 µs | 6.3× |
| fold, ffn 17408 | 32 | 96 dispatches, 778 µs | 3 dispatches, 219 µs | 3.6× |
| fold, hidden / value / ffn | 64 | 1234 / 1257 / 1521 µs | 144 / 170 / 401 µs | 8.6× / 7.4× / 3.8× |
| fold, hidden / value / ffn | 7 (the tail) | 148 / 150 / 173 µs | 70 / 73 / 77 µs | 2.1× / 2.1× / 2.3× |
| GDN tail (6 kernels) | 32 | 192 dispatches, 4,863 µs | 6 dispatches, 2,369 µs | 2.05× |
| GDN tail | 64 | 384 dispatches, 9,758 µs | 6 dispatches, 4,682 µs | 2.08× |
| PQ2_0 coopmat qkv 10240×5120 | 32 tokens | padded 64 tile, 162 µs | tail, 135 µs | 1.20× |
| PQ2_0 coopmat gate 17408×5120 | 32 tokens | padded, 1,562 µs | tail, 1,414 µs | 1.10× |
| PQ2_0 coopmat down 5120×17408 | 32 tokens | padded, 1,550 µs | tail, 1,444 µs | 1.07× |
| attention read | 128 / 2,062 positions | host (sequential over heads), 386 / 7,240 µs | device, 82 / 933 µs at `Decoration` 42 (74 / 778 under 18) | — |

[receipt: evidence/item720/3090ti/gpu_fold_batch.txt] [receipt: evidence/item720/3090ti/gpu_gdn_tail_batch.txt] [receipt: evidence/item720/3090ti/gpu_pq2_coopmat.txt] [receipt: evidence/item720/3090ti/gpu_attn_read_exact.txt] [real ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23]

The GDN tail's per kernel at n = 32, the per-row form: conv 5.9 µs a dispatch, l2q 18.6, l2k 18.7,
gk 5.5, rule 73.0, gn 23.0 (the chain's stage table on the box reads 5.4 / 16.6 / 16.6 / 3.7 /
182.8 / 60.8 for the same kernels); the batched kernels alone: conv 41 µs, l2q 42, l2k 40, gk 28,
gn 86, the rule 4,445 µs measured alone but about the per-row rule's total inside the list (the
alone-kernel rows ran without the warm-up and are a rough breakdown; the list rows are the counted
ones) [receipt: evidence/item720/3090ti/gpu_gdn_tail_batch.txt]. The attention read's host figure
is sequential here; the chain's is rayon over 24 heads, about 16 / 300 µs on 24 threads
[projection], so the f64 device read is not a win at the chain's context.

**The box (RTX 3060)**, the gapped lease: one binary per hold, the 900 s gap kept by the clock
(`3060/`), like-for-like on one split [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split]:

| form | n | per-row | batch | ratio |
|---|---:|---:|---:|---:|
| fold, hidden 5120 | 32 | 96 dispatches, 393 µs | 3 dispatches, 116 µs | 3.4× |
| fold, value 6144 | 32 | 96 dispatches, 390 µs | 3 dispatches, 171 µs | 2.3× |
| fold, ffn 17408 | 32 | 96 dispatches, 504 µs | 3 dispatches, 272 µs | 1.9× |
| fold, hidden / value / ffn | 64 | 762 / 748 / 1,001 µs | 179 / 205 / 488 µs | 4.3× / 3.7× / 2.1× |
| fold, hidden / value / ffn | 7 (the tail) | 111 / 114 / 150 µs | 59 / 63 / 98 µs | 1.9× / 1.8× / 1.5× |
| GDN tail (6 kernels) | 32 | 192 dispatches, 8,147 µs | 6 dispatches, 6,085 µs | 1.34× |
| GDN tail | 64 | 384 dispatches, 16,138 µs | 6 dispatches, 11,728 µs | 1.38× |
| PQ2_0 coopmat qkv 10240×5120 | 32 tokens | padded 64 tile, 329 µs | tail, 327 µs | 1.01× |
| PQ2_0 coopmat gate 17408×5120 | 32 tokens | padded, 487 µs | tail, 443 µs | 1.10× |
| PQ2_0 coopmat down 5120×17408 | 32 tokens | padded, 597 µs | tail, 493 µs | 1.21× |
| attention read | 128 / 2,062 positions | host (sequential over heads), 774 / 12,972 µs | device, 99 / 1,029 µs at `Decoration` 42 (87 / 867 under 18) | — |

[receipt: evidence/item720/3060/gpu_fold_batch.txt] [receipt: evidence/item720/3060/gpu_gdn_tail_batch.txt] [receipt: evidence/item720/3060/gpu_pq2_coopmat.txt] [receipt: evidence/item720/3060/gpu_attn_read_exact.txt] [real ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23] [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split]

The attention read's counts on the box are the owner desktop host's digit for digit (168 of 192
f64 exponentials, 69 of 192 f32 weights, 1,678 of 6,144 output words at n = 8; the device `exp`
is the same driver library on both cards) and the deviations the same 1 / 4 / 24 ulp at 8 / 128 /
2,062 positions [receipt: evidence/item720/3060/gpu_attn_read_exact.txt] [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split]. The tail on the box
gains less than on the owner desktop host because the GEMM at 32 tokens is weight-bandwidth-bound
there (one read of the carrier a tile either way; the tail halves the MMAs, not the read) [receipt:
evidence/item720/3060/gpu_pq2_coopmat.txt] [projection].

The box holds: the first ran under `run-3060-all.sh`; the second, third and fourth were refused by
the lease at 13:53Z — another lane's job held 4,980 MiB of the device (the lease refuses a busy
GPU by name; `3060/gpu_gdn_tail_batch.txt` carries the refusal) — and `run-3060-rest.sh` re-ran
them when the device freed, the 900 s gap kept (the holds from 14:07:52Z, 14:22:5xZ and 14:38:2xZ,
each a binary under the lease, the device idle at each start) [receipt:
evidence/item720/3060/gpu_gdn_tail_batch.txt].

## The glslc identity

`glslc-identity.txt`: the pinned glslc (shaderc v2023.8 v2025.3) turns the base `.comp`
(`base.comp`, the item 717 head) into the committed base image `a3982d8a…` and the head `.comp`
into the committed `coopmat_gemm.spv` `68753cb6…`, byte for byte on the box and on the owner
desktop host; `coopmat_spirv_is_the_glsl` green with the pinned glslc on PATH on both [receipt:
evidence/item720/glslc-identity.txt].

## Gates

`gates/` is the contributor gate on the box (rustc 1.96.0, the pinned glslc on PATH, the device
idle, every test step one binary under the item lease with the 900 s gap); `gates-3090/` the same
on the owner desktop host (cargo 1.100.1, no glslc on PATH, its own lease).

| step | box (the gate of record) | owner desktop host |
|---|---|---|
| `cargo check --workspace --all-features --locked` | 0 | 0 |
| `cargo fmt --all -- --check` | 0 | 0 |
| clippy `-D warnings` (workspace, all targets) | 0 | red at the BASE under the newer toolchain: `clippy::chunks_exact_to_as_chunks` in `src/crt_complex/gpu_spv.rs` and `clippy::assert_is_empty` in `tests/engine_tap.rs`, neither in this diff; `-p nous` with those two allowed: 0 |
| `check-claims.py`, `book-check.py` | OK, OK | OK, OK |
| the loader tests (`gpu::vulkan`) | 5 passed | 5 passed |
| the kv4 suite | 7 passed / 1 failed: the pre-existing `kv_seed_k4_writes_the_cpu_pack` | the same |
| the gpu lib suite | 850 passed / 16 failed / 74 ignored in 114 s: every failure a name of PR 125's base list (`evidence/item717/gates/base/failing-at-head.txt`, 17 names); the seventeenth, `engine::tests::qwen25_two_columns_equal_two_single_steps`, passes here; nothing outside the list | 841 passed / 25 failed / 74 ignored: the base list less `block_importance_loss_matches_host` (passing there), plus 6 SPIR-V freshness checks that need glslc on PATH (absent on that host: `finish`, `inv_map`, `place`, `coopmat`, `block_map`, and `f64_maps_match_cpu`'s) and 3 device tests that PASS isolated at this head and at the base commit (`flash_partial_k4_reads_the_cpu_carrier`, `delta_bwd_device_matches_ref`, `admm_x_update_matches_cpu`: the full suite ran its device tests in parallel on a device another process held 3.4 GB of) |

[receipt: evidence/item720/gates/summary.txt] [receipt: evidence/item720/gates/gpulib.log] [receipt: evidence/item720/gates-3090/summary.txt] [receipt: evidence/item720/gates-3090/gpulib.log]

The first gate run on the box (13:57Z) took the gpu lib suite without the lease beside another
lane's job: 847 passed / 19 failed / 74 ignored in 758 s [receipt: evidence/item720/gates/summary.txt] — not counted (the chain line's lease notice of 14:05Z: a gpu lib suite is a device run); the
rows above are the leased re-run (the holds at 14:55:43Z, 15:10:43Z and 15:26:15Z).

The base-commit comparison on the owner desktop host: a `git archive` of the base commit with its
own target ran the five tests the head's full suite failed and the base list does not name — four
pass at the base and at the head isolated; `f64_maps_match_cpu` fails at both for want of glslc on
PATH.

**The maintainer gate** (`proof/regen.sh`): the `Kb` builder gained the f64 type, so the
extraction moves; `proof/ApeironWord.lean` is regenerated on the box with the pinned Aeneas
`nightly-2026.09.09-505b6ca` and Charon 0.1.254 (`proof/bootstrap.sh --check` OK on that install;
`regen-after-gate.sh`, the log's tool-identity lines are the receipt) and `regen.sh --check` reads
`extraction is fresh` there (rc 0); the diff is the `double` field through the `gpu.nn.Kb`
constructors and the `Float64` capability emission, no other unit. The regenerated module builds
in Lean on the box (`cd proof && lake build ApeironWord`: the patched Aeneas model, then the
module, rc 0, the module in 181 s; Lean v4.31.0, the Mathlib packages symlinked from another
lane's clone at the manifest's rev) [receipt: evidence/item720/README.md]. No corpus theorem
names `gpu.nn.Kb`. The corpus build on the box (`bridge-box.sh`, the Mathlib packages of another
lane's clone symlinked at the manifest's rev) was stopped by this lane's disk guard at 7,742 MB
free after 410 built jobs, one module erroring on the way: `Numeric/Engine/Sampler.lean`, unsolved
goals at 400 and 417 and a failed `rewrite` at 452, a file this diff does not touch (the base's red
Lean bridge in CI); the build outputs were removed to bring the box back over the 8,000 MB floor
[receipt: evidence/item720/proof/bridge-box.log].

**CI on the PR** (the push of the evidence commit re-runs it): Signed-off-by, Format, Claims,
Clippy and Tree structure pass; the Test Suite is red on the base's names — the 9 SPIR-V freshness
checks without glslc, the 4 device tests without a device (`delta_bwd_device_matches_ref` passes
on both cards here) and `session::tests::one_hundred_thousand_cells_load_under_one_second`, a
timing bound on the runner — and main's own Test Suite and Proof jobs are red at the base commit
(run 50621228089); the Proof job's `Extraction is fresh` step was red on the first push (the
source line ranges the regeneration moves) and reads fresh after the regeneration (the Proof job re-runs on the evidence commit; its reading is on the PR).

Exposure: `exposure.txt`, the scan of the diff, the commits and every evidence file for addresses,
host names, logins, paths and session ids — 0 hits (`scrub.sh` rewrites `$HOME`, `$HOST`, `$BOX`
and `$CHECKPOINT` into the captured files first) [receipt: evidence/item720/exposure.txt]. DCO:
every commit signed off by its author. The serving crate's identity table and chain pin are owed
at the item 710 merge result.

## Decoration 18 is `Invariant`, not `NoContraction` (the item 723 lane's finding)

The attention read's six pinned sites (the f64 dot's product and sum, the scale product, the exp
sum's add, the f32 output's product and add) were decorated with SPIR-V `Decoration` 18 under the
name `NoContraction`; 18 is `Invariant`, and under it the NVIDIA driver contracted the f32 output
chain into FMAs on both cards (the item 723 lane's probe: 4,096 of 4,096 inputs differing, both
precisions). The fix is `Decoration` 42 at every site (`attn_read_exact.rs`, `DEC_NO_CONTRACTION`),
with the pin read off the words: `the_read_pins_contraction_with_decoration_42` (no device: it runs wherever the test
binary is built; CI's `cargo test --workspace` stops at the nous lib suite's base failures before the integration tests (job 156408841512: the log ends at the lib's result), so the hosts and `tools/gpu-correctness-gate.sh` run it today) counts the `OpDecorate`s — 6 of 42, 0 of 18 on three geometries — and the device test prints
the counts of the module it dispatches. The mutation proof on the 3090 Ti host (`pin-mutation.sh`:
42 → 18 on the host's copy: 0 of 42 and 6 of 18, the test red; restored: green) [receipt:
evidence/item720/proof/pin-mutation-3090ti.txt].

**Which kernels carried the mislabel:** the attention read alone. The fold's batch forms
(`fold_batch.rs`), the GDN tail's row kernels (`deltanet_rows.rs`) and the PQ2_0 tail
(`coopmat_gemm.rs`, the `TOK` constant on the glslc `.comp`) assemble no float-precision
decoration at all — no `OpDecorate` beyond the bindings, built-ins and spec ids — so the
contraction their oracles might have met was none, and the `.comp`'s `precise` is glslc's own 42
(9 `OpDecorate … 42` in the committed `coopmat_gemm.spv`, none of 18). Their bit-identity claims
compare two device forms built by the same instruction sequences, and are unchanged by
construction; they were re-run at the 42 head on the 3090 Ti for fresh receipts all the same:
the fold bit-identical again (the test `ok`), the GDN tail 0 of 786,432 state words over chunks
32 / 25 / 7 again, the tail's suite re-run at the 42 head on the 3060, under the lease after the item 727 lane's device job: 8 passed, the tail bit-identical again (0 of 52,428,800 qkv cells at 32 tokens, 0 of 178,257,920 gate and down cells at 64), the counting pin green, the tail rows 1.01× / 1.26× / 1.21× at 32 tokens [receipt: evidence/item720/3060/gpu_pq2_coopmat-decoration42.txt] [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split]; the 3090 Ti's two attempts were SIGKILLed (rc 137 at 21:33Z and 22:57Z: a 14.9 GB host shared with the item 709 lane's 7 GB job — the out-of-memory class; its partial log is kept as `3090ti/gpu_pq2_coopmat-decoration42.txt`, the bit-identity lines complete before the kill). The claim needed no re-run to stand — the fix's diff is `attn_read_exact.rs` and its test alone (0 lines in `coopmat_gemm.rs`, the `.comp`, `fold_batch.rs`, `deltanet_rows.rs`, `glue_q32.rs`, `hadamard.rs`), so the tail's assembled SPIR-V is byte-identical to the head the 18 reading was taken at [receipt: evidence/item720/README.md].

**The attention read re-measured with 42** (both cards, the counts digit for digit):

| n | under 18 (the first reading) | under 42 |
|---:|---|---|
| 8 | 2,500 of 6,144 output words differ, max 2 ulp | 1,678 differ, max 1 ulp |
| 128 | 2,031 differ, max 4 ulp | 1,152 differ, max 4 ulp |
| 2,062 | 738 differ, max 100 ulp | 378 differ, max 24 ulp |

The f64 exponential and f32 weight counts are the same under both (168 of 192, 2,688 of 3,072,
43,302 of 49,488 exponentials; 69, 1,104, 17,273 weights): 18 masked nothing of the exp and
added the contraction's own differences to the output; with 42 the output chain is the host's and
what remains is the exp's. The verdict stands — BOUNDED, not bit-identical, refused by name, the
driver's f64 `exp` binary32-class at max 1.46e-7 relative, the worst cell 0.171 / 0.053 / 0.030
of the bound at 8 / 128 / 2,062 positions [receipt: evidence/item720/3060/gpu_attn_read_exact.txt]
[receipt: evidence/item720/3090ti/gpu_attn_read_exact.txt] [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split]. The un-contracted read costs
the separate multiply and add: 81.7 / 932.8 µs at 128 / 2,062 positions on the 3090 Ti (74.2 /
778.1 under 18), 98.5 / 1,029.2 µs on the 3060 (86.9 / 867.2 under 18) [receipt:
evidence/item720/3090ti/gpu_attn_read_exact.txt] [receipt: evidence/item720/3060/gpu_attn_read_exact.txt] [split ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23, like-for-like on one split]. The 18 readings are kept as
`gpu_attn_read_exact-decoration18.txt` on both cards [receipt:
evidence/item720/3090ti/gpu_attn_read_exact-decoration18.txt] [receipt:
evidence/item720/3060/gpu_attn_read_exact-decoration18.txt].

**The gate at the Decoration-42 head, merged with main's IQ3/IQ1_M carriers (`2f3d3065`):** on
the box, the CPU steps with the device held by another lane — check 0, fmt 0, clippy 0, the pin
test green, claims and book-check OK [receipt: evidence/item720/gate42-merged-box.log]. The first
reading of clippy at this head was red on the test crates' imports again (the shared target
directory, built by another lane's tree of the same crate in between: `gate42-box-first.log`),
green after the `touch` of both crates' `lib.rs`; the device steps of the gate (the loader, kv4
and gpu lib suites) are not re-run for this fix — the diff is one constant and one test file in
a module the lib suite's device tests do not dispatch, and the device is held by the item 727
lane's two-hour job.

## The merged tree (main's IQ2/IQ1 carriers, `ef192fb0`, merged in `88a4e640`)

Main moved under the PR; the one conflict was `tools/gpu-correctness-gate.sh`'s test list (both
lanes' device tests kept). On the merged tree, on the box, after a `touch` of both crates' `lib.rs`:

| step | reading |
|---|---|
| check / fmt / clippy `-D warnings` / claims / book-check | 0 / 0 / 0 / OK / OK |
| the loader tests | 5 passed |
| the kv4 suite | 7 passed / 1 failed: the pre-existing name; the harness prints its result in 5.46 s and the process exits 6.5 min later (a thread that does not join, on main's binary too: below) |
| the gpu lib suite | 863 passed / 16 failed / 74 ignored in 153 s: every failure a name of PR 125's base list (the 17th passes); nothing outside the list |

[receipt: evidence/item720/gates/summary.txt] [receipt: evidence/item720/gates/gpulib.log] [receipt: evidence/item720/gates/kv4.log]

The first run of the gate on the merged tree read clippy red on three of this diff's test crates
(`unresolved imports` of this diff's own names): the shared target directory names the `nous`
artifacts of two source trees alike, and the attribution build of `origin/main` below had
overwritten the rlib the test crates link; the fingerprint said fresh and the linker saw main's
library. A `touch` of `lib.rs` rebuilt both crates and clippy read 0 [receipt:
evidence/item720/gates/clippy.log]. A lesson for every lane that builds two trees of one crate
into `apeiron-shared`: copy the binary out and `touch` before the next build, or use a target
directory a tree owns.

**The kv4 suite's parallel stall, attributed.** The gate's kv4 hold at 16:32Z never finished (the
lease's 900 s cap ended it); the same binary ran each of the eight kv4 tests alone in about a
second (the hunt hold, `kv4/kv4-alone-box.log`); the filter with the default test threads stalled
1 of 3 runs on the merged tree and 1 of 2 on `origin/main`'s own binary (rc 124 at the 300 s cap),
0 of 7 runs on the pre-merge tree (`kv4/kv4-parallel-box.log`: both binaries built from the two
trees, copied aside, sha256 recorded, one lease hold, the gap kept) [receipt:
evidence/item720/kv4/kv4-parallel-box.log] [receipt: evidence/item720/kv4/kv4-alone-box.log]. The
 gate's second merged-tree hold (18:15:55Z) showed what the stall is: the harness printed its
result (7 passed, 1 failed, 5.46 s) and the process exited 6.5 min later - a thread the tests
leave running does not join (the first hold never exited inside the 900 s cap). The stall is on
main's binary and in the `simt`/`dp4a`/`decode` code item 719 changed, by the diff; it is
reported to the coordinator, not fixed here. One gap breach of this lane's is recorded in the
same file: the hunt hold took the lease 59 s after the previous release (the gap was read from
the last line of two concatenated lease logs, an older release); the scripts now sort the releases
by time.

**The extraction on the merged tree.** `proof/regen.sh` exits 1 there: Aeneas refuses
`apeiron_word::fused::iq_fields` ("Early returns inside of loops are not supported yet",
`nous/src/engine/ops/fused.rs` lines 361–382, main's item 719 code) and writes a partial file;
`--check` reads 1 for the same reason. Main's own CI is red at the same step (run 50647501862's
Proof job, `Extraction is fresh`). The committed `proof/ApeironWord.lean` is therefore the
regeneration of the pre-merge tree (fresh there: `extraction is fresh`, rc 0; the module builds in
Lean), and the merged tree's check is re-run when `fused::iq_fields` is rewritten without the
early return [receipt: evidence/item720/proof/regen-box.log] [receipt:
evidence/item720/proof/apeironword-lean-build.log].

### The residual attributed, the control committed, the re-runs under the lease (`dec42/`)

`dec42/README.md` is the record. The test feeds the device's exp values to the host's own
arithmetic: the `fed` count is 0 of every weight and output word at 8 / 128 / 2,062 positions on
both cards, so the exp library alone separates the read from the host's libm read; the control is
a committed, runnable test (`the_control_at_decoration_18_is_not_the_host_arithmetic`, the same
builder at 18: the output 2,010 of 6,144 words, the weights 0 of 192 — the contraction in these
rows). The SPIR-V read of the head's module against the control's: 6 of 1,704 words differ, each a
decoration operand 18 → 42. At the head the fold (0 of 2,228,224), the GDN tail (0 of 786,432) and
the PQ2 tail with the counting pin (0 of 52,428,800; 0 expansions) re-ran on the 3060 under the
lease, and the contributor gate ran with its device steps under the lease (the loader 5 passed;
kv4 7 of 8 each test alone, the pre-existing name; the gpu lib suite 866 / 16 / 74, every failure in PR 125's base list, nothing outside it); the 3090
Ti's runs at the head are NOT RUN (the host's memory held by another lane's job). `scrub.sh` names
no host, login or mount: they come from the environment at run time, and its scan covers every
file under this directory including itself [receipt: evidence/item720/exposure.txt].

## The scripts, as run

`sync.sh` / `sync-3090.sh` (push the worktree to a host and run a command there), `env.sh` /
`env-3090.sh`, `hold.sh` (the gapped box lease: the current inode, the device asserted, a busy GPU
refused) / `hold-3090.sh` (the owner desktop host's lease), `run-test.sh` (build one test binary,
hold it, capture to `<card>/<test>.txt` with the host, the device, the clocks, the capture's
recomputed sha256 and the binary's sha256), `run-3060-all.sh` / `run-3060-rest.sh` (the holds in
sequence with the gap kept; the rest re-runs the refused ones when the shared device frees),
`gate-after-run.sh` / `gates-3060.sh` / `gates-3090.sh` (the contributor gate), `capture-box.sh`
(the capture), `scrub.sh` (the placeholders and the exposure scan; the names from the environment, every file scanned), `base.comp` (the pre-change
GLSL), `commands.txt`.
