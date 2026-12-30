# evidence/item717 — the PQ2_0 carrier through the cooperative-matrix int8 GEMM (Orca item 717)

Every file is the output of one command, read as it was produced. Home paths are `$HOME`; the
3060 box's two storage mounts are `$CHECKPOINT` (the Bonsai PQ2_0 artifact's directory) and
`$MODELS` (the Q4_K gguf): placeholders for mounts that are the box's own, not this repository's.
The test is `nous/tests/gpu_pq2_coopmat.rs`; the binary is `gpu_pq2_coopmat-<hash>` built
`--release --locked -p nous --features gpu` (the counting pin: `--features gpu,expand-count`)
[receipt: evidence/item717/commands.txt]. The artifact's sha256 is computed over the file by the
test (`bonsai()`) and asserted equal to the chain's record before any row is read; the independent
review computed it on both hosts too [receipt: evidence/item717/3060/final-3060.txt, the "sha256
computed over the file" line].

| file | what it is |
|---|---|
| `glslc-identity.txt` | the pinned glslc turns `base.comp` (the pre-change GLSL) into the base image `fa1e1422…` and the head GLSL into the committed `a3982d8a…`: the change to the image is the `PQ2` face and nothing else. Measured with the 3060 box's and the 3090 Ti host's glslc (shaderc v2023.8 v2025.3) and by GitHub CI's pinned glslc; the PC guest's glslc v2026.4 (AGENTS.md's canonical byte-check host) is NOT measured by this lane [receipt: evidence/item717/glslc-identity.txt] |
| `3060/oracle-3060-run2.txt` | the integer face (bit for bit, per 32-block and whole row) and the f32 face (bounded, against f64) on the RTX 3060, synthetic rows and real Bonsai rows — hold 2, a gap-broken hold (below); correctness only, re-covered at the committed head by `final-3060.txt` [receipt: evidence/item717/3060/oracle-3060-run2.txt] |
| `3060/final-3060.txt` | the whole PQ2 suite at the committed head on the RTX 3060 (hold 13, gap kept; five tests passed) [receipt: evidence/item717/3060/final-3060.txt] |
| `3060/final2-3060.txt` | the whole suite at the fix head (the sha256 now computed by `bonsai()`: `ededc9fc0a8a…`, the chain's record) on the RTX 3060 — hold 14, 11:40:xxZ, gap kept from the review's 11:17:07Z release; six tests passed in one process (the expand-count binary, so the pin ran too); the one-command-buffer timer read 29.0–32.5 TFLOPS beside the submission timer's 26–32: the 7× reading not reproduced a third time [receipt: evidence/item717/3060/final2-3060.txt] |
| `3060/rows-3060-run2.txt` | THE ROWS on the RTX 3060 at n = 64/256/512/2048 (hold 10, 08:18:26–08:18:44Z, gap kept), the 704 timer — the PR table's 3060 numbers, digit for digit [receipt: evidence/item717/3060/rows-3060-run2.txt] |
| `3060/rows-3060-run1.txt` | the first rows run (hold 4, gap-broken): every carrier read low under the one-command-buffer timer (PQ2 at 4.5 against its 31.3 TFLOPS of run2, the DP4A batch at 0.52 against 3.67); superseded by run2 and kept as the record of that reading [receipt: evidence/item717/3060/rows-3060-run1.txt] |
| `3060/shape-probe-3060.txt`, `3060/shape-probe-3060-timer.txt` | the shape probe (holds 8 and 9, gap kept): PQ2 / Q4 / IQ4_XS at four shapes on synthetic charts [synthetic], then PQ2 under both timers. In the 08:03Z run the one-command-buffer timer read ~7× low for EVERY carrier (PQ2 at 4.27 against 29.14 TFLOPS at 4096×14336 n=512; Q4 at 4.29; IQ4_XS at 3.46) [receipt: evidence/item717/3060/shape-probe-3060-timer.txt]. A single observation: neither the 09:18Z run [receipt: evidence/item717/3060/final-3060.txt], nor the 11:41Z run at the fix head [receipt: evidence/item717/3060/final2-3060.txt], nor the independent review reproduced it — five later holds, warm or cold (the device polled to an idle 210 MHz for a quarter of an hour), either timer order, read the two timers alike (27.97 against 27.25 cold) [receipt: the review's report]. The cause is a device state of those two runs, not a property of recording dispatches in one command buffer or of `step_barrier`: this PR establishes no cost for back-to-back dispatches. |
| `3060/iq4xs-704shape-newbinary.txt` | this binary at item 704's shape: IQ4_XS 22.73 TFLOPS at n=512 against the 704 record's 22.80 — hold 6, a gap-broken hold (timed, supporting) [receipt: evidence/item717/3060/iq4xs-704shape-newbinary.txt] |
| `3060/counting-pin-3060.txt` | the counting pin: control 5120, then chart → module → dispatch with 0 f32 expansions, the carrier bytes the stored bytes (hold 11, gap kept; re-run by the review under its own hold) [receipt: evidence/item717/3060/counting-pin-3060.txt] |
| `3060/chunk-offsets-3060.txt` | a row-and-token chunk through the dynamic-offset entry equals the copied chunk (hold 12, gap kept) [receipt: evidence/item717/3060/chunk-offsets-3060.txt] |
| `3060/lease-3060.log`, `3060/host-3060.txt` | every hold (inode 15001906 asserted, the device asserted) and the host [receipt: evidence/item717/3060/lease-3060.log] |
| `3090ti/oracle-3090ti.txt`, `3090ti/rows-3090ti-run1.txt`, `3090ti/final-3090ti.txt` | the same on the RTX 3090 Ti (its own lease, `~/item717-gpu.lock`; `nvidia-smi` and `free -m` before each load) [receipt: evidence/item717/3090ti/lease-3090ti.log] |
| `3090ti/lease-3090ti.log` | the holds and the host [receipt: evidence/item717/3090ti/lease-3090ti.log] |
| `3090ti/final2-3090ti.txt` | the whole suite at the fix head on the RTX 3090 Ti (six passed, the sha256 computed): PQ2_0 coopmat 81.8 / 94.0 / 88.1 TFLOPS at n=512 [receipt: evidence/item717/3090ti/final2-3090ti.txt] |
| `gates/*.log`, `gates/summary.txt` | the contributor gate on the 3060 box; `gates/base/failing-at-head.txt` the 17 gpu-lib failures, every one in PR 123's base list at the same commit (the review re-ran the base in its own target: the same 17) [receipt: evidence/item717/gates/base/failing-at-head.txt] |
| `commands.txt` | the invocations [receipt: evidence/item717/commands.txt] |
| `sync.sh`, `sync-3090.sh`, `hold.sh`, `hold-3090.sh`, `gates-3060.sh`, `env.sh`, `env-3090.sh` | the run scripts as run |
| `sha256.txt` | every file above and the committed `.comp`/`.spv` [receipt: evidence/item717/sha256.txt] |

## The 900 s gap on the 3060

Six of the lane's first holds did not keep the gapped lease's 900 s gap — holds 1–6,
06:50:36–07:01:00Z, while the item 709 review's job shared the box; hold 7 (07:21:48Z) is 1307 s
after hold 6, and every hold from there kept the gap [receipt: evidence/item717/3060/lease-3060.log].
Two evidence files rest on gap-broken holds: `oracle-3060-run2.txt` (hold 2, 06:55:50Z —
correctness, re-covered at the committed head by `final-3060.txt`, hold 13) and
`iq4xs-704shape-newbinary.txt` (hold 6, 07:00:57Z — a timed supporting row, reproduced by the
review's own run) [receipt: evidence/item717/3060/lease-3060.log]. No counted row (the PR's tables)
rests on a gap-broken hold: `rows-3060-run2.txt` is hold 10 and `rows-3090ti-run1.txt` is the 3090 Ti
host's own lease [receipt: evidence/item717/3060/rows-3060-run2.txt].
