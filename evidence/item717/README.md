# evidence/item717 — the PQ2_0 carrier through the cooperative-matrix int8 GEMM (Orca item 717)

Every file is the output of one command, read as it was produced. Home paths are `$HOME`.
The test is `nous/tests/gpu_pq2_coopmat.rs`; the binary is `gpu_pq2_coopmat-<hash>` built
`--release --locked -p nous --features gpu` (the counting pin: `--features gpu,expand-count`).

| file | what it is |
|---|---|
| `glslc-identity.txt` | the pinned glslc turns `base.comp` (the pre-change GLSL) into the base image `fa1e1422…` and the head GLSL into the committed `a3982d8a…`: the change to the image is the `PQ2` face and nothing else |
| `3060/oracle-3060-run2.txt` | the integer face (bit for bit, per 32-block and whole row) and the f32 face (bounded, against f64) on the RTX 3060, synthetic rows and real Bonsai rows |
| `3060/final-3060.txt` | the whole PQ2 suite at the committed head on the RTX 3060 (hold 09:18:xxZ, one hold, 5 tests) |
| `3060/rows-3060-run2.txt` | THE ROWS on the RTX 3060 at n = 64/256/512/2048 (hold 08:18:26–08:18:44Z, the gapped lease), the 704 timer |
| `3060/rows-3060-run1.txt` | the same rows with seven dispatches in one command buffer: the superseded timer (see `shape-probe-3060-timer.txt`) |
| `3060/shape-probe-3060.txt`, `3060/shape-probe-3060-timer.txt` | the shape probe that found the timer artifact: PQ2/Q4/IQ4_XS at four shapes; then PQ2 with both timers |
| `3060/iq4xs-704shape-newbinary.txt` | this binary at item 704's shape: IQ4_XS 22.73 TFLOPS at n=512, the 704 record (22.80) reproduced |
| `3060/counting-pin-3060.txt` | the counting pin: control 5120, then chart → module → dispatch with 0 f32 expansions, the carrier bytes the stored bytes |
| `3060/chunk-offsets-3060.txt` | a row-and-token chunk through the dynamic-offset entry equals the copied chunk |
| `3060/lease-3060.log`, `3060/host-3060.txt` | every hold (inode 15001906 asserted, the device asserted) and the host |
| `3090ti/oracle-3090ti.txt`, `3090ti/rows-3090ti-run1.txt`, `3090ti/final-3090ti.txt` | the same on the RTX 3090 Ti (its own lease, `~/item717-gpu.lock`) |
| `3090ti/lease-3090ti.log` | the holds and the host |
| `gates/*.log`, `gates/summary.txt` | the contributor gate on the 3060 box; `gates/base/failing-at-head.txt` the 17 gpu-lib failures, every one in PR 123's base list at the same commit |
| `commands.txt` | the invocations |
| `sync.sh`, `sync-3090.sh`, `hold.sh`, `hold-3090.sh`, `gates-3060.sh`, `env.sh`, `env-3090.sh` | the run scripts as run |
| `sha256.txt` | every file above and the committed `.comp`/`.spv` |
