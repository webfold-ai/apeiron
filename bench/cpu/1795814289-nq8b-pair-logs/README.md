# The 8B pair's raw logs

Raw output for `bench/cpu/1795814289-nq8b-pair.md`. Host: OVH box, 8 vCPU EPYC Milan, 32 GiB,
`APEIRON_THREADS=8`. llama.cpp `049326a` (`llama-bench` build 9949), `Qwen3-8B-Q4_K_M.gguf`.

| file | what ran | result |
|---|---|---|
| `interleaved.sh` | the paired set: llama prefill, ours prefill, llama decode, ours decode, three rounds | — |
| `ours-interleaved.out` | the output of `interleaved.sh` | prefill 42.293 / 42.289 / 42.229 s; decode 9.406 / 9.393 / 9.534 s |
| `llama-prefill-decode.csv` | `llama-bench -p 1827,0 -n 0,128 -t 8 -r 3 -o csv`; first line is the guard's stderr | prefill 36.130 s ± 0.169; decode 45.90 ms/token ± 0.57 |
| `paired-sequential.sh` | three rounds of the paired set with `llama-bench -o json` and the split; its output is `draft-3x.out` | — |
| `ours-sequential.sh` | three process runs of `prefill_width` and `generate` | — |
| `ours-sequential.out` | the output of `ours-sequential.sh` | prefill 42.543 / 42.354 / 42.533 s; decode 9.427 / 9.345 / 9.538 s |
| `ours-draft-split.out` | `lookup_accept --lookup-only --draft 8` with `APEIRON_TRACE` | 117.784 ms/token, 48 rounds, 80/80 accepted, full split |
| `draft-3x.out` | the output of `paired-sequential.sh`: three runs of the split and draft command | 117.08 / 116.68 / 120.64 ms/token, mean 118.14 |
| `draft-exact.out` | the same command without `--lookup-only` | 80/80 accepted, ids exact, histogram [9,0,40,0,...] |
| `phase-split-3x.out` | `phase_split --steps 24`, three runs each on the 8B and the 0.6B fixture | 8B 73.23 / 73.81 / 73.20 ms/token; 0.6B 14.47 / 14.33 / 14.55 ms/token |
| `phase-split-target.out` | `phase_split --target ffn` (three runs) and `--target head` on the 8B | ffn exits 0 at 59.2–59.8%; head is refused at 7.6% |
| `nq-stats.out` | `nq_stats --pack model.nqp`; first line is the guard's stderr | 252 linears, 1,023,445,968 factor bytes, 1.178785 b/w, 30 residual layer-planes |
| `pack-expansion.py` | the section-directory arithmetic for the i64 expansion, shared V, norms and KV | — |
| `pack-expansion.out` | `python3 pack-expansion.py` on the box | payload 1,533,950,928 B; expansion 70,802,112 B; accounted 1,701,410,448 B at 23.2 GB/s; 8,347,058,176 executed sign terms, 1.202× the dense MACs |

`ours-draft-split.out` and `draft-3x.out` ran with `--lookup-only`, which skips the greedy baseline
and the id check; the `exact` token on those lines is not a verification. `draft-exact.out` is the
run without the flag, and its `exact` is the check.

`sha256sums.txt` holds the hashes of these logs, the five apeiron example binaries that produced
them, and the five model files (`Qwen3-8B-Q4_K_M.gguf`, `skeleton-q6k-q4kembed.gguf`,
`model.nqp`, the 0.6B `skeleton-q8head.gguf` and `nq06-v3.nqp`).
