# evidence/item749 — the PQ2 gemv occupancy: measured, the bound named, the levers one at a time (Orca item 749) [receipt: the Orca item]

Operately `orca-item-749-the-pq2-on-BqIXg3NcDnUkeKuLtmhQ3u` (Sanguine) [receipt: the Operately task].
Branch `yokoszn/item749-gemv-occupancy`, off apeiron main at the commit the branch was cut from [receipt: the branch's merge base].
Every file is the output of one command, read as it was produced; home paths are `$HOME`, and the box's
checkpoint mount (the artifact's directory, a mount that is the box's own, not this repository's) is `$CHECKPOINT`.
No host name, login, address or box path is in any file here: the exposure scan is `scrub.sh`, which names
its sources by placeholder and is excluded from its own scan [receipt: evidence/item749/scrub.sh].

## The kernel and its law

`nous::gpu::simt::dp4a::gemv_dp4a_pq2_module` (`nous/src/gpu/simt/dp4a.rs`): one thread a row,
the whole k walked per thread over the file's scale groups; per sub-block two code words
(`W[c·M + r]`, the codes of the block) through four `OpSUDot` phases against the activation
chart's words, the integer `Σ q·xq` converted once and scaled `sx`, then the group's one multiply
by the stored `f16 d`: `acc += d·(Σ_j sx_j·Σ q·xq_j − Σ_j xs_j)`. **The stored block is the one
face; no dequantization**: the integer face is the raw code against the int8 chart, the `-1` of
`w = d·(q−1)` rides the `xs` stream. A lever that changes the integer face is refused by name.

The bindings (set zero: W, XQ, OUT, DM, XS, SX in that order); dispatch `(m/local, 1)`
[receipt: evidence/item749/api-shape.md]. The chain (omniguous PR one-one-five,
`serve/model/bonsai/gpu.rs`) binds it at `LOCAL = 128` [receipt: serving/peregrine/src/serve/model/bonsai/gpu.rs]:
per token in the decode step for every projection — the measuring pass's stage table reads `gemv
(DP4A Q2 chart)` at 30.3 % of the step, 401 dispatches [receipt: serving/peregrine/docs/item709-bonsai-prefill.md, section 1f] —
and in the chunked prefill for the output head (`output.weight`) once a step: the chunk path's
projections are on the cooperative-matrix GEMM of the PQ2 carrier [receipt: serving/peregrine/src/serve/model/bonsai/gpu.rs, `chunk_skeleton`].

The Bonsai dense projection shapes, read from the artifact's header (`tools/gguf_meta.py`; the
ladder's rung: the gguf rows of the artifact whose sha256 begins `ededc9fc0a8a`) [real ededc9fc0a8a]:

| shape | tensor | m × k | where measured |
|---|---|---|---|
| attn_qkv | `blk.0.attn_qkv.weight` | 10240 × 5120 | [real ededc9fc0a8a] |
| ffn_gate | `blk.0.ffn_gate.weight` | 17408 × 5120 | [real ededc9fc0a8a] |
| ffn_down | `blk.0.ffn_down.weight` | 5120 × 17408 | [real ededc9fc0a8a] |
| ssm_out | `blk.0.ssm_out.weight` | 5120 × 6144 | [real ededc9fc0a8a] |
| attn_gate | `blk.0.attn_gate.weight` | 6144 × 5120 | [real ededc9fc0a8a] |
| head | `output.weight` | 248320 × 5120 | [real ededc9fc0a8a] |

## The dials (`GemvPq2Dial`, `gemv_dp4a_pq2_dial_bytes`)

One emitter (`Pg::emit_dial`), the default kernel's bindings and OUT law, the default module's
words unchanged: its digest stays pinned by `gpu_pq2_offset::the_pq2_module_spirv_is_unchanged` [receipt: evidence/item749/gates/gpulib.log].

| dial | the lever | the integer face | the f32 face |
|---|---|---|---|
| `local` | the workgroup shape: the threads a workgroup | bit for bit | bit-identical |
| `rows` | the rows a thread: a `uvec2` / `uvec4` code read spanning two or four rows | bit for bit | bit-identical |
| `split` | the K-split: segments a row, each a contiguous range of scale groups, the partials summed in segment order in workgroup memory | bit for bit | a few ulp apart (the group sum's association), within the oracle's bound of the f64 law |
| `tokens` | the batch form: several tokens a dispatch (`OUT[t·m + r]`) | bit for bit | bit-identical |
| `unroll` | the code read layout: the group's eight code words and eight activation word-vectors loaded before the dots, the four sub-block accumulators independent | bit for bit | a few ulp apart (the driver's contracted multiply-add), within the oracle's bound |
| `xq_vec` | the four activation words of a code word as one `uvec4` load | bit for bit | bit-identical |
| `shared` | the activation chart staged in workgroup memory at entry | bit for bit | bit-identical |

The integer face `Σ q·xq` is the pin: on the synthetic chart and on the Bonsai rows every dial is
0 bit mismatches from the default kernel and from the host i64 (`3060/oracle-real-3060.txt`). The
f32 face's differences are the driver's permitted contraction (`unroll`, measured 2.00 ulp) and
the K-split's reassociation (measured 1.50-2.19 ulp), both far inside the stated bound.

## The log

| step | what | where |
|---|---|---|
| zero | the plan and the scripts (`lease-run.sh`, `lease-run-3090.sh`, `sync*.sh`, `env.sh`) | this directory [receipt: evidence/item749/lease-run.sh] |
| one | MEASURE: the occupancy at the Bonsai shapes on the RTX 3060, the bound named; the RTX 3090 Ti NOT RUN | `3060/occupancy-3060.txt`, `bound.md` [receipt: evidence/item749/3060] |
| two | THE LEVERS one at a time, the oracle on the real Bonsai rows, the counting pin | `3060/oracle-real-3060.txt`, `3060/pin-3060.txt`, `levers.md` [receipt: evidence/item749/3060] |
| three | THE PR: the dials, the pins, the gates, the API shape | `gates/`, `api-shape.md`, the PR body [receipt: evidence/item749/gates] |
| four | ROUND 2: origin/main `dff97093` merged as a merge commit (`ff93a5cb`), the gates at the merged head, the RTX 3090 Ti leg | `gates-merged/`, `3060/merged-*.log`, `3090ti/`, `round2.md` [receipt: evidence/item749/round2.md] |

The RTX 3090 Ti ran in round 2: the shared lease on its host, the host-available gate, the merged binary copied there, the same dials and shapes [receipt: evidence/item749/3090ti/lease.log]. Its rows and the 3060's at the merged head are in `round2.md`; the SM count is not reported on either card.

The device's SM count is **not reported**: `VK_NV_shader_sm_builtins` is advertised by the driver
but `VkPhysicalDeviceShaderSMBuiltinsPropertiesNV` comes back zero, chained either way
(`sm_count Some(0), warps_per_sm Some(0)`). The occupancy rows therefore state the launch geometry,
the driver's register and shared-memory statistics and the measured rates, and name the SM count
as unread rather than assuming a SKU figure.
