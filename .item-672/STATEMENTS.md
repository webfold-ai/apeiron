# Item 672, phase 1: the serving patterns stated on the apeiron basis

Every row names the statement, the file and the grade. `proved` = a Lean kernel check
passes for the named theorem; `tested` = a named `cargo test` runs the path; `open` = no
statement exists. Extraction roots are from `proof/regen.sh`.

The industry descriptions are what the named systems do, as their papers or trees state
it; they are not measurements of those systems on this box.

## 1. Prefix caching

**Industry.** vLLM's PagedAttention stores KV in fixed blocks and shares a prompt's blocks
across sequences (Kwon et al., SOSP 2023, arXiv 2309.06180). SGLang's RadixAttention keeps
prefixes in a radix tree over token ids with LRU eviction and cache-aware scheduling
(Zheng et al., arXiv 2312.07104).

**What it is in the corpus.** A prefix's state is a shard of the fold, reusable exactly
because the fold is a monoid homomorphism over concatenation.

| statement | file:line | grade |
|---|---|---|
| `Nous.Model.tokenFold_append` : `tokenFold σ (xs ++ ys) = ringMul σ (tokenFold σ xs) (tokenFold σ ys)` | `proof/corpus/Nous/Model/State.lean:101` | `proved`; `#audit` at `proof/corpus/AxiomAudit/Core.lean:839` |
| `Sanguine.TrainingCollapse.gram_stack` : `(stack X₁ X₂)ᵀ * stack X₁ X₂ = X₁ᵀ * X₁ + X₂ᵀ * X₂` | `proof/corpus/Substrate/Algebra/Neural/TrainingCollapse.lean:245` | `proved`; `#audit` at `Core.lean:806` |
| `warm_prefill_equals_cold_prefill_bit_for_bit` (Rust: a cached prefix's `KvState` equals a cold prefill) | `src/engine/prefix/tests.rs:316` | `tested` |

**Open.** No Lean theorem states the equality over `KvState` snapshots. The argument is
prose in the module header: causal attention makes positions `< m` depend only on
`t[0..m]` (`src/engine/prefix/mod.rs:1-20`). `tokenFold_append` is the monoid half; the
"KV contribution" half is not formalised. The full-key identity on a hash hit is the
Table contract (row 2).

**Extraction roots.** `word_kv_append` (`proof/regen.sh:734`), `word_attn_head` (`:735`),
`word_stored_table_get_at` (`:467`).

## 2. Paged KV = the deterministic flat/spill table

**Industry.** vLLM maps logical KV blocks through a per-sequence block table, so
allocation is on demand and waste is under one block per sequence. llama.cpp keeps
per-sequence cells in a KV cache that it can defragment or shift.

**What it is in the corpus.** The bounded store is `Apeiron.Table`: a flat resident face
plus spill, with the canonical read/insert laws and the executed body's refinement.

| statement | file:line | grade |
|---|---|---|
| `Apeiron.Table.get_insertWith_self`, `get_insertWith_ne` | `proof/canonical/Apeiron/Table/Basic.lean:89`, `:97` | `proved` |
| `Apeiron.Table.merge_is_the_only_freedom`, `build_gauge_invariance` | `Basic.lean:111`, `:191` | `proved` |
| `phi64_lowWord_injective` (the 64-bit home multiply keeps distinct keys) | `proof/canonical/Apeiron/Table/WordIdentity.lean:142` | `proved` |
| `Apeiron.MapFace.map_get_refines_canonical_get` (extracted body = canonical `get`) | `proof/corpus/Map/Read.lean:97` | `proved` under `MapRep`; the header states the decision bridge is a premise supplied by the representation |

**Extraction roots.** `word_stored_table_get_at`, `word_stored_table_build_at`,
`word_stored_apply_get`, `word_stored_apply_insert`, `word_stored_relocate_all`,
`word_stored_apply_pending_and_commit`, `word_stored_publish_prepared`
(`proof/regen.sh:467-492`).

**Open.** The capacity/eviction policy of a KV pool is a caller's policy; the Table proves
the store, not the schedule.

## 3. The quantised state as a carrier value

**Industry.** llama.cpp quantises K and V independently (`--cache-type-k/-v`: q8_0, q4_0,
q5_0, iq4_nl, ...), one scale per block, and V quantisation needs flash attention.
vLLM carries fp8 KV. magnitude and strata are **not installed on the 3060 box**: I ran
`command -v magnitude strata` and `ls -d ~/*magnitude* ~/*strata*`, both empty, so I do not
state their mechanism.

**What it is in the corpus.** The carrier dial is `KvCarrier`; the int8 form stores codes
plus one scale per row and the read reconstructs in binary32.

| statement | file:line | grade |
|---|---|---|
| `KvCarrier { Q32, F32, I8 }` and the dial `APEIRON_KV_CARRIER` | `src/engine/attn.rs:30-42`, `:54` | source |
| the i8 contract: `s = max|x|/127`, `code = clamp(round_ties_even(x/s))`, `-128` never stored | `src/engine/attn/i8.rs:1-25` | source |
| `apeiron_word.roundHalfAway_err` : `|round(r) - r| ≤ 1/2` | `proof/corpus/Numeric/Engine/Q32Glue.lean:134` | `proved`; `#audit` at `AxiomAudit/Remaining.lean:692` |
| `roundHalfAway_le_of_abs_le` : `|r| ≤ 127 -> |round(r)| ≤ 127` | `Q32Glue.lean:172` | `proved` |
| `to_q32_simulation` (the f32-to-Q32.32 conversion is its ideal) | `Q32Glue.lean:589` | `proved`; `#audit` at `Remaining.lean:712` |
| `Nous.Model.AttnStage.attnErrBoundV2` (output error from score error `δ` and value bound `V`) | `proof/corpus/Nous/Model/AttnStage.lean:529` | `proved`; no `#audit` row |
| `Sanguine.NullTransformer.attnOut_budget_gap` (bounded support differs by the dropped-mass fraction, no `T`) | `proof/corpus/Substrate/Algebra/Neural/NullTransformer/Layers.lean:735` | `proved`; no `#audit` row |
| `q8_codesum_exact`, `softmax_reciprocal_distrib`, `norm_mean_contraction` | `proof/corpus/Nous/Model/EngineLaws.lean:76`, `:200`, `:188` | `proved` |

**Open, exactly.** No theorem composes the two halves: "the read against the stored
carrier equals the reference read within the stated bound" does not exist. The pieces are
the rounding bound (`code` within half a scale unit) and the attention perturbation bound
(`attnErrBoundV2`), with no file linking `quantise_row` to `δ`. The int8 read is also not
the read the brief describes: `src/engine/attn/i8.rs` dequantises each code in binary32
(`code · scale`) rather than doing an integer dot of query codes against stored codes. The
F32 and I8 carrier bodies are outside the extraction: `Serve/Block/Attn.lean`'s trust
boundary says "Float-carrier (`F32`) bodies and the AVX2 twins are out of scope".

**Bounded load, arithmetic.** At the qwen4exp geometry (2 kv heads, 256 head_dim, 10
attention layers; 30 DeltaNet layers carry no KV), one position is
`2·2·256·10 = 10,240` code bytes plus `2·2·10 = 40` f32 scale bytes, about 10,400 B with
the per-layer rounding the footprint test states. At 200k positions: 2.08 GB at int8,
1.04 GB at q4, 0.52 GB at q2 (multiply by the stored bits per value). These are
arithmetic from the geometry, not measurements; `tests/gpu_kv_int8v_footprint.rs` pins the
per-position figures.

## 4. Speculative decoding / MTP

**Industry.** Leviathan, Kalman and Matias (arXiv 2211.17192): verify a draft against the
target and keep the longest accepted prefix. llama.cpp implements draft-model and MTP
speculation.

**What it is in the corpus.**

| statement | file:line | grade |
|---|---|---|
| `spec_round_eq_greedy` (one verified round = the greedy run) | `proof/corpus/Nous/Model/SpeculativeRollback.lean:180` | `proved`; `#audit` at `Remaining.lean:1152` |
| `spec_decode_eq_greedy` (accepted drafts = the greedy tokens) | `SpeculativeRollback.lean:246` | `proved`; `#audit` at `Remaining.lean:1153` |
| `specStep_eq_target` (stochastic acceptance reproduces the target law) | `proof/corpus/Nous/Model/SpeculativeAccept.lean:110` | `proved`; `#audit` at `Remaining.lean:649` |

**Extraction root.** `word_engine_generate_speculative` (`proof/regen.sh:927`).

**Open.** The theorem is over an abstract `f : S → T → S × T`; nothing binds it to the
extracted body's state, so the root has no refinement theorem.

## 5. Continuous batching

**Industry.** vLLM schedules at iteration granularity, admitting and retiring requests
between decode steps; SGLang does the same over its radix cache; llama.cpp serves several
slots with `--parallel`.

**What it is in the corpus.** A schedule of the one abstract fold; the instruction set
does not grow to name the schedule.

| statement | file:line | grade |
|---|---|---|
| `Apeiron.Machine.foldl_chunks` : `(chunks.map (fun c => c.foldl f e)).foldl f e = chunks.flatten.foldl f e` | `proof/canonical/Apeiron/Machine/Encoding.lean:151` | `proved` (file header `@grade proved`) |
| `foldl_from_acc` (the merge step) | `Encoding.lean:119` | `proved` |
| `Serve/Engine/Step.lean` (the serving step's refinement) | `proof/corpus/Serve/Engine/Step.lean` | partial; see the file's header |

**Extraction roots.** `word_schedule_is_complete` (`proof/regen.sh:479`),
`word_kv_append`, `word_attn_head`.

**Open.** No theorem about a scheduler: admission, eviction and fairness are outside the
fold statement.

## Measured on the 3060 box

Box `nervous-system-twn` (`ctown-admin@10.0.63.10`), source synced from
`factory/item672-patterns/`, private target `.target/` (deleted at the end).

| row | command | result |
|---|---|---|
| prefix cache, all tests | `cargo test --release --locked --lib engine::prefix` | **11 passed, 0 failed**, 922 filtered out, 1.98 s; `warm_prefill_equals_cold_prefill_bit_for_bit` among them |
| KV bytes per position | `cargo test --release --locked --test gpu_kv_int8v_footprint -- --nocapture` | **3 passed, 0 failed**; at nkv 2, hd 256, 10 attention layers: f16 V 15,440 B/position, int8 V **10,400 B/position** (67.3 %); dense int8 at tmax 4096 = 4,259,840 B per layer |

### The serving row, revision `7872a310`

`GpuDecode` (Vulkan, Q4 carrier) on the local Qwen2.5-1B Q4_K_M fixture (462.96 MiB,
630.17 M parameters) against `llama-bench` CUDA on the same file and card. Three runs
each, greedy, shared RTX 3060 (8 GB).

| arm | tg128 tok/s | pp512 tok/s |
|---|---|---|
| apeiron `GpuDecode` | **346.55** (349.51 / 347.87 / 342.29) | **10,591.75** (4,325.20 / 7,324.35 / 20,125.71) |
| apeiron `GpuDecode`, first run | 354.89 (352.77 / 357.19 / 354.70) | 22,489.06 (21,732.21 / 23,223.75 / 22,511.23) |
| llama.cpp CUDA | 340.66 ± 6.12 | 17,402.65 ± 1,501.80 |
| llama.cpp CPU (8 threads) | not completed (800 s bound) | 23.70 ± 0.94 |
| 32k bounded state | pp 32,768 tokens in 4.204 s = **7,794.52 tok/s** | |

Read: tg128 is at parity (1.017x on the 7872a310 run, 1.042x on the earlier one).
pp512 is not decided: the two apeiron runs span 0.61x to 1.29x of llama.cpp because the
box is shared (load average 41-69, 31 users during the runs). The 32k row is one run.
The same harness also measured a correctness gap, not a speed one: at Q4 the GPU first
token agreed with the CPU exact token on 2 of 5 prompts (2 admitted by the tie contract);
`test_gpu_decode_step_q4` fails. The speed row makes no correctness claim.

Environment readings, 2026-12-19T02:32Z: RTX 3060 5,231 of 8,192 MiB used, 0 % utilisation
(another tenant's resident memory); 8 CPUs, load average 41.31; 36,727 MB free on `/`.
At 03:0xZ the two live programme lanes held 670 MiB (item 649) and 4,734 MiB (item 664),
and a 7B run of item 665 held the card at 13 MiB free for a while.

## magnitude and strata, identified before any comparison

Each is the repository below, read from the GitHub API on the 3060 box on 2026-12-19; the
pip packages of the same names are unrelated and are named so they are not confused.

| name | repository | what it is | not |
|---|---|---|---|
| magnitude | `magnitudedev/magnitude` | "Open source inference engine that spreads models across your GPU, RAM, and SSD so they run on everyday Macs and PCs. Works on Apple Silicon, NVIDIA, AMD, Intel, or just a CPU." Rust, Apache-2.0, 22,390 stars. The tiering planner in `magnitude-local-llm/magnitude` (TypeScript, MIT) splits IQ2/Q2_0, IQ3_S, NVFP4 and Q4_K_M weights across VRAM, RAM and NVMe. | the pip `magnitude` 1.1.2 (a units library by Juan Reyero) |
| strata | `Niko1221/Strata` | "Big AI models on any consumer hardware" inference engine, C++, MIT, 65,957 stars; ships quantized model packs (Q2_0, IQ2_XS, IQ3_XXS, ...) and supports Intel, AMD, Nvidia and Apple. | the pip `strata` 26.0.0 (a configuration framework by Mahmoud Hashemi) |

Neither is installed on the 3060 box (`command -v magnitude strata` empty, no
`~/magnitude*` or `~/strata*`). The 3090 Ti host is not reachable until item 670 lands.

## Blocked, with the cause and the one-line fix

The serving comparison (apeiron `engine_profile` / `GpuDecode` against `llama-bench` on
the local 0.5B Q8_0 GGUF) is refused by the harness owner floor R-M: the GGUF path is not
in `telos-harness/policy/pools.toml`, and an unlisted model is refused. The refusal prints
the fix, which is the owner's edit, not mine:

```toml
[[model]]
id = "<the gguf path>"
state = "allowed"
```

No number is reported for that row: the command did not run. The GPU row is additionally
gated by the two live programme lanes holding the card (item 649, 670 MiB; item 664,
4,734 MiB at 2026-12-19T02:24Z) and by the per-binary lease. The same floor refuses every
vLLM/SGLang invocation, which also takes a model operand.

vLLM and SGLang are **not installed**: `/` had 11,023 MB free when I started the venv
install (99 % used), so a torch-plus-vLLM-plus-SGLang install would breach the 8,000 MB
floor. I killed the install and removed the 14 MB partial venv. On the 8 GB card they could
only serve the 0.5B/1.5B models in any case.

Lean on the box: `~/.elan/toolchains` carries `leanprover--lean4---v4.31.0`, the pinned
version, but no corpus `.lake` (Mathlib) exists in this worktree, so a corpus check needs a
full Mathlib build first.

## What this table does not establish

- Nothing here is a measured performance comparison of the serving paths.
- The "nous" serving path is the in-tree `src/engine` and `src/gpu` chain; the reader
  should read `nous` as that chain, not as a separate product with its own `serve` tree.
- magnitude and strata are not on the box, so no row compares against them.
