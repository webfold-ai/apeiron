# apeiron

![apeiron](assets/social-card.png)
## This fork: Webfold's kernel substrate (state on 9 December 2026)

This fork is where the kernels of [omnigenous](https://github.com/webfold-ai/omnigenous), the training and inference stack, are written and proved: a Rust body is extracted with Charon and Aeneas to Lean 4, its laws are proved there, and omnigenous consumes it through public facades. The upstream README follows this section unchanged; its figures are upstream's. The map of branches, with the evidence for each row, is [docs/STATE.md](docs/STATE.md).

**Publishing.** Crates from this fork go to the organization's private registry, never crates.io: `apeiron` and `apeiron-derive` declare `publish = ["freighter"]`, where `freighter` is the registry name a developer or CI Cargo config defines (the registry's address and credential are not repository content). The release targets are in `.caretaker/release-targets.toml`; releases are planned and applied by caretaker at the release tag, not by a hand `cargo publish`.

**`main` at `3cf1ee4` carries the gate repair and the first kernels** (pull requests #51 to #56 were merged by yokoszn on 9 December 2026, 10:59 to 11:01 +1100; #57 was merged into `peewee/gate-honesty` after that and is not on `main`). From a clean clone on the build box ([receipt](bench-results/clean-clone-main-3cf1ee4.log), nightly-2026-04-14, offline): `cargo check --lib --locked` exits 0; `cargo test --lib --locked` gives 793 passed, 1 failed, 56 ignored, the failure being `coopmat_spirv_is_the_glsl`, the SPIR-V freshness test, which needs a `glslc` on `PATH` and this clone ran without one; `proof/audit-extraction.py` accepts the extraction of #52 (no sorry/admit, 0 unlisted axioms, 166 boundary items admitted); `cargo fmt --all -- --check` has exactly one diff left, at `src/engine/loader/nq.rs:218` ([#61](https://github.com/webfold-ai/apeiron/pull/61), draft).

| what | where | state | evidence |
|---|---|---|---|
| MoE tier planner: `choose_format` (laws C1 to C3), `plan_tiers` (P1 to P4), `tally_routes` (T1 to T3) | `src/engine/ops/planner.rs`, on `main` | tested, partly proved | 19 tests; `Planner.lean`, 24 theorems (C1, C2, T1, T2) on `main`; `PlannerTiers.lean`, 50 theorems (P1, P2, P3, T3) on `peewee/lean-proofs` |
| Lloyd codebook: `nearest_index`, `lloyd_step`, `sse`, `lloyd_fit`, `ternary_fit` (laws L1 to L7), integer Q32.32 | `src/learn/code/lloyd.rs`, on `main` | tested, partly proved | 8 tests; `LloydCodebook.lean`, 17 theorems (L1) on `main`; `LloydRounding.lean`, 25 theorems (L2 to L5, L7) on `peewee/lean-proofs` |
| chunked gated DeltaNet: `delta_head_chunk` against the per-step oracle `delta_head_step_ref`, both public at `apeiron::engine`; the chunk scan's exit-pair, composition and readout-correction primitives of #55 | `src/engine/mixer.rs`, on `main` | tested, the one-step law proved | 25 tests on the chunk, 45 in the module; `MixerChunk.lean`, 21 theorems, and `MixerChunkScan.lean`, 16 theorems, on `main` |
| Q5_K row kernel computed from the file's own bytes, and the public facade `apeiron::engine::chart_native` | `peewee/q5k-kernel` (`52e664c7`), `peewee/q5k-export` (`32ce0a5c`: the facade commit `c4632984` that omnigenous pins, plus the fast row kernels of `23b133b` since #58 merged into the branch on 9 December 2026); the fastrows follow-up is [#60](https://github.com/webfold-ai/apeiron/pull/60), draft, onto `peewee/q5k-export` | tested; omnigenous pins `c4632984` | |
| SSD cold tier for experts and KV over iotaDB blobs: `SsdStore`, `ExpertTier`, `SsdKvTier`, `moe_ffn_fixed_tiered` | `src/engine/tier`, behind the `iotadb` feature, on `peewee/main-primitives` (merged there as #49, not on `main`) | tested, measured | 19 tests; our run on a Ryzen 9 9950X3D desktop, [receipt](https://github.com/webfold-ai/apeiron/blob/twn-lloyd/feat-ssd-moe-cold/bench/moe-tier/moe_tier_bench.md): a synthetic checkpoint of 4 layers by 32 experts, experts static in RAM 81.23 tok/s, tiered to SSD 26.90 tok/s and 30.07 with the prerouter, logits asserted bit-identical. It is a micro-benchmark of the expert tier, not a model's generation speed; the prerouter is fitted on the synthetic fixture's routing traces |
| relational links on the hash table: CSR link store, anchor cut, time-window kernels | [#45](https://github.com/webfold-ai/apeiron/pull/45), on `main` | merged | |
| gate repairs: a pinned glslc with the 20 SPIR-V files regenerated, and `engine_tap` | on `main` with #46 | green on the build box with the pinned glslc | |

**How the proofs are made.** `proof/regen.sh` extracts the Rust bodies with Charon and Aeneas at pinned revisions. `proof/reproduce-ten-roots.sh` re-extracts the ten roots of #46 in 13 seconds and matches `proof/Wave1TenRoots.lean` byte for byte; `proof/reproduce-chunk-scan-roots.sh` does the same for the three DeltaNet roots of #55 against `proof/ChunkScanRoots.lean`. `lake build` in `proof/corpus` checks the theorems, and `AxiomAudit.lean` lists the axioms they use: the three standard ones and, in `MixerChunk.lean`, four standard-library boundary declarations of the generated module; no `sorry` (that read is of 8 December 2026, before #55 added `MixerChunkScan.lean`). All of this ran on one Linux build box with nightly-2026-04-14 and the pinned tools; it has not run on a hosted runner.

**Not done.** Law P4 of the planner, law L6 of the codebook, and the chunk laws for two steps or more. The two-pass regeneration of `proof/ApeironWord.lean` from `main`'s own source has not been run since #53 to #56 merged (no record of a run), and no corpus `lake build` of `main` at `3cf1ee4` is on record; the corpus port continues on the branch that extends `peewee/proof-gate-main` on the build box, unpushed. The fmt diff at `src/engine/loader/nq.rs:218` is on [#61](https://github.com/webfold-ai/apeiron/pull/61), draft, not on `main`. The fastrows follow-up of #58 is on [#60](https://github.com/webfold-ai/apeiron/pull/60), draft, onto `peewee/q5k-export`. The two later Lean modules are on `peewee/lean-proofs`, not on `main`. The SSD cold tier is on `peewee/main-primitives`, not on `main`.

**Engine runs on the build box, CPU, release, no llama.cpp** (tree `f85f16e` of #46): Qwen2.5-0.5B-Instruct Q8_0 through `examples/generate` gives decode 1.58 tok/s and prefill 7.86 tok/s; with `--kernel exact` the top 8 logits are within 3e-6 of a float64 reference built from the file's weights on Qwen3-0.6B. These are recorded in the description of #46; the logs are not in this repository.

---

# Upstream README: [sanguinehost/apeiron](https://github.com/sanguinehost/apeiron), unchanged

The text from here to the "Fork notice" is upstream's README as this fork received it. Its figures are upstream's recorded measurements, each linked to its receipt; they were not re-run for this fork.

A Rust library for the algebra `R[x]/(x² − σ)`, a growable hash table built on it, and an inference
engine for GGUF models that runs on the CPU and, through Vulkan, on the GPU. The algebra and the
word-level arithmetic are specified and checked in Lean 4.

- **`Cell<R>`**: a pair `(a, b)` over a ring `R`, with multiplication `(a₁a₂ + σb₁b₂, a₁b₂ + b₁a₂)`
  and norm form `a² − σb²`. `σ = −1, 0, 1` gives the elliptic, parabolic and hyperbolic faces.
- **`freq::Table`, `CoordMap`, `FreqMap`**: flat tables with a spill region. Lookup is a fixed number
  of probes; allocation failure and size overflow are refused and change nothing.
- **`engine`**: GGUF loading, Q32.32 fixed-point kernels, AVX2 with a portable fallback, and a
  `gpu` feature that loads Vulkan at run time.
- **`proof/`**: Lean 4 extraction of the Rust word bodies with Aeneas and Charon, and the
  refinement theorems that link them to the canonical definitions in `proof/canonical/`.

The default build has no dependencies; Linux adds `libc` for thread affinity. Rust 1.89 or later.

## Use

```sh
git clone https://github.com/webfold-ai/apeiron
cd apeiron
cargo build --lib
```

```rust
use apeiron::{Cell, Sigma};

let x = Cell::<i64>::of(3, 2);
let y = Cell::<i64>::of(1, 5);
let p = x.mul(Sigma::Hyperbolic, y);
assert_eq!((p.a, p.b), (3 + 2 * 5, 3 * 5 + 2 * 1));
```

```rust
use apeiron::freq::Table;

let mut counts = Table::<u64, i64>::new();
for word in [7u64, 9, 7, 7, 9, 4] {
    counts.insert_with(word, 1, |old, new| old + new);
}
assert_eq!(counts.get(&7), Some(&3));
assert_eq!(counts.len(), 3);
```

The [book](book/src/introduction.md) covers installation, the algebra, the tables, running a model
on the CPU and the GPU, and the verification. Build it with `mdbook build book`; its examples run
under `mdbook test book -L target/debug/deps`.

## Inference engine against llama.cpp

Current figures. `pp512` is 512 prompt tokens per second, `tg128` is 128 generated tokens per
second. Ratios are apeiron over llama.cpp. The commit is the apeiron revision the figure was
recorded at; the figures are copied from those recorded measurements, not re-run for this
release.

| metric | model / device | apeiron | llama.cpp | ratio | commit | receipt |
|---|---|---:|---:|---:|---|---|
| pp512 | Qwen2.5-0.5B Q4_K_M / RTX 5080 | 113,099 tok/s | 63,018.5 tok/s (CUDA) | **1.795×** | `5e476afb` | quotient of recorded medians |
| tg128 | Qwen2.5-0.5B Q4_K_M / RTX 5080 | 973.8 tok/s | 880.9 tok/s (CUDA) | **1.105×** | `ecd1fcf1` | quotient of recorded medians |
| pp512 | Qwen3.5-0.8B Q8_0 / i9-14900KF | 917.82 tok/s | 416.41 tok/s (CPU) | **2.24×** (2.14–2.25) | `64cd46dd` | [`1792648053-qwen08b-q8-cpu`](bench/cpu/1792648053-qwen08b-q8-cpu.md) |
| tg128 | Qwen3.5-0.8B Q8_0 / i9-14900KF | 92.13 tok/s | 51.42 tok/s (CPU) | **1.80×** (1.70–1.81) | `64cd46dd` | [`1792648053-qwen08b-q8-cpu`](bench/cpu/1792648053-qwen08b-q8-cpu.md) |
| pp512 | Qwen3.5-0.8B Q4_K_M / i9-14900KF | 658.10 tok/s | 632.67 tok/s (CPU) | 1.02× (1.00–1.10) | `5064c500` | [`1792653496-qwen08b-q4km-kqc-live`](bench/cpu/1792653496-qwen08b-q4km-kqc-live.md) |
| tg128 | Qwen3.5-0.8B Q4_K_M / i9-14900KF | 84.19 tok/s | 60.39 tok/s (CPU) | **1.39×** (1.33–1.40) | `5064c500` | [`1792653496-qwen08b-q4km-kqc-live`](bench/cpu/1792653496-qwen08b-q4km-kqc-live.md) |

- CPU rows: llama.cpp `60bc8866b` at its best of 16 and 32 threads, median of 5 paired rounds, range
  is the minimum to maximum round, every round passed the quiet-host gate (busy cores < 1).
- GPU rows: the CUDA comparator is `llama-bench -ngl 99`. The prefill comparator was measured on a
  contended host, and the ratios are quotients of recorded medians, not paired-round medians.
- The Q4_K_M prefill row is parity (1.02×); decode is ahead. First-token agreement has not been run
  on the Q4_K_M files.
- Q4_K_M receipts were recorded from a working tree with uncommitted paths; the receipt names the
  source sha256.

### Earlier CPU receipts

More models and prompt lengths, Q8_0, measured earlier at revision `644190d7771f` against llama.cpp
`0324696b8` at its best of 8, 16, 24 and 32 threads. `tg` here is 64 generated tokens. Every round
passed the quiet-host gate (busy cores < 0.05).

| weights | pp tokens | rounds | pp ratio | tg ratio | receipt |
|---|---:|---:|---|---|---|
| Qwen3.5-0.8B | 200 | 5 | 2.17 (2.11–2.28) | 1.76 (1.52–1.77) | [`1790795647-w6e-vs-llama-r3`](bench/cpu/1790795647-w6e-vs-llama-r3.md) |
| Qwen3.5-0.8B | 512 | 5 | 2.45 (2.30–2.79) | 1.68 (1.55–1.79) | [`1790798160-w7-q35r2-pp512`](bench/cpu/1790798160-w7-q35r2-pp512.md) |
| qwen05b | 200 | 5 | 1.57 (1.56–1.64) | 1.47 (1.35–1.54) | [`1790798706-w7-qwen05b-r2-pp200`](bench/cpu/1790798706-w7-qwen05b-r2-pp200.md) |
| qwen05b | 512 | 5 | 1.56 (1.37–1.58) | 1.55 (1.45–1.59) | [`1790797618-w7-qwen05b-pp512`](bench/cpu/1790797618-w7-qwen05b-pp512.md) |
| qwen15b | 200 | 5 | 1.77 (1.74–2.00) | 1.10 (1.08–1.14) | [`1790798386-w7-qwen15b-r5-pp200`](bench/cpu/1790798386-w7-qwen15b-r5-pp200.md) |
| qwen15b | 512 | 3 | 1.91 (1.89–1.96) | 1.19 (1.06–1.21) | [`1790797926-w7-qwen15b-pp512`](bench/cpu/1790797926-w7-qwen15b-pp512.md) |

All six were measured at revision `644190d7771f`, source sha256 `0218e7d911a3…`, with the default `f32`
carrier. Each receipt holds the model and prompt digests, the machine, the compiler and the
per-phase trace. Reproduce one with:

```sh
cargo run --release --locked --example engine_profile -- \
  --model <Qwen3.5-0.8B-Q8_0.gguf> --ids tests/fixtures/qwen35-prompt2.ids \
  --pp 200 --tg 64 --reps 5 \
  --llama <path/to/llama-bench> --llama-threads 8,16,24,32 --max-busy 0.05 --label repro --out <dir>
```

All rows are one machine (the i9-14900KF above); `measured` here means that host and no other. The
GGUF files are not distributed; each receipt names the model by sha256. Only the first row's prompt
(`tests/fixtures/qwen35-prompt2.ids`, sha256 `894a166a…`) is in the repository. The other five
name their prompt ids by sha256 in the receipt and are not reproducible from a clone.

Throughput is accepted only alongside agreement with the comparator on the same model (first
tokens and perplexity); the book's [Results](book/src/engine/results.md) chapter gives the protocol
and the GPU commands (`gpu_decode_bench`, `gpu_ppl`). The hash table comparison against
`hashbrown` is not in these tables: its ratios are not claimed here.

## Quantisation: the open gap

The goal is a 27B-class model in at most 4 GB of resident weights (about 1.18 bits per weight) that
stays within 10% of Q4_K_M: perplexity at most 1.15× and zero-shot task accuracy at least 0.90× of
Q4_K_M's, from the same run. That bar is not met yet.

| metric | model / setting | apeiron | Q4_K_M | ratio | bar |
|---|---|---:|---:|---:|---:|
| wikitext-2 perplexity | Qwen3-0.6B-Base, 1.18 b/w, 1024-step KD | 24.5751 | 13.7633 | 1.785× | 1.15× |
| mean 0-shot accuracy (boolq, piqa, hellaswag, winogrande, arc_easy, arc_challenge) | same | 0.4194 | 0.5556 | 0.755× | 0.90× |
| relative Hessian distortion, all 28 blocks (unreproduced, see below) | same, Fold E8 lattice codebook vs NanoQuant's sign-rank factorisation | 0.0149 | 0.0805 (NanoQuant) | 5.39× lower | n/a |

- NanoQuant as shipped, on the same model and harness: perplexity 24.3317 (1.768×), accuracy 0.4235
  (0.762×). At equal bits the port is 1.010× the reference's perplexity and 0.99× its accuracy, with
  5.39× lower layer distortion (unreproduced, below); both are short of the bar.
- The distortion row is a figure recorded on another machine. Its receipt, 112 per-linear fits
  (`q3-gram/l{0..27}.{down,o,up,gate}-nq-fold.i64`), is not in this repository, and the entry point
  it names, `learn_nanoquant::fold_fit_all`, is not in the source. The E8 codebook and its fit are
  here (`src/learn/code/e8.rs`, `src/learn/fold/fit/gptq_e8.rs`); the 0.0149 and 0.0805 are not
  re-derivable from a clone and carry no grade.
- Qwen3.8-27B (48 DeltaNet and 16 attention layers) runs end to end at 1.18 b/w with 3.753 GiB of
  resident weights, inside the 4 GB budget: prompt processing 586.4 tok/s and generation
  4.85–5.90 tok/s on an RTX 5080 with 38 layers offloaded plus CPU, prefix-cache hit 98.3%. It has
  no quality measurement yet.
- Figures are copied from the recorded measurements, not re-run for this release.

## What is proved, tested and open

| statement | grade | gate |
|---|---|---|
| `Cell<i64>` multiply and norm form refine the canonical ring operations for every `σ` and input | proved | `word_mul_denote`, `word_norm_denote` in `proof/corpus/WordRefinement.lean` |
| the Lean axiom cone of every headline is within `propext`, `Classical.choice`, `Quot.sound` | proved | `proof/corpus/AxiomAudit.lean`, run by `lake build` |
| `Cell`, the tables, the engine and the SPIR-V fragment checker behave as documented on their boundary cases | tested | `cargo test --workspace --all-features --locked` |
| the SPIR-V fragment header check | proved | `Spirv.checkFragment_header` |
| the HashDoS bound on the tables | tested | `cargo test --test hashdos --locked` |
| speed against llama.cpp | measured | `cargo run --release --locked --example engine_profile`, receipts in `bench/cpu/` |
| the executed `freq::Table` body refines the canonical `Apeiron.Table` | open | |
| the whole SPIR-V fragment checker | open | |

Two extraction facts bound the proofs: the Lean files are generated from the Rust source by Aeneas
and Charon at pinned revisions (`proof/README.md`), and `proof/regen.sh --check` fails if the
committed extraction differs from a fresh one; `cd proof/corpus && lake build` checks the theorems.

## What this does not claim

- **Cryptography is unaudited.** `aes`, `chacha`, `sha256` and `crypto` are tested against
  known-answer vectors only and are not side-channel resistant (`aes` indexes its S-box by secret
  bytes). Do not use them to protect real data.
- **`unsafe` is mostly unproved.** Count it with
  `rg -n '\bunsafe\b' src --glob '*.rs' | rg -v ':\s*(//|\*)' | wc -l`; `SAFETY:` comments are
  counted with `rg SAFETY src --glob '*.rs' | wc -l`. Only the `src/table` window model is under a proof.
- **The GPU path is single-tenant.** Vulkan buffers run without `robustBufferAccess` and workgroup
  memory is not cleared between dispatches.
- **No claim below the extraction.** rustc and LLVM code generation, the kernel ABI, Vulkan drivers
  and GPU hardware are outside the evidence.
- **`i64` is not the real trichotomy.** `Z/2⁶⁴` carries the structural half of the algebra
  (commutativity, associativity, multiplicative norm) and not the classification; the book's
  [scalars](book/src/theory/scalars.md) chapter states where it stops.
- **Callbacks.** The tables assume `Eq`, `Clone` and merge callbacks that are total and stable; a
  callback that allocates, panics or diverges is outside the statements.

## Fork notice

This repository is a fork of [sanguinehost/apeiron](https://github.com/sanguinehost/apeiron). Lucas "Paperboy" Rose-Winters wrote apeiron and keeps the original there. He stays credited in `Cargo.toml`, `NOTICE` and the git history. The code owner of this fork is [@yokoszn](https://github.com/yokoszn).

The licence is Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).

What differs from upstream (from the commit history; the two branches have diverged and upstream has also moved on):

- `src/map/` holds a public port of the hash-table crate "hashtrinity". It adds an opt-in seeded table, parallel table reads, `Monoid` for `f32` and `f64`, and `try_rand_bytes`.
- Crypto fixes: Ed25519 signatures with a non-canonical `S` (`S >= L`) are rejected, and several security fixes were ported in.
- `tregex` supports `(...)` groups and uses a linear-time matcher instead of a backtracking one.
- Clone, advisory and book links point at `webfold-ai/apeiron`, and the CI provenance gate is changed.

The text above this notice is upstream's README. The benchmark figures in it are upstream's recorded measurements, each linked to its receipt. They were not re-run for this fork.

## Security contact

See [SECURITY.md](SECURITY.md). Report privately through GitHub's private vulnerability reporting for this repository or by email to the address in that file.
