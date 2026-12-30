# Executable invariants and their formal counterparts

This document maps the checks in this package to the statements in the proof
stack, and names the invariants that have no formal counterpart. It is the
reader's answer to "what does the semi-join verification actually establish?"

Two sides are mapped separately, because they establish different things.

| side | what it is | what it establishes |
|---|---|---|
| executable | `verification/semijoin/` — the driver, the differential tests, the bounded TLA+ specification and the terminal exploration | the production code's behaviour on the cases run |
| formal | `proof/corpus/Count/SemiJoin.lean` and `proof/join/Contract.lean` | mathematical statements about the three representations and about the two extracted scalar helpers |

`proof/corpus/Count/SemiJoin.lean` says so itself: "The semantic contract for
SemiJoinIndex. These are mathematical models. No theorem here assumes the Rust
builder or its allocation succeeds." A theorem in that file is a law of a
representation, not a refinement of the builder that chooses it.

## The mapped invariants

`E` is an executable check in this package. `F` is the formal counterpart.

| # | invariant | E | F | grade |
|---|---|---|---|---|
| E1 | the member predicate is exact: `contains(k)` holds exactly for the build keys | `differential::assert_index_matches_oracle` over eleven named shapes, `differential::the_fuzz_pass_is_reproducible` (2,000 rounds, fixed seed), the driver's `check` on every replayed line, the Hegel arm (2,000 cases) | `Apeiron.SemiJoin.run_mem` (the run), `Apeiron.SemiJoin.word_mem` and `Apeiron.SemiJoin.bitmap` (the bitmap), `Apeiron.SemiJoin.sparse` (the sparse map) | `proved` for the statements, `tested` for the Rust |
| E2 | the run's end is exclusive, and a probe below the start is rejected even when the subtraction wraps | `differential::the_run_representation_is_exact_at_the_u64_boundary`, `differential::a_build_that_would_wrap_is_not_taken_as_a_run`, the mutation `run-end-off-by-one` | `Apeiron.SemiJoin.run`; `NativeCheck.run_exact` over the extracted `join_kernel::in_run` | `proved` for the extracted scalar, `tested` for the builder's use of it |
| E3 | an interior hole of a build is never a member: the run's validation reads every offset | `differential::an_interior_hole_is_never_a_member` (four sizes), the mutation `endpoint-only-run` | `Apeiron.SemiJoin.run_mem` takes the per-offset check as a hypothesis; the TLA+ `Run` clause is the executable counterpart, and `negative.sh endpoint-only` shows the bounded specification rejects the endpoint-only rule | `tested` for the Rust, checked on the bounded specification for the clause |
| E4 | each matching probe counts once, whatever the build's multiplicity | `differential::a_duplicate_build_key_counts_once_in_the_index_and_by_multiplicity_in_the_map`, the driver's `check` (`count_matches` against the counted hits), the TLA+ `Count` predicate | `Apeiron.SemiJoin.count` | `proved` for the statement, `tested` for the Rust |
| E5 | the count map's counts are the build's multiplicities | the driver's `check`, `differential::the_count_map_reads_back_the_reserved_marker_keys`, the Hegel count arm (2,000 cases against a Python counter) | `Apeiron.SemiJoin.sparse`, `Count.FreqAdd.add_spec` (the extracted `add`), `Count.FreqInsert.insert_with_spec`, `Count.FreqAdd`'s `LineBody` (the count function the line represents) | `proved` for the extracted bodies, `tested` for the multiplicity law |
| E6 | a probe beyond the bitmap's word count is rejected before the word is read | `differential::the_bitmap_representation_is_exact_across_word_boundaries` (probes outside the span), the mutation `bitmap-word-bound` | `Apeiron.SemiJoin.bitmap`, `Apeiron.SemiJoin.packed` | `proved` for the statements, `tested` for the Rust |
| E7 | the bitmap's bit position is the offset inside the word | the bitmap tests above, the mutation `bitmap-bit-shift` | `Apeiron.SemiJoin.word`, `Apeiron.SemiJoin.word_mem`; `NativeCheck.word_exact` over the extracted `join_kernel::word_index` | `proved` for the extracted scalar, `tested` for the Rust |
| E8 | the order of the build does not change the member set or the hit count | `differential::membership_does_not_depend_on_the_build_order` | `Apeiron.SemiJoin.word` ("independent of traversal order and duplicate writes"), `Apeiron.SemiJoin.sparse` | `proved` for the statements, `tested` for the Rust |
| E9 | the count map's reserved markers (`u64::MAX`, `u64::MAX - 1`) are held out of band and stay exact | `differential::the_count_map_reads_back_the_reserved_marker_keys` | `Count.FreqSideOv.find_spec`, `Count.FreqAdd`'s `SideRep` and `LineBody` (the side store holds only reserved frequencies) | `proved` for the lookup, `tested` for the counts |
| E10 | the map grows at a load of at most 7/8, and the index's reservation changes no membership | `differential::a_misleading_prefix_changes_the_reservation_and_not_the_membership` | `Apeiron.SemiJoin.fits`, `Count.FreqGrow.place_capped_spec` | `proved` for the statements, `tested` for the Rust |
| E11 | the threaded read and the serial read of the same map agree | `differential::the_parallel_probe_read_agrees_with_the_serial_read` | none | `tested` |
| E12 | the driver's line protocol is deterministic across processes | `tests/replay.rs` over the committed `replay.tsv` | none | `tested` |
| E13 | the bounded TLA+ specification: the member predicate holds for every key at every sealed state, and the hit count holds at the end | `everystate -workers 1 SemiJoin.tla`, the three negative controls | the bounded specification is the executable counterpart of E1, E2, E4, E6, E7; it is not a proof | checked on the bounded specification |
| E14 | the terminal exploration never sees an inconsistent count or a failed check | `bombadil terminal test` over `terminal.ts`, the impossible-display control | none | `tested` |

Every theorem of `proof/corpus/Count/SemiJoin.lean` is registered in
`proof/corpus/AxiomAudit.lean` (`#audit Apeiron.SemiJoin.*`, eight rows), so the
corpus gate evaluates each of them. `NativeCheck.run_exact` and
`NativeCheck.word_exact` are not corpus theorems: they are the focused check
over the extracted bodies, run by `proof/join/check.sh`.

## The invariants with no formal counterpart

These are named, not hidden.

1. **The choice of representation.** `SemiJoinIndex::build` picks the run, the
   bitmap or the sparse map; the choice is not observable from outside the
   crate, and no theorem states it. The tests mirror the documented rule to
   choose their inputs (`differential::selection_of`), but they never assert the
   rule: they assert the behaviour that holds in every representation.
2. **Allocation failure.** There is no fallible allocation path in the index or
   in the map: a failed allocation aborts the process. No theorem and no test
   covers it, because there is no defined behaviour to cover.
3. **The count accumulator's overflow.** `FreqMap::add` adds `i64` counts with
   no overflow rule: a debug build panics and a release build wraps. No
   theorem and no test states the intended behaviour. The count map is exact
   only while the multiplicity fits in `i64`.
4. **The map's probe length and the overflow tree's shape.** The corpus proves
   the capped insertion (`Count.FreqGrow.place_capped_spec`) and the count
   representation, but no theorem bounds the probe work of a read, and no
   theorem states the fold's collision behaviour for chosen keys. The type
   documentation says the fold is public and the map is not flood-resistant;
   that is a documented property, not a proved one.
5. **The sparse reservation heuristic.** The index samples the first 1024 keys
   to size the map and caps the sample at 512 distinct keys. Nothing in the
   corpus mentions it; the test asserts that it changes no membership.
6. **The threaded read's interleaving.** The parallel read is a scheduling of
   the same read over disjoint slices; no theorem states the disjointness, and
   the test states the agreement of the two results instead.
7. **The bounded geometry against the production geometry.** The bounded
   specification uses a four-bit word and a modulus of 16; the production
   bitmap uses a 64-bit word and the whole `u64` range. The correspondence
   between the two geometries is an argument about the same rule read at two
   scales, not a theorem.
8. **The line protocol.** The driver's input format and the committed replay
   trace are a protocol, not a mathematical statement.

## What this package does not cover

- The extraction freshness of the committed Lean extraction and the corpus
  build: the maintainer gate, run by the formal lane
  (`proof/regen.sh --check`, `cd proof/corpus && lake build`).
- The `unsafe` internals of the map: the count map's lanes, the side store and
  the overflow tree are read through their extracted bodies, not through a
  model of their memory.
- rustc and LLVM code generation, the kernel ABI, Vulkan drivers and the GPU:
  this package is CPU-only and touches none of them.
- The consumers of the index: no downstream table or query path is exercised
  here.

## The evidence this package produces

Each command below is run on a named machine; the numbers are the observed
output, not a target.

| check | command | observed |
|---|---|---|
| differential and property tests | `cargo test --locked` in this directory, `PROPTEST_RNG_SEED=41073 PROPTEST_CASES=1024 HASHTRINITY_POOL_WIDTH=4` | 17 passed, 0 failed (four pre-existing, thirteen added) |
| the replay trace | `cargo test --locked --test replay` | the trace's 14 cases replay |
| Hegel, hit count | `python3 hegel_join.py <driver>` (hegeltest 0.6.3, seed 41073) | 2,000 calls |
| Hegel, count map | the same script, second arm (seed 41074) | 2,000 calls |
| bounded specification | `everystate -workers 1 SemiJoin.tla` (everystate 0.4.14) | 20,720 states generated, 11,396 distinct, depth 7, queue empty |
| negative controls | `sh negative.sh endpoint-only`, `run-first-only`, `bits-bound` | each reports a Membership violation |
| terminal exploration | `bombadil terminal test --time-limit 8s --exit-on-violation --specification terminal.ts -- <driver> --terminal` (bombadil 0.9.0) | no violation |
| mutation controls | `bash mutation.sh` | seven mutations of the production source, each turning the suite red; the unmutated copy green |

The mutation controls are the reason to believe the tests: a check that cannot
fail carries no weight. `mutation.sh` copies the tree, changes the production
source in the copy, and requires the suite to fail.
