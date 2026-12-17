import Lake
open Lake DSL

package apeironWordBridge where
  leanOptions := #[
    { name := `autoImplicit, value := false },
    { name := `warningAsError, value := true }
  ]

-- The extraction/denotation package next door.
require apeironWordProof from ".."

-- The canonical mathematical corpus refined by this bridge, in-tree at `proof/canonical/`
-- (byte-identical to canonical revision `880aa57e47e782ed7a9d9ee1974cfc87360b446b`, `proof/`).
require «apeiron» from "../canonical"

-- Pin the same Mathlib revision as the corpus, last so this package's choice wins any transitive
-- resolution. The corpus is no longer on a 4.30.0-rc2-era Mathlib.
require mathlib from git "https://github.com/leanprover-community/mathlib4.git" @ "v4.31.0"

@[default_target]
lean_lib ApeironWordBridge where
  -- The `TableRefinement*`, `TableRefinement/*`, and `Joint.TableInstance*` modules prove the
  -- revision-bound fixed-shard layout. They remain on disk as historical evidence but are not
  -- roots of the executing growable bridge because the current extraction has no fixed-shard API.
  roots := #[`WordRefinement, `Native.HyperbolicBase, `Native.LocatorSpec,
    -- `Native.HashtrinityBasis` was committed in 637e093 on no build path (roots carries no
    -- `.submodules` glob). Registered with its 15 in-module `#audit` rows.
    `Native.HashtrinityBasis,
    `Security.InterpretationWitnesses,
    -- Added with the HashDOS verification lane. Two transcription hypotheses (the multiplier
    -- constant identity and the slot arithmetic) are now discharged against the generated
    -- `table.Region.home`; the input inversion, the power-of-two bound and the `descend` binding
    -- stay blocked (no `Table::descend` body exists in the extraction).
    `Security.HashDos,
    `Security.HashDosCapped,
    -- Phantom-gradient model (Litman's backward-pass exploit): rounded vs exact tape gradients.
    `Security.PhantomGradient,
    `Growable.Geometry, `Growable.Identity, `Growable.Scan,
    `Growable.ReadLoop, `Growable.LocateLoop, `Growable.ReadState, `Kepler.Certificate,
    `Growable.Search, `Growable.Read, `Growable.ReadComposition, `Growable.RelocationWF, `Growable.Classifier,
    `Growable.Relocation, `Growable.Refinement, `Growable.Resources, `Growable.Representation,
    `Growable.Rebuild,
    -- Added with the executed-body verification wave. `ApeironWordBridge` sets `roots` without
    -- `.submodules` globs, so an import of a root is built only when it is itself a root.
    -- `Growable.InsertRefine` was imported by `Growable.GaplessRead`/`Growable.BuildRefine`,
    -- neither reachable, so it was ungated.
    -- `Growable.BuildRefine` was on no build path (roots carries no `.submodules` glob, and its
    -- only importer, `Growable/GaplessRead.lean`, is unreachable). Registered + gated.
    -- `GaplessRead`/`HomeBound` were also on no build path: registered, so their headlines are
    -- checked by a scoped `lake build` rather than by an ad-hoc `lake lean`.
    `Growable.GaplessRead, `Growable.HomeBound,
    `Growable.InsertRefine, `Growable.Schedule, `Growable.BuildRefine, `Growable.CostModel,
    -- `Growable.Batched` was committed on no build path: `roots` carries no `.submodules` glob and
    -- nothing imported it, so its 6 `#print axioms` rows were never evaluated. Registered.
    `Growable.Batched,
    -- `Growable.FaceBound` was committed on no build path: `roots` carries no `.submodules` glob and
    -- nothing imported it, so its 6 `#audit` rows were never evaluated. Registered.
    `Growable.FaceBound,
    `Map.Rep, `Map.Read, `Map.Selected, `Map.PrefixMasks,
    -- The executed map face.
    `Map.ExecutedBase, `Map.ExecutedProbe, `Map.ExecutedOverflow, `Map.ExecutedRep,
    `Map.ExecutedRead, `Map.ExecutedReadTotal, `Map.ExecutedReadUncond, `Map.ExecutedSelected,
    `Map.ExecutedReadCoordTotal, `Map.ExecutedSelectedCoord, `Map.Executed,
    `Map.ExecutedOverflowAvlBase, `Map.ExecutedOverflowAvl, `Map.ExecutedOverflowChain, `Map.ExecutedOverflowDescend, `Map.ExecutedOverflowInsert,
    `Map.ExecutedInsertSide, `Map.ExecutedInsertSlot, `Map.ExecutedInsert, `Map.ExecutedResizeOrder, `Map.ExecutedResize,
    -- The executed build.
    `Map.ExecutedBuild,
    `Map.ExecutedBuildWitness, `Map.ExecutedInsertTotal,
    -- Totality of resize.
    `Map.ExecutedResizeTotal,
    -- Totality of
    -- `grow_for_one`, with the resize witness split out of `Map.ExecutedResizeTotal`.
    `Map.ExecutedGrowTotal,
    -- Stage 3, the executed
    -- insert is total.
    `Map.ExecutedInsertOk,
    -- Stage 3, the executed
    -- insert is total on a reserved key (the side-store path).
    `Map.ExecutedInsertSentOk,
    -- The `Stored<u64>`
    -- size carrier and its key-store totality lemmas.
    `Map.ExecutedInsertStored,
    -- The live-entry
    -- counter `Hlive` and the per-`place_capped` joint bound for the linear fold.
    `Map.ExecutedInsertLinear,
        `Count.Rep, `Count.Read, `Count.Helpers, `Count.FreqRep, `Count.OverflowOps, `Count.FreqAdd, `Count.FreqSideOv, `Count.FreqGrow, `Count.FreqInsert, `Count.Aggregate,
    -- `Flux.Discrete` is imported by the registered root `AxiomAudit` (`AxiomAudit.lean:3`) and
    -- `#audit`-ed by it (`:6`), but no `lean_lib` globbed it, so `lake build AxiomAudit` failed
    -- with `unknown module prefix 'Flux'` and that audit row was never evaluated. Registered.
    `Flux.Discrete,
    -- Exact-integer Gram fold refinement (`Learn/SyrkExact.lean`): the extracted `syrk_fold`
    -- against the canonical `Sanguine.TrainingCollapse.gram_stack`.
    `Learn.SyrkExact,
    -- E8 codebook refinement (`Learn/E8Code.lean`): the extracted `learn_port.e8` codeword
    -- and nearest-codeword bodies against integer specifications over `ℤ`.
    `Learn.E8Code,
    -- E8 `∪` O8 ICM step (`Learn/FitIcm.lean`): the block-cost argmin specification of
    -- `fit::icm::e8_icm_step` and its conditional link to the extracted body.
    `Learn.FitIcm,
    -- The block-floating limb-product error bound (`Learn/Limb.lean`): the `# Error bound` of
    -- `src/engine/kern/limb.rs` `gemm_q32` over one 32-word block, specialized to the `Down` peaks
    -- (`limb_q_error_down`, `limb_d_error_down`). The digit bounds of `split_digits` are model
    -- hypotheses there, not theorems.
    `Learn.Limb,
    -- The quantiser's word-error chain (`Learn/IcmError.lean`): the `mul_q` rounding, the
    -- `sub_q` residual recurrence, and the end-to-end margin at the derived residual error.
    `Learn.IcmError,
    -- The per-entry step count (`Learn/IcmCount.lean`): `N ≤ sweeps·blocks` from the move
    -- structure, and the Down margin at the structural maximum (1216).
    `Learn.IcmCount,
    -- The low-limb argmin certificate (`Learn/IcmCert.lean`): the `2·δ` clearance rule that keeps an
    -- `L < 5` limb argmin when the winner clears the runner-up in the two word executions
    -- (`argmin_certified`, `argmin_certified_words`), the `L`-to-5-limb dot gap
    -- (`dot_gap_two_limb`) and the block-cost composition (`argmin_certified_limbs`).
    `Learn.IcmCert,
    -- Reverse water-filling specification and Gaussian bridge (`Learn/WaterFill.lean`): the
    -- extracted `word_stats_basis_solve_water_fill` triple, the integer level/active-set/budget
    -- invariants, and the exact denotation onto `Perf.CostCorrespondence.waterfill_floor`.
    `Learn.WaterFill,
    -- The 1-bit quantiser spike verdicts (`Learn/QuantVerdicts.lean`): each measured clause of the IC,
    -- RT-1, QM, RT-2 and R2 receipts, R1's refutation of the exact word-cost correspondence at the O8
    -- rows, the sign-code nearest point, selection-vs-argmin, and the 27.318 G footprint
    -- (board row ).
    `Learn.QuantVerdicts,
    -- Transfer admission (`Learn/Admission.lean`): the Amdahl refusal of a lane whose terms, zeroed,
    -- miss the 0.5B transfer bar or the 600 s ceiling (board row ).
    `Learn.Admission,
    -- Rate-spike verdicts (`Learn/RateSpikes.lean`): the M1 plane walk's GO/PROMISING/footprint
    -- clauses against its receipt (board row ).
    `Learn.RateSpikes,
    -- NanoQuant port verdicts (`Learn/Quant/NanoQuant.lean`): budget, relH, KL and tune cost at l23 `down`
    -- (board row ).
    `Learn.Quant.NanoQuant,
    -- The `basis.log2`/`fixed_ln` real-value spec (`Learn/Log2.lean`): the certified `LN2_Q32` and
    -- `SQRT2_Q62` constant errors, the `ln_atanh_poly` coefficient rounding and truncation
    -- remainder, the normalization identity and the `|s| ≤ 1/3` range. The composition is named
    -- in the module, not yet closed.
    `Learn.Log2,
    -- Exact-integer `src/learn/grad/dense.rs` refinement (`Learn/Grad/DenseLinearSpec.lean` is the
    -- independent `ℤ`/`List ℤ` model; `Learn/Grad/DenseLinear.lean` refines the extracted
    -- `linear_fwd` / `linear_bwd_input` / `linear_bwd_weight` against it; `DenseLinearWitness`
    -- shows the admissible domain and every refusal arm are inhabited; `AxiomAudit` audits them).
    `Learn.Grad.DenseLinearSpec, `Learn.Grad.DenseLinear, `Learn.Grad.DenseLinearWitness,
    -- Extracted RoPE forward/backward refinement (`Learn/Grad/Rope.lean`): `learn_port.attn.rope_fwd`
    -- against `rotHeadsState`/`RopeTable.rotate_one`, and `learn_port.attn.rope_bwd`/`rope_elem_bwd`
    -- against the transpose kernel `ropeBwdPair` accumulated as `ropeBwdPrefix`.
    `Learn.Grad.Rope,
    -- Exact-integer head refinement (`Learn/Grad/Head.lean`): the extracted `learn_port.head`
    -- rounding, narrowing, sign and checked-arithmetic bodies against their `ℤ` specifications,
    -- and the `log_softmax_row` projection over the conditional `softmax_row`.
    `Learn.Grad.Head,
    -- The extracted `_loop` bodies of `learn_port.head` (`Learn/Grad/HeadLoop.lean`) against
    -- their `ℤ` prefix-sum/accumulator models, over `loop.spec_decr_nat`.
    `Learn.Grad.HeadLoop,
    -- W1b backward-pass refinements (`src/learn/grad/dense.rs`): the extracted `learn_port.dense`
    -- `RMSNorm`/`SwiGLU` forward and backward maps against the `ℤ` specification.
    `Learn.Grad.DenseNormSpec, `Learn.Grad.DenseNorm, `Learn.Grad.DenseNormBwd,
    -- The remaining extracted `_loop` bodies of `learn_port.head` (`Learn/Grad/HeadRows.lean`):
    -- the `W_head` backward, the TV gradient and the row/logits/softmax loops.
    `Learn.Grad.HeadRows,
    `Learn.Grad.HeadSoftmax,
    -- Extracted `solve_port.gemm` refinement (`Learn/Solve/GemmSpec.lean` is the `ℤ` model and the
    -- no-overflow arithmetic; `Gemm.lean` refines the bound scans and the refusal chain;
    -- `GemmWitness.lean` shows the accepted domain and each refusal arm are inhabited).
    `Learn.Solve.GemmSpec, `Learn.Solve.Gemm, `Learn.Solve.GemmWitness,
    -- Extracted `solve_port.syrk` (`wsyrk`, `hadamard_into`) refusal chain and bound scans against the
    -- `ℤ` model (`Learn/Solve/WsyrkSpec.lean`, `Wsyrk.lean`); `WsyrkWitness.lean` inhabits the domain and each refusal arm.
    `Learn.Solve.WsyrkSpec, `Learn.Solve.Wsyrk, `Learn.Solve.WsyrkWitness,
    -- The Q32.32 boundary conversion (`Numeric/Engine/Q32Glue.lean`): the extracted `fp.F32.to_q32`
    -- rounding law against `q32Ideal` and the two-pass reconstruction bound over the int8 grids.
    -- PR 80 committed the module on no build path: `ApeironWordBridge` lists roots without a
    -- glob, and `AxiomAudit.Remaining` neither imported nor audited it, so its 63 `#print
    -- axioms` rows were never evaluated by the gate. Imported and `#audit`-ed by
    -- `AxiomAudit.Remaining`; registered.
    `Numeric.Engine.Q32Glue,
    `AxiomAudit, `Joint.WordBridge,
    -- The Vulkan handoff contract (`Gpu/Handoff.lean`): the pure `src/gpu/runtime.rs` handoff
    -- (binding order, staged upload order, one submit, inter-dispatch barrier, scatter
    -- containment) and the four-field `VulkanContract` the driver supplies. Registered as a
    -- root because `ApeironWordBridge` has no `.submodules` glob.
    `Gpu.Handoff,
    `Iota.Audit.Empty,
    `Iota.Syntax, `Iota.Decode,
    `Iota.DecodeTest, `Iota.Word, `Iota.Machine, `Iota.MachineAudit,
    `Iota.Generated.Table, `Iota.Generated.TableDerivation,
    `Iota.Generated.TableSupport,
    `Iota.Source.Bytes, `Iota.Source.Audit.Bytes,
    `Iota.Source.Lexing, `Iota.Source.Audit.Lexing, `Iota.Source.Grammar,
    `Iota.Source.GrammarAudit,     `Iota.Arena.Bounded, `Iota.Arena.StateResult, `Iota.Arena.HandleAudit,
    `Iota.Address.Faces, `Iota.Address.FacesAudit,
    `Iota.Memo.Key, `Iota.Memo.KeyAudit,
    `Iota.Memo.Value, `Iota.Memo.ValueAudit,
    `Iota.Memo.Store, `Iota.Memo.StoreAudit, `Iota.Memo.Witness, `Iota.Memo.WitnessAudit,
    `Iota.Memo.Fold, `Iota.Memo.FoldAudit,
    `Iota.Source.Arena, `Iota.Source.ArenaAudit,
    `Iota.Source.Closure, `Iota.Source.ClosureAudit, `Iota.Source.ClosedBinding,
    `Iota.Source.ClosedBindingAudit,
    `Iota.Source.DecodeProof, `Iota.Source.DecodeProofAudit, `Iota.SourceAudit,
    `Iota.Source.Tokenizer.Utf8, `Iota.Source.Tokenizer.Utf8Audit,
    `Iota.Source.Tokenizer.Helpers, `Iota.Source.Tokenizer.Scan,
    `Iota.Source.Tokenizer.ScanAudit, `Iota.Source.Tokenizer.Tokenize,
    `Iota.Source.Tokenizer.TokenizeAudit,
    `Iota.Source.Parsing.Selection, `Iota.Source.Parsing.SelectionAudit,
    `Iota.Source.Parsing.Expression, `Iota.Source.Parsing.ExpressionAudit,
    `Iota.Source.Parsing.Statement, `Iota.Source.Parsing.StatementAudit,
    `Iota.Source.Parsing.Validation, `Iota.Source.Parsing.ValidationAudit,
    `Iota.Source.Parsing.Tokens, `Iota.Source.Parsing.TokensAudit,
    `Iota.Refinement.WordRing, `Iota.Refinement.WordRingAudit,
    `Iota.Refinement.WordCoreAudit, `Iota.Refinement.TableRepAudit,
    `Iota.Refinement.WordDenotation, `Iota.Refinement.WordDenotationAudit,
    `Iota.Refinement.Context, `Iota.Refinement.ContextAudit, `Iota.Table.TableRep,
    `Iota.Table.TableInit, `Iota.Table.TableWitness, `Iota.Table.TableProbe, `Iota.Table.TableRead,
    `Iota.Table.ReadWitness, `Iota.Table.TableWrite, `Iota.Table.TableAdmission,
    `Iota.Table.WriteWitness, `Iota.Table.TableTermination, `Iota.Table.TableResources,
    `Iota.Table.ResourceWitness,
    `Iota.Joint.SongTable, `Iota.Joint.SongTableControl,
    `Iota.Joint.AccumulatorProfile,
    `Iota.Generated.SourceWitness.Parsing.Table.Chunk01,
    `Iota.Generated.SourceWitness.Parsing.Table.Chunk02,
    `Iota.Generated.SourceWitness.Parsing.Table.Chunk03,
    `Iota.Generated.SourceWitness.Parsing.Table.Chunk04,
    `Iota.Generated.SourceWitness.Parsing.Table.Chunk05,
    `Iota.Generated.SourceWitness.Parsing.Table.Chunk06,
    `Iota.Generated.SourceWitness.Parsing.Table.Chunk07,
    `Iota.Generated.SourceWitness.Parsing.Table.Chunk08,
    `Iota.Generated.SourceWitness.Parsing.Table.Chunk09,
    `Iota.Generated.SourceWitness.Parsing.Cell.Chunk01,
    `Iota.Generated.SourceWitness.Parsing.Cell.Chunk02,
    `Iota.Generated.SourceWitness.Parsing.Cell.Chunk03,
    `Iota.Generated.SourceWitness.Parsing.Audit,
    `Iota.Generated.SourceWitness.Tokenizer.Cell.Chunk01,
    `Iota.Generated.SourceWitness.Tokenizer.Cell.Chunk02,
    `Iota.Generated.SourceWitness.Tokenizer.Table.Chunk01,
    `Iota.Generated.SourceWitness.Tokenizer.Table.Chunk02,
    `Iota.Generated.SourceWitness.Tokenizer.Table.Chunk03,
    `Iota.Generated.SourceWitness.Tokenizer.Std.Chunk01,
    `Iota.Generated.SourceWitness.Tokenizer.Std.Chunk02,
    `Iota.Generated.SourceWitness.Tokenizer.Std.Chunk03,
    `Iota.Generated.SourceWitness.Tokenizer.Std.Chunk04,
    `Iota.Generated.SourceWitness.Tokenizer.Std.Chunk05,
    `Iota.Generated.SourceWitness.Tokenizer.Std.Chunk06,
    `Iota.Generated.SourceWitness.Tokenizer.Std.Chunk07,
    `Iota.Generated.SourceWitness.Tokenizer.Std.Chunk08,
    `Iota.Generated.SourceWitness.Tokenizer.Std.Chunk09,
    `Iota.Generated.SourceWitness.Tokenizer.Std.Chunk10,
    `Iota.Generated.SourceWitness.Tokenizer.Std.Chunk11,
    `Iota.Generated.SourceWitness.Tokenizer.Audit,
    `Iota.Generated.SourceWitness.Decoder.ChunksA,
    `Iota.Generated.SourceWitness.Decoder.ChunksB,
    `Iota.Generated.SourceWitness.Decoder.Assembly,
    `Iota.Generated.SourceWitness.Decoder.Audit]

-- Stage-2 neural rebase: the vendored historical subtrees, byte-identical copies from
-- `sanguine/proof` (manifest `Substrate/vendor.sha256`, regeneration `tools/vendor-neural.sh (unpublished)`).
-- A separate default target owns module discovery for the vendored files; `ApeironWordBridge`
-- does not import them until the wave-1 audit registrations do.
@[default_target]
lean_lib SubstrateVendored where
  globs := #[.submodules `Substrate, .submodules `Closures]

-- AI-track re-anchor: native trichotomy-first surface and model
--. One library, module discovery
-- under Nous/; Core/ is ring-generic and Model/ is AI-specific.
lean_lib Nous where
  globs := #[.submodules `Nous]

-- Inference-parity numeric kernels: fixed-point Rust bodies and their real-valued refinements
--. Module discovery under Numeric/.
lean_lib Numeric where
  globs := #[.submodules `Numeric]

-- GPU/SPIR-V subset verification: mechanized fragment semantics, decoder soundness and the
-- checker/DP4A refinements. Module discovery under
-- Spirv/; roots are registered here by the lead before each task dispatches.
lean_lib Spirv where
  globs := #[.submodules `Spirv]

-- Refinement of the extracted serving kernels and blocks to plain-Lean references
-- (the design notes `SERVE-REFINE`). Module discovery under Serve/.
lean_lib Serve where
  globs := #[.submodules `Serve]

-- Performance theory: the resource carrier `Perf.Res`,
-- the roofline lower bound, the move theorem and the fusion results. Module discovery under Perf/.
lean_lib Perf where
  globs := #[.submodules `Perf]

-- Bounded authorization decision core: the canonical definition staged
-- here until the corpus migration, its laws, and (W2) the analysis layer over Apeiron.Decider.
lean_lib Policy where
  globs := #[.submodules `Policy]

-- FIPS-202 Keccak-f[1600] constants and the refinement chain over them. Module discovery under
-- Crypto/.
lean_lib Crypto where
  globs := #[.submodules `Crypto]

-- SHA-256/SHA-256d rooting onto the trichotomy.
-- Module discovery under Icarus/.
lean_lib Icarus where
  globs := #[.submodules `Icarus]
