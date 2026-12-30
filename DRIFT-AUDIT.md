# DRIFT AUDIT — tier lane `twn-lloyd/feat-ssd-moe-cold` against upstream

Owner-directed, read-only. The lane was read in the lungfish worktree; no file there was
modified; nothing was pushed. Grades follow AGENTS.md. Every "measured" row cites its artifact.

## 1. Sources read

| source | head | how |
|---|---|---|
| webfold-ai/apeiron `main` | `85f0c38` | fetched into this worktree (depth 4000 for the lane's base) |
| webfold-ai/omnigenous `main` | `3fa594d` | shallow fetch (depth 120) |
| webfold-ai/webfold-research `main` | `ff499bc` | shallow fetch (depth 120) |
| webfold-ai/telos `main` | `e72e423` | shallow fetch (depth 120) |
| the lane | `57b87d4` | lungfish worktree, read-only; remote branch read via ls-remote and the GitHub API |
| lane docs | `docs/design/moe-ssd-tier.md` (458 lines), `docs/design/unit-economics.md` | read whole |

## 2. (a) The progression upstream defines now

### apeiron `main` (`85f0c38`) — kernel substrate, proof-gated

- The fork is where omnigenous's kernels are written and proved; omnigenous consumes them
  through public facades (README).
- On main: the planner (`choose_format`, `plan_tiers`, `tally_routes`, #46), Lloyd codebook,
  DeltaNet chunk pair + scan laws (#55), relational links (#45), the file-backed-KV `smaps`
  fix (#53), opt-in tiled attention (#54), gate honesty (#56), CRT complex GEMM over Z[i]
  (#59), integer-MoE zero-weight skip and softmax-floor mass (item 303, #63), the cross-layer
  KV channel pool and PHOTON chunk-scan geometry (item 328, #67), the MSA design note (item
  358, #68/#72), wasm gating (item 341, #69/#70), the regenerated `ApeironWord.lean` at
  `effed014` (#71).
- The tier is registered, off main: README and `docs/STATE.md` list "SSD cold tier for experts
  and KV over iotaDB blobs: `SsdStore`, `ExpertTier`, `SsdKvTier`, `moe_ffn_fixed_tiered` …
  behind the `iotadb` feature, on `peewee/main-primitives` (merged there as #49, not on
  `main`)" with the desktop receipt linked from the lane branch (`9851827`).
- iotadb is gone from apeiron: PR #26 `iotadb-purge-apeiron`; main's `Cargo.toml` and book
  have no iotadb reference.
- Proof discipline: two-pass extraction, `proof/regen.sh --check`, the corpus ported onto the
  regenerated extraction (#64, 166/166), `AxiomAudit.lean` read at the new content.

### omnigenous `main` (`3fa594d`) — tiered MoE serving lives here

- `serving/peregrine`: expert cache `serve/model/expert_cache.rs` (+`expert_cache_sim.rs`),
  `tiers.rs::TierCache`, `tiers_gguf.rs`, `tier.rs` (the cold-hc KV stream:
  `kv_write → cold_seal_range → SERVEFOLD_COLD_DISK`), `kvpool.rs`, `vram_pool.rs`.
- Route line: #42 route trace logger + cache simulator + layer-ahead predictor + queue probe;
  #43 the layer-ahead expert predictor in the decode path (`SERVEFOLD_ROUTE_HEADS`);
  `tools/route-sim/{sim.py,predict.py,REAL-TRACE.md}` with REAL-TRACE chat, long-context and
  code arms and cross-trace `--fit-traces/--score-trace`.
- Serving merges: #57 `peewee/vram-pool → peewee/gpu-fold-2` (47 commits); #60
  `peewee/main-all` brings the four serving slices from `peewee/serve-all` (`lazy-tier`,
  `gpu-seams`, `seam-floor` with the seam-prefetch receipt `007a928b`, `delta-parallel`,
  `shared-batch`, `gpu-only`); #69 tiered fold-profile capture + tiered eval passes + the
  read-slice clamp (`ab5f238`) + Qwen4-35B-A3B tiered-sweep receipts (`TIER_CAP=16`,
  `056b4ba`).
- REAP is merged server-side: one-pass multi-fold REAP + serving profile, exact law, audits
  (item 298), fed by `tally_routes → choose_format → plan_tiers`.
- Platform line: pipelines as data, every step an experiment record (item 376, #71); the
  input_key/output_key operator contract and the four-verb taxonomy (#74).
- The serving KV is already a tiered stream (omnigenous #41, `peewee/cold-hc` `ef2cfdfb`) —
  the lane's own design note concedes this ("NOT this module").

### webfold-research (`ff499bc`) — the basis papers are judged against

- `docs/moe-ssd-survey/INVENTORY.md` (item 305): 64-row corpus; the anchor map A1–A8 (A1
  `apeiron:src/gpu/nn/moe.rs`, A2 `apeiron:src/gpu/decode/model.rs` — fused decode admits no
  routed experts, A3 `apeiron:src/engine/ops/planner.rs`, A4 `apeiron:src/engine/attn/kvplane.rs`,
  A5 peregrine `expert_cache.rs` + `TierCache` + `vram_pool`, A6 peregrine
  `serve/model/moe.rs` + `SERVEFOLD_ROUTE_TRACE_FILE`, A7 `tools/route-sim`, A8 items
  194/303/298/299); a top-10 adoption shortlist feeding item 194's tiered-serving design;
  "papers our existing work already covers" — MoE-Infinity is fully covered in shape by
  `expert_cache.rs` + `route-sim`.
- `docs/PROCESS-WF-RD-001.md`: gate ladder G0–G5; one claim record (`paper/CLAIMS.yaml`,
  SYS-002); G2 = every claim names what would contradict it; G3 = evidence supports a bounded
  conclusion; §5 adds `recheck_triggers` and `approved_wording` to claim rows.
- `docs/moe-platform-batch3.md` (items 373–376): ALREADY-OURS / PRIMITIVE-NO-PRODUCT-SURFACE /
  GAP verdicts, each with org file anchors.
- `docs/STATE-OF-EVIDENCE.md` has no tier, prerouter or predictor row; `CLAIMS.yaml` has no
  SSD-tier or predictor row (its MoE rows are MLPerf GPT-OSS, webtrainer fold, peregrine-ng
  FoldDecider, MoE healing — none from this lane).

### telos (`e72e423`) — programme authority and the governance vocabulary

- `docs/DIRECTION.md`: "programme authority. Where any other document disagrees with this
  one, this one wins." One agent harness, one dispatch seam, a receipt for every decision,
  RRSI discipline; "a claim that cannot fail a gate MUST be labelled a note, not a contract".
- `docs/ROADMAP.md`: wave/task briefs, closure records, a falsifiable control per acceptance
  criterion. `docs/SEAM-MAP.md`: twelve seam ids; a proof-register row naming an undefined
  seam is refused by name.
- iotadb and apeiron are consumed from telos as dependencies; iotadb moved to semver-tag
  consumption. telos docs do not mention the MoE tier line — the gap here is vocabulary and
  discipline, not content.

One line: kernels proved in apeiron → tiered Qwen4-35B-A3B serving assembled and measured in
peregrine → the survey and claim-register process (WF-RD-001) decides what the MoE platform
adopts next → telos governs the agent loop that drives all of it.

## 3. (b) Where the lane diverged

### 3.1 Missed merges and unpushed work

- merge-base(lane, `origin/main`) = `9fc1208` (the glslc pin, #48's content); stable at fetch
  depth 4000. Main is 145 commits ahead; the lane is 73 commits ahead of that base.
- Merge commits on main the lane does not contain: #45, #46, #47, #50, #51, #52, #53, #54,
  #55, #56, #59, #61, #62, #63, #64, #67, #68, #71 (plus #58's fast-rows line, merged into
  `peewee/q5k-export`, which omnigenous pins).
- Only the lane's first slice was ever merged: PR #49 (head `117424c1`) landed on
  `peewee/main-primitives`, not on main. The remote branch `twn-lloyd/feat-ssd-moe-cold`
  still sits at `117424c1`. The local lungfish branch `57b87d4` carries 26 unpushed commits:
  the route-trace reader, the temporal arm, the ridge refits, the held-out and cross-trace
  receipts, the like-for-like matrix, the REAP analysis, the sweep grid and its
  heads-contract script. Everything after the PR is unreachable from any other checkout.
- Semantic collisions the rebase must absorb:
  - item 303 (#63) changes `moe_ffn_fixed`'s semantics — zero-weight experts skipped, floor
    mass applied. The tiered path's parity claim ("bit-identical to `moe_ffn_fixed`") and
    every throughput receipt are pinned to the old semantics.
  - item 328 (#67) adds `attn/pool.rs` and the KvPlane ports; the KV landscape the lane's
    `kv.rs` describes (`KvState`, `ColdStore`) has moved (`attn/kvplane.rs`,
    `step/cold_store.rs`).
  - the extraction was regenerated twice (`effed014` content, #71; corpus ports #64). The
    tier is feature-gated and calls proved bodies, so the extraction unit is untouched — but
    any proof-adjacent statement must be re-read at the new content.

### 3.2 Wrong or aging bases

- **iotadb.** apeiron purged iotadb (PR #26); iotadb is now a semver-tagged substrate consumed
  by telos and the research stack (`iotadb::experiment`, catalog, the statfold pairing). The
  lane re-introduces it as a rev-pinned optional git dep (`rev = 33ca3fa9…`) behind the
  `iotadb` feature. The rev pin ages against the org's semver-tag convention.
- **Two cache policies, two KV stories.** The research anchor map places expert caching at A5
  (peregrine `expert_cache.rs`/`TierCache`) and placement at A3 (`plan_tiers`). The lane
  builds a second cache policy (`ExpertTier` byte-budgeted LRU + prefetch worker) and a third
  KV path (`SsdKvTier` over iotadb blobs) beside `kvplane` (A4) and the cold-hc stream, with
  no reconciliation against either.
- **The sweep's TREE pin.** `bench/moe-tier/real-traces/sweep-run.sh` refuses to run unless
  the desktop checkout sits on trace-capture `33f83ceb`. That commit is on no pushed ref: not
  on omnigenous origin (GitHub returns 422 for the SHA) and absent from both local object
  stores. The sweep plan is coupled to a state that exists on one machine.

### 3.3 Superseded or duplicated approaches

| lane work | upstream already holds | drift |
|---|---|---|
| `ExpertTier` staging LRU + prefetch worker (the MoE-Infinity mapping) | A5: `expert_cache.rs` recency+frequency with half-life classes, `TierCache`, `vram_pool`; INVENTORY row 3: "fully covered in shape" | duplicate cache policy |
| `SsdKvTier` over iotadb blobs | the cold-hc KV stream (#41): seal-and-gather, position-major concurrent preads, bit-for-bit tier-on/off | the lane's note concedes serving KV is already tiered; `SsdKvTier` is a third KV story beside `kvplane` and cold-hc |
| ridge/temporal predictor heads + `examples/trace_hitrate.rs`, `ridge_fit_refit.rs` reading peregrine logs | `SERVEFOLD_ROUTE_HEADS` in the decode path (#43); `tools/route-sim/predict.py` with `--fit-traces/--score-trace` (#42, REAL-TRACE arms) | the lane re-implements the predictor harness as apeiron examples instead of adding arms to route-sim; its like-for-like logits rows already are PeeWee's route-sim cells |
| REAP gate-value analysis (`bench/moe-tier/reap-analysis/`) | item 298's one-pass multi-fold REAP + serving profile in peregrine, with the tiered capture (#69) | the serving REAP subsumes the analysis; the lane's gate values are inputs, not a parallel tool |
| staged-budget sweep + the per-layer miss rule | item 194's tiered-sweep receipts at `TIER_CAP=16` (#69) and the experiment-record format (item 376) | the lane's sweep is a TREE-pinned shell script outside the experiment-record convention |

### 3.4 What the research prescribes that the lane lacks

- The anchor map as basis. The lane's paper mapping cites four papers (MoE-Infinity,
  HybriMoE, AdaOffload, Edge0) against the kernel tier, not against A1–A8. Two of the four
  (HybriMoE arXiv:2504.05897, Edge0 arXiv:2609.18063) are not rows in the 64-row survey
  corpus; MoE-Infinity is row 3 with the verdict "already covered"; AdaOffload is row 65.
- The top-10 shortlist's levers are absent from the lane's plan: cache-conditional routing
  (shortlist #3, the direct miss-rate lever), energy-aware `plan_tiers` (#2 — prefetch hides
  latency, not read energy), block-granular KV over `kvplane` (#4), Director-style online
  migration (#6, the dynamic half of `plan_tiers`), Klotski I/O–compute overlap (#7).
- The claim register. None of the lane's measured results — the predictor matrix, the cache
  curve, the temporal-floor finding, the unit-economics parity, the indexer-keys wall — is a
  `CLAIMS.yaml` row, and `STATE-OF-EVIDENCE.md` has no tier row. SYS-002 wants one record of
  claims; G2/G3 want each number to name its contradicter and its artifact.

### 3.5 Terminology and concept drift

| lane term | upstream / research / telos term |
|---|---|
| prerouter (the trained head) | layer-ahead predictor (`SERVEFOLD_ROUTE_HEADS`); route predictor (A7) |
| staging cache; tier ladder | expert cache (`expert_cache.rs`); tier plan (`plan_tiers`); `TierCache` |
| `ROUTE_TRACE` reader | route trace (`SERVEFOLD_ROUTE_TRACE_FILE`, `tools/route-sim`) |
| cold tier (kernel) | tiered serving (item 194); cold-hc stream; lazy-tier |
| REAP analysis (kernel bench) | REAP fold-profile capture (item 298, serving-side) |
| sweep script with honest skips | experiment records (item 376): every step a record; telos ROADMAP's closure records with falsifiable controls |
| "model/anchor" labels in the notes | the same discipline as DIRECTION non-negotiable 4 — kept, but registered nowhere the gates read |

The lane's evidence grades match AGENTS.md. What is missing is registration in the artefacts
the rest of the org reads: `CLAIMS.yaml`, experiment records, closure records.

## 4. (c) Realignment plan

### Keep

| keep | why |
|---|---|
| `SsdStore`, `ExpertTier`, `moe_ffn_fixed_tiered`, the parity and sampled-state validation (`src/engine/tier/{ssd,experts,quant,validation}.rs`) | the only iotadb-backed expert cold store in the org; the per-token cold path for packs whose expert table exceeds VRAM; the bit-parity witness is the right contract |
| the measured receipts: miss-stream trace, route-sim cache curve, the per-layer miss rule, the temporal-floor finding (37.4 % vs 3.2 % adjacency), the like-for-like predictor matrix, the held-out discipline, the unit-economics parity and the indexer-keys wall | measured evidence the upstream line lacks; the matrix's honest cells (the logits head leads every measured out-of-sample cell) are the decision record for the predictor |
| the mixed-quant ladder and the composition contract (packed-face passthrough, fourteen ggml types) | aligns with native-ladder serving; no requantization |
| the notes' evidence grades and "what is not established" sections | matches AGENTS.md and DIRECTION non-negotiable 4 |

### Rework

| rework | to what |
|---|---|
| bring `origin/main` `85f0c38` forward into the lane; PR target main, `peewee/main-primitives` folded forward first | absorbs #45–#72; expects conflicts in `src/engine/mod.rs` (tier exports vs `pool.rs` and the KvPlane additions), the KV rename, `Cargo.lock` |
| re-verify tiered parity and every throughput receipt under item 303 semantics (#63) | `moe_ffn_fixed` now skips zero-weight experts and applies floor mass; no number may be re-cited until `moe_tier_bench` re-runs on the new semantics |
| predictor tooling: port the temporal arm and the hidden-state ridge head into `tools/route-sim/predict.py` as arms (or `SERVEFOLD_ROUTE_HEADS` head types); then delete the apeiron examples | one predictor harness, upstream home; the matrix becomes route-sim's decision record |
| KV: name cold-hc the serving KV tier in the design note; keep `SsdKvTier` as a kernel-side experiment or drop it; file indexer-keys tiering (the note's own 1M-context wall, ~10.2 GB resident) as the KV work item upstream | three KV stories collapse to `kvplane` (A4) + cold-hc + one open work item |
| REAP: drop the parallel analysis; feed the lane's gate values into the item 298 serving profile where they add a missing cell | REAP lives server-side |
| sweep: land the heads-contract version (preflight, arming proof, honest skips) and record each cell as an experiment record (item 376); re-record the trace capture on a pushed head | removes the single-machine pin; outputs enter the pipeline format |
| iotadb pin: rev → semver tag, matching the telos/research consumption pattern; keep the zero-default-deps property and its comment | org convention |
| docs: rewrite `moe-ssd-tier.md` against A1–A8 and the top-10 shortlist; mark MoE-Infinity as already covered (row 3) and HybriMoE/Edge0 as outside the survey corpus; refresh `unit-economics.md`'s pre-omnigenous framing to cite the current peregrine tiered receipts | the notes join the research basis instead of running a private one |
| vocabulary pass: prerouter → layer-ahead predictor (keep "prerouter" only for the trained head), staging cache → expert cache/tier plan, sweep receipts → experiment records | one term per concept (WF-RD-001 LANG-010) |

### Register

- Add `CLAIMS.yaml` rows and `STATE-OF-EVIDENCE.md` summary lines for: the temporal-floor
  finding, each measured matrix-cell family, the cache-curve near-optimality, the parity
  claim, the unit-economics parity and the indexer-keys wall — each naming its artifact and
  what would contradict it (G2). Move the artifacts to a pushed location first (Order step 1).
- Add a `docs/STATE.md` branch-table row for the lane's post-#49 work (what it holds, where
  its receipts live), so main's map resolves.

### Drop

| drop | reason |
|---|---|
| `examples/trace_hitrate.rs`, `ridge_fit_refit.rs` as apeiron examples | the predictor harness belongs to route-sim; apeiron examples reading peregrine logs cross the substrate line |
| the TREE pin on `33f83ceb` | the commit is on no pushed ref |
| the withdrawn "+4 for the hidden input" claim | withdrawn in-doc for comparing different splits; keep it withdrawn |
| the second cache policy if the serving lane owns caching | two policies cannot both be the tier plan; pick the home and keep one |

### Order

1. **Preserve.** Push the 26 unpushed commits (`117424c1..57b87d4`) to
   `twn-lloyd/feat-ssd-moe-cold` (owner action; this audit does not push). Until then the
   receipts and the matrix are unreachable from anywhere else.
2. **Rebase.** Merge `origin/main` `85f0c38` into the lane. Contributor gate:
   `cargo test --workspace --all-features --locked`, `cargo clippy --workspace
   --all-features --all-targets --locked -- -D warnings`, `cargo fmt --all -- --check`,
   `python3 tools/check-claims.py`, `python3 tools/book-check.py`.
3. **Re-verify.** Tiered parity and receipts under item 303 semantics; re-run
   `moe_tier_bench` before any number is re-cited.
4. **Re-home.** Predictor arms → `tools/route-sim`; REAP cells → the item 298 profile; sweep
   → experiment records; delete the apeiron-side duplicates.
5. **Rewrite docs.** `moe-ssd-tier.md` and `unit-economics.md` against A1–A8 and the
   shortlist; cold-hc named as the serving KV tier; indexer keys filed as the KV follow-up.
6. **Register.** `CLAIMS.yaml` + `STATE-OF-EVIDENCE.md` rows; `docs/STATE.md` branch row.
7. **Then** the open upstream items, in shortlist order where they overlap: cache-conditional
   routing, energy-aware `plan_tiers`, block KV, online migration — each taking the lane's
   measured tables as its baseline.

## 5. What this audit does not cover

- omnigenous, research and telos history beyond the shallow windows (depth 120).
- No build or test ran (read-only task); the item-303 collision is read from the merge
  commits, not executed.
- `33f83ceb`: unresolved on GitHub and in both local object stores; treated as desktop-only.
- PRs beyond apeiron #72 and omnigenous #75 unchecked.
