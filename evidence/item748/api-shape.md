# Item 748 - the API shape of the chunk affine monoid

Where-measured: the shapes and constants below are the source's own (nous/src/gpu/nn/delta_chunk.rs,
nous/src/engine/mixer.rs), tagged [projection]; the one measured row (chunk 128 refused by the host)
is from this seat's 3060 rows run, evidence/item748/receipt.md.

## The three device modules

All words `i64` Q32.32 unless noted; each module is emitted by a Rust function
(`delta_chunk_bytes`, `delta_chunk_compose_bytes`, `delta_chunk_apply_bytes`).

1. `delta_chunk_module(dk, dv, chunk)`: the whole chunk in ONE dispatch (the entry decode at the
   chunk precision, the cumulative decays, the forward substitution `u`, the readouts, the composed
   exit state) [projection]. One workgroup a head, local size `dv`; dispatch groups `(1, heads)`;
   `gid.x` = value column `j`, `gid.y` = head [projection]. 12 storage bindings [projection]:
   0 `s` (`dk*dv` a head; entry state in, exit state written in place);
   1 `c` (ONE word a head; the deferred-decay carrier, READ ONLY - the kernel never writes it);
   2 `q` (`chunk*dk` a head); 3 `k` (`chunk*dk`); 4 `v` (`chunk*dv`);
   5 `dec` (`chunk` a head; the chain's `exp(g)`); 6 `bet` (`chunk` a head);
   7 `out` (`chunk*dv` a head, written: the readout rows); 8 `u` (`chunk*dv` scratch);
   9 `nr` (`u32`, ONE word: the rows `n` this chunk, `n <= chunk` for a tail);
   10 `status` (`u32`, ONE WORD PER HEAD: the host zeroes it; a lane sets 1 where the host form
   returns `StepError::Overflow`, and `s` is left untouched on a refusal - the exit words go
   through the `s0` scratch and are copied to `s` only when every lane reports 0; `out` is
   undefined on a refusal, as the host returns no readout); 11 `s0` (`dk*dv` scratch, the entry
   decoded at the chunk precision, clobbered with the exit words).
2. `delta_chunk_compose_module(dk, dv)`: groups `(1, heads)`, `dv` lanes [projection]; 6 bindings
   [projection]: 0 `A2.lin` (`dk^2`), 1 `A2.off` (`dk*dv`), 2 `A1.lin`, 3 `A1.off`, 4 `out.lin`
   (written), 5 `out.off` (written); `out = A2 o A1 = (A2A1, A2B1+B2)`.
3. `delta_chunk_apply_module(dk, dv)`: groups `(1, heads)`, `dv` lanes [projection]; 4 bindings
   [projection]: 0 `A.lin`, 1 `A.off`, 2 `s_in` (`dk*dv`), 3 `out` (`dk*dv`, written);
   `out = A.S + B`.

## The per-chunk call pattern

- **`c` is left to the caller.** After every `delta_chunk_module` dispatch the caller writes
  `c = 1<<32` (one word a head) [projection]. A lane writing it inside the dispatch races the other
  lanes' entry reads: no barrier orders storage-buffer writes across the workgroup's lanes, and it
  was observed [real 9b4490db3a8a] (the previous seat's finding, kept).
- **Direct route** (the chunk as the recurrence step): for each chunk of `n` rows, one dispatch
  with `s` = the running state and `nr = n`; then `c = 1<<32`; `s` is the next entry [projection].
  Between chunks the caller holds `s` (`dk*dv` a head), `c` (one word a head), the `u`/`s0` scratch
  and `out` [projection].
- **Scan route** (the monoid over chunks): pair -> compose -> apply [projection]. The pair `(A, B)`
  is the host's own definition, `dk+1` chunk runs on the basis entries (`delta_chunk_pair`)
  [projection]; `map = compose(this_chunk, map_running)` (the second chunk runs after the first);
  `S_out = apply(map, S_in)`. The caller holds the composed `ChunkAffine` (`A` `dk^2`, `B` `dk*dv`)
  plus the entry state [projection].
- **Refusal channel**: read `status` after the dispatch: 0 is the host's `Ok`, 1 its
  `StepError::Overflow` [projection].
- **Domain**: the module admits a chunk of 2..=1024 rows [projection]; the host form admits
  1..=64 (`CHUNK_MAX`) and delegates chunk 1 to `delta_head_step_ref` [projection]. The kernel
  REFUSES a dispatch with `nr < 2` (`status[h] = 1`, no state write): a 1-row tail is the
  per-token rule, run by the caller [projection]. A chain chunk width past 64 has no host oracle:
  at chunk 128 the host returns `BadConfig("affine chunk length")` [measured, this seat, the 3060
  rows run].

## Where it slots into the chain

Read-only from the item 709 tree (`serving/peregrine/src/serve/model/bonsai/gpu.rs`): the chunked
prefill dispatches `rule_rows` in its six-kernel row block with groups `(1, nv)`, a dynamic set
binding the recurrence state at offset `u64::MAX`, and `nr = n` [projection]. `delta_chunk_module`
has the same dispatch shape (`groups (1, heads)`) and more bindings, so it replaces that rule
dispatch; the caller must chart the chain's f32 tail state and rows to Q32.32 `i64` (the chain's
recurrence state is an f32 buffer) and own the per-head `c` buffer [projection]. The chain's `Chunk`
struct would hold `s`, `c` and, for the scan route, the composed pair [projection].

**The chain wiring is NOT RUN**: the chain (item 709 / PR 115) is the 523 line on omniguous, not
this tree's to wire.

## The host library functions on the CPU path (`nous::engine`)

`delta_head_step_ref` (the per-token rule), `delta_head_chunk` (the chunk; returns the readout,
updates `s` and `c`), `delta_chunk_pair` (returns `(ChunkAffine, zero-entry readouts)`),
`delta_chunk_compose`, `delta_chunk_apply`, `delta_chunk_decays`, `ChunkAffine`
(identity/linear/offset), `CHUNK_MAX`, `STATE_BOUND` [projection].
