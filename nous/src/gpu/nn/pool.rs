//! simt_nn::pool — the device-side allocator for the compact KV pool `flash_partial` reads
//! under `compact`: it decides residency for the delta gather where the kept list already is
//! and emits the `(source, destination)` fill pairs `attn::pool`'s `pool_fill` executes.

use super::*;

/// **The device-side allocator** — residency for the delta gather, with the map never leaving the
/// card.
///
/// The kept list is produced by `theta_select` on device. Planning on the HOST would mean a
/// readback per layer per decode step, which is the sync cost coldkv measured and warned about, so
/// this decides residency where the list already is. `bedrock::serve::model::kvpool::KvPool` is the
/// same algorithm in Rust and is the readable reference for it (and is unit-tested against the
/// theorem); this is its device twin.
///
/// **One workgroup per kv-head**, so each owns its pool, slot map and fill list and no two
/// invocations touch the same word — which is what makes it correct without atomics, since the
/// builder has none.
///
/// It ran at LocalSize 1 first, and that was measured, not assumed: it cost 740.6 -> 360.9 tok/s
/// with host KV, because ONE lane walked `group x |kept|` entries per layer, 24 layers deep. Pass 1
/// is embarrassingly parallel (a probe and a stamp per entry), so it runs across the workgroup;
/// only the allocation is order-dependent, and with high carryover there are one or two misses to
/// place. So the serial region is a scan for the few entries pass 1 left unassigned, not the whole
/// list.
///
/// Equality is not in the instruction set here, and none is needed. Valid slots are `< P` and
/// absent is `0xFFFFFFFF`, so `P-1 < s` is exactly the miss test; stamps are `≤ step`, so
/// `lu < step` is exactly "not wanted by this step" — the one slot class eviction may never take
/// (`ColdTierDecode.victims_suffice_iff_pool_covers_shortlist`, whose `P ≥ |kept|` makes such a
/// slot always exist).
///
/// The active block `pos / blk` is unmapped before the kept list is read, at every dispatch and
/// whether or not the list carries it: its copy is partial by construction, and a block that
/// completes while unselected must not keep that copy for a later sealed hit.
///
/// Bindings: 0=kept 1=nkept 2=slot_of(u32, in/out) 3=block_at(in/out) 4=last_used(in/out)
/// 5=slot(out) 6=fills(out, pairs) 7=nfill(out, per kv-head) 8=params(`params[0]` = step).
/// Dispatch `(nkv, 1, 1)`.
pub fn pool_alloc_module(
    nh: u32,
    nkv: u32,
    nblocks: u32,
    maxblk: u32,
    pslots: u32,
    maxfill: u32,
    blk: u32,
) -> Vec<u32> {
    const EMPTY: u32 = 0xFFFF_FFFF;
    let group = nh / nkv.max(1);
    let mut k = Kb::new();
    let kept = k.ssbo_u(0);
    let nkept = k.ssbo_u(1);
    let slot_of = k.ssbo_u(2);
    let block_at = k.ssbo_u(3);
    let last_used = k.ssbo_u(4);
    let slot = k.ssbo_u(5);
    let fills = k.ssbo_u(6);
    let nfill = k.ssbo_u(7);
    let params = k.ssbo_u(8);
    const WG: u32 = 64;
    let gid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let kvh = k.udiv(gid, cwg);
    let lane = k.umod(gid, cwg);
    let c0 = k.cu(0);
    let c1 = k.cu(1);
    let c2 = k.cu(2);
    let cempty = k.cu(EMPTY);
    let cbig = k.cu(EMPTY);
    let cbigm1 = k.cu(EMPTY - 1);
    let cp = k.cu(pslots);
    let cpm1 = k.cu(pslots - 1);
    let cmb = k.cu(maxblk);
    let cnb = k.cu(nblocks);
    let cgroup = k.cu(group);
    let cmf = k.cu(maxfill);
    let cnkv = k.cu(nkv);
    // `params[0]` is the POSITION, which is monotone per token — the stamp this needs. +1
    // because `last_used` starts at 0 and `lu < step` is the not-wanted-this-step test, so a
    // step of 0 would find no evictable slot on the very first token.
    let pos0 = k.load_u(params, c0);
    let step = k.iadd(pos0, c1);
    // THE ACTIVE BLOCK IS NOT CACHEABLE, KEPT OR NOT. `delta_serve_is_exact` licenses reusing
    // bytes because a stored key is not a function of the step that reads it — true of a SEALED
    // block, false of the partial one holding the current token, which `fused_rope_kv` rewrites
    // every step. Cached once it would be served stale for the rest of the generation. This is the
    // same seam the CPU tier draws with `cold_seal_range` (spill AT SEAL); here the active block
    // is unmapped each step, so it re-fills. One block of traffic per step.
    let cblk = k.cu(blk);
    let active = k.udiv(pos0, cblk);
    let live = k.ult(kvh, cnkv);
    k.iff(live, |mut k| {
        let sob = k.imul(kvh, cmb); // this head's slot_of base
        let pb = k.imul(kvh, cp); // this head's pool base
        let fb = k.imul(kvh, cmf); // this head's fill-list base
        let nf = k.fvar_u();
        k.store_var(nf, c0);
        let hbase = k.imul(kvh, cgroup);
        // THE ACTIVE BLOCK FIRST, BEFORE THE KEPT LIST. The unsealed test in pass 1 reaches the
        // active block only through a KEPT entry, and a selection need not carry it: under the
        // serving chain's cut a pool that completes at this position (`pos+1` a multiple of `blk`)
        // has no tail entry, so the block that was last step's tail can be absent from the list on
        // the step it completes. Its copy then keeps the positions the previous fill wrote while
        // `slot_of` still maps it, and the first later step that selects it serves that partial
        // copy as a sealed hit (`tests/gpu_pool_alloc_active.rs`: red on the kept-only form, green
        // here). Clearing the active block here, whatever the list holds, closes the path: a
        // block's copy is either refreshed at its last active step (kept: a miss below, filled
        // after `fused_rope_kv` wrote the position) or unmapped before any step can read it sealed.
        // Both sides, as in pass 1; `active < maxblk` bounds `slot_of`, whose stride is `maxblk`
        // (the position is not bounded by it).
        let aidx = k.iadd(sob, active);
        let inpool = k.ult(active, cmb);
        k.iff(inpool, |mut k| {
            let s0a = k.load_u(slot_of, aidx);
            let hada = k.ult(s0a, cp);
            k.iff(hada, |mut k| {
                let bidx = k.iadd(pb, s0a);
                k.store_u(block_at, bidx, cempty);
                k
            });
            k.store_u(slot_of, aidx, cempty);
            k
        });
        // PASS 1 — stamp the HITS, and only then allocate. Single-pass is wrong and the device
        // check caught it at 402 slot mismatches: a miss early in the list would evict a slot a
        // LATER entry of the same step still wants, because that entry had not been stamped yet.
        // Stamping first is what makes `P >= |kept|` sufficient
        // (`ColdTierDecode.victims_suffice_iff_pool_covers_shortlist`) — after this loop every
        // slot backing this step's selection carries `step`, and nothing else does.
        k.loop_u(c0, cgroup, |mut k, hr| {
            let h = k.iadd(hbase, hr);
            let n = k.load_u(nkept, h);
            let krow = k.imul(h, cnb);
            k.loop_step(lane, n, cwg, |k, j| {
                let ki = k.iadd(krow, j);
                let b = k.load_u(kept, ki);
                let sidx = k.iadd(sob, b);
                // invalidate the unsealed block so pass 2 re-fetches it
                let sealed = k.ult(b, active);
                let inv = k.e(OP_SELECT, k.uint, &[sealed, c0, c1]);
                let unsealed = k.ult(c0, inv);
                k.iff(unsealed, |mut k| {
                    // ── CLEAR BOTH SIDES. `slot_of` and `block_at` are a BIJECTION ─────────────
                    // `slot_of[b] = s ⟺ block_at[s] = b` is the invariant `KvPool::plan` keeps for
                    // free, because there a block only ever leaves a slot by EVICTION and the
                    // victim's `block_at` is overwritten by the new tenant in the same breath. The
                    // active block is different: it is re-homed EVERY step, and clearing only
                    // `slot_of` left `block_at[old_slot]` still naming it — a trail of stale
                    // back-pointers all claiming the same block.
                    //
                    // The debris detonates in pass 2, not here. Its eviction clears
                    // `slot_of[block_at[victim]]` unconditionally; when the victim is one of these
                    // stale slots, `block_at` names a block that now legitimately lives elsewhere
                    // — possibly one mapped EARLIER IN THIS SAME STEP — and its fresh mapping is
                    // wiped. The `again` dedupe then re-reads EMPTY, re-allocates the same block,
                    // evicts another slot, and cascades until fills overrun `maxfill` (silently
                    // dropped: "a dropped fill is a wrong READ") or the no-evictable-slot fallback
                    // proceeds with `best` still at its initialiser 0, evicting a slot this step is
                    // using.
                    //
                    // MEASURED: compact was bit-identical to the non-compact reference for 67
                    // positions and diverged in one deterministic step at pos 68 (P=3) / pos 129
                    // (P=5) — both predicted exactly by a simulation of this algorithm, and both
                    // the measured worst position. The cascade needs ≥2 kept blocks and a trail to
                    // land in, which is why position 0 was always clean and why it read as
                    // "degrades as context grows": one wrong attention step perturbs the delta-net
                    // carry and the error persists.
                    //
                    // Idempotent across the group's duplicate entries and race-free: every racing
                    // lane writes the same EMPTY.
                    let s0pre = k.load_u(slot_of, sidx);
                    let had = k.ult(s0pre, cp);
                    k.iff(had, |mut k| {
                        let bidx = k.iadd(pb, s0pre);
                        k.store_u(block_at, bidx, cempty);
                        k
                    });
                    k.store_u(slot_of, sidx, cempty);
                    k
                });
                let s0 = k.load_u(slot_of, sidx);
                let hit = k.ult(s0, cp);
                k.iff(hit, |mut k| {
                    let lidx = k.iadd(pb, s0);
                    k.store_u(last_used, lidx, step);
                    k
                });
                // EMPTY here marks "still owed a slot" for pass 2 to find.
                k.store_u(slot, ki, s0);
            });
            k
        });
        // Every hit is stamped before any allocation runs — the invariant `P >= |kept|` rests on
        // (`victims_suffice_iff_pool_covers_shortlist`). The barrier is what makes that true
        // ACROSS lanes now that pass 1 is parallel.
        k.wg_barrier();
        // PASS 2 — place the misses, on one lane: allocation is order-dependent (each victim
        // choice changes the next), and with carryover this high there are one or two of them.
        let solo = k.ult(lane, c1);
        k.iff(solo, |mut k| {
            k.loop_u(c0, cgroup, |mut k, hr| {
                let h = k.iadd(hbase, hr);
                let n = k.load_u(nkept, h);
                let krow = k.imul(h, cnb);
                k.loop_u(c0, n, |mut k, j| {
                    let ki = k.iadd(krow, j);
                    let cur = k.load_u(slot, ki);
                    let miss = k.ult(cpm1, cur);
                    k.iff(miss, |mut k| {
                        let b = k.load_u(kept, ki);
                        let sidx = k.iadd(sob, b);
                        // A block can appear in two heads of the same group. The first miss fills it,
                        // so re-read before allocating or the same block takes two slots and is
                        // fetched twice.
                        let again = k.load_u(slot_of, sidx);
                        let still = k.ult(cpm1, again);
                        let sv = k.fvar_u();
                        k.store_var(sv, again);
                        k.iff(still, |mut k| {
                            // the least-recently-selected slot NOT stamped by this step
                            let best = k.fvar_u();
                            k.store_var(best, c0);
                            let bestv = k.fvar_u();
                            k.store_var(bestv, cbig);
                            k.loop_u(c0, cp, |mut k, t| {
                                let lidx = k.iadd(pb, t);
                                let lu = k.load_u(last_used, lidx);
                                let free_now = k.ult(lu, step);
                                k.iff(free_now, |mut k| {
                                    let bv = k.load_var_u(bestv);
                                    let better = k.ult(lu, bv);
                                    k.iff(better, |mut k| {
                                        k.store_var(bestv, lu);
                                        k.store_var(best, t);
                                        k
                                    });
                                    k
                                });
                                k
                            });
                            // NO EVICTABLE SLOT — every slot is already wanted by this step, i.e.
                            // P < |kept|. `victims_suffice_iff_pool_covers_shortlist` is an IFF, so
                            // this is not a tuning miss but the bound being violated, and the read
                            // that follows is WRONG. `KvPool::plan` asserts; a shader cannot, so it
                            // records instead: `nfill[nkv + kvh]` is this head's overflow count, and a
                            // nonzero one invalidates every number from the run.
                            let bv2 = k.load_var_u(bestv);
                            let none_free = k.ult(cbigm1, bv2);
                            k.iff(none_free, |mut k| {
                                let oi = k.iadd(cnkv, kvh);
                                let prev = k.load_u(nfill, oi);
                                let nx = k.iadd(prev, c1);
                                k.store_u(nfill, oi, nx);
                                k
                            });
                            let bs = k.load_var_u(best);
                            let bidx = k.iadd(pb, bs);
                            // evict what it held, so no block maps to a slot it no longer owns
                            let oldb = k.load_u(block_at, bidx);
                            let hasold = k.ult(oldb, cmb);
                            k.iff(hasold, |mut k| {
                                let oidx = k.iadd(sob, oldb);
                                k.store_u(slot_of, oidx, cempty);
                                k
                            });
                            k.store_u(block_at, bidx, b);
                            k.store_u(slot_of, sidx, bs);
                            // append the fill, bounded: an overrun corrupts a neighbour's list and a
                            // dropped fill is a wrong READ, so the cap is checked, not assumed.
                            let n0 = k.load_var_u(nf);
                            let room = k.ult(n0, cmf);
                            k.iff(room, |mut k| {
                                let e = k.iadd(fb, n0);
                                let e2 = k.imul(e, c2);
                                k.store_u(fills, e2, b);
                                let e2b = k.iadd(e2, c1);
                                k.store_u(fills, e2b, bs);
                                let n1 = k.iadd(n0, c1);
                                k.store_var(nf, n1);
                                k
                            });
                            k.store_var(sv, bs);
                            k
                        });
                        let sfin = k.load_var_u(sv);
                        let fidx = k.iadd(pb, sfin);
                        k.store_u(last_used, fidx, step);
                        k.store_u(slot, ki, sfin);
                        k
                    });
                    k
                });
                k
            });
            let nfv = k.load_var_u(nf);
            k.store_u(nfill, kvh, nfv);
            k
        });
        k
    });
    k.finish(WG)
}

/// `pool_alloc_module` as bytes.
pub fn pool_alloc_bytes(
    nh: u32,
    nkv: u32,
    nblocks: u32,
    maxblk: u32,
    pslots: u32,
    maxfill: u32,
    blk: u32,
) -> Vec<u8> {
    bytes(pool_alloc_module(
        nh, nkv, nblocks, maxblk, pslots, maxfill, blk,
    ))
}
