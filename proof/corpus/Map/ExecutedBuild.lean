-- The executed build refines `Apeiron.Table.build`.
import Map.ExecutedResize
open Aeneas Aeneas.Std Result

/-!
# The executed build refines `Apeiron.Table.build`

`MapRep s m live` (`Stored<u64>`) and `CoordMapRep s m live` (`Regen<u64>`) are the representation
the executed insert preserves: `TableRep ∧ OvWF` and `CoordRep ∧ OvWF`.  Over it:

* `map_get_refines` / `coord_map_get_refines`: the read refines `Apeiron.Table.get`;
* `map_insert_refines` / `coord_map_insert_refines`: the last-write insert refines
  `insertWith (fun new _ => new)` and raises `arenaLen + mainCount` by at most one;
* `with_capacity_mapRep`, `new_mapRep`, `coordinate_with_capacity_mapRep`: the constructors
  establish it at the constant-`0` map, the empty live set and `arenaLen + mainCount = 0`.

`execFold s xs` folds the extracted insert (`word_hashtrinity_insert`) over `xs` in stream order in
the `Result` monad; `execBuild n xs` starts it from `word_hashtrinity_with_capacity n`.  The fold
itself is Lean's `List.foldlM`: `proof/extract/lib.rs` roots no Rust build loop, so the loop is not
extracted; each step is the extracted body.

* `build_refines` / `coord_build_refines`: for `xs.length < nilN`, if the executed build returns
  `ok s`, then `s` represents `Apeiron.Table.build (fun new _ => new) 0 xs` on the keys of `xs`, and
  `arenaLen s + mainCount s ≤ xs.length`.  The merge is last-write and the default `0#i64`, the
  constant map every constructor represents.
* `build_get_refines` / `coord_build_get_refines`: the read of the built table refines `get` of
  the canonical build.

Partiality: partial correctness.  The headlines assume the run returns `ok s`; they do not prove
that it does.  `xs.length < nilN` is what keeps the `u32` arena index of a pushed overflow node
below `NIL` at every step.
-/

set_option linter.apeiron.notation false
set_option linter.apeiron.citation false

namespace Apeiron.MapExecuted
open apeiron_word

/-! ## The representation -/

/-- **`MapRep`**: the `Stored<u64>` representation the insert preserves — `TableRep` plus the overflow
tree's shape clause `OvWF`. -/
def MapRep (s : Tbl (hashtrinity.algebra.Stored U64)) (m : Apeiron.Table.HMap U64 I64)
    (live : U64 → Prop) : Prop :=
  TableRep s m live ∧ OvWF s

/-- **`CoordMapRep`**: the `Regen<u64>` representation — `CoordRep ∧ OvWF`. -/
def CoordMapRep (s : Tbl (hashtrinity.algebra.Regen U64)) (m : Apeiron.Table.HMap U64 I64)
    (live : U64 → Prop) : Prop :=
  CoordRep s m live ∧ OvWF s

/-! ## The seed of a table is preserved by the table operations

The merged extraction dispatches `coord_of` on `seed`; the classic refinement path is the
`seed = none` one. The build starts from a `none`-seed constructor and every insert preserves the
seed field (each result arm is a `with`-update of the input table), so the whole build chain stays
on the `none` path. The preservation is proved per operation from the operation's equation; the
loops involved (`resize_loop0`, `resize_loop1`) carry the table in their state and every state
transition rebuilds it with a `with`-update, so the seed flows through untouched. -/

/-- `Table::place_capped` preserves the seed: every arm rebuilds `self` with a `with`-update. -/
theorem place_capped_seed {KS : Type} (ks : hashtrinity.algebra.KeyStore KS U64)
    (self t : Tbl KS) (coord k : U64) (v : I64)
    (h : hashtrinity.Table.place_capped core.cmp.EqU64 CI ks self coord k v = ok t) :
    t.seed = self.seed := by
  unfold hashtrinity.Table.place_capped at h
  obtain ⟨c, hc, h⟩ := bind_inv h
  cases c with
  | Hit i =>
    obtain ⟨⟨mu, back⟩, hmu, h⟩ := bind_inv h
    obtain ⟨old, hold, h⟩ := bind_inv h
    obtain ⟨_, hdrop, h⟩ := bind_inv h
    obtain ⟨mu1, hmu1, h⟩ := bind_inv h
    obtain ⟨p2, hgu, h⟩ := bind_inv h
    obtain ⟨_, back1⟩ := p2
    have := Result.ok_injective h
    subst this
    rfl
  | Vacant i =>
    obtain ⟨p2, hgu, h⟩ := bind_inv h
    obtain ⟨_, back⟩ := p2
    obtain ⟨mu, hmu, h⟩ := bind_inv h
    obtain ⟨p3, hgu1, h⟩ := bind_inv h
    obtain ⟨_, back1⟩ := p3
    obtain ⟨keys', hkeys, h⟩ := bind_inv h
    obtain ⟨i1, hi1, h⟩ := bind_inv h
    have := Result.ok_injective h
    subst this
    rfl
  | Blocked =>
    obtain ⟨o, ho, h⟩ := bind_inv h
    split at ho
    · obtain ⟨ov, hov, ho⟩ := bind_inv ho
      have hoo : o = some ov := (Result.ok_injective ho).symm
      subst hoo
      obtain ⟨⟨o1, back⟩, has, h⟩ := bind_inv h
      unfold core.option.Option.as_mut at has
      have has' := Result.ok_injective has
      simp only [Prod.mk.injEq] at has'
      obtain ⟨rfl, rfl⟩ := has'
      obtain ⟨p2, hov2, h⟩ := bind_inv h
      obtain ⟨_, ov1⟩ := p2
      have := Result.ok_injective h
      subst this
      rfl
    · have hoo : o = self.overflow := (Result.ok_injective ho).symm
      subst hoo
      obtain ⟨⟨o1, back⟩, has, h⟩ := bind_inv h
      cases hv : self.overflow with
      | none =>
        rw [hv] at has
        unfold core.option.Option.as_mut at has
        have has' := Result.ok_injective has
        simp only [Prod.mk.injEq] at has'
        obtain ⟨rfl, rfl⟩ := has'
        simp at h
      | some ov =>
        rw [hv] at has
        unfold core.option.Option.as_mut at has
        have has' := Result.ok_injective has
        simp only [Prod.mk.injEq] at has'
        obtain ⟨rfl, rfl⟩ := has'
        obtain ⟨p2, hov2, h⟩ := bind_inv h
        obtain ⟨_, ov1⟩ := p2
        have := Result.ok_injective h
        subst this
        rfl

/-- `Table::resize_loop0` preserves the seed of the table it carries. -/
theorem resize_loop0_seed {KS : Type} (ks : hashtrinity.algebra.KeyStore KS U64)
    (coords : Slice U64) (vals : Slice (core.mem.maybe_uninit.MaybeUninit I64)) (keys : KS)
    (bigger0 r : Tbl KS)
    (h : hashtrinity.Table.resize_loop0 core.cmp.EqU64 CI ks coords vals keys bigger0
      0#usize = ok r) :
    r.seed = bigger0.seed := by
  unfold hashtrinity.Table.resize_loop0 at h
  refine loop_pc
    (fun st : (Slice U64) × (Slice (core.mem.maybe_uninit.MaybeUninit I64)) × KS × (Tbl KS) ×
      Usize => st.2.2.2.1.seed = bigger0.seed)
    (fun y : Tbl KS => y.seed = bigger0.seed) _ ?_ _ rfl r h
  rintro ⟨cs, vs, kt, b, i⟩ hinv cf hcf
  dsimp only at hcf
  unfold hashtrinity.Table.resize_loop0.body at hcf
  by_cases hlt : i < Slice.len cs
  · rw [if_pos hlt] at hcf
    obtain ⟨c, hc, hcf⟩ := bind_inv hcf
    obtain ⟨bl, hbl, hcf⟩ := bind_inv hcf
    rw [is_live_ok] at hbl
    have hbl' := (Result.ok_injective hbl).symm
    subst hbl'
    by_cases hns : IsSent c
    · rw [if_neg (by simpa using hns)] at hcf
      obtain ⟨i2, hi2, hcf⟩ := bind_inv hcf
      have := (Result.ok_injective hcf).symm
      subst this
      exact hinv
    · rw [if_pos (by simpa using hns)] at hcf
      obtain ⟨⟨key, t1⟩, htk, hcf⟩ := bind_inv hcf
      obtain ⟨⟨mu, back⟩, hmu, hcf⟩ := bind_inv hcf
      obtain ⟨v, hv, hcf⟩ := bind_inv hcf
      obtain ⟨cs2, hcs2, hcf⟩ := bind_inv hcf
      obtain ⟨bigger1, hpc, hcf⟩ := bind_inv hcf
      have hseed := place_capped_seed ks b bigger1 c key v hpc
      obtain ⟨i2, hi2, hcf⟩ := bind_inv hcf
      have := (Result.ok_injective hcf).symm
      subst this
      exact hseed.trans hinv
  · rw [if_neg hlt] at hcf
    have := (Result.ok_injective hcf).symm
    subst this
    exact hinv

/-- `Table::resize_loop1` preserves the seed of the table it carries. -/
theorem resize_loop1_seed {KS : Type} (ks : hashtrinity.algebra.KeyStore KS U64)
    (iter : alloc.vec.into_iter.IntoIter (Std.U64 × U64 × I64)) (bigger0 r : Tbl KS)
    (h : hashtrinity.Table.resize_loop1 core.cmp.EqU64 CI ks iter bigger0 = ok r) :
    r.seed = bigger0.seed := by
  unfold hashtrinity.Table.resize_loop1 at h
  refine loop_pc
    (fun st : (alloc.vec.into_iter.IntoIter (Std.U64 × U64 × I64)) × (Tbl KS) =>
      st.2.seed = bigger0.seed)
    (fun y : Tbl KS => y.seed = bigger0.seed) _ ?_ _ rfl r h
  rintro ⟨it, b⟩ hinv cf hcf
  dsimp only at hcf
  unfold hashtrinity.Table.resize_loop1.body at hcf
  obtain ⟨⟨x, it1⟩, hn, hcf⟩ := bind_inv hcf
  rcases next_spec it it1 x hn with ⟨-, rfl⟩ | ⟨y, -, rfl⟩
  · have := (Result.ok_injective hcf).symm
    subst this
    exact hinv
  · obtain ⟨c, k, v⟩ := y
    obtain ⟨bigger1, hpc, hcf⟩ := bind_inv hcf
    have hseed := place_capped_seed ks b bigger1 c k v hpc
    have := (Result.ok_injective hcf).symm
    subst this
    exact hseed.trans hinv

/-- `Table::resize` preserves the seed: the fresh destination is seeded with `self.seed` and both
transfer loops carry it. -/
theorem resize_seed {KS : Type} (ks : hashtrinity.algebra.KeyStore KS U64)
    (self t : Tbl KS) (nb : U32)
    (h : hashtrinity.Table.resize core.cmp.EqU64 CI ks self nb = ok t) :
    t.seed = self.seed := by
  unfold hashtrinity.Table.resize at h
  obtain ⟨bigger, hwb, h⟩ := bind_inv h
  obtain ⟨bigger1, hl0, h⟩ := bind_inv h
  have hl0' := resize_loop0_seed ks self.coords self.vals self.keys
    ({ bigger with seed := self.seed } : Tbl KS) bigger1 hl0
  obtain ⟨_, -, h⟩ := bind_inv h
  simp only [core.mem.replace, core.option.Option.take] at h
  cases hso : self.overflow with
  | none =>
    rw [hso] at h
    have := Result.ok_injective h
    subst this
    exact hl0'
  | some ov =>
    rw [hso] at h
    obtain ⟨v, hv, h⟩ := bind_inv h
    obtain ⟨iter, hit, h⟩ := bind_inv h
    have hl1' := resize_loop1_seed ks iter ({ bigger1 with side := self.side } : Tbl KS) t h
    exact hl1'.trans hl0'

/-- `Table::grow_for_one` preserves the seed: the resize arm goes through `resize`, the other arm
returns `self` unchanged. -/
theorem grow_for_one_seed {KS : Type} (ks : hashtrinity.algebra.KeyStore KS U64)
    (self t : Tbl KS)
    (h : hashtrinity.Table.grow_for_one core.cmp.EqU64 CI ks self = ok t) :
    t.seed = self.seed := by
  unfold hashtrinity.Table.grow_for_one at h
  obtain ⟨i, hi, h⟩ := bind_inv h
  obtain ⟨i1, hi1, h⟩ := bind_inv h
  obtain ⟨i2, hi2, h⟩ := bind_inv h
  obtain ⟨i3, hi3, h⟩ := bind_inv h
  split at h
  · obtain ⟨i4, hi4, h⟩ := bind_inv h
    obtain ⟨nb, hnb, h⟩ := bind_inv h
    split at hnb
    · exact resize_seed ks self t _ h
    · exact resize_seed ks self t _ h
  · have := Result.ok_injective h
    subst this
    rfl

/-- `Table::insert_merge_last_write` preserves the seed: on the `none`-seed path every reachable
result arm rebuilds the input table with a `with`-update. -/
theorem insert_seed {KS : Type} (ks : hashtrinity.algebra.KeyStore KS U64)
    (s s' : Tbl KS) (hseed : s.seed = none) (k : U64) (v : I64)
    (h : hashtrinity.Table.insert_merge_last_write core.cmp.EqU64 CI ks s k v = ok s') :
    s'.seed = s.seed := by
  unfold hashtrinity.Table.insert_merge_last_write at h
  obtain ⟨⟨o, t⟩, hic, h⟩ := bind_inv h
  unfold hashtrinity.Table.insert_core at hic
  obtain ⟨coord, hco, hic⟩ := bind_inv hic
  rw [coord_of_ok ks hseed] at hco
  have hco' := Result.ok_injective hco
  subst hco'
  obtain ⟨b, hb, hic⟩ := bind_inv hic
  rw [is_sentinel_ok] at hb
  have hb' := (Result.ok_injective hb).symm
  subst hb'
  split at hic
  · -- sentinel path: `SideStore.find`, then rewrite or push.
    obtain ⟨f, hf, hic⟩ := bind_inv hic
    rcases f with _ | i
    · -- absent: `SideStore.push`
      obtain ⟨ss, hss, hic⟩ := bind_inv hic
      have hic' := Result.ok_injective hic
      simp only [Prod.mk.injEq] at hic'
      obtain ⟨rfl, rfl⟩ := hic'
      have hs' := (Result.ok_injective h).symm
      subst hs'
      rfl
    · -- present: rewrite through the side store (last-write).
      obtain ⟨_, hdrop, hic⟩ := bind_inv hic
      obtain ⟨⟨s2, deref⟩, hdm, hic⟩ := bind_inv hic
      obtain ⟨⟨mu, getm⟩, hgu, hic⟩ := bind_inv hic
      obtain ⟨old, hold, hic⟩ := bind_inv hic
      obtain ⟨mu1, hmu1, hic⟩ := bind_inv hic
      obtain ⟨⟨s3, deref1⟩, hdm1, hic⟩ := bind_inv hic
      obtain ⟨p2, hgu1, hic⟩ := bind_inv hic
      obtain ⟨_, getm1⟩ := p2
      obtain ⟨_, hdrop2, hic⟩ := bind_inv hic
      have hic' := Result.ok_injective hic
      simp only [Prod.mk.injEq] at hic'
      obtain ⟨rfl, rfl⟩ := hic'
      have hs' := (Result.ok_injective h).symm
      subst hs'
      rfl
  · -- main path: `grow_for_one`, then `probe_capped_keyed`.
    obtain ⟨self1, hgf, hic⟩ := bind_inv hic
    have hgf' := grow_for_one_seed ks s self1 hgf
    obtain ⟨c, hpc, hic⟩ := bind_inv hic
    cases hpc : c with
    | Hit i =>
      rw [hpc] at hic
      obtain ⟨_, hdrop, hic⟩ := bind_inv hic
      obtain ⟨⟨mu, getm⟩, hgu, hic⟩ := bind_inv hic
      obtain ⟨old, hold, hic⟩ := bind_inv hic
      obtain ⟨mu1, hmu1, hic⟩ := bind_inv hic
      obtain ⟨p2, hgu1, hic⟩ := bind_inv hic
      obtain ⟨_, getm1⟩ := p2
      obtain ⟨_, hdrop2, hic⟩ := bind_inv hic
      have hic' := Result.ok_injective hic
      simp only [Prod.mk.injEq] at hic'
      obtain ⟨rfl, rfl⟩ := hic'
      have hs' := (Result.ok_injective h).symm
      subst hs'
      exact hgf'
    | Vacant i =>
      rw [hpc] at hic
      obtain ⟨p2, hgu, hic⟩ := bind_inv hic
      obtain ⟨_, getm⟩ := p2
      obtain ⟨mu, hmu, hic⟩ := bind_inv hic
      obtain ⟨p3, hgu1, hic⟩ := bind_inv hic
      obtain ⟨_, getm1⟩ := p3
      obtain ⟨keys', hkeys, hic⟩ := bind_inv hic
      obtain ⟨i1, hi1, hic⟩ := bind_inv hic
      have hic' := Result.ok_injective hic
      simp only [Prod.mk.injEq] at hic'
      obtain ⟨rfl, rfl⟩ := hic'
      have hs' := (Result.ok_injective h).symm
      subst hs'
      exact hgf'
    | Blocked =>
      rw [hpc] at hic
      obtain ⟨o, ho, hic⟩ := bind_inv hic
      split at ho
      · obtain ⟨ov, hov, ho⟩ := bind_inv ho
        have hoo : o = some ov := (Result.ok_injective ho).symm
        subst hoo
        obtain ⟨⟨o1, back⟩, has, hic⟩ := bind_inv hic
        unfold core.option.Option.as_mut at has
        have has' := Result.ok_injective has
        simp only [Prod.mk.injEq] at has'
        obtain ⟨rfl, rfl⟩ := has'
        obtain ⟨o2, hfe, hic⟩ := bind_inv hic
        cases hfe : o2 with
        | none =>
          rw [hfe] at hic
          obtain ⟨p2, hins, hic⟩ := bind_inv hic
          obtain ⟨_, ov1⟩ := p2
          have hic' := Result.ok_injective hic
          simp only [Prod.mk.injEq] at hic'
          obtain ⟨rfl, rfl⟩ := hic'
          have hs' := (Result.ok_injective h).symm
          subst hs'
          exact hgf'
        | some p =>
          obtain ⟨node, entry⟩ := p
          rw [hfe] at hic
          obtain ⟨_, hdrop, hic⟩ := bind_inv hic
          obtain ⟨⟨old, ov1⟩, htv, hic⟩ := bind_inv hic
          obtain ⟨ov2, hwb, hic⟩ := bind_inv hic
          obtain ⟨_, hdrop2, hic⟩ := bind_inv hic
          have hic' := Result.ok_injective hic
          simp only [Prod.mk.injEq] at hic'
          obtain ⟨rfl, rfl⟩ := hic'
          have hs' := (Result.ok_injective h).symm
          subst hs'
          exact hgf'
      · have hoo : o = self1.overflow := (Result.ok_injective ho).symm
        subst hoo
        obtain ⟨⟨o1, back⟩, has, hic⟩ := bind_inv hic
        cases hv : self1.overflow with
        | none =>
          rw [hv] at has
          unfold core.option.Option.as_mut at has
          have has' := Result.ok_injective has
          simp only [Prod.mk.injEq] at has'
          obtain ⟨rfl, rfl⟩ := has'
          simp at hic
        | some ov =>
          rw [hv] at has
          unfold core.option.Option.as_mut at has
          have has' := Result.ok_injective has
          simp only [Prod.mk.injEq] at has'
          obtain ⟨rfl, rfl⟩ := has'
          obtain ⟨o2, hfe, hic⟩ := bind_inv hic
          cases hfe : o2 with
          | none =>
            rw [hfe] at hic
            obtain ⟨p2, hins, hic⟩ := bind_inv hic
            obtain ⟨_, ov1⟩ := p2
            have hic' := Result.ok_injective hic
            simp only [Prod.mk.injEq] at hic'
            obtain ⟨rfl, rfl⟩ := hic'
            have hs' := (Result.ok_injective h).symm
            subst hs'
            exact hgf'
          | some p =>
            obtain ⟨node, entry⟩ := p
            rw [hfe] at hic
            obtain ⟨_, hdrop, hic⟩ := bind_inv hic
            obtain ⟨⟨old, ov1⟩, htv, hic⟩ := bind_inv hic
            obtain ⟨ov2, hwb, hic⟩ := bind_inv hic
            obtain ⟨_, hdrop2, hic⟩ := bind_inv hic
            have hic' := Result.ok_injective hic
            simp only [Prod.mk.injEq] at hic'
            obtain ⟨rfl, rfl⟩ := hic'
            have hs' := (Result.ok_injective h).symm
            subst hs'
            exact hgf'

/-- `word_hashtrinity_with_capacity` builds a `none`-seed table. -/
theorem with_capacity_seed (cap : Usize) (s : Tbl (hashtrinity.algebra.Stored U64))
    (h : word_hashtrinity_with_capacity cap = ok s) : s.seed = none := by
  unfold word_hashtrinity_with_capacity hashtrinity.TableKVStored.with_capacity
    hashtrinity.Table.with_bits at h
  obtain ⟨i, hi, h⟩ := bind_inv h
  obtain ⟨_, hv, h⟩ := bind_inv h
  obtain ⟨_, hsl, h⟩ := bind_inv h
  obtain ⟨_, hs1, h⟩ := bind_inv h
  obtain ⟨_, ht, h⟩ := bind_inv h
  obtain ⟨_, hss, h⟩ := bind_inv h
  obtain ⟨_, hse, h⟩ := bind_inv h
  have := Result.ok_injective h
  subst this
  rfl

/-- `word_coordmap_coordinate_with_capacity` builds a `none`-seed table. -/
theorem coordinate_with_capacity_seed (cap : Usize) (s : Tbl (hashtrinity.algebra.Regen U64))
    (h : word_coordmap_coordinate_with_capacity cap = ok s) : s.seed = none := by
  unfold word_coordmap_coordinate_with_capacity hashtrinity.TableKVRegen.coordinate_with_capacity
    hashtrinity.Table.with_bits at h
  obtain ⟨i, hi, h⟩ := bind_inv h
  obtain ⟨_, hv, h⟩ := bind_inv h
  obtain ⟨_, hsl, h⟩ := bind_inv h
  obtain ⟨_, hs1, h⟩ := bind_inv h
  obtain ⟨_, ht, h⟩ := bind_inv h
  obtain ⟨_, hss, h⟩ := bind_inv h
  obtain ⟨_, hse, h⟩ := bind_inv h
  have := Result.ok_injective h
  subst this
  rfl

theorem mapRep_live_congr {s : Tbl (hashtrinity.algebra.Stored U64)}
    {m : Apeiron.Table.HMap U64 I64} {L L' : U64 → Prop} (h : MapRep s m L)
    (hL : ∀ c, L c ↔ L' c) : MapRep s m L' := by
  have : L = L' := funext fun c => propext (hL c)
  exact this ▸ h

theorem coordMapRep_live_congr {s : Tbl (hashtrinity.algebra.Regen U64)}
    {m : Apeiron.Table.HMap U64 I64} {L L' : U64 → Prop} (h : CoordMapRep s m L)
    (hL : ∀ c, L c ↔ L' c) : CoordMapRep s m L' := by
  have : L = L' := funext fun c => propext (hL c)
  exact this ▸ h

/-- **`map_get_refines` (`Stored<u64>`).** -/
theorem map_get_refines (s : Tbl (hashtrinity.algebra.Stored U64)) (m : Apeiron.Table.HMap U64 I64)
    (live : U64 → Prop) (hseed : s.seed = none) (hR : MapRep s m live) (k : U64) (r : Option I64)
    (h : word_hashtrinity_get s k = ok r) :
    (∀ v, r = some v ↔ live k ∧ v = Apeiron.Table.get m k) ∧ (¬ live k → r = none) :=
  get_refines_uncond s m live hseed hR.1 k r h

/-- **`coord_map_get_refines` (`Regen<u64>`).** -/
theorem coord_map_get_refines (s : Tbl (hashtrinity.algebra.Regen U64))
    (m : Apeiron.Table.HMap U64 I64) (live : U64 → Prop) (hseed : s.seed = none)
    (hR : CoordMapRep s m live) (k : U64)
    (r : Option I64) (h : word_coordmap_get s k = ok r) :
    (∀ v, r = some v ↔ live k ∧ v = Apeiron.Table.get m k) ∧ (¬ live k → r = none) :=
  coord_get_refines_uncond s m live hseed hR.1 k r h

/-- **`map_insert_refines` (`Stored<u64>`, every key).**  The last-write insert refines `insertWith`
and raises the arena plus the main count by at most one. -/
theorem map_insert_refines (s : Tbl (hashtrinity.algebra.Stored U64))
    (m : Apeiron.Table.HMap U64 I64) (live : U64 → Prop) (hseed : s.seed = none) (hR : MapRep s m live)
    (hsmall : arenaLen s + mainCount s < nilN) (k : U64) (v : I64)
    (s' : Tbl (hashtrinity.algebra.Stored U64)) (h : word_hashtrinity_insert s k v = ok s') :
    MapRep s' (Apeiron.Table.insertWith (fun new _ => new) k v m) (fun c => live c ∨ c = k) ∧
      arenaLen s' + mainCount s' ≤ arenaLen s + mainCount s + 1 := by
  by_cases hk : IsSent k
  · obtain ⟨ss, hs, hc⟩ := insert_sent_rep SKS SKS_matches hseed hR.1.1 k v hk s' h
    subst hs
    exact ⟨⟨⟨hc, hR.1.2.1, hR.1.2.2⟩, hR.2⟩, by show arenaLen s + mainCount s ≤ _; omega⟩
  · obtain ⟨⟨hC, hW'⟩, hK, hle⟩ :=
      insert_ns_rep SKS SKS_matches SKC skc_set resizeOK_stored hseed ⟨hR.1.1, hR.2⟩ hR.1.2 hsmall hk v h
    exact ⟨⟨⟨hC, hK⟩, hW'⟩, hle⟩

/-- **`coord_map_insert_refines` (`Regen<u64>`, every key).** -/
theorem coord_map_insert_refines (s : Tbl (hashtrinity.algebra.Regen U64))
    (m : Apeiron.Table.HMap U64 I64) (live : U64 → Prop) (hseed : s.seed = none) (hR : CoordMapRep s m live)
    (hsmall : arenaLen s + mainCount s < nilN) (k : U64) (v : I64)
    (s' : Tbl (hashtrinity.algebra.Regen U64)) (h : word_coordmap_insert s k v = ok s') :
    CoordMapRep s' (Apeiron.Table.insertWith (fun new _ => new) k v m) (fun c => live c ∨ c = k) ∧
      arenaLen s' + mainCount s' ≤ arenaLen s + mainCount s + 1 := by
  by_cases hk : IsSent k
  · obtain ⟨ss, hs, hc⟩ := insert_sent_rep RKS RKS_matches hseed hR.1 k v hk s' h
    subst hs
    exact ⟨⟨hc, hR.2⟩, by show arenaLen s + mainCount s ≤ _; omega⟩
  · obtain ⟨⟨hC, hW'⟩, -, hle⟩ :=
      insert_ns_rep RKS RKS_matches (fun _ _ => True) (fun _ _ _ _ _ _ _ _ _ => trivial)
        resizeOK_regen hseed hR trivial hsmall hk v h
    exact ⟨⟨hC, hW'⟩, hle⟩

/-! ## The constructors -/

theorem new_mapRep (s : Tbl (hashtrinity.algebra.Stored U64)) (h : word_hashtrinity_new = ok s) :
    MapRep s (fun _ => 0#i64) (fun _ => False) ∧ arenaLen s + mainCount s = 0 :=
  ⟨⟨new_rep s h, (new_wf s h).1⟩, (new_wf s h).2⟩

theorem with_capacity_mapRep (cap : Usize) (s : Tbl (hashtrinity.algebra.Stored U64))
    (h : word_hashtrinity_with_capacity cap = ok s) :
    MapRep s (fun _ => 0#i64) (fun _ => False) ∧ arenaLen s + mainCount s = 0 :=
  ⟨⟨with_capacity_rep cap s h, (with_capacity_wf cap s h).1⟩, (with_capacity_wf cap s h).2⟩

theorem coordinate_with_capacity_mapRep (cap : Usize) (s : Tbl (hashtrinity.algebra.Regen U64))
    (h : word_coordmap_coordinate_with_capacity cap = ok s) :
    CoordMapRep s (fun _ => 0#i64) (fun _ => False) ∧ arenaLen s + mainCount s = 0 :=
  ⟨⟨coordinate_with_capacity_rep cap s h, (coordinate_with_capacity_wf cap s h).1⟩,
    (coordinate_with_capacity_wf cap s h).2⟩

/-! ## The executed build -/

/-- The extracted last-write insert folded over `xs`, in stream order. -/
noncomputable def execFold (s : Tbl (hashtrinity.algebra.Stored U64)) (xs : List (U64 × I64)) :
    Result (Tbl (hashtrinity.algebra.Stored U64)) :=
  xs.foldlM (fun t kv => word_hashtrinity_insert t kv.1 kv.2) s

/-- `execFold` from `word_hashtrinity_with_capacity n`. -/
noncomputable def execBuild (n : Usize) (xs : List (U64 × I64)) :
    Result (Tbl (hashtrinity.algebra.Stored U64)) := do
  let s ← word_hashtrinity_with_capacity n
  execFold s xs

/-- `execFold` at `Regen<u64>`: the extracted `word_coordmap_insert` folded over `xs`. -/
noncomputable def coordExecFold (s : Tbl (hashtrinity.algebra.Regen U64)) (xs : List (U64 × I64)) :
    Result (Tbl (hashtrinity.algebra.Regen U64)) :=
  xs.foldlM (fun t kv => word_coordmap_insert t kv.1 kv.2) s

/-- `coordExecFold` from `word_coordmap_coordinate_with_capacity n`. -/
noncomputable def coordExecBuild (n : Usize) (xs : List (U64 × I64)) :
    Result (Tbl (hashtrinity.algebra.Regen U64)) := do
  let s ← word_coordmap_coordinate_with_capacity n
  coordExecFold s xs

/-- The canonical fold `build` is made of. -/
abbrev buildFold (m : Apeiron.Table.HMap U64 I64) (xs : List (U64 × I64)) :
    Apeiron.Table.HMap U64 I64 :=
  xs.foldl (fun m kv => Apeiron.Table.insertWith (fun new _ => new) kv.1 kv.2 m) m

theorem foldlM_cons_ok {σ α : Type} (f : σ → α → Result σ) (x : α) (xs : List α) (s s' : σ)
    (h : (x :: xs).foldlM f s = ok s') : ∃ t, f s x = ok t ∧ xs.foldlM f t = ok s' := by
  rw [List.foldlM_cons] at h
  exact bind_inv h

theorem foldlM_nil_ok {σ α : Type} (f : σ → α → Result σ) (s s' : σ)
    (h : ([] : List α).foldlM f s = ok s') : s' = s := by
  rw [List.foldlM_nil] at h
  exact (Result.ok_injective h).symm

theorem mem_keys_cons (kv : U64 × I64) (xs : List (U64 × I64)) (c : U64) :
    c ∈ (kv :: xs).map Prod.fst ↔ c = kv.1 ∨ c ∈ xs.map Prod.fst := by
  simp

/-- **`fold_refines` (`Stored<u64>`).**  From any `MapRep` state with room for `xs.length` more
nodes below `NIL`, the executed fold represents the canonical fold on `live ∪ keys xs`, and the arena
plus the main count grows by at most `xs.length`.  Time: `xs.length` executed inserts. -/
theorem fold_refines : ∀ (xs : List (U64 × I64)) (s : Tbl (hashtrinity.algebra.Stored U64))
    (m : Apeiron.Table.HMap U64 I64) (live : U64 → Prop), MapRep s m live →
    (hseed : s.seed = none) →
    arenaLen s + mainCount s + xs.length < nilN →
    ∀ s', execFold s xs = ok s' →
      MapRep s' (buildFold m xs) (fun c => live c ∨ c ∈ xs.map Prod.fst) ∧
        arenaLen s' + mainCount s' ≤ arenaLen s + mainCount s + xs.length ∧
        s'.seed = none
  | [], s, m, live, hR, hseed, _, s', h => by
    have := foldlM_nil_ok _ s s' h
    subst this
    exact ⟨mapRep_live_congr hR (fun c => by simp), by simp, hseed⟩
  | kv :: xs, s, m, live, hR, hseed, hcap, s', h => by
    obtain ⟨t, ht, hrest⟩ := foldlM_cons_ok _ kv xs s s' h
    have hlen : (kv :: xs).length = xs.length + 1 := rfl
    obtain ⟨hRt, hlet⟩ := map_insert_refines s m live hseed hR (by omega) kv.1 kv.2 t ht
    have htseed : t.seed = none := by
      rw [insert_seed SKS s t hseed kv.1 kv.2 ht]; exact hseed
    obtain ⟨hRs, hles, hseed'⟩ := fold_refines xs t _ _ hRt htseed (by omega) s' hrest
    refine ⟨mapRep_live_congr hRs (fun c => ?_), by omega, hseed'⟩
    rw [mem_keys_cons]
    tauto

/-- **`coord_fold_refines` (`Regen<u64>`).** -/
theorem coord_fold_refines : ∀ (xs : List (U64 × I64)) (s : Tbl (hashtrinity.algebra.Regen U64))
    (m : Apeiron.Table.HMap U64 I64) (live : U64 → Prop), CoordMapRep s m live →
    (hseed : s.seed = none) →
    arenaLen s + mainCount s + xs.length < nilN →
    ∀ s', coordExecFold s xs = ok s' →
      CoordMapRep s' (buildFold m xs) (fun c => live c ∨ c ∈ xs.map Prod.fst) ∧
        arenaLen s' + mainCount s' ≤ arenaLen s + mainCount s + xs.length ∧
        s'.seed = none
  | [], s, m, live, hR, hseed, _, s', h => by
    have := foldlM_nil_ok _ s s' h
    subst this
    exact ⟨coordMapRep_live_congr hR (fun c => by simp), by simp, hseed⟩
  | kv :: xs, s, m, live, hR, hseed, hcap, s', h => by
    obtain ⟨t, ht, hrest⟩ := foldlM_cons_ok _ kv xs s s' h
    have hlen : (kv :: xs).length = xs.length + 1 := rfl
    obtain ⟨hRt, hlet⟩ := coord_map_insert_refines s m live hseed hR (by omega) kv.1 kv.2 t ht
    have htseed : t.seed = none := by
      rw [insert_seed RKS s t hseed kv.1 kv.2 ht]; exact hseed
    obtain ⟨hRs, hles, hseed'⟩ := coord_fold_refines xs t _ _ hRt htseed (by omega) s' hrest
    refine ⟨coordMapRep_live_congr hRs (fun c => ?_), by omega, hseed'⟩
    rw [mem_keys_cons]
    tauto

theorem build_eq_buildFold (xs : List (U64 × I64)) :
    Apeiron.Table.build (fun new _ => new) 0#i64 xs = buildFold (fun _ => 0#i64) xs := rfl

/-! ## The headlines -/

/-- **`build_refines` (`Stored<u64>`).**  For a stream `xs` shorter than `nilN = 2^32 - 1`, if the
executed build (`word_hashtrinity_with_capacity n`, then `word_hashtrinity_insert` at each pair in
order) returns `ok s`, then `s` represents the canonical last-write build
`Apeiron.Table.build (fun new _ => new) 0#i64 xs` on the keys of `xs`, and the overflow arena plus
the main count is at most `xs.length`. -/
theorem build_refines (n : Usize) (xs : List (U64 × I64)) (hlen : xs.length < nilN)
    (s : Tbl (hashtrinity.algebra.Stored U64)) (h : execBuild n xs = ok s) :
    MapRep s (Apeiron.Table.build (fun new _ => new) 0#i64 xs) (fun c => c ∈ xs.map Prod.fst) ∧
      arenaLen s + mainCount s ≤ xs.length ∧ s.seed = none := by
  unfold execBuild at h
  obtain ⟨s0, h0, h⟩ := bind_inv h
  obtain ⟨hR0, hz⟩ := with_capacity_mapRep n s0 h0
  have hseed0 := with_capacity_seed n s0 h0
  obtain ⟨hR, hle, hseed⟩ := fold_refines xs s0 _ _ hR0 hseed0 (by omega) s h
  rw [build_eq_buildFold]
  exact ⟨mapRep_live_congr hR (fun c => by simp), by omega, hseed⟩

/-- **`coord_build_refines` (`Regen<u64>`).**  The same from
`word_coordmap_coordinate_with_capacity n` with `word_coordmap_insert`. -/
theorem coord_build_refines (n : Usize) (xs : List (U64 × I64)) (hlen : xs.length < nilN)
    (s : Tbl (hashtrinity.algebra.Regen U64)) (h : coordExecBuild n xs = ok s) :
    CoordMapRep s (Apeiron.Table.build (fun new _ => new) 0#i64 xs)
        (fun c => c ∈ xs.map Prod.fst) ∧
      arenaLen s + mainCount s ≤ xs.length ∧ s.seed = none := by
  unfold coordExecBuild at h
  obtain ⟨s0, h0, h⟩ := bind_inv h
  obtain ⟨hR0, hz⟩ := coordinate_with_capacity_mapRep n s0 h0
  have hseed0 := coordinate_with_capacity_seed n s0 h0
  obtain ⟨hR, hle, hseed⟩ := coord_fold_refines xs s0 _ _ hR0 hseed0 (by omega) s h
  rw [build_eq_buildFold]
  exact ⟨coordMapRep_live_congr hR (fun c => by simp), by omega, hseed⟩

/-- **`build_get_refines` (`Stored<u64>`).**  Reading the executed build at `k` returns
`some (get (build …) k)` when `k` is a key of `xs`, and `none` otherwise. -/
theorem build_get_refines (n : Usize) (xs : List (U64 × I64)) (hlen : xs.length < nilN)
    (s : Tbl (hashtrinity.algebra.Stored U64)) (h : execBuild n xs = ok s) (k : U64)
    (r : Option I64) (hr : word_hashtrinity_get s k = ok r) :
    (∀ v, r = some v ↔
        k ∈ xs.map Prod.fst ∧ v = Apeiron.Table.get (Apeiron.Table.build (fun new _ => new) 0#i64 xs) k) ∧
      (k ∉ xs.map Prod.fst → r = none) :=
  map_get_refines s _ _ (build_refines n xs hlen s h).2.2 (build_refines n xs hlen s h).1 k r hr

/-- **`coord_build_get_refines` (`Regen<u64>`).** -/
theorem coord_build_get_refines (n : Usize) (xs : List (U64 × I64)) (hlen : xs.length < nilN)
    (s : Tbl (hashtrinity.algebra.Regen U64)) (h : coordExecBuild n xs = ok s) (k : U64)
    (r : Option I64) (hr : word_coordmap_get s k = ok r) :
    (∀ v, r = some v ↔
        k ∈ xs.map Prod.fst ∧ v = Apeiron.Table.get (Apeiron.Table.build (fun new _ => new) 0#i64 xs) k) ∧
      (k ∉ xs.map Prod.fst → r = none) :=
  coord_map_get_refines s _ _ (coord_build_refines n xs hlen s h).2.2
    (coord_build_refines n xs hlen s h).1 k r hr

end Apeiron.MapExecuted
