# Step 0 - the PINS / tool-identity blocker

Operately item-663-reconcile-the-1-Go5MQsfjBUWg5gwnHlAunF (item 663), PR 98, head
`4eea0a08` on `sync-upstream-ebd90af5`.

**Result.** The translator is now accepted by VERSION on the box install:
`proof/bootstrap.sh --check` exits 0, and `proof/regen.sh --check` gets through the
tool-identity gate, runs the extraction, and stops at the freshness diff - which is
the next round's port, not a tool problem.

## What changed

- `proof/patches/PINS` takes PR 90's shape: the version pins at the end, the opam
  package set, and every known build digest in `*_RECORD` fields (information,
  never acceptance). Upstream's archive pin (`AENEAS_ARCHIVE_SHA256`) and source
  pins stay.
- `proof/bootstrap.sh`: `--check` compares versions, not digests. It requires
  `AENEAS_VERSION`, `CHARON_VERSION` and `TRANSLATOR_OPAM_PINS` instead of the
  `*_SHA256` sets, sources `translator-version.sh`, and records the installed
  digests.
- `proof/regen.sh`: the digest gate is replaced by the version check; the digest
  is printed and recorded. The known std-trait waiver now also names `collect`
  and `rev`, the same class as `last`/`zip` (missing trait declarations, no
  extracted body calls them).
- `src/map/hashtrinity/tregex.rs` is upstream's; the extraction port calls
  `tregex::match_segs`, which the fork's matcher does not have.
- The `proof/` tree is upstream's exact files (the fork's proof tree remains at
  `6ffaba79`).

## Versions (the merge moved neither source pin)

| tool | pin | version | source pin at the merge |
|---|---|---|---|
| Aeneas | `AENEAS_VERSION` | `nightly-2026.09.09-505b6ca` | `505b6ca3…` (unchanged) |
| Charon | `CHARON_VERSION` | `0.1.254` | `b104e24f…` (unchanged) |
| opam | `TRANSLATOR_OPAM_PINS` | ocaml-base-compiler 5.2.1, ocaml-options-vanilla 1, dune 3.24.2 | `proof/opam-switch.export` (unchanged by the merge) |

## Digests recorded, none compared

- aeneas: `7b698238…` (upstream's recorded set), `d5e8a171…` (the box install),
  `b882c2f3…` (the CI runner), `93c997dd…` (the canonical build),
  `9de90f1b…` (PR 90's receipt).
- charon: `a96627e9…`, `fe5a5a2c…`, `7175631a…`.
- charon-driver: `3e1ae2c1…`, `0aff2588…`, `a18e39f6…`.

## Measured on the box

`proof/bootstrap.sh --check --aeneas-home ~/.cache/apeiron/aeneas-home
--opamroot ~/.cache/apeiron/opamroot --opam-switch default` (exit 0):

```
bootstrap: check: opam switch at .../opamroot/default matches proof/opam-switch.export (ocaml-base-compiler ocaml-options-vanilla dune)
bootstrap: check: aeneas == nightly-2026.09.09-505b6ca, charon == 0.1.254
aeneas sha256=d5e8a171… charon sha256=7175631a… charon-driver sha256=a18e39f6… (information, not acceptance)
bootstrap: OK (installed toolchain matches the pin)
```

`proof/regen.sh --check` under `systemd-run --user --scope -p MemoryMax=48G
-p MemorySwapMax=0` (exit 1):

- tool-identity: `OK aeneas nightly-2026.09.09-505b6ca charon 0.1.254`.
- extraction: `Total execution time: 2667.8 s`; `Generated: …/ApeironWord.lean`.
- audit of the regenerated file, with three boundary entries appended: accepted.
  Without them it rejects, naming exactly:
  `MutAArray.Insts.CoreIterTraitsCollectIntoIteratorMutATIterMut.into_iter`,
  `core.hint.black_box`, `core.num.U64.wrapping_neg`.
- freshness: `stale: ApeironWord.lean does not match regeneration from current
  source`, the diff being line-number drift in the `hashtrinity.Table` bodies
  (`mod.rs` 996 -> 1070, `overflow.rs` 925 -> 885) from the fork's map source.

The three boundary entries are not committed: the committed extraction is
upstream's and does not declare them, and the audit refuses an entry with no
declaration.

## What remains

1. Regenerate and commit `proof/ApeironWord.lean` from the merged source, then
   re-derive the corpus - the port of the fork's work onto `nous`.
2. Admit the three axioms above when that extraction is committed (or rewrite
   the calls out of the extracted closure).
3. The chain stays at `6ffaba79` until the port.
