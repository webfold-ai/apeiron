#!/bin/sh
# The translator identity table.
#
# The translator's identity is a function of the OCaml standard-library directory that its
# compiler bakes into the binary (the runtime's `CAML_LIBRARY_DIR` and the stdlib's
# `Config.standard_library`), so that absolute path is a build input of the identity. Each
# accepted translator digest is therefore recorded together with the stdlib path that produced
# it, as `<sha256>:<ocaml stdlib path>`.
#
# `AENEAS_TRANSLATOR_IDENTITIES` in `proof/patches/PINS` holds the table. The rules:
#
#   * an entry is `<sha256>:<path>`; the digest is 64 lower-case hex characters and the path is
#     an absolute path;
#   * a malformed entry refuses the whole table — there is no partial acceptance and no
#     fallback to another entry;
#   * a path with no entry is refused; the caller may print the measured digest and the path as
#     a CANDIDATE for investigation, but nothing here appends to the table, and a new path is
#     never accepted without a reviewed entry;
#   * several entries may share one path, one per accepted build at it; the first entry for a
#     path is the canonical build, and `translator_identity_for` answers for a path with that
#     entry, never with a later one;
#   * the same digest under a different path is a different identity: the path is part of it.
#
# The functions are the ones `proof/bootstrap.sh` and `proof/regen.sh` use, so the controls in
# `proof/translator-identity-controls.py` exercise the shipped logic rather than a copy of it.

# translator_identity_validate TABLE
#   Returns 0 when every entry is well formed, 2 when one is not (naming it). The whole table is
#   validated before any lookup, so a malformed entry anywhere refuses the table even when the
#   requested path is recorded in a well-formed entry.
translator_identity_validate() {
    for _entry in $1; do
        case $_entry in
            *:*) : ;;
            *)
                echo "translator-identity: malformed entry '$_entry' (expected <sha256>:<ocaml stdlib path>)" >&2
                return 2
                ;;
        esac
        _digest=${_entry%%:*}
        _path=${_entry#*:}
        _ok=1
        case $_digest in
            *[!0-9a-f]* | "") _ok=0 ;;
        esac
        [ "${#_digest}" -eq 64 ] || _ok=0
        case $_path in
            /*) : ;;
            *) _ok=0 ;;
        esac
        if [ "$_ok" -ne 1 ]; then
            echo "translator-identity: malformed entry '$_entry' (the digest must be 64 lower-case hex characters and the path absolute)" >&2
            return 2
        fi
    done
    return 0
}

# translator_identity_for TABLE STDLIB
#   Prints the canonical digest recorded for STDLIB — the first entry for that path — and
#   returns 0. Later entries for the same path are additional accepted builds and never change
#   this answer.
#   Returns 1 when the path has no recorded identity.
#   Returns 2 when the table is malformed (no result is printed, and no fallback happens).
translator_identity_for() {
    translator_identity_validate "$1" || return 2
    for _entry in $1; do
        _path=${_entry#*:}
        if [ "$_path" = "$2" ]; then
            printf '%s\n' "${_entry%%:*}"
            return 0
        fi
    done
    return 1
}

# translator_identity_digests TABLE STDLIB
#   Prints every digest recorded for STDLIB, one per line in table order.
#   Returns 1 when the path has no recorded identity.
#   Returns 2 when the table is malformed.
translator_identity_digests() {
    translator_identity_validate "$1" || return 2
    _found=0
    for _entry in $1; do
        if [ "${_entry#*:}" = "$2" ]; then
            printf '%s\n' "${_entry%%:*}"
            _found=1
        fi
    done
    [ "$_found" -eq 1 ] || return 1
}

# translator_identity_contains TABLE DIGEST
#   Returns 0 when DIGEST is one of the recorded digests, 1 when it is not, and 2 when the
#   table is malformed.
translator_identity_contains() {
    translator_identity_validate "$1" || return 2
    for _entry in $1; do
        [ "${_entry%%:*}" = "$2" ] && return 0
    done
    return 1
}

# translator_identity_check TABLE STDLIB DIGEST
#   The decision `bootstrap.sh` makes about a built translator.
#   Returns 0 when an entry `<DIGEST>:<STDLIB>` exists: the measured digest is a recorded
#     identity for the stdlib path the build used.
#   Returns 1 when STDLIB has no recorded identity, or when DIGEST is not one of the digests
#     recorded for it. The diagnostic names the cause, lists every digest recorded for STDLIB
#     and prints the measured DIGEST and STDLIB as a *candidate for investigation*: the table is
#     never appended to here, and an unrecorded identity is never accepted.
#   Returns 2 when the table is malformed.
translator_identity_check() {
    _table=$1
    _stdlib=$2
    _digest=$3
    _recorded=""
    _rc=0
    _recorded=$(translator_identity_digests "$_table" "$_stdlib") || _rc=$?
    if [ "$_rc" -eq 2 ]; then
        echo "translator-identity: the identity table is malformed; refusing it rather than accepting a subset" >&2
        return 2
    fi
    if [ "$_rc" -ne 0 ] || [ -z "$_recorded" ]; then
        echo "translator-identity: no recorded identity for the OCaml stdlib path $_stdlib; this build measured $_digest (a candidate for investigation, not an accepted identity: an entry is a reviewed change to proof/patches/PINS, and the canonical identity belongs to /tmp/apeiron-opam/default/lib/ocaml)" >&2
        return 1
    fi
    for _known in $_recorded; do
        [ "$_known" = "$_digest" ] && return 0
    done
    _list=""
    for _known in $_recorded; do
        if [ -z "$_list" ]; then _list=$_known; else _list="$_list, $_known"; fi
    done
    echo "translator-identity: no recorded identity of $_stdlib matches this build's $_digest; the identities recorded for $_stdlib are: $_list (a candidate for investigation, not an accepted identity: an entry is a reviewed change to proof/patches/PINS)" >&2
    return 1
}

# translator_identity_paths TABLE
#   Prints the stdlib path of every recorded identity, one per line.
translator_identity_paths() {
    translator_identity_validate "$1" || return 2
    for _entry in $1; do
        printf '%s\n' "${_entry#*:}"
    done
    return 0
}
