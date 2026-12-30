#!/bin/sh
# The translator version check.
#
# The translator is identified by VERSION, not by the digest of a local build. The owner's
# answer on item 618: "I don't fucking care for commit pins. Semver's" - a digest names one
# build, while the version names what the build is. `proof/patches/PINS` pins the Aeneas
# release tag and the Charon version, and `proof/opam-switch.export` is the OCaml closure the
# translator is built in; the switch is compared against that export.
#
# A digest is still measured and recorded: it names the build a receipt came from and lets a
# later reader match a receipt to a binary. It is information, never an acceptance criterion,
# and nothing here refuses a build because its digest is not in a list.
#
# `proof/bootstrap.sh` and `proof/regen.sh` source this file, and
# `proof/translator-identity-controls.py` exercises it against the shipped pins.

# The opam packages the switch must agree with `proof/opam-switch.export` on. PINS sets it.
: "${TRANSLATOR_OPAM_PINS:=ocaml-base-compiler ocaml-options-vanilla dune}"

# translator_version_expected EXPORT KEY
#   Prints the version EXPORT records for opam package KEY, or nothing when it records none.
translator_version_expected() {
    _export=$1
    _key=$2
    awk -v key="$_key" '
        index($0, "\"" key ".") {
            line = $0
            sub(/^[^"]*"/, "", line)
            sub(/".*/, "", line)
            sub(/^[^.]*\./, "", line)
            print line
            exit
        }' "$_export"
}

# translator_version_listing KEY
#   Prints the version of KEY in a `name version` listing on stdin.
translator_version_listing() {
    awk -v key="$1" '$1 == key { print $2; exit }'
}

# translator_version_check_opam EXPORT LISTING
#   LISTING is `opam list --installed --short --columns=name,version` of the switch in use.
#   Returns 0 when every package in TRANSLATOR_OPAM_PINS is installed at the version EXPORT
#   records. Returns 1 naming the package otherwise (absent, or a different version). There is
#   no fallback: a switch that does not match the export is refused.
translator_version_check_opam() {
    _export=$1
    _listing=$2
    for _key in $TRANSLATOR_OPAM_PINS; do
        _want=$(translator_version_expected "$_export" "$_key")
        if [ -z "$_want" ]; then
            echo "translator-version: $_export records no $_key pin" >&2
            return 1
        fi
        _got=$(printf '%s\n' "$_listing" | translator_version_listing "$_key")
        if [ -z "$_got" ]; then
            echo "translator-version: the opam switch has no $_key installed; $_export pins $_want" >&2
            return 1
        fi
        if [ "$_got" != "$_want" ]; then
            echo "translator-version: opam $_key=$_got != pinned $_want (proof/opam-switch.export)" >&2
            return 1
        fi
    done
    return 0
}

# translator_version_check_aeneas VERSION COMMIT OUTPUT
#   VERSION is the release tag (for example nightly-2026.09.09-505b6ca), COMMIT the full pinned
#   commit and OUTPUT what `aeneas -version` printed (`aeneas 505b6ca3-dirty`). The binary reports a
#   short commit, so the token is taken whole (never as a substring of OUTPUT) and must be a hex
#   abbreviation of COMMIT, 7..40 characters: an abbreviation of the pinned commit is accepted, a
#   superstring of it (`505b6cabc`) or any other token is refused.
translator_version_check_aeneas() {
    _version=$1
    _commit=$2
    _output=$3
    # The official archive prints the entire release tag. Accept that exact
    # line only when the pinned suffix also agrees with the source commit.
    # This checks identity only. Extraction and the Lean diff remain mandatory.
    case "$_commit" in
        *[!0-9a-f]*) echo "translator-version: invalid Aeneas source commit" >&2; return 1 ;;
    esac
    case "$_version" in
        nightly-????.??.??-???????)
            if [ "${#_commit}" -eq 40 ] && [ "$_output" = "aeneas $_version" ] &&
               [ "${_version##*-}" = "$(printf '%.7s' "$_commit")" ]; then
                return 0
            fi
            ;;
    esac
    _token=$(printf '%s\n' "$_output" | awk 'NR == 1 { print $2 }')
    _token=${_token%-dirty}
    _why=""
    case "$_token" in
        "") _why="it reports no version" ;;
        *[!0-9a-f]*) _why="'$_token' is not a hex commit abbreviation" ;;
    esac
    if [ -z "$_why" ]; then
        if [ "${#_token}" -lt 7 ] || [ "${#_token}" -gt 40 ]; then
            _why="'$_token' is not a commit abbreviation (7..40 hex characters)"
        else
            case "$_commit" in
                "$_token"*) : ;;
                *) _why="'$_token' is not an abbreviation of the pinned commit $_commit" ;;
            esac
        fi
    fi
    if [ -z "$_why" ]; then
        return 0
    fi
    echo "translator-version: aeneas reports '$_output' (version $_version, commit $_commit): $_why" >&2
    return 1
}

# translator_version_check_charon VERSION OUTPUT
#   `charon version` prints `<version> (<commit>)`; the first word must be VERSION.
translator_version_check_charon() {
    _version=$1
    _output=$2
    _first=$(printf '%s\n' "$_output" | awk 'NR == 1 { print $1 }')
    if [ "$_first" = "$_version" ]; then
        return 0
    fi
    echo "translator-version: charon reports '$_output', not pinned version $_version" >&2
    return 1
}

# translator_record_digest LABEL DIGEST [DETAIL]
#   Prints one receipt line. It records; it never refuses.
translator_record_digest() {
    _label=$1
    _digest=$2
    _detail=${3:-}
    if [ -n "$_detail" ]; then
        printf '%s sha256=%s (%s)\n' "$_label" "$_digest" "$_detail"
    else
        printf '%s sha256=%s\n' "$_label" "$_digest"
    fi
}
