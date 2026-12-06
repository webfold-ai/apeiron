#!/usr/bin/env python3
"""Negative controls for the aeneas translator identity table.

The table in `proof/patches/PINS` binds each accepted translator digest to the OCaml
standard-library path the translator was built at: the path is embedded in the binary (the
runtime's `CAML_LIBRARY_DIR` and the stdlib's `Config.standard_library`), so it is a build
input of the identity. Several accepted builds may share one path; a decision accepts a
digest only as an entry for its own stdlib path. These controls exercise the shipped lookup
(`proof/translator-identity.sh`, sourced by `proof/bootstrap.sh` and `proof/regen.sh`) against
the shipped table and against deliberately malformed tables, and they check that every
unlisted path, every mismatch and every malformed tuple refuses.

They do not bless anything: a control that passes is a refusal that stays a refusal. A digest
measured at a new path becomes a recorded identity only through a reviewed change to
`proof/patches/PINS`, never through this script.

Usage: python3 proof/translator-identity-controls.py [--pins proof/patches/PINS]
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HELPER = REPO / "proof" / "translator-identity.sh"

CANONICAL_DIGEST = "93c997dd4fec76bd1c26dbc10acd7796582d681ead5467c2db2124df621530ce"
RUNNER_DIGEST = "b882c2f3a11f21ca337257453a287ce487c04e37a9111438590c63e2d423f635"
BOX_DIGEST = "9de90f1b4423d2b08bd674ca183263e2942b401765e01d225d1f1f8462da9e53"
CANONICAL_PATH = "/tmp/apeiron-opam/default/lib/ocaml"
HEX64 = re.compile(r"\A[0-9a-f]{64}\Z")


def run_shell(snippet: str) -> tuple[int, str, str]:
    """Run a shell snippet with the shipped helper sourced."""
    script = f". {HELPER}\n{snippet}\n"
    proc = subprocess.run(
        ["/bin/sh", "-c", script], capture_output=True, text=True, check=False
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def read_table(pins: Path) -> str:
    for line in pins.read_text(encoding="utf-8").splitlines():
        m = re.match(r'\AAENEAS_TRANSLATOR_IDENTITIES="(.*)"\Z', line)
        if m:
            return m.group(1)
    raise SystemExit(f"no AENEAS_TRANSLATOR_IDENTITIES in {pins}")


class Controls:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.passes = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        if ok:
            self.passes += 1
            print(f"  ok   {name}")
        else:
            self.failures.append(f"{name}: {detail}")
            print(f"  FAIL {name}: {detail}")

    def report(self) -> int:
        print(f"\n{self.passes} control(s) passed, {len(self.failures)} failed")
        for failure in self.failures:
            print(f"  {failure}")
        return 1 if self.failures else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pins", default=str(REPO / "proof" / "patches" / "PINS"))
    args = parser.parse_args()
    pins = Path(args.pins)
    table = read_table(pins)
    c = Controls()

    print("the shipped table")
    rc, out, err = run_shell(
        f'translator_identity_for "{table}" "{CANONICAL_PATH}"'
    )
    c.check(
        "the canonical entry resolves",
        rc == 0 and out == CANONICAL_DIGEST,
        f"rc={rc} out={out!r} err={err!r}",
    )
    rc, out, _ = run_shell(f'translator_identity_digests "{table}" "{CANONICAL_PATH}"')
    c.check(
        "every digest recorded for the canonical path is listed, canonical first",
        rc == 0 and out.splitlines() == [CANONICAL_DIGEST, RUNNER_DIGEST, BOX_DIGEST],
        f"rc={rc} out={out!r}",
    )
    rc, out, _ = run_shell(f'translator_identity_contains "{table}" "{CANONICAL_DIGEST}"')
    c.check("the canonical digest is contained", rc == 0, f"rc={rc}")
    rc, out, _ = run_shell(f'translator_identity_contains "{table}" "{RUNNER_DIGEST}"')
    c.check("the runner image's digest is contained", rc == 0, f"rc={rc}")
    rc, out, _ = run_shell(f'translator_identity_contains "{table}" "{BOX_DIGEST}"')
    c.check("the build box's digest is contained", rc == 0, f"rc={rc}")
    rc, out, _ = run_shell(f'translator_identity_contains "{table}" ' + '"' + "0" * 64 + '"')
    c.check("an unrecorded digest is not contained", rc == 1, f"rc={rc} out={out!r}")

    print("an unknown path refuses")
    unknown = "/home/some-lane/factory/.opam/default/lib/ocaml"
    rc, out, err = run_shell(f'translator_identity_for "{table}" "{unknown}"')
    c.check("an unlisted path has no recorded identity", rc == 1, f"rc={rc} out={out!r}")
    rc, out, _ = run_shell(f'translator_identity_paths "{table}"')
    c.check(
        "the unlisted path is not among the recorded paths",
        rc == 0 and unknown not in out.splitlines(),
        f"rc={rc} out={out!r}",
    )

    print("no fallback")
    # The same digest under a different path is a different identity: the lookup must not answer
    # with the canonical entry when a different path is asked for.
    rc, out, _ = run_shell(f'translator_identity_for "{table}" "/tmp/other/default/lib/ocaml"')
    c.check("a different path does not resolve to the canonical entry", rc == 1, f"rc={rc} out={out!r}")

    print("a malformed tuple refuses the whole table")
    for bad, why in [
        ("93c997dd4fec76bd1c26dbc10acd7796582d681ead5467c2db2124df621530ce", "no path"),
        (f"notahexdigest:{CANONICAL_PATH}", "the digest is not hex"),
        (f"{CANONICAL_DIGEST[:63]}:{CANONICAL_PATH}", "the digest is too short"),
        (f"{CANONICAL_DIGEST.upper()}:{CANONICAL_PATH}", "the digest is upper case"),
        (f"{CANONICAL_DIGEST}:relative/lib/ocaml", "the path is relative"),
        (f"{CANONICAL_DIGEST}:", "the path is empty"),
    ]:
        rc, out, err = run_shell(f'translator_identity_for "{bad}" "{CANONICAL_PATH}"')
        c.check(f"a malformed entry refuses ({why})", rc == 2, f"rc={rc} out={out!r}")
        rc, out, err = run_shell(f'translator_identity_contains "{bad}" "{CANONICAL_DIGEST}"')
        c.check(f"a malformed entry refuses the containment check ({why})", rc == 2, f"rc={rc}")
    # A malformed entry anywhere in the table refuses the whole table: no partial acceptance.
    mixed = f"{CANONICAL_DIGEST}:{CANONICAL_PATH} broken-entry"
    rc, out, _ = run_shell(f'translator_identity_for "{mixed}" "{CANONICAL_PATH}"')
    c.check("one malformed entry refuses the whole table", rc == 2, f"rc={rc} out={out!r}")
    rc, out, _ = run_shell(f'translator_identity_for "{mixed}" "/nowhere"')
    c.check("one malformed entry refuses a lookup that would otherwise miss", rc == 2, f"rc={rc}")
    # A tuple whose digest belongs to one path and whose path names another is a mismatched
    # identity: the digest is not the one recorded for that path.
    bad_pair = f"{'b' * 64}:{CANONICAL_PATH}"
    rc, out, err = run_shell(f'translator_identity_for "{bad_pair}" "{CANONICAL_PATH}"')
    c.check(
        "a tuple with an unregistered digest resolves to that digest, not the canonical one",
        rc == 0 and out == "b" * 64,
        f"rc={rc} out={out!r}",
    )
    rc, out, err = run_shell(f'translator_identity_check "{bad_pair}" "{CANONICAL_PATH}" "{CANONICAL_DIGEST}"')
    c.check(
        "a mismatched identity tuple refuses the decision and names both digests",
        rc == 1 and "b" * 64 in err and CANONICAL_DIGEST in err,
        f"rc={rc} err={err!r}",
    )

    print("a recorded path decides over all its entries")
    # A second recorded identity at the same path passes: the decision accepts the digest of
    # every entry recorded for the path in use, not only the first one.
    for digest, name in [
        (CANONICAL_DIGEST, "the canonical"),
        (RUNNER_DIGEST, "the runner image's"),
        (BOX_DIGEST, "the build box's"),
    ]:
        rc, out, err = run_shell(
            f'translator_identity_check "{table}" "{CANONICAL_PATH}" "{digest}"'
        )
        c.check(f"{name} digest is accepted at the recorded path", rc == 0, f"rc={rc} err={err!r}")

    print("a known path with an unrecorded digest refuses and lists the recorded ones")
    # The decision itself is in the shipped helper: a digest that is no entry for the path in
    # use refuses, and the diagnostic lists every digest recorded for that path.
    rc, out, err = run_shell(
        f'translator_identity_check "{table}" "{CANONICAL_PATH}" ' + '"' + "0" * 64 + '"'
    )
    c.check(
        "a known path with a different digest refuses",
        rc == 1 and "0" * 64 in err,
        f"rc={rc} err={err!r}",
    )
    c.check(
        "the refusal lists every digest recorded for the path",
        all(d in err for d in (CANONICAL_DIGEST, RUNNER_DIGEST, BOX_DIGEST)),
        f"err={err!r}",
    )

    print("an unknown path refuses and prints a candidate")
    rc, out, err = run_shell(
        f'translator_identity_check "{table}" "{unknown}" ' + '"' + "a" * 64 + '"'
    )
    c.check("an unknown path refuses", rc == 1, f"rc={rc} err={err!r}")
    c.check(
        "the refusal names the measured digest as a candidate",
        "a" * 64 in err and "candidate" in err and unknown in err,
        f"err={err!r}",
    )
    c.check(
        "the refusal does not instruct a blind pin",
        "add " not in err and "append" not in err,
        f"err={err!r}",
    )

    print("a recorded digest at another path refuses")
    # The path is part of the identity: a digest is accepted only at the stdlib path its own
    # entry records, even though another path is recorded too.
    rc, out, err = run_shell(
        f'translator_identity_check "{table}" "/tmp/other/default/lib/ocaml" "{CANONICAL_DIGEST}"'
    )
    c.check(
        "the canonical digest refuses at an unrecorded path",
        rc == 1 and CANONICAL_DIGEST in err and "/tmp/other/default/lib/ocaml" in err,
        f"rc={rc} err={err!r}",
    )
    rc, out, err = run_shell(
        f'translator_identity_check "{table}" "/tmp/other/default/lib/ocaml" "{RUNNER_DIGEST}"'
    )
    c.check("the runner digest refuses at an unrecorded path too", rc == 1, f"rc={rc} err={err!r}")

    print("a malformed table refuses the decision")
    rc, out, err = run_shell(
        f'translator_identity_check "{mixed}" "{CANONICAL_PATH}" "{CANONICAL_DIGEST}"'
    )
    c.check("a malformed table refuses the decision", rc == 2, f"rc={rc} err={err!r}")

    print("the table's entries")
    rc, out, _ = run_shell(f'translator_identity_paths "{table}"')
    paths = out.splitlines() if rc == 0 else []
    c.check("every recorded path is absolute", all(p.startswith("/") for p in paths), f"{paths}")
    c.check(
        "the canonical path is recorded",
        CANONICAL_PATH in paths,
        f"{paths}",
    )
    entries = table.split()
    c.check(
        "every entry carries a 64 hex digest",
        all(HEX64.match(e.split(":", 1)[0]) for e in entries),
        f"{entries}",
    )
    c.check(
        "no (digest, path) pair is recorded twice",
        len(set(entries)) == len(entries),
        f"{entries}",
    )
    c.check(
        "the canonical entry is the first for its path",
        entries[0] == f"{CANONICAL_DIGEST}:{CANONICAL_PATH}",
        f"{entries}",
    )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
