#!/usr/bin/env python3
"""Controls for the translator version check.

The translator is identified by VERSION (the owner's answer on item 618: "I don't fucking care
for commit pins. Semver's"), not by the digest of a local build. These controls exercise the
shipped lookup (`proof/translator-version.sh`, sourced by `proof/bootstrap.sh` and
`proof/regen.sh`) against the shipped pins (`proof/patches/PINS`, `proof/opam-switch.export`):

  * the opam switch is checked against the export: the pinned versions are accepted, a wrong
    or absent package is refused and named;
  * aeneas and charon are checked by the version they report: the pinned one is accepted, a
    different one is refused;
  * a digest is recorded, never compared: an arbitrary digest is printed and accepted, so no
    build is refused for a digest that is not in a list.

The historical digests in PINS are a record of which builds produced which receipts, and these
controls check that the record is still there - not that it accepts anything.

Usage: python3 proof/translator-identity-controls.py [--pins proof/patches/PINS]
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HELPER = REPO / "proof" / "translator-version.sh"
EXPORT = REPO / "proof" / "opam-switch.export"

CANONICAL_DIGEST = "93c997dd4fec76bd1c26dbc10acd7796582d681ead5467c2db2124df621530ce"
RUNNER_DIGEST = "b882c2f3a11f21ca337257453a287ce487c04e37a9111438590c63e2d423f635"
BOX_DIGEST = "9de90f1b4423d2b08bd674ca183263e2942b401765e01d225d1f1f8462da9e53"


def run_shell(snippet: str, **env: str) -> tuple[int, str, str]:
    """Run a shell snippet with the shipped helper sourced and the values in the environment."""
    script = f". {HELPER}\n{snippet}\n"
    proc = subprocess.run(
        ["/bin/sh", "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **env},
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def read_pins(pins: Path) -> dict[str, str]:
    text = pins.read_text(encoding="utf-8")
    found: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"\A([A-Z][A-Z0-9_]*)=(.*)\Z", line)
        if m:
            found[m.group(1)] = m.group(2).strip('"')
    m = re.search(r'^AENEAS_TRANSLATOR_RECORD="(.*?)"\s*$', text, re.M | re.S)
    if m:
        found["AENEAS_TRANSLATOR_RECORD"] = m.group(1)
    return found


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
    pin = read_pins(pins)
    c = Controls()

    for key in ("AENEAS_VERSION", "CHARON_VERSION", "TRANSLATOR_OPAM_PINS"):
        c.check(f"PINS pins {key}", bool(pin.get(key)), f"missing in {pins}")

    aeneas_version = pin.get("AENEAS_VERSION", "")
    aeneas_commit = pin.get("AENEAS_COMMIT", "")
    charon_version = pin.get("CHARON_VERSION", "")
    opam_pins = pin.get("TRANSLATOR_OPAM_PINS", "").split()

    print("the record of historical builds")
    record = [l for l in pin.get("AENEAS_TRANSLATOR_RECORD", "").splitlines() if l.strip()]
    entries = [l.split(":", 2) for l in record]
    c.check(
        "the three historical translator digests are kept",
        {e[0] for e in entries} >= {CANONICAL_DIGEST, RUNNER_DIGEST, BOX_DIGEST},
        f"{[e[0] for e in entries]}",
    )
    c.check(
        "each record entry carries a stdlib path and an origin",
        all(len(e) == 3 and e[1].startswith("/") and e[2] for e in entries),
        f"{entries}",
    )
    rc, out, _ = run_shell(
        'translator_record_digest aeneas "$DIGEST" /tmp/x', DIGEST=CANONICAL_DIGEST
    )
    c.check(
        "a recorded digest is printed as information",
        rc == 0 and CANONICAL_DIGEST in out,
        f"rc={rc} out={out!r}",
    )

    print("the opam switch against proof/opam-switch.export")
    expected = {}
    for key in opam_pins:
        rc, out, _ = run_shell(
            'translator_version_expected "$EXPORT" "$KEY"', EXPORT=str(EXPORT), KEY=key
        )
        expected[key] = out
        c.check(f"the export records {key}", rc == 0 and bool(out), f"rc={rc} out={out!r}")
    listing = "\n".join(f"{k} {v}" for k, v in expected.items())
    rc, _, err = run_shell(
        'translator_version_check_opam "$EXPORT" "$LISTING"', EXPORT=str(EXPORT), LISTING=listing
    )
    c.check("the matching switch is accepted", rc == 0, f"rc={rc} err={err!r}")
    noisy = listing + "\nconf-gmp 5\nppxlib 0.35.0"
    rc, _, err = run_shell(
        'translator_version_check_opam "$EXPORT" "$LISTING"', EXPORT=str(EXPORT), LISTING=noisy
    )
    c.check("extra packages do not matter", rc == 0, f"rc={rc} err={err!r}")
    for key in opam_pins:
        wrong = listing.replace(f"{key} {expected[key]}", f"{key} 0")
        rc, _, err = run_shell(
            'translator_version_check_opam "$EXPORT" "$LISTING"', EXPORT=str(EXPORT), LISTING=wrong
        )
        c.check(
            f"a wrong {key} is refused and named",
            rc == 1 and f"{key}=0 " in err,
            f"rc={rc} err={err!r}",
        )
        missing = "\n".join(l for l in listing.splitlines() if not l.startswith(key + " "))
        rc, _, err = run_shell(
            'translator_version_check_opam "$EXPORT" "$LISTING"', EXPORT=str(EXPORT), LISTING=missing
        )
        c.check(
            f"a missing {key} is refused and named",
            rc == 1 and key in err,
            f"rc={rc} err={err!r}",
        )
    rc, _, err = run_shell(
        'translator_version_check_opam "$EXPORT" ""', EXPORT=str(EXPORT)
    )
    c.check("an empty listing is refused", rc == 1, f"rc={rc} err={err!r}")

    print("the aeneas version")
    for output, accepted in [
        (f"aeneas {aeneas_version}", True),
        (f"aeneas {aeneas_version}-dirty", False),
        (f"aeneas {aeneas_version} extra", False),
        (f"other {aeneas_version}", False),
        ("aeneas nightly-2026.09.08-505b6ca", False),
        ("aeneas 505b6ca3-dirty", True),
        ("aeneas 505b6ca", True),
        ("aeneas 505b6ca3", True),
        ("aeneas 505b6cabc", False),
        ("aeneas 505b6ca-extra", False),
        ("aeneas abcdef12-dirty", False),
        ("aeneas nightly-2026.09.10-abcdef", False),
        ("", False),
    ]:
        rc, _, err = run_shell(
            'translator_version_check_aeneas "$VERSION" "$COMMIT" "$OUTPUT"',
            VERSION=aeneas_version,
            COMMIT=aeneas_commit,
            OUTPUT=output,
        )
        c.check(
            f"aeneas {output!r} is {'accepted' if accepted else 'refused'}",
            (rc == 0) == accepted,
            f"rc={rc} err={err!r}",
        )

    for bad in ["0" * 40, aeneas_commit[:7], aeneas_commit[:7] + "z" * 33]:
        rc, _, err = run_shell(
            'translator_version_check_aeneas "$VERSION" "$COMMIT" "$OUTPUT"',
            VERSION=aeneas_version, COMMIT=bad, OUTPUT=f"aeneas {aeneas_version}",
        )
        c.check(f"release tag with inconsistent pin {bad} refused", rc == 1, err)

    print("the charon version")
    for output, accepted in [
        (f"{charon_version} (b104e24fea7d721b71e6c39fd70f26ff20bc0980)", True),
        (f"{charon_version}0 (b104e24fea7d721b71e6c39fd70f26ff20bc0980)", False),
        ("0.1.253 (b104e24fea7d721b71e6c39fd70f26ff20bc0980)", False),
        ("", False),
    ]:
        rc, _, err = run_shell(
            'translator_version_check_charon "$VERSION" "$OUTPUT"',
            VERSION=charon_version,
            OUTPUT=output,
        )
        c.check(
            f"charon {output!r} is {'accepted' if accepted else 'refused'}",
            (rc == 0) == accepted,
            f"rc={rc} err={err!r}",
        )

    print("a digest is recorded, never compared")
    for digest in ("0" * 64, "f" * 64, CANONICAL_DIGEST):
        rc, out, err = run_shell(
            'translator_record_digest aeneas "$DIGEST" /some/path', DIGEST=digest
        )
        c.check(
            f"{digest[:8]}... is recorded without a refusal",
            rc == 0 and digest in out and "sha256=" in out,
            f"rc={rc} out={out!r} err={err!r}",
        )

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
