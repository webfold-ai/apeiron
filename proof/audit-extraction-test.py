#!/usr/bin/env python3
"""Unit tests for the extraction audit: crate-rename tolerance and its refusals.

The audit reads the generated Lean text. The name Charon gives a crate the unit reaches twice
carries a `#<n>` suffix, which Aeneas writes as `<name>_<n>.*`; the allowlist names the operation
without it. These tests pin that only the suffix is waived, that the rewrite `regen.sh --check`
applies removes the same suffix from the same spellings, and that every other refusal the audit
makes still fires.
"""
import io
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIT = os.path.join(HERE, "audit-extraction.py")
REPO_REGEN = os.path.join(HERE, "regen.sh")

ALLOWLIST = """\
# test allowlist
alloc.fmt.format\thost boundary, test entry.
libc.unix.mmap\thost boundary, test entry.
libc.unix.munmap\thost boundary, test entry.
"""


def decl(name):
    return f'@[rust_fun "{name}"]\naxiom {name} : Result Std.I32\n'


class Audit(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.allow = os.path.join(self.dir.name, "allow.txt")
        with open(self.allow, "w") as fh:
            fh.write(ALLOWLIST)

    def tearDown(self):
        self.dir.cleanup()

    def run_audit(self, lean, stdin=False):
        path = os.path.join(self.dir.name, "ApeironWord.lean")
        with open(path, "w") as fh:
            fh.write(lean)
        if stdin:
            with open(path, "rb") as fh:
                return subprocess.run(
                    [sys.executable, AUDIT, "-", self.allow],
                    stdin=fh,
                    capture_output=True,
                    text=True,
                )
        return subprocess.run([sys.executable, AUDIT, path, self.allow], capture_output=True, text=True)

    def test_the_committed_names_are_admitted(self):
        lean = decl("alloc.fmt.format") + decl("libc.unix.mmap") + decl("libc.unix.munmap")
        for stdin in (False, True):
            result = self.run_audit(lean, stdin=stdin)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_crate_rename_suffix_is_admitted(self):
        lean = decl("alloc.fmt.format") + decl("libc_1.unix.mmap") + decl("libc_1.unix.munmap")
        for stdin in (False, True):
            result = self.run_audit(lean, stdin=stdin)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_an_unlisted_axiom_is_refused(self):
        lean = decl("alloc.fmt.format") + decl("libc_1.unix.mmap") + decl("libc_1.unix.munmap")
        lean += decl("libc_1.unix.mremap")
        for stdin in (False, True):
            result = self.run_audit(lean, stdin=stdin)
            self.assertEqual(result.returncode, 1)
            self.assertIn("unmodeled external: libc_1.unix.mremap", result.stderr)

    def test_an_absent_entry_is_refused(self):
        lean = decl("alloc.fmt.format") + decl("libc_1.unix.mmap")
        result = self.run_audit(lean)
        self.assertEqual(result.returncode, 1)
        self.assertIn("absent from the extraction: libc.unix.munmap", result.stderr)

    def test_two_renamed_crates_do_not_share_one_entry(self):
        # Two crates renamed apart (`libc_1` and `libc_2`) cannot satisfy the single `libc.*`
        # entries, and a rename of one operation cannot stand in for another.
        lean = decl("alloc.fmt.format") + decl("libc_1.unix.mmap") + decl("libc_2.unix.mmap")
        result = self.run_audit(lean)
        self.assertEqual(result.returncode, 1)
        self.assertIn("name one crate after the rename suffix is removed", result.stderr)
        self.assertIn("absent from the extraction: libc.unix.munmap", result.stderr)

    def test_sorry_and_admit_are_never_admitted(self):
        lean = decl("alloc.fmt.format") + decl("libc.unix.mmap") + decl("libc.unix.munmap")
        # `sorry` reaches the token scan only as the tactic; a bare `axiom sorryAx` is an unlisted
        # axiom, which the fourth test covers. Both refusals are asserted separately.
        for body, refusal in (
            ("theorem t : False := by\n  sorry\n", "never admissible"),
            ("theorem t : False := by\n  admit\n", "never admissible"),
            ("axiom sorryAx : False\n", "unmodeled external: sorryAx"),
        ):
            result = self.run_audit(lean + body, stdin=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn(refusal, result.stderr)


def normalize_renames(script, path):
    """Run the `normalize_renames` function `script` defines on `path`, as `regen.sh --check` runs it."""
    start = script.index("\nnormalize_renames() {\n") + 1
    end = script.index("\n}\n", start) + len("\n}\n")
    body = script[start:end].replace('"$PROOF_DIR/audit-extraction.py"', repr(AUDIT))
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as fh:
        fh.write("#!/bin/bash\nset -eu\n" + body + '\nnormalize_renames "$1"\n')
        runner = fh.name
    try:
        subprocess.run(["/bin/bash", runner, path], check=True, capture_output=True, text=True)
    finally:
        os.unlink(runner)


class RenameRewrite(unittest.TestCase):
    """The `--check` rewrite `regen.sh` runs removes the suffix and nothing else."""

    def setUp(self):
        with open(REPO_REGEN) as fh:
            self.script = fh.read()

    def rewrite(self, text):
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as fh:
            fh.write(text)
            path = fh.name
        try:
            normalize_renames(self.script, path)
            with open(path, encoding="utf-8", errors="surrogateescape") as fh:
                return fh.read()
        finally:
            os.unlink(path)

    def test_a_renamed_axiom_rewrites_in_every_annotation(self):
        text = (
            '/-- [libc#1::unix::mmap]\n'
            '    Name pattern: [libc#1::unix::mmap]\n'
            '@[rust_fun "libc#1::unix::mmap"]\n'
            "axiom libc_1.unix.mmap : Result Std.I32\n"
            "@[rust_const \"libc#1::unix::PROT_READ\"]\n"
            "axiom libc_1.unix.PROT_READ : Result Std.I32\n"
        )
        self.assertEqual(
            self.rewrite(text),
            '/-- [libc::unix::mmap]\n'
            '    Name pattern: [libc::unix::mmap]\n'
            '@[rust_fun "libc::unix::mmap"]\n'
            "axiom libc.unix.mmap : Result Std.I32\n"
            '@[rust_const "libc::unix::PROT_READ"]\n'
            "axiom libc.unix.PROT_READ : Result Std.I32\n",
        )

    def test_other_identifiers_are_untouched(self):
        text = (
            "axiom word_mul_2_step : Result Std.I32\n"
            "theorem word_mul_2_step_holds : True\n"
            "def quant.Q8_0_QK : Std.Usize := 32#usize\n"
            "  | gguf.GgufError.OutOfBounds __self_0 __self_1 =>\n"
        )
        self.assertEqual(self.rewrite(text), text)

    def test_the_crate_list_comes_from_the_generation(self):
        # The list is what the generation declares, so a crate the allowlist does not name keeps
        # its suffix and is refused as unlisted; a Lean name that is not a crate is not rewritten.
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as fh:
            fh.write(
                'axiom libc_1.unix.mmap : Result Std.I32\n'
                'axiom other_1.unix.read : Result Std.I32\n'
                "def quant.Q8_0_QK : Std.Usize := 32#usize\n"
            )
            path = fh.name
        try:
            out = subprocess.run(
                [sys.executable, AUDIT, "--renamed-crates", path],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.split()
        finally:
            os.unlink(path)
        self.assertEqual(out, ["libc", "other"])

    def test_regen_check_rewrites_the_fresh_generation_before_it_audits(self):
        # The unit above is the rewrite; this pins where `--check` applies it. Without this call a
        # generation that names the crate `libc_1` is audited and diffed in that spelling, which is
        # the CI failure the function exists to prevent. The order is part of the fix: the audit
        # and the diff both read the rewritten file, not the one `run_extract` wrote.
        start = self.script.index('if [ "${1:-}" = "--check" ]; then')
        end = self.script.index('\nfi\n\ncd "$PROOF_DIR"\n', start)
        branch = self.script[start:end]
        self.assertIn('run_extract "$tmp/out" "$tmp/$CRATE.llbc"', branch)
        self.assertLess(
            branch.index('normalize_renames "$tmp/out/$GENERATED"'),
            branch.index('audit "$tmp/out/$GENERATED"'),
        )
        self.assertLess(
            branch.index('normalize_renames "$tmp/out/$GENERATED"'),
            branch.index('diff -u "$PROOF_DIR/$GENERATED" "$tmp/out/$GENERATED"'),
        )

    def test_the_committed_generation_carries_no_rename(self):
        # The capture in `proof/` is written with the allowlist's spelling: no crate in it carries
        # a suffix, so `--check` rewrites nothing and diffs the generation as it stands.
        out = subprocess.run(
            [sys.executable, AUDIT, "--renamed-crates", os.path.join(HERE, "ApeironWord.lean")],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertEqual(out, "")


if __name__ == "__main__":
    unittest.main()
