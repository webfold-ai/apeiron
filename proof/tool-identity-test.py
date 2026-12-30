#!/usr/bin/env python3
"""Unit tests for the proof tool-identity receipts.

A fresh bootstrap build records the stripped binary digests and the source pin it verified
in `tool-identity.txt`. The tests pin that a matching receipt admits a host-built binary, that
a malformed or stale receipt is refused, that a known PINS digest still works without a
receipt, and that mutating a binary or a source pin rejects the install.
"""
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "tool-identity.py")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_exec(path, data, mode=0o755):
    with open(path, "wb") as fh:
        fh.write(data)
    os.chmod(path, mode)


class Identity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.proof = os.path.join(self.tmp.name, "proof")
        self.home = os.path.join(self.tmp.name, "home")
        os.makedirs(os.path.join(self.proof, "patches"))
        os.makedirs(self.home)

        self.binaries = {
            "aeneas": b"test aeneas binary",
            "charon": b"test charon binary",
            "charon-driver": b"test charon-driver binary",
        }
        self.original = {name: sha256(data) for name, data in self.binaries.items()}
        self.pins = {
            "AENEAS_COMMIT": "1" * 40,
            "AENEAS_TREE": "2" * 40,
            "CHARON_COMMIT": "3" * 40,
            "CHARON_TREE": "4" * 40,
            "AENEAS_PATCH_SHA256": f'{"5" * 64} aeneas-array-repeat.patch',
            "CHARON_PATCH_SHA256": f'{"6" * 64} charon-repeat-optional-trait.patch',
            "AENEAS_ARCHIVE_SHA256": "7" * 64,
            "AENEAS_BASE_SHA256": f'{"8" * 64} src/interp/Interp.ml\n{"9" * 64} src/llbc/FunsAnalysis.ml',
            "CHARON_BASE_SHA256": f'{"e" * 64} charon-ml/src/generated/Generated_Expressions.ml',
            "AENEAS_TRANSLATOR_SHA256": self.original["aeneas"],
            "CHARON_SHA256": self.original["charon"],
            "CHARON_DRIVER_SHA256": self.original["charon-driver"],
            "AENEAS_TRANSLATOR_CANON_SHA256": "a" * 64,
            "CHARON_CANON_SHA256": "b" * 64,
            "CHARON_DRIVER_CANON_SHA256": "c" * 64,
            "AENEAS_TRANSLATOR_HOST_SHA256": "d" * 64,
            "CHARON_HOST_SHA256": "e" * 64,
            "CHARON_DRIVER_HOST_SHA256": "f" * 64,
        }
        self.write_pins()
        with open(os.path.join(self.proof, "opam-switch.export"), "w", encoding="utf-8") as fh:
            fh.write('opam-version: "2.0"\ncompiler: ["ocaml-base-compiler.5.2.1"]\n')

    def tearDown(self):
        self.tmp.cleanup()

    def write_pins(self):
        lines = []
        for key, value in self.pins.items():
            if "\n" in value:
                lines.append(f'{key}="{value}"')
            elif " " in value:
                lines.append(f'{key}="{value}"')
            else:
                lines.append(f"{key}={value}")
        with open(os.path.join(self.proof, "patches", "PINS"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    def write_binaries(self):
        for name, data in self.binaries.items():
            write_exec(os.path.join(self.home, name), data)

    def run_tool(self, *args):
        return subprocess.run(
            [sys.executable, TOOL, *args],
            capture_output=True,
            text=True,
        )

    def check(self, tools="aeneas,charon,charon-driver"):
        return self.run_tool(
            "check", "--proof", self.proof, "--home", self.home, "--tools", tools
        )

    def write_receipt(self):
        result = self.run_tool("write", "--proof", self.proof, "--home", self.home)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_known_pins_need_no_receipt(self):
        self.write_binaries()
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PINS original", result.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.home, "tool-identity.txt")))

    def test_write_and_accept_custom_host_receipt(self):
        self.pins["AENEAS_TRANSLATOR_SHA256"] = "0" * 64
        self.pins["CHARON_SHA256"] = "0" * 64
        self.pins["CHARON_DRIVER_SHA256"] = "0" * 64
        self.write_pins()
        self.write_binaries()
        self.assertNotEqual(self.check().returncode, 0)
        self.write_receipt()
        with open(os.path.join(self.home, "tool-identity.txt"), encoding="utf-8") as fh:
            receipt = fh.read()
        self.assertIn("format=apeiron-tool-identity-v1", receipt)
        self.assertIn(f"aeneas_sha256={self.original['aeneas']}", receipt)
        self.assertIn(f"aeneas_commit={'1' * 40}", receipt)
        self.assertIn("aeneas_base_pins_sha256=", receipt)
        self.assertIn("charon_base_pins_sha256=", receipt)
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("bootstrap receipt", result.stdout)

    def test_mutated_binary_is_refused(self):
        self.pins["AENEAS_TRANSLATOR_SHA256"] = "0" * 64
        self.write_pins()
        self.write_binaries()
        self.write_receipt()
        write_exec(os.path.join(self.home, "charon"), b"tampered charon")
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("charon sha256=", result.stderr)
        self.assertIn("receipt charon_sha256", result.stderr)
        # A subset check that excludes the mutated binary still accepts its recorded tool.
        ok = self.check("aeneas,charon-driver")
        self.assertEqual(ok.returncode, 0, ok.stderr)

    def test_changed_source_pin_rejects_receipt(self):
        self.pins["AENEAS_TRANSLATOR_SHA256"] = "0" * 64
        self.write_pins()
        self.write_binaries()
        self.write_receipt()
        self.pins["AENEAS_COMMIT"] = "a" * 40
        self.write_pins()
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("aeneas_commit=", result.stderr)
        self.assertIn("!= current", result.stderr)

    def test_changed_base_pin_rejects_receipt(self):
        self.pins["AENEAS_TRANSLATOR_SHA256"] = "0" * 64
        self.write_pins()
        self.write_binaries()
        self.write_receipt()
        self.pins["AENEAS_BASE_SHA256"] = f'{"0" * 64} src/interp/Interp.ml'
        self.write_pins()
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("aeneas_base_pins_sha256=", result.stderr)

    def test_changed_opam_export_rejects_receipt(self):
        self.pins["AENEAS_TRANSLATOR_SHA256"] = "0" * 64
        self.write_pins()
        self.write_binaries()
        self.write_receipt()
        with open(os.path.join(self.proof, "opam-switch.export"), "w", encoding="utf-8") as fh:
            fh.write('opam-version: "2.0"\ncompiler: ["ocaml-base-compiler.5.2.1"]\n# changed\n')
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("opam_export_sha256=", result.stderr)

    def test_tampered_or_malformed_receipt_is_refused(self):
        self.pins["AENEAS_TRANSLATOR_SHA256"] = "0" * 64
        self.write_pins()
        self.write_binaries()
        self.write_receipt()
        receipt_path = os.path.join(self.home, "tool-identity.txt")
        with open(receipt_path, "a", encoding="utf-8") as fh:
            fh.write("unexpected=field\n")
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("unexpected field", result.stderr)
        with open(receipt_path, "w", encoding="utf-8") as fh:
            fh.write("not a receipt line\n")
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("malformed receipt line", result.stderr)

    def test_missing_and_non_executable_tools_are_refused(self):
        self.write_binaries()
        os.chmod(os.path.join(self.home, "aeneas"), 0o644)
        result = self.check("aeneas")
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing executable", result.stderr)
        result = self.run_tool(
            "write", "--proof", self.proof, "--home", self.home
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("not executable", result.stderr)

    def test_unknown_tool_defaults_are_refused(self):
        self.write_binaries()
        result = self.check("aeneas,strange")
        self.assertEqual(result.returncode, 1)
        self.assertIn("unknown tool", result.stderr)


if __name__ == "__main__":
    unittest.main()
