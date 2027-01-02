#!/usr/bin/env python3
"""Read-only release precondition check for the Apeiron workspace.

The check answers one question: does the tree declare a version that the
rest of the tree agrees with? It reads the manifest, the workspace lockfile,
the changelog and the remote tag, and it writes nothing. The steps that only a
human may perform -- the DCO sign-off, the review, the merge, the registry
publication -- are listed, not taken.

Usage:
  python3 tools/release-check.py [--root DIR] [--remote origin]
  python3 tools/release-check.py --self-test

Exit status:
  0  the declared version agrees with the lockfile and the changelog
  1  a finding: the tree disagrees with itself
  2  a usage or I/O error
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PACKAGE = "apeiron"

# `[package] version = "0.5.1"`, or `[workspace.package] version = "..."`.
VERSION_FIELD = re.compile(r'^\s*version\s*=\s*"([^"]+)"\s*$')
# A changelog section heading: `## [0.5.1] - 2026-12-28`.
SECTION = re.compile(r"^##\s+\[([^\]]+)\]")

HUMAN_STEPS = (
    "Certify the contribution with a `Signed-off-by:` trailer for its author "
    "(only a human may provide the legal sign-off).",
    "Obtain the review the repository's contribution rules require.",
    "A human merges the reviewed pull request. The workflow only reports a candidate.",
    "The top maintainer signs the exact release tag on hardware and verifies signer and target.",
    "Publish the package to the authorized registry and confirm a consumer "
    "resolves the released version.",
    "Record the release evidence: the gates that ran, the memory each stage "
    "used and the hardware the device tests ran on.",
)


def manifest_version(manifest: Path) -> str | None:
    """The version the manifest declares, package first, then the workspace."""
    section = None
    for line in manifest.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].strip()
            continue
        if section not in ("package", "workspace.package"):
            continue
        match = VERSION_FIELD.match(line)
        if match:
            return match.group(1)
    return None


def lockfile_version(lock: Path, package: str) -> str | None:
    """The version the lockfile records for a package."""
    if not lock.is_file():
        return None
    block: list[str] = []
    for line in lock.read_text(encoding="utf-8").splitlines():
        if line.startswith("[[package]]"):
            block = []
            continue
        if line.startswith("["):
            block = []
            continue
        block.append(line)
        if line.startswith("version"):
            name = next(
                (b for b in block if b.strip().startswith("name =")), ""
            )
            if f'name = "{package}"' in name:
                match = re.match(r'\s*version\s*=\s*"([^"]+)"', line)
                if match:
                    return match.group(1)
    return None


def changelog_versions(changelog: Path) -> list[str]:
    """The versions the changelog carries, newest first."""
    if not changelog.is_file():
        return []
    out = []
    for line in changelog.read_text(encoding="utf-8").splitlines():
        match = SECTION.match(line)
        if match:
            out.append(match.group(1))
    return out


def remote_tag(remote: str, tag: str, root: Path) -> str | None:
    """The commit the remote tag points at, or None when there is no such tag.

    An annotated tag is published as a tag object; the ``^{}`` ref is the commit
    it dereferences to, which is the commit the release names.
    """
    try:
        out = subprocess.run(
            ["git", "ls-remote", "--tags", remote, f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=root,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = None
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        if parts[1] == f"refs/tags/{tag}^{{}}":
            return parts[0]
        if parts[1] == f"refs/tags/{tag}":
            commit = parts[0]
    return commit


def check(root: Path, remote: str) -> list[str]:
    """The findings. An empty list means the tree agrees with itself."""
    findings: list[str] = []
    manifest = root / "Cargo.toml"
    if not manifest.is_file():
        return [f"no manifest at {manifest}"]

    version = manifest_version(manifest)
    if version is None:
        return ["Cargo.toml declares no version"]

    locked = lockfile_version(root / "Cargo.lock", PACKAGE)
    if locked is None:
        findings.append(f"the workspace lockfile records no {PACKAGE} version")
    elif locked != version:
        findings.append(
            f"Cargo.lock records {PACKAGE} {locked}, the manifest declares {version}"
        )

    versions = changelog_versions(root / "CHANGELOG.md")
    if version not in versions:
        findings.append(f"the changelog carries no section for {version}")
    elif versions and versions[0] != version:
        findings.append(
            f"the changelog's newest section is {versions[0]}, the manifest declares {version}"
        )

    print(f"declared version: {version}")
    print(f"lockfile {PACKAGE}: {locked or 'absent'}")
    print(f"changelog sections: {', '.join(versions[:4]) or 'none'}")

    tag = f"v{version}"
    commit = remote_tag(remote, tag, root)
    if commit is None:
        print(f"tag {tag}: not on the remote yet")
    else:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            cwd=root,
        ).stdout.strip()
        print(f"tag {tag}: {commit}")
        if head and commit != head:
            print(f"tag {tag} does not point at this commit ({head or 'unknown'})")
    return findings


def self_test() -> int:
    """Seeded defects: each mutation must be reported."""
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        sandbox = Path(tmp) / "tree"
        shutil.copytree(
            root,
            sandbox,
            ignore=shutil.ignore_patterns(".git", "target", ".lake", "__pycache__"),
        )
        if check(sandbox, "origin"):
            print("self-test: an unmodified tree reported a finding", file=sys.stderr)
            return 1

        manifest = sandbox / "Cargo.toml"
        text = manifest.read_text(encoding="utf-8")
        manifest.write_text(
            text.replace('version = "0.5.1"', 'version = "0.5.2"', 1),
            encoding="utf-8",
        )
        findings = check(sandbox, "origin")
        if not any("Cargo.lock records" in f for f in findings):
            print("self-test: a bumped manifest was not reported", file=sys.stderr)
            return 1

        manifest.write_text(text, encoding="utf-8")
        changelog = sandbox / "CHANGELOG.md"
        body = changelog.read_text(encoding="utf-8")
        changelog.write_text(
            body.replace("## [0.5.1]", "## [0.5.0]", 1), encoding="utf-8"
        )
        findings = check(sandbox, "origin")
        if not any("changelog" in f for f in findings):
            print("self-test: a renamed changelog section was not reported", file=sys.stderr)
            return 1

    print("release-check controls passed")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    root = Path(args.root)
    if not root.is_dir():
        print(f"no tree at {root}", file=sys.stderr)
        return 2
    findings = check(root, args.remote)
    print()
    print("only a human can do these:")
    for step in HUMAN_STEPS:
        print(f"  - {step}")
    print()
    if findings:
        for finding in findings:
            print(f"finding: {finding}", file=sys.stderr)
        return 1
    print("release preconditions agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
