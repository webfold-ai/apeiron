#!/usr/bin/env python3
"""Print the 0.5.1 verification board: the six lane worktrees and their pull requests.

The board is the release ledger's live half. `docs/release/0.5.1-verification-ledger.md` records
what was read; this prints the same rows on demand, so a reader can re-read the board instead of
trusting a transcription.

Read-only. It runs `git` and `gh` and writes nothing: no worktree is checked out, no branch is
created, no file in any lane is touched.

    tools/release/board.py            # the board, as a markdown table
    tools/release/board.py --markdown # the same rows, ready to paste into the ledger
    tools/release/board.py --json     # the same rows, machine-readable

Every lane's row carries the lane's own base (`origin/main` at the time of the reading), how far
its branch has moved from that base and how far the base has moved from it. A lane whose base is
behind `origin/main` is measured on a tree the release does not ship, and the row says so.

Exit 0 when every lane was read, 1 when a lane's worktree is missing or unreadable.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The lane worktrees are the siblings of this worktree. A clone that is not part of a lane fleet
# has none; `--worktrees` names the directory that holds them.
DEFAULT_WORKTREES = ROOT.parent
REPO = "webfold-ai/apeiron"

LANES = (
    "apeiron-formal",
    "apeiron-correctness",
    "apeiron-performance",
    "apeiron-gpu",
    "apeiron-infrastructure",
    "apeiron-integration",
)


def run(argv, cwd=None):
    """Run a command and return (exit code, stdout). A missing tool is exit 127, not a crash."""
    try:
        p = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, timeout=120, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, str(exc)
    return p.returncode, p.stdout.strip()


def git(worktree, *args):
    return run(["git", "-C", str(worktree), *args])


def board(worktrees):
    """Read every lane's worktree and the repository's pull requests. Returns (rows, problems)."""
    problems = []
    rows = []
    remotes = remote_branches()
    for lane in LANES:
        worktree = worktrees / lane
        if not worktree.is_dir():
            problems.append(f"{lane}: no worktree at {worktree}")
            continue
        code, branch = git(worktree, "rev-parse", "--abbrev-ref", "HEAD")
        if code != 0:
            problems.append(f"{lane}: {branch}")
            continue
        _, head = git(worktree, "rev-parse", "HEAD")
        _, ahead = git(worktree, "rev-list", "--count", "origin/main..HEAD")
        _, behind = git(worktree, "rev-list", "--count", "HEAD..origin/main")
        _, dirty = git(worktree, "status", "--porcelain")
        rows.append(
            {
                "lane": lane,
                "worktree": str(worktree),
                "branch": branch,
                "head": head,
                "ahead_of_main": ahead,
                "behind_main": behind,
                "dirty_paths": len(dirty.splitlines()) if dirty else 0,
                "on_remote": "yes" if branch in remotes else "no",
            }
        )
    return rows, problems


def remote_branches():
    """The branch names the remote carries, or an empty set when the remote is unreachable."""
    code, out = run(["git", "-C", str(ROOT), "ls-remote", "--heads", "origin"])
    if code != 0:
        return set()
    names = set()
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 2 and parts[1].startswith("refs/heads/"):
            names.add(parts[1][len("refs/heads/") :])
    return names


def open_pull_requests():
    """The open pull requests, as (number, head branch, draft) rows."""
    code, out = run(
        [
            "gh",
            "pr",
            "list",
            "--repo",
            REPO,
            "--state",
            "open",
            "--limit",
            "50",
            "--json",
            "number,headRefName,isDraft",
        ]
    )
    if code != 0:
        return []
    try:
        data = json.loads(out or "[]")
    except json.JSONDecodeError:
        return []
    return [(str(p["number"]), p["headRefName"], bool(p["isDraft"])) for p in data]


def markdown(rows, pulls):
    """The board as a markdown table, with the pull-request column."""
    by_branch = {}
    for number, head, draft in pulls:
        by_branch.setdefault(head, []).append(f"#{number}{' (draft)' if draft else ''}")
    out = [
        "| lane | branch | head | ahead of `origin/main` | behind | dirty | on remote | pull request |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        pulls_cell = ", ".join(by_branch.get(row["branch"], [])) or "-"
        out.append(
            "| {lane} | `{branch}` | `{head}` | {ahead_of_main} | {behind_main} | {dirty_paths} "
            "| {on_remote} | {pulls} |".format(pulls=pulls_cell, **row)
        )
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--markdown", action="store_true", help="print only the markdown table")
    ap.add_argument("--json", action="store_true", help="print the rows as JSON")
    ap.add_argument(
        "--worktrees",
        default=str(DEFAULT_WORKTREES),
        help="the directory holding the six lane worktrees (default: this worktree's parent)",
    )
    args = ap.parse_args()

    rows, problems = board(Path(args.worktrees).resolve())
    pulls = open_pull_requests()

    if args.json:
        print(json.dumps({"lanes": rows, "pull_requests": pulls, "problems": problems}, indent=1))
    elif args.markdown:
        print(markdown(rows, pulls))
    else:
        print(f"lanes: {len(rows)}  open pull requests: {len(pulls)}")
        for problem in problems:
            print(f"problem: {problem}")
        print()
        print(markdown(rows, pulls))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
