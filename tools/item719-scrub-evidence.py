#!/usr/bin/env python3
"""Neutralise the run's home path and host names in the item 719 receipts (the item 663 rule: no
internal paths, hosts or user names in the public repository). Usage:
item719-scrub-evidence.py <evidence-dir> [<host-name>=<label> ...]

Every `/home/<user>` becomes `/home/user`. A host name is passed in by the run that knows it, as
`name=label`; the script carries none, so the public tree never does."""
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1])
RULES = [(re.compile(r"/home/(?!user(?=[/\s'\"):]|$))[A-Za-z0-9_.-]+(?=[/\s'\"):]|$)"), "/home/user")]
for arg in sys.argv[2:]:
    name, _, label = arg.partition("=")
    if not name or not label:
        sys.exit(f"{arg}: expected name=label")
    RULES.append((re.compile(rf"\b{re.escape(name)}\b"), label))
changed = 0
for path in sorted(ROOT.rglob("*")):
    if not path.is_file() or path.name == "MANIFEST.sha256":
        continue
    text = path.read_text(errors="surrogateescape")
    out = text
    for pat, rep in RULES:
        out = pat.sub(rep, out)
    if out != text:
        path.write_text(out, errors="surrogateescape")
        changed += 1
        print(f"scrubbed {path.relative_to(ROOT)}")
print(f"{changed} file(s) changed")
