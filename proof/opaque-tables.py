#!/usr/bin/env python3
"""Make named generated constants `axiom`s: the format tables Lean cannot elaborate.

Aeneas emits a Rust array constant as `def NAME : Array T n := Array.make n [ .. ]`, and the
Lean elaborator gives "maximum recursion depth has been reached" on a literal of more than a few
hundred entries, whatever `maxRecDepth` is set to (measured on the pinned `lean4:v4.31.0`: 512,
1024 and 2048 entries fail, 256 elaborates). The four IQ2/IQ1 lattice tables (Orca item 719) are
such constants. `regen.sh` passes their names; each `def` becomes `axiom NAME : TYPE` with its doc
comment kept, so the audit sees one more axiom per name and `boundary-axioms.txt` admits it by
name. Charon's `--opaque` does not reach constants, which is why this is a step on the generated
file and not an entry in `SERVING_OPAQUE`.

Fail-closed: a name that is not a `def` in the file, or whose body is not one indented block,
exits 1, so a renamed table cannot silently leave the boundary.

Usage: opaque-tables.py FILE NAME...
"""
import re
import sys

DEF_LINE = re.compile(r"^def (\S+) : (.*?) :=$")


def main(path, names):
    lines = open(path).read().split("\n")
    out = []
    done = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = DEF_LINE.match(line)
        if m and m.group(1) in names:
            name = m.group(1)
            # the attributes line directly above the def goes with the body
            if out and out[-1].startswith("@["):
                out.pop()
            # the body: the indented lines up to the next blank line
            j = i + 1
            while j < len(lines) and lines[j].startswith((" ", "\t")):
                j += 1
            if j == i + 1 or (j < len(lines) and lines[j].strip() != ""):
                sys.exit(f"opaque-tables: {name}: the body is not one indented block")
            out.append(f"axiom {name} : {m.group(2)}")
            done.append(name)
            i = j
            continue
        out.append(line)
        i += 1
    missing = sorted(set(names) - set(done))
    if missing:
        sys.exit(f"opaque-tables: no def for {missing}")
    open(path, "w").write("\n".join(out))
    print(f"opaque-tables: {len(done)} constant(s) made axioms: {sorted(done)}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: opaque-tables.py FILE NAME...", file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2:])
