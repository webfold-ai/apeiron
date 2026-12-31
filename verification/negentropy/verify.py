"""Extract the real byte kernels and check laws and a negative control."""
import os
import pathlib
import subprocess
import tempfile
here = pathlib.Path(__file__).resolve().parent
tools = pathlib.Path(os.environ["AENEAS_HOME"])
def run(args, **kw):
    return subprocess.run(args, check=True, text=True, **kw)
with tempfile.TemporaryDirectory() as d:
    out = pathlib.Path(d)
    llbc = out / "ReconcileWord.llbc"
    run([tools/"charon","cargo","--preset","aeneas","--dest-file",llbc], cwd=here/"extract")
    run([tools/"aeneas","-backend","lean","-dest",out,"-no-progress-bar",llbc])
    defs = (out/"ReconcileWord.lean").read_text()
    if defs != (here/"ReconcileWord.lean").read_text():
        raise SystemExit("extraction drift")
    laws = (here/"Laws.lean").read_text()
    script = out/"Check.lean"
    script.write_text(defs + "\n" + laws)
    result = run(["lean",script], stdout=subprocess.PIPE)
    print(result.stdout)
    for name in ("addExact","subExact"):
        line = next(s for s in result.stdout.splitlines() if f"'{ 'reconcile_word.' + name }'" in s)
        if "sorryAx" in line or not any(x in line for x in ("[propext, Classical.choice, Quot.sound]", "does not depend on any axioms")):
            raise SystemExit(line)
    assert defs.count("n >= 256#u16") == 1
    script.write_text(defs.replace("n >= 256#u16","n >= 255#u16") + "\n" + laws)
    bad = subprocess.run(["lean",script], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if bad.returncode == 0 or "scalar_tac failed" not in bad.stdout:
        raise SystemExit("mutation not rejected by proof")
    print("carry-boundary mutant rejected")
