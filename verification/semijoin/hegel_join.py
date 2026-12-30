"""Drive the release binary over a persistent pipe, checking against Python sets.

Two arms run against the same driver:

* the hit-count arm sends a build and a probe list and checks the driver's
  answer against a Python set;
* the count arm sends a build and checks the driver's count map against a
  Python counter.

The generated builds reach each representation of the index: a consecutive
run, a run with an interior hole, a set inside one word, a set of far-apart
keys and a set of arbitrary keys.
"""
import subprocess
import sys

import hegel
from hegel import generators as g

MAX = 2**64 - 1
edges = [0, 1, 2, 62, 63, 64, 65, 126, 127, 128, MAX - 64, MAX - 1, MAX]
key = g.one_of(g.sampled_from(edges), g.integers(0, MAX))
cases = 0
count_cases = 0


def structured(tc):
    """One build, drawn from the five shapes the index distinguishes."""
    shape = tc.draw(g.integers(0, 4))
    n = tc.draw(g.integers(0, 40))
    if shape == 0:
        # A consecutive run.
        first = tc.draw(g.integers(0, MAX))
        return [(first + i) & MAX for i in range(n)]
    if shape == 1:
        # A run with an interior hole: the endpoints are consecutive.
        first = tc.draw(g.integers(0, MAX))
        keys = [(first + i) & MAX for i in range(n)]
        if keys:
            del keys[tc.draw(g.integers(0, len(keys) - 1))]
        return keys
    if shape == 2:
        # A set inside one word.
        return [tc.draw(g.integers(0, 255)) for _ in range(n)]
    if shape == 3:
        # Far-apart keys: the sparse representation.
        return [tc.draw(g.integers(0, MAX)) for _ in range(n)]
    return [tc.draw(key) for _ in range(n)]


def check(tc):
    """The driver's hit count against a Python set."""
    global cases
    build = structured(tc)
    probes = tc.draw(g.lists(key, max_size=90))
    offset = tc.draw(key)
    build = [(x + offset) & MAX for x in build]
    probes = probes + build[::2] + edges
    members = set(build)
    expected = sum(x in members for x in probes)
    line = " ".join(map(str, build)) + "|" + " ".join(map(str, probes))
    print(line, file=driver.stdin, flush=True)
    got = driver.stdout.readline()
    if not got or int(got) != expected:
        raise AssertionError((line, expected, got))
    cases += 1


def check_counts(tc):
    """The driver's count map against a Python counter."""
    global count_cases
    build = structured(tc)
    expected = {}
    for k in build:
        expected[k] = expected.get(k, 0) + 1
    line = " ".join(map(str, build)) + "|"
    print(line, file=counter.stdin, flush=True)
    got = counter.stdout.readline()
    if not got:
        raise AssertionError((line, "no answer"))
    fields = {}
    rows = {}
    for token in got.split():
        if token.startswith("len="):
            fields["len"] = int(token[len("len=") :])
        else:
            key_text, count_text = token.split(":")
            rows[int(key_text)] = int(count_text)
    if fields.get("len") != len(expected) or rows != expected:
        raise AssertionError((line, expected, got))
    count_cases += 1


with subprocess.Popen([sys.argv[1]], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as driver:
    hegel.run(check, test_cases=2000, seed=41073, database=None, show_statistics=True)
    driver.stdin.close()
    if driver.wait(timeout=5):
        raise RuntimeError("oracle exited unsuccessfully")
print("Completed calls:", cases)

with subprocess.Popen(
    [sys.argv[1], "--counts"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
) as counter:
    hegel.run(check_counts, test_cases=2000, seed=41074, database=None, show_statistics=True)
    counter.stdin.close()
    if counter.wait(timeout=5):
        raise RuntimeError("the count oracle exited unsuccessfully")
print("Completed count calls:", count_cases)
