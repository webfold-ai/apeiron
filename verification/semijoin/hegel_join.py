"""Drive the release binary over a persistent pipe, checking against Python sets."""
import subprocess
import sys

import hegel
from hegel import generators as g

MAX = 2**64 - 1
edges = [0, 1, 2, 62, 63, 64, 65, 126, 127, 128, MAX-64, MAX-1, MAX]
key = g.one_of(g.sampled_from(edges), g.integers(0, MAX))
cases = 0

def check(tc):
    global cases
    a = tc.draw(g.lists(key, max_size=90))
    b = tc.draw(g.lists(key, max_size=90))
    offset = tc.draw(key)
    build = [(x + offset) & MAX for x in a]
    probes = b + build[::2] + edges
    members = set(build)
    expected = sum(x in members for x in probes)
    line = " ".join(map(str, build)) + "|" + " ".join(map(str, probes))
    print(line, file=driver.stdin, flush=True)
    got = driver.stdout.readline()
    if not got or int(got) != expected:
        raise AssertionError((line, expected, got))
    cases += 1

with subprocess.Popen([sys.argv[1]], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as driver:
    hegel.run(check, test_cases=2000, seed=41073, database=None, show_statistics=True)
    driver.stdin.close()
    if driver.wait(timeout=5):
        raise RuntimeError("oracle exited unsuccessfully")
print("Completed calls:", cases)
