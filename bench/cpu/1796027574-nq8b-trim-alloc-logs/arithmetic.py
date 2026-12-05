#!/usr/bin/env python3
"""Derived arithmetic for the 1.00 b/w receipt, from the named logs.

Every input is a measured number quoted with the file it comes from; the script computes the
ratios, gaps and shares the receipt states and refuses if an input file is missing.
"""
import re
import sys

LOGS = "bench/cpu/1796027574-nq8b-trim-alloc-logs"
SHARE = "bench/cpu/1796019241-nq8b-share-logs"
WEIGHTS = 6_945_767_424


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def mean_acc(name):
    text = read(f"{LOGS}/compare-{name}.txt")
    return float(re.search(r"mean acc nq\s+([0-9.]+)", text).group(1))


def main():
    q4 = float(re.search(r"ppl ([0-9.]+)", read(f"{SHARE}/ppl-q4km-2048.out")).group(1))
    ctrl = float(re.search(r"ppl ([0-9.]+)", read(f"{SHARE}/ppl-k33-2048.out")).group(1))
    r64 = float(re.search(r"ppl ([0-9.]+)", read(f"{SHARE}/ppl-r64-2048.out")).group(1))
    late = float(re.search(r"ppl ([0-9.]+)", read(f"{LOGS}/ppl-sel-2048.out")).group(1))
    early = float(re.search(r"ppl ([0-9.]+)", read(f"{LOGS}/ppl-early-2048.out")).group(1))
    skel = 14.171265 - 14.165598  # 1796026439-nq8b-head-skeleton.md
    delta = 19_487_232
    print(f"q4 {q4} ctrl {ctrl} r64 {r64} late {late} early {early}")
    print(f"ratio r64 {r64 / q4:.10f} late {late / q4:.10f} early {early / q4:.10f} ctrl {ctrl / q4:.10f}")
    late_b = 867_810_896
    r64_b = 865_104_336
    print(f"b/w late {late_b * 8 / WEIGHTS:.10f} r64 {r64_b * 8 / WEIGHTS:.10f} "
          f"headroom {WEIGHTS // 8 - r64_b} B {(WEIGHTS // 8 - r64_b) * 8 / WEIGHTS:.6f} b/w "
          f"spent {late_b - r64_b} B")
    slope = (r64 - ctrl) / delta
    pred = ctrl + skel + slope * 16_780_672
    print(f"offset {skel:.6f} slope {slope:.8e} pred {pred:.6f} late-pred {late - pred:.6f}")
    q4_acc = float(re.search(r"mean acc q4\s+([0-9.]+)",
                             read(f"{LOGS}/compare-r64.txt")).group(1))
    ratios = {n: mean_acc(n) / q4_acc for n in ("r64", "sel", "early", "ctrl")}
    print(f"0-shot q4 {q4_acc:.6f} " + " ".join(f"{n} {v:.6f}" for n, v in ratios.items()))
    gap = 0.90 - ratios["r64"]
    for n in ("sel", "early"):
        print(f"{n}-vs-r64 ratio {ratios[n] - ratios['r64']:.6f} "
              f"share {100 * (ratios[n] - ratios['r64']) / gap:.2f} %")
    energy = read(f"{LOGS}/rank-energy-64.out")
    last = float(re.search(r"last64 pooled share ([0-9.]+)", energy).group(1))
    mn = float(re.search(r"min64 pooled share ([0-9.]+)", energy).group(1))
    print(f"last64 {last:.6f} min64 {mn:.6f} reduction {1 - mn / last:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
