#!/usr/bin/env python3
"""The table and the chart of `examples/kv_pool_demo` run logs (Orca item 357). Stdlib only.

    python3 tools/kv-pool-demo-report.py --out <dir> [--commit <sha>] <run.log> [<run.log> ...]

Each `run.log` is the stdout of one `kv_pool_demo` run: `demo.<key> <value>` lines, with the
generated text between `demo.text.begin` and `demo.text.end`. The script writes `table.md` and,
from the first log, `chart.svg` next to the logs. Nothing here is a measurement: every number in
the table is copied from a log line, and the chart's dashed lines are arithmetic, labelled as
the projection they are.
"""

import argparse
import math
import os
import re
import sys

GIB = 1024 ** 3
MIB = 1024 ** 2
VRAM_GIB = 8

# The geometry of Qwen4-35B-A3B that item 328 read from the checkpoint's metadata
# (docs/design/item328-experiments.md, section 1.1): two KV heads, head_dim 256, ten
# attention layers that carry KV in the 40-block trunk.
QWEN4_35B = {"n_head_kv": 2, "head_dim": 256, "kv_layers": 10}

DECIDES = {
    "baseline": "per-layer cache, k = n_layer; each step appends its row",
    "identity": "pool read, k = n_layer (identity router); shadow-fed, per-step conversion; the control",
    "k1": "pool read, k = 1, uniform untrained mixture; shadow-fed, per-step conversion",
    "identity-alone": "pool alone (identity router), frozen at the last prompt position, no decode rows written",
    "k1-alone": "pool alone (k = 1, untrained mixture), frozen at the last prompt position, no decode rows written",
}


def parse_log(path):
    """The `demo.*` lines of one log: a list of (key, {field: value}), and the texts by name."""
    rows, texts, cur = [], {}, None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.startswith("demo."):
                if cur is not None:
                    texts[cur].append(line)
                continue
            head, _, rest = line[5:].partition(" ")
            fields = {}
            for tok in rest.split(" "):
                k, sep, v = tok.partition("=")
                if sep:
                    fields[k] = v
            rows.append((head, fields))
            if head == "text.begin":
                cur = fields.get("name")
                texts[cur] = []
            elif head == "text.end":
                cur = None
    return rows, {k: "\n".join(v) for k, v in texts.items()}


def first(rows, key, **want):
    for k, f in rows:
        if k == key and all(f.get(n) == v for n, v in want.items()):
            return f
    return None


def all_(rows, key, **want):
    return [f for k, f in rows if k == key and all(f.get(n) == v for n, v in want.items())]


def num(s):
    return int(s) if s is not None else None


def gib(b):
    return b / GIB


def fmt_bytes(b):
    if b >= GIB:
        return f"{b / GIB:.3f} GiB"
    if b >= MIB:
        return f"{b / MIB:.1f} MiB"
    return f"{b / 1024:.0f} KiB"


def thousands(n):
    return f"{n:,}"


def load_summary(path):
    """The `.load` sampler file beside a log: samples, the 1-minute load's min/median/max, and the
    share of samples in which another lane's cargo / rustc was running."""
    p = os.path.splitext(path)[0] + ".load"
    if not os.path.exists(p):
        return None
    loads, busy, n = [], 0, 0
    with open(p, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = re.search(r"load=([0-9.]+) .*builders_cpu=([0-9.]+)", line)
            if not m:
                continue
            n += 1
            loads.append(float(m.group(1)))
            busy += float(m.group(2)) > 0
    if not n:
        return None
    loads.sort()
    return n, loads[0], loads[len(loads) // 2], loads[-1], busy


def run_section(path, rows, texts):
    g = first(rows, "geometry")
    gg = first(rows, "gguf")
    pr = first(rows, "prompt")
    hc = first(rows, "headcheck")
    beg = first(rows, "begin")
    end = first(rows, "end")
    out = []
    out.append(f"## Run `{beg.get('tag') if beg else '?'}` (`{os.path.basename(path)}`)\n")
    out.append("| | |\n|---|---|")
    if gg:
        out.append(f"| GGUF | `{gg.get('path')}`, sha256 `{gg.get('sha256')}`, {num(gg.get('bytes')):,} bytes |")
    if g:
        out.append(
            "| geometry | {architecture}, n_layer {n_layer}, n_head {n_head}, n_head_kv {n_head_kv}, "
            "head_dim {head_dim}, n_embd {n_embd}, vocab {vocab_size}, context_length {context_length} |".format(**g)
        )
    out.append(f"| projection kernel | `{beg.get('kernel') if beg else '?'}` (`--kernel`; `generate`'s default is `q8act`) |")
    out.append("| KV carrier | Q32.32, 8 bytes per word (`APEIRON_KV_CARRIER=q32`; the only carrier a static mixture converts in) |")
    if pr:
        out.append(
            f"| prompt | `{pr.get('path')}`, sha256 `{pr.get('sha256')}`, {pr.get('file_ids')} ids in the file; "
            f"context **{pr.get('context')}** tokens, **{pr.get('n')}** tokens generated per decode |"
        )
    if hc:
        out.append(
            f"| head check | `next_token_state` against `step_logits_state` + `argmax_fixed`, {hc.get('tokens')} tokens at "
            f"context {hc.get('context')}: identical = **{hc.get('identical')}** |"
        )
    pf = [f for k, f in rows if k == "prefill" and "tokens" in f]
    if pf:
        out.append(f"| prefill | {pf[0]['tokens']} tokens in {float(pf[0]['seconds']):.1f} s |")
    if end:
        out.append(f"| whole run | {float(end['seconds']):.1f} s |")
    ls = load_summary(path)
    if ls:
        n, lo, med, hi, busy = ls
        out.append(f"| the box during the run | 8 cores (AMD Ryzen 7 5700X, AVX2, no AVX-VNNI); 1-minute load average "
                   f"min {lo:.1f}, median {med:.1f}, max {hi:.1f} over {n} ten-second samples; another lane's "
                   f"`cargo`/`rustc` was running in {busy} of them. The timings are single runs under that load. |")
    if g and g.get("architecture") != "qwen2":
        out.append("| note | the prompt ids are the Qwen2.5 tokenizer's (no tokenizer for this checkpoint was on the box "
                   "or the workstation), so its text is not meaningful; the run shows the loader and the pool read at "
                   "another geometry. |")
    out.append("")

    out.append("### Decodes\n")
    out.append(
        "| decode | what is read | tokens | read s/step | ms/token (read) | ms/token (with shadow "
        "step + conversion) | KV bytes accounted | KV bytes by `RssAnon` rise | logits vs baseline: "
        "largest word diff | first differing step | tokens = baseline |"
    )
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for f in all_(rows, "decode"):
        name = f["name"]
        rss = ""
        pb = first(rows, "bytes", label="pool-" + name)
        if name == "baseline":
            rb = first(rows, "bytes", label="run-baseline")
            if rb and "rss_anon_delta" in rb:
                rss = f"{int(rb['rss_anon_delta']):,} (capacity {rb['capacity']})"
        elif pb and "rss_anon_delta" in pb:
            rss = f"{int(pb['rss_anon_delta']):,}"
        step = float(f["step_seconds"])
        tok_first = f.get("first_divergent_token_step", "None").replace("Some(", "").rstrip(")")
        same = "n/a (this is the baseline)" if name == "baseline" else (
            "**yes**" if tok_first == "None" else f"no, from step {tok_first}"
        )
        diff = f["logit_max_abs_diff"]
        diff = "0 (word for word)" if diff == "Some(0)" else (diff.replace("Some(", "").rstrip(")") if diff != "None" else "n/a")
        first_step = f["first_divergent_logit_step"].replace("Some(", "").rstrip(")")
        out.append(
            f"| `{name}` | {DECIDES.get(name, '')} | {f['tokens']} | {step / int(f['tokens']):.3f} | "
            f"{float(f['ms_per_token']):.1f} | {float(f['ms_per_token_with_aux']):.1f} | "
            f"{int(f['kv_bytes_accounting']):,} | {rss or 'not sampled'} | {diff} | {first_step} | {same} |"
        )
    for f in all_(rows, "poolread"):
        out.append("")
        d = f["pool_vs_shadow_logit_max_abs_diff"].replace("Some(", "").rstrip(")")
        out.append(
            f"- `{f['name']}`: pooled logits against the shadow's (the baseline forward pass over the same prefix): "
            f"largest word difference **{d}**, first differing step {f['pool_vs_shadow_first_divergent'].replace('Some(', '').rstrip(')')}."
        )
    out.append("")

    out.append("### Resident KV bytes against context\n")
    out.append("A cache at each capacity, every position written, allocated in turn: the pool's own accounting "
               "(`bytes_per_position × capacity`) beside the `RssAnon` rise the allocation caused. On main a cache is "
               "resident at full capacity from its construction, bar one lazily mapped value plane of the per-layer "
               "cache at the larger capacities (the note under the projection explains it).\n")
    out.append("| capacity (tokens) | baseline: `bytes_per_position × cap` | baseline: `RssAnon` rise | identity pool: accounting | identity pool: rise | k = 1 pool: accounting | k = 1 pool: rise |")
    out.append("|---:|---:|---:|---:|---:|---:|---:|")
    caps = sorted({int(f["capacity"]) for k, f in rows if k == "bytes" and f.get("label", "").startswith("sweep-")})
    for c in caps:
        cells = []
        for label in ("sweep-baseline", "sweep-identity", "sweep-k1"):
            f = first(rows, "bytes", label=label, capacity=str(c))
            cells.append(f"{int(f['accounting']):,}" if f else "")
            cells.append(f"{int(f['rss_anon_delta']):,}" if f and "rss_anon_delta" in f else "")
        out.append(f"| {c:,} | " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out), caps


def geometry_words(g):
    return 2 * int(g["n_head_kv"]) * int(g["head_dim"]) * int(g["n_layer"])


def projection_section(g, rb, rows):
    """The projection table: measured bytes per KV word, applied to Qwen4-35B-A3B's geometry."""
    out = []
    out.append("## Projection to Qwen4-35B-A3B geometry (arithmetic, not a run)\n")
    if not g or not rb:
        out.append("_No `run-baseline` line in the log; nothing to project from._\n")
        return "\n".join(out)
    cap = int(rb["capacity"])
    acc = int(rb["accounting"])
    rss = int(rb["rss_anon_delta"])
    words = geometry_words(g) * cap
    bpw_acc, bpw_rss = acc / words, rss / words
    # The pools' rise is the cleaner cross-check: a converted pool is written row by row, so all
    # of its planes are resident; the per-layer cache's zeroed blank plane is moved, not cloned,
    # into its value planes and stays unmapped until the first write.
    ratios = []
    for f in rows:
        if f[0] == "bytes" and (f[1].get("label", "").startswith("sweep-k1") or f[1].get("label", "").startswith("sweep-identity")):
            a, r = int(f[1]["accounting"]), int(f[1]["rss_anon_delta"])
            if a:
                ratios.append(r / a)
    pool_ratio = min(ratios) if ratios else float("nan")
    w35 = 2 * QWEN4_35B["n_head_kv"] * QWEN4_35B["head_dim"] * QWEN4_35B["kv_layers"]
    w35_k1 = 2 * QWEN4_35B["n_head_kv"] * QWEN4_35B["head_dim"]
    out.append(
        f"Measured on this run: the run's own per-layer cache at capacity {cap:,} accounts for {acc:,} bytes "
        f"({bpw_acc:.4f} per KV word, one Q32.32 word per K and per V entry) and raised `RssAnon` by {rss:,} bytes "
        f"({bpw_rss:.4f} per word: 47 of its 48 planes, see below). The pools are the cleaner cross-check: a converted "
        f"pool is written row by row, and the `RssAnon` rise of the identity pool and of the k = 1 pool is at least "
        f"{pool_ratio * 100:.2f}% of its accounting at every swept capacity. The projection applies the accounted "
        f"**{bpw_acc:.4f} bytes per word** to the geometry item 328 read from the Qwen4-35B-A3B checkpoint "
        f"(n_head_kv {QWEN4_35B['n_head_kv']}, head_dim {QWEN4_35B['head_dim']}, {QWEN4_35B['kv_layers']} KV-carrying "
        f"attention layers): {w35:,} words per position at k = L, {w35_k1:,} at k = 1.\n"
    )
    out.append(f"The proxy of this run has {geometry_words(g):,} words per position; its cut at k = 1 is "
               f"{geometry_words(g) // (2 * int(g['n_head_kv']) * int(g['head_dim']))}x, the 35B geometry's is "
               f"{QWEN4_35B['kv_layers']}x. **No 35B checkpoint was run.** apeiron cannot run Qwen4-35B-A3B end to end "
               f"(routed experts and DeltaNet are refused by the decode path; items 194 and 298).\n")
    out.append("| context | 35B baseline KV (k = L) | 35B pool KV (k = 1) | cut |")
    out.append("|---:|---:|---:|---:|")
    for c in (8_192, 32_768, 131_072, 200_000, 1_048_576):
        b, k = bpw_acc * w35 * c, bpw_acc * w35_k1 * c
        note = " (**200k: bytes/token x 200k arithmetic, not a 200k run**)" if c == 200_000 else ""
        out.append(f"| {c:,}{note} | {b / GIB:.2f} GiB | {k / GIB:.2f} GiB | {b / k:.0f}x |")
    out.append("")
    cross_b = VRAM_GIB * GIB / (bpw_acc * w35)
    cross_k = VRAM_GIB * GIB / (bpw_acc * w35_k1)
    out.append(
        f"An {VRAM_GIB} GiB VRAM card (an RTX 3060's capacity; about 1.8 GiB of the box's card is held by a "
        f"protected tenant) holds at most **{cross_b:,.0f} tokens** of 35B KV at k = L and **{cross_k:,.0f}** at "
        f"k = 1, by the same arithmetic. On this run's proxy the same line is reached at "
        f"{VRAM_GIB * GIB / (bpw_acc * geometry_words(g)):,.0f} tokens (k = L) and "
        f"{VRAM_GIB * GIB / (bpw_acc * 2 * int(g['n_head_kv']) * int(g['head_dim'])):,.0f} tokens (k = 1).\n"
    )
    out.append(
        "Why the per-layer cache's rise is one plane short at large capacities: its constructor "
        "(`KvState::with_carrier`, Q32) builds the value planes with `vec![blank; n_layer]`, which moves the zeroed "
        "`blank` plane into the last slot and clones it `n_layer - 1` times; the moved plane is lazily mapped until its "
        "first write. A standalone probe repeating the pattern outside the engine rises 23 planes for 24 value planes "
        "at 2, 4 and 8 MiB, and the first write to the last plane raises `RssAnon` by one page. Harmless for the "
        "engine's results (the first append materialises the plane) and not pool code.\n"
    )
    out.append(
        "The carrier is Q32.32 (8 bytes a word). A 2-byte carrier would scale every number by 1/4 and move no crossing "
        "in token count's ratio: the pool's cut is a ratio of planes and is independent of the carrier for the identity "
        "router; the static mixture on main converts in Q32.32 only.\n"
    )
    return "\n".join(out)


# ── chart ────────────────────────────────────────────────────────────────────────────────────────

W, H = 1400, 800
PAD_L, PAD_R, PAD_T, PAD_B = 96, 336, 84, 82
XMIN, XMAX, YMIN, YMAX = 100, 2_000_000, 128 * 1024, 64 * GIB
BLUE, AMBER, RED, GREY = "#1467c0", "#d97706", "#c00", "#444"


def log10(v):
    return math.log10(v)


class Panel:
    def __init__(self, xmin, xmax, ymin, ymax):
        self.x0, self.x1 = log10(xmin), log10(xmax)
        self.y0, self.y1 = log10(ymin), log10(ymax)

    def x(self, v):
        return PAD_L + (log10(v) - self.x0) / (self.x1 - self.x0) * (W - PAD_L - PAD_R)

    def y(self, v):
        return H - PAD_B - (log10(v) - self.y0) / (self.y1 - self.y0) * (H - PAD_T - PAD_B)


def x_ticks():
    return [m * 10.0 ** e for e in range(2, 7) for m in (1, 2, 5)]


def y_ticks():
    return [m * 2.0 ** u for u in (10, 20, 30) for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
            if YMIN <= m * 2.0 ** u <= YMAX and (u > 10 or m == 512) and (u < 30 or m <= 32)
            and m in (512, 1, 2, 4, 8, 16, 32, 64, 128, 256) and (m in (1, 2, 4, 8) or u == 20 or m in (16, 32, 64, 128, 256))]


def ctx_label(v):
    if v >= 1_000_000:
        return f"{v / 1_000_000:g}M"
    if v >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}"


def bytes_label(v):
    if v >= GIB:
        return f"{v / GIB:g} GiB"
    if v >= MIB:
        return f"{v / MIB:g} MiB"
    return f"{v / 1024:g} KiB"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def thousands(n):
    return f"{n:,.0f}"


def chart(path, rows, g, tag):
    p = Panel(XMIN, XMAX, YMIN, YMAX)
    s = []
    a = s.append
    text = lambda x, y, t, fill="#222", size=13, weight="normal", anchor="start": a(
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{esc(t)}</text>')
    plot_w, plot_h = W - PAD_L - PAD_R, H - PAD_T - PAD_B

    a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" font-size="13">')
    a(f'<rect width="{W}" height="{H}" fill="white"/>')
    text(PAD_L, 28, "KV cache bytes against context: measured on qwen05b-Q4_K_M (Q32.32 carrier), and the projection to Qwen4-35B-A3B geometry", "#111", 18, "bold")
    text(PAD_L, 50, f"run `{tag}`, log-log axes. Solid lines: the pool's own accounting on this checkpoint; dots: the RssAnon rise measured at each capacity. "
                    "Dashed lines: PROJECTION, arithmetic from the measured bytes per KV word. Not a 35B run.", GREY, 12)
    a(f'<rect x="{PAD_L}" y="{PAD_T}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#999"/>')
    for v in x_ticks():
        if XMIN <= v <= XMAX:
            x = p.x(v)
            a(f'<line x1="{x:.1f}" y1="{PAD_T}" x2="{x:.1f}" y2="{H - PAD_B}" stroke="#ececec"/>')
            text(x, H - PAD_B + 17, ctx_label(v), "#333", 12, anchor="middle")
    for v in y_ticks():
        y = p.y(v)
        a(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W - PAD_R}" y2="{y:.1f}" stroke="#ececec"/>')
        text(PAD_L - 8, y + 4, bytes_label(v), "#333", 12, anchor="end")
    text(PAD_L + plot_w / 2, H - PAD_B + 40, "context (tokens, log scale)", "#222", 13, anchor="middle")
    a(f'<text x="20" y="{PAD_T + plot_h / 2:.0f}" text-anchor="middle" transform="rotate(-90 20 {PAD_T + plot_h / 2:.0f})" font-size="13">resident KV bytes (log scale)</text>')

    # the measured bytes per KV word
    rb = first(rows, "bytes", label="run-baseline")
    g = g or {"n_head_kv": "2", "head_dim": "64", "n_layer": "24"}
    words_run = geometry_words(g) * int(rb["capacity"]) if rb else 0
    bpw = int(rb["accounting"]) / words_run if words_run else 8.0
    w_proxy = geometry_words(g)
    w_proxy_k1 = 2 * int(g["n_head_kv"]) * int(g["head_dim"])
    w35 = 2 * QWEN4_35B["n_head_kv"] * QWEN4_35B["head_dim"] * QWEN4_35B["kv_layers"]
    w35_k1 = 2 * QWEN4_35B["n_head_kv"] * QWEN4_35B["head_dim"]

    a(f'<defs><clipPath id="plot"><rect x="{PAD_L}" y="{PAD_T}" width="{plot_w}" height="{plot_h}"/></clipPath></defs>')

    def line(color, bpc, dash=None, width=2):
        pts = [f"{p.x(v):.1f},{p.y(bpc * v):.1f}" for v in (XMIN, XMAX)]
        d = f' stroke-dasharray="{dash}"' if dash else ""
        a(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="{width}"{d} clip-path="url(#plot)"/>')

    # 200k marker under the lines
    x200 = p.x(200_000)
    a(f'<line x1="{x200:.1f}" y1="{PAD_T}" x2="{x200:.1f}" y2="{H - PAD_B}" stroke="#777" stroke-dasharray="3 3"/>')
    text(x200, PAD_T - 8, "200k context", "#555", 12, "bold", "middle")

    # VRAM line
    yv = p.y(VRAM_GIB * GIB)
    a(f'<line x1="{PAD_L}" y1="{yv:.1f}" x2="{W - PAD_R}" y2="{yv:.1f}" stroke="{RED}" stroke-width="1.5" stroke-dasharray="7 4"/>')

    # projections (dashed), then measured (solid), then dots
    line(BLUE, bpw * w35, "9 5")
    line(AMBER, bpw * w35_k1, "9 5")
    line(BLUE, bpw * w_proxy)
    line(AMBER, bpw * w_proxy_k1)
    dots = [("sweep-baseline", BLUE), ("sweep-k1", AMBER), ("run-baseline", BLUE), ("pool-identity-alone", BLUE), ("pool-k1-alone", AMBER)]
    for label, color in dots:
        for f in all_(rows, "bytes", label=label):
            v = int(f["rss_anon_delta"])
            if v >= YMIN:
                a(f'<circle cx="{p.x(int(f["capacity"])):.1f}" cy="{p.y(v):.1f}" r="4.5" fill="{color}" stroke="white" stroke-width="1"/>')

    # crossings of the 8 GiB line (arithmetic)
    c35b, c35k, cpb = VRAM_GIB * GIB / (bpw * w35), VRAM_GIB * GIB / (bpw * w35_k1), VRAM_GIB * GIB / (bpw * w_proxy)
    for c, color in ((c35b, BLUE), (c35k, AMBER), (cpb, BLUE)):
        a(f'<circle cx="{p.x(c):.1f}" cy="{yv:.1f}" r="5.5" fill="white" stroke="{color}" stroke-width="2.2"/>')
    # the labels along the lines turn with them (a line's screen slope is the y/x decade ratio)
    slope = math.degrees(math.atan((H - PAD_T - PAD_B) / (math.log10(YMAX) - math.log10(YMIN))
                                   / ((W - PAD_L - PAD_R) / (math.log10(XMAX) - math.log10(XMIN)))))

    def along(x, y, t, fill, size=12, weight="normal"):
        a(f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" font-weight="{weight}" '
          f'transform="rotate({-slope:.2f} {x:.1f} {y:.1f})">{esc(t)}</text>')

    # 200k values (arithmetic), each label run along its dashed line, just above it
    yb, yk = p.y(bpw * w35 * 200_000), p.y(bpw * w35_k1 * 200_000)
    for y, color in ((yb, BLUE), (yk, AMBER)):
        a(f'<circle cx="{x200:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
    along(x200 + 9, yb - 6, f"200k: {bpw * w35 * 200_000 / GIB:.2f} GiB", BLUE, 12, "bold")
    along(x200 + 9, yk - 6, f"{bpw * w35_k1 * 200_000 / GIB:.2f} GiB", AMBER, 12, "bold")
    along(x200 + 9, yk + 34, "bytes/token x 200k arithmetic, not a 200k run", "#333", 11)

    # legend, a fixed column on the right; the VRAM entry sits level with its line
    lx, ly = W - PAD_R + 18, PAD_T + 6
    text(lx, ly, "MEASURED, qwen05b-Q4_K_M", "#111", 13, "bold")
    for i, (color, name, bpc) in enumerate(((BLUE, "baseline, k = L", bpw * w_proxy), (AMBER, "pool, k = 1", bpw * w_proxy_k1))):
        y = ly + 22 + 20 * i
        a(f'<line x1="{lx}" y1="{y - 4}" x2="{lx + 30}" y2="{y - 4}" stroke="{color}" stroke-width="2.5"/>')
        a(f'<circle cx="{lx + 15}" cy="{y - 4}" r="4" fill="{color}" stroke="white"/>')
        text(lx + 38, y, f"{name}: {bpc:,.0f} B/token")
    yl = max(yv, ly + 70)
    a(f'<line x1="{lx}" y1="{yl - 4}" x2="{lx + 30}" y2="{yl - 4}" stroke="{RED}" stroke-width="1.5" stroke-dasharray="7 4"/>')
    text(lx + 38, yl, "8 GiB VRAM line", RED, 13, "bold")
    text(lx, yl + 16, "RTX 3060 capacity; 1.8 GiB", GREY, 11)
    text(lx, yl + 31, "held by a protected tenant", GREY, 11)
    text(lx, yl + 52, "reached at (hollow markers; arithmetic):", GREY, 11)
    text(lx, yl + 67, f"35B baseline: {c35b / 1000:,.0f}k tokens", BLUE, 12)
    text(lx, yl + 82, f"qwen05b baseline: {cpb / 1000:,.0f}k tokens", BLUE, 12)
    text(lx, yl + 97, f"35B pool, k = 1: {c35k / 1_000_000:.2f}M tokens", AMBER, 12)
    yp = yl + 128
    text(lx, yp, "PROJECTION (arithmetic)", "#111", 13, "bold")
    text(lx, yp + 18, "Qwen4-35B-A3B geometry:", "#111", 12)
    text(lx, yp + 33, "n_head_kv 2, head_dim 256,", GREY, 11)
    text(lx, yp + 48, "10 KV-carrying layers", GREY, 11)
    for i, (color, name, bpc) in enumerate(((BLUE, "baseline, k = L", bpw * w35), (AMBER, "pool, k = 1", bpw * w35_k1))):
        y = yp + 74 + 20 * i
        a(f'<line x1="{lx}" y1="{y - 4}" x2="{lx + 30}" y2="{y - 4}" stroke="{color}" stroke-width="2.5" stroke-dasharray="9 5"/>')
        text(lx + 38, y, f"{name}: {bpc:,.0f} B/token")
    text(lx, yp + 124, "cut 10x; not a 35B run", RED, 13, "bold")
    text(lx, yp + 142, "(decode refuses routed", GREY, 11)
    text(lx, yp + 157, "experts and DeltaNet)", GREY, 11)
    text(lx, yp + 188, f"{bpw:.2f} bytes per KV word (Q32.32);", GREY, 11)
    text(lx, yp + 203, "dots = RssAnon rise", GREY, 11)
    text(lx, yp + 234, f"qwen05b cut at k = 1: {w_proxy // w_proxy_k1}x", "#111", 12)
    text(lx, yp + 249, f"({int(g['n_layer'])} layers of the proxy)", GREY, 11)

    text(PAD_L, H - 10, f"Source: kv_pool_demo run `{tag}`; every dashed value is bytes/token x context arithmetic from the {bpw:.2f} measured bytes per KV word; "
                       "the carrier is Q32.32 (8 bytes a word).", GREY, 11)
    a("</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(s) + "\n")



def kernel_compare(path_a, path_b):
    """The two projection kernels on this box, each from one named log: prefill seconds and the
    baseline's ms per token at the same context. Single runs; the box's load differed."""
    cells = []
    for path in (path_a, path_b):
        rows, _ = parse_log(path)
        beg, pf, d = first(rows, "begin"), None, first(rows, "decode", name="baseline")
        for k, f in rows:
            if k == "prefill" and "tokens" in f:
                pf = f
        if not (beg and pf and d):
            return ""
        cells.append((os.path.basename(path), beg.get("kernel"), pf["tokens"], float(pf["seconds"]),
                      float(d["ms_per_token"]), first(rows, "decode", name="identity").get("logit_max_abs_diff")))
    out = ["## The two projection kernels on this box (single runs, from the two named logs)\n",
           "| log | `--kernel` | prefill tokens | prefill s | baseline ms/token at that context | identity control |",
           "|---|---|---:|---:|---:|---|"]
    for name, kernel, tokens, secs, ms, same in cells:
        out.append(f"| `{name}` | `{kernel}` | {tokens} | {secs:.1f} | {ms:.1f} | {same} |")
    a, b = cells
    out.append("")
    out.append(f"On this AVX2-only CPU (`q8act` is `generate`'s default): the prefill {b[3] / a[3]:.1f}x faster under "
               f"`{a[1]}`, the single-step decode {a[4] / b[4]:.1f}x faster under `{b[1]}`. Two single runs at different "
               f"times under different load; a pointer for the kernel owners, not a graded performance claim.\n")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default=None, help="the source commit the binary was built from")
    ap.add_argument("--kernels", nargs=2, default=None, metavar=("Q8ACT_LOG", "EXACT_LOG"),
                    help="add the kernel comparison section from these two logs")
    args = ap.parse_args()

    parts = []
    for path in args.logs:
        rows, texts = parse_log(path)
        if not rows:
            sys.exit(f"{path}: no demo.* lines")
        sec, caps = run_section(path, rows, texts)
        parts.append(sec)
        if path == args.logs[0]:
            g = first(rows, "geometry")
            rb = first(rows, "bytes", label="run-baseline")
            head = ["# KV pool, demonstrated (Orca item 357)\n",
                    "Real greedy generation on apeiron main's engine, per-layer cache against the cross-layer pool, "
                    "with the KV bytes, the tokens and the wall time read from the runs below. Grades: every number in "
                    "the run sections is `measured` (the named log beside this table); the projection section and the "
                    "dashed chart lines are arithmetic from those measurements and say so.\n"]
            if args.commit:
                head.append(f"Source commit: `{args.commit}` (branch `demo-357-kv-pool` on `origin/main` "
                            f"6e8e1266, which contains the pool merge 2b84b0e8). Harness: `examples/kv_pool_demo.rs`; "
                            f"this table and `chart.svg`: `tools/kv-pool-demo-report.py`.\n")
            head.append("Honesty notes, up front:\n")
            head.append("- The k = 1 mixture is **untrained**. Its output degrades from the first token; that is expected "
                        "and is shown, not hidden. WhiteMatter's gain is a pretraining result.\n")
            head.append("- The pool on main is **read-only** (`KvState::append` refuses a converted pool). The `identity` and "
                        "`k1` decodes therefore keep a per-layer shadow cache and convert again before every read; they "
                        "demonstrate the read path, not a memory win. Only the `-alone` decodes hold the pool's bytes alone, "
                        "and they write no decode rows.\n")
            head.append("- Every 35B number is **bytes/token x context arithmetic**, not a 35B run.\n")
            head.append("- `ms/token` is one run on the build box (AMD Ryzen 7 5700X, AVX2, no AVX-VNNI: the int8-activation "
                        "kernels' fast path is absent), read through the dense head so the logits compare word for word.\n")
            parts[0] = "\n".join(head) + "\n" + parts[0]
            os.makedirs(args.out, exist_ok=True)
            chart(os.path.join(args.out, "chart.svg"), rows, g, (first(rows, "begin") or {}).get("tag", "run"))
            parts.append(projection_section(g, rb, rows))
    if args.kernels:
        parts.append(kernel_compare(*args.kernels))
    text = "\n".join(parts)
    with open(os.path.join(args.out, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nwrote {os.path.join(args.out, 'table.md')} and chart.svg", file=sys.stderr)


if __name__ == "__main__":
    main()
