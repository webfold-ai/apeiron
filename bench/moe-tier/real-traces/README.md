# Real-MoE expert-access traces (Qwen4-35B-A3B, twn-desktop-liam)

## What exists

`real-trace-ts.txt` — the tier-fetch journal of the first live servefold window
(08:33:38–08:34:08 AEDT, 2026-12-08), one line per tier-2 disk miss: timestamp,
layer, expert, bytes, milliseconds. 1520 records.

`real-trace-0834.txt` — the same records without timestamps.

`xtrace-*.txt` — the logits-head receipts (build-box runs of PeeWee's
`peewee-omniguous-wt/prefetch/tools/route-sim/predict.py` over the `~/factory/vrampool-desktop/trace/`
captures, λ = 10 unless noted; every number lands in `docs/design/moe-ssd-tier.md`'s
predictor matrix): held-out splits `xtrace-heldout-chat-lam10.txt` (chat.bin first 1000 →
last 405, 59.8 — reproduces PeeWee's `prefetch-refsim0.log` exactly) and
`xtrace-heldout-chatx-lam10.txt` (chatx first 1222 → last 400, 66.6; the λ-auto rerun
`xtrace-heldout-chatx-lamauto.txt` agrees); cross-trace `xtrace-code2chatx-lam10.txt`
(fit code → chatx, 55.9), `xtrace-code2longcontext-lam10.txt` (fit code → long_context,
47.4), `xtrace-chatx2code-lam10.txt` (fit chatx → code, 33.2). PeeWee's originals:
`~/factory/peewee-notes/logs/xtrace-{fwd,rev}.log` (38.7 long context, 55.7 chatx) and
`prefetch-refsim0.log` (59.8).

`ridge-refit-code2chat.txt` — the reverse ridge refit, fit half only (fit code.bin:
in-sample 5.67/8 = 70.8 %, top-1 94–100 % per pair, zero clamps). The chat score pass
refused: `chat.x` was cleaned from the box and the box keeps no model to re-export it;
the arm waits on a desktop serving window.

`sweep-run.sh` — the three-arm × four-budget window sweep, current against the
heads-as-files contract (peewee/seam-prefetch 007a928b == mainall): `SERVEFOLD_ROUTE_HEADS`
is the only predictor knob (unset or empty = off), the file is SFHEAD01 f32
(`RouteHeads::parse`), and every refusal is one stderr line with the prefetch silently
off — so the script preflights the file (magic, 39 pairs × 256 experts, exact layout
size; the box's `~/factory/peewee-notes/heads/qwen4-route-heads.f32` passes: 10,343,596 B,
layers 0..38 sequential) and greps each point's log for `[moe-prefetch]` refusals, so a
silently degraded arm cannot pass as measured. This build has no temporal knob and no
hidden-second-input knob: those arms run only when the hand-over names their
envs (`TEMPORAL_HEADS_FILE` / `HIDDEN_HEADS_FILE`), else they are skipped and marked —
never a carried table mislabeled. The trace-level baselines the arms compare against
are named in the script header: the matrix's 66.6 logits vs 63.7 hidden on the chatx
1222/400 split, carried 2.9–3.2, temporal 29.5–40.4.

`tier-trace-export.diff` — superseded by the landed commit: the export lives on the desktop
capture branch `twn-lloyd/trace-capture` at **33f83ceb** (on PeeWee's `peewee/vram-pool`
45fdffbc), verified to compile: `SERVEFOLD_TIER_TRACE=1` arms one `[moe-trace] <unix_ms>
layer L expert E hit|miss` line per routed expert use, at the tier-1 cache hit return, at
the miss exit, and at the GPU pool's resident-hit validation (`run_hits`, kind
`hit pool` — a pool hit is a selection, never a disk fetch). The flag arms before the tier
gate, so the trace works with tiers off too. The stream's analysis lives upstream in
omnigenous `tools/route-sim` (see `tools/route-sim/LANE-RECEIPTS.md` there); the harness's
trace-parsing arm was removed with the parser, whose job route-sim owns.

## What the trace is

The serving binary logs **misses only**: a line appears when an expert is not in
its layer's tier-1 cache and is fetched from disk as packed bytes. Cache hits are
silent. The window covers the cold-start fill of one completion (13 prompt +
12 generated tokens), during which each layer's cache grows to its 100663296 B
budget (51 experts x 1966080 B).

So the trace supports:

| quantity | value | note |
|---|---|---|
| records | 1520 | one per disk miss |
| bytes per fetch | 1966080 (1.9 MiB) | packed-face bytes, verbatim seal |
| fetch latency p50 / mean / max | 4.3 / 9.2 / 314.2 ms | mean skewed by cold-start page-cache misses |
| total bytes fetched | 2988441600 (2.9 GiB) | over ~25 tokens of one completion |
| distinct (layer, expert) | 1520 of 10240 | every miss inserted a new expert (fill phase) |
| NVMe traffic per token | ~116 MB (fill) | 2.9 GiB / ~25 tokens |

It does NOT support a carried-selection hit rate: the hit stream is not logged,
so the executed selection per (token, layer) is unknown here. The synthetic
21/384 floor (moe_tier_bench.md) remains the only hit-rate receipt until the
instrumented capture below runs.

## Instrumented capture (staged, gated on the desktop window)

`capture-run.sh` — after the PeeWee serving lane releases the desktop: build
from `peewee/vram-pool caeee854` (box repo), run tiered (50 MiB/layer) inside
`systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0`, drive N
completions, harvest the journal plus any full-selection export the head
provides into `access-stream.jsonl`, then tear down. The prerouter re-fit
(transport-map head, hilbnet arXiv 2605.06395) consumes that access stream:
full (layer, executed set) pairs replace the synthetic capture, and the
carried-selection hit rate is computed on real selections.
