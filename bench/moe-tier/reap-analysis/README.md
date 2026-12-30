# REAP-style gate-value pruning analysis (arXiv 2510.13999, owner-directed)

`reap_gates.py` — the analysis program. `reap-gates.txt` — the receipt over the three
route traces (chat 56,200 records / longcontext 226,240 / code 492,600; 256 experts × 40
layers, k = 8, shared expert excluded from the routed set by the engine).

## Criterion, and what our traces can and cannot say

REAP's Router-weighted Expert Activation Pruning ranks each expert by
`router gate value × expert activation norm`. Our route traces record the **router
gate value** per selected expert (the f32 weight in each record) but **no expert-output
activations** — the activation-norm term needs expert-output taps the serving engine does
not emit. The analysis therefore runs the GATE-ONLY variant: importance = mean gate value
when selected, per (layer, expert). The gap is stated, not hidden: gate-only ignores how
much output mass the pruned expert contributed relative to its gate, which is exactly the
term the paper's near-lossless 50 % claim leans on.

## What gate-only pruning costs, measured as routing-use loss

Pruning the bottom X % of a layer's 256 experts by mean gate value removes the uses those
experts would receive (the trace's observed demand; quality loss is NOT measured — no
model modification without owner word):

| trace | prune 25 % | prune 50 % | prune 75 % |
|---|---|---|---|
| chat | 4.5 % of uses | 17.8 % | 48.6 % |
| longcontext | 6.6 % | 23.4 % | 54.7 % |
| code | 8.4 % | 24.5 % | 52.5 % |

Per-layer tables in `reap-gates.txt` (every layer ranked; sample layers 0/20/39 name the
bottom-25 % candidates).

## Reading for the tier

- **25 % pruning is close to free on the routed set** (4.5–8.4 % use-loss): a 192-expert
  per-layer working set loses little coverage — the tier's cache curve shifts accordingly
  (the same budget covers 25 % fewer candidates).
- **50 % pruning costs 17.8–24.5 %** on the gate-only ranking — noticeably worse than the
  paper's near-lossless claim, which is the activation-norm term's contribution. An
  expert-output tap in the trace logger would close the gap and is the next measurement.
- Gate-value importance now also feeds the zero-miss sizing (which experts belong in VRAM
  per layer): the bottom-25 % candidate lists per layer are the complement of the
  VRAM-resident set the gate-value table proposes.
- 128-expert layer (50 %): heads shrink to 128 logits per pair (0.5 MiB), and the
  predictor heads' f16 payload halves accordingly.
