# The doc-order discount cannot buy the novel split: 0.75 and 0.90 both lose

The doc experts' backoff mass is `D·types/total`: raising `D` moves a thin doc context toward the
KN base, which is exactly the direction the doc-novel split wants. The best arm uses `D = 0.5`.
The falsifier, stated before each run: **score ≤ 1.4143** at 200M.

```sh
$B convex --fit ~/data/tok/train800.tok --val ~/data/tok/val40.tok \
  --tokenizer ~/models/qwen3-0.6b-base-e8/tokenizer.json --kn 4 --kn-deep-min-total 12 \
  --decay 64,512 --patterns "0;0+1;0+1+2;0+2;0+3;0+1+3" --depth-experts 2 \
  --alpha 0.5 --sample 4 --threads 8 --doc-discount D
```

| D | score | mix covered | mix novel | novel − base |
|---:|---:|---:|---:|---:|
| 0.50 | **1.4182** | 4.5543 | 8.4369 | +0.1062 |
| 0.75 | 1.4204 | 4.5865 | 8.4131 | +0.0824 |
| 0.90 | 1.4278 | 4.6596 | 8.3858 | +0.0551 |

Tune (1/4 stride, em): 1.4160, 1.4188, 1.4269. Tokens 4,619,935; bytes 20.0 MB; wall 29–30 s;
RSS 3.60–3.61 GB.

`D` buys the novel split at a linear price on the covered split: 0.9 removes 0.051 bits/token from
the novel tokens and adds 0.105 to the covered ones, in the ratio of their token counts. There is
no asymmetric gain to find on this axis. The fitted weights move mass to the 4-gram order expert as
`D` rises (0.2364 → 0.3727 → 0.4818), so the mixture is already compensating at the level a global
`D` can.

## What this does not rule out

- A **per-context** discount: `D(ctx) = D0 + (D1 − D0)·f(total)`, fitted on the tune half. The
  measured failure is that one global `D` prices novel and covered tokens together; a smooth
  function of the context total is the obvious next form, and the `--bucket load` gate is a coarse
  version of it.
- A per-read confidence applied to every doc expert at once (the same shape, one parameter).
- The class read as a backoff base; `2026-11-29-class-read.md` lists it.

## Artifacts

- Runs are the three commands above; each prints the per-expert weights in the tune line.
- `examples/token_bank.rs`: `--doc-discount`, `doc_discount` in `convex_chunk`.
